//! Post-quantisation tuning of a low-bit weight file (`fpt-llm quantize`): the
//! codes stay fixed, the per-group scales and the two norms of every layer are
//! trained so that the layer reproduces the Q4_0 model (block-wise distillation).
//!
//! Layer by layer, over calibration windows (taken from the end of the text, like
//! the GPTQ calibration; `ppl` scores the first windows):
//!   target T = teacher layer (Q4_0) applied to the teacher's own stream X_t,
//!   student  = the low-bit layer applied to its own stream X_s,
//!   minimise |student(X_s) - T|^2 (every position but the first, whose huge
//!   "attention sink" activations would dominate), then advance both streams.
//! Feeding the student its own inputs lets each layer correct the error of the
//! layers before it.

use super::autograd::{Grads, QW, Tape, Tensor, WqT, WqView};
use super::dev::{A, Buf, Dev};
use super::model::{AdamW, Param, adam_step};
use crate::llm::engine::{self, WqHeader};
use crate::llm::gguf::{self, Gguf};
use crate::llm::model::{self as lm, LlmConfig, WqMat};
use crate::llm::tokenizer::Tokenizer;
use crate::rng::Rng;
use std::os::unix::fs::FileExt;
use std::rc::Rc;
use std::time::Instant;

type R<T> = Result<T, String>;

pub struct QftOpts {
    pub windows: usize,
    pub ctx: usize,
    pub epochs: usize,
    /// learning rate relative to the mean magnitude of each tensor
    pub lr: f32,
    pub norms: bool,
    pub layers: usize,
}

struct Teacher {
    an: Tensor,
    fnorm: Tensor,
    q: Rc<QW>,
    k: Rc<QW>,
    v: Rc<QW>,
    o: Rc<QW>,
    gate: Rc<QW>,
    up: Rc<QW>,
    down: Rc<QW>,
}

struct Student {
    an: Tensor,
    fnorm: Tensor,
    /// qkv, wo, gate/up (interleaved rows), down; inputs Hadamard-rotated
    m: [Rc<WqT>; 4],
}

fn view(m: &Rc<WqT>, row0: usize, rows: usize) -> WqView {
    WqView { m: m.clone(), row0, rows }
}

fn vec_f32(dev: &'static Dev, g: &Gguf, name: &str, rg: bool) -> R<Tensor> {
    let t = g.need(name)?;
    let raw = g.read(t)?;
    let mut v = vec![0f32; t.numel() as usize];
    gguf::dequant(t.ty, &raw, v.len(), &mut v)?;
    Ok(Tensor::new(dev.upload(&v)?, 1, v.len(), rg))
}

fn teacher(dev: &'static Dev, g: &Gguf, l: usize) -> R<Teacher> {
    let q4 = |s: &str| -> R<Rc<QW>> {
        let t = g.need(&format!("blk.{l}.{s}.weight"))?;
        if t.ty != gguf::Q4_0 {
            return Err(format!("{s}: {} (the teacher must be Q4_0)", t.type_name()));
        }
        Ok(Rc::new(QW::new(dev, &g.read(t)?, t.dims[1] as usize, t.dims[0] as usize)?))
    };
    Ok(Teacher {
        an: vec_f32(dev, g, &format!("blk.{l}.attn_norm.weight"), false)?,
        fnorm: vec_f32(dev, g, &format!("blk.{l}.ffn_norm.weight"), false)?,
        q: q4("attn_q")?,
        k: q4("attn_k")?,
        v: q4("attn_v")?,
        o: q4("attn_output")?,
        gate: q4("ffn_gate")?,
        up: q4("ffn_up")?,
        down: q4("ffn_down")?,
    })
}

pub struct Qft {
    dev: &'static Dev,
    cfg: LlmConfig,
    g: Gguf,
    hdr: WqHeader,
    file: std::fs::File,
    invf: Rc<Buf>,
}

impl Qft {
    pub fn open(dev: &'static Dev, gguf_path: &str, wq_path: &str) -> R<Qft> {
        let g = Gguf::open(gguf_path)?;
        let cfg = LlmConfig::from_gguf(&g)?;
        let (hdr, file) = engine::open_wq(wq_path)?;
        if (0..hdr.layers).any(|l| hdr.layer_bits(l).contains(&0)) {
            return Err("every matrix must be low-bit (no Q4_0 matrices in the file)".into());
        }
        if hdr.layers != cfg.n_layer {
            return Err(format!("weight file has {} layers, the model {}", hdr.layers, cfg.n_layer));
        }
        if !hdr.rot || hdr.signs {
            return Err("only rotated weights without signs are supported".into());
        }
        let invf = Rc::new(dev.upload(&cfg.inv_freq)?);
        Ok(Qft { dev, cfg, g, hdr, file, invf })
    }

    fn read_block(&self, l: usize) -> R<Vec<u8>> {
        let (off, len) = self.hdr.layer_span(&self.cfg, l);
        let mut b = vec![0u8; len];
        self.file
            .read_exact_at(&mut b, off as u64)
            .map_err(|e| format!("weight file layer {l}: {e}"))?;
        Ok(b)
    }

    /// The low-bit matrices of the block of layer l, row-major (codes, fp16 scales).
    fn block_mats(&self, blk: &[u8], l: usize) -> Vec<WqMat> {
        let lb = self.hdr.layer_bits(l);
        let (offs, _, _) = engine::block_offsets(&self.cfg, lb, self.hdr.gs);
        (0..4)
            .map(|i| {
                let (rows, k) = engine::block_matrix_dims(&self.cfg, i);
                let bits = lb[i] as u32;
                let nw = rows * k * bits as usize / 32;
                let ns = rows * (k / self.hdr.gs);
                let (qo, so) = offs[i];
                let words: Vec<u32> = blk[qo..qo + 4 * nw].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let sd: Vec<u16> = blk[so..so + 2 * ns].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                WqMat::from_mma(&words, &sd, rows, k, bits, self.hdr.gs)
            })
            .collect()
    }

    fn student(&self, blk: &[u8], mats: &[WqMat], l: usize) -> R<Student> {
        let dev = self.dev;
        let (_, na, nf) = engine::block_offsets(&self.cfg, self.hdr.layer_bits(l), self.hdr.gs);
        let d = self.cfg.d;
        let f32s = |o: usize| -> Vec<f32> { blk[o..o + 4 * d].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let mut ms = Vec::new();
        for m in mats {
            let sc: Vec<f32> = m.scales.iter().map(|&h| gguf::f16_to_f32(h)).collect();
            let cb = lm::wq_codebook(m.bits, self.hdr.uniform);
            ms.push(Rc::new(WqT {
                codes: dev.upload_bytes(&m.codes)?,
                scales: Tensor::new(dev.upload(&sc)?, m.rows, m.k / m.gs, true),
                cb: dev.upload(&cb)?,
                rows: m.rows,
                k: m.k,
                gs: m.gs,
            }));
        }
        let m: [Rc<WqT>; 4] = ms.try_into().map_err(|_| "four matrices")?;
        Ok(Student { an: Tensor::new(dev.upload(&f32s(na))?, 1, d, true), fnorm: Tensor::new(dev.upload(&f32s(nf))?, 1, d, true), m })
    }

    fn teacher_fwd(&self, tp: &mut Tape, x: &Tensor, w: &Teacher, s: usize) -> R<Tensor> {
        let c = &self.cfg;
        let h = tp.rms(x, &w.an, c.eps)?;
        let q = tp.linear_q(&h, &[&w.q])?;
        let k = tp.linear_q(&h, &[&w.k])?;
        let v = tp.linear_q(&h, &[&w.v])?;
        let q = tp.rope_f(&q, c.n_head, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let k = tp.rope_f(&k, c.n_kv, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let a = tp.attn(&q, &k, &v, 1, s, c.n_head, c.n_kv, c.hd)?;
        let o = tp.linear_q(&a, &[&w.o])?;
        let x = tp.add(x, &o)?;
        let h = tp.rms(&x, &w.fnorm, c.eps)?;
        let gu = tp.linear_q(&h, &[&w.gate, &w.up])?;
        let f = tp.swiglu(&gu)?;
        let o = tp.linear_q(&f, &[&w.down])?;
        tp.add(&x, &o)
    }

    fn student_fwd(&self, tp: &mut Tape, x: &Tensor, w: &Student, s: usize) -> R<Tensor> {
        let c = &self.cfg;
        let (nq, nkv, d, ffn) = (c.nq(), c.nkv(), c.d, c.ffn);
        let h = tp.rms(x, &w.an, c.eps)?;
        let hr = tp.fwht(&h, lm::had_block(d))?;
        let q = tp.linear_w(&hr, &view(&w.m[0], 0, nq))?;
        let k = tp.linear_w(&hr, &view(&w.m[0], nq, nkv))?;
        let v = tp.linear_w(&hr, &view(&w.m[0], nq + nkv, nkv))?;
        let q = tp.rope_f(&q, c.n_head, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let k = tp.rope_f(&k, c.n_kv, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let a = tp.attn(&q, &k, &v, 1, s, c.n_head, c.n_kv, c.hd)?;
        let ar = tp.fwht(&a, lm::had_block(nq))?;
        let o = tp.linear_w(&ar, &view(&w.m[1], 0, d))?;
        let x = tp.add(x, &o)?;
        let h = tp.rms(&x, &w.fnorm, c.eps)?;
        let hr = tp.fwht(&h, lm::had_block(d))?;
        let gu = tp.linear_w(&hr, &view(&w.m[2], 0, 2 * ffn))?;
        let f = tp.swiglu_x(&gu, true)?;
        let fr = tp.fwht(&f, lm::had_block(ffn))?;
        let o = tp.linear_w(&fr, &view(&w.m[3], 0, d))?;
        tp.add(&x, &o)
    }

    /// Sum of squared errors over positions 1.. of a window; with `dy`, also
    /// writes its gradient (2 (y - t), zero at position 0).
    fn sse(&self, y: &Tensor, t: &Buf, dy: Option<&Buf>) -> R<f64> {
        let dev = self.dev;
        let d = self.cfg.d;
        let n = y.n() - d;
        let loss = dev.zeros(1)?;
        let scratch;
        let out = match dy {
            Some(b) => {
                dev.fill(b, 0.0)?;
                b.ptr
            }
            None => {
                scratch = dev.alloc(y.n())?;
                scratch.ptr
            }
        };
        let off = (4 * d) as u64;
        dev.launch(
            "k_mse",
            (n.div_ceil(256).min(1024) as u32, 1, 1),
            256,
            &[A::P(y.ptr() + off), A::P(t.ptr + off), A::P(out + off), A::L(n as i64), A::F(2.0), A::P(loss.ptr)],
        )?;
        Ok(loss.read()?[0] as f64)
    }

    /// Gradient check of layer `l` on one window of `ctx` tokens: for each parameter
    /// group, the analytic directional derivative along the gradient (|g|^2) against
    /// central differences of the error.
    pub fn check(&self, text: &str, l: usize, ctx: usize) -> R<()> {
        let dev = self.dev;
        let (d, s) = (self.cfg.d, ctx);
        let tk = Tokenizer::from_gguf(&self.g)?;
        let toks = tk.encode(text);
        let et = self.g.need("token_embd.weight")?;
        let mut x = vec![0f32; s * d];
        for i in 0..s {
            let id = if i == 0 { tk.bos } else { toks[toks.len() - s + i] };
            let raw = self.g.read_rows(et, id as u64, id as u64 + 1)?;
            gguf::dequant(et.ty, &raw, d, &mut x[i * d..(i + 1) * d])?;
        }
        let mut cur = Tensor::new(dev.upload(&x)?, s, d, false);
        for j in 0..l {
            let mut tp = Tape::new(dev, false);
            cur = self.teacher_fwd(&mut tp, &cur, &teacher(dev, &self.g, j)?, s)?;
        }
        let tw = teacher(dev, &self.g, l)?;
        let tgt = {
            let mut tp = Tape::new(dev, false);
            let t = self.teacher_fwd(&mut tp, &cur, &tw, s)?;
            Rc::new(dev.upload(&t.read()?)?)
        };
        let blk = self.read_block(l)?;
        let mats = self.block_mats(&blk, l);
        let sw = self.student(&blk, &mats, l)?;
        let dy = Rc::new(dev.alloc(s * d)?);
        let mut tp = Tape::new(dev, true);
        let y = self.student_fwd(&mut tp, &cur, &sw, s)?;
        let e0 = self.sse(&y, &tgt, Some(&dy))?;
        let g = tp.backward_from(&y, dy.clone())?;
        drop((tp, y));
        let groups: Vec<(&str, &Tensor)> =
            vec![("qkv scales", &sw.m[0].scales), ("wo scales", &sw.m[1].scales), ("gate/up scales", &sw.m[2].scales), ("down scales", &sw.m[3].scales), ("attn norm", &sw.an), ("ffn norm", &sw.fnorm)];
        eprintln!("layer {l}, {s} tokens: error {e0:.6e}");
        for (name, t) in groups {
            let gv = g.get(t).ok_or(format!("{name}: no gradient"))?.read()?;
            let th = t.read()?;
            let g2: f64 = gv.iter().map(|&v| v as f64 * v as f64).sum();
            if g2 == 0.0 {
                eprintln!("  {name:15} zero gradient");
                continue;
            }
            let tn: f64 = th.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            let eps = 1e-3 * tn / g2.sqrt();
            let f = |sg: f64| -> R<f64> {
                let p: Vec<f32> = th.iter().zip(&gv).map(|(&a, &b)| (a as f64 + sg * eps * b as f64) as f32).collect();
                t.buf.write(&p)?;
                let mut tp = Tape::new(dev, false);
                let y = self.student_fwd(&mut tp, &cur, &sw, s)?;
                self.sse(&y, &tgt, None)
            };
            let (ep, em) = (f(1.0)?, f(-1.0)?);
            t.buf.write(&th)?;
            let num = (ep - em) / (2.0 * eps);
            eprintln!("  {name:15} analytic {g2:.6e}  numeric {num:.6e}  ratio {:.5}", num / g2);
        }
        Ok(())
    }

    /// Tune every layer; write the result to `out` (a copy of the input file with
    /// new scales and norms).
    pub fn run(&self, wq_path: &str, text: &str, out: &str, o: &QftOpts) -> R<()> {
        let dev = self.dev;
        let c = &self.cfg;
        let (d, s) = (c.d, o.ctx);
        let tk = Tokenizer::from_gguf(&self.g)?;
        let toks = tk.encode(text);
        if toks.len() < o.windows * s {
            return Err(format!("calibration text has {} tokens, {} needed", toks.len(), o.windows * s));
        }
        let wins: Vec<Vec<u32>> = (0..o.windows)
            .map(|i| {
                let e = toks.len() - i * s;
                let mut w = toks[e - s..e].to_vec();
                w[0] = tk.bos;
                w
            })
            .collect();
        std::fs::copy(wq_path, out).map_err(|e| format!("{out}: {e}"))?;
        let of = std::fs::OpenOptions::new().write(true).open(out).map_err(|e| format!("{out}: {e}"))?;
        // the two streams, host f32 (windows x s x d)
        let et = self.g.need("token_embd.weight")?;
        let mut xt: Vec<Vec<f32>> = Vec::new();
        for w in &wins {
            let mut x = vec![0f32; s * d];
            for (i, &id) in w.iter().enumerate() {
                let raw = self.g.read_rows(et, id as u64, id as u64 + 1)?;
                gguf::dequant(et.ty, &raw, d, &mut x[i * d..(i + 1) * d])?;
            }
            xt.push(x);
        }
        let mut xs = xt.clone();
        let opt = AdamW { wd: 0.0, eps: 1e-30, clip: 0.0, ..Default::default() };
        let gn = dev.zeros(1)?;
        let mut rng = Rng::new(7);
        let t0 = Instant::now();
        let (mut tot0, mut tot1) = (0f64, 0f64);
        for l in 0..o.layers.min(c.n_layer) {
            let tl = Instant::now();
            let tw = teacher(dev, &self.g, l)?;
            let mut blk = self.read_block(l)?;
            let mats = self.block_mats(&blk, l);
            let sw = self.student(&blk, &mats, l)?;
            let (offs, na, nf) = engine::block_offsets(c, self.hdr.layer_bits(l), self.hdr.gs);
            // targets: the teacher's next stream
            for x in xt.iter_mut() {
                let mut tp = Tape::new(dev, false);
                let xin = Tensor::new(dev.upload(x)?, s, d, false);
                *x = self.teacher_fwd(&mut tp, &xin, &tw, s)?.read()?;
            }
            drop(tw);
            let err = |sw: &Student| -> R<f64> {
                let mut e = 0f64;
                for (x, t) in xs.iter().zip(&xt) {
                    let mut tp = Tape::new(dev, false);
                    let xin = Tensor::new(dev.upload(x)?, s, d, false);
                    let y = self.student_fwd(&mut tp, &xin, sw, s)?;
                    e += self.sse(&y, &dev.upload(t)?, None)?;
                }
                Ok(e)
            };
            let e0 = err(&sw)?;
            // parameter groups, each with its learning rate
            let mut groups: Vec<(Param, f32)> = Vec::new();
            for (i, m) in sw.m.iter().enumerate() {
                let v = m.scales.read()?;
                let mean = v.iter().map(|x| x.abs() as f64).sum::<f64>() / v.len() as f64;
                groups.push((Param::new(dev, &format!("s{i}"), m.scales.clone(), false)?, o.lr * mean as f32));
            }
            if o.norms {
                for (i, t) in [&sw.an, &sw.fnorm].into_iter().enumerate() {
                    let v = t.read()?;
                    let mean = v.iter().map(|x| x.abs() as f64).sum::<f64>() / v.len() as f64;
                    groups.push((Param::new(dev, &format!("n{i}"), t.clone(), false)?, o.lr * mean as f32));
                }
            }
            let steps = o.epochs * o.windows;
            let dy = Rc::new(dev.alloc(s * d)?);
            let mut st = 0;
            for _ in 0..o.epochs {
                let mut ord: Vec<usize> = (0..o.windows).collect();
                for i in (1..ord.len()).rev() {
                    ord.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                }
                for &wi in &ord {
                    let mut tp = Tape::new(dev, true);
                    let xin = Tensor::new(dev.upload(&xs[wi])?, s, d, false);
                    let y = self.student_fwd(&mut tp, &xin, &sw, s)?;
                    let tb = dev.upload(&xt[wi])?;
                    self.sse(&y, &tb, Some(&dy))?;
                    let g = tp.backward_from(&y, dy.clone())?;
                    st += 1;
                    // linear decay to 10%
                    let f = 1.0 - 0.9 * (st - 1) as f32 / steps.max(1) as f32;
                    for (p, lr) in &groups {
                        adam_step(dev, std::slice::from_ref(p), &g, &opt, lr * f, st, &gn)?;
                    }
                }
            }
            let e1 = err(&sw)?;
            tot0 += e0;
            tot1 += e1;
            // advance the student's stream with the tuned layer
            for x in xs.iter_mut() {
                let mut tp = Tape::new(dev, false);
                let xin = Tensor::new(dev.upload(x)?, s, d, false);
                *x = self.student_fwd(&mut tp, &xin, &sw, s)?.read()?;
            }
            // write the scales and norms back
            for (i, m) in sw.m.iter().enumerate() {
                let sc: Vec<u16> = m.scales.read()?.iter().map(|&v| super::gguf_write::f32_to_f16(v)).collect();
                let wm = WqMat { rows: mats[i].rows, k: mats[i].k, bits: mats[i].bits, gs: mats[i].gs, codes: mats[i].codes.clone(), scales: sc };
                let (_, sd) = wm.to_mma();
                let so = offs[i].1;
                for (j, h) in sd.iter().enumerate() {
                    blk[so + 2 * j..so + 2 * j + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            for (o_, t) in [(na, &sw.an), (nf, &sw.fnorm)] {
                for (j, v) in t.read()?.iter().enumerate() {
                    blk[o_ + 4 * j..o_ + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            of.write_all_at(&blk, self.hdr.layer_span(c, l).0 as u64).map_err(|e| format!("{out}: {e}"))?;
            eprintln!(
                "layer {l:2}: error {:.4e} -> {:.4e} ({:+.1}%)  {:.1} s  [{:.1} min, device peak {:.2} GB]",
                e0,
                e1,
                100.0 * (e1 / e0 - 1.0),
                tl.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64() / 60.0,
                dev.peak.get() as f64 / 1e9
            );
        }
        eprintln!("all layers: error {:.4e} -> {:.4e} ({:+.1}%); wrote {out}", tot0, tot1, 100.0 * (tot1 / tot0 - 1.0));
        Ok(())
    }

    /// The tunable state of layer l for `run_kl`: codes bit-packed on the device
    /// (all 32 layers must fit), scales and norms as parameters.
    fn kl_layer(&self, l: usize, lr: f32, norms: bool) -> R<KlLayer> {
        let dev = self.dev;
        let blk = self.read_block(l)?;
        let mats = self.block_mats(&blk, l);
        let (_, na, nf) = engine::block_offsets(&self.cfg, self.hdr.layer_bits(l), self.hdr.gs);
        let d = self.cfg.d;
        let f32s = |o: usize| -> Vec<f32> { blk[o..o + 4 * d].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let mean_abs = |v: &[f32]| (v.iter().map(|x| x.abs() as f64).sum::<f64>() / v.len() as f64) as f32;
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let mut params = Vec::new();
        for (i, m) in mats.iter().enumerate() {
            let words = super::qkl::pack_codes(&m.codes, m.bits);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            packed.push(dev.upload_bytes(&bytes)?);
            let sc: Vec<f32> = m.scales.iter().map(|&h| gguf::f16_to_f32(h)).collect();
            let t = Tensor::new(dev.upload(&sc)?, m.rows, m.k / m.gs, true);
            params.push((Param::new(dev, &format!("l{l}.s{i}"), t.clone(), false)?, lr * mean_abs(&sc)));
            scales.push(t);
        }
        let an = f32s(na);
        let fnorm = f32s(nf);
        let an_t = Tensor::new(dev.upload(&an)?, 1, d, norms);
        let fn_t = Tensor::new(dev.upload(&fnorm)?, 1, d, norms);
        if norms {
            params.push((Param::new(dev, &format!("l{l}.an"), an_t.clone(), false)?, lr * mean_abs(&an)));
            params.push((Param::new(dev, &format!("l{l}.fn"), fn_t.clone(), false)?, lr * mean_abs(&fnorm)));
        }
        Ok(KlLayer {
            packed: packed.try_into().map_err(|_| "four matrices")?,
            bits: [mats[0].bits, mats[1].bits, mats[2].bits, mats[3].bits],
            dims: [(mats[0].rows, mats[0].k), (mats[1].rows, mats[1].k), (mats[2].rows, mats[2].k), (mats[3].rows, mats[3].k)],
            scales: scales.try_into().map_err(|_| "four matrices")?,
            an: an_t,
            fnorm: fn_t,
            params,
        })
    }

    /// The layer as a `Student` (codes unpacked into fresh device buffers, which the
    /// tape keeps alive while it needs them).
    fn kl_student(&self, ly: &KlLayer) -> R<Student> {
        let dev = self.dev;
        let mut ms = Vec::new();
        for i in 0..4 {
            let (rows, k) = ly.dims[i];
            let codes = dev.alloc((rows * k).div_ceil(4))?;
            super::qkl::unpack_codes(dev, &ly.packed[i], rows * k, ly.bits[i], &codes)?;
            let cb = dev.upload(&lm::wq_codebook(ly.bits[i], self.hdr.uniform))?;
            ms.push(Rc::new(WqT { codes, scales: ly.scales[i].clone(), cb, rows, k, gs: self.hdr.gs }));
        }
        Ok(Student { an: ly.an.clone(), fnorm: ly.fnorm.clone(), m: ms.try_into().map_err(|_| "four matrices")? })
    }

    /// Token embeddings of a window (host, s x d).
    fn embed(&self, w: &[u32]) -> R<Vec<f32>> {
        let d = self.cfg.d;
        let et = self.g.need("token_embd.weight")?;
        let mut x = vec![0f32; w.len() * d];
        for (i, &id) in w.iter().enumerate() {
            let raw = self.g.read_rows(et, id as u64, id as u64 + 1)?;
            gguf::dequant(et.ty, &raw, d, &mut x[i * d..(i + 1) * d])?;
        }
        Ok(x)
    }

    /// The KL from the teacher over a window (mean over the positions with a teacher
    /// distribution) and, with `on_grad`, the gradients of each layer's parameters,
    /// handed to it layer by layer from the last (training applies Adam there, right
    /// after the layer's backward).  Layers are recomputed one at a time on the
    /// backward (only their inputs are kept, on the host).
    fn kl_window(&self, layers: &[KlLayer], head: &KlHead, w: &[u32], t: &DevTeacher, on_grad: Option<&mut dyn FnMut(usize, &Grads) -> R<()>>) -> R<f64> {
        let dev = self.dev;
        let c = &self.cfg;
        let (d, s) = (c.d, w.len());
        let train = on_grad.is_some();
        let mut xs: Vec<Vec<f32>> = Vec::new();
        let mut x = self.embed(w)?;
        for ly in layers {
            let st = self.kl_student(ly)?;
            let mut tp = Tape::new(dev, false);
            let xin = Tensor::new(dev.upload(&x)?, s, d, false);
            let y = self.student_fwd(&mut tp, &xin, &st, s)?.read()?;
            if train {
                xs.push(std::mem::replace(&mut x, y));
            } else {
                x = y;
            }
        }
        // the output layer in row chunks (the logits of a whole window would not fit)
        let loss = dev.zeros(2)?;
        let mut dxl = if train { vec![0f32; s * d] } else { Vec::new() };
        let wgt = 1.0 / t.count.max(1) as f32;
        for r0 in (0..s).step_by(head.chunk) {
            let rows = head.chunk.min(s - r0);
            let xc = Tensor::new(dev.upload(&x[r0 * d..(r0 + rows) * d])?, rows, d, train);
            let mut tp = Tape::new(dev, train);
            let hn = tp.rms(&xc, &head.norm, c.eps)?;
            let lg = tp.linear(&hn, &head.w)?;
            let k = t.k;
            super::qkl::kl_topk(dev, lg.ptr(), rows, c.vocab, t.idx.ptr + (4 * r0 * k) as u64, t.lp.ptr + (4 * r0 * k) as u64, t.tail.ptr + (4 * r0) as u64, k, wgt, &loss)?;
            if train {
                // k_kl_topk left d KL / d logits in the logits' buffer
                let g = tp.backward_from(&lg, lg.buf.clone())?;
                let gx = g.get(&xc).ok_or("no gradient at the output layer's input")?.read()?;
                dxl[r0 * d..(r0 + rows) * d].copy_from_slice(&gx);
            }
        }
        let lv = loss.read()?;
        let kl = lv[0] as f64 / (lv[1] as f64).max(1.0);
        let Some(on_grad) = on_grad else { return Ok(kl) };
        let mut dx = Rc::new(dev.upload(&dxl)?);
        drop(dxl);
        for l in (0..layers.len()).rev() {
            let ly = &layers[l];
            let sw = self.kl_student(ly)?;
            let mut tp = Tape::new(dev, true);
            let xin = Tensor::new(dev.upload(&xs.pop().ok_or("layer inputs")?)?, s, d, l > 0);
            let y = self.student_fwd(&mut tp, &xin, &sw, s)?;
            let mut g = tp.backward_from(&y, dx)?;
            on_grad(l, &g)?;
            if l == 0 {
                break;
            }
            dx = g.map.remove(&xin.id).ok_or("no gradient at a layer input")?;
        }
        Ok(kl)
    }

    /// The output layer, frozen, in f32 (the GGUF's fp16 rows exactly, as the
    /// inference engine's exact output layer) and the final norm.
    fn kl_head(&self, chunk: usize) -> R<KlHead> {
        let (c, dev) = (&self.cfg, self.dev);
        let ht = self.g.tensor("output.weight").unwrap_or(self.g.need("token_embd.weight")?).clone();
        let raw = self.g.read(&ht)?;
        let mut v = vec![0f32; c.vocab * c.d];
        gguf::dequant(ht.ty, &raw, v.len(), &mut v)?;
        Ok(KlHead { w: Tensor::new(dev.upload(&v)?, c.vocab, c.d, false), norm: vec_f32(dev, &self.g, "output_norm.weight", false)?, chunk })
    }

    /// Gradient check of the end-to-end KL on the last window of `ctx` tokens: for
    /// the parameter groups of the layers in `check`, the analytic directional
    /// derivative along the gradient (|g|^2) against central differences.
    pub fn check_kl(&self, gguf_path: &str, text: &str, ctx: usize, k: usize, check: &[usize], rel: &[f64]) -> R<()> {
        let dev = self.dev;
        let tk = Tokenizer::from_gguf(&self.g)?;
        let toks = tk.encode(text);
        if ctx < 2 || toks.len() < ctx {
            return Err(format!("--ctx {ctx}: needs 2 <= ctx <= {} (the text's tokens)", toks.len()));
        }
        let mut w = toks[toks.len() - ctx..].to_vec();
        w[0] = tk.bos;
        let teach = kl_teacher(gguf_path, std::slice::from_ref(&w), k)?;
        let t = DevTeacher::new(dev, &teach[0], ctx)?;
        let head = self.kl_head(64)?;
        let layers: Vec<KlLayer> = (0..self.cfg.n_layer).map(|l| self.kl_layer(l, 1.0, true)).collect::<R<_>>()?;
        let mut saved: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        let mut keep = |l: usize, g: &Grads| -> R<()> {
            if check.contains(&l) {
                for (pi, (p, _)) in layers[l].params.iter().enumerate() {
                    saved.push((l, pi, g.get(&p.t).ok_or(format!("layer {l}: no gradient for {}", p.name))?.read()?));
                }
            }
            Ok(())
        };
        let e0 = self.kl_window(&layers, &head, &w, &t, Some(&mut keep))?;
        eprintln!("{ctx} tokens: kl {e0:.6e}");
        for (l, pi, gv) in &saved {
            let p = &layers[*l].params[*pi].0;
            let th = p.t.read()?;
            let g2: f64 = gv.iter().map(|&v| v as f64 * v as f64).sum();
            if g2 == 0.0 {
                eprintln!("  {:10} zero gradient", p.name);
                continue;
            }
            let tn: f64 = th.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            // the step along g relative to |theta|; the largest change of one element
            // relative to its own size is shown too (a gradient concentrated on a few
            // elements moves them far even when the step is small overall)
            for &r in rel {
                let eps = r * tn / g2.sqrt();
                let worst = th.iter().zip(gv).map(|(&a, &b)| (eps * b as f64).abs() / (a as f64).abs().max(1e-30)).fold(0f64, f64::max);
                let f = |sg: f64| -> R<f64> {
                    let q: Vec<f32> = th.iter().zip(gv).map(|(&a, &b)| (a as f64 + sg * eps * b as f64) as f32).collect();
                    p.t.buf.write(&q)?;
                    self.kl_window(&layers, &head, &w, &t, None)
                };
                let (ep, em) = (f(1.0)?, f(-1.0)?);
                p.t.buf.write(&th)?;
                let num = (ep - em) / (2.0 * eps);
                eprintln!("  {:10} step {r:.0e}: analytic {g2:.6e}  numeric {num:.6e}  ratio {:.5}  (largest relative change {worst:.2e})", p.name, num / g2);
            }
        }
        Ok(())
    }

    /// End-to-end tuning of the scales and norms of every layer against the Q4_0
    /// model's output distribution (the KL from its top-k, as `fpt-llm ppl
    /// --teacher-k` measures it), starting from `wq_path` (e.g. the output of `run`).
    /// The teacher runs first on the inference engine and is freed before the student
    /// is loaded.  Validation windows (as `fpt-llm ppl --skip` cuts them) pick the
    /// best point; their scales are written to `out`.
    pub fn run_kl(&self, gguf_path: &str, wq_path: &str, text: &str, out: &str, o: &QftKlOpts) -> R<()> {
        let dev = self.dev;
        let c = &self.cfg;
        let s = o.ctx;
        let tk = Tokenizer::from_gguf(&self.g)?;
        let toks = tk.encode(text);
        if s < 2 || o.windows == 0 || o.val_windows == 0 || o.epochs == 0 {
            return Err("qft-kl needs ctx >= 2 and at least one calibration window, validation window and epoch".into());
        }
        if std::fs::canonicalize(out).ok() == Some(std::fs::canonicalize(wq_path).map_err(|e| format!("{wq_path}: {e}"))?) {
            return Err(format!("{out}: the output must not be the input file"));
        }
        if toks.len() < (o.windows + o.val_skip + o.val_windows) * s {
            return Err(format!("text has {} tokens, too few for {} + {} windows after skipping {}", toks.len(), o.windows, o.val_windows, o.val_skip));
        }
        // calibration windows from the end (like `run` and the GPTQ calibration),
        // validation windows from the start after val_skip (like `ppl --skip`)
        let mut wins: Vec<Vec<u32>> = (0..o.windows).map(|i| toks[toks.len() - (i + 1) * s..toks.len() - i * s].to_vec()).collect();
        wins.extend((0..o.val_windows).map(|i| toks[(o.val_skip + i) * s..(o.val_skip + i + 1) * s].to_vec()));
        for w in wins.iter_mut() {
            w[0] = tk.bos;
        }
        if (o.val_skip + o.val_windows) * s > toks.len() - o.windows * s {
            return Err("validation windows overlap the calibration windows".into());
        }
        let t0 = Instant::now();
        let teach = kl_teacher(gguf_path, &wins, o.k)?;
        let head = self.kl_head(o.chunk)?;
        let mut layers = Vec::new();
        for l in 0..c.n_layer {
            layers.push(self.kl_layer(l, o.lr, o.norms)?);
        }
        eprintln!("student loaded ({:.1} s, device {:.2} GB)", t0.elapsed().as_secs_f64(), dev.live.get() as f64 / 1e9);
        let dt: Vec<DevTeacher> = teach.iter().map(|t| DevTeacher::new(dev, t, s)).collect::<R<_>>()?;
        drop(teach);
        let (cal, val) = dt.split_at(o.windows);
        let (cw, vw) = wins.split_at(o.windows);
        let val_kl = |layers: &[KlLayer]| -> R<f64> {
            let mut e = 0f64;
            for (w, t) in vw.iter().zip(val) {
                e += self.kl_window(layers, &head, w, t, None)?;
            }
            Ok(e / vw.len().max(1) as f64)
        };
        let snapshot = |layers: &[KlLayer]| -> R<Vec<Vec<Vec<f32>>>> {
            layers.iter().map(|ly| ly.scales.iter().chain([&ly.an, &ly.fnorm]).map(|t| t.read()).collect()).collect()
        };
        let mut best = (val_kl(&layers)?, 0usize);
        let mut best_state = snapshot(&layers)?;
        eprintln!("[{:6.1} s] step 0: validation kl {:.5}  (device peak {:.2} GB)", t0.elapsed().as_secs_f64(), best.0, dev.peak.get() as f64 / 1e9);
        // eps well above the fp32 range where g^2 underflows (|g| < ~1e-22), where 1e-30
        // would turn a tiny gradient into a huge step
        let opt = AdamW { wd: 0.0, eps: 1e-20, clip: 0.0, ..Default::default() };
        let gn = dev.zeros(1)?;
        let mut rng = Rng::new(11);
        let steps = o.epochs * o.windows;
        let mut st = 0;
        let (mut run_kl, mut run_n) = (0f64, 0usize);
        for ep in 0..o.epochs {
            let mut ord: Vec<usize> = (0..o.windows).collect();
            for i in (1..ord.len()).rev() {
                ord.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            for &wi in &ord {
                st += 1;
                // linear warm-up over the first 4 steps, then linear decay to 10%
                let f = (st as f32 / 4.0).min(1.0) * (1.0 - 0.9 * (st - 1) as f32 / steps.max(1) as f32);
                let mut apply = |l: usize, g: &Grads| -> R<()> {
                    for (p, plr) in &layers[l].params {
                        adam_step(dev, std::slice::from_ref(p), g, &opt, plr * f, st, &gn)?;
                    }
                    Ok(())
                };
                run_kl += self.kl_window(&layers, &head, &cw[wi], &cal[wi], Some(&mut apply))?;
                run_n += 1;
                if st % o.eval_every == 0 || st == steps {
                    let v = val_kl(&layers)?;
                    let mark = if v < best.0 { "  *" } else { "" };
                    eprintln!(
                        "[{:6.1} s] step {st} (epoch {}): train kl {:.5}, validation kl {v:.5}{mark}  (device peak {:.2} GB)",
                        t0.elapsed().as_secs_f64(),
                        ep + 1,
                        run_kl / run_n.max(1) as f64,
                        dev.peak.get() as f64 / 1e9
                    );
                    (run_kl, run_n) = (0.0, 0);
                    if v < best.0 {
                        best = (v, st);
                        best_state = snapshot(&layers)?;
                    }
                }
            }
        }
        // write the best point's scales and norms into a copy of the input file
        std::fs::copy(wq_path, out).map_err(|e| format!("{out}: {e}"))?;
        let of = std::fs::OpenOptions::new().write(true).open(out).map_err(|e| format!("{out}: {e}"))?;
        for (l, stt) in best_state.iter().enumerate() {
            let mut blk = self.read_block(l)?;
            let mats = self.block_mats(&blk, l);
            let (offs, na, nf) = engine::block_offsets(c, self.hdr.layer_bits(l), self.hdr.gs);
            for (i, m) in mats.iter().enumerate() {
                let sc: Vec<u16> = stt[i].iter().map(|&v| super::gguf_write::f32_to_f16(v)).collect();
                let wm = WqMat { rows: m.rows, k: m.k, bits: m.bits, gs: m.gs, codes: m.codes.clone(), scales: sc };
                let (_, sd) = wm.to_mma();
                for (j, h) in sd.iter().enumerate() {
                    blk[offs[i].1 + 2 * j..offs[i].1 + 2 * j + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            for (o_, v) in [(na, &stt[4]), (nf, &stt[5])] {
                for (j, x) in v.iter().enumerate() {
                    blk[o_ + 4 * j..o_ + 4 * j + 4].copy_from_slice(&x.to_le_bytes());
                }
            }
            of.write_all_at(&blk, self.hdr.layer_span(c, l).0 as u64).map_err(|e| format!("{out}: {e}"))?;
        }
        eprintln!("best validation kl {:.5} at step {} ({:.1} min); wrote {out}", best.0, best.1, t0.elapsed().as_secs_f64() / 60.0);
        Ok(())
    }
}

/// The Q4_0 model's top-k distributions over the windows, on the inference engine
/// (freed before returning, so the student can take the device).
fn kl_teacher(gguf_path: &str, wins: &[Vec<u32>], k: usize) -> R<Vec<engine::Teacher>> {
    let t0 = Instant::now();
    let s = wins.iter().map(Vec::len).max().unwrap_or(0);
    let to = engine::LlmOptions { max_ctx: s + 64, lm: engine::LmMode::Exact, ppl: true, ppl_dump: true, ..Default::default() };
    let eng = engine::LlmEngine::load(gguf_path, &to)?;
    let teach = wins.iter().map(|w| eng.teacher_topk(w, k)).collect::<R<Vec<_>>>()?;
    let rest: f64 = teach.iter().flat_map(|t| t.tail.iter()).map(|&x| (x as f64).exp()).sum::<f64>() / teach.iter().map(|t| t.tail.len()).sum::<usize>().max(1) as f64;
    eprintln!("teacher: top {k} of the Q4_0 model on {} windows ({:.1} s), mean mass outside {rest:.4}", wins.len(), t0.elapsed().as_secs_f64());
    Ok(teach)
}

pub struct QftKlOpts {
    /// calibration windows (from the end of the text)
    pub windows: usize,
    pub ctx: usize,
    pub epochs: usize,
    /// learning rate relative to the mean magnitude of each tensor
    pub lr: f32,
    pub norms: bool,
    /// the teacher's top k
    pub k: usize,
    /// validation windows: val_windows windows after the first val_skip (as `fpt-llm
    /// ppl --skip` cuts them)
    pub val_skip: usize,
    pub val_windows: usize,
    pub eval_every: usize,
    /// rows of the output layer per chunk
    pub chunk: usize,
}

struct KlLayer {
    packed: [Buf; 4],
    bits: [u32; 4],
    /// (rows, k) of qkv, wo, gate/up, down
    dims: [(usize, usize); 4],
    scales: [Tensor; 4],
    an: Tensor,
    fnorm: Tensor,
    /// each with its learning rate (before the schedule)
    params: Vec<(Param, f32)>,
}

struct KlHead {
    w: Tensor,
    norm: Tensor,
    chunk: usize,
}

/// A window's teacher distributions on the device, one row per position (the last
/// position, which predicts nothing, masked with id -1).
struct DevTeacher {
    k: usize,
    idx: super::dev::IBuf,
    lp: Buf,
    tail: Buf,
    /// positions with a distribution
    count: usize,
}

impl DevTeacher {
    fn new(dev: &'static Dev, t: &engine::Teacher, s: usize) -> R<DevTeacher> {
        let (k, n) = (t.k, t.tail.len());
        if n + 1 != s || t.idx.len() != n * k || t.lp.len() != n * k {
            return Err(format!("teacher of {n} positions for a window of {s}"));
        }
        let mut idx = t.idx.clone();
        idx.resize(s * k, -1);
        let mut lp = t.lp.clone();
        lp.resize(s * k, 0.0);
        let mut tail = t.tail.clone();
        tail.push(-1e30);
        Ok(DevTeacher { k, idx: dev.upload_i32(&idx)?, lp: dev.upload(&lp)?, tail: dev.upload(&tail)?, count: n })
    }
}
