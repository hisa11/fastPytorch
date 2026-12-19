//! LoRA fine-tuning of a Llama GGUF model whose weights stay frozen in Q4_0 on the
//! device (the GEMMs read the 4-bit blocks directly), with activation
//! checkpointing: the forward keeps only each layer's input, and the backward
//! recomputes one layer at a time on a recording tape.
//!
//! Adapters on every projection (q, k, v, o, gate|up, down):
//!   y = x W^T + scale (x A^T) B^T,   A: r x in (random), B: out x r (zero)

use super::autograd::{Grads, QW, Tape, Tensor};
use super::dev::{Buf, Dev};
use super::model::{AdamW, Param, adam_step};
use crate::llm::gguf::{self, Gguf};
use crate::llm::model::LlmConfig;
use crate::llm::tokenizer::Tokenizer;
use crate::rng::Rng;
use std::io::{Read, Write};
use std::rc::Rc;

type R<T> = Result<T, String>;

struct Layer {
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

/// Adapter targets of a layer: (name, out, in).
fn targets(c: &LlmConfig) -> [(&'static str, usize, usize); 6] {
    [("q", c.nq(), c.d), ("k", c.nkv(), c.d), ("v", c.nkv(), c.d), ("o", c.d, c.nq()), ("gu", 2 * c.ffn, c.d), ("dn", c.d, c.ffn)]
}

pub struct LoraModel {
    pub cfg: LlmConfig,
    pub dev: &'static Dev,
    pub tok: Tokenizer,
    g: Gguf,
    layers: Vec<Layer>,
    norm: Tensor,
    head: Rc<QW>,
    /// FPT_LORA_F32HEAD: the output layer in f32 instead (diagnostics)
    head32: Option<Tensor>,
    invf: Rc<Buf>,
    pub rank: usize,
    pub scale: f32,
    /// per layer, per target: (A, B) as parameters [layer * 6 + target] x 2
    pub params: Vec<Param>,
    pub step: usize,
    gn: Buf,
    /// device bytes of the frozen model
    pub base_bytes: usize,
}

/// GGUF Q4_0 blocks of a row-major matrix (ggml reference rounding).
pub fn quant_q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; x.len() / 32 * 18];
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let per = (x.len() / 32).div_ceil(nt);
    std::thread::scope(|sc| {
        for (oc, xc) in out.chunks_mut(per * 18).zip(x.chunks(per * 32)) {
            sc.spawn(move || {
                for (o, b) in oc.chunks_mut(18).zip(xc.chunks(32)) {
                    let mut amax = 0f32;
                    let mut mx = 0f32;
                    for &v in b {
                        if v.abs() > amax {
                            amax = v.abs();
                            mx = v;
                        }
                    }
                    let d = mx / -8.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    o[..2].copy_from_slice(&super::gguf_write::f32_to_f16(d).to_le_bytes());
                    for j in 0..16 {
                        let q0 = ((b[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                        let q1 = ((b[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                        o[2 + j] = q0 | (q1 << 4);
                    }
                }
            });
        }
    });
    out
}

impl LoraModel {
    /// Load the frozen model (layer matrices must be Q4_0; the output layer is
    /// quantised to Q4_0 here) and create rank-r adapters.
    pub fn load(dev: &'static Dev, path: &str, rank: usize, alpha: f32, seed: u64) -> R<LoraModel> {
        let g = Gguf::open(path)?;
        let cfg = LlmConfig::from_gguf(&g)?;
        let tok = Tokenizer::from_gguf(&g)?;
        let mut base_bytes = 0;
        let mut q4 = |name: &str| -> R<Rc<QW>> {
            let t = g.need(name)?;
            if t.ty != gguf::Q4_0 {
                return Err(format!("{name}: {} (LoRA needs Q4_0 layer matrices)", t.type_name()));
            }
            let raw = g.read(t)?;
            base_bytes += raw.len();
            Ok(Rc::new(QW::new(dev, &raw, t.dims[1] as usize, t.dims[0] as usize)?))
        };
        let vec_f32 = |name: &str| -> R<Tensor> {
            let t = g.need(name)?;
            let raw = g.read(t)?;
            let mut v = vec![0f32; t.numel() as usize];
            gguf::dequant(t.ty, &raw, v.len(), &mut v)?;
            Ok(Tensor::new(dev.upload(&v)?, 1, v.len(), false))
        };
        let mut layers = Vec::new();
        for l in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{l}.{s}.weight");
            layers.push(Layer {
                an: vec_f32(&b("attn_norm"))?,
                fnorm: vec_f32(&b("ffn_norm"))?,
                q: q4(&b("attn_q"))?,
                k: q4(&b("attn_k"))?,
                v: q4(&b("attn_v"))?,
                o: q4(&b("attn_output"))?,
                gate: q4(&b("ffn_gate"))?,
                up: q4(&b("ffn_up"))?,
                down: q4(&b("ffn_down"))?,
            });
        }
        let norm = vec_f32("output_norm.weight")?;
        let ht = g.tensor("output.weight").unwrap_or(g.need("token_embd.weight")?).clone();
        let head32 = if std::env::var("FPT_LORA_F32HEAD").is_ok() {
            let raw = g.read(&ht)?;
            let mut v = vec![0f32; cfg.vocab * cfg.d];
            gguf::dequant(ht.ty, &raw, v.len(), &mut v)?;
            eprintln!("output layer {} kept in f32", ht.type_name());
            Some(Tensor::new(dev.upload(&v)?, cfg.vocab, cfg.d, false))
        } else {
            None
        };
        let head = if ht.ty == gguf::Q4_0 {
            Rc::new(QW::new(dev, &g.read(&ht)?, cfg.vocab, cfg.d)?)
        } else {
            let raw = g.read(&ht)?;
            let mut v = vec![0f32; cfg.vocab * cfg.d];
            gguf::dequant(ht.ty, &raw, v.len(), &mut v)?;
            Rc::new(QW::new(dev, &quant_q4_0(&v), cfg.vocab, cfg.d)?)
        };
        base_bytes += head.rows * head.cols / 32 * 18;
        let invf = Rc::new(dev.upload(&cfg.inv_freq)?);
        let mut rng = Rng::new(seed);
        let mut params = Vec::new();
        for l in 0..cfg.n_layer {
            for (name, out, inp) in targets(&cfg) {
                let a = Tensor::new(dev.upload(&rng.vec(rank * inp, 1.0 / (inp as f32).sqrt()))?, rank, inp, true);
                let b = Tensor::new(dev.zeros(out * rank)?, out, rank, true);
                params.push(Param::new(dev, &format!("l{l}.{name}.a"), a, false)?);
                params.push(Param::new(dev, &format!("l{l}.{name}.b"), b, false)?);
            }
        }
        Ok(LoraModel { cfg, dev, tok, g, layers, norm, head, head32, invf, rank, scale: alpha / rank as f32, params, step: 0, gn: dev.zeros(1)?, base_bytes })
    }

    pub fn lora_params(&self) -> usize {
        self.params.iter().map(|p| p.t.n()).sum()
    }

    /// x W^T plus the adapter of (layer, target).
    fn proj(&self, tp: &mut Tape, x: &Tensor, l: usize, ti: usize, ws: &[&Rc<QW>], adapt: bool) -> R<Tensor> {
        let base = tp.linear_q(x, ws)?;
        if !adapt {
            return Ok(base);
        }
        let i = 2 * (l * 6 + ti);
        let t = tp.linear(x, &self.params[i].t)?;
        let u = tp.linear(&t, &self.params[i + 1].t)?;
        tp.add_scaled(&base, &u, self.scale)
    }

    fn layer(&self, tp: &mut Tape, x: &Tensor, l: usize, b: usize, s: usize, adapt: bool) -> R<Tensor> {
        let c = &self.cfg;
        let w = &self.layers[l];
        let h = tp.rms(x, &w.an, c.eps)?;
        let q = self.proj(tp, &h, l, 0, &[&w.q], adapt)?;
        let k = self.proj(tp, &h, l, 1, &[&w.k], adapt)?;
        let v = self.proj(tp, &h, l, 2, &[&w.v], adapt)?;
        let q = tp.rope_f(&q, c.n_head, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let k = tp.rope_f(&k, c.n_kv, c.hd, s, 0, c.rope_base as f32, Some(&self.invf))?;
        let a = tp.attn(&q, &k, &v, b, s, c.n_head, c.n_kv, c.hd)?;
        let o = self.proj(tp, &a, l, 3, &[&w.o], adapt)?;
        let x = tp.add(x, &o)?;
        let h = tp.rms(&x, &w.fnorm, c.eps)?;
        let gu = self.proj(tp, &h, l, 4, &[&w.gate, &w.up], adapt)?;
        let f = tp.swiglu(&gu)?;
        let o = self.proj(tp, &f, l, 5, &[&w.down], adapt)?;
        tp.add(&x, &o)
    }

    fn embed(&self, ids: &[i32]) -> R<Tensor> {
        let t = self.g.need("token_embd.weight")?;
        let d = self.cfg.d;
        let mut x = vec![0f32; ids.len() * d];
        for (i, &id) in ids.iter().enumerate() {
            let raw = self.g.read_rows(t, id as u64, id as u64 + 1)?;
            gguf::dequant(t.ty, &raw, d, &mut x[i * d..(i + 1) * d])?;
        }
        Ok(Tensor::new(self.dev.upload(&x)?, ids.len(), d, false))
    }

    /// Mean loss over the targets >= 0 of b sequences of s tokens (`ids`, `tgt`:
    /// b s each), and with `grads` the adapter gradients (layers recomputed one at a
    /// time).  `adapt` = false: the frozen model alone.
    pub fn loss(&self, ids: &[i32], tgt: &[i32], b: usize, s: usize, grads: bool, adapt: bool) -> R<(f32, Option<Grads>)> {
        let dev = self.dev;
        let nl = self.cfg.n_layer;
        let mut xs = vec![self.embed(ids)?];
        for l in 0..nl {
            let mut tp = Tape::new(dev, false);
            let y = self.layer(&mut tp, &xs[l], l, b, s, adapt)?;
            xs.push(y);
        }
        let valid = tgt.iter().filter(|&&t| t >= 0).count();
        let tg = dev.upload_i32(tgt)?;
        let mut tp = Tape::new(dev, grads);
        let xl = xs[nl].leaf(true);
        let hn = tp.rms(&xl, &self.norm, self.cfg.eps)?;
        let lg = match &self.head32 {
            Some(h) => tp.linear(&hn, h)?,
            None => tp.linear_q(&hn, &[&self.head])?,
        };
        let loss = tp.xent(&lg, &tg, valid)?;
        let lv = loss.read()?;
        let lval = lv[0] / lv[1].max(1.0);
        if !grads {
            return Ok((lval, None));
        }
        let mut g = tp.backward(&loss)?;
        let mut dx = g.map.remove(&xl.id).ok_or("no gradient at the last layer")?;
        drop((g, hn, lg, loss, xl));
        let mut all = Grads::default();
        for l in (0..nl).rev() {
            xs.pop();
            let mut tp = Tape::new(dev, true);
            let xin = xs[l].leaf(l > 0);
            let y = self.layer(&mut tp, &xin, l, b, s, true)?;
            let mut gl = tp.backward_from(&y, dx)?;
            for p in &self.params[l * 12..(l + 1) * 12] {
                if let Some(gb) = gl.map.remove(&p.t.id) {
                    all.map.insert(p.t.id, gb);
                }
            }
            if l == 0 {
                break;
            }
            dx = gl.map.remove(&xin.id).ok_or("no gradient at a layer input")?;
        }
        Ok((lval, Some(all)))
    }

    pub fn update(&mut self, g: &Grads, opt: &AdamW, lr: f32) -> R<()> {
        self.step += 1;
        adam_step(self.dev, &self.params, g, opt, lr, self.step, &self.gn)
    }

    pub fn grad_norm(&self) -> R<f32> {
        Ok(self.gn.read()?[0].sqrt())
    }

    /// Greedy generation (the whole context recomputed per token; no cache).
    pub fn generate(&self, prompt: &[u32], n: usize, adapt: bool) -> R<Vec<u32>> {
        let dev = self.dev;
        let (d, v) = (self.cfg.d, self.cfg.vocab);
        let mut toks = prompt.to_vec();
        let logits = dev.alloc(v)?;
        for _ in 0..n {
            let ids: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            let s = ids.len();
            let mut tp = Tape::new(dev, false);
            let mut x = self.embed(&ids)?;
            for l in 0..self.cfg.n_layer {
                x = self.layer(&mut tp, &x, l, 1, s, adapt)?;
            }
            let hn = tp.rms(&x, &self.norm, self.cfg.eps)?;
            let last = hn.ptr() + ((s - 1) * d * 4) as u64;
            use super::dev::Gm;
            dev.gemm_q4(1, v, d, Gm::new(last, d, true), Gm::new(self.head.buf.ptr, d, true), Gm::new(logits.ptr, v, true), 1.0, 0.0)?;
            let lg = logits.read()?;
            let next = (0..v).max_by(|&a, &b| lg[a].partial_cmp(&lg[b]).unwrap()).unwrap() as u32;
            toks.push(next);
            if self.tok.is_stop(next) {
                break;
            }
        }
        Ok(toks[prompt.len()..].to_vec())
    }

    /// Layer `l` on the device against an f64 CPU evaluation (dequantised weights) on
    /// the embeddings of `ids`: max abs difference and output RMS.
    /// Logits of every position (frozen model), rows of vocab floats.
    pub fn logits(&self, ids: &[i32]) -> R<Vec<f32>> {
        let s = ids.len();
        let mut tp = Tape::new(self.dev, false);
        let mut x = self.embed(ids)?;
        for l in 0..self.cfg.n_layer {
            x = self.layer(&mut tp, &x, l, 1, s, false)?;
        }
        let hn = tp.rms(&x, &self.norm, self.cfg.eps)?;
        let lg = match &self.head32 {
            Some(h) => tp.linear(&hn, h)?,
            None => tp.linear_q(&hn, &[&self.head])?,
        };
        lg.read()
    }

    pub fn embed_host(&self, ids: &[i32]) -> R<Vec<f32>> {
        self.embed(ids)?.read()
    }

    /// Layer `l` on the device against an f64 CPU evaluation (dequantised weights)
    /// for input rows `xin` (s x d): (max abs difference, output RMS, device output).
    pub fn check_layer(&self, xin: &[f32], l: usize) -> R<(f64, f64, Vec<f32>)> {
        let c = &self.cfg;
        let (d, nq, nkv, hd, ffn) = (c.d, c.nq(), c.nkv(), c.hd, c.ffn);
        let s = xin.len() / d;
        let x = Tensor::new(self.dev.upload(xin)?, s, d, false);
        let xh: Vec<f64> = xin.iter().map(|&v| v as f64).collect();
        let mut tp = Tape::new(self.dev, false);
        let y = self.layer(&mut tp, &x, l, 1, s, false)?.read()?;
        let deq = |name: &str| -> R<Vec<f64>> {
            let t = self.g.need(&format!("blk.{l}.{name}.weight"))?;
            let raw = self.g.read(t)?;
            let mut v = vec![0f32; t.numel() as usize];
            gguf::dequant(t.ty, &raw, v.len(), &mut v)?;
            Ok(v.iter().map(|&a| a as f64).collect())
        };
        let mm = |a: &[f64], w: &[f64], n: usize, k: usize, m: usize| -> Vec<f64> {
            let mut o = vec![0f64; n * m];
            let nt = 16;
            let per = m.div_ceil(nt);
            let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..nt)
                    .map(|ti| {
                        sc.spawn(move || {
                            let (j0, j1) = (ti * per, ((ti + 1) * per).min(m));
                            let mut p = vec![0f64; n * (j1.max(j0) - j0)];
                            for i in 0..n {
                                for j in j0..j1 {
                                    p[i * (j1 - j0) + j - j0] = (0..k).map(|t| a[i * k + t] * w[j * k + t]).sum();
                                }
                            }
                            p
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (ti, p) in parts.iter().enumerate() {
                let (j0, j1) = (ti * per, ((ti + 1) * per).min(m));
                for i in 0..n {
                    for j in j0..j1 {
                        o[i * m + j] = p[i * (j1 - j0) + j - j0];
                    }
                }
            }
            o
        };
        let rms = |a: &[f64], g: &[f64]| -> Vec<f64> {
            let mut o = a.to_vec();
            for r in 0..s {
                let row = &a[r * d..(r + 1) * d];
                let ms = row.iter().map(|v| v * v).sum::<f64>() / d as f64;
                let rs = 1.0 / (ms + c.eps as f64).sqrt();
                for i in 0..d {
                    o[r * d + i] = row[i] * rs * g[i];
                }
            }
            o
        };
        let rope = |a: &mut [f64], nh: usize| {
            for r in 0..s {
                for h in 0..nh {
                    for i in 0..hd / 2 {
                        let ang = r as f64 * c.inv_freq[i] as f64;
                        let (sn, cs) = ang.sin_cos();
                        let o = r * nh * hd + h * hd + 2 * i;
                        let (p, q) = (a[o], a[o + 1]);
                        a[o] = p * cs - q * sn;
                        a[o + 1] = p * sn + q * cs;
                    }
                }
            }
        };
        let h = rms(&xh, &deq("attn_norm")?);
        let mut q = mm(&h, &deq("attn_q")?, s, d, nq);
        let mut k = mm(&h, &deq("attn_k")?, s, d, nkv);
        let v = mm(&h, &deq("attn_v")?, s, d, nkv);
        rope(&mut q, c.n_head);
        rope(&mut k, c.n_kv);
        let mut a = vec![0f64; s * nq];
        let g = c.n_head / c.n_kv;
        for hq in 0..c.n_head {
            let hk = hq / g;
            for i in 0..s {
                let sc: Vec<f64> = (0..=i).map(|j| (0..hd).map(|t| q[i * nq + hq * hd + t] * k[j * nkv + hk * hd + t]).sum::<f64>() / (hd as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|z| (z - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for t in 0..hd {
                    a[i * nq + hq * hd + t] = (0..=i).map(|j| e[j] / z * v[j * nkv + hk * hd + t]).sum();
                }
            }
        }
        let o = mm(&a, &deq("attn_output")?, s, nq, d);
        let x1: Vec<f64> = xh.iter().zip(&o).map(|(p, q)| p + q).collect();
        let h2 = rms(&x1, &deq("ffn_norm")?);
        let gt = mm(&h2, &deq("ffn_gate")?, s, d, ffn);
        let up = mm(&h2, &deq("ffn_up")?, s, d, ffn);
        let f: Vec<f64> = gt.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        let dn = mm(&f, &deq("ffn_down")?, s, ffn, d);
        let yr: Vec<f64> = x1.iter().zip(&dn).map(|(p, q)| p + q).collect();
        let md = y.iter().zip(&yr).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
        let rmsv = (yr.iter().map(|v| v * v).sum::<f64>() / yr.len() as f64).sqrt();
        Ok((md, rmsv, y))
    }

    pub fn save(&self, path: &str) -> R<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        writeln!(f, "FPTLORA1 rank={} scale={} layers={} step={}", self.rank, self.scale, self.cfg.n_layer, self.step).map_err(|e| e.to_string())?;
        for p in &self.params {
            let x = p.t.read()?;
            f.write_all(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())
    }

    /// Load adapters saved by `save` (same rank and model).
    pub fn load_adapters(&mut self, path: &str) -> R<()> {
        let mut raw = Vec::new();
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut raw)).map_err(|e| format!("{path}: {e}"))?;
        let nl = raw.iter().position(|&b| b == b'\n').ok_or("bad adapter file")?;
        let head = String::from_utf8_lossy(&raw[..nl]).into_owned();
        let rank: usize = head.split_whitespace().find_map(|kv| kv.strip_prefix("rank=")).and_then(|v| v.parse().ok()).ok_or("rank")?;
        if rank != self.rank {
            return Err(format!("adapter rank {rank} != {}", self.rank));
        }
        if let Some(sc) = head.split_whitespace().find_map(|kv| kv.strip_prefix("scale=")).and_then(|v| v.parse().ok()) {
            self.scale = sc;
        }
        let mut off = nl + 1;
        for p in &self.params {
            let n = p.t.n();
            let b = raw.get(off..off + 4 * n).ok_or("truncated adapter file")?;
            let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            p.t.buf.write(&v)?;
            off += 4 * n;
        }
        Ok(())
    }
}
