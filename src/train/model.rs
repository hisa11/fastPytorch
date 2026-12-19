//! A Llama-style decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied
//! embedding) trained with the GPU autograd, AdamW, checkpoints, and export to a
//! GGUF file the inference engine (`fpt-llm`) runs.

use super::autograd::{Grads, Tape, Tensor};
use super::bpe::Bpe;
use super::dev::{A, Buf, Dev, IBuf};
use super::gguf_write::{GgufWriter, Meta};
use crate::rng::Rng;
use std::io::{Read, Write};
use std::rc::Rc;

type R<T> = Result<T, String>;

#[derive(Clone, Debug)]
pub struct Cfg {
    pub vocab: usize,
    pub d: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ffn: usize,
    /// training sequence length (also the context length written to the GGUF)
    pub seq: usize,
    pub rope_base: f32,
    pub eps: f32,
}

impl Cfg {
    fn header(&self) -> String {
        format!(
            "FPTM1 vocab={} d={} layers={} heads={} kv={} hd={} ffn={} seq={} base={} eps={}",
            self.vocab, self.d, self.n_layer, self.n_head, self.n_kv, self.hd, self.ffn, self.seq, self.rope_base, self.eps
        )
    }
    fn parse(h: &str) -> R<Cfg> {
        let mut c = Cfg { vocab: 0, d: 0, n_layer: 0, n_head: 0, n_kv: 0, hd: 0, ffn: 0, seq: 0, rope_base: 10000.0, eps: 1e-5 };
        let mut it = h.split_whitespace();
        if it.next() != Some("FPTM1") {
            return Err("not an fpt model checkpoint".into());
        }
        for kv in it {
            let (k, v) = kv.split_once('=').ok_or("bad header")?;
            let u = || v.parse::<usize>().map_err(|_| format!("bad {k}"));
            match k {
                "vocab" => c.vocab = u()?,
                "d" => c.d = u()?,
                "layers" => c.n_layer = u()?,
                "heads" => c.n_head = u()?,
                "kv" => c.n_kv = u()?,
                "hd" => c.hd = u()?,
                "ffn" => c.ffn = u()?,
                "seq" => c.seq = u()?,
                "base" => c.rope_base = v.parse().map_err(|_| "bad base")?,
                "eps" => c.eps = v.parse().map_err(|_| "bad eps")?,
                _ => {}
            }
        }
        Ok(c)
    }
    pub fn params(&self) -> usize {
        let (d, nq, nkv) = (self.d, self.n_head * self.hd, self.n_kv * self.hd);
        self.vocab * d + self.n_layer * (2 * d + d * nq + 2 * d * nkv + nq * d + 3 * d * self.ffn) + d
    }
}

pub struct Param {
    pub name: String,
    pub t: Tensor,
    m: Buf,
    v: Buf,
    /// weight decay applies (matrices, not norm gains)
    decay: bool,
}

pub struct Model {
    pub cfg: Cfg,
    pub dev: &'static Dev,
    pub params: Vec<Param>,
    pub step: usize,
    gn: Buf,
}

/// Per-layer parameter order.
const LAYER: [&str; 8] = ["attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "wgu", "wdn"];

pub struct AdamW {
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub wd: f32,
    pub clip: f32,
}

impl Default for AdamW {
    fn default() -> Self {
        AdamW { b1: 0.9, b2: 0.95, eps: 1e-8, wd: 0.1, clip: 1.0 }
    }
}

impl Param {
    /// A trained tensor (with its optimiser moments); `decay`: weight decay applies.
    pub fn new(dev: &'static Dev, name: &str, t: Tensor, decay: bool) -> R<Param> {
        let n = t.n();
        Ok(Param { name: name.to_string(), t, m: dev.zeros(n)?, v: dev.zeros(n)?, decay })
    }
}

/// AdamW step `step` (1-based) over the parameters that have a gradient, all
/// scaled by min(1, opt.clip / global norm); the squared norm is left in gn[0].
pub fn adam_step(dev: &'static Dev, params: &[Param], g: &Grads, opt: &AdamW, lr: f32, step: usize, gn: &Buf) -> R<()> {
    dev.fill(gn, 0.0)?;
    for p in params {
        if let Some(gb) = g.get(&p.t) {
            dev.launch("k_sumsq", (gb.n.div_ceil(256).clamp(1, 256) as u32, 1, 1), 256, &[A::P(gb.ptr), A::L(gb.n as i64), A::P(gn.ptr)])?;
        }
    }
    let t = step as i32;
    let (bc1, bc2) = (1.0 - opt.b1.powi(t), 1.0 - opt.b2.powi(t));
    for p in params {
        if let Some(gb) = g.get(&p.t) {
            dev.launch(
                "k_adamw",
                Dev::grid1(gb.n),
                256,
                &[
                    A::P(p.t.ptr()),
                    A::P(gb.ptr),
                    A::P(p.m.ptr),
                    A::P(p.v.ptr),
                    A::L(gb.n as i64),
                    A::F(lr),
                    A::F(opt.b1),
                    A::F(opt.b2),
                    A::F(opt.eps),
                    A::F(if p.decay { opt.wd } else { 0.0 }),
                    A::F(bc1),
                    A::F(bc2),
                    A::P(gn.ptr),
                    A::F(opt.clip),
                ],
            )?;
        }
    }
    Ok(())
}

/// The rows of W_gu (k columns each) from [gate rows | up rows] to (gate, up) row
/// pairs, the layout `Tape::ffn` computes with (`to_pairs`), or back.
fn gu_pairs(x: &[f32], k: usize, to_pairs: bool) -> Vec<f32> {
    assert_eq!(x.len() % (2 * k), 0, "gu_pairs: not an even number of rows of {k}");
    let f = x.len() / k / 2;
    let mut y = vec![0.0; x.len()];
    for j in 0..f {
        for (half, pair) in [(j, 2 * j), (f + j, 2 * j + 1)] {
            let (src, dst) = if to_pairs { (half, pair) } else { (pair, half) };
            y[dst * k..(dst + 1) * k].copy_from_slice(&x[src * k..(src + 1) * k]);
        }
    }
    y
}

impl Model {
    fn shapes(c: &Cfg) -> Vec<(String, usize, usize, bool)> {
        let (d, nq, nkv) = (c.d, c.n_head * c.hd, c.n_kv * c.hd);
        let mut v = vec![("emb".to_string(), c.vocab, d, true)];
        for l in 0..c.n_layer {
            for (name, r, k, dec) in [
                ("attn_norm", 1, d, false),
                ("wq", nq, d, true),
                ("wk", nkv, d, true),
                ("wv", nkv, d, true),
                ("wo", d, nq, true),
                ("ffn_norm", 1, d, false),
                ("wgu", 2 * c.ffn, d, true),
                ("wdn", d, c.ffn, true),
            ] {
                v.push((format!("l{l}.{name}"), r, k, dec));
            }
        }
        v.push(("norm".to_string(), 1, d, false));
        v
    }

    fn from_data(dev: &'static Dev, cfg: Cfg, data: Vec<Vec<f32>>) -> R<Model> {
        let mut params = Vec::new();
        for ((name, r, k, decay), x) in Self::shapes(&cfg).into_iter().zip(data) {
            let x = if name.ends_with(".wgu") { gu_pairs(&x, k, true) } else { x };
            let t = Tensor::new(dev.upload(&x)?, r, k, true);
            params.push(Param::new(dev, &name, t, decay)?);
        }
        Ok(Model { cfg, dev, params, step: 0, gn: dev.zeros(1)? })
    }

    /// Random initialisation: N(0, 0.02) (uniform of the same variance), output
    /// projections scaled by 1/sqrt(2 layers), norm gains 1.
    pub fn new(dev: &'static Dev, cfg: Cfg, seed: u64) -> R<Model> {
        let mut rng = Rng::new(seed);
        let a = 0.02 * 3f32.sqrt();
        let proj = 1.0 / (2.0 * cfg.n_layer as f32).sqrt();
        let data = Self::shapes(&cfg)
            .into_iter()
            .map(|(name, r, k, decay)| {
                if !decay {
                    vec![1.0; r * k]
                } else if name.ends_with(".wo") || name.ends_with(".wdn") {
                    rng.vec(r * k, a * proj)
                } else {
                    rng.vec(r * k, a)
                }
            })
            .collect();
        Self::from_data(dev, cfg, data)
    }

    fn p(&self, l: usize, name: &str) -> &Tensor {
        let i = LAYER.iter().position(|n| *n == name).unwrap();
        &self.params[1 + l * LAYER.len() + i].t
    }

    /// Logits (b s x vocab) of b sequences of s tokens.
    pub fn forward(&self, tp: &mut Tape, ids: &Rc<IBuf>, b: usize, s: usize) -> R<Tensor> {
        let c = &self.cfg;
        let emb = &self.params[0].t;
        let x0 = tp.embed(emb, ids)?;
        if c.n_layer == 0 {
            let h = tp.rms(&x0, &self.params.last().unwrap().t, c.eps)?;
            return tp.linear(&h, emb);
        }
        let mut x = x0;
        let mut h = tp.rms(&x, self.p(0, "attn_norm"), c.eps)?;
        for l in 0..c.n_layer {
            let q = tp.linear(&h, self.p(l, "wq"))?;
            let k = tp.linear(&h, self.p(l, "wk"))?;
            let v = tp.linear(&h, self.p(l, "wv"))?;
            let a = tp.attn_rope(&q, &k, &v, b, s, c.n_head, c.n_kv, c.hd, 0, c.rope_base, None)?;
            let o = tp.linear(&a, self.p(l, "wo"))?;
            let (x1, h1) = tp.add_rms(&x, &o, self.p(l, "ffn_norm"), c.eps)?;
            let o = tp.ffn(&h1, self.p(l, "wgu"), self.p(l, "wdn"))?;
            let next_g = if l + 1 < c.n_layer { self.p(l + 1, "attn_norm") } else { &self.params.last().unwrap().t };
            let (x2, h2) = tp.add_rms(&x1, &o, next_g, c.eps)?;
            x = x2;
            h = h2;
        }
        tp.linear(&h, emb)
    }

    /// Mean next-token cross entropy ([sum, count] tensor) of b windows of s + 1
    /// tokens (`win`: b (s + 1) ids).
    pub fn loss(&self, tp: &mut Tape, win: &[u32], b: usize, s: usize) -> R<Tensor> {
        let mut ids = Vec::with_capacity(b * s);
        let mut tgt = Vec::with_capacity(b * s);
        for w in win.chunks(s + 1) {
            ids.extend(w[..s].iter().map(|&t| t as i32));
            tgt.extend(w[1..].iter().map(|&t| t as i32));
        }
        let ids = Rc::new(self.dev.upload_i32(&ids)?);
        let tgt = self.dev.upload_i32(&tgt)?;
        let logits = self.forward(tp, &ids, b, s)?;
        tp.xent(&logits, &tgt, b * s)
    }

    /// One AdamW step on the gradients (clipped to global norm `opt.clip`).
    pub fn update(&mut self, g: &Grads, opt: &AdamW, lr: f32) -> R<()> {
        self.step += 1;
        adam_step(self.dev, &self.params, g, opt, lr, self.step, &self.gn)
    }

    /// Global gradient norm of the last `update`.
    pub fn grad_norm(&self) -> R<f32> {
        Ok(self.gn.read()?[0].sqrt())
    }

    /// Greedy / temperature sampling of `n` tokens after `prompt` (no cache: the
    /// window of the last `seq` tokens is recomputed per token).
    pub fn sample(&self, prompt: &[u32], n: usize, temp: f32, seed: u64) -> R<Vec<u32>> {
        let mut rng = Rng::new(seed);
        let mut toks = prompt.to_vec();
        let v = self.cfg.vocab;
        for _ in 0..n {
            let ctx = &toks[toks.len().saturating_sub(self.cfg.seq)..];
            let s = ctx.len();
            let mut tp = Tape::new(self.dev, false);
            let ids = Rc::new(self.dev.upload_i32(&ctx.iter().map(|&t| t as i32).collect::<Vec<_>>())?);
            let lg = self.forward(&mut tp, &ids, 1, s)?;
            let all = lg.read()?;
            let last = &all[(s - 1) * v..s * v];
            let next = if temp <= 0.0 {
                (0..v).max_by(|&a, &b| last[a].partial_cmp(&last[b]).unwrap()).unwrap()
            } else {
                let mx = last.iter().cloned().fold(f32::MIN, f32::max);
                let w: Vec<f64> = last.iter().map(|&x| (((x - mx) / temp) as f64).exp()).collect();
                let tot: f64 = w.iter().sum();
                let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * tot;
                let mut pick = v - 1;
                for (i, &wi) in w.iter().enumerate() {
                    if u < wi {
                        pick = i;
                        break;
                    }
                    u -= wi;
                }
                pick
            };
            toks.push(next as u32);
        }
        Ok(toks[prompt.len()..].to_vec())
    }

    pub fn save(&self, path: &str) -> R<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        let h = format!("{} step={}\n", self.cfg.header(), self.step);
        f.write_all(h.as_bytes()).map_err(|e| e.to_string())?;
        for p in &self.params {
            let x = p.t.read()?;
            let x = if p.name.ends_with(".wgu") { gu_pairs(&x, p.t.cols, false) } else { x };
            f.write_all(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())
    }

    pub fn load(dev: &'static Dev, path: &str) -> R<Model> {
        let mut raw = Vec::new();
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut raw)).map_err(|e| format!("{path}: {e}"))?;
        let nl = raw.iter().position(|&b| b == b'\n').ok_or("bad checkpoint")?;
        let head = String::from_utf8_lossy(&raw[..nl]).into_owned();
        let cfg = Cfg::parse(&head)?;
        let step = head.split_whitespace().find_map(|kv| kv.strip_prefix("step=")).and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut off = nl + 1;
        let mut data = Vec::new();
        for (_, r, k, _) in Self::shapes(&cfg) {
            let n = r * k;
            let b = raw.get(off..off + 4 * n).ok_or("truncated checkpoint")?;
            data.push(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            off += 4 * n;
        }
        let mut m = Self::from_data(dev, cfg, data)?;
        m.step = step;
        Ok(m)
    }

    /// GGUF for the inference engine (llama architecture, F16 matrices, F32 norms,
    /// the tied embedding also stored as output.weight) with the tokenizer.
    pub fn export_gguf(&self, bpe: &Bpe, name: &str, path: &str) -> R<()> {
        let c = &self.cfg;
        let mut w = GgufWriter::default();
        w.meta("general.architecture", Meta::Str("llama".into()));
        w.meta("general.name", Meta::Str(name.into()));
        w.meta("general.alignment", Meta::U32(32));
        for (k, v) in [
            ("block_count", c.n_layer),
            ("context_length", c.seq),
            ("embedding_length", c.d),
            ("feed_forward_length", c.ffn),
            ("attention.head_count", c.n_head),
            ("attention.head_count_kv", c.n_kv),
            ("attention.key_length", c.hd),
            ("attention.value_length", c.hd),
            ("rope.dimension_count", c.hd),
            ("vocab_size", c.vocab),
        ] {
            w.meta(&format!("llama.{k}"), Meta::U32(v as u32));
        }
        w.meta("llama.rope.freq_base", Meta::F32(c.rope_base));
        w.meta("llama.attention.layer_norm_rms_epsilon", Meta::F32(c.eps));
        let (tokens, types, merges) = bpe.gguf_tables();
        w.meta("tokenizer.ggml.model", Meta::Str("gpt2".into()));
        w.meta("tokenizer.ggml.pre", Meta::Str("llama-bpe".into()));
        w.meta("tokenizer.ggml.tokens", Meta::StrArr(tokens));
        w.meta("tokenizer.ggml.token_type", Meta::I32Arr(types));
        w.meta("tokenizer.ggml.merges", Meta::StrArr(merges));
        w.meta("tokenizer.ggml.bos_token_id", Meta::U32(bpe.bos));
        w.meta("tokenizer.ggml.eos_token_id", Meta::U32(bpe.eos));
        let get = |t: &Tensor| t.read();
        w.tensor("token_embd.weight", &get(&self.params[0].t)?, c.vocab, c.d, true);
        for l in 0..c.n_layer {
            let b = |s: &str| format!("blk.{l}.{s}.weight");
            w.tensor(&b("attn_norm"), &get(self.p(l, "attn_norm"))?, 1, c.d, false);
            w.tensor(&b("attn_q"), &get(self.p(l, "wq"))?, c.n_head * c.hd, c.d, true);
            w.tensor(&b("attn_k"), &get(self.p(l, "wk"))?, c.n_kv * c.hd, c.d, true);
            w.tensor(&b("attn_v"), &get(self.p(l, "wv"))?, c.n_kv * c.hd, c.d, true);
            w.tensor(&b("attn_output"), &get(self.p(l, "wo"))?, c.d, c.n_head * c.hd, true);
            w.tensor(&b("ffn_norm"), &get(self.p(l, "ffn_norm"))?, 1, c.d, false);
            let gu = gu_pairs(&get(self.p(l, "wgu"))?, c.d, false);
            let half = c.ffn * c.d;
            w.tensor(&b("ffn_gate"), &gu[..half], c.ffn, c.d, true);
            w.tensor(&b("ffn_up"), &gu[half..], c.ffn, c.d, true);
            w.tensor(&b("ffn_down"), &get(self.p(l, "wdn"))?, c.d, c.ffn, true);
        }
        w.tensor("output_norm.weight", &get(&self.params.last().unwrap().t)?, 1, c.d, false);
        // the tied output layer as its own tensor (the engine's exact-head paths, e.g.
        // perplexity, need one)
        w.tensor("output.weight", &get(&self.params[0].t)?, c.vocab, c.d, true);
        w.write(path)
    }
}
