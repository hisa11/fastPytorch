//! Reverse-mode automatic differentiation on the GPU.
//!
//! Every tensor is a row-major fp32 matrix.  Ops run eagerly on the device stream
//! and, while the tape records, append a node with what their backward needs.
//! `backward` walks the nodes in reverse and returns the gradient of every tensor
//! that requires one (parameters are the leaves with `rg`).

use super::dev::{A, Batch, Buf, Dev, Gm, IBuf};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

type R<T> = Result<T, String>;

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

/// A frozen matrix in GGUF Q4_0 blocks on the device (rows = outputs, cols = inputs).
pub struct QW {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
}

impl QW {
    pub fn new(dev: &'static Dev, q4: &[u8], rows: usize, cols: usize) -> R<QW> {
        assert_eq!(q4.len(), rows * cols / 32 * 18, "Q4_0 size");
        Ok(QW { buf: dev.upload_bytes(q4)?, rows, cols })
    }
}

/// A codebook matrix (rows x k, codes u8 row-major on the device) whose fp32
/// scales (rows x k / gs) are a trainable tensor.
pub struct WqT {
    pub codes: Buf,
    pub scales: Tensor,
    pub cb: Buf,
    pub rows: usize,
    pub k: usize,
    pub gs: usize,
}

/// Rows row0 .. row0 + rows of a codebook matrix.
#[derive(Clone)]
pub struct WqView {
    pub m: Rc<WqT>,
    pub row0: usize,
    pub rows: usize,
}

impl WqView {
    fn codes(&self) -> u64 {
        self.m.codes.ptr + (self.row0 * self.m.k) as u64
    }
    fn scales(&self) -> u64 {
        self.m.scales.ptr() + (4 * self.row0 * (self.m.k / self.m.gs)) as u64
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub id: usize,
    pub rows: usize,
    pub cols: usize,
    pub buf: Rc<Buf>,
    /// requires a gradient
    pub rg: bool,
}

impl Tensor {
    pub fn new(buf: Buf, rows: usize, cols: usize, rg: bool) -> Tensor {
        assert_eq!(buf.n, rows * cols, "tensor shape");
        Tensor { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), rows, cols, buf: Rc::new(buf), rg }
    }
    pub fn n(&self) -> usize {
        self.rows * self.cols
    }
    pub fn ptr(&self) -> u64 {
        self.buf.ptr
    }
    pub fn read(&self) -> R<Vec<f32>> {
        self.buf.read()
    }
    /// The same data as a new leaf that requires a gradient (or not).
    pub fn leaf(&self, rg: bool) -> Tensor {
        Tensor { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), rows: self.rows, cols: self.cols, buf: self.buf.clone(), rg }
    }
}

enum Op {
    /// ins [table]
    Embed { ids: Rc<IBuf> },
    /// ins [x, w]: x w^T
    Linear,
    /// ins [x, gamma]
    Rms { rstd: Buf },
    /// ins [x]
    Rope { nh: usize, hd: usize, s: usize, pos0: usize, lbase: f32, invf: Option<Rc<Buf>> },
    /// ins [x]: x W_i^T of frozen Q4_0 matrices, concatenated along the columns
    LinearQ { ws: Vec<Rc<QW>> },
    /// ins [q, k, v]; saved state depends on whether flash or naive attention ran
    Attn { state: AttnState, b: usize, s: usize, h: usize, hkv: usize, hd: usize },
    /// ins [h]
    Swiglu { il: bool },
    /// ins [x, w_gu, w_dn]: silu(gate) up of x w_gu^T ((gate, up) column pairs), times
    /// w_dn^T; gu = x w_gu^T and act = its SwiGLU are kept for the backward
    Ffn { gu: Buf, act: Buf },
    /// ins [x]: blocks of b columns through the orthonormal Walsh-Hadamard transform
    Fwht { b: usize },
    /// ins [x, scales]: x W^T of a codebook matrix with trainable scales
    LinearW { v: WqView },
    /// ins [a, b]: a + s b
    Add { s: f32 },
    /// ins [logits]; the logits buffer holds d loss / d logits after the forward
    Xent,
}

enum AttnState {
    Naive { p: Buf },
    Flash { o: Rc<Buf>, lse: Buf, bf16: bool, rope: Option<super::flash::RopeArgs>, _invf: Option<Rc<Buf>> },
}

fn naive_attn() -> bool {
    static NAIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NAIVE.get_or_init(|| std::env::var_os("FPT_ATTN").is_some_and(|v| v == "naive"))
}

struct Node {
    op: Op,
    ins: Vec<Tensor>,
    out: usize,
}

/// Gradients by tensor id.
#[derive(Default)]
pub struct Grads {
    pub map: HashMap<usize, Rc<Buf>>,
}

impl Grads {
    pub fn get(&self, t: &Tensor) -> Option<&Rc<Buf>> {
        self.map.get(&t.id)
    }
    /// Destination of t's gradient: (pointer, accumulate) - a new buffer
    /// (uninitialised, or zeroed with `zero`) when t has none yet.
    fn slot(&mut self, dev: &'static Dev, t: &Tensor, zero: bool) -> R<(u64, bool)> {
        if let Some(b) = self.map.get(&t.id) {
            return Ok((b.ptr, true));
        }
        let b = if zero { dev.zeros(t.n())? } else { dev.alloc(t.n())? };
        let p = b.ptr;
        self.map.insert(t.id, Rc::new(b));
        Ok((p, false))
    }
}

pub struct Tape {
    pub dev: &'static Dev,
    nodes: Vec<Node>,
    /// record nodes (false: inference, nothing is kept)
    pub record: bool,
}

impl Tape {
    pub fn new(dev: &'static Dev, record: bool) -> Tape {
        Tape { dev, nodes: Vec::new(), record }
    }

    fn push(&mut self, op: Op, ins: &[&Tensor], buf: Buf, rows: usize, cols: usize) -> Tensor {
        let rg = self.record && ins.iter().any(|t| t.rg);
        let out = Tensor::new(buf, rows, cols, rg);
        if rg {
            self.nodes.push(Node { op, ins: ins.iter().map(|t| (*t).clone()).collect(), out: out.id });
        }
        out
    }

    pub fn embed(&mut self, tab: &Tensor, ids: &Rc<IBuf>) -> R<Tensor> {
        let (n, d) = (ids.n, tab.cols);
        let y = self.dev.alloc(n * d)?;
        self.dev.launch("k_embed", (n as u32, 1, 1), 128, &[A::P(ids.ptr), A::P(tab.ptr()), A::P(y.ptr), A::I(d as i32)])?;
        Ok(self.push(Op::Embed { ids: ids.clone() }, &[tab], y, n, d))
    }

    /// x (n x k) w^T (w: o x k) -> n x o
    pub fn linear(&mut self, x: &Tensor, w: &Tensor) -> R<Tensor> {
        assert_eq!(x.cols, w.cols, "linear: inner dims");
        let (n, k, o) = (x.rows, x.cols, w.rows);
        let y = self.dev.alloc(n * o)?;
        self.dev.gemm(n, o, k, Gm::new(x.ptr(), k, true), Gm::new(w.ptr(), k, true), Gm::new(y.ptr, o, true), 1.0, 0.0, Batch::ONE)?;
        Ok(self.push(Op::Linear, &[x, w], y, n, o))
    }

    pub fn rms(&mut self, x: &Tensor, g: &Tensor, eps: f32) -> R<Tensor> {
        let (n, d) = (x.rows, x.cols);
        assert!(d <= 16 * 256, "rms: d too large");
        let y = self.dev.alloc(n * d)?;
        let rstd = self.dev.alloc(n)?;
        self.dev.launch(
            "k_rms",
            (n as u32, 1, 1),
            256,
            &[A::P(x.ptr()), A::P(g.ptr()), A::P(y.ptr), A::P(rstd.ptr), A::I(d as i32), A::F(eps)],
        )?;
        Ok(self.push(Op::Rms { rstd }, &[x, g], y, n, d))
    }

    /// Rotary embedding of nh heads of hd dims (pairs 2i, 2i+1); row r is at
    /// position r % s + pos0.
    pub fn rope(&mut self, x: &Tensor, nh: usize, hd: usize, s: usize, pos0: usize, base: f32) -> R<Tensor> {
        self.rope_f(x, nh, hd, s, pos0, base, None)
    }

    /// `rope` with the inverse frequencies from a table (hd / 2 entries) when given.
    pub fn rope_f(&mut self, x: &Tensor, nh: usize, hd: usize, s: usize, pos0: usize, base: f32, invf: Option<&Rc<Buf>>) -> R<Tensor> {
        assert_eq!(x.cols, nh * hd);
        let y = self.dev.alloc(x.n())?;
        let lbase = base.ln();
        let ip = invf.map_or(0, |b| b.ptr);
        rope_k(self.dev, x.ptr(), y.ptr, x.rows, nh, hd, s, pos0, lbase, 1.0, false, ip)?;
        Ok(self.push(Op::Rope { nh, hd, s, pos0, lbase, invf: invf.cloned() }, &[x], y, x.rows, x.cols))
    }

    /// x W_i^T for frozen Q4_0 matrices W_i (no gradient for them), concatenated
    /// along the columns.
    pub fn linear_q(&mut self, x: &Tensor, ws: &[&Rc<QW>]) -> R<Tensor> {
        let (n, k) = (x.rows, x.cols);
        let tot: usize = ws.iter().map(|w| w.rows).sum();
        let y = self.dev.alloc(n * tot)?;
        let mut off = 0;
        for w in ws {
            assert_eq!(w.cols, k, "linear_q: inner dims");
            self.dev.gemm_q4(n, w.rows, k, Gm::new(x.ptr(), k, true), Gm::new(w.buf.ptr, k, true), Gm::new(y.ptr + 4 * off as u64, tot, true), 1.0, 0.0)?;
            off += w.rows;
        }
        Ok(self.push(Op::LinearQ { ws: ws.iter().map(|w| (*w).clone()).collect() }, &[x], y, n, tot))
    }

    /// Causal attention of b sequences of s tokens: q (b s x h hd), k and v
    /// (b s x hkv hd), query head i uses kv head i / (h / hkv).
    pub fn attn(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, b: usize, s: usize, h: usize, hkv: usize, hd: usize) -> R<Tensor> {
        assert_eq!(q.rows, b * s);
        assert_eq!(q.cols, h * hd);
        assert_eq!(k.cols, hkv * hd);
        assert_eq!(h % hkv, 0);
        let dev = self.dev;
        if naive_attn() {
            let g = h / hkv;
            let p = dev.alloc(b * h * s * s)?;
            let bt = Batch { outer: b, inner: h };
            let qg = Gm::new(q.ptr(), h * hd, true).batch(s * h * hd, hd, 1);
            let kg = Gm::new(k.ptr(), hkv * hd, true).batch(s * hkv * hd, hd, g);
            let pg = Gm::new(p.ptr, s, true).batch(h * s * s, s * s, 1);
            dev.gemm(s, s, hd, qg, kg, pg, 1.0, 0.0, bt)?;
            let rows = b * h * s;
            let scale = 1.0 / (hd as f32).sqrt();
            dev.launch("k_softmax_causal", (rows.div_ceil(8) as u32, 1, 1), 256, &[A::P(p.ptr), A::L(rows as i64), A::I(s as i32), A::F(scale)])?;
            let o = dev.alloc(b * s * h * hd)?;
            let vg = Gm::new(v.ptr(), hkv * hd, false).batch(s * hkv * hd, hd, g);
            let og = Gm::new(o.ptr, h * hd, true).batch(s * h * hd, hd, 1);
            dev.gemm(s, hd, s, pg, vg, og, 1.0, 0.0, bt)?;
            return Ok(self.push(Op::Attn { state: AttnState::Naive { p }, b, s, h, hkv, hd }, &[q, k, v], o, b * s, h * hd));
        }
        let rg = self.record && (q.rg || k.rg || v.rg);
        let bf16 = dev.gemm_is_bf16();
        let (o, lse) = super::flash::forward(dev, q.ptr(), k.ptr(), v.ptr(), b, s, h, hkv, hd, rg, bf16)?;
        let out = Tensor::new(o, b * s, h * hd, rg);
        if rg {
            let state = AttnState::Flash { o: out.buf.clone(), lse: lse.unwrap(), bf16, rope: None, _invf: None };
            self.nodes.push(Node { op: Op::Attn { state, b, s, h, hkv, hd }, ins: vec![q.clone(), k.clone(), v.clone()], out: out.id });
        }
        Ok(out)
    }

    /// Causal GQA attention with RoPE fused into Q/K loads (and inverse RoPE on dQ/dK writes).
    /// When `FPT_ATTN=naive`, runs `rope_f` on Q/K followed by the naive attention path.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_rope(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        b: usize,
        s: usize,
        h: usize,
        hkv: usize,
        hd: usize,
        pos0: usize,
        base: f32,
        invf: Option<&Rc<Buf>>,
    ) -> R<Tensor> {
        assert_eq!(q.rows, b * s);
        assert_eq!(q.cols, h * hd);
        assert_eq!(k.cols, hkv * hd);
        assert_eq!(h % hkv, 0);
        if naive_attn() {
            let qr = self.rope_f(q, h, hd, s, pos0, base, invf)?;
            let kr = self.rope_f(k, hkv, hd, s, pos0, base, invf)?;
            return self.attn(&qr, &kr, v, b, s, h, hkv, hd);
        }
        let dev = self.dev;
        let rg = self.record && (q.rg || k.rg || v.rg);
        let bf16 = dev.gemm_is_bf16();
        let rope = super::flash::RopeArgs { pos0, lbase: base.ln(), invf: invf.map_or(0, |b| b.ptr) };
        let (o, lse) = super::flash::forward_rope(dev, q.ptr(), k.ptr(), v.ptr(), b, s, h, hkv, hd, rg, bf16, rope)?;
        let out = Tensor::new(o, b * s, h * hd, rg);
        if rg {
            let state = AttnState::Flash {
                o: out.buf.clone(),
                lse: lse.unwrap(),
                bf16,
                rope: Some(rope),
                _invf: invf.cloned(),
            };
            self.nodes.push(Node { op: Op::Attn { state, b, s, h, hkv, hd }, ins: vec![q.clone(), k.clone(), v.clone()], out: out.id });
        }
        Ok(out)
    }

    /// [gate | up] (n x 2F) -> silu(gate) up (n x F)
    pub fn swiglu(&mut self, hgu: &Tensor) -> R<Tensor> {
        self.swiglu_x(hgu, false)
    }

    /// `swiglu` with gate and up interleaved (columns 2j, 2j + 1) when `il`.
    pub fn swiglu_x(&mut self, hgu: &Tensor, il: bool) -> R<Tensor> {
        let (n, f) = (hgu.rows, hgu.cols / 2);
        let y = self.dev.alloc(n * f)?;
        self.dev.launch("k_swiglu", Dev::grid1(n * f), 256, &[A::P(hgu.ptr()), A::P(y.ptr), A::I(n as i32), A::I(f as i32), A::I(il as i32)])?;
        Ok(self.push(Op::Swiglu { il }, &[hgu], y, n, f))
    }

    /// The SwiGLU feed-forward block: silu(gate) up of x W_gu^T, times W_dn^T.  The
    /// rows of W_gu are (gate, up) pairs (row 2j is gate j, row 2j + 1 up j).  With bf16
    /// GEMMs the SwiGLU runs in the epilogue of the W_gu GEMM, and its backward in the
    /// epilogue of the GEMM that makes its input gradient (`Dev::gemm_swiglu`,
    /// `Dev::gemm_dswiglu`): k_swiglu no longer reads gu back, and d(act) is never
    /// stored (gu itself is still written once and read once by the backward).
    pub fn ffn(&mut self, x: &Tensor, wgu: &Tensor, wdn: &Tensor) -> R<Tensor> {
        let (n, d, f2, o) = (x.rows, x.cols, wgu.rows, wdn.rows);
        let f = f2 / 2;
        assert!(wgu.cols == d && f2 % 2 == 0 && wdn.cols == f, "ffn: shapes");
        let dev = self.dev;
        let gu = dev.alloc(n * f2)?;
        let act = dev.alloc(n * f)?;
        let (xg, wg, gg) = (Gm::new(x.ptr(), d, true), Gm::new(wgu.ptr(), d, true), Gm::new(gu.ptr, f2, true));
        if !dev.gemm_swiglu(n, f2, d, xg, wg, gg, act.ptr, f)? {
            dev.gemm(n, f2, d, xg, wg, gg, 1.0, 0.0, Batch::ONE)?;
            dev.launch("k_swiglu", Dev::grid1(n * f), 256, &[A::P(gu.ptr), A::P(act.ptr), A::I(n as i32), A::I(f as i32), A::I(1)])?;
        }
        let y = dev.alloc(n * o)?;
        dev.gemm(n, o, f, Gm::new(act.ptr, f, true), Gm::new(wdn.ptr(), f, true), Gm::new(y.ptr, o, true), 1.0, 0.0, Batch::ONE)?;
        Ok(self.push(Op::Ffn { gu, act }, &[x, wgu, wdn], y, n, o))
    }

    /// Orthonormal Walsh-Hadamard transform of each block of b columns.
    pub fn fwht(&mut self, x: &Tensor, b: usize) -> R<Tensor> {
        assert!(b.is_power_of_two() && b <= 4096 && x.cols % b == 0);
        let y = self.dev.alloc(x.n())?;
        fwht_k(self.dev, x.ptr(), y.ptr, x.rows, x.cols, b, false)?;
        Ok(self.push(Op::Fwht { b }, &[x], y, x.rows, x.cols))
    }

    /// x W^T of the rows of a codebook matrix (gradients for x and the scales).
    pub fn linear_w(&mut self, x: &Tensor, v: &WqView) -> R<Tensor> {
        let (n, k, m) = (x.rows, x.cols, &v.m);
        assert_eq!(k, m.k, "linear_w: inner dims");
        let y = self.dev.alloc(n * v.rows)?;
        self.dev.gemm_w(n, v.rows, k, Gm::new(x.ptr(), k, true), v.codes(), k, true, v.scales(), m.cb.ptr, m.gs, Gm::new(y.ptr, v.rows, true), 1.0, 0.0)?;
        Ok(self.push(Op::LinearW { v: v.clone() }, &[x, &m.scales], y, n, v.rows))
    }

    pub fn add(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        self.add_scaled(a, b, 1.0)
    }

    /// a + s b
    pub fn add_scaled(&mut self, a: &Tensor, b: &Tensor, s: f32) -> R<Tensor> {
        assert_eq!(a.n(), b.n());
        let y = self.dev.alloc(a.n())?;
        self.dev.launch("k_add", Dev::grid1(a.n()), 256, &[A::P(a.ptr()), A::P(b.ptr()), A::P(y.ptr), A::L(a.n() as i64), A::F(s)])?;
        Ok(self.push(Op::Add { s }, &[a, b], y, a.rows, a.cols))
    }

    /// Fused residual add and RMSNorm forward: `x_new = a + b`, `h = rms(x_new, g, eps)`.
    /// Records the usual `Add` and `Rms` nodes so backward is unchanged.
    pub fn add_rms(&mut self, a: &Tensor, b: &Tensor, g: &Tensor, eps: f32) -> R<(Tensor, Tensor)> {
        assert_eq!(a.rows, b.rows);
        assert_eq!(a.cols, b.cols);
        assert_eq!(g.n(), a.cols);
        let (x_buf, h_buf, rstd) = super::norm::add_rms(self.dev, a.ptr(), b.ptr(), g.ptr(), a.rows, a.cols, eps)?;
        let x_new = self.push(Op::Add { s: 1.0 }, &[a, b], x_buf, a.rows, a.cols);
        let h = self.push(Op::Rms { rstd }, &[&x_new, g], h_buf, a.rows, a.cols);
        Ok((x_new, h))
    }

    /// Mean cross entropy of the rows of `logits` against `tgt` (< 0: ignored;
    /// `valid` = the number of targets >= 0).  Returns [sum of losses, count] (a
    /// 1 x 2 tensor, the root for `backward`); the logits are consumed (their buffer
    /// holds the gradient afterwards).
    pub fn xent(&mut self, logits: &Tensor, tgt: &IBuf, valid: usize) -> R<Tensor> {
        assert_eq!(tgt.n, logits.rows);
        let loss = self.dev.zeros(2)?;
        self.dev.launch(
            "k_xent",
            (logits.rows as u32, 1, 1),
            256,
            &[A::P(logits.ptr()), A::P(tgt.ptr), A::P(loss.ptr), A::I(logits.cols as i32), A::F(1.0 / valid.max(1) as f32)],
        )?;
        Ok(self.push(Op::Xent, &[logits], loss, 1, 2))
    }

    /// Gradients of the root (an `xent` output) with respect to every recorded
    /// tensor that requires one.  Clears the tape.
    pub fn backward(&mut self, root: &Tensor) -> R<Grads> {
        self.backward_seeded(root, None)
    }

    /// Gradients given d loss / d `out` (`dout`, out's shape), e.g. for a piece of a
    /// network recomputed during backward (activation checkpointing).
    pub fn backward_from(&mut self, out: &Tensor, dout: Rc<Buf>) -> R<Grads> {
        assert_eq!(dout.n, out.n());
        self.backward_seeded(out, Some(dout))
    }

    fn backward_seeded(&mut self, root: &Tensor, dout: Option<Rc<Buf>>) -> R<Grads> {
        let dev = self.dev;
        let mut gr = Grads::default();
        let nodes = std::mem::take(&mut self.nodes);
        let mut seeded = false;
        if let Some(d) = dout {
            gr.map.insert(root.id, d);
            seeded = true;
        }
        for node in nodes.into_iter().rev() {
            if node.out == root.id && !seeded {
                if let Op::Xent = node.op {
                    let l = &node.ins[0];
                    gr.map.insert(l.id, l.buf.clone());
                    seeded = true;
                    continue;
                }
                return Err("backward: the root must be a cross entropy".into());
            }
            let Some(dy) = gr.map.remove(&node.out) else { continue };
            let ins = &node.ins;
            match node.op {
                Op::Xent => {}
                Op::Embed { ids } => {
                    let t = &ins[0];
                    if t.rg {
                        let (p, _) = gr.slot(dev, t, true)?;
                        dev.launch("k_embed_bwd", (ids.n as u32, 1, 1), 128, &[A::P(ids.ptr), A::P(dy.ptr), A::P(p), A::I(t.cols as i32)])?;
                    }
                }
                Op::Linear => {
                    let (x, w) = (&ins[0], &ins[1]);
                    let (n, k, o) = (x.rows, x.cols, w.rows);
                    if x.rg {
                        let (p, acc) = gr.slot(dev, x, false)?;
                        let beta = if acc { 1.0 } else { 0.0 };
                        dev.gemm(n, k, o, Gm::new(dy.ptr, o, true), Gm::new(w.ptr(), k, false), Gm::new(p, k, true), 1.0, beta, Batch::ONE)?;
                    }
                    if w.rg {
                        let (p, acc) = gr.slot(dev, w, false)?;
                        let beta = if acc { 1.0 } else { 0.0 };
                        dev.gemm(o, k, n, Gm::new(dy.ptr, o, false), Gm::new(x.ptr(), k, false), Gm::new(p, k, true), 1.0, beta, Batch::ONE)?;
                    }
                }
                Op::Rms { rstd } => {
                    let (x, g) = (&ins[0], &ins[1]);
                    let (n, d) = (x.rows, x.cols);
                    let dx = if x.rg { Some(gr.slot(dev, x, false)?) } else { None };
                    let dg = if g.rg { Some(gr.slot(dev, g, false)?) } else { None };
                    super::norm::rms_bwd(dev, x.ptr(), g.ptr(), rstd.ptr, dy.ptr, dx, dg, n, d)?;
                }
                Op::Rope { nh, hd, s, pos0, lbase, invf } => {
                    let x = &ins[0];
                    if x.rg {
                        let (p, acc) = gr.slot(dev, x, false)?;
                        rope_k(dev, dy.ptr, p, x.rows, nh, hd, s, pos0, lbase, -1.0, acc, invf.as_ref().map_or(0, |b| b.ptr))?;
                    }
                }
                Op::LinearQ { ws } => {
                    let x = &ins[0];
                    if x.rg {
                        let (n, k) = (x.rows, x.cols);
                        let tot: usize = ws.iter().map(|w| w.rows).sum();
                        let (p, mut acc) = gr.slot(dev, x, false)?;
                        let mut off = 0;
                        for w in &ws {
                            let beta = if acc { 1.0 } else { 0.0 };
                            dev.gemm_q4(n, k, w.rows, Gm::new(dy.ptr + 4 * off as u64, tot, true), Gm::new(w.buf.ptr, k, false), Gm::new(p, k, true), 1.0, beta)?;
                            acc = true;
                            off += w.rows;
                        }
                    }
                }
                Op::Attn { state, b, s, h, hkv, hd } => {
                    let (q, k, v) = (&ins[0], &ins[1], &ins[2]);
                    match state {
                        AttnState::Flash { o, lse, bf16, rope, .. } => {
                            let dq = if q.rg { Some(gr.slot(dev, q, false)?) } else { None };
                            let dk = if k.rg { Some(gr.slot(dev, k, false)?) } else { None };
                            let dv = if v.rg { Some(gr.slot(dev, v, false)?) } else { None };
                            if let Some(rp) = rope {
                                super::flash::backward_rope(dev, q.ptr(), k.ptr(), v.ptr(), o.ptr, lse.ptr, dy.ptr, dq, dk, dv, b, s, h, hkv, hd, bf16, rp)?;
                            } else {
                                super::flash::backward(dev, q.ptr(), k.ptr(), v.ptr(), o.ptr, lse.ptr, dy.ptr, dq, dk, dv, b, s, h, hkv, hd, bf16)?;
                            }
                        }
                        AttnState::Naive { p } => {
                            let g = h / hkv;
                            let n = b * s;
                            let bt = Batch { outer: b, inner: h };
                            let pgt = Gm::new(p.ptr, s, false).batch(h * s * s, s * s, 1);
                            let dog = Gm::new(dy.ptr, h * hd, true).batch(s * h * hd, hd, 1);
                            let dogn = Gm::new(dy.ptr, h * hd, false).batch(s * h * hd, hd, 1);
                            // dV (per query head, then summed over each group)
                            if v.rg {
                                let dvt = dev.alloc(n * h * hd)?;
                                dev.gemm(s, hd, s, pgt, dogn, Gm::new(dvt.ptr, h * hd, true).batch(s * h * hd, hd, 1), 1.0, 0.0, bt)?;
                                let (pv, acc) = gr.slot(dev, v, false)?;
                                group_sum(dev, dvt.ptr, pv, n, hkv, g, hd, acc)?;
                            }
                            // dP = dO V^T, then dS (in place)
                            let ds = dev.alloc(b * h * s * s)?;
                            let dsg = Gm::new(ds.ptr, s, true).batch(h * s * s, s * s, 1);
                            let vk = Gm::new(v.ptr(), hkv * hd, true).batch(s * hkv * hd, hd, g);
                            dev.gemm(s, s, hd, dog, vk, dsg, 1.0, 0.0, bt)?;
                            let rows = b * h * s;
                            let scale = 1.0 / (hd as f32).sqrt();
                            dev.launch(
                                "k_softmax_bwd",
                                (rows.div_ceil(8) as u32, 1, 1),
                                256,
                                &[A::P(p.ptr), A::P(ds.ptr), A::L(rows as i64), A::I(s as i32), A::F(scale)],
                            )?;
                            if q.rg {
                                let (pq, acc) = gr.slot(dev, q, false)?;
                                let kn = Gm::new(k.ptr(), hkv * hd, false).batch(s * hkv * hd, hd, g);
                                let beta = if acc { 1.0 } else { 0.0 };
                                dev.gemm(s, hd, s, dsg, kn, Gm::new(pq, h * hd, true).batch(s * h * hd, hd, 1), 1.0, beta, bt)?;
                            }
                            if k.rg {
                                let dkt = dev.alloc(n * h * hd)?;
                                let dsgt = Gm::new(ds.ptr, s, false).batch(h * s * s, s * s, 1);
                                let qn = Gm::new(q.ptr(), h * hd, false).batch(s * h * hd, hd, 1);
                                dev.gemm(s, hd, s, dsgt, qn, Gm::new(dkt.ptr, h * hd, true).batch(s * h * hd, hd, 1), 1.0, 0.0, bt)?;
                                let (pk, acc) = gr.slot(dev, k, false)?;
                                group_sum(dev, dkt.ptr, pk, n, hkv, g, hd, acc)?;
                            }
                        }
                    }
                }
                Op::Ffn { gu, act } => {
                    let (x, wgu, wdn) = (&ins[0], &ins[1], &ins[2]);
                    let (n, d, f2, o) = (x.rows, x.cols, wgu.rows, wdn.rows);
                    let f = f2 / 2;
                    if wdn.rg {
                        let (p, acc) = gr.slot(dev, wdn, false)?;
                        let beta = if acc { 1.0 } else { 0.0 };
                        dev.gemm(o, f, n, Gm::new(dy.ptr, o, false), Gm::new(act.ptr, f, false), Gm::new(p, f, true), 1.0, beta, Batch::ONE)?;
                    }
                    if x.rg || wgu.rg {
                        // d(gate, up) from dy W_dn, fused or through dF and k_swiglu_bwd
                        let dgu = dev.alloc(n * f2)?;
                        let (dyg, wdg) = (Gm::new(dy.ptr, o, true), Gm::new(wdn.ptr(), f, false));
                        if !dev.gemm_dswiglu(n, f, o, dyg, wdg, Gm::new(dgu.ptr, f2, true), gu.ptr, f2, 0.0)? {
                            let df = dev.alloc(n * f)?;
                            dev.gemm(n, f, o, dyg, wdg, Gm::new(df.ptr, f, true), 1.0, 0.0, Batch::ONE)?;
                            dev.launch(
                                "k_swiglu_bwd",
                                Dev::grid1(n * f),
                                256,
                                &[A::P(gu.ptr), A::P(df.ptr), A::P(dgu.ptr), A::I(n as i32), A::I(f as i32), A::I(0), A::I(1)],
                            )?;
                        }
                        if x.rg {
                            let (p, acc) = gr.slot(dev, x, false)?;
                            let beta = if acc { 1.0 } else { 0.0 };
                            dev.gemm(n, d, f2, Gm::new(dgu.ptr, f2, true), Gm::new(wgu.ptr(), d, false), Gm::new(p, d, true), 1.0, beta, Batch::ONE)?;
                        }
                        if wgu.rg {
                            let (p, acc) = gr.slot(dev, wgu, false)?;
                            let beta = if acc { 1.0 } else { 0.0 };
                            dev.gemm(f2, d, n, Gm::new(dgu.ptr, f2, false), Gm::new(x.ptr(), d, false), Gm::new(p, d, true), 1.0, beta, Batch::ONE)?;
                        }
                    }
                }
                Op::Swiglu { il } => {
                    let x = &ins[0];
                    if x.rg {
                        let (p, acc) = gr.slot(dev, x, false)?;
                        let (n, f) = (x.rows, x.cols / 2);
                        dev.launch(
                            "k_swiglu_bwd",
                            Dev::grid1(n * f),
                            256,
                            &[A::P(x.ptr()), A::P(dy.ptr), A::P(p), A::I(n as i32), A::I(f as i32), A::I(acc as i32), A::I(il as i32)],
                        )?;
                    }
                }
                Op::Fwht { b } => {
                    let x = &ins[0];
                    if x.rg {
                        let (p, acc) = gr.slot(dev, x, false)?;
                        fwht_k(dev, dy.ptr, p, x.rows, x.cols, b, acc)?;
                    }
                }
                Op::LinearW { v } => {
                    let (x, sc) = (&ins[0], &ins[1]);
                    let (n, k, m) = (x.rows, x.cols, &v.m);
                    if x.rg {
                        let (p, acc) = gr.slot(dev, x, false)?;
                        let beta = if acc { 1.0 } else { 0.0 };
                        dev.gemm_w(n, k, v.rows, Gm::new(dy.ptr, v.rows, true), v.codes(), k, false, v.scales(), m.cb.ptr, m.gs, Gm::new(p, k, true), 1.0, beta)?;
                    }
                    if sc.rg {
                        // dW of row chunks (dy^T x), reduced onto the scales of each group
                        let (ps, _) = gr.slot(dev, sc, true)?;
                        let ng = k / m.gs;
                        let rc = v.rows.min((64 << 20) / (4 * k)).max(1);
                        let dw = dev.alloc(rc * k)?;
                        let mut r0 = 0;
                        while r0 < v.rows {
                            let r = rc.min(v.rows - r0);
                            dev.gemm(r, k, n, Gm::new(dy.ptr + 4 * r0 as u64, v.rows, false), Gm::new(x.ptr(), k, false), Gm::new(dw.ptr, k, true), 1.0, 0.0, Batch::ONE)?;
                            let warps = r * ng;
                            dev.launch(
                                "k_wq_dscale",
                                (warps.div_ceil(8) as u32, 1, 1),
                                256,
                                &[
                                    A::P(dw.ptr),
                                    A::P(v.codes() + (r0 * k) as u64),
                                    A::P(m.cb.ptr),
                                    A::P(ps + (4 * (v.row0 + r0) * ng) as u64),
                                    A::I(r as i32),
                                    A::I(k as i32),
                                    A::I(m.gs as i32),
                                ],
                            )?;
                            r0 += r;
                        }
                    }
                }
                Op::Add { s } => {
                    let (a, b) = (&ins[0], &ins[1]);
                    if b.rg {
                        let (p, acc) = gr.slot(dev, b, false)?;
                        dev.launch("k_axpy", Dev::grid1(b.n()), 256, &[A::P(dy.ptr), A::P(p), A::L(b.n() as i64), A::F(s), A::I(acc as i32)])?;
                    }
                    if a.rg {
                        if gr.map.contains_key(&a.id) {
                            let p = gr.map[&a.id].ptr;
                            dev.launch("k_axpy", Dev::grid1(a.n()), 256, &[A::P(dy.ptr), A::P(p), A::L(a.n() as i64), A::F(1.0), A::I(1)])?;
                        } else {
                            // nothing else holds dy: it becomes a's gradient
                            gr.map.insert(a.id, dy.clone());
                        }
                    }
                }
            }
        }
        if !seeded {
            return Err("backward: root not on the tape".into());
        }
        Ok(gr)
    }
}

fn rope_k(dev: &Dev, x: u64, y: u64, n: usize, nh: usize, hd: usize, s: usize, pos0: usize, lbase: f32, dir: f32, acc: bool, invf: u64) -> R<()> {
    dev.launch(
        "k_rope",
        Dev::grid1(n * nh * hd / 2),
        256,
        &[
            A::P(x),
            A::P(y),
            A::I(n as i32),
            A::I(nh as i32),
            A::I(hd as i32),
            A::I(s as i32),
            A::I(pos0 as i32),
            A::F(lbase),
            A::F(dir),
            A::I(acc as i32),
            A::P(invf),
        ],
    )
}

fn fwht_k(dev: &Dev, x: u64, y: u64, rows: usize, cols: usize, b: usize, acc: bool) -> R<()> {
    dev.launch("k_fwht", ((cols / b) as u32, rows as u32, 1), 256, &[A::P(x), A::P(y), A::I(cols as i32), A::I(b as i32), A::I(acc as i32)])
}

fn group_sum(dev: &Dev, x: u64, y: u64, n: usize, hkv: usize, g: usize, hd: usize, acc: bool) -> R<()> {
    dev.launch(
        "k_group_sum",
        Dev::grid1(n * hkv * hd),
        256,
        &[A::P(x), A::P(y), A::I(n as i32), A::I(hkv as i32), A::I(g as i32), A::I(hd as i32), A::I(acc as i32)],
    )
}
