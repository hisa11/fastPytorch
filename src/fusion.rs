//! Kernel IR + fusion pass.
//!
//! Patterns (all matched only through single-consumer intermediates, so no work is
//! ever duplicated and no intermediate that someone else needs is dropped):
//!   LayerNorm -> MatMul -> BiasAdd -> [Gelu] -> [Add residual]   ==> Gemm (LN prologue, register epilogue)
//!   SliceCols x3 -> AttnScores -> CausalSoftmax -> AttnApply     ==> Attention (flash, reads packed QKV)
use crate::ir::{Graph, NONE, Op, TId, TKind};

#[derive(Clone, Debug)]
pub struct GemmK {
    pub a: TId,
    pub w: TId,
    pub out: TId,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// LayerNorm applied to rows of `a` while staging them (gamma, beta, eps).
    pub ln: Option<(TId, TId, f32)>,
    pub bias: Option<TId>,
    pub gelu: bool,
    pub residual: Option<TId>,
}

#[derive(Clone, Debug)]
pub struct AttnK {
    pub qkv: TId,
    pub q_col: usize,
    pub k_col: usize,
    pub v_col: usize,
    pub out: TId,
    pub b: usize,
    pub s: usize,
    pub h: usize,
    pub dh: usize,
    pub scale: f32,
}

#[derive(Clone, Debug)]
pub enum Kern {
    Gemm(GemmK),
    Attention(AttnK),
    LayerNorm { x: TId, gamma: TId, beta: TId, out: TId, eps: f32 },
    BiasAdd { x: TId, b: TId, out: TId },
    Gelu { x: TId, out: TId },
    Add { a: TId, b: TId, out: TId },
    SliceCols { x: TId, out: TId, start: usize, len: usize },
    AttnScores { q: TId, k: TId, out: TId, b: usize, s: usize, h: usize, dh: usize, scale: f32 },
    CausalSoftmax { x: TId, out: TId, s: usize },
    AttnApply { p: TId, v: TId, out: TId, b: usize, s: usize, h: usize, dh: usize },
}

/// How a kernel may overwrite one of its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Alias {
    /// Element (r,c) of the output is written only after (r,c) of the input was read
    /// by the same thread, and nothing else reads that element afterwards.
    Same,
    /// Output (r, c) lives at input (r, col + c): the kernel stages all of input
    /// columns [col, col+out_cols) of a row-tile before writing it back.
    ColumnView { col: usize },
}

impl Kern {
    pub fn out(&self) -> TId {
        match self {
            Kern::Gemm(g) => g.out,
            Kern::Attention(a) => a.out,
            Kern::LayerNorm { out, .. }
            | Kern::BiasAdd { out, .. }
            | Kern::Gelu { out, .. }
            | Kern::Add { out, .. }
            | Kern::SliceCols { out, .. }
            | Kern::AttnScores { out, .. }
            | Kern::CausalSoftmax { out, .. }
            | Kern::AttnApply { out, .. } => *out,
        }
    }

    /// Every tensor read (weights included).
    pub fn reads(&self) -> Vec<TId> {
        match self {
            Kern::Gemm(g) => {
                let mut v = vec![g.a, g.w];
                if let Some((gm, bt, _)) = g.ln {
                    v.extend([gm, bt]);
                }
                v.extend(g.bias);
                v.extend(g.residual);
                v
            }
            Kern::Attention(a) => vec![a.qkv],
            Kern::LayerNorm { x, gamma, beta, .. } => vec![*x, *gamma, *beta],
            Kern::BiasAdd { x, b, .. } => vec![*x, *b],
            Kern::Gelu { x, .. } => vec![*x],
            Kern::Add { a, b, .. } => vec![*a, *b],
            Kern::SliceCols { x, .. } => vec![*x],
            Kern::AttnScores { q, k, .. } => vec![*q, *k],
            Kern::CausalSoftmax { x, .. } => vec![*x],
            Kern::AttnApply { p, v, .. } => vec![*p, *v],
        }
    }

    /// In-place opportunity declared by the kernel implementation.
    pub fn inplace(&self) -> Option<(TId, Alias)> {
        match self {
            // epilogue reads residual(r,c) right before writing out(r,c); A is a
            // different tensor, so overwriting the residual is race free.
            Kern::Gemm(g) => g.residual.filter(|&r| r != g.a).map(|r| (r, Alias::Same)),
            Kern::Attention(a) => Some((a.qkv, Alias::ColumnView { col: a.q_col })),
            Kern::BiasAdd { x, .. } | Kern::Gelu { x, .. } | Kern::CausalSoftmax { x, .. } => Some((*x, Alias::Same)),
            Kern::LayerNorm { x, .. } => Some((*x, Alias::Same)),
            Kern::Add { a, .. } => Some((*a, Alias::Same)),
            _ => None,
        }
    }

    pub fn name(&self) -> String {
        match self {
            Kern::Gemm(g) => {
                let mut s = String::from("gemm");
                if g.ln.is_some() {
                    s = format!("ln+{s}");
                }
                if g.bias.is_some() {
                    s += "+bias";
                }
                if g.gelu {
                    s += "+gelu";
                }
                if g.residual.is_some() {
                    s += "+res";
                }
                format!("{s} [{}x{}x{}]", g.m, g.n, g.k)
            }
            Kern::Attention(a) => format!("flash_attn causal [B{} S{} H{} Dh{}]", a.b, a.s, a.h, a.dh),
            Kern::LayerNorm { .. } => "layernorm".into(),
            Kern::BiasAdd { .. } => "bias_add".into(),
            Kern::Gelu { .. } => "gelu".into(),
            Kern::Add { .. } => "add".into(),
            Kern::SliceCols { .. } => "slice_copy".into(),
            Kern::AttnScores { .. } => "attn_scores".into(),
            Kern::CausalSoftmax { .. } => "causal_softmax".into(),
            Kern::AttnApply { .. } => "attn_apply".into(),
        }
    }
}

fn lower_op(g: &Graph, i: usize) -> Kern {
    let [a, b, c] = g.op_in[i];
    let out = g.op_out[i];
    match g.op[i] {
        Op::LayerNorm { eps } => Kern::LayerNorm { x: a, gamma: b, beta: c, out, eps },
        Op::MatMul => Kern::Gemm(GemmK {
            a,
            w: b,
            out,
            m: g.rows(a),
            n: g.rows(b),
            k: g.cols(a),
            ln: None,
            bias: None,
            gelu: false,
            residual: None,
        }),
        Op::BiasAdd => Kern::BiasAdd { x: a, b, out },
        Op::Gelu => Kern::Gelu { x: a, out },
        Op::Add => Kern::Add { a, b, out },
        Op::SliceCols { start, len } => Kern::SliceCols { x: a, out, start: start as usize, len: len as usize },
        Op::AttnScores { b: bb, s, h, dh, scale } => Kern::AttnScores {
            q: a,
            k: b,
            out,
            b: bb as usize,
            s: s as usize,
            h: h as usize,
            dh: dh as usize,
            scale,
        },
        Op::CausalSoftmax { s } => Kern::CausalSoftmax { x: a, out, s: s as usize },
        Op::AttnApply { b: bb, s, h, dh } => Kern::AttnApply {
            p: a,
            v: b,
            out,
            b: bb as usize,
            s: s as usize,
            h: h as usize,
            dh: dh as usize,
        },
    }
}

/// One kernel per primitive op (the "eager" lowering; used for ablations).
pub fn lower_unfused(g: &Graph) -> Vec<Kern> {
    (0..g.op.len()).map(|i| lower_op(g, i)).collect()
}

/// Fused lowering.
pub fn fuse(g: &Graph) -> Vec<Kern> {
    let n = g.op.len();
    let cons = g.consumers();
    let prod = g.producers();
    let sole = |t: TId| -> Option<usize> {
        let c = &cons[t as usize];
        (c.len() == 1 && !g.is_output(t)).then(|| c[0] as usize)
    };
    let producer = |t: TId| -> Option<usize> {
        let p = prod[t as usize];
        (p != NONE).then_some(p as usize)
    };
    let mut absorbed = vec![false; n];
    let mut emit: Vec<Option<Kern>> = vec![None; n];

    // ---- pass 1: attention, anchored at AttnApply ----
    for i in 0..n {
        let Op::AttnApply { b, s, h, dh } = g.op[i] else { continue };
        let [p, v, _] = g.op_in[i];
        let m = (|| {
            let sm = producer(p).filter(|&o| matches!(g.op[o], Op::CausalSoftmax { .. }) && sole(p) == Some(i))?;
            let sc = g.op_in[sm][0];
            let qk = producer(sc).filter(|_| sole(sc) == Some(sm))?;
            let Op::AttnScores { scale, .. } = g.op[qk] else { return None };
            let [q, k, _] = g.op_in[qk];
            if sole(q) != Some(qk) || sole(k) != Some(qk) || sole(v) != Some(i) {
                return None;
            }
            let slice = |t: TId| -> Option<(usize, TId, usize)> {
                let o = producer(t)?;
                match g.op[o] {
                    Op::SliceCols { start, .. } => Some((o, g.op_in[o][0], start as usize)),
                    _ => None,
                }
            };
            let (qo, qsrc, qc) = slice(q)?;
            let (ko, ksrc, kc) = slice(k)?;
            let (vo, vsrc, vc) = slice(v)?;
            if qsrc != ksrc || qsrc != vsrc {
                return None;
            }
            Some((qsrc, qc, kc, vc, scale, [qo, ko, vo, qk, sm]))
        })();
        if let Some((qkv, q_col, k_col, v_col, scale, abs)) = m {
            for o in abs {
                absorbed[o] = true;
            }
            absorbed[i] = true;
            emit[i] = Some(Kern::Attention(AttnK {
                qkv,
                q_col,
                k_col,
                v_col,
                out: g.op_out[i],
                b: b as usize,
                s: s as usize,
                h: h as usize,
                dh: dh as usize,
                scale,
            }));
        }
    }

    // ---- pass 2: GEMM chains, anchored at MatMul ----
    for i in 0..n {
        if absorbed[i] || g.op[i] != Op::MatMul {
            continue;
        }
        let Kern::Gemm(mut gk) = lower_op(g, i) else { unreachable!() };
        let mut group = vec![i];
        // prologue: LayerNorm whose only consumer is this matmul
        if let Some(lo) = producer(gk.a) {
            if let Op::LayerNorm { eps } = g.op[lo] {
                if sole(gk.a) == Some(i) && !absorbed[lo] {
                    let [x, gm, bt] = g.op_in[lo];
                    gk.a = x;
                    gk.ln = Some((gm, bt, eps));
                    absorbed[lo] = true;
                }
            }
        }
        // epilogue chain: bias -> gelu -> residual add
        let mut cur = gk.out;
        if let Some(j) = sole(cur) {
            let [x, bvec, _] = g.op_in[j];
            if g.op[j] == Op::BiasAdd && x == cur && g.kind(bvec) == TKind::Weight {
                gk.bias = Some(bvec);
                cur = g.op_out[j];
                group.push(j);
            }
        }
        if let Some(j) = sole(cur) {
            if g.op[j] == Op::Gelu {
                gk.gelu = true;
                cur = g.op_out[j];
                group.push(j);
            }
        }
        if let Some(j) = sole(cur) {
            let [x0, x1, _] = g.op_in[j];
            let other = if x0 == cur { x1 } else { x0 };
            if g.op[j] == Op::Add && other != cur && g.kind(other) != TKind::Weight {
                gk.residual = Some(other);
                cur = g.op_out[j];
                group.push(j);
            }
        }
        gk.out = cur;
        for &j in &group {
            absorbed[j] = true;
        }
        emit[*group.last().unwrap()] = Some(Kern::Gemm(gk));
    }

    // ---- pass 3: everything else, one kernel per op ----
    for i in 0..n {
        if !absorbed[i] && emit[i].is_none() {
            emit[i] = Some(lower_op(g, i));
        }
    }
    emit.into_iter().flatten().collect()
}
