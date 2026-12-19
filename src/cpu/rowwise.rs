//! Row-parallel memory-bound kernels (used when an op could not be fused, and by the
//! unfused ablation): LayerNorm, bias add, GELU, add, column slice, causal softmax.
use super::simd::{exp512, gelu512, layernorm_row, mask};
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug)]
pub enum RowOp {
    LayerNorm { gamma: *const f32, beta: *const f32, eps: f32 },
    BiasAdd { b: *const f32 },
    Gelu,
    Add { y: *const f32, ldy: usize },
    /// out = x[:, start .. start+cols]
    Slice { start: usize },
    /// row r holds query (r % s): softmax over j <= r % s, zero elsewhere
    CausalSoftmax { s: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct RowKern {
    pub op: RowOp,
    pub rows: usize,
    pub cols: usize,
    pub x: *const f32,
    pub ldx: usize,
    pub out: *mut f32,
    pub ldo: usize,
    pub ntasks: usize,
}
unsafe impl Send for RowKern {}
unsafe impl Sync for RowKern {}

impl RowKern {
    pub unsafe fn run_task(&self, task: usize, _tid: usize) {
        unsafe {
            let r0 = task * self.rows / self.ntasks;
            let r1 = (task + 1) * self.rows / self.ntasks;
            for r in r0..r1 {
                let x = self.x.add(r * self.ldx);
                let o = self.out.add(r * self.ldo);
                self.row(r, x, o);
            }
        }
    }

    #[inline(always)]
    unsafe fn row(&self, r: usize, x: *const f32, o: *mut f32) {
        unsafe {
            let n = self.cols;
            match self.op {
                RowOp::LayerNorm { gamma, beta, eps } => layernorm_row(x, n, gamma, beta, eps, o, 16),
                RowOp::BiasAdd { b } => ew(n, |j, m| {
                    let v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, x.add(j)), _mm512_maskz_loadu_ps(m, b.add(j)));
                    _mm512_mask_storeu_ps(o.add(j), m, v)
                }),
                RowOp::Gelu => ew(n, |j, m| _mm512_mask_storeu_ps(o.add(j), m, gelu512(_mm512_maskz_loadu_ps(m, x.add(j))))),
                RowOp::Add { y, ldy } => {
                    let yr = y.add(r * ldy);
                    ew(n, |j, m| {
                        let v = _mm512_add_ps(_mm512_maskz_loadu_ps(m, x.add(j)), _mm512_maskz_loadu_ps(m, yr.add(j)));
                        _mm512_mask_storeu_ps(o.add(j), m, v)
                    })
                }
                RowOp::Slice { start } => ew(n, |j, m| _mm512_mask_storeu_ps(o.add(j), m, _mm512_maskz_loadu_ps(m, x.add(start + j)))),
                RowOp::CausalSoftmax { s } => {
                    let valid = r % s + 1;
                    let mut mx = _mm512_set1_ps(f32::NEG_INFINITY);
                    ew(valid, |j, m| mx = _mm512_mask_max_ps(mx, m, mx, _mm512_maskz_loadu_ps(m, x.add(j))));
                    let vmax = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
                    let mut sum = _mm512_setzero_ps();
                    ew(valid, |j, m| {
                        let e = _mm512_maskz_mov_ps(m, exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x.add(j)), vmax)));
                        sum = _mm512_add_ps(sum, e);
                        _mm512_mask_storeu_ps(o.add(j), m, e)
                    });
                    let inv = _mm512_set1_ps(1.0 / _mm512_reduce_add_ps(sum));
                    ew(valid, |j, m| _mm512_mask_storeu_ps(o.add(j), m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, o.add(j)), inv)));
                    ew(n - valid, |j, m| _mm512_mask_storeu_ps(o.add(valid + j), m, _mm512_setzero_ps()));
                }
            }
        }
    }
}

#[inline(always)]
fn ew(n: usize, mut f: impl FnMut(usize, __mmask16)) {
    let mut j = 0;
    while j < n {
        f(j, mask(n - j));
        j += 16;
    }
}
