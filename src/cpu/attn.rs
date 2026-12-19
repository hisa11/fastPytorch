//! Causal multi-head attention.
//!
//! `Attn`: fused flash-attention (online softmax).  One task = (batch, head, 16-row
//! query tile).  The S x S score matrix never exists: a 16x16 score tile lives in one
//! zmm per query row, the running max/sum/output accumulators live in L1, and keys
//! past the causal diagonal are never even loaded.  Q, K, V are read in place from
//! the packed QKV projection (no head split / transpose copies), and the output tile
//! is written back over the Q columns it was computed from (planner `ColumnView`).
//!
//! `Scores` / `Softmax` / `Apply`: the unfused primitives (ablation baseline).
use super::simd::{exp512, mask};
use std::arch::x86_64::*;

pub const BQ: usize = 16;
pub const BK: usize = 16;
const DH_MAX: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct Attn {
    pub b: usize,
    pub s: usize,
    pub h: usize,
    pub dh: usize,
    pub scale: f32,
    pub qkv: *const f32,
    pub ld_in: usize,
    pub q_col: usize,
    pub k_col: usize,
    pub v_col: usize,
    pub out: *mut f32,
    pub ld_out: usize,
}
unsafe impl Send for Attn {}
unsafe impl Sync for Attn {}

#[repr(align(64))]
struct Aligned<T>(T);

impl Attn {
    pub fn nqt(&self) -> usize {
        self.s.div_ceil(BQ)
    }
    pub fn ntasks(&self) -> usize {
        self.b * self.h * self.nqt()
    }
    /// Work of a task ~ number of key tiles it visits (causal triangle).
    pub fn cost(&self, task: usize) -> u64 {
        (task % self.nqt() + 1) as u64
    }

    pub unsafe fn run_task(&self, task: usize, _tid: usize) {
        unsafe {
            match self.dh / 16 {
                1 => self.run::<1>(task),
                2 => self.run::<2>(task),
                4 => self.run::<4>(task),
                8 => self.run::<8>(task),
                _ => unreachable!("head dim {} unsupported", self.dh),
            }
        }
    }

    #[inline(always)]
    unsafe fn run<const DV: usize>(&self, task: usize) {
        unsafe {
            let dh = DV * 16;
            let nqt = self.nqt();
            let qt = task % nqt;
            let bh = task / nqt;
            let (bb, hh) = (bh / self.h, bh % self.h);
            let q0 = qt * BQ;
            let nq = BQ.min(self.s - q0);
            let row0 = bb * self.s;
            let head = hh * dh;

            let mut qs = Aligned([[0f32; DH_MAX]; BQ]);
            let mut kt_s = Aligned([[0f32; BK]; DH_MAX]);
            let mut o = [[_mm512_setzero_ps(); DV]; BQ];
            let mut m = [f32::NEG_INFINITY; BQ];
            let mut l = [0f32; BQ];
            let vscale = _mm512_set1_ps(self.scale);
            for i in 0..nq {
                let src = self.qkv.add((row0 + q0 + i) * self.ld_in + self.q_col + head);
                for d in 0..DV {
                    _mm512_storeu_ps(qs.0[i].as_mut_ptr().add(d * 16), _mm512_mul_ps(_mm512_loadu_ps(src.add(d * 16)), vscale));
                }
            }
            let kend = q0 + nq; // causal: keys [0, kend)
            let mut kt = 0;
            while kt < kend {
                let nk = BK.min(kend - kt);
                for j in 0..nk {
                    let src = self.qkv.add((row0 + kt + j) * self.ld_in + self.k_col + head);
                    for d in 0..dh {
                        kt_s.0[d][j] = *src.add(d);
                    }
                }
                let vbase = self.qkv.add((row0 + kt) * self.ld_in + self.v_col + head);
                for i in 0..nq {
                    let qi = q0 + i;
                    if kt > qi {
                        continue;
                    }
                    let valid = (qi - kt + 1).min(nk);
                    let mut sv = _mm512_setzero_ps();
                    for d in 0..dh {
                        sv = _mm512_fmadd_ps(_mm512_set1_ps(qs.0[i][d]), _mm512_load_ps(kt_s.0[d].as_ptr()), sv);
                    }
                    let msk = mask(valid);
                    let mx = _mm512_mask_reduce_max_ps(msk, sv);
                    let mnew = m[i].max(mx);
                    let p = _mm512_maskz_mov_ps(msk, exp512(_mm512_sub_ps(sv, _mm512_set1_ps(mnew))));
                    let alpha = (m[i] - mnew).exp();
                    l[i] = l[i] * alpha + _mm512_reduce_add_ps(p);
                    m[i] = mnew;
                    let mut pa = Aligned([0f32; 16]);
                    _mm512_store_ps(pa.0.as_mut_ptr(), p);
                    let va = _mm512_set1_ps(alpha);
                    for d in 0..DV {
                        o[i][d] = _mm512_mul_ps(o[i][d], va);
                    }
                    for j in 0..valid {
                        let pj = _mm512_set1_ps(pa.0[j]);
                        let vr = vbase.add(j * self.ld_in);
                        for d in 0..DV {
                            o[i][d] = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vr.add(d * 16)), o[i][d]);
                        }
                    }
                }
                kt += nk;
            }
            for i in 0..nq {
                let inv = _mm512_set1_ps(1.0 / l[i]);
                let dst = self.out.add((row0 + q0 + i) * self.ld_out + head);
                for d in 0..DV {
                    _mm512_storeu_ps(dst.add(d * 16), _mm512_mul_ps(o[i][d], inv));
                }
            }
        }
    }
}

/// Unfused: scores[(b*H+h)*S + i, j] = scale * q_h[i] . k_h[j]   (full S x S, like eager math SDPA)
#[derive(Clone, Copy, Debug)]
pub struct Scores {
    pub b: usize,
    pub s: usize,
    pub h: usize,
    pub dh: usize,
    pub scale: f32,
    pub q: *const f32,
    pub ldq: usize,
    pub k: *const f32,
    pub ldk: usize,
    pub out: *mut f32,
    pub ldo: usize,
}
unsafe impl Send for Scores {}
unsafe impl Sync for Scores {}

impl Scores {
    pub fn ntasks(&self) -> usize {
        self.b * self.h
    }
    pub unsafe fn run_task(&self, task: usize, _tid: usize) {
        unsafe {
            let (bb, hh) = (task / self.h, task % self.h);
            for i in 0..self.s {
                let qr = self.q.add((bb * self.s + i) * self.ldq + hh * self.dh);
                let orow = self.out.add(((bb * self.h + hh) * self.s + i) * self.ldo);
                for j in 0..self.s {
                    let kr = self.k.add((bb * self.s + j) * self.ldk + hh * self.dh);
                    let mut acc = _mm512_setzero_ps();
                    let mut d = 0;
                    while d < self.dh {
                        let mk = mask(self.dh - d);
                        acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mk, qr.add(d)), _mm512_maskz_loadu_ps(mk, kr.add(d)), acc);
                        d += 16;
                    }
                    *orow.add(j) = _mm512_reduce_add_ps(acc) * self.scale;
                }
            }
        }
    }
}

/// Unfused: out[bh-row i] = sum_j p[i, j] v_h[j]
#[derive(Clone, Copy, Debug)]
pub struct Apply {
    pub b: usize,
    pub s: usize,
    pub h: usize,
    pub dh: usize,
    pub p: *const f32,
    pub ldp: usize,
    pub v: *const f32,
    pub ldv: usize,
    pub out: *mut f32,
    pub ldo: usize,
}
unsafe impl Send for Apply {}
unsafe impl Sync for Apply {}

impl Apply {
    pub fn ntasks(&self) -> usize {
        self.b * self.h
    }
    pub unsafe fn run_task(&self, task: usize, _tid: usize) {
        unsafe {
            let (bb, hh) = (task / self.h, task % self.h);
            let dv = self.dh.div_ceil(16);
            for i in 0..self.s {
                let prow = self.p.add(((bb * self.h + hh) * self.s + i) * self.ldp);
                let mut acc = [_mm512_setzero_ps(); DH_MAX / 16];
                for j in 0..self.s {
                    let pj = _mm512_set1_ps(*prow.add(j));
                    let vr = self.v.add((bb * self.s + j) * self.ldv + hh * self.dh);
                    for d in 0..dv {
                        let mk = mask(self.dh - d * 16);
                        acc[d] = _mm512_fmadd_ps(pj, _mm512_maskz_loadu_ps(mk, vr.add(d * 16)), acc[d]);
                    }
                }
                let dst = self.out.add((bb * self.s + i) * self.ldo + hh * self.dh);
                for d in 0..dv {
                    _mm512_mask_storeu_ps(dst.add(d * 16), mask(self.dh - d * 16), acc[d]);
                }
            }
        }
    }
}
