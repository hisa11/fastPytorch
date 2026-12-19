//! AVX-512 GEMM with fused LayerNorm prologue and register-resident epilogue.
//!
//! C[M,N] = epilogue( prologue(A)[M,K] @ W^T ),  W given in PyTorch layout [N,K].
//!
//! * W is packed once at compile time into NR-wide column panels `[panel][k][NR]`
//!   (contiguous, 64 B aligned) -> the micro-kernel streams it with aligned loads.
//! * Micro-kernel MR x NR = 12 x 32 on a packed, k-interleaved A panel
//!   ([K/16][12][16]): 24 zmm accumulators + 2 B registers; one A base pointer, so
//!   every broadcast is a constant displacement folded into the FMA ({1to16}).
//!   Per k step: 2 loads of B, 24 FMAs (Zen 4: one 512-bit FMA / cycle).
//!   A plain 12-row kernel needs 12 row pointers + index + B + bound > 15 GPRs and
//!   spilled (56 stack reloads per 48 FMAs); A without a prologue therefore uses
//!   an 8 x 32 direct kernel (8 row bases + shared index fit).
//! * Epilogue (bias, GELU, residual) is applied to the accumulators in registers
//!   and the tile is stored exactly once: the un-activated GEMM result never
//!   exists in memory.
//! * Prologue (LayerNorm) normalises MR rows at a time straight into the per-thread
//!   packed A panel (L1/L2 resident) right before use: the LN output never exists
//!   as a tensor and the packing costs nothing extra.
use super::simd::{gelu512, layernorm_row, mask};
use std::arch::x86_64::*;

/// rows of the packed (LayerNorm-staged) micro-kernel
pub const MR: usize = 12;
/// rows of the direct micro-kernel (A read in place)
pub const MRD: usize = 8;
pub const NR: usize = 32;

/// Floats of one thread's packed A panel ([ceil(K/16)][MR][16]).
pub fn packed_a_len(k: usize) -> usize {
    MR * k.div_ceil(16) * 16
}

pub fn packed_len(n: usize, k: usize) -> usize {
    n.div_ceil(NR) * k * NR
}

/// Pack W[N,K] (row-major) into `[n/NR][K][NR]`, zero padding the last panel.
pub fn pack_b(w: &[f32], n: usize, k: usize, dst: &mut [f32]) {
    assert!(dst.len() >= packed_len(n, k));
    let np = n.div_ceil(NR);
    for p in 0..np {
        for kk in 0..k {
            let d = &mut dst[(p * k + kk) * NR..(p * k + kk + 1) * NR];
            for (j, dj) in d.iter_mut().enumerate() {
                let col = p * NR + j;
                *dj = if col < n { w[col * k + kk] } else { 0.0 };
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: *const f32,
    pub lda: usize,
    pub bp: *const f32,
    pub bias: *const f32,
    pub gelu: bool,
    pub res: *const f32,
    pub ldr: usize,
    pub c: *mut f32,
    pub ldc: usize,
    pub ln_gamma: *const f32,
    pub ln_beta: *const f32,
    pub ln_eps: f32,
    /// rows per task, #row tiles, #column chunks
    pub mc: usize,
    pub n_mt: usize,
    pub n_nc: usize,
    /// per-thread scratch (floats, MR x K), used for the LayerNorm-staged A micro-block
    pub scratch: *mut f32,
    pub scratch_stride: usize,
}
unsafe impl Send for Gemm {}
unsafe impl Sync for Gemm {}

/// Task decomposition.  Column chunks are spread over threads first so that each
/// thread always owns the same slice of W: across repeated inferences that slice
/// stays hot in the core's private L2 (static affinity == CPU-side "L2 pinning").
pub fn partition(m: usize, n: usize, threads: usize) -> (usize, usize, usize) {
    const MC_MAX: usize = 96;
    let np = n.div_ceil(NR);
    let n_nc = np.min(threads).max(1);
    let mut n_mt = m.div_ceil(MC_MAX);
    if n_nc * n_mt < threads {
        n_mt = n_mt.max(threads.div_ceil(n_nc)).min(m.div_ceil(MR)).max(1);
    }
    let mc = m.div_ceil(n_mt).div_ceil(MR) * MR;
    let n_mt = m.div_ceil(mc);
    (mc, n_mt, n_nc)
}

impl Gemm {
    pub fn ntasks(&self) -> usize {
        self.n_mt * self.n_nc
    }
    pub fn has_ln(&self) -> bool {
        !self.ln_gamma.is_null()
    }
    /// Task id -> thread mapping: task t runs on thread t % threads (row-tile major
    /// enumeration keeps column chunk c on thread c for every row tile).
    pub fn assign(&self, threads: usize) -> Vec<Vec<u32>> {
        let mut v = vec![Vec::new(); threads];
        for t in 0..self.ntasks() {
            v[t % threads].push(t as u32);
        }
        v
    }

    pub unsafe fn run_task(&self, task: usize, tid: usize) {
        unsafe {
            let mt = task / self.n_nc;
            let c = task % self.n_nc;
            let r0 = mt * self.mc;
            let rows = self.mc.min(self.m - r0);
            let np = self.n.div_ceil(NR);
            let p0 = c * np / self.n_nc;
            let p1 = (c + 1) * np / self.n_nc;
            if self.has_ln() {
                // LayerNorm prologue: normalise one MR-row micro-block straight into this
                // thread's packed, k-interleaved A panel ([K/16][MR][16], L1/L2 resident)
                // and sweep it across every column panel of the chunk while it is hot.
                let buf = self.scratch.add(tid * self.scratch_stride);
                let mut i = 0;
                while i < rows {
                    let mrv = MR.min(rows - i);
                    for r in 0..mrv {
                        layernorm_row(
                            self.a.add((r0 + i + r) * self.lda),
                            self.k,
                            self.ln_gamma,
                            self.ln_beta,
                            self.ln_eps,
                            buf.add(r * 16),
                            MR * 16,
                        );
                    }
                    for p in p0..p1 {
                        self.dispatch_packed(mrv, buf, self.bp.add(p * self.k * NR), r0 + i, p * NR);
                    }
                    i += mrv;
                }
            } else {
                // plain A: keep one B panel hot and sweep the task's row blocks over it
                let a = self.a.add(r0 * self.lda);
                for p in p0..p1 {
                    let bpanel = self.bp.add(p * self.k * NR);
                    let mut i = 0;
                    while i < rows {
                        let mrv = MRD.min(rows - i);
                        self.dispatch_direct(mrv, a.add(i * self.lda), bpanel, r0 + i, p * NR);
                        i += mrv;
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn dispatch_packed(&self, mrv: usize, ap: *const f32, bpanel: *const f32, row: usize, col: usize) {
        unsafe {
            match mrv {
                12 => self.tile_packed::<12>(ap, bpanel, row, col),
                11 => self.tile_packed::<11>(ap, bpanel, row, col),
                10 => self.tile_packed::<10>(ap, bpanel, row, col),
                9 => self.tile_packed::<9>(ap, bpanel, row, col),
                8 => self.tile_packed::<8>(ap, bpanel, row, col),
                7 => self.tile_packed::<7>(ap, bpanel, row, col),
                6 => self.tile_packed::<6>(ap, bpanel, row, col),
                5 => self.tile_packed::<5>(ap, bpanel, row, col),
                4 => self.tile_packed::<4>(ap, bpanel, row, col),
                3 => self.tile_packed::<3>(ap, bpanel, row, col),
                2 => self.tile_packed::<2>(ap, bpanel, row, col),
                _ => self.tile_packed::<1>(ap, bpanel, row, col),
            }
        }
    }

    #[inline(always)]
    unsafe fn dispatch_direct(&self, mrv: usize, a: *const f32, bpanel: *const f32, row: usize, col: usize) {
        unsafe {
            match mrv {
                8 => self.tile_direct::<8>(a, bpanel, row, col),
                7 => self.tile_direct::<7>(a, bpanel, row, col),
                6 => self.tile_direct::<6>(a, bpanel, row, col),
                5 => self.tile_direct::<5>(a, bpanel, row, col),
                4 => self.tile_direct::<4>(a, bpanel, row, col),
                3 => self.tile_direct::<3>(a, bpanel, row, col),
                2 => self.tile_direct::<2>(a, bpanel, row, col),
                _ => self.tile_direct::<1>(a, bpanel, row, col),
            }
        }
    }

    /// MRV x 32 tile from the packed A panel: one A base pointer, every broadcast is a
    /// constant displacement (folds into the FMA's {1to16} memory operand).
    #[inline(always)]
    unsafe fn tile_packed<const MRV: usize>(&self, ap: *const f32, bpanel: *const f32, row0: usize, col0: usize) {
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 2]; MRV];
            let kb = self.k / 16;
            for blk in 0..kb {
                let a0 = ap.add(blk * MR * 16);
                let b0p = bpanel.add(blk * 16 * NR);
                for j in 0..16 {
                    let ak = a0.add(j);
                    let bk = b0p.add(j * NR);
                    let b0 = _mm512_load_ps(bk);
                    let b1 = _mm512_load_ps(bk.add(16));
                    for i in 0..MRV {
                        let av = _mm512_set1_ps(*ak.add(i * 16));
                        acc[i][0] = _mm512_fmadd_ps(av, b0, acc[i][0]);
                        acc[i][1] = _mm512_fmadd_ps(av, b1, acc[i][1]);
                    }
                }
            }
            let a0 = ap.add(kb * MR * 16);
            for kk in kb * 16..self.k {
                let j = kk - kb * 16;
                let bk = bpanel.add(kk * NR);
                let b0 = _mm512_load_ps(bk);
                let b1 = _mm512_load_ps(bk.add(16));
                for i in 0..MRV {
                    let av = _mm512_set1_ps(*a0.add(i * 16 + j));
                    acc[i][0] = _mm512_fmadd_ps(av, b0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(av, b1, acc[i][1]);
                }
            }
            self.epilogue(&acc, row0, col0);
        }
    }

    /// MRV (<= MRD = 8) x 32 tile reading A rows in place: MRV row bases + one shared
    /// k index fit the 15 usable GPRs, so nothing spills.
    #[inline(always)]
    unsafe fn tile_direct<const MRV: usize>(&self, a: *const f32, bpanel: *const f32, row0: usize, col0: usize) {
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 2]; MRV];
            let mut arow = [std::ptr::null::<f32>(); MRV];
            for i in 0..MRV {
                arow[i] = a.add(i * self.lda);
            }
            let mut b = bpanel;
            for kk in 0..self.k {
                let b0 = _mm512_load_ps(b);
                let b1 = _mm512_load_ps(b.add(16));
                for i in 0..MRV {
                    let av = _mm512_set1_ps(*arow[i].add(kk));
                    acc[i][0] = _mm512_fmadd_ps(av, b0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(av, b1, acc[i][1]);
                }
                b = b.add(NR);
            }
            self.epilogue(&acc, row0, col0);
        }
    }

    /// Bias, GELU and residual applied to the accumulators; the tile is stored once.
    #[inline(always)]
    unsafe fn epilogue<const MRV: usize>(&self, acc: &[[__m512; 2]; MRV], row0: usize, col0: usize) {
        unsafe {
            let nrem = self.n - col0;
            let m0 = mask(nrem.min(16));
            let m1 = mask(nrem.saturating_sub(16).min(16));
            let (bias0, bias1) = if self.bias.is_null() {
                (_mm512_setzero_ps(), _mm512_setzero_ps())
            } else {
                (
                    _mm512_maskz_loadu_ps(m0, self.bias.add(col0)),
                    _mm512_maskz_loadu_ps(m1, self.bias.add(col0 + 16)),
                )
            };
            for i in 0..MRV {
                let row = row0 + i;
                let mut v0 = _mm512_add_ps(acc[i][0], bias0);
                let mut v1 = _mm512_add_ps(acc[i][1], bias1);
                if self.gelu {
                    v0 = gelu512(v0);
                    v1 = gelu512(v1);
                }
                if !self.res.is_null() {
                    let r = self.res.add(row * self.ldr + col0);
                    v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(m0, r));
                    v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m1, r.add(16)));
                }
                let cp = self.c.add(row * self.ldc + col0);
                _mm512_mask_storeu_ps(cp, m0, v0);
                _mm512_mask_storeu_ps(cp.add(16), m1, v1);
            }
        }
    }
}
