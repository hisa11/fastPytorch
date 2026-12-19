//! AVX-512 math helpers (no SVML on stable Rust, so exp is hand written).
use std::arch::x86_64::*;

/// e^x, |rel err| < 2e-7 over the clamped range.  Cody-Waite range reduction to
/// r in [-ln2/2, ln2/2], degree-6 polynomial, `vscalefps` for the 2^n part.
#[inline(always)]
pub unsafe fn exp512(x: __m512) -> __m512 {
    unsafe {
        let x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.376_26)), _mm512_set1_ps(-87.336_54));
        let t = _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E));
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428_606_8e-6), r);
        let mut p = _mm512_set1_ps(1.0 / 720.0);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        _mm512_scalef_ps(p, n)
    }
}

/// GELU, tanh approximation:  0.5 x (1 + tanh(u)) == x * sigmoid(2u),
/// u = sqrt(2/pi) (x + 0.044715 x^3).
#[inline(always)]
pub unsafe fn gelu512(x: __m512) -> __m512 {
    unsafe {
        const C: f32 = 0.797_884_6; // sqrt(2/pi)
        let x2 = _mm512_mul_ps(x, x);
        let inner = _mm512_fmadd_ps(_mm512_mul_ps(x2, _mm512_set1_ps(0.044_715)), x, x);
        let e = exp512(_mm512_mul_ps(inner, _mm512_set1_ps(-2.0 * C)));
        _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0), e))
    }
}

/// Lane mask for the first `n` (0..=16) lanes.
#[inline(always)]
pub fn mask(n: usize) -> __mmask16 {
    if n >= 16 { 0xFFFF } else { ((1u32 << n) - 1) as __mmask16 }
}

/// GELU (tanh) in f64 for the reference interpreter.
pub fn gelu_ref(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// Row-wise LayerNorm of one row (len k) into `out` (may alias `x` when `ostride` == 16).
/// Output chunk c (elements 16c..16c+16) is stored at `out + c * ostride`: 16 for a
/// contiguous row, `MR * 16` for the GEMM's k-interleaved packed A micro-panel.
#[inline(always)]
pub unsafe fn layernorm_row(x: *const f32, k: usize, gamma: *const f32, beta: *const f32, eps: f32, out: *mut f32, ostride: usize) {
    unsafe {
        let mut s = _mm512_setzero_ps();
        let mut j = 0;
        while j < k {
            let m = mask(k - j);
            s = _mm512_add_ps(s, _mm512_maskz_loadu_ps(m, x.add(j)));
            j += 16;
        }
        let mean = _mm512_reduce_add_ps(s) / k as f32;
        let vm = _mm512_set1_ps(mean);
        let mut v = _mm512_setzero_ps();
        j = 0;
        while j < k {
            let m = mask(k - j);
            let d = _mm512_maskz_sub_ps(m, _mm512_maskz_loadu_ps(m, x.add(j)), vm);
            v = _mm512_fmadd_ps(d, d, v);
            j += 16;
        }
        let rstd = 1.0 / (_mm512_reduce_add_ps(v) / k as f32 + eps).sqrt();
        let vr = _mm512_set1_ps(rstd);
        j = 0;
        while j < k {
            let m = mask(k - j);
            let d = _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x.add(j)), vm), vr);
            let y = _mm512_fmadd_ps(d, _mm512_maskz_loadu_ps(m, gamma.add(j)), _mm512_maskz_loadu_ps(m, beta.add(j)));
            _mm512_mask_storeu_ps(out.add(j / 16 * ostride), m, y);
            j += 16;
        }
    }
}
