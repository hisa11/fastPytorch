//! Hessian-aware rounding of layer weights (GPTQ, in its LDLQ form).
//!
//! A matrix W (rows x k) is used as W x; the inputs' second moment H = E[x x^T] (k x k)
//! weighs the output error: E|(W - Q) x|^2 = tr((W - Q) H (W - Q)^T).  The columns are
//! rounded in order; each one first takes the rounding errors of the earlier columns
//! fed back through the unit upper-triangular factor of H = (I + U) D (I + U)^T:
//!
//!   Q[:, i] = round(W[:, i] + sum_{j < i} (W - Q)[:, j] U[j, i])
//!
//! (the errors against the original W: the loss is sum_i D_i |((W - Q)(I + U))[:, i]|^2,
//! whose term i depends on columns <= i only), which is GPTQ's update.  U comes from the lower Cholesky factor of the reversed
//! matrix (J H J = L L^T, J the index reversal): H = V V^T with V = J L J upper, and
//! U[j, i] = V[j, i] / V[i, i].  Rows are independent: each thread takes a slice of
//! rows through all columns, in blocks of 128 whose feedback to the later columns is
//! one rank-128 update.

use super::model::{self, WqMat};

/// The 4 x 32 tile sum_m a[i][m] b[m * bs + j] (m < kk <= 128): the register-blocked
/// core of the rank-128 updates (b rows of 32 contiguous floats at stride bs).
#[inline(always)]
fn mk4x32(a: &[[f32; 128]; 4], kk: usize, b: &[f32], bs: usize) -> [[f32; 32]; 4] {
    let mut acc = [[0f32; 32]; 4];
    for m in 0..kk.min(128) {
        let v: &[f32; 32] = b[m * bs..m * bs + 32].try_into().unwrap();
        let x = [a[0][m], a[1][m], a[2][m], a[3][m]];
        for ii in 0..4 {
            for jj in 0..32 {
                acc[ii][jj] = x[ii].mul_add(v[jj], acc[ii][jj]);
            }
        }
    }
    acc
}

fn nthreads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
}

/// In-place lower Cholesky factor of a symmetric positive definite matrix (n x n,
/// row-major; only the lower triangle is read, the upper one is left undefined).
/// Blocked right-looking with panels of 128; the trailing update runs on all threads.
pub fn cholesky(a: &mut [f32], n: usize) -> Result<(), String> {
    const NB: usize = 128;
    let nt = nthreads();
    let mut pt = vec![0f32; NB * (n.div_ceil(32) * 32)];
    let mut p = 0;
    while p < n {
        let b = NB.min(n - p);
        // diagonal block
        for j in p..p + b {
            let mut d = a[j * n + j] as f64;
            for m in p..j {
                d -= (a[j * n + m] as f64).powi(2);
            }
            if d <= 0.0 {
                return Err(format!("cholesky: matrix not positive definite at {j}"));
            }
            let d = d.sqrt() as f32;
            a[j * n + j] = d;
            for i in j + 1..p + b {
                let mut s = a[i * n + j];
                for m in p..j {
                    s -= a[i * n + m] * a[j * n + m];
                }
                a[i * n + j] = s / d;
            }
        }
        let r0 = p + b;
        if r0 >= n {
            break;
        }
        let nr = n - r0;
        // panel: rows r0.. solve x L_pp^T = a  (parallel over rows)
        {
            let (top, bot) = a.split_at_mut(r0 * n);
            let diag = &top[p * n..];
            let per = nr.div_ceil(nt);
            std::thread::scope(|sc| {
                for ch in bot.chunks_mut(per * n) {
                    sc.spawn(move || {
                        for row in ch.chunks_mut(n) {
                            for j in 0..b {
                                let lj = &diag[j * n + p..j * n + p + j];
                                let mut s = row[p + j];
                                for m in 0..j {
                                    s -= row[p + m] * lj[m];
                                }
                                row[p + j] = s / diag[j * n + p + j];
                            }
                        }
                    });
                }
            });
        }
        // the panel transposed: pt[m][r - r0], rows padded to a multiple of 32 (zeros)
        let pts = nr.div_ceil(32) * 32;
        pt[..b * pts].iter_mut().for_each(|x| *x = 0.0);
        for r in 0..nr {
            for m in 0..b {
                pt[m * pts + r] = a[(r0 + r) * n + p + m];
            }
        }
        // trailing update: a[i][c] -= sum_m P[i][m] P[c][m] for r0 <= c <= i, rows in
        // blocks of 4 dealt round-robin to the threads (the work grows with i), columns
        // in tiles of 256 (the panel tile stays in L2); nr is padded to 32 in pt
        {
            let bot = &mut a[r0 * n..];
            let mut blocks: Vec<Vec<(usize, &mut [f32])>> = (0..nt).map(|_| Vec::new()).collect();
            for (bi, ch) in bot.chunks_mut(4 * n).enumerate() {
                blocks[bi % nt].push((bi * 4, ch));
            }
            let pt = &pt;
            let ps = pts;
            std::thread::scope(|sc| {
                for mine in blocks {
                    sc.spawn(move || {
                        let prs: Vec<[[f32; 128]; 4]> = mine
                            .iter()
                            .map(|(_, ch)| {
                                let mut pr = [[0f32; 128]; 4];
                                for (ii, row) in ch.chunks(n).enumerate() {
                                    pr[ii][..b].copy_from_slice(&row[p..p + b]);
                                }
                                pr
                            })
                            .collect();
                        let mut mine = mine;
                        const CT: usize = 256;
                        let mut ct = 0;
                        while ct < nr {
                            let ce = (ct + CT).min(nr);
                            for ((ri, ch), pr) in mine.iter_mut().zip(prs.iter()) {
                                let rows = ch.len() / n;
                                let cmax = (*ri + rows).min(ce); // columns c - r0 < cmax
                                let mut c = ct;
                                while c < cmax {
                                    let acc = mk4x32(pr, b, &pt[c..], ps);
                                    for (ii, row) in ch.chunks_mut(n).enumerate() {
                                        let lim = (*ri + ii + 1).min(c + 32).min(nr); // c' <= i
                                        for jj in 0..lim.saturating_sub(c) {
                                            row[r0 + c + jj] -= acc[ii][jj];
                                        }
                                    }
                                    c += 32;
                                }
                            }
                            ct = ce;
                        }
                    });
                }
            });
        }
        p += b;
    }
    Ok(())
}

/// From H (k x k, natural order; consumed): the feedback matrix U (k x k row-major,
/// strictly upper triangle; the rest undefined) of the module comment, after the
/// damping H += damp * mean(diag) I.  Dead inputs (zero diagonal) get H_ii = 1.
pub fn feedback(mut h: Vec<f32>, k: usize, damp: f32) -> Result<(Vec<f32>, Vec<bool>), String> {
    let mut dead = vec![false; k];
    let mut mean = 0f64;
    for i in 0..k {
        if h[i * k + i] <= 0.0 {
            dead[i] = true;
            h[i * k + i] = 1.0;
        }
        mean += h[i * k + i] as f64;
    }
    let add = (damp as f64 * mean / k as f64) as f32;
    for i in 0..k {
        h[i * k + i] += add;
    }
    h.reverse(); // J H J
    cholesky(&mut h, k)?;
    h.reverse(); // V = J L J (upper)
    let nt = nthreads();
    let diag: Vec<f32> = (0..k).map(|i| h[i * k + i]).collect();
    let per = k.div_ceil(nt);
    let diag = &diag;
    std::thread::scope(|sc| {
        for (ci, ch) in h.chunks_mut(per * k).enumerate() {
            sc.spawn(move || {
                for (li, row) in ch.chunks_mut(k).enumerate() {
                    let j = ci * per + li;
                    for i in j + 1..k {
                        row[i] /= diag[i];
                    }
                }
            });
        }
    });
    Ok((h, dead))
}

/// Effective unit-variance scale factor for `best_scale_h`'s RMS anchor.
/// Lloyd-Max codebooks are already normalized for N(0, 1) (factor 1.0); uniform
/// codebooks scale proportionally to `cmax`.
#[inline]
fn cb_eff_rms(cb: &[f32], cmax: f32) -> f32 {
    match cb.len() {
        4 => cmax / 1.5104,
        8 => cmax / 2.1520,
        _ => 1.0,
    }
}

/// Evaluate weighted squared error `sum_j wt[j] * (x[j] - q_j)^2` at scale `sf > 0`
/// using precomputed codebook midpoints `mid`.
#[inline]
fn weighted_mse_at(x: &[f32], wt: &[f32], cb: &[f32], mid: &[f32], sf: f32) -> f32 {
    match cb.len() {
        4 => {
            let (c0, c1, c2, c3) = (cb[0] * sf, cb[1] * sf, cb[2] * sf, cb[3] * sf);
            let (m0, m1, m2) = (mid[0] * sf, mid[1] * sf, mid[2] * sf);
            let mut e = 0f32;
            for (&y, &w) in x.iter().zip(wt.iter()) {
                let q = if y <= m1 {
                    if y <= m0 { c0 } else { c1 }
                } else if y <= m2 {
                    c2
                } else {
                    c3
                };
                let d = y - q;
                e = (w * d).mul_add(d, e);
            }
            e
        }
        8 => {
            let (c0, c1, c2, c3) = (cb[0] * sf, cb[1] * sf, cb[2] * sf, cb[3] * sf);
            let (c4, c5, c6, c7) = (cb[4] * sf, cb[5] * sf, cb[6] * sf, cb[7] * sf);
            let (m0, m1, m2, m3) = (mid[0] * sf, mid[1] * sf, mid[2] * sf, mid[3] * sf);
            let (m4, m5, m6) = (mid[4] * sf, mid[5] * sf, mid[6] * sf);
            let mut e = 0f32;
            for (&y, &w) in x.iter().zip(wt.iter()) {
                let q = if y <= m3 {
                    if y <= m1 {
                        if y <= m0 { c0 } else { c1 }
                    } else if y <= m2 {
                        c2
                    } else {
                        c3
                    }
                } else if y <= m5 {
                    if y <= m4 { c4 } else { c5 }
                } else if y <= m6 {
                    c6
                } else {
                    c7
                };
                let d = y - q;
                e = (w * d).mul_add(d, e);
            }
            e
        }
        _ => {
            let inv = 1.0 / sf;
            let mut e = 0f32;
            for (&y, &w) in x.iter().zip(wt.iter()) {
                let d = y - cb[model::cb_index(cb, y * inv)] * sf;
                e = (w * d).mul_add(d, e);
            }
            e
        }
    }
}

/// Hessian-weighted fp16 scale search for a group of fed-back weights `x`.
///
/// Each element `j` is weighted by `wt[j]` (normalized `u[i+j, i+j]^2`, zero for dead
/// columns), matching the exact LDLQ loss `sum_i V_ii^2 * (w_tilde_i - q_i)^2`.
/// Searches a 32-point geometric grid over `[0.25, 1.00] * max(|x|) / cmax`, adds
/// weighted-RMS anchors when low-weight outliers push the optimum below that range,
/// and finishes with up to 2 alternating closed-form scale refinement steps.
fn best_scale_h(x: &[f32], wt: &[f32], cb: &[f32], cmax: f32) -> (u16, f32) {
    let mut wt_sum = 0f32;
    let mut wxx = 0f32;
    let mut am = 0f32;
    for (&y, &w) in x.iter().zip(wt.iter()) {
        if w > 0.0 {
            wt_sum += w;
            wxx = (w * y).mul_add(y, wxx);
            let a = y.abs();
            if a > am {
                am = a;
            }
        }
    }
    if wt_sum <= 0.0 || am <= 0.0 || cmax <= 0.0 {
        return (0u16, 0.0);
    }

    let mut mid = [0f32; 7];
    let nm = cb.len().saturating_sub(1).min(mid.len());
    for i in 0..nm {
        mid[i] = 0.5 * (cb[i] + cb[i + 1]);
    }
    let mid = &mid[..nm];

    let s_hi = am / cmax;
    let mut best = f32::MAX;
    let mut bs = 0u16;
    let mut prev = 0u16;
    let mut try_scale = |cand: f32| {
        let sh = model::f32_to_f16(cand);
        if sh == prev {
            return;
        }
        prev = sh;
        let sf = super::gguf::f16_to_f32(sh);
        if !sf.is_finite() || sf <= 0.0 {
            return;
        }
        let e = weighted_mse_at(x, wt, cb, mid, sf);
        if e < best {
            best = e;
            bs = sh;
        }
    };

    // Weighted-RMS anchors for groups whose max is dominated by low-weight outliers
    let s_rms = (wxx / wt_sum).sqrt() / cb_eff_rms(cb, cmax);
    let s_lo = 0.25 * s_hi;
    if 0.5 * s_rms < s_lo {
        for m in [0.5f32, 0.7, 0.85, 1.0, 1.2, 1.5] {
            let cand = m * s_rms;
            if cand > 0.0 && cand < s_lo {
                try_scale(cand);
            }
        }
    }

    // 32-point geometric grid over [0.25, 1.00] * (am / cmax) (~4.6% relative step)
    const R_STEP: f32 = 1.045_735_9;
    let mut r = 0.25f32;
    for i in 0..32 {
        let ratio = if i == 31 { 1.0 } else { r };
        try_scale(s_hi * ratio);
        r *= R_STEP;
    }

    // Up to 2 steps of closed-form optimal scale refinement (Lloyd update)
    for _ in 0..2 {
        let sf = super::gguf::f16_to_f32(bs);
        if !sf.is_finite() || sf <= 0.0 {
            break;
        }
        let inv = 1.0 / sf;
        let (mut num, mut den) = (0f64, 0f64);
        for (&y, &w) in x.iter().zip(wt.iter()) {
            if w > 0.0 {
                let q = cb[model::cb_index(cb, y * inv)] as f64;
                let wf = w as f64;
                num += wf * y as f64 * q;
                den += wf * q * q;
            }
        }
        if den <= 0.0 || num <= 0.0 {
            break;
        }
        let sh_new = model::f32_to_f16((num / den) as f32);
        if sh_new == bs {
            break;
        }
        let sf_new = super::gguf::f16_to_f32(sh_new);
        if !sf_new.is_finite() || sf_new <= 0.0 {
            break;
        }
        let e_new = weighted_mse_at(x, wt, cb, mid, sf_new);
        if e_new < best {
            best = e_new;
            bs = sh_new;
        } else {
            break;
        }
    }

    (bs, best)
}

/// Scale selection mode for `quantize` (controlled by `FPT_GPTQ_SCALE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScaleMode {
    /// Original unweighted linear grid (`model::best_scale`).
    Old,
    /// Hessian-weighted `best_scale_h` for all bit widths (`"h"`).
    H,
    /// Hessian-weighted `best_scale_h` for 2-bit matrices only (`"h2"`).
    H2,
    /// Top candidates of `best_scale_h` re-ranked with intra-group feedback (`"hf"`).
    Hf,
}

fn parse_scale_mode(mode: Option<&str>) -> ScaleMode {
    match mode {
        Some("h") => ScaleMode::H,
        Some("h2") => ScaleMode::H2,
        Some("hf") => ScaleMode::Hf,
        _ => ScaleMode::Old,
    }
}

/// Number of top `best_scale_h` candidates re-evaluated with intra-group feedback in `hf`.
const HF_TOP: usize = 7;

#[inline(always)]
fn quant_val_4(y: f32, c: &[f32; 4], m: &[f32; 3]) -> f32 {
    if y <= m[1] {
        if y <= m[0] { c[0] } else { c[1] }
    } else if y <= m[2] {
        c[2]
    } else {
        c[3]
    }
}

#[inline(always)]
fn quant_val_8(y: f32, c: &[f32; 8], m: &[f32; 7]) -> f32 {
    if y <= m[3] {
        if y <= m[1] {
            if y <= m[0] { c[0] } else { c[1] }
        } else if y <= m[2] {
            c[2]
        } else {
            c[3]
        }
    } else if y <= m[5] {
        if y <= m[4] { c[4] } else { c[5] }
    } else if y <= m[6] {
        c[6]
    } else {
        c[7]
    }
}

/// Insert `(sh, err)` into `top[..len]` sorted ascending by `err`, deduplicating by `sh`.
#[inline]
fn insert_top<const K: usize>(top: &mut [(u16, f32); K], len: &mut usize, sh: u16, err: f32) {
    for slot in &top[..*len] {
        if slot.0 == sh {
            return;
        }
    }
    if *len == K && err >= top[K - 1].1 {
        return;
    }
    let mut pos = *len;
    if pos < K {
        *len += 1;
    } else {
        pos = K - 1;
    }
    while pos > 0 && err < top[pos - 1].1 {
        top[pos] = top[pos - 1];
        pos -= 1;
    }
    top[pos] = (sh, err);
}

/// Collect the top `K` distinct fp16 scale candidates from `best_scale_h`'s search
/// (weighted-RMS anchors, 32-pt geometric grid over `[0.25, 1.00]`, and up to 2 Lloyd
/// closed-form refinements), sorted ascending by pre-feedback weighted MSE.
fn best_scale_h_top<const K: usize>(x: &[f32], wt: &[f32], cb: &[f32], cmax: f32) -> ([(u16, f32); K], usize) {
    let mut top = [(0u16, f32::MAX); K];
    let mut len = 0usize;
    let mut wt_sum = 0f32;
    let mut wxx = 0f32;
    let mut am = 0f32;
    for (&y, &w) in x.iter().zip(wt.iter()) {
        if w > 0.0 {
            wt_sum += w;
            wxx = (w * y).mul_add(y, wxx);
            let a = y.abs();
            if a > am {
                am = a;
            }
        }
    }
    if wt_sum <= 0.0 || am <= 0.0 || cmax <= 0.0 {
        return (top, 0);
    }

    let mut mid = [0f32; 7];
    let nm = cb.len().saturating_sub(1).min(mid.len());
    for i in 0..nm {
        mid[i] = 0.5 * (cb[i] + cb[i + 1]);
    }
    let mid = &mid[..nm];

    let s_hi = am / cmax;
    let mut best = f32::MAX;
    let mut bs = 0u16;
    let mut prev = 0u16;
    let mut try_scale = |cand: f32| {
        let sh = model::f32_to_f16(cand);
        if sh == prev {
            return;
        }
        prev = sh;
        let sf = super::gguf::f16_to_f32(sh);
        if !sf.is_finite() || sf <= 0.0 {
            return;
        }
        let e = weighted_mse_at(x, wt, cb, mid, sf);
        insert_top(&mut top, &mut len, sh, e);
        if e < best {
            best = e;
            bs = sh;
        }
    };

    let s_rms = (wxx / wt_sum).sqrt() / cb_eff_rms(cb, cmax);
    let s_lo = 0.25 * s_hi;
    if 0.5 * s_rms < s_lo {
        for m in [0.5f32, 0.7, 0.85, 1.0, 1.2, 1.5] {
            let cand = m * s_rms;
            if cand > 0.0 && cand < s_lo {
                try_scale(cand);
            }
        }
    }

    const R_STEP: f32 = 1.045_735_9;
    let mut r = 0.25f32;
    for i in 0..32 {
        let ratio = if i == 31 { 1.0 } else { r };
        try_scale(s_hi * ratio);
        r *= R_STEP;
    }

    for _ in 0..2 {
        let sf = super::gguf::f16_to_f32(bs);
        if !sf.is_finite() || sf <= 0.0 {
            break;
        }
        let inv = 1.0 / sf;
        let (mut num, mut den) = (0f64, 0f64);
        for (&y, &w) in x.iter().zip(wt.iter()) {
            if w > 0.0 {
                let q = cb[model::cb_index(cb, y * inv)] as f64;
                let wf = w as f64;
                num += wf * y as f64 * q;
                den += wf * q * q;
            }
        }
        if den <= 0.0 || num <= 0.0 {
            break;
        }
        let sh_new = model::f32_to_f16((num / den) as f32);
        if sh_new == bs {
            break;
        }
        let sf_new = super::gguf::f16_to_f32(sh_new);
        if !sf_new.is_finite() || sf_new <= 0.0 {
            break;
        }
        let e_new = weighted_mse_at(x, wt, cb, mid, sf_new);
        insert_top(&mut top, &mut len, sh_new, e_new);
        if e_new < best {
            best = e_new;
            bs = sh_new;
        } else {
            break;
        }
    }

    (top, len)
}

/// Evaluate the top `K` candidates from `best_scale_h_top` by simulating intra-group
/// GPTQ feedback using the packed `gs x gs` upper-triangular block `ug` (row stride `gs`).
/// Early-exits any candidate whose running weighted LDLQ error reaches the best so far.
#[allow(clippy::too_many_arguments)]
fn best_scale_hf<const K: usize>(x: &[f32], w0_grp: &[f32], wt: &[f32], ug: &[f32], cb: &[f32], cmax: f32) -> u16 {
    let gs = x.len();
    let (top, len) = best_scale_h_top::<K>(x, wt, cb, cmax);
    if len == 0 {
        return 0u16;
    }
    if len == 1 {
        return top[0].0;
    }
    let mut mid = [0f32; 7];
    let nm = cb.len().saturating_sub(1).min(mid.len());
    for i in 0..nm {
        mid[i] = 0.5 * (cb[i] + cb[i + 1]);
    }
    let mut tmp = [0f32; 128];
    let mut best_e = f32::MAX;
    let mut best_s = top[0].0;

    for &(sh, _) in &top[..len] {
        let sf = super::gguf::f16_to_f32(sh);
        if !sf.is_finite() || sf <= 0.0 {
            continue;
        }
        tmp[..gs].copy_from_slice(x);
        let mut e_acc = 0f32;
        match cb.len() {
            4 => {
                let cs = [cb[0] * sf, cb[1] * sf, cb[2] * sf, cb[3] * sf];
                let ms = [mid[0] * sf, mid[1] * sf, mid[2] * sf];
                for j in 0..gs {
                    let wj = wt[j];
                    if wj <= 0.0 {
                        continue;
                    }
                    let y = tmp[j];
                    let q = quant_val_4(y, &cs, &ms);
                    let res = y - q;
                    e_acc = (wj * res).mul_add(res, e_acc);
                    if e_acc >= best_e {
                        break;
                    }
                    let err = w0_grp[j] - q;
                    let ur = &ug[j * gs + j + 1..j * gs + gs];
                    for (t, &uv) in tmp[j + 1..gs].iter_mut().zip(ur.iter()) {
                        *t = err.mul_add(uv, *t);
                    }
                }
            }
            8 => {
                let cs = [cb[0] * sf, cb[1] * sf, cb[2] * sf, cb[3] * sf, cb[4] * sf, cb[5] * sf, cb[6] * sf, cb[7] * sf];
                let ms = [mid[0] * sf, mid[1] * sf, mid[2] * sf, mid[3] * sf, mid[4] * sf, mid[5] * sf, mid[6] * sf];
                for j in 0..gs {
                    let wj = wt[j];
                    if wj <= 0.0 {
                        continue;
                    }
                    let y = tmp[j];
                    let q = quant_val_8(y, &cs, &ms);
                    let res = y - q;
                    e_acc = (wj * res).mul_add(res, e_acc);
                    if e_acc >= best_e {
                        break;
                    }
                    let err = w0_grp[j] - q;
                    let ur = &ug[j * gs + j + 1..j * gs + gs];
                    for (t, &uv) in tmp[j + 1..gs].iter_mut().zip(ur.iter()) {
                        *t = err.mul_add(uv, *t);
                    }
                }
            }
            _ => {
                let inv = 1.0 / sf;
                for j in 0..gs {
                    let wj = wt[j];
                    if wj <= 0.0 {
                        continue;
                    }
                    let y = tmp[j];
                    let q = cb[model::cb_index(cb, y * inv)] * sf;
                    let res = y - q;
                    e_acc = (wj * res).mul_add(res, e_acc);
                    if e_acc >= best_e {
                        break;
                    }
                    let err = w0_grp[j] - q;
                    let ur = &ug[j * gs + j + 1..j * gs + gs];
                    for (t, &uv) in tmp[j + 1..gs].iter_mut().zip(ur.iter()) {
                        *t = err.mul_add(uv, *t);
                    }
                }
            }
        }
        if e_acc < best_e {
            best_e = e_acc;
            best_s = sh;
        }
    }
    best_s
}

/// GPTQ-round W (rows x k, consumed) to `bits`-bit codebook indices with one fp16
/// scale per row and `gs` inputs (chosen when the group is reached, from the fed-back
/// weights, for the least squared error); `u` from `feedback`.
/// Setting `FPT_GPTQ_SCALE=h` enables Hessian-weighted scale search (with a wider
/// geometric grid, weighted-RMS anchors, and closed-form refinement) for all widths;
/// `FPT_GPTQ_SCALE=h2` enables it for 2-bit matrices only; `FPT_GPTQ_SCALE=hf` re-ranks
/// the top `best_scale_h` candidates using intra-group feedback simulation.
pub fn quantize(w: Vec<f32>, rows: usize, k: usize, u: &[f32], dead: &[bool], bits: u32, gs: usize, cb: &[f32]) -> WqMat {
    let env = std::env::var("FPT_GPTQ_SCALE").ok();
    match parse_scale_mode(env.as_deref()) {
        ScaleMode::Old => quantize_with(w, rows, k, u, dead, bits, gs, cb, false),
        ScaleMode::H => quantize_with(w, rows, k, u, dead, bits, gs, cb, true),
        ScaleMode::H2 => quantize_with(w, rows, k, u, dead, bits, gs, cb, bits == 2),
        ScaleMode::Hf => quantize_hf::<HF_TOP>(w, rows, k, u, dead, bits, gs, cb),
    }
}

fn build_h_wt(u: &[f32], dead: &[bool], k: usize, gs: usize) -> Vec<f32> {
    let ng = k / gs;
    let mut wt = vec![0f32; k];
    for g in 0..ng {
        let off = g * gs;
        let mut dmax = 0f32;
        for j in 0..gs {
            if !dead[off + j] {
                let d = u[(off + j) * k + (off + j)].abs();
                if d > dmax {
                    dmax = d;
                }
            }
        }
        if dmax > 0.0 {
            let inv = 1.0 / dmax;
            for j in 0..gs {
                if !dead[off + j] {
                    let v = u[(off + j) * k + (off + j)] * inv;
                    wt[off + j] = v * v;
                }
            }
        }
    }
    wt
}

fn quantize_with(w: Vec<f32>, rows: usize, k: usize, u: &[f32], dead: &[bool], bits: u32, gs: usize, cb: &[f32], h_scale: bool) -> WqMat {
    quantize_core::<0>(w, rows, k, u, dead, bits, gs, cb, h_scale)
}

fn quantize_hf<const TOP: usize>(w: Vec<f32>, rows: usize, k: usize, u: &[f32], dead: &[bool], bits: u32, gs: usize, cb: &[f32]) -> WqMat {
    quantize_core::<TOP>(w, rows, k, u, dead, bits, gs, cb, true)
}

fn quantize_core<const HF: usize>(mut w: Vec<f32>, rows: usize, k: usize, u: &[f32], dead: &[bool], bits: u32, gs: usize, cb: &[f32], h_scale: bool) -> WqMat {
    const B: usize = 128;
    assert!(k % B == 0 && B % gs == 0 || gs % B == 0, "group / block");
    let ng = k / gs;
    let mut codes = vec![0u8; rows * k];
    let mut scales = vec![0u16; rows * ng];
    let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
    for r in 0..rows {
        for i in 0..k {
            if dead[i] {
                w[r * k + i] = 0.0;
            }
        }
    }
    // Precompute per-group normalized LDLQ diagonal weights V_ii^2 = u[i, i]^2
    // (normalized per group to avoid f32 overflow/underflow; dead columns get 0).
    let h_wt: Vec<f32> = if h_scale { build_h_wt(u, dead, k, gs) } else { Vec::new() };
    let h_wt = &h_wt;
    let use_ug = HF > 0 && gs <= B;
    let nt = nthreads();
    let w0 = w.clone();
    // rows in slices of a multiple of 4
    let per = rows.div_ceil(nt).div_ceil(4) * 4;
    std::thread::scope(|sc| {
        for (ci, ((wc, cc), scs)) in w.chunks_mut(per * k).zip(codes.chunks_mut(per * k)).zip(scales.chunks_mut(per * ng)).enumerate() {
            let w0 = &w0[ci * per * k..];
            sc.spawn(move || {
                let nr = wc.len() / k;
                let mut e = vec![0f32; nr * B];
                let mut sinv = vec![0f32; nr];
                let mut sf = vec![0f32; nr];
                let mut ug = if use_ug { vec![0f32; gs * gs] } else { Vec::new() };
                for c0 in (0..k).step_by(B) {
                    // the block's columns, one at a time, feedback inside the block
                    for i in c0..c0 + B {
                        if i % gs == 0 {
                            if use_ug {
                                for j in 0..gs {
                                    let dst = &mut ug[j * gs + j + 1..j * gs + gs];
                                    let src = &u[(i + j) * k + i + j + 1..(i + j) * k + i + gs];
                                    dst.copy_from_slice(src);
                                }
                            }
                            for r in 0..nr {
                                let x = &wc[r * k + i..r * k + i + gs];
                                let sh = if use_ug {
                                    best_scale_hf::<HF>(x, &w0[r * k + i..r * k + i + gs], &h_wt[i..i + gs], &ug, cb, cmax)
                                } else if h_scale {
                                    best_scale_h(x, &h_wt[i..i + gs], cb, cmax).0
                                } else {
                                    model::best_scale(x, cb, cmax).0
                                };
                                scs[r * ng + i / gs] = sh;
                                let s = super::gguf::f16_to_f32(sh);
                                sf[r] = s;
                                sinv[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                            }
                        }
                        let urow = &u[i * k..i * k + c0 + B];
                        for r in 0..nr {
                            let row = &mut wc[r * k..r * k + c0 + B];
                            let x = row[i];
                            let q = model::cb_index(cb, x * sinv[r]);
                            cc[r * k + i] = q as u8;
                            let err = w0[r * k + i] - cb[q] * sf[r];
                            e[r * B + i - c0] = err;
                            for j in i + 1..c0 + B {
                                row[j] = err.mul_add(urow[j], row[j]);
                            }
                        }
                    }
                    // the block's feedback to the later columns: W[:, c1..] += E U[c0..c1, c1..]
                    let c1 = c0 + B;
                    if c1 >= k {
                        break;
                    }
                    // column tiles of 256 (the U tile, 128 x 256, stays in L2) x rows
                    // in groups of 4 (padded with zero errors)
                    const CT: usize = 256;
                    let mut ct = c1;
                    while ct < k {
                        let ce = (ct + CT).min(k);
                        let mut r = 0;
                        while r < nr {
                            let rr = 4.min(nr - r);
                            let mut ea = [[0f32; 128]; 4];
                            for ii in 0..rr {
                                ea[ii][..B].copy_from_slice(&e[(r + ii) * B..(r + ii + 1) * B]);
                            }
                            let mut c = ct;
                            while c < ce {
                                let wd = 32.min(ce - c);
                                if wd == 32 {
                                    let acc = mk4x32(&ea, B, &u[c0 * k + c..], k);
                                    for ii in 0..rr {
                                        let row = &mut wc[(r + ii) * k + c..(r + ii) * k + c + 32];
                                        for jj in 0..32 {
                                            row[jj] += acc[ii][jj];
                                        }
                                    }
                                } else {
                                    for ii in 0..rr {
                                        for m in 0..B {
                                            let x = ea[ii][m];
                                            let ur = &u[(c0 + m) * k + c..(c0 + m) * k + c + wd];
                                            let row = &mut wc[(r + ii) * k + c..(r + ii) * k + c + wd];
                                            for jj in 0..wd {
                                                row[jj] = x.mul_add(ur[jj], row[jj]);
                                            }
                                        }
                                    }
                                }
                                c += 32;
                            }
                            r += 4;
                        }
                        ct = ce;
                    }
                }
            });
        }
    });
    WqMat { rows, k, bits, gs, codes, scales }
}

/// Mean over rows of the weighted output error tr((W - Q) H (W - Q)^T) / rows, for
/// comparing roundings (H natural order).
pub fn weighted_error(w: &[f32], q: &WqMat, cb: &[f32], h: &[f32]) -> f64 {
    let (rows, k, ng) = (q.rows, q.k, q.k / q.gs);
    let nt = nthreads();
    let per = rows.div_ceil(nt);
    let tot = std::sync::Mutex::new(0f64);
    std::thread::scope(|sc| {
        for ci in 0..nt {
            let tot = &tot;
            sc.spawn(move || {
                let mut d = vec![0f32; k];
                let mut s = 0f64;
                for r in ci * per..((ci + 1) * per).min(rows) {
                    for i in 0..k {
                        let sc = super::gguf::f16_to_f32(q.scales[r * ng + i / q.gs]);
                        d[i] = w[r * k + i] - cb[q.codes[r * k + i] as usize] * sc;
                    }
                    for i in 0..k {
                        let hi = &h[i * k..i * k + k];
                        let mut t = 0f32;
                        for j in 0..k {
                            t = d[j].mul_add(hi[j], t);
                        }
                        s += (d[i] * t) as f64;
                    }
                }
                *tot.lock().unwrap() += s;
            });
        }
    });
    tot.into_inner().unwrap() / rows as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn uniform(&mut self) -> f32 {
            (self.u32() >> 8) as f32 / (1u32 << 24) as f32
        }
        /// Approximate standard normal (sum of 12 uniforms - 6).
        fn normal(&mut self) -> f32 {
            let mut s = -6.0f32;
            for _ in 0..12 {
                s += self.uniform();
            }
            s
        }
    }

    /// Build a correlated SPD matrix H = X X^T / m (k x k) with optional column scales.
    fn make_spd(rng: &mut TestRng, k: usize, m: usize, col_scale: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; k * m];
        for i in 0..k {
            let s = col_scale[i];
            for t in 0..m {
                x[i * m + t] = rng.normal() * s;
            }
        }
        let mut h = vec![0f32; k * k];
        let inv_m = 1.0 / m as f64;
        for i in 0..k {
            for j in 0..=i {
                let mut acc = 0f64;
                for t in 0..m {
                    acc += x[i * m + t] as f64 * x[j * m + t] as f64;
                }
                let v = (acc * inv_m) as f32;
                h[i * k + j] = v;
                h[j * k + i] = v;
            }
        }
        h
    }

    #[test]
    fn cholesky_matches() {
        let n = 300;
        let mut x = vec![0f32; n * 2 * n];
        let mut s = 12345u64;
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
        }
        let mut h = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut t = 0f64;
                for m in 0..2 * n {
                    t += (x[i * 2 * n + m] * x[j * 2 * n + m]) as f64;
                }
                h[i * n + j] = t as f32;
            }
        }
        let mut l = h.clone();
        cholesky(&mut l, n).unwrap();
        let mut err = 0f64;
        for i in 0..n {
            for j in 0..=i {
                let mut t = 0f64;
                for m in 0..=j {
                    t += (l[i * n + m] * l[j * n + m]) as f64;
                }
                err = err.max((t - h[i * n + j] as f64).abs());
            }
        }
        assert!(err < 1e-2, "max err {err}");
    }

    /// Verify the exact LDLQ identity: e H_damped e^T = sum_i u[i,i]^2 * (e_i + sum_{j<i} e_j u[j,i])^2.
    #[test]
    fn ldlq_weight_identity() {
        let mut rng = TestRng(42);
        let k = 64;
        let col_scale: Vec<f32> = (0..k)
            .map(|i| match i {
                5 => 10.0,
                20 => 0.1,
                40 => 5.0,
                _ => 1.0,
            })
            .collect();
        let h = make_spd(&mut rng, k, 256, &col_scale);
        let damp = 0.01f32;
        let mean_diag: f64 = (0..k).map(|i| h[i * k + i] as f64).sum::<f64>() / k as f64;
        let add = (damp as f64 * mean_diag) as f32;
        let mut h_damped = h.clone();
        for i in 0..k {
            h_damped[i * k + i] += add;
        }
        let (u, _dead) = feedback(h, k, damp).unwrap();

        let e: Vec<f32> = (0..k).map(|_| rng.normal()).collect();
        let mut lhs = 0f64;
        for i in 0..k {
            for j in 0..k {
                lhs += e[i] as f64 * h_damped[i * k + j] as f64 * e[j] as f64;
            }
        }
        let mut rhs_pos = 0f64;
        let mut rhs_inv = 0f64;
        for i in 0..k {
            let mut f = e[i] as f64;
            for j in 0..i {
                f += e[j] as f64 * u[j * k + i] as f64;
            }
            let d = u[i * k + i] as f64;
            rhs_pos += (d * d) * f * f;
            rhs_inv += (1.0 / (d * d)) * f * f;
        }
        let rel = (lhs - rhs_pos).abs() / lhs;
        assert!(rel < 1e-4, "LDLQ identity mismatch: lhs={lhs:.6e} rhs={rhs_pos:.6e} rel={rel:.3e}");
        assert!((lhs - rhs_inv).abs() / lhs > 0.5, "1/u_ii^2 should not match lhs");
    }

    #[test]
    fn h_scale_improves_weighted_error() {
        let (rows, k, gs) = (64, 256, 128);
        let seeds = [1u64, 2, 3, 4, 5];

        for &bits in &[2u32, 3u32] {
            let cb = model::wq_codebook(bits, false);

            // (a) Random correlated H + random Gaussian W
            let (mut sum_old, mut sum_new) = (0f64, 0f64);
            for &seed in &seeds {
                let mut rng = TestRng(seed * 1000 + bits as u64);
                let col_scale = vec![1.0f32; k];
                let h = make_spd(&mut rng, k, 512, &col_scale);
                let w: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
                let (u, dead) = feedback(h.clone(), k, 0.01).unwrap();
                let q_old = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, false);
                let q_new = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, true);
                let e_old = weighted_error(&w, &q_old, &cb, &h);
                let e_new = weighted_error(&w, &q_new, &cb, &h);
                sum_old += e_old;
                sum_new += e_new;
                eprintln!("[random] bits={bits} seed={seed}: old={e_old:.6e} new={e_new:.6e} ratio={:.4}", e_new / e_old);
            }
            eprintln!("[random] bits={bits} MEAN: old={:.6e} new={:.6e} ratio={:.4}", sum_old / seeds.len() as f64, sum_new / seeds.len() as f64, sum_new / sum_old);
            assert!(sum_new <= sum_old, "random bits={bits} mean: new {sum_new:.6e} > old {sum_old:.6e}");

            // (b) Correlated H with outlier columns (both high-H and low-H) + W with outlier columns + dead col
            let (mut sum_old, mut sum_new) = (0f64, 0f64);
            for &seed in &seeds {
                let mut rng = TestRng(seed * 2000 + bits as u64);
                let mut col_scale = vec![1.0f32; k];
                for &idx in &[3usize, 17, 130, 200] {
                    col_scale[idx] = 8.0; // high-importance outlier input
                }
                for &idx in &[10usize, 50, 150, 220] {
                    col_scale[idx] = 0.05; // low-importance input
                }
                let mut h = make_spd(&mut rng, k, 512, &col_scale);
                // Force one dead column
                let dead_col = 77;
                for i in 0..k {
                    h[dead_col * k + i] = 0.0;
                    h[i * k + dead_col] = 0.0;
                }
                let mut w: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
                for r in 0..rows {
                    // Big weights on low-H columns (should be clipped rather than blowing up scale)
                    for &idx in &[10usize, 50, 150, 220] {
                        w[r * k + idx] = if (r + idx) % 2 == 0 { 12.0 } else { -12.0 };
                    }
                    // Outlier weights on high-H columns (should be preserved accurately)
                    for &idx in &[3usize, 17, 130, 200] {
                        w[r * k + idx] *= 4.0;
                    }
                }
                let (u, dead) = feedback(h.clone(), k, 0.01).unwrap();
                assert!(dead[dead_col]);
                let q_old = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, false);
                let q_new = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, true);
                let e_old = weighted_error(&w, &q_old, &cb, &h);
                let e_new = weighted_error(&w, &q_new, &cb, &h);
                sum_old += e_old;
                sum_new += e_new;
                eprintln!("[outlier] bits={bits} seed={seed}: old={e_old:.6e} new={e_new:.6e} ratio={:.4}", e_new / e_old);
                assert!(e_new <= e_old, "outlier bits={bits} seed={seed}: new {e_new:.6e} > old {e_old:.6e}");
            }
            eprintln!("[outlier] bits={bits} MEAN: old={:.6e} new={:.6e} ratio={:.4}", sum_old / seeds.len() as f64, sum_new / seeds.len() as f64, sum_new / sum_old);
        }
    }

    #[test]
    fn h_scale_near_dense_grid() {
        let mut rng = TestRng(99);
        let gs = 128;
        for &uniform in &[false, true] {
            for &bits in &[2u32, 3u32] {
                let cb = model::wq_codebook(bits, uniform);
                let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
                let mut mid = [0f32; 7];
                let nm = cb.len() - 1;
                for i in 0..nm {
                    mid[i] = 0.5 * (cb[i] + cb[i + 1]);
                }
                let mid = &mid[..nm];

                for case in 0..3 {
                    let mut x: Vec<f32> = (0..gs).map(|_| rng.normal()).collect();
                    let mut wt: Vec<f32> = (0..gs).map(|_| 0.2 + 0.8 * rng.uniform()).collect();
                    if case == 1 {
                        // Extreme low-weight outlier (far below 0.25 * am / cmax)
                        x[7] = 40.0;
                        wt[7] = 1e-5;
                    } else if case == 2 {
                        // High-weight outlier
                        x[12] = 6.0;
                        wt[12] = 1.0;
                        for (j, v) in wt.iter_mut().enumerate() {
                            if j != 12 {
                                *v = 0.01;
                            }
                        }
                    }
                    let am = x.iter().fold(0f32, |a, &b| a.max(b.abs()));
                    let mut dense_best = f32::MAX;
                    for c in 0..500 {
                        let r = 0.01 + 0.99 * (c as f32 / 499.0);
                        let sh = model::f32_to_f16(am / cmax * r);
                        let sf = super::super::gguf::f16_to_f32(sh);
                        if sf > 0.0 {
                            let e = weighted_mse_at(&x, &wt, &cb, mid, sf);
                            if e < dense_best {
                                dense_best = e;
                            }
                        }
                    }
                    let (_sh, h_err) = best_scale_h(&x, &wt, &cb, cmax);
                    assert!(
                        h_err <= dense_best * 1.02 + 1e-6,
                        "uniform={uniform} bits={bits} case={case}: h_err={h_err:.6e} dense_best={dense_best:.6e}"
                    );
                }
            }
        }
    }

    #[test]
    fn h_scale_extreme_h_magnitude() {
        let mut rng = TestRng(7);
        let (rows, k, gs) = (16, 128, 128);
        let col_scale = vec![1.0f32; k];
        let h_base = make_spd(&mut rng, k, 256, &col_scale);
        let w: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
        let cb = model::wq_codebook(2, false);
        let (u_base, d_base) = feedback(h_base.clone(), k, 0.01).unwrap();
        let q_base = quantize_with(w.clone(), rows, k, &u_base, &d_base, 2, gs, &cb, true);

        for &scale in &[1e-20f32, 1e20f32] {
            let h_s: Vec<f32> = h_base.iter().map(|&v| v * scale).collect();
            let (u_s, d_s) = feedback(h_s, k, 0.01).unwrap();
            let q_s = quantize_with(w.clone(), rows, k, &u_s, &d_s, 2, gs, &cb, true);
            assert_eq!(q_s.scales, q_base.scales, "scale invariant at H*{scale:e}");
            assert_eq!(q_s.codes, q_base.codes, "codes invariant at H*{scale:e}");
        }
    }

    #[test]
    fn h_scale_bench_4096() {
        let (rows, k, gs) = (4096, 4096, 128);
        let mut rng = TestRng(31415);
        let w: Vec<f32> = (0..rows * k).map(|_| rng.normal() * 0.02).collect();
        // Synthetic upper-triangular feedback matrix U (unit-ish diagonal with decay/variation)
        let mut u = vec![0f32; k * k];
        for i in 0..k {
            u[i * k + i] = if i % 64 == 0 { 3.0 } else { 0.5 + rng.uniform() };
            for j in i + 1..k {
                u[i * k + j] = (rng.uniform() - 0.5) * 0.01;
            }
        }
        let dead = vec![false; k];
        for &bits in &[2u32, 3u32] {
            let cb = model::wq_codebook(bits, false);
            let t0 = std::time::Instant::now();
            let q_old = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, false);
            let dt_old = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let q_new = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, true);
            let dt_new = t1.elapsed().as_secs_f64();
            std::hint::black_box((q_old.scales.len(), q_new.scales.len()));
            eprintln!(
                "[bench 4096x4096 gs={gs}] bits={bits}: old={dt_old:.3} s, new={dt_new:.3} s, diff={:+.3} s ({:+.1}%)",
                dt_new - dt_old,
                (dt_new - dt_old) / dt_old * 100.0
            );
        }
    }

    #[test]
    fn scale_mode_parsing() {
        assert_eq!(parse_scale_mode(None), ScaleMode::Old);
        assert_eq!(parse_scale_mode(Some("")), ScaleMode::Old);
        assert_eq!(parse_scale_mode(Some("old")), ScaleMode::Old);
        assert_eq!(parse_scale_mode(Some("h")), ScaleMode::H);
        assert_eq!(parse_scale_mode(Some("h2")), ScaleMode::H2);
        assert_eq!(parse_scale_mode(Some("hf")), ScaleMode::Hf);
    }

    #[test]
    fn hf_scale_beats_h_and_old() {
        let (rows, k, gs) = (64, 256, 128);
        let seeds: [u64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        for scenario in ["random", "outlier"] {
            for &bits in &[3u32, 2u32] {
                let cb = model::wq_codebook(bits, false);
                let (mut s_old, mut s_h, mut s_k5, mut s_k7) = (0f64, 0f64, 0f64, 0f64);
                let (mut w_k5_old, mut w_k5_h, mut w_k7_h) = (0usize, 0usize, 0usize);
                for &seed in &seeds {
                    let base = if scenario == "random" { seed * 1000 } else { seed * 2000 };
                    let mut rng = TestRng(base + bits as u64);
                    let mut col_scale = vec![1.0f32; k];
                    if scenario == "outlier" {
                        for &idx in &[3usize, 17, 130, 200] {
                            col_scale[idx] = 8.0;
                        }
                        for &idx in &[10usize, 50, 150, 220] {
                            col_scale[idx] = 0.05;
                        }
                    }
                    let mut h = make_spd(&mut rng, k, 512, &col_scale);
                    if scenario == "outlier" {
                        let dead_col = 77;
                        for i in 0..k {
                            h[dead_col * k + i] = 0.0;
                            h[i * k + dead_col] = 0.0;
                        }
                    }
                    let mut w: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
                    if scenario == "outlier" {
                        for r in 0..rows {
                            for &idx in &[10usize, 50, 150, 220] {
                                w[r * k + idx] = if (r + idx) % 2 == 0 { 12.0 } else { -12.0 };
                            }
                            for &idx in &[3usize, 17, 130, 200] {
                                w[r * k + idx] *= 4.0;
                            }
                        }
                    }
                    let (u, dead) = feedback(h.clone(), k, 0.01).unwrap();
                    let e_old = weighted_error(&w, &quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, false), &cb, &h);
                    let e_h = weighted_error(&w, &quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, true), &cb, &h);
                    let e_k5 = weighted_error(&w, &quantize_hf::<5>(w.clone(), rows, k, &u, &dead, bits, gs, &cb), &cb, &h);
                    let e_k7 = weighted_error(&w, &quantize_hf::<7>(w.clone(), rows, k, &u, &dead, bits, gs, &cb), &cb, &h);
                    s_old += e_old;
                    s_h += e_h;
                    s_k5 += e_k5;
                    s_k7 += e_k7;
                    w_k5_old += (e_k5 < e_old) as usize;
                    w_k5_h += (e_k5 < e_h) as usize;
                    w_k7_h += (e_k7 < e_h) as usize;
                }
                let n = seeds.len() as f64;
                eprintln!(
                    "[hf] {scenario:7} bits={bits}: old={:.6e}  h={:.6e} ({:+.2}%)  hf5={:.6e} ({:+.2}% vs old, {:+.2}% vs h, win {w_k5_old}/10 old, {w_k5_h}/10 h)  hf7={:.6e} ({:+.2}% vs old, {:+.2}% vs h, win {w_k7_h}/10 h)",
                    s_old / n,
                    s_h / n,
                    (s_h / s_old - 1.0) * 100.0,
                    s_k5 / n,
                    (s_k5 / s_old - 1.0) * 100.0,
                    (s_k5 / s_h - 1.0) * 100.0,
                    s_k7 / n,
                    (s_k7 / s_old - 1.0) * 100.0,
                    (s_k7 / s_h - 1.0) * 100.0,
                );
                assert!(s_k5 <= s_h, "{scenario} bits={bits}: hf5 {s_k5:.6e} > h {s_h:.6e}");
                assert!(s_k5 < s_old, "{scenario} bits={bits}: hf5 {s_k5:.6e} >= old {s_old:.6e}");
                assert!(s_k7 <= s_h, "{scenario} bits={bits}: hf7 {s_k7:.6e} > h {s_h:.6e}");
                assert!(s_k7 < s_old, "{scenario} bits={bits}: hf7 {s_k7:.6e} >= old {s_old:.6e}");
            }
        }
    }

    #[test]
    fn hf_scale_bench_shapes() {
        let gs = 128;
        for &(rows, k) in &[(4096usize, 4096usize), (4096usize, 14336usize)] {
            let mut rng = TestRng(31415 + k as u64);
            let w: Vec<f32> = (0..rows * k).map(|_| rng.normal() * 0.02).collect();
            let mut u = vec![0f32; k * k];
            let nt = nthreads();
            let per = k.div_ceil(nt);
            std::thread::scope(|sc| {
                for (ci, uc) in u.chunks_mut(per * k).enumerate() {
                    sc.spawn(move || {
                        let mut tr = TestRng(999 + ci as u64 * 17 + k as u64);
                        for (li, row) in uc.chunks_mut(k).enumerate() {
                            let i = ci * per + li;
                            row[i] = if i % 64 == 0 { 3.0 } else { 0.5 + tr.uniform() };
                            for j in (i + 1)..k {
                                row[j] = (tr.uniform() - 0.5) * 0.01;
                            }
                        }
                    });
                }
            });
            let dead = vec![false; k];
            for &bits in &[2u32, 3u32] {
                let cb = model::wq_codebook(bits, false);
                let t0 = std::time::Instant::now();
                let q_old = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, false);
                let dt_old = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let q_h = quantize_with(w.clone(), rows, k, &u, &dead, bits, gs, &cb, true);
                let dt_h = t1.elapsed().as_secs_f64();
                let t2 = std::time::Instant::now();
                let q_hf5 = quantize_hf::<5>(w.clone(), rows, k, &u, &dead, bits, gs, &cb);
                let dt_hf5 = t2.elapsed().as_secs_f64();
                let t3 = std::time::Instant::now();
                let q_hf7 = quantize_hf::<7>(w.clone(), rows, k, &u, &dead, bits, gs, &cb);
                let dt_hf7 = t3.elapsed().as_secs_f64();
                std::hint::black_box((q_old.scales.len(), q_h.scales.len(), q_hf5.scales.len(), q_hf7.scales.len()));
                eprintln!(
                    "[bench {rows}x{k} gs={gs}] bits={bits}: old={dt_old:.3} s  h={dt_h:.3} s  hf5={dt_hf5:.3} s  hf7={dt_hf7:.3} s"
                );
            }
        }
    }

    /// Experimental scale-search variants for diagnosing why `FPT_GPTQ_SCALE=h`
    /// slightly hurt 3-bit weights while helping 2-bit weights.
    #[derive(Clone, Copy)]
    enum AblateMode {
        /// Original unweighted linear 16-point grid on [0.55, 1.00].
        Old,
        /// Current `best_scale_h`: V_ii^2 weights, 32-pt log grid [0.25, 1.00] + RMS + 2 Lloyd.
        H,
        /// (a) Uniform weights (1 for live cols, 0 for dead) + `best_scale_h` grid/refinement.
        UnitNewGrid,
        /// (b) V_ii^2 weights + fine linear grid (step 0.01) on [0.55, 1.00] + 2 Lloyd.
        HFine55,
        /// (b') V_ii^2 weights + fine linear grid (step 0.01) on [0.25, 1.00] + RMS + 2 Lloyd.
        HFine25,
        /// (c) V_ii^2 weights + intra-group feedback simulation for each candidate scale.
        HFeedback,
    }

    fn best_scale_h_grid(x: &[f32], wt: &[f32], cb: &[f32], cmax: f32, lo: f32, steps: usize, use_rms: bool) -> (u16, f32) {
        let mut wt_sum = 0f32;
        let mut wxx = 0f32;
        let mut am = 0f32;
        for (&y, &w) in x.iter().zip(wt.iter()) {
            if w > 0.0 {
                wt_sum += w;
                wxx = (w * y).mul_add(y, wxx);
                am = am.max(y.abs());
            }
        }
        if wt_sum <= 0.0 || am <= 0.0 || cmax <= 0.0 {
            return (0u16, 0.0);
        }
        let mut mid = [0f32; 7];
        let nm = cb.len().saturating_sub(1).min(mid.len());
        for i in 0..nm {
            mid[i] = 0.5 * (cb[i] + cb[i + 1]);
        }
        let mid = &mid[..nm];
        let s_hi = am / cmax;
        let mut best = f32::MAX;
        let mut bs = 0u16;
        let mut prev = 0u16;
        let mut try_scale = |cand: f32| {
            let sh = model::f32_to_f16(cand);
            if sh == prev {
                return;
            }
            prev = sh;
            let sf = super::super::gguf::f16_to_f32(sh);
            if !sf.is_finite() || sf <= 0.0 {
                return;
            }
            let e = weighted_mse_at(x, wt, cb, mid, sf);
            if e < best {
                best = e;
                bs = sh;
            }
        };
        if use_rms {
            let s_rms = (wxx / wt_sum).sqrt() / cb_eff_rms(cb, cmax);
            let s_lo = lo * s_hi;
            if 0.5 * s_rms < s_lo {
                for m in [0.5f32, 0.7, 0.85, 1.0, 1.2, 1.5] {
                    let cand = m * s_rms;
                    if cand > 0.0 && cand < s_lo {
                        try_scale(cand);
                    }
                }
            }
        }
        for i in 0..steps {
            let r = lo + (1.0 - lo) * (i as f32 / (steps - 1).max(1) as f32);
            try_scale(s_hi * r);
        }
        for _ in 0..2 {
            let sf = super::super::gguf::f16_to_f32(bs);
            if !sf.is_finite() || sf <= 0.0 {
                break;
            }
            let inv = 1.0 / sf;
            let (mut num, mut den) = (0f64, 0f64);
            for (&y, &w) in x.iter().zip(wt.iter()) {
                if w > 0.0 {
                    let q = cb[model::cb_index(cb, y * inv)] as f64;
                    let wf = w as f64;
                    num += wf * y as f64 * q;
                    den += wf * q * q;
                }
            }
            if den <= 0.0 || num <= 0.0 {
                break;
            }
            let sh_new = model::f32_to_f16((num / den) as f32);
            if sh_new == bs {
                break;
            }
            let sf_new = super::super::gguf::f16_to_f32(sh_new);
            if !sf_new.is_finite() || sf_new <= 0.0 {
                break;
            }
            let e_new = weighted_mse_at(x, wt, cb, mid, sf_new);
            if e_new < best {
                best = e_new;
                bs = sh_new;
            } else {
                break;
            }
        }
        (bs, best)
    }

    /// Experimental: choose the fp16 scale by simulating intra-group GPTQ feedback
    /// across columns `i0..i0+gs` and minimizing `sum_j wt[j] * (w_tilde[j] - q[j])^2`.
    #[allow(clippy::too_many_arguments)]
    fn best_scale_h_feedback(
        x: &[f32],
        w0_grp: &[f32],
        wt: &[f32],
        u: &[f32],
        k: usize,
        i0: usize,
        cb: &[f32],
        cmax: f32,
    ) -> u16 {
        let gs = x.len();
        let mut wt_sum = 0f32;
        let mut wxx = 0f32;
        let mut am = 0f32;
        for (&y, &w) in x.iter().zip(wt.iter()) {
            if w > 0.0 {
                wt_sum += w;
                wxx = (w * y).mul_add(y, wxx);
                am = am.max(y.abs());
            }
        }
        if wt_sum <= 0.0 || am <= 0.0 || cmax <= 0.0 {
            return 0u16;
        }
        let s_hi = am / cmax;
        let s_rms = (wxx / wt_sum).sqrt() / cb_eff_rms(cb, cmax);
        let s_lo = 0.25 * s_hi;
        let mut cands = Vec::with_capacity(40);
        if 0.5 * s_rms < s_lo {
            for m in [0.5f32, 0.7, 0.85, 1.0, 1.2, 1.5] {
                let cand = m * s_rms;
                if cand > 0.0 && cand < s_lo {
                    cands.push(cand);
                }
            }
        }
        const R_STEP: f32 = 1.045_735_9;
        let mut r = 0.25f32;
        for i in 0..32 {
            let ratio = if i == 31 { 1.0 } else { r };
            cands.push(s_hi * ratio);
            r *= R_STEP;
        }
        let mut tmp = vec![0f32; gs];
        let mut best = f64::MAX;
        let mut bs = 0u16;
        let mut prev = 0u16;
        for cand in cands {
            let sh = model::f32_to_f16(cand);
            if sh == prev {
                continue;
            }
            prev = sh;
            let sf = super::super::gguf::f16_to_f32(sh);
            if !sf.is_finite() || sf <= 0.0 {
                continue;
            }
            let inv = 1.0 / sf;
            tmp.copy_from_slice(x);
            let mut e_acc = 0f64;
            for j in 0..gs {
                let wj = wt[j];
                if wj <= 0.0 {
                    continue;
                }
                let q = cb[model::cb_index(cb, tmp[j] * inv)] * sf;
                let res = (tmp[j] - q) as f64;
                e_acc += (wj as f64) * res * res;
                let err = w0_grp[j] - q;
                let urow = &u[(i0 + j) * k..];
                for m in j + 1..gs {
                    tmp[m] = err.mul_add(urow[i0 + m], tmp[m]);
                }
            }
            if e_acc < best {
                best = e_acc;
                bs = sh;
            }
        }
        bs
    }

    fn quantize_ablate(
        mut w: Vec<f32>,
        rows: usize,
        k: usize,
        u: &[f32],
        dead: &[bool],
        bits: u32,
        gs: usize,
        cb: &[f32],
        mode: AblateMode,
    ) -> WqMat {
        const B: usize = 128;
        let ng = k / gs;
        let mut codes = vec![0u8; rows * k];
        let mut scales = vec![0u16; rows * ng];
        let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
        for r in 0..rows {
            for i in 0..k {
                if dead[i] {
                    w[r * k + i] = 0.0;
                }
            }
        }
        let mut h_wt = vec![0f32; k];
        let mut unit_wt = vec![0f32; k];
        for g in 0..ng {
            let off = g * gs;
            let mut dmax = 0f32;
            for j in 0..gs {
                if !dead[off + j] {
                    dmax = dmax.max(u[(off + j) * k + (off + j)].abs());
                    unit_wt[off + j] = 1.0;
                }
            }
            if dmax > 0.0 {
                let inv = 1.0 / dmax;
                for j in 0..gs {
                    if !dead[off + j] {
                        let v = u[(off + j) * k + (off + j)] * inv;
                        h_wt[off + j] = v * v;
                    }
                }
            }
        }
        let w0 = w.clone();
        let mut e = vec![0f32; rows * B];
        let mut sinv = vec![0f32; rows];
        let mut sf = vec![0f32; rows];
        for c0 in (0..k).step_by(B) {
            for i in c0..c0 + B {
                if i % gs == 0 {
                    for r in 0..rows {
                        let x = &w[r * k + i..r * k + i + gs];
                        let w0g = &w0[r * k + i..r * k + i + gs];
                        let sh = match mode {
                            AblateMode::Old => model::best_scale(x, cb, cmax).0,
                            AblateMode::H => best_scale_h(x, &h_wt[i..i + gs], cb, cmax).0,
                            AblateMode::UnitNewGrid => best_scale_h(x, &unit_wt[i..i + gs], cb, cmax).0,
                            AblateMode::HFine55 => best_scale_h_grid(x, &h_wt[i..i + gs], cb, cmax, 0.55, 46, false).0,
                            AblateMode::HFine25 => best_scale_h_grid(x, &h_wt[i..i + gs], cb, cmax, 0.25, 76, true).0,
                            AblateMode::HFeedback => best_scale_h_feedback(x, w0g, &h_wt[i..i + gs], u, k, i, cb, cmax),
                        };
                        scales[r * ng + i / gs] = sh;
                        let s = super::super::gguf::f16_to_f32(sh);
                        sf[r] = s;
                        sinv[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    }
                }
                let urow = &u[i * k..i * k + c0 + B];
                for r in 0..rows {
                    let row = &mut w[r * k..r * k + c0 + B];
                    let q = model::cb_index(cb, row[i] * sinv[r]);
                    codes[r * k + i] = q as u8;
                    let err = w0[r * k + i] - cb[q] * sf[r];
                    e[r * B + i - c0] = err;
                    for j in i + 1..c0 + B {
                        row[j] = err.mul_add(urow[j], row[j]);
                    }
                }
            }
            let c1 = c0 + B;
            if c1 < k {
                for r in 0..rows {
                    for m in 0..B {
                        let em = e[r * B + m];
                        let ur = &u[(c0 + m) * k..];
                        for j in c1..k {
                            w[r * k + j] = em.mul_add(ur[j], w[r * k + j]);
                        }
                    }
                }
            }
        }
        WqMat { rows, k, bits, gs, codes, scales }
    }

    #[test]
    fn h_scale_ablation_3bit() {
        let (rows, k, gs) = (64, 256, 128);
        let seeds: [u64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let modes = [
            ("old", AblateMode::Old),
            ("h", AblateMode::H),
            ("(a)wt1+new", AblateMode::UnitNewGrid),
            ("(b)h+fine55", AblateMode::HFine55),
            ("(b')h+fine25", AblateMode::HFine25),
            ("(c)h+fb", AblateMode::HFeedback),
        ];

        for scenario in ["random", "outlier"] {
            for &bits in &[3u32, 2u32] {
                let cb = model::wq_codebook(bits, false);
                let mut totals = [0f64; 6];
                let mut wins = [0usize; 6];
                let mut losses = [0usize; 6];
                for &seed in &seeds {
                    let base_seed = if scenario == "random" { seed * 1000 } else { seed * 2000 };
                    let mut rng = TestRng(base_seed + bits as u64);
                    let mut col_scale = vec![1.0f32; k];
                    if scenario == "outlier" {
                        for &idx in &[3usize, 17, 130, 200] {
                            col_scale[idx] = 8.0;
                        }
                        for &idx in &[10usize, 50, 150, 220] {
                            col_scale[idx] = 0.05;
                        }
                    }
                    let mut h = make_spd(&mut rng, k, 512, &col_scale);
                    if scenario == "outlier" {
                        let dead_col = 77;
                        for i in 0..k {
                            h[dead_col * k + i] = 0.0;
                            h[i * k + dead_col] = 0.0;
                        }
                    }
                    let mut w: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
                    if scenario == "outlier" {
                        for r in 0..rows {
                            for &idx in &[10usize, 50, 150, 220] {
                                w[r * k + idx] = if (r + idx) % 2 == 0 { 12.0 } else { -12.0 };
                            }
                            for &idx in &[3usize, 17, 130, 200] {
                                w[r * k + idx] *= 4.0;
                            }
                        }
                    }
                    let (u, dead) = feedback(h.clone(), k, 0.01).unwrap();
                    let mut errs = [0f64; 6];
                    for (mi, &(_name, mode)) in modes.iter().enumerate() {
                        let q = quantize_ablate(w.clone(), rows, k, &u, &dead, bits, gs, &cb, mode);
                        errs[mi] = weighted_error(&w, &q, &cb, &h);
                        totals[mi] += errs[mi];
                    }
                    for mi in 1..modes.len() {
                        if errs[mi] < errs[0] {
                            wins[mi] += 1;
                        } else if errs[mi] > errs[0] {
                            losses[mi] += 1;
                        }
                    }
                }
                eprintln!("=== ablation scenario={scenario} bits={bits} ({} seeds) ===", seeds.len());
                for (mi, &(name, _)) in modes.iter().enumerate() {
                    let ratio = totals[mi] / totals[0];
                    if mi == 0 {
                        eprintln!("  {name:12} mean={:.6e}  ratio=1.0000", totals[mi] / seeds.len() as f64);
                    } else {
                        eprintln!(
                            "  {name:12} mean={:.6e}  ratio={ratio:.4}  ({:+.2}%)  win/loss={}/{}",
                            totals[mi] / seeds.len() as f64,
                            (ratio - 1.0) * 100.0,
                            wins[mi],
                            losses[mi]
                        );
                    }
                }
            }
        }
    }
}
