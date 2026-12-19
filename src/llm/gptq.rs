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

/// GPTQ-round W (rows x k, consumed) to `bits`-bit codebook indices with one fp16
/// scale per row and `gs` inputs (chosen when the group is reached, from the fed-back
/// weights, for the least squared error); `u` from `feedback`.
pub fn quantize(mut w: Vec<f32>, rows: usize, k: usize, u: &[f32], dead: &[bool], bits: u32, gs: usize, cb: &[f32]) -> WqMat {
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
                for c0 in (0..k).step_by(B) {
                    // the block's columns, one at a time, feedback inside the block
                    for i in c0..c0 + B {
                        if i % gs == 0 {
                            for r in 0..nr {
                                let x = &wc[r * k + i..r * k + i + gs];
                                let (sh, _) = model::best_scale(x, cb, cmax);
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
}
