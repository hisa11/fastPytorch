//! GPU correctness tests for `fpt::train::qkl`: bit-packed codebook index
//! round-trip (`pack_codes` / `unpack_codes`) and top-k teacher KL loss + gradient
//! (`kl_topk`) against an f64 host reference, plus an f64 central-difference check
//! of the gradient formula.  GPU checks are skipped when there is no CUDA device.

use fpt::rng::Rng;
use fpt::train::dev::Dev;
use fpt::train::qkl;

/// Approximate standard normal sample (Box-Muller) from `Rng`.
fn randn(rng: &mut Rng, std: f32) -> f32 {
    let u1 = ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64).max(1e-12);
    let u2 = (rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64;
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (z * std as f64) as f32
}

/// Build `k` distinct ascending ids in `0..v`, always including `0` (when `k >= 1`)
/// and `v - 1` (when `k >= 2`), plus `force_in` if given.
fn sample_topk_ids(rng: &mut Rng, v: usize, k: usize, force_in: Option<usize>, exclude: Option<usize>) -> Vec<i32> {
    let mut ids = Vec::with_capacity(k);
    let try_push = |ids: &mut Vec<i32>, id: usize| {
        if id < v && Some(id) != exclude && !ids.contains(&(id as i32)) && ids.len() < k {
            ids.push(id as i32);
        }
    };
    if let Some(id) = force_in {
        try_push(&mut ids, id);
    }
    try_push(&mut ids, 0);
    try_push(&mut ids, v - 1);
    while ids.len() < k {
        let id = (rng.next_u64() as usize) % v;
        try_push(&mut ids, id);
    }
    ids.sort_unstable();
    ids
}

/// Generate teacher log-probs for `k` entries and `tail` log-prob.
/// When `no_tail` is true, the top-k probabilities sum to 1 and `tail = -1e30`.
fn sample_teacher_probs(rng: &mut Rng, k: usize, no_tail: bool) -> (Vec<f32>, f32) {
    let mut raw: Vec<f64> = (0..k).map(|_| ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64) + 0.05).collect();
    let rest_raw = if no_tail { 0.0 } else { ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64) + 0.05 };
    let sum: f64 = raw.iter().sum::<f64>() + rest_raw;
    let lp: Vec<f32> = raw.drain(..).map(|x| (x / sum).ln() as f32).collect();
    let tail = if no_tail { -1e30f32 } else { (rest_raw / sum).ln() as f32 };
    (lp, tail)
}

/// Exact f64 reference of `k_kl_topk` for one row.
/// Returns `(kl_row, grad_row)`.
fn kl_row_f64(x: &[f32], idx: &[i32], lp: &[f32], tail: f32, w: f32) -> (f64, Vec<f64>) {
    let v = x.len();
    let k = idx.len();
    if idx[0] < 0 {
        return (0.0, vec![0.0; v]);
    }
    let mut in_top = vec![false; v];
    for &id in idx {
        in_top[id as usize] = true;
    }
    let mx = x.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
    let mut s = 0.0f64;
    let mut rsum = 0.0f64;
    let mut ex = vec![0.0f64; v];
    for i in 0..v {
        let e = (x[i] as f64 - mx).exp();
        ex[i] = e;
        s += e;
        if !in_top[i] {
            rsum += e;
        }
    }
    let r = rsum.max(1e-37);
    let log_s = s.ln();
    let mut p_top = 0.0f64;
    let mut kl = 0.0f64;
    for j in 0..k {
        let id = idx[j] as usize;
        let lpj = lp[j] as f64;
        let pj = lpj.exp();
        p_top += pj;
        let log_q = (x[id] as f64 - mx) - log_s;
        kl += pj * (lpj - log_q);
    }
    let p_rest = if tail <= -1e29f32 { 0.0 } else { (tail as f64).exp() };
    if p_rest > 0.0 {
        kl += p_rest * (tail as f64 - (r.ln() - log_s));
    }
    let big_p = p_top + p_rest;
    let wf = w as f64;
    let mut g = vec![0.0f64; v];
    for i in 0..v {
        let q = ex[i] / s;
        let mut gi = big_p * q;
        if !in_top[i] && p_rest > 0.0 {
            gi -= p_rest * ex[i] / r;
        }
        g[i] = wf * gi;
    }
    for j in 0..k {
        g[idx[j] as usize] -= wf * (lp[j] as f64).exp();
    }
    (kl, g)
}

/// Evaluate `KL_r` directly in f64 from f64 logits (for central differences).
fn kl_loss_only_f64(x: &[f64], idx: &[i32], lp: &[f32], tail: f32) -> f64 {
    let v = x.len();
    let k = idx.len();
    let mut in_top = vec![false; v];
    for &id in idx {
        in_top[id as usize] = true;
    }
    let mx = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut s = 0.0f64;
    let mut rsum = 0.0f64;
    for i in 0..v {
        let e = (x[i] - mx).exp();
        s += e;
        if !in_top[i] {
            rsum += e;
        }
    }
    let r = rsum.max(1e-37);
    let log_s = s.ln();
    let mut kl = 0.0f64;
    for j in 0..k {
        let id = idx[j] as usize;
        let lpj = lp[j] as f64;
        let pj = lpj.exp();
        kl += pj * (lpj - ((x[id] - mx) - log_s));
    }
    let p_rest = if tail <= -1e29f32 { 0.0 } else { (tail as f64).exp() };
    if p_rest > 0.0 {
        kl += p_rest * (tail as f64 - (r.ln() - log_s));
    }
    kl
}

fn check_kl_case(
    dev: &'static Dev,
    name: &str,
    v: usize,
    k: usize,
    logits: &[f32],
    idx: &[i32],
    lp: &[f32],
    tail: &[f32],
    w: f32,
    row_off: usize,
) {
    let rows = tail.len();
    assert_eq!(logits.len(), rows * v);
    assert_eq!(idx.len(), rows * k);
    assert_eq!(lp.len(), rows * k);
    assert!(row_off < rows);

    let active_rows = rows - row_off;
    let mut want_loss = 0.0f64;
    let mut want_cnt = 0.0f64;
    let mut want_g = vec![0.0f64; active_rows * v];
    for r in 0..active_rows {
        let sr = r + row_off;
        let (kl, g) = kl_row_f64(
            &logits[sr * v..(sr + 1) * v],
            &idx[sr * k..(sr + 1) * k],
            &lp[sr * k..(sr + 1) * k],
            tail[sr],
            w,
        );
        if idx[sr * k] >= 0 {
            want_loss += kl;
            want_cnt += 1.0;
        }
        want_g[r * v..(r + 1) * v].copy_from_slice(&g);
    }

    let dx = dev.upload(logits).unwrap();
    let didx = dev.upload_i32(idx).unwrap();
    let dlp = dev.upload(lp).unwrap();
    let dtail = dev.upload(tail).unwrap();
    let dloss = dev.zeros(2).unwrap();

    qkl::kl_topk(
        dev,
        dx.ptr + (row_off * v * 4) as u64,
        active_rows,
        v,
        didx.ptr + (row_off * k * 4) as u64,
        dlp.ptr + (row_off * k * 4) as u64,
        dtail.ptr + (row_off * 4) as u64,
        k,
        w,
        &dloss,
    )
    .unwrap();

    let got_loss = dloss.read().unwrap();
    let got_all = dx.read().unwrap();
    let got_g = &got_all[row_off * v..];

    assert!(got_loss[0].is_finite(), "{name}: non-finite loss {}", got_loss[0]);
    let loss_rel = (got_loss[0] as f64 - want_loss).abs() / want_loss.abs().max(1e-6);
    assert!(
        loss_rel <= 1e-4,
        "{name}: loss mismatch got={} want={want_loss} rel={loss_rel:.3e}",
        got_loss[0]
    );
    assert_eq!(got_loss[1] as f64, want_cnt, "{name}: count mismatch got={} want={want_cnt}", got_loss[1]);

    // Leading rows before row_off must remain untouched.
    for i in 0..row_off * v {
        assert_eq!(got_all[i].to_bits(), logits[i].to_bits(), "{name}: row before offset modified at {i}");
    }

    let max_g = want_g.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
    let tol = 1e-6 + 1e-4 * max_g;
    let mut worst = 0.0f64;
    let mut worst_i = 0usize;
    for i in 0..active_rows * v {
        let g = got_g[i];
        assert!(g.is_finite(), "{name}: non-finite grad at {i}: {g}");
        let err = (g as f64 - want_g[i]).abs();
        if err > worst {
            worst = err;
            worst_i = i;
        }
    }
    assert!(
        worst <= tol,
        "{name}: grad mismatch at {worst_i} got={} want={} err={worst:.3e} tol={tol:.3e} max_g={max_g:.3e}",
        got_g[worst_i],
        want_g[worst_i]
    );
}

#[test]
fn kl_topk_gradient_matches_central_difference() {
    let mut rng = Rng::new(42);
    let eps = 1e-6f64;
    for &(tail, label) in &[(-1.2f32, "with_tail"), (-1e30f32, "no_tail")] {
        let v = 64;
        let k = 7;
        let x: Vec<f32> = (0..v).map(|_| randn(&mut rng, 1.5)).collect();
        let idx = sample_topk_ids(&mut rng, v, k, Some(17), Some(23));
        let (lp, t_gen) = sample_teacher_probs(&mut rng, k, tail <= -1e29f32);
        let tail_val = if tail <= -1e29f32 { tail } else { t_gen };
        let w = 0.37f32;
        let (_, g) = kl_row_f64(&x, &idx, &lp, tail_val, w);
        let mut xf: Vec<f64> = x.iter().map(|&a| a as f64).collect();
        let coords = [0usize, idx[1] as usize, 23, v - 1];
        for c in coords {
            let orig = xf[c];
            xf[c] = orig + eps;
            let lp_p = kl_loss_only_f64(&xf, &idx, &lp, tail_val);
            xf[c] = orig - eps;
            let lp_m = kl_loss_only_f64(&xf, &idx, &lp, tail_val);
            xf[c] = orig;
            let fd = (w as f64) * (lp_p - lp_m) / (2.0 * eps);
            let err = (g[c] - fd).abs();
            let tol = 1e-7 + 1e-6 * fd.abs();
            assert!(err <= tol, "{label} coord {c}: analytic={} fd={} err={err:.3e}", g[c], fd);
        }
    }
}

#[test]
fn train_qkl_gpu() {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping train qkl test: {e}");
        return;
    }
    let dev = Dev::new().expect("Dev::new");
    let mut rng = Rng::new(2026);

    // 1) Packed codes round trip for bits 2, 3, 4 and n in {1, 9, 10, 11, 4096*3+7}.
    for &bits in &[2u32, 3, 4] {
        let limit = 1u8 << bits;
        for &n in &[1usize, 9, 10, 11, 4096 * 3 + 7] {
            let codes: Vec<u8> = (0..n).map(|i| ((rng.next_u64() as usize + i) as u8) % limit).collect();
            let words = qkl::pack_codes(&codes, bits);
            let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let dpacked = dev.upload_bytes(&word_bytes).unwrap();
            let dout = dev.alloc(n.div_ceil(4)).unwrap();
            dev.fill(&dout, f32::from_bits(0xa5a5_a5a5)).unwrap();
            qkl::unpack_codes(dev, &dpacked, n, bits, &dout).unwrap();
            let out_words = dout.read().unwrap();
            let out_bytes: Vec<u8> = out_words.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
            assert_eq!(&out_bytes[..n], codes.as_slice(), "unpack mismatch bits={bits} n={n}");
        }
    }

    // 2) KL top-k against f64 reference for V in {1000, 8192, 128256}, K in {1, 7, 64}.
    for &v in &[1000usize, 8192] {
        for &k in &[1usize, 7, 64] {
            // Rows:
            //   0: random logits (std 2), with tail
            //   1: random logits (std 2), tail = -1e30
            //   2: peaked (+30) with peak inside top-k (with tail)
            //   3: peaked (+30) with peak outside top-k (with tail)
            //   4: masked row (idx[0] = -1)
            //   5: peaked (+30) with peak inside top-k and tail = -1e30
            let rows = 6;
            let mut logits = vec![0.0f32; rows * v];
            let mut idx = vec![0i32; rows * k];
            let mut lp = vec![0.0f32; rows * k];
            let mut tail = vec![0.0f32; rows];

            for r in 0..rows {
                for i in 0..v {
                    logits[r * v + i] = randn(&mut rng, if r == 2 || r == 5 { 0.0 } else { 2.0 });
                }
                let (ids, (lpr, tr)) = match r {
                    0 => (sample_topk_ids(&mut rng, v, k, None, None), sample_teacher_probs(&mut rng, k, false)),
                    1 => (sample_topk_ids(&mut rng, v, k, None, None), sample_teacher_probs(&mut rng, k, true)),
                    2 | 5 => {
                        let peak = v / 2;
                        logits[r * v + peak] = 30.0;
                        let ids = sample_topk_ids(&mut rng, v, k, Some(peak), None);
                        let p = sample_teacher_probs(&mut rng, k, r == 5);
                        (ids, p)
                    }
                    3 => {
                        let peak = v / 3;
                        logits[r * v + peak] = 30.0;
                        let ids = sample_topk_ids(&mut rng, v, k, None, Some(peak));
                        let p = sample_teacher_probs(&mut rng, k, false);
                        (ids, p)
                    }
                    _ => (vec![-1i32; k], (vec![0.0f32; k], -1e30f32)),
                };
                idx[r * k..(r + 1) * k].copy_from_slice(&ids);
                lp[r * k..(r + 1) * k].copy_from_slice(&lpr);
                tail[r] = tr;
            }

            // On row 2 (V = 1000, peak = 30, others = 0, peak inside top-k), verify naive
            // 1 - sum q_topk really cancels to 0 in fp32 while kl_topk stays finite & accurate.
            if v == 1000 {
                let r = 2;
                let xr = &logits[r * v..(r + 1) * v];
                let mx = xr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s: f32 = xr.iter().map(|&x| (x - mx).exp()).sum();
                let q_top: f32 = idx[r * k..(r + 1) * k].iter().map(|&id| (xr[id as usize] - mx).exp() / s).sum();
                assert_eq!(1.0f32 - q_top, 0.0f32, "expected fp32 cancellation for peaked V=1000 K={k}");
            }

            let name = format!("kl_v{v}_k{k}");
            check_kl_case(dev, &name, v, k, &logits, &idx, &lp, &tail, 0.25, 0);
            // Also verify non-zero row offset on raw device pointers.
            check_kl_case(dev, &format!("{name}_off1"), v, k, &logits, &idx, &lp, &tail, 0.5, 1);
        }
    }

    // Large vocabulary V = 128256 (1-2 rows per launch to stay small on GPU).
    let v = 128256;
    for &k in &[1usize, 7, 64] {
        // 2 rows: peaked inside top-k (with tail) + random with peak outside top-k
        let rows = 2;
        let mut logits = vec![0.0f32; rows * v];
        let mut idx = vec![0i32; rows * k];
        let mut lp = vec![0.0f32; rows * k];
        let mut tail = vec![0.0f32; rows];
        // Row 0: random std 2, plus tail
        for i in 0..v {
            logits[i] = randn(&mut rng, 2.0);
        }
        let ids0 = sample_topk_ids(&mut rng, v, k, None, None);
        let (lp0, t0) = sample_teacher_probs(&mut rng, k, false);
        idx[..k].copy_from_slice(&ids0);
        lp[..k].copy_from_slice(&lp0);
        tail[0] = t0;
        // Row 1: peaked (+30) inside top-k when k >= 1, with non-zero tail
        let peak = v / 2;
        logits[v + peak] = 30.0;
        let ids1 = sample_topk_ids(&mut rng, v, k, Some(peak), None);
        let (lp1, t1) = sample_teacher_probs(&mut rng, k, false);
        idx[k..2 * k].copy_from_slice(&ids1);
        lp[k..2 * k].copy_from_slice(&lp1);
        tail[1] = t1;
        check_kl_case(dev, &format!("kl_v{v}_k{k}_r2"), v, k, &logits, &idx, &lp, &tail, 1.0 / 3.0, 0);

        // 1 row: masked or peaked outside top-k
        let mut logits1 = vec![0.0f32; v];
        let peak_out = v / 3;
        logits1[peak_out] = 30.0;
        let ids_out = sample_topk_ids(&mut rng, v, k, None, Some(peak_out));
        let (lp_out, t_out) = sample_teacher_probs(&mut rng, k, false);
        check_kl_case(dev, &format!("kl_v{v}_k{k}_peakout"), v, k, &logits1, &ids_out, &lp_out, &[t_out], 1.0, 0);
    }
}
