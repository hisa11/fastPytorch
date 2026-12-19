//! GPU correctness of the fused causal GQA FlashAttention-2 kernels
//! (`fpt::train::flash::{forward, backward}`) in both bf16 and 3xTF32 modes
//! against an f64 CPU reference.  Skipped when there is no CUDA device.
//!
//! One `#[test]` only: `Dev::new` compiles the CUDA module with NVRTC once per process.

use fpt::rng::Rng;
use fpt::train::dev::Dev;
use fpt::train::flash;

struct RefOut {
    o: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
}

/// Causal GQA attention forward and backward in f64.
#[allow(clippy::too_many_arguments)]
fn ref_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
) -> RefOut {
    let g = h / hkv;
    let scale = 1.0f64 / (hd as f64).sqrt();
    let q_stride = h * hd;
    let kv_stride = hkv * hd;
    let mut o = vec![0f64; b * s * q_stride];
    let mut dq = vec![0f64; b * s * q_stride];
    let mut dk = vec![0f64; b * s * kv_stride];
    let mut dv = vec![0f64; b * s * kv_stride];
    let mut p = vec![0f64; s];
    let mut dp = vec![0f64; s];

    for bi in 0..b {
        for hi in 0..h {
            let hki = hi / g;
            for qi in 0..s {
                let q_off = (bi * s + qi) * q_stride + hi * hd;
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    let k_off = (bi * s + ki) * kv_stride + hki * hd;
                    let mut dot = 0f64;
                    for d in 0..hd {
                        dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                    }
                    let sc = dot * scale;
                    p[ki] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum = 0f64;
                for ki in 0..=qi {
                    let e = (p[ki] - mx).exp();
                    p[ki] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for ki in 0..=qi {
                    p[ki] *= inv;
                }
                // O[bi, qi, hi, :] = sum_{ki <= qi} p[ki] * V[bi, ki, hki, :]
                for ki in 0..=qi {
                    let v_off = (bi * s + ki) * kv_stride + hki * hd;
                    let pk = p[ki];
                    for d in 0..hd {
                        o[q_off + d] += pk * v[v_off + d] as f64;
                    }
                }
                // dV[bi, ki, hki, :] += p[ki] * dO[bi, qi, hi, :]
                // dP[ki] = dot(dO[bi, qi, hi, :], V[bi, ki, hki, :])
                let mut pdp_sum = 0f64;
                for ki in 0..=qi {
                    let v_off = (bi * s + ki) * kv_stride + hki * hd;
                    let pk = p[ki];
                    let mut d = 0f64;
                    for c in 0..hd {
                        let dov = dout[q_off + c] as f64;
                        dv[v_off + c] += pk * dov;
                        d += dov * v[v_off + c] as f64;
                    }
                    dp[ki] = d;
                    pdp_sum += pk * d;
                }
                // dS[ki] = scale * p[ki] * (dP[ki] - sum_j p[j] dP[j])
                // dQ += dS * K, dK += dS * Q
                for ki in 0..=qi {
                    let k_off = (bi * s + ki) * kv_stride + hki * hd;
                    let ds = scale * p[ki] * (dp[ki] - pdp_sum);
                    for c in 0..hd {
                        dq[q_off + c] += ds * k[k_off + c] as f64;
                        dk[k_off + c] += ds * q[q_off + c] as f64;
                    }
                }
            }
        }
    }
    RefOut { o, dq, dk, dv }
}

fn rel_err(got: &[f32], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mx = want.iter().fold(0f64, |a, &b| a.max(b.abs())).max(floor);
    let mut err = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let e = if g.is_finite() { (g as f64 - w).abs() } else { f64::INFINITY };
        err = err.max(e);
    }
    err / mx
}

fn abs_max(x: &[f32]) -> f64 {
    x.iter().fold(0f64, |a, &b| a.max(b.abs() as f64))
}

#[allow(clippy::too_many_arguments)]
fn check_case(
    dev: &'static Dev,
    bf16: bool,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    tol: f64,
    seed: u64,
    r: &RefOut,
    hq: &[f32],
    hk: &[f32],
    hv: &[f32],
    hdout: &[f32],
) -> Result<(f64, f64, f64, f64), String> {
    dev.set_gemm_bf16(bf16);
    let dq_buf = dev.upload(hq)?;
    let dk_buf = dev.upload(hk)?;
    let dv_buf = dev.upload(hv)?;
    let ddo_buf = dev.upload(hdout)?;
    let (o_buf, lse_buf) = flash::forward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, b, s, h, hkv, hd, true, bf16)?;
    let lse = lse_buf.expect("lse must be saved");
    let go = dev.alloc(hq.len())?;
    let gk = dev.alloc(hk.len())?;
    let gv = dev.alloc(hv.len())?;
    let _ = seed;
    flash::backward(
        dev,
        dq_buf.ptr,
        dk_buf.ptr,
        dv_buf.ptr,
        o_buf.ptr,
        lse.ptr,
        ddo_buf.ptr,
        Some((go.ptr, false)),
        Some((gk.ptr, false)),
        Some((gv.ptr, false)),
        b,
        s,
        h,
        hkv,
        hd,
        bf16,
    )?;
    // Natural rounding scale for dQ/dK even when s == 1 (where dP - D == 0 identically).
    let (mq, mk, mv, mdo) = (abs_max(hq), abs_max(hk), abs_max(hv), abs_max(hdout));
    let dq_floor = (mdo * mv * mk).max(1e-6);
    let dk_floor = (mdo * mv * mq).max(1e-6);
    let eo = rel_err(&o_buf.read()?, &r.o, 1e-6);
    let eq = rel_err(&go.read()?, &r.dq, dq_floor);
    let ek = rel_err(&gk.read()?, &r.dk, dk_floor);
    let ev = rel_err(&gv.read()?, &r.dv, 1e-6);
    let _ = tol;
    Ok((eo, eq, ek, ev))
}

#[test]
fn train_attn_matches_f64_reference() {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping train attention test: {e}");
        return;
    }
    let dev = Dev::new().expect("Dev::new");
    let b = 2usize;
    let hds = [16usize, 32, 64, 128];
    let ss = [1usize, 17, 64, 65, 200];
    let head_cfgs = [(4usize, 4usize), (8, 2), (4, 1)];
    let precisions = [(true, "bf16", 2e-2f64), (false, "x3tf32", 1e-4f64)];

    let mut fails = Vec::new();
    let mut seed = 100u64;
    for &hd in &hds {
        for &s in &ss {
            for &(h, hkv) in &head_cfgs {
                seed += 1;
                let mut rng = Rng::new(seed);
                let hq = rng.vec(b * s * h * hd, 0.5);
                let hk = rng.vec(b * s * hkv * hd, 0.5);
                let hv = rng.vec(b * s * hkv * hd, 0.5);
                let hdout = rng.vec(b * s * h * hd, 0.5);
                let r = ref_attn(&hq, &hk, &hv, &hdout, b, s, h, hkv, hd);
                for &(bf16, pname, tol) in &precisions {
                    dev.set_gemm_bf16(bf16);
                    if dev.gemm_is_bf16() != bf16 {
                        println!("skip {pname} (precision pinned by env)");
                        continue;
                    }
                    let (eo, eq, ek, ev) = check_case(dev, bf16, b, s, h, hkv, hd, tol, seed, &r, &hq, &hk, &hv, &hdout).expect("flash");
                    let ok = eo <= tol && eq <= tol && ek <= tol && ev <= tol;
                    println!(
                        "hd={hd:<3} s={s:<3} h={h} hkv={hkv} b={b} {pname:<6}: O={eo:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e} (tol {tol:.0e}) {}",
                        if ok { "ok" } else { "FAIL" }
                    );
                    if !ok {
                        fails.push(format!("hd={hd} s={s} h={h} hkv={hkv} {pname}: O={eo:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e}"));
                    }
                }
            }
        }
    }

    // Extra tests: acc = true, partial None outputs, and save_lse = false
    for &(hd, s, h, hkv) in &[(64usize, 65usize, 8usize, 2usize), (128, 65, 4, 1)] {
        seed += 1;
        let mut rng = Rng::new(seed);
        let nq = b * s * h * hd;
        let nkv = b * s * hkv * hd;
        let hq = rng.vec(nq, 0.5);
        let hk = rng.vec(nkv, 0.5);
        let hv = rng.vec(nkv, 0.5);
        let hdout = rng.vec(nq, 0.5);
        let iq = rng.vec(nq, 0.3);
        let ik = rng.vec(nkv, 0.3);
        let iv = rng.vec(nkv, 0.3);
        let r = ref_attn(&hq, &hk, &hv, &hdout, b, s, h, hkv, hd);
        let wq_acc: Vec<f64> = r.dq.iter().zip(&iq).map(|(a, &b)| a + b as f64).collect();
        let wk_acc: Vec<f64> = r.dk.iter().zip(&ik).map(|(a, &b)| a + b as f64).collect();
        let wv_acc: Vec<f64> = r.dv.iter().zip(&iv).map(|(a, &b)| a + b as f64).collect();

        for &(bf16, pname, tol) in &precisions {
            dev.set_gemm_bf16(bf16);
            if dev.gemm_is_bf16() != bf16 {
                continue;
            }
            let dq_buf = dev.upload(&hq).unwrap();
            let dk_buf = dev.upload(&hk).unwrap();
            let dv_buf = dev.upload(&hv).unwrap();
            let ddo_buf = dev.upload(&hdout).unwrap();
            // save_lse = false
            let (o_no_lse, lse_none) = flash::forward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, b, s, h, hkv, hd, false, bf16).unwrap();
            assert!(lse_none.is_none());
            let eo0 = rel_err(&o_no_lse.read().unwrap(), &r.o, 1e-6);
            let (o_buf, lse_buf) = flash::forward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, b, s, h, hkv, hd, true, bf16).unwrap();
            let lse = lse_buf.unwrap();
            // Toggle dev's GEMM precision between forward and backward to confirm backward uses the saved flag.
            dev.set_gemm_bf16(!bf16);

            // acc = true on all three
            let go = dev.upload(&iq).unwrap();
            let gk = dev.upload(&ik).unwrap();
            let gv = dev.upload(&iv).unwrap();
            flash::backward(
                dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr,
                Some((go.ptr, true)), Some((gk.ptr, true)), Some((gv.ptr, true)),
                b, s, h, hkv, hd, bf16,
            ).unwrap();
            let eq = rel_err(&go.read().unwrap(), &wq_acc, 1e-6);
            let ek = rel_err(&gk.read().unwrap(), &wk_acc, 1e-6);
            let ev = rel_err(&gv.read().unwrap(), &wv_acc, 1e-6);
            let ok_acc = eo0 <= tol && eq <= tol && ek <= tol && ev <= tol;
            println!(
                "acc=1 no_lse hd={hd:<3} s={s:<3} h={h} hkv={hkv} {pname:<6}: O={eo0:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e} {}",
                if ok_acc { "ok" } else { "FAIL" }
            );
            if !ok_acc {
                fails.push(format!("acc=1 hd={hd} s={s} {pname}: O={eo0:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e}"));
            }

            // partial None: dQ only, dK only, dV only, none
            let gq1 = dev.alloc(nq).unwrap();
            flash::backward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr, Some((gq1.ptr, false)), None, None, b, s, h, hkv, hd, bf16).unwrap();
            let eq1 = rel_err(&gq1.read().unwrap(), &r.dq, 1e-6);
            let gk1 = dev.alloc(nkv).unwrap();
            flash::backward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr, None, Some((gk1.ptr, false)), None, b, s, h, hkv, hd, bf16).unwrap();
            let ek1 = rel_err(&gk1.read().unwrap(), &r.dk, 1e-6);
            let gv1 = dev.alloc(nkv).unwrap();
            flash::backward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr, None, None, Some((gv1.ptr, false)), b, s, h, hkv, hd, bf16).unwrap();
            let ev1 = rel_err(&gv1.read().unwrap(), &r.dv, 1e-6);
            flash::backward(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr, None, None, None, b, s, h, hkv, hd, bf16).unwrap();
            let ok_p = eq1 <= tol && ek1 <= tol && ev1 <= tol;
            println!(
                "partial hd={hd:<3} s={s:<3} h={h} hkv={hkv} {pname:<6}: dQ={eq1:.2e} dK={ek1:.2e} dV={ev1:.2e} {}",
                if ok_p { "ok" } else { "FAIL" }
            );
            if !ok_p {
                fails.push(format!("partial hd={hd} s={s} {pname}: dQ={eq1:.2e} dK={ek1:.2e} dV={ev1:.2e}"));
            }
        }
    }

    // Fused RoPE + FlashAttention tests: both precisions, hd {64, 128}, s {1, 65, 200},
    // pos0 {0, 7}, with and without invf table.
    let base = 10000.0f32;
    let lbase = base.ln();
    let rope_freqs = |hd: usize, invf: Option<&[f32]>| -> Vec<f64> {
        (0..hd / 2)
            .map(|pr| match invf {
                Some(t) => t[pr] as f64,
                None => (-2.0 * pr as f64 / hd as f64 * lbase as f64).exp(),
            })
            .collect()
    };
    let unrope_f64 = |dx: &[f64], nh: usize, hd: usize, s: usize, pos0: usize, freqs: &[f64]| -> Vec<f64> {
        let mut y = vec![0f64; dx.len()];
        let stride = nh * hd;
        for bi in 0..b {
            for r in 0..s {
                let pos = (r + pos0) as f64;
                for hi in 0..nh {
                    let off = (bi * s + r) * stride + hi * hd;
                    for pr in 0..hd / 2 {
                        let ang = pos * freqs[pr];
                        let (sn, cs) = (ang.sin(), ang.cos());
                        let a = dx[off + 2 * pr];
                        let c = dx[off + 2 * pr + 1];
                        y[off + 2 * pr] = a * cs + c * sn;
                        y[off + 2 * pr + 1] = -a * sn + c * cs;
                    }
                }
            }
        }
        y
    };
    for &hd in &[64usize, 128] {
        for &s in &[1usize, 65, 200] {
            let (h, hkv) = (4usize, 2usize);
            for &pos0 in &[0usize, 7] {
                for &use_invf in &[false, true] {
                    seed += 1;
                    let mut rng = Rng::new(seed);
                    let hq = rng.vec(b * s * h * hd, 0.5);
                    let hk = rng.vec(b * s * hkv * hd, 0.5);
                    let hv = rng.vec(b * s * hkv * hd, 0.5);
                    let hdout = rng.vec(b * s * h * hd, 0.5);
                    let invf_host: Option<Vec<f32>> = if use_invf {
                        Some((0..hd / 2).map(|i| 0.01 + 0.5 * (i as f32 + 1.0) / (hd as f32)).collect())
                    } else {
                        None
                    };
                    let freqs = rope_freqs(hd, invf_host.as_deref());
                    let qr = {
                        let mut y = vec![0f32; hq.len()];
                        let stride = h * hd;
                        for bi in 0..b {
                            for r in 0..s {
                                let pos = (r + pos0) as f64;
                                for hi in 0..h {
                                    let off = (bi * s + r) * stride + hi * hd;
                                    for pr in 0..hd / 2 {
                                        let ang = pos * freqs[pr];
                                        let (sn, cs) = (ang.sin(), ang.cos());
                                        let a = hq[off + 2 * pr] as f64;
                                        let c = hq[off + 2 * pr + 1] as f64;
                                        y[off + 2 * pr] = (a * cs - c * sn) as f32;
                                        y[off + 2 * pr + 1] = (a * sn + c * cs) as f32;
                                    }
                                }
                            }
                        }
                        y
                    };
                    let kr = {
                        let mut y = vec![0f32; hk.len()];
                        let stride = hkv * hd;
                        for bi in 0..b {
                            for r in 0..s {
                                let pos = (r + pos0) as f64;
                                for hi in 0..hkv {
                                    let off = (bi * s + r) * stride + hi * hd;
                                    for pr in 0..hd / 2 {
                                        let ang = pos * freqs[pr];
                                        let (sn, cs) = (ang.sin(), ang.cos());
                                        let a = hk[off + 2 * pr] as f64;
                                        let c = hk[off + 2 * pr + 1] as f64;
                                        y[off + 2 * pr] = (a * cs - c * sn) as f32;
                                        y[off + 2 * pr + 1] = (a * sn + c * cs) as f32;
                                    }
                                }
                            }
                        }
                        y
                    };
                    let r_rot = ref_attn(&qr, &kr, &hv, &hdout, b, s, h, hkv, hd);
                    let want_dq = unrope_f64(&r_rot.dq, h, hd, s, pos0, &freqs);
                    let want_dk = unrope_f64(&r_rot.dk, hkv, hd, s, pos0, &freqs);
                    let (mq, mk, mv, mdo) = (abs_max(&hq), abs_max(&hk), abs_max(&hv), abs_max(&hdout));
                    let dq_floor = (mdo * mv * mk).max(1e-6);
                    let dk_floor = (mdo * mv * mq).max(1e-6);

                    let dq_buf = dev.upload(&hq).unwrap();
                    let dk_buf = dev.upload(&hk).unwrap();
                    let dv_buf = dev.upload(&hv).unwrap();
                    let ddo_buf = dev.upload(&hdout).unwrap();
                    let invf_buf = invf_host.as_ref().map(|t| dev.upload(t).unwrap());
                    let rope = flash::RopeArgs { pos0, lbase, invf: invf_buf.as_ref().map_or(0, |x| x.ptr) };

                    for &(bf16, pname, tol) in &precisions {
                        let (o_buf, lse_buf, cs_tab) = flash::forward_rope(dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, b, s, h, hkv, hd, true, bf16, rope).unwrap();
                        let lse = lse_buf.unwrap();
                        let go = dev.alloc(hq.len()).unwrap();
                        let gk = dev.alloc(hk.len()).unwrap();
                        let gv = dev.alloc(hv.len()).unwrap();
                        flash::backward_rope(
                            dev, dq_buf.ptr, dk_buf.ptr, dv_buf.ptr, o_buf.ptr, lse.ptr, ddo_buf.ptr,
                            Some((go.ptr, false)), Some((gk.ptr, false)), Some((gv.ptr, false)),
                            b, s, h, hkv, hd, bf16, cs_tab.ptr,
                        ).unwrap();
                        let eo = rel_err(&o_buf.read().unwrap(), &r_rot.o, 1e-6);
                        let eq = rel_err(&go.read().unwrap(), &want_dq, dq_floor);
                        let ek = rel_err(&gk.read().unwrap(), &want_dk, dk_floor);
                        let ev = rel_err(&gv.read().unwrap(), &r_rot.dv, 1e-6);
                        let ok = eo <= tol && eq <= tol && ek <= tol && ev <= tol;
                        println!(
                            "rope hd={hd:<3} s={s:<3} pos0={pos0} invf={} {pname:<6}: O={eo:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e} {}",
                            use_invf as u8,
                            if ok { "ok" } else { "FAIL" }
                        );
                        if !ok {
                            fails.push(format!("rope hd={hd} s={s} pos0={pos0} invf={} {pname}: O={eo:.2e} dQ={eq:.2e} dK={ek:.2e} dV={ev:.2e}", use_invf as u8));
                        }
                    }
                }
            }
        }
    }

    assert!(fails.is_empty(), "{} flash attention case(s) out of tolerance:\n{}", fails.len(), fails.join("\n"));
}
