//! GPU correctness and determinism of the fused normalisation kernels
//! (`fpt::train::norm::{add_rms, rms_bwd}`) against an f64 CPU reference.
//! Skipped when there is no CUDA device.
//!
//! One `#[test]` only: `Dev::new` compiles the CUDA module with NVRTC once per process.

use fpt::rng::Rng;
use fpt::train::dev::Dev;
use fpt::train::norm;

fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mx = want.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-6);
    let mut err = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let e = if g.is_finite() { (g as f64 - w).abs() } else { f64::INFINITY };
        err = err.max(e);
    }
    err / mx
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn train_norm_matches_f64_reference_and_is_deterministic() {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping train norm test: {e}");
        return;
    }
    let dev = Dev::new().expect("Dev::new");
    let eps = 1e-5f32;
    let tol = 1e-5f64;
    let cases: &[(usize, usize)] = &[
        (256, 512),
        (1, 512),
        (33, 4096),
        (19, 127),
        (130, 513),
        (17, 1025),
        (12, 4100),
    ];

    let mut fails = Vec::new();
    let mut seed = 700u64;
    for &(n, d) in cases {
        seed += 1;
        let mut rng = Rng::new(seed);
        let ha = rng.vec(n * d, 0.5);
        let hb = rng.vec(n * d, 0.5);
        let hg: Vec<f32> = (0..d).map(|_| 1.0 + rng.uniform(0.5)).collect();
        let hdy = rng.vec(n * d, 0.5);
        let hdx0 = rng.vec(n * d, 0.3);
        let hdg0 = rng.vec(d, 0.3);

        // f64 reference for add_rms and rms_bwd
        let mut rx = vec![0f64; n * d];
        let mut rh = vec![0f64; n * d];
        let mut rrs = vec![0f64; n];
        let mut rdx = vec![0f64; n * d];
        let mut rdg = vec![0f64; d];
        for r in 0..n {
            let off = r * d;
            let mut sum_sq = 0f64;
            for i in 0..d {
                let x = ha[off + i] as f64 + hb[off + i] as f64;
                rx[off + i] = x;
                sum_sq += x * x;
            }
            let rs = 1.0 / (sum_sq / d as f64 + eps as f64).sqrt();
            rrs[r] = rs;
            let mut s = 0f64;
            for i in 0..d {
                let x = rx[off + i];
                let gv = hg[i] as f64;
                let dy = hdy[off + i] as f64;
                rh[off + i] = x * rs * gv;
                s += gv * dy * x;
                rdg[i] += dy * x * rs;
            }
            let c = s * rs * rs * rs / d as f64;
            for i in 0..d {
                rdx[off + i] = rs * hg[i] as f64 * hdy[off + i] as f64 - rx[off + i] * c;
            }
        }
        let rdx_acc: Vec<f64> = rdx.iter().zip(&hdx0).map(|(a, &b)| a + b as f64).collect();
        let rdg_acc: Vec<f64> = rdg.iter().zip(&hdg0).map(|(a, &b)| a + b as f64).collect();

        let da = dev.upload(&ha).unwrap();
        let db = dev.upload(&hb).unwrap();
        let dg = dev.upload(&hg).unwrap();
        let ddy = dev.upload(&hdy).unwrap();

        let (dx_new, dh, drs) = norm::add_rms(dev, da.ptr, db.ptr, dg.ptr, n, d, eps).unwrap();
        let ex = rel_err(&dx_new.read().unwrap(), &rx);
        let eh = rel_err(&dh.read().unwrap(), &rh);
        let er = rel_err(&drs.read().unwrap(), &rrs);

        // acc = false, run twice to verify bit-exact determinism
        let gdx1 = dev.alloc(n * d).unwrap();
        let gdg1 = dev.alloc(d).unwrap();
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, Some((gdx1.ptr, false)), Some((gdg1.ptr, false)), n, d).unwrap();
        let dx1 = gdx1.read().unwrap();
        let dg1 = gdg1.read().unwrap();

        let gdx2 = dev.alloc(n * d).unwrap();
        let gdg2 = dev.alloc(d).unwrap();
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, Some((gdx2.ptr, false)), Some((gdg2.ptr, false)), n, d).unwrap();
        let dx2 = gdx2.read().unwrap();
        let dg2 = gdg2.read().unwrap();

        let det = bits_eq(&dx1, &dx2) && bits_eq(&dg1, &dg2);
        let edx = rel_err(&dx1, &rdx);
        let edg = rel_err(&dg1, &rdg);

        // acc = true
        let gdx_a = dev.upload(&hdx0).unwrap();
        let gdg_a = dev.upload(&hdg0).unwrap();
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, Some((gdx_a.ptr, true)), Some((gdg_a.ptr, true)), n, d).unwrap();
        let edxa = rel_err(&gdx_a.read().unwrap(), &rdx_acc);
        let edga = rel_err(&gdg_a.read().unwrap(), &rdg_acc);

        // partial None: dx only, dg only, none
        let gdx_p = dev.alloc(n * d).unwrap();
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, Some((gdx_p.ptr, false)), None, n, d).unwrap();
        let edxp = rel_err(&gdx_p.read().unwrap(), &rdx);
        let gdg_p = dev.alloc(d).unwrap();
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, None, Some((gdg_p.ptr, false)), n, d).unwrap();
        let edgp = rel_err(&gdg_p.read().unwrap(), &rdg);
        norm::rms_bwd(dev, dx_new.ptr, dg.ptr, drs.ptr, ddy.ptr, None, None, n, d).unwrap();

        let ok = ex <= tol && eh <= tol && er <= tol && edx <= tol && edg <= tol && edxa <= tol && edga <= tol && edxp <= tol && edgp <= tol && det;
        println!(
            "n={n:<3} d={d:<4}: add_rms(x={ex:.2e} h={eh:.2e} rs={er:.2e}) bwd(dx={edx:.2e} dg={edg:.2e}) acc(dx={edxa:.2e} dg={edga:.2e}) partial(dx={edxp:.2e} dg={edgp:.2e}) det={det} {}",
            if ok { "ok" } else { "FAIL" }
        );
        if !ok {
            fails.push(format!("n={n} d={d}"));
        }
    }
    assert!(fails.is_empty(), "norm test failed: {}", fails.join(", "));
}
