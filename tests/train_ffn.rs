//! GPU correctness of the fused SwiGLU feed-forward op `Tape::ffn` (forward and backward) in
//! bf16 mode (fused GEMM epilogues `gemm_swiglu` / `gemm_dswiglu`) and TF32 mode (plain GEMMs
//! plus `k_swiglu` / `k_swiglu_bwd`) against an f64 CPU reference computed from the same fp32
//! inputs.  Covers gradient subsets and gradient accumulation into existing slots.  Skipped
//! when there is no CUDA device.
//!
//! One `#[test]` only: `Dev::new` compiles the CUDA module with NVRTC once per process.
use fpt::rng::Rng;
use fpt::train::autograd::{Tape, Tensor};
use fpt::train::dev::{Dev, Gm};
use std::rc::Rc;

struct Shape {
    n: usize,
    d: usize,
    f: usize,
    o: usize,
}

/// f64 reference of one ffn call: y, dx, dwgu, dwdn.
struct Reference {
    y: Vec<f64>,
    dx: Vec<f64>,
    dwgu: Vec<f64>,
    dwdn: Vec<f64>,
}

fn reference(s: &Shape, x: &[f32], wgu: &[f32], wdn: &[f32], dy: &[f32]) -> Reference {
    let (n, d, f, o) = (s.n, s.d, s.f, s.o);
    let f2 = 2 * f;
    let mut h = vec![0f64; n * f];
    let mut dgu = vec![0f64; n * f2];
    let mut y = vec![0f64; n * o];
    for i in 0..n {
        let mut gu = vec![0f64; f2];
        for (j, v) in gu.iter_mut().enumerate() {
            *v = (0..d).map(|l| x[i * d + l] as f64 * wgu[j * d + l] as f64).sum();
        }
        for j in 0..f {
            let (g, u) = (gu[2 * j], gu[2 * j + 1]);
            let sg = 1.0 / (1.0 + (-g).exp());
            h[i * f + j] = g * sg * u;
            let dh: f64 = (0..o).map(|c| dy[i * o + c] as f64 * wdn[c * f + j] as f64).sum();
            dgu[i * f2 + 2 * j] = dh * u * sg * (1.0 + g * (1.0 - sg));
            dgu[i * f2 + 2 * j + 1] = dh * g * sg;
        }
        for c in 0..o {
            y[i * o + c] = (0..f).map(|j| h[i * f + j] * wdn[c * f + j] as f64).sum();
        }
    }
    let mut dx = vec![0f64; n * d];
    for i in 0..n {
        for l in 0..d {
            dx[i * d + l] = (0..f2).map(|j| dgu[i * f2 + j] * wgu[j * d + l] as f64).sum();
        }
    }
    let mut dwgu = vec![0f64; f2 * d];
    for j in 0..f2 {
        for l in 0..d {
            dwgu[j * d + l] = (0..n).map(|i| dgu[i * f2 + j] * x[i * d + l] as f64).sum();
        }
    }
    let mut dwdn = vec![0f64; o * f];
    for c in 0..o {
        for j in 0..f {
            dwdn[c * f + j] = (0..n).map(|i| dy[i * o + c] as f64 * h[i * f + j]).sum();
        }
    }
    Reference { y, dx, dwgu, dwdn }
}

/// max |got - want| / max(max |want|, 1e-3); non-finite => inf.
fn rel_err(got: &[f32], want: &[f64], k: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mx = want.iter().fold(0f64, |a, &b| a.max((k * b).abs())).max(1e-3);
    let mut err = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let e = if g.is_finite() { (g as f64 - k * w).abs() } else { f64::INFINITY };
        err = err.max(e);
    }
    err / mx
}

/// One case; returns (y, dx, dwgu, dwdn) errors (None for gradients that must be absent and are).
fn run_case(
    dev: &'static Dev,
    s: &Shape,
    rg: (bool, bool, bool),
    twice: bool,
    seed: u64,
) -> Result<[Option<f64>; 4], String> {
    let (n, d, f, o) = (s.n, s.d, s.f, s.o);
    let mut rng = Rng::new(seed);
    let hx = rng.vec(n * d, 1.0);
    let hwgu = rng.vec(2 * f * d, 0.5);
    let hwdn = rng.vec(o * f, 0.5);
    let hdy = rng.vec(n * o, 1.0);
    let r = reference(s, &hx, &hwgu, &hwdn, &hdy);
    // y = ffn (+ ffn) with the same dy for both contributions: everything scales by k
    let k = if twice { 2.0 } else { 1.0 };

    let x = Tensor::new(dev.upload(&hx)?, n, d, true).leaf(rg.0);
    let wgu = Tensor::new(dev.upload(&hwgu)?, 2 * f, d, true).leaf(rg.1);
    let wdn = Tensor::new(dev.upload(&hwdn)?, o, f, true).leaf(rg.2);
    let dy = Rc::new(dev.upload(&hdy)?);
    let mut tp = Tape::new(dev, true);
    let y1 = tp.ffn(&x, &wgu, &wdn)?;
    let out = if twice {
        let y2 = tp.ffn(&x, &wgu, &wdn)?;
        tp.add(&y1, &y2)?
    } else {
        y1
    };
    let y = out.read()?;
    let grads = tp.backward_from(&out, dy)?;
    let mut res = [Some(rel_err(&y, &r.y, k)), None, None, None];
    let items = [(&x, rg.0, &r.dx), (&wgu, rg.1, &r.dwgu), (&wdn, rg.2, &r.dwdn)];
    for (i, (t, need, want)) in items.iter().enumerate() {
        match (grads.get(t), *need) {
            (Some(g), true) => res[i + 1] = Some(rel_err(&g.read()?, want, k)),
            (None, false) => {}
            (Some(_), false) => return Err(format!("gradient {i} present but the tensor does not require one")),
            (None, true) => return Err(format!("gradient {i} missing")),
        }
    }
    Ok(res)
}

#[test]
fn train_ffn_matches_f64_reference() {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping train FFN test: {e}");
        return;
    }
    let dev = Dev::new().expect("Dev::new");
    let shapes = [
        Shape { n: 256, d: 128, f: 192, o: 128 },
        Shape { n: 37, d: 64, f: 53, o: 40 },
        Shape { n: 3, d: 64, f: 24, o: 32 },
    ];
    // (name, (x, wgu, wdn) require gradients, run ffn twice)
    let modes: [(&str, (bool, bool, bool), bool); 6] = [
        ("all", (true, true, true), false),
        ("x only", (true, false, false), false),
        ("wgu+wdn", (false, true, true), false),
        ("wdn only", (false, false, true), false),
        ("all, accumulate", (true, true, true), true),
        ("wgu+wdn, accumulate", (false, true, true), true),
    ];
    let mut fails = Vec::new();
    let mut runs = 0usize;
    for (bf16, pname, tol) in [(true, "bf16", 1.5e-2f64), (false, "tf32", 2e-3f64)] {
        dev.set_gemm_bf16(bf16);
        if dev.gemm_is_bf16() != bf16 {
            eprintln!("note: FPT_GEMM/FPT_GEMM_EXACT pins the precision; skipping {pname}");
            continue;
        }
        if bf16 {
            // the (256, 128, 192, 128) forward must really take the fused path
            let (n, d, f2) = (256usize, 128usize, 384usize);
            let (a, b) = (dev.alloc(n * d).unwrap(), dev.alloc(f2 * d).unwrap());
            let (gu, h) = (dev.alloc(n * f2).unwrap(), dev.alloc(n * f2 / 2).unwrap());
            let applied = dev
                .gemm_swiglu(n, f2, d, Gm::new(a.ptr, d, true), Gm::new(b.ptr, d, true), Gm::new(gu.ptr, f2, true), h.ptr, f2 / 2)
                .expect("gemm_swiglu");
            assert!(applied, "gemm_swiglu declined the (256, 128, 192, 128) forward in bf16 mode");
        }
        for (si, s) in shapes.iter().enumerate() {
            for (mi, &(mname, rg, twice)) in modes.iter().enumerate() {
                let e = run_case(dev, s, rg, twice, 9000 + (10 * si + mi) as u64).expect("ffn case");
                let fmt = |v: Option<f64>| v.map_or("   -   ".to_string(), |v| format!("{v:.2e}"));
                let ok = e.iter().flatten().all(|&v| v <= tol);
                println!(
                    "ffn n{:<4} d{:<4} F{:<4} o{:<4} {:<20} {pname}: y {} dx {} dwgu {} dwdn {} (tol {tol:.1e}) {}",
                    s.n, s.d, s.f, s.o, mname, fmt(e[0]), fmt(e[1]), fmt(e[2]), fmt(e[3]),
                    if ok { "ok" } else { "FAIL" }
                );
                runs += 1;
                if !ok {
                    fails.push(format!("n{} d{} F{} o{} {mname} [{pname}] {e:?}", s.n, s.d, s.f, s.o));
                }
            }
        }
    }
    dev.set_gemm_bf16(false);
    println!("ran {runs} ffn case x precision runs");
    assert!(fails.is_empty(), "{} ffn case(s) out of tolerance:\n{}", fails.len(), fails.join("\n"));
}
