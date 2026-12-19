//! Engine output == f64 reference interpreter, for every lowering / planning /
//! threading combination.  (blk_large is skipped: the f64 oracle is slow.)
use fpt::exec::{Engine, Options};
use fpt::planner::Strategy;
use fpt::{builder, configs, reference, rng::Rng};

fn check(name: &str, opts: &Options) {
    let model = configs::get(name).unwrap();
    let g = builder::build(&model, 42);
    let x = Rng::new(7).vec(g.numel(g.inputs[0]), 1.0);
    let mut e = Engine::compile(&g, opts);
    e.input_mut(0).copy_from_slice(&x);
    let want = reference::run(&g, std::slice::from_ref(&x)).remove(0);
    // run twice: the plan must be re-runnable (input preserved, no stale state)
    for pass in 0..2 {
        e.run();
        let got = e.output(0);
        let (abs, rel) = reference::compare(&got, &want);
        assert!(rel < 2e-4, "{name} {opts:?} pass {pass}: abs {abs:e} rel {rel:e}");
    }
}

const CONFIGS: &[&str] = &["mlp_tiny", "mlp_small", "blk_tiny", "blk_small", "blk_med"];

#[test]
fn fused_greedy_inplace() {
    for &c in CONFIGS {
        for threads in [1, 3, 8] {
            check(c, &Options { threads, pin: false, ..Default::default() });
        }
    }
}

#[test]
fn unfused_and_planner_variants() {
    for &c in CONFIGS {
        for (fuse, strategy, inplace) in [
            (false, Strategy::Greedy, true),
            (false, Strategy::NoReuse, false),
            (true, Strategy::NoReuse, false),
            (true, Strategy::Greedy, false),
        ] {
            check(c, &Options { threads: 4, fuse, strategy, inplace, pin: false });
        }
    }
}

#[test]
fn fusion_collapses_block_to_five_kernels() {
    let g = builder::build(&configs::get("blk_small").unwrap(), 1);
    let k = fpt::fusion::fuse(&g);
    let names: Vec<String> = k.iter().map(|k| k.name()).collect();
    assert_eq!(g.op.len(), 19);
    assert_eq!(k.len(), 5, "{names:?}");
    assert!(names[0].starts_with("ln+gemm+bias "));
    assert!(names[1].starts_with("flash_attn"));
    assert!(names[2].starts_with("gemm+bias+res"));
    assert!(names[3].starts_with("ln+gemm+bias+gelu"));
    assert!(names[4].starts_with("gemm+bias+res"));
}

#[test]
fn planner_reaches_lower_bound_and_reuses() {
    for &c in configs::ALL {
        let g = builder::build(&configs::get(c).unwrap(), 1);
        let e = Engine::compile(&g, &Options { threads: 8, pin: false, ..Default::default() });
        let s = &e.stats;
        assert!(s.act_bytes >= s.act_lower_bound);
        assert!(s.act_bytes <= s.act_no_reuse);
        // greedy-by-size reaches the max-live bound on these chain-like graphs
        assert_eq!(s.act_bytes, s.act_lower_bound, "{c}");
    }
}

/// The GEMM micro-kernels on shapes the model configs never produce: K not a
/// multiple of 16 (packed-panel tail), M not a multiple of MR / MRD, ragged N.
#[test]
fn gemm_odd_shapes_match_naive() {
    use fpt::cpu::gemm::{self, Gemm};
    let mut rng = fpt::rng::Rng::new(77);
    for &(m, n, k) in &[(1, 5, 3), (13, 40, 37), (25, 70, 64), (9, 33, 17), (30, 64, 100)] {
        for ln in [false, true] {
            for (gelu, res) in [(false, false), (true, true)] {
                let a = rng.vec(m * k, 1.0);
                let w = rng.vec(n * k, 0.5);
                let bias = rng.vec(n, 0.1);
                let gamma: Vec<f32> = rng.vec(k, 0.1).iter().map(|g| 1.0 + g).collect();
                let beta = rng.vec(k, 0.1);
                let r = rng.vec(m * n, 1.0);
                let mut bp = vec![0f32; gemm::packed_len(n, k) + 16];
                let off = bp.as_ptr().align_offset(64);
                gemm::pack_b(&w, n, k, &mut bp[off..]);
                let mut c = vec![0f32; m * n];
                let mut scratch = vec![0f32; gemm::packed_a_len(k)];
                let (mc, n_mt, n_nc) = gemm::partition(m, n, 3);
                let gm = Gemm {
                    m,
                    n,
                    k,
                    a: a.as_ptr(),
                    lda: k,
                    bp: bp[off..].as_ptr(),
                    bias: bias.as_ptr(),
                    gelu,
                    res: if res { r.as_ptr() } else { std::ptr::null() },
                    ldr: n,
                    c: c.as_mut_ptr(),
                    ldc: n,
                    ln_gamma: if ln { gamma.as_ptr() } else { std::ptr::null() },
                    ln_beta: if ln { beta.as_ptr() } else { std::ptr::null() },
                    ln_eps: 1e-5,
                    mc,
                    n_mt,
                    n_nc,
                    scratch: scratch.as_mut_ptr(),
                    scratch_stride: 0,
                };
                for t in 0..gm.ntasks() {
                    unsafe { gm.run_task(t, 0) };
                }
                let mut max_err = 0f64;
                for i in 0..m {
                    let row: Vec<f64> = if ln {
                        let x = &a[i * k..(i + 1) * k];
                        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / k as f64;
                        let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / k as f64;
                        let rs = 1.0 / (var + 1e-5).sqrt();
                        (0..k).map(|j| (x[j] as f64 - mean) * rs * gamma[j] as f64 + beta[j] as f64).collect()
                    } else {
                        a[i * k..(i + 1) * k].iter().map(|&v| v as f64).collect()
                    };
                    for j in 0..n {
                        let mut v = bias[j] as f64 + (0..k).map(|q| row[q] * w[j * k + q] as f64).sum::<f64>();
                        if gelu {
                            v = fpt::cpu::simd::gelu_ref(v);
                        }
                        if res {
                            v += r[i * n + j] as f64;
                        }
                        max_err = max_err.max((v - c[i * n + j] as f64).abs() / (1.0 + v.abs()));
                    }
                }
                assert!(max_err < 1e-4, "m{m} n{n} k{k} ln={ln} gelu={gelu}: err {max_err}");
            }
        }
    }
}
