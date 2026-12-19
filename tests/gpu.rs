//! GPU backend vs the f64 reference interpreter (skipped when no CUDA device).
use fpt::gpu::engine::{GpuEngine, GpuOptions, Mega, Precision, f16_to_f32, f32_to_f16};
use fpt::planner::Strategy;
use fpt::{builder, configs, reference, rng::Rng};

fn have_gpu() -> bool {
    match fpt::gpu::cuda::gpu() {
        Ok(_) => true,
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            false
        }
    }
}

#[test]
fn half_conversion_roundtrips() {
    for &v in &[0.0f32, -0.0, 1.0, -2.5, 65504.0, 6.1035156e-5, 5.9604645e-8, 1e-9, 70000.0, 0.333333] {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        let tol = (v.abs() * 1e-3).max(6e-8);
        if v.abs() < 65520.0 {
            assert!((back - v).abs() <= tol, "{v} -> {h:#x} -> {back}");
        } else {
            assert!(back.is_infinite());
        }
    }
    // round-to-nearest-even on a tie: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
    assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
    assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
}

#[test]
fn gpu_matches_reference() {
    if !have_gpu() {
        return;
    }
    for name in ["mlp_tiny", "mlp_small", "blk_tiny", "blk_small", "blk_med"] {
        let model = configs::get(name).unwrap();
        let g = builder::build(&model, 11);
        let x = Rng::new(5).vec(g.numel(g.inputs[0]), 1.0);
        let r = reference::run(&g, std::slice::from_ref(&x));
        for prec in [Precision::F32, Precision::F16] {
            for (fuse, strategy, inplace, graph, mega) in [
                (true, Strategy::Greedy, true, true, Mega::Off),
                (true, Strategy::Greedy, true, true, Mega::On),
                (true, Strategy::Greedy, true, false, Mega::On),
                (false, Strategy::Greedy, true, true, Mega::Auto),
                (false, Strategy::NoReuse, false, false, Mega::Off),
            ] {
                let o = GpuOptions { precision: prec, fuse, strategy, inplace, graph, l2_persist: true, mega };
                let e = GpuEngine::compile(&g, &o).unwrap_or_else(|err| panic!("{name} {o:?}: {err}"));
                e.set_input(0, &x).unwrap();
                e.run();
                e.run(); // re-running must be idempotent (in-place buffers)
                let y = e.output(0).unwrap();
                let (abs, rel) = reference::compare(&y, &r[0]);
                let tol = if prec == Precision::F32 { 2e-4 } else { 2e-2 };
                eprintln!(
                    "{name:<10} {prec:?} fuse={fuse} {strategy:?} inplace={inplace} graph={graph} mega={:?}: abs {abs:.2e} rel {rel:.2e}",
                    e.mega
                );
                if mega == Mega::On {
                    assert!(e.mega.is_some(), "{name}: megakernel requested but not used");
                }
                assert!(rel < tol, "{name} {o:?}: rel err {rel}");
            }
        }
    }
}

/// LayerNorm is folded into the GEMM (x W'^T - mean * csum); a large common offset
/// in the activations must not cause cancellation beyond the storage precision.
#[test]
fn folded_layernorm_is_robust_to_large_mean() {
    if !have_gpu() {
        return;
    }
    let g = builder::build(&configs::get("blk_small").unwrap(), 4);
    let x: Vec<f32> = Rng::new(9).vec(g.numel(g.inputs[0]), 1.0).iter().map(|v| v + 30.0).collect();
    let r = reference::run(&g, std::slice::from_ref(&x));
    for (prec, tol) in [(Precision::F32, 2e-4), (Precision::F16, 5e-2)] {
        let e = GpuEngine::compile(&g, &GpuOptions { precision: prec, ..Default::default() }).unwrap();
        e.set_input(0, &x).unwrap();
        e.run();
        let (abs, rel) = reference::compare(&e.output(0).unwrap(), &r[0]);
        eprintln!("offset +30 {prec:?}: abs {abs:.2e} rel {rel:.2e}");
        assert!(rel < tol, "{prec:?}: rel err {rel}");
    }
}
