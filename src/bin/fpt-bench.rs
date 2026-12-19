//! Latency / memory benchmark of the fpt engine on one workload.
//!
//!   fpt-bench --config blk_small [--threads N] [--iters N] [--unfused] [--no-reuse]
//!             [--no-inplace] [--no-pin] [--check] [--json results/fpt.jsonl]
//!   fpt-bench --device gpu --precision fp16|fp32 [--unfused] [--no-graph] [--no-l2]
//!             [--mega on|off|auto] [--describe] ...
//!
//! Latency = one forward + full synchronisation (wall clock), like the PyTorch
//! baseline (`fn(x); torch.cuda.synchronize()`), input already resident.
//! A counting global allocator proves the hot loop performs zero heap allocations.
use fpt::exec::{Engine, Options};
use fpt::gpu::engine::{GpuEngine, GpuOptions, Mega, Precision};
use fpt::planner::Strategy;
use fpt::{builder, configs, reference, rng::Rng};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static GA: Counting = Counting;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}

/// Timing loop shared by both devices: returns (sorted latencies ns, throughput ns/iter, iters, allocs).
fn measure(args: &[String], run: &dyn Fn(), submit_n: &dyn Fn(usize)) -> (Vec<f64>, f64, usize, usize) {
    let t0 = Instant::now();
    let mut warm = 0;
    while warm < 20 || t0.elapsed().as_secs_f64() < 0.3 {
        run();
        warm += 1;
    }
    let per = t0.elapsed().as_secs_f64() / warm as f64;
    let iters: usize = arg(args, "--iters").unwrap_or(((1.5 / per) as usize).clamp(20, 200_000));
    let mut lat = Vec::with_capacity(iters);
    let a0 = ALLOCS.load(Relaxed);
    for _ in 0..iters {
        let t = Instant::now();
        run();
        lat.push(t.elapsed().as_nanos() as f64);
    }
    let t = Instant::now();
    submit_n(iters);
    let thr = t.elapsed().as_nanos() as f64 / iters as f64;
    let allocs = ALLOCS.load(Relaxed) - a0;
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (lat, thr, iters, allocs)
}

fn emit(args: &[String], json: String) {
    println!("{json}");
    if let Some(path) = arg::<String>(args, "--json") {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        writeln!(f, "{json}").unwrap();
    }
}

fn jnum(v: f32) -> String {
    if v.is_nan() { "null".into() } else { format!("{v:.3}") }
}

fn errs(abs_err: f32, rel_err: f32) -> (String, String) {
    let f = |v: f32| if v.is_nan() { "null".to_string() } else { format!("{v:e}") };
    (f(abs_err), f(rel_err))
}

fn main_gpu(args: &[String], name: &str, model: &configs::Model) {
    let flag = |n: &str| args.iter().any(|a| a == n);
    let prec = match arg::<String>(args, "--precision").as_deref() {
        Some("fp32") => Precision::F32,
        Some("fp16") | None => Precision::F16,
        Some(p) => panic!("unknown precision {p}"),
    };
    let o = GpuOptions {
        precision: prec,
        fuse: !flag("--unfused"),
        strategy: if flag("--no-reuse") { Strategy::NoReuse } else { Strategy::Greedy },
        inplace: !flag("--no-inplace"),
        graph: !flag("--no-graph"),
        l2_persist: !flag("--no-l2"),
        mega: match arg::<String>(args, "--mega").as_deref() {
            Some("on") => Mega::On,
            Some("off") => Mega::Off,
            Some("auto") | None => Mega::Auto,
            Some(m) => panic!("unknown --mega {m}"),
        },
    };
    let g = builder::build(model, 42);
    let e = GpuEngine::compile(&g, &o).unwrap_or_else(|err| panic!("{err}"));
    let n_in = g.numel(g.inputs[0]);
    let x = Rng::new(7).vec(n_in, 1.0);
    e.set_input(0, &x).unwrap();
    if flag("--describe") {
        eprint!("{}", e.describe());
        let per = e.profile_kernels(50);
        let flops: Vec<u64> = e.kernel_flops.clone();
        for (i, (t, f)) in per.iter().zip(&flops).enumerate() {
            eprintln!("  k{i:<2} {:>9.2} us  {:>8.0} GFLOPS  {}", t, *f as f64 / (*t as f64 * 1e3), e.kernel_names[i]);
        }
        eprintln!("  sum {:>8.2} us   graph replay (device) {:.2} us", per.iter().sum::<f32>(), e.device_time_us(50));
    }
    let (mut abs_err, mut rel_err) = (f32::NAN, f32::NAN);
    if flag("--check") {
        e.run();
        let y = e.output(0).unwrap();
        let r = reference::run(&g, std::slice::from_ref(&x));
        (abs_err, rel_err) = reference::compare(&y, &r[0]);
    }
    let (lat, thr, iters, allocs) = measure(
        args,
        &|| e.run(),
        &|n| {
            for _ in 0..n {
                e.submit();
            }
            e.sync().unwrap();
        },
    );
    let dev_us = e.device_time_us(200.min(iters).max(20));
    let med = lat[lat.len() / 2];
    let flops = configs::flops(model);
    let st = &e.stats;
    let es = if prec == Precision::F16 { 2 } else { 4 };
    let (ae, re) = errs(abs_err, rel_err);
    let json = format!(
        concat!(
            "{{\"engine\":\"fpt\",\"device\":\"cuda\",\"config\":\"{}\",\"mode\":\"{}\",\"dtype\":\"{}\",\"graph\":{},\"l2_persist\":{},\"mega\":{},\"graph_dev_us\":{},\"mega_dev_us\":{},",
            "\"strategy\":\"{:?}\",\"inplace\":{},\"iters\":{},\"median_us\":{:.3},\"p10_us\":{:.3},\"p90_us\":{:.3},\"throughput_us\":{:.3},",
            "\"device_us\":{:.3},\"gflops\":{:.2},\"flops\":{},\"kernels\":{},\"act_bytes\":{},\"act_lower_bound\":{},\"act_no_reuse\":{},",
            "\"inplace_merges\":{},\"weight_bytes\":{},\"device_bytes\":{},\"l2_window_bytes\":{},\"input_bytes\":{},\"output_bytes\":{},",
            "\"allocs_in_hot_loop\":{},\"nvrtc_ms\":{:.1},\"max_regs\":{},\"max_local_bytes\":{},\"abs_err\":{},\"rel_err\":{}}}"
        ),
        name,
        if o.fuse { "fused" } else { "unfused" },
        if prec == Precision::F16 { "fp16" } else { "fp32" },
        o.graph,
        o.l2_persist,
        e.mega.is_some(),
        jnum(e.mode_times_us.0),
        jnum(e.mode_times_us.1),
        o.strategy,
        o.inplace,
        iters,
        med / 1e3,
        lat[lat.len() / 10] / 1e3,
        lat[lat.len() * 9 / 10] / 1e3,
        thr / 1e3,
        dev_us,
        flops as f64 / med,
        flops,
        st.kernels,
        st.act_bytes,
        st.act_lower_bound,
        st.act_no_reuse,
        st.inplace_merges,
        st.weight_bytes,
        st.device_bytes,
        st.l2_window_bytes,
        n_in * es,
        g.numel(g.outputs[0]) * es,
        allocs,
        st.nvrtc_ms,
        st.regs.iter().max().unwrap(),
        st.spill_bytes.iter().max().unwrap(),
        ae,
        re,
    );
    emit(args, json);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |n: &str| args.iter().any(|a| a == n);
    let name: String = arg(&args, "--config").unwrap_or_else(|| "blk_small".into());
    let model = configs::get(&name).unwrap_or_else(|| panic!("unknown config {name}; known: {:?}", configs::ALL));
    if arg::<String>(&args, "--device").as_deref() == Some("gpu") {
        return main_gpu(&args, &name, &model);
    }
    let opts = Options {
        threads: arg(&args, "--threads").unwrap_or(0),
        fuse: !flag("--unfused"),
        strategy: if flag("--no-reuse") { Strategy::NoReuse } else { Strategy::Greedy },
        inplace: !flag("--no-inplace"),
        pin: !flag("--no-pin"),
    };
    let g = builder::build(&model, 42);
    let mut e = Engine::compile(&g, &opts);
    let n_in = g.numel(g.inputs[0]);
    let x = Rng::new(7).vec(n_in, 1.0);
    e.input_mut(0).copy_from_slice(&x);

    let (mut abs_err, mut rel_err) = (f32::NAN, f32::NAN);
    if flag("--check") {
        e.run();
        let y = e.output(0);
        let r = reference::run(&g, std::slice::from_ref(&x));
        (abs_err, rel_err) = reference::compare(&y, &r[0]);
    }

    let (lat, thr, iters, allocs) = measure(&args, &|| e.run(), &|n| {
        for _ in 0..n {
            e.run();
        }
    });
    let med = lat[lat.len() / 2];
    let flops = configs::flops(&model);
    let st = &e.stats;
    let n_out = g.numel(g.outputs[0]);
    let json = format!(
        concat!(
            "{{\"engine\":\"fpt\",\"config\":\"{}\",\"mode\":\"{}\",\"strategy\":\"{:?}\",\"inplace\":{},\"threads\":{},",
            "\"iters\":{},\"median_us\":{:.3},\"p10_us\":{:.3},\"p90_us\":{:.3},\"throughput_us\":{:.3},\"gflops\":{:.2},",
            "\"flops\":{},\"kernels\":{},\"act_bytes\":{},\"act_lower_bound\":{},\"act_no_reuse\":{},\"inplace_merges\":{},",
            "\"weight_bytes\":{},\"input_bytes\":{},\"output_bytes\":{},\"allocs_in_hot_loop\":{},\"abs_err\":{},\"rel_err\":{}}}"
        ),
        name,
        if opts.fuse { "fused" } else { "unfused" },
        opts.strategy,
        opts.inplace,
        st.threads,
        iters,
        med / 1e3,
        lat[lat.len() / 10] / 1e3,
        lat[lat.len() * 9 / 10] / 1e3,
        thr / 1e3,
        flops as f64 / med,
        flops,
        st.kernels,
        st.act_bytes,
        st.act_lower_bound,
        st.act_no_reuse,
        st.inplace_merges,
        st.weight_bytes,
        n_in * 4,
        n_out * 4,
        allocs,
        errs(abs_err, rel_err).0,
        errs(abs_err, rel_err).1,
    );
    emit(&args, json);
}
