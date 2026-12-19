"""Iteration-0 baseline: measure PyTorch latency, peak memory and overhead breakdown.

usage:
  python bench/torch_baseline.py --device cpu  --config blk_small --mode eager
  python bench/torch_baseline.py --device cuda --config blk_small --mode compile-ro
  python bench/torch_baseline.py ... --memory      (peak tensor memory, see notes)
  python bench/torch_baseline.py ... --profile     (op / kernel counts + busy time)

Memory measurement (CPU): one forward is run under the memory profiler and its
allocator timeline (CREATE/DESTROY of every storage) is replayed; the peak of the
running sum is the peak live activation bytes (params and input excluded, output
included).  GPU memory uses torch.cuda.max_memory_allocated (caching-allocator
accounting, 512 B block rounding) in a fresh child process.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F  # noqa: F401  (used by models)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CONFIGS, build, flops, param_bytes  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def make(args):
    torch.manual_seed(0)
    model, x_shape = build(args.config)
    dt = DTYPES[args.dtype]
    model = model.to(device=args.device, dtype=dt).eval()
    x = torch.randn(*x_shape, device=args.device, dtype=dt)
    if args.mode == "eager":
        fn = model
    elif args.mode == "compile":
        fn = torch.compile(model)
    elif args.mode == "compile-ro":  # CUDA graphs via inductor
        fn = torch.compile(model, mode="reduce-overhead")
    elif args.mode == "compile-max":
        fn = torch.compile(model, mode="max-autotune")
    else:
        raise SystemExit(f"unknown mode {args.mode}")
    return model, fn, x


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def bench_latency(args):
    model, fn, x = make(args)
    with torch.inference_mode():
        t_c0 = time.perf_counter()
        for _ in range(3):
            fn(x)
        sync(args.device)
        compile_s = time.perf_counter() - t_c0
        for _ in range(args.warmup):
            fn(x)
        sync(args.device)
        # latency mode: one forward + full sync per sample
        lat = []
        for _ in range(args.iters):
            t0 = time.perf_counter_ns()
            fn(x)
            sync(args.device)
            lat.append(time.perf_counter_ns() - t0)
        # throughput mode: back-to-back submits, one sync
        n = args.iters
        t0 = time.perf_counter_ns()
        for _ in range(n):
            fn(x)
        sync(args.device)
        thr = (time.perf_counter_ns() - t0) / n
    lat.sort()
    med = statistics.median(lat)
    fl = flops(args.config)
    return dict(
        config=args.config,
        device=args.device,
        mode=args.mode,
        dtype=args.dtype,
        threads=torch.get_num_threads(),
        median_us=med / 1e3,
        p10_us=lat[len(lat) // 10] / 1e3,
        p90_us=lat[9 * len(lat) // 10] / 1e3,
        throughput_us=thr / 1e3,
        gflops=fl / med,
        flops=fl,
        param_bytes=param_bytes(model),
        warmup_compile_s=compile_s,
        torch=torch.__version__,
    )


def bench_memory_child(args):
    model, fn, x = make(args)
    with torch.inference_mode():
        if args.device == "cuda":
            sync(args.device)
            base = torch.cuda.memory_allocated()  # params + input
            base_res = torch.cuda.memory_reserved()
            for _ in range(3):
                fn(x)
            sync(args.device)
            # memory that stays allocated between calls (e.g. CUDA-graph pools)
            resident = torch.cuda.memory_allocated() - base
            torch.cuda.reset_peak_memory_stats()
            y = fn(x)
            sync(args.device)
            peak = torch.cuda.max_memory_allocated() - base
            out_bytes = y.numel() * y.element_size()
            res = dict(
                peak_extra_bytes=max(peak, resident),
                resident_bytes=resident,
                reserved_delta=torch.cuda.memory_reserved() - base_res,
            )
        else:
            for _ in range(3):
                fn(x)
            # Replay the allocator timeline (CREATE/DESTROY of every storage) recorded
            # by the memory profiler: peak of the running sum = peak live bytes of
            # one forward, excluding pre-existing tensors (params, input).
            from torch.profiler import ProfilerActivity, profile
            from torch.profiler._memory_profiler import Action

            with profile(
                activities=[ProfilerActivity.CPU],
                profile_memory=True,
                record_shapes=True,
                with_stack=True,
            ) as prof:
                y = fn(x)
            cur = peak = n_alloc = 0
            for _t, action, (key, _v), size in prof._memory_profile().timeline:
                if key.device.type != "cpu":
                    continue
                if action == Action.CREATE:
                    cur += size
                    n_alloc += 1
                elif action == Action.DESTROY:
                    cur -= size
                peak = max(peak, cur)
            out_bytes = y.numel() * y.element_size()
            res = dict(peak_extra_bytes=peak, alloc_events=n_alloc)
    res.update(
        config=args.config,
        device=args.device,
        mode=args.mode,
        dtype=args.dtype,
        param_bytes=param_bytes(model),
        input_bytes=x.numel() * x.element_size(),
        output_bytes=out_bytes,
    )
    return res


def bench_memory(args):
    env = dict(os.environ)
    cmd = [sys.executable, os.path.abspath(__file__), "--memory-child"] + [
        a for a in sys.argv[1:] if a != "--memory"
    ]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(out.stderr)
    return json.loads(out.stdout.strip().splitlines()[-1])


def bench_profile(args):
    from torch.profiler import ProfilerActivity, profile

    model, fn, x = make(args)
    acts = [ProfilerActivity.CPU]
    if args.device == "cuda":
        acts.append(ProfilerActivity.CUDA)
    n = 20
    with torch.inference_mode():
        for _ in range(args.warmup):
            fn(x)
        sync(args.device)
        with profile(activities=acts) as prof:
            t0 = time.perf_counter_ns()
            for _ in range(n):
                fn(x)
            sync(args.device)
            wall = (time.perf_counter_ns() - t0) / n
    evs = prof.events()
    top_ops = [e for e in evs if e.device_type.name == "CPU" and e.cpu_parent is None]
    aten_top = [e for e in top_ops if e.name.startswith("aten::")]
    launches = [e for e in evs if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx", "cudaGraphLaunch")]
    kernels = [e for e in evs if e.device_type.name == "CUDA"]
    kern_time = sum(e.device_time for e in kernels) / n  # us
    # CPU compute time: self time of leaf compute ops (exclude framework bookkeeping)
    leaf_names = {}
    for e in evs:
        if e.device_type.name == "CPU":
            leaf_names.setdefault(e.name, [0, 0.0])
            leaf_names[e.name][0] += 1
            leaf_names[e.name][1] += e.self_cpu_time_total
    top = sorted(leaf_names.items(), key=lambda kv: -kv[1][1])[:12]
    return dict(
        config=args.config,
        device=args.device,
        mode=args.mode,
        dtype=args.dtype,
        wall_us=wall / 1e3,
        top_level_aten_ops=len(aten_top) / n,
        kernel_launches=len(launches) / n,
        gpu_kernels=len(kernels) / n,
        gpu_busy_us=kern_time,
        top_self_cpu=[(k, v[0] / n, v[1] / n) for k, v in top],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config", default="blk_small", choices=list(CONFIGS))
    ap.add_argument("--mode", default="eager")
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--memory-child", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json", default=None, help="append result as a JSON line")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.memory_child:
        print(json.dumps(bench_memory_child(args)))
        return
    if args.memory:
        res = bench_memory(args)
    elif args.profile:
        res = bench_profile(args)
    else:
        res = bench_latency(args)
    line = json.dumps(res)
    print(line)
    if args.json:
        with open(args.json, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
