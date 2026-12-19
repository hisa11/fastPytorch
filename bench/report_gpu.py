"""Tables for the GPU backend (Iteration 2).

Inputs:
  results/gpu_robust.jsonl   PyTorch GPU (eager, compile-ro = CUDA graphs) and fpt,
                             interleaved rounds; each side reported as its best median
  results/fpt_gpu.jsonl      fpt ablations
  results/gpu_roofline.jsonl GPU ceilings
  results/baseline.jsonl     PyTorch GPU memory (eager, compile)

Roofline floor of one forward (+ the unavoidable host round trip):
  T_floor = max(FLOPs / P_peak, weight_bytes / B) + t_roundtrip
  P_peak  = FP16 tensor-core peak (fp32 accumulate) or FP32 SIMT peak, measured
  B       = L2 read bandwidth if the weights fit in L2 (32 MiB), else DRAM
  t_roundtrip = launch + synchronise of a 1-node CUDA graph, measured
  S_max   = T_PyTorch_best / T_floor
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import flops  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONFIGS = ["mlp_tiny", "mlp_small", "blk_tiny", "blk_small", "blk_med", "blk_large"]
NAN = float("nan")


def load(name):
    p = os.path.join(ROOT, "results", name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def best(rows):
    return min((r["median_us"] for r in rows), default=NAN)


def main():
    robust = load("gpu_robust.jsonl")
    abl = load("fpt_gpu.jsonl")
    roof = load("gpu_roofline.jsonl")
    base = load("baseline.jsonl")
    lat = next((r for r in roof if r["what"] == "latency"), {})
    comp = next((r for r in roof if r["what"] == "compute"), {})
    bw = {r["mib"]: r["gb_s"] for r in roof if r["what"] == "read_bw"}

    print("## GPU ceilings")
    print(json.dumps(lat))
    print(json.dumps(comp))
    print("read bandwidth GB/s by working set (MiB):", bw)
    print()

    print("## GPU latency (median us, best of interleaved rounds)")
    print(f"{'config':10} {'dtype':5} {'pt eager':>9} {'pt graph':>9} {'pt best':>9} {'fpt':>8} {'fpt dev':>8} {'mega':>5} {'speedup':>8} {'S_max':>7} {'S/Smax':>7}")
    for c in CONFIGS:
        for d in ["fp16", "fp32"]:
            pt = [r for r in robust if r.get("config") == c and r.get("dtype") == d and r.get("device") == "cuda" and "engine" not in r]
            fp = [r for r in robust if r.get("config") == c and r.get("dtype") == d and r.get("engine") == "fpt"]
            if not fp:
                continue
            e = best([r for r in pt if r["mode"] == "eager"])
            g = best([r for r in pt if r["mode"] == "compile-ro"])
            ptb = min(e, g)
            f = min(fp, key=lambda r: r["median_us"])
            # roofline floor
            peak = comp.get("fp16_tc_fp32acc_tflops" if d == "fp16" else "fp32_simt_tflops", NAN) * 1e12
            wbytes = f["weight_bytes"]
            bwv = bw.get(16, NAN) if wbytes <= 24 << 20 else bw.get(512, NAN)
            t_floor = max(flops(c) / peak, wbytes / (bwv * 1e9)) * 1e6 + lat.get("graph1_sync_us", NAN)
            smax = ptb / t_floor
            s = ptb / f["median_us"]
            print(f"{c:10} {d:5} {e:9.1f} {g:9.1f} {ptb:9.1f} {f['median_us']:8.2f} {f['device_us']:8.2f} {str(f['mega'])[0]:>5} {s:7.1f}x {smax:6.1f}x {s / smax:6.0%}")
    print()

    print("## fpt GPU ablation (median us)")
    tags = [
        ("eager-like", lambda r: r["mode"] == "unfused" and not r["graph"] and r["strategy"] == "NoReuse"),
        ("unfused+graph", lambda r: r["mode"] == "unfused" and r["graph"]),
        ("fused stream", lambda r: r["mode"] == "fused" and not r["graph"] and not r["mega"]),
        ("fused graph", lambda r: r["mode"] == "fused" and r["graph"] and not r["mega"] and r["l2_persist"]),
        ("graph no-L2", lambda r: r["mode"] == "fused" and r["graph"] and not r["l2_persist"]),
        ("mega", lambda r: r["mode"] == "fused" and r["graph"] and r["mega"]),
    ]
    print(f"{'config':10} {'dtype':5} " + " ".join(f"{t:>14}" for t, _ in tags))
    for c in CONFIGS:
        for d in ["fp16", "fp32"]:
            rows = [r for r in abl if r["config"] == c and r["dtype"] == d]
            if not rows:
                continue
            vals = [best([r for r in rows if f(r)]) for _, f in tags]
            print(f"{c:10} {d:5} " + " ".join(f"{v:14.2f}" for v in vals))
    print()

    print("## GPU memory (KiB): activations incl. input/output; total = + weights")
    print(f"{'config':10} {'dtype':5} {'pt eager':>9} {'pt compile':>10} {'fpt act':>9} {'act/eager':>9} {'pt total':>9} {'fpt total':>9} {'tot/eager':>9}")
    mem = {(r["config"], r["mode"], r["dtype"]): r for r in base if r.get("device") == "cuda" and "peak_extra_bytes" in r}
    for c in CONFIGS:
        for d in ["fp16", "fp32"]:
            fp = [r for r in robust if r.get("config") == c and r.get("dtype") == d and r.get("engine") == "fpt"]
            if not fp:
                continue
            f = fp[0]
            m = mem.get((c, "eager", d))
            mc = mem.get((c, "compile", d))
            pe = (m["peak_extra_bytes"] + m["input_bytes"]) / 1024 if m else NAN
            pc = (mc["peak_extra_bytes"] + mc["input_bytes"]) / 1024 if mc else NAN
            pt_tot = pe + (m["param_bytes"] / 1024 if m else NAN)
            fa, ft = f["act_bytes"] / 1024, f["device_bytes"] / 1024
            print(f"{c:10} {d:5} {pe:9.1f} {pc:10.1f} {fa:9.1f} {fa / pe:8.0%} {pt_tot:9.1f} {ft:9.1f} {ft / pt_tot:8.0%}")


if __name__ == "__main__":
    main()
