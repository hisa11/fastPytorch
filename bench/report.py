"""Merge results/baseline.jsonl (PyTorch) and results/fpt.jsonl (fpt) into tables.

Speedup  = PyTorch median latency / fpt median latency (same device class: CPU).
Memory   = activation bytes incl. input & output:
           PyTorch: peak live allocator bytes during forward + input bytes
           fpt:     planned activation arena (inputs, outputs, scratch included)
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load(name):
    p = os.path.join(ROOT, "results", name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    base = load("baseline.jsonl")
    fpt = load("fpt.jsonl")
    pt_lat = {(r["config"], r["device"], r["mode"], r["dtype"]): r for r in base if "median_us" in r}
    pt_mem = {(r["config"], r["device"], r["mode"], r["dtype"]): r for r in base if "peak_extra_bytes" in r}
    best = {}
    for r in fpt:
        if r["mode"] == "fused" and r["strategy"] == "Greedy" and r["inplace"]:
            if r["config"] not in best or r["median_us"] < best[r["config"]]["median_us"]:
                best[r["config"]] = r
    print("## CPU latency (median, us) -- fpt fused vs PyTorch fp32")
    print(f"{'config':10} {'pt eager':>10} {'pt compile':>11} {'fpt':>9} {'thr':>3} {'vs eager':>9} {'vs compile':>11} {'fpt GFLOPS':>11}")
    for c, r in best.items():
        e = pt_lat.get((c, "cpu", "eager", "fp32"), {}).get("median_us", float("nan"))
        k = pt_lat.get((c, "cpu", "compile", "fp32"), {}).get("median_us", float("nan"))
        print(f"{c:10} {e:10.1f} {k:11.1f} {r['median_us']:9.2f} {r['threads']:3} {e / r['median_us']:8.1f}x {k / r['median_us']:10.1f}x {r['gflops']:11.1f}")
    print()
    print("## Ablation (8 threads, median us)")
    for c in best:
        rows = [r for r in fpt if r["config"] == c and r["threads"] == 8]
        desc = []
        for r in rows:
            tag = f"{r['mode']}/{r['strategy']}/{'inpl' if r['inplace'] else 'noinpl'}"
            desc.append(f"{tag}={r['median_us']:.1f}")
        print(f"{c:10} " + "  ".join(desc))
    print()
    print("## Activation memory (KiB) -- incl. input and output")
    print(f"{'config':10} {'pt eager':>10} {'pt compile':>11} {'fpt':>9} {'fpt/eager':>10} {'fpt/compile':>12}")
    for c, r in best.items():
        def pt(mode):
            m = pt_mem.get((c, "cpu", mode, "fp32"))
            return (m["peak_extra_bytes"] + m["input_bytes"]) / 1024 if m else float("nan")

        e, k, f = pt("eager"), pt("compile"), r["act_bytes"] / 1024
        print(f"{c:10} {e:10.1f} {k:11.1f} {f:9.1f} {f / e:9.0%} {f / k:11.0%}")


if __name__ == "__main__":
    main()
