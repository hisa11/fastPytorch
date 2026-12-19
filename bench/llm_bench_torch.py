"""Time-boxed LLM benchmark, PyTorch side (same protocol as `fpt-llm bench`).

  python bench/llm_bench_torch.py <gguf> <int4|naive> <requests> [minutes] [out.jsonl]

Requests are processed in order (cycling) until the time is up; generation always
produces max_new tokens (no early stop) so every system does the same work.  The
request in flight at the deadline is cut off and its tokens so far are counted.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_torch import TorchLlama  # noqa: E402


def main():
    path, mode, req_path = sys.argv[1], sys.argv[2], sys.argv[3]
    minutes = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
    out_path = sys.argv[5] if len(sys.argv) > 5 else None
    reqs = []
    for line in open(req_path):
        v = [int(x) for x in line.split()]
        if v:
            reqs.append((v[0], v[1:]))
    max_ctx = max(len(p) + n for n, p in reqs) + 64
    m = TorchLlama(path, mode, max_ctx=max_ctx)
    print(f"torch-{mode}: loaded in {m.load_s:.1f} s, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB", file=sys.stderr)
    # warm-up (kernel selection, allocator) outside the measured window
    m.generate(reqs[0][1][:64], 4)
    t0 = time.time()
    deadline = t0 + minutes * 60
    recs = []
    i = 0
    while time.time() < deadline:
        n, prompt = reqs[i % len(reqs)]
        out, ttft, dec, steps = m.generate(prompt, n, deadline)
        recs.append(dict(req=i % len(reqs), prompt=len(prompt), gen=len(out), ttft_ms=ttft * 1e3, decode_ms=dec * 1e3, steps=steps, done=len(out) >= n))
        print(f"[{time.time() - t0:7.1f} s] req {i % len(reqs):2d}: prompt {len(prompt):5d} tok, TTFT {ttft * 1e3:8.1f} ms, "
              f"gen {len(out):4d} tok, {steps / max(dec, 1e-9):6.2f} tok/s", file=sys.stderr, flush=True)
        i += 1
    elapsed = time.time() - t0
    summary(f"torch-{mode}", recs, elapsed, out_path)


def summary(name, recs, elapsed, out_path):
    pt = sum(r["prompt"] for r in recs)
    gt = sum(r["gen"] for r in recs)
    pre_s = sum(r["ttft_ms"] for r in recs) / 1e3
    dec_s = sum(r["decode_ms"] for r in recs) / 1e3
    steps = sum(r["steps"] for r in recs)
    s = dict(system=name, elapsed_s=elapsed, requests=len(recs), completed=sum(r["done"] for r in recs), prompt_tokens=pt,
             gen_tokens=gt, total_tokens=pt + gt, tokens_per_s=(pt + gt) / elapsed, prefill_tok_s=pt / max(pre_s, 1e-9),
             decode_tok_s=steps / max(dec_s, 1e-9))
    print(json.dumps(s))
    if out_path:
        with open(out_path, "a") as f:
            f.write(json.dumps(dict(summary=s, requests=recs)) + "\n")


if __name__ == "__main__":
    main()
