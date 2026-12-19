"""Compare fpt-llm logits with the independent PyTorch reference (bench/llama_ref.py).

  python bench/check_llm.py <model.gguf> "<text>"
Runs `fpt-llm logits` (writes logits + token ids), then the reference on the same ids.
Reports per-position argmax agreement, top-5 overlap and the logit error.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_ref import reference_logits  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    model, text = sys.argv[1], sys.argv[2]
    extra = sys.argv[3:]
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "fpt.bin")
        subprocess.run([os.path.join(ROOT, "target/release/fpt-llm"), "logits", model, text, out] + extra, check=True,
                       stderr=subprocess.DEVNULL)
        ids = [int(t) for t in open(out + ".ids").read().split()]
        fpt = np.fromfile(out, dtype=np.float32)
        fpt = fpt.reshape(fpt.size // 128256 if fpt.size % 128256 == 0 else len(ids), -1)
    torch.cuda.empty_cache()
    ref = reference_logits(model, ids).float().cpu().numpy()
    if fpt.shape[0] < ref.shape[0]:  # --last: only the last position
        ref = ref[-fpt.shape[0]:]
    n, v = ref.shape
    agree = (fpt.argmax(1) == ref.argmax(1))
    top5 = [len(set(np.argsort(-fpt[i])[:5]) & set(np.argsort(-ref[i])[:5])) for i in range(n)]
    err = np.abs(fpt - ref)
    scale = np.abs(ref).max(1)
    print(f"positions {n}, vocab {v}")
    print(f"argmax agreement {agree.sum()}/{n}; mean top-5 overlap {np.mean(top5):.2f}/5")
    print(f"max |logit err| {err.max():.4f}, mean {err.mean():.5f}, max relative to row max {np.max(err.max(1) / scale):.2e}")
    # two-stage head calibration (fpt run with --lm q4: fpt holds approximate logits):
    # tau needed so that the exact argmax is among the candidates
    need = fpt.max(1) - fpt[np.arange(n), ref.argmax(1)]
    print(f"tau needed: max {need.max():.3f}, p99 {np.percentile(need, 99):.3f}, mean {need.mean():.3f}")
    for tau in (0.5, 1.0, 1.5, 2.0, 3.0):
        cand = (fpt >= fpt.max(1, keepdims=True) - tau).sum(1)
        print(f"  tau {tau}: candidates mean {cand.mean():.1f}, max {cand.max()}; misses {(need > tau).sum()}")
    for i in np.nonzero(~agree)[0]:
        a, b = fpt[i].argmax(), ref[i].argmax()
        print(f"  pos {i}: fpt {a} ({fpt[i, a]:.3f}, ref {ref[i, a]:.3f})  ref {b} ({ref[i, b]:.3f}, fpt {fpt[i, b]:.3f})")


if __name__ == "__main__":
    main()
