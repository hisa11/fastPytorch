"""Check `fpt-llm ppl` against the independent fp32 reference (bench/llama_ref.py).

  python bench/check_ppl.py <gguf> <text file> [ctx]

Runs fpt on the first window of ctx tokens (NLL of every next token), computes the
same NLLs from the reference logits, and reports the differences.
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
    ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    extra = sys.argv[4:]
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "nll.bin")
        subprocess.run([os.path.join(ROOT, "target/release/fpt-llm"), "ppl", model, text, "--ctx", str(ctx), "--windows", "1",
                        "--dump", out] + extra, check=True, stderr=subprocess.DEVNULL)
        nll = np.fromfile(out, dtype=np.float32)
        ids = [int(t) for t in open(out + ".ids").read().split()]
    logits = reference_logits(model, ids)  # [T, V] fp32
    ref = (torch.logsumexp(logits[:-1].double(), -1) - logits[:-1].double().gather(1, torch.tensor(ids[1:])[:, None].to(logits.device))[:, 0])
    ref = ref.cpu().numpy()
    diff = np.abs(nll - ref)
    print(f"positions {len(ref)}: max |nll diff| {diff.max():.4f}, mean {diff.mean():.5f}")
    print(f"ppl fpt {np.exp(nll.mean()):.4f} reference {np.exp(ref.mean()):.4f}")


if __name__ == "__main__":
    main()
