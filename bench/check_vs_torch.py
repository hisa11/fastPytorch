"""Cross-check the fpt engine output against PyTorch itself.

Loads the weights/input exported by `fpt-export`, runs the PyTorch reference model
(bench/models.py) in float64 and float32, and reports max errors of the engine
output.  Single forward pass only (not a benchmark).
  python bench/check_vs_torch.py --config blk_small --file results/blk_small.bin
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import CONFIGS, build, load_export  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--file", required=True)
    args = ap.parse_args()
    t = load_export(args.file)
    model, _ = build(args.config)
    state = {k: v for k, v in t.items() if k not in ("x", "y_engine", "y_ref")}
    sd = model.state_dict()
    for k in sd:
        assert k in state, f"missing {k}"
        state[k] = state[k].reshape(sd[k].shape)
    model.load_state_dict(state)
    model.eval()
    x = t["x"]
    with torch.inference_mode():
        y32 = model(x)
        y64 = model.double()(x.double())
    ye = t["y_engine"].double()
    yr = t["y_ref"].double()

    def err(a, b):
        d = (a - b).abs()
        return d.max().item(), (d / b.abs().clamp(min=1.0)).max().item()

    print(f"{args.config}: |engine - torch_fp64| abs={err(ye, y64)[0]:.3e} rel={err(ye, y64)[1]:.3e}")
    print(f"{args.config}: |torch_fp32 - torch_fp64| abs={err(y32.double(), y64)[0]:.3e}  (fp32 noise floor)")
    print(f"{args.config}: |rust_f64_ref - torch_fp64| abs={err(yr, y64)[0]:.3e}  (oracle agreement)")


if __name__ == "__main__":
    main()
