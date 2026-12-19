#!/usr/bin/env bash
# Noise-robust CPU comparison: PyTorch (eager, compile) and fpt are run interleaved,
# REPS rounds each, so frequency/thermal drift hits both sides alike.  The report
# uses the best (minimum) median of each side -> PyTorch gets the benefit of doubt.
# Output: results/cpu_robust.jsonl
set -eu
cd "$(dirname "$0")/.."
if [ "${FORCE:-0}" != 1 ] && [ "$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)" = 0 ]; then
  echo "on battery power: plug in AC (or FORCE=1) before benchmarking" >&2
  exit 1
fi
REPS=${REPS:-3}
OUT=results/cpu_robust.jsonl
: > "$OUT"
P=.venv/bin/python
for c in mlp_tiny mlp_small blk_tiny blk_small blk_med blk_large; do
  case "$c" in blk_large) it=20 ;; blk_med) it=100 ;; *) it=500 ;; esac
  for r in $(seq "$REPS"); do
    "$P" bench/torch_baseline.py --device cpu --config "$c" --mode eager --iters "$it" --json "$OUT" > /dev/null 2>&1
    OMP_PLACES=cores OMP_PROC_BIND=close "$P" bench/torch_baseline.py --device cpu --config "$c" --mode eager --iters "$it" --json "$OUT.pinned" > /dev/null 2>&1
    target/release/fpt-bench --config "$c" --json "$OUT" > /dev/null
  done
  for r in $(seq 2); do
    "$P" bench/torch_baseline.py --device cpu --config "$c" --mode compile --iters "$it" --json "$OUT" > /dev/null 2>&1
  done
  echo "$c done"
done
# fold pinned PyTorch runs in, tagged
sed 's/"mode": "eager"/"mode": "eager", "pinned": true/' "$OUT.pinned" >> "$OUT" && rm -f "$OUT.pinned"
echo DONE
