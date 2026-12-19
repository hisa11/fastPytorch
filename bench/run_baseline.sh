#!/usr/bin/env bash
# Iteration-0 PyTorch baseline sweep.  Results: results/baseline.jsonl
set -u
cd "$(dirname "$0")/.."

# Refuse to benchmark on battery (laptop drops to the low-power profile and the
# numbers are meaningless).  Override with FORCE=1.
if [ "${FORCE:-0}" != 1 ] && [ "$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)" = 0 ]; then
  echo "on battery power: plug in AC (or FORCE=1) before benchmarking" >&2
  exit 1
fi
P=.venv/bin/python
OUT=results/baseline.jsonl
mkdir -p results
: > "$OUT"

iters_for() {
  case "$1" in
    mlp_tiny|blk_tiny) echo 2000 ;;
    mlp_small|blk_small) echo 500 ;;
    blk_med) echo 100 ;;
    blk_large) echo 20 ;;
  esac
}

run() { "$P" bench/torch_baseline.py "$@" --json "$OUT" 2>&1 | grep -v USDT | tail -1; }

CONFIGS="mlp_tiny mlp_small blk_tiny blk_small blk_med blk_large"
for c in $CONFIGS; do
  it=$(iters_for "$c")
  # ---- CPU (8 threads = physical cores) ----
  for m in eager compile; do
    run --device cpu --config "$c" --mode "$m" --iters "$it"
    run --device cpu --config "$c" --mode "$m" --memory
  done
  run --device cpu --config "$c" --mode eager --profile
  # ---- GPU ----
  for m in eager compile compile-ro; do
    run --device cuda --config "$c" --mode "$m" --iters "$it"
    run --device cuda --config "$c" --mode "$m" --memory
  done
  for m in eager compile-ro; do
    run --device cuda --config "$c" --mode "$m" --dtype fp16 --iters "$it"
    run --device cuda --config "$c" --mode "$m" --dtype fp16 --memory
  done
  run --device cuda --config "$c" --mode eager --profile
done
echo DONE
