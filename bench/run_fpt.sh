#!/usr/bin/env bash
# Iteration-1 benchmark of the fpt engine (CPU backend) + ablations + roofline.
# Run on AC power, with nothing else heavy running.  Results: results/fpt.jsonl,
# results/roofline.jsonl.  Re-run bench/run_baseline.sh in the same power state.
set -eu
cd "$(dirname "$0")/.."

# Refuse to benchmark on battery (laptop drops to the low-power profile and the
# numbers are meaningless).  Override with FORCE=1.
if [ "${FORCE:-0}" != 1 ] && [ "$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)" = 0 ]; then
  echo "on battery power: plug in AC (or FORCE=1) before benchmarking" >&2
  exit 1
fi
cargo build --release
B=target/release/fpt-bench
OUT=results/fpt.jsonl
mkdir -p results
: > "$OUT"

./target/release/fpt-roofline | tee results/roofline.jsonl

for c in mlp_tiny mlp_small blk_tiny blk_small blk_med blk_large; do
  $B --config "$c" --check --json "$OUT"                       # default: fused + planned, auto threads
  $B --config "$c" --threads 1 --json "$OUT"                    # single core
  $B --config "$c" --threads 8 --json "$OUT"                    # all physical cores
  $B --config "$c" --threads 8 --unfused --json "$OUT"          # ablation: no fusion
  $B --config "$c" --threads 8 --unfused --no-reuse --no-inplace --json "$OUT"  # ablation: eager-like
done
.venv/bin/python bench/report.py
