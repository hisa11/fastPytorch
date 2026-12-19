#!/usr/bin/env bash
# Iteration-2 benchmark (GPU backend).  Run on AC power with nothing else heavy running.
#   1. GPU ceilings (launch/sync round trip, per-graph-node cost, FP32 + FP16-TC peak,
#      L2/DRAM read bandwidth)                        -> results/gpu_roofline.jsonl
#   2. PyTorch GPU (eager, torch.compile reduce-overhead = CUDA graphs) and fpt,
#      interleaved REPS rounds per config and dtype   -> results/gpu_robust.jsonl
#   3. fpt ablations (fusion, CUDA graph, megakernel, L2 persistence)
#                                                     -> results/fpt_gpu.jsonl
#   4. tables: bench/report_gpu.py
# CPU=1 additionally re-runs the interleaved CPU comparison (new GEMM micro-kernels).
set -eu
cd "$(dirname "$0")/.."
if [ "${FORCE:-0}" != 1 ] && [ "$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)" = 0 ]; then
  echo "on battery power: plug in AC (or FORCE=1) before benchmarking" >&2
  exit 1
fi
cargo build --release
B=target/release/fpt-bench
P=.venv/bin/python
REPS=${REPS:-3}
mkdir -p results
: > results/gpu_roofline.jsonl
: > results/gpu_robust.jsonl
: > results/fpt_gpu.jsonl
: > results/fpt_gpu.log

target/release/fpt-gpu-roofline --json results/gpu_roofline.jsonl

for c in mlp_tiny mlp_small blk_tiny blk_small blk_med blk_large; do
  case "$c" in blk_large) it=100 ;; blk_med) it=300 ;; *) it=1000 ;; esac
  for p in fp16 fp32; do
    for r in $(seq "$REPS"); do
      "$P" bench/torch_baseline.py --device cuda --dtype "$p" --config "$c" --mode eager --iters "$it" --json results/gpu_robust.jsonl > /dev/null 2>&1
      "$P" bench/torch_baseline.py --device cuda --dtype "$p" --config "$c" --mode compile-ro --iters "$it" --json results/gpu_robust.jsonl > /dev/null 2>&1
      $B --device gpu --precision "$p" --config "$c" --check --json results/gpu_robust.jsonl > /dev/null
    done
    # ablations (one run each); --describe prints the plan + per-kernel device times
    $B --device gpu --precision "$p" --config "$c" --describe --json results/fpt_gpu.jsonl 2>> results/fpt_gpu.log > /dev/null
    $B --device gpu --precision "$p" --config "$c" --mega off --json results/fpt_gpu.jsonl > /dev/null
    $B --device gpu --precision "$p" --config "$c" --mega on --json results/fpt_gpu.jsonl > /dev/null
    $B --device gpu --precision "$p" --config "$c" --mega off --no-graph --json results/fpt_gpu.jsonl > /dev/null
    $B --device gpu --precision "$p" --config "$c" --mega off --no-l2 --json results/fpt_gpu.jsonl > /dev/null
    $B --device gpu --precision "$p" --config "$c" --unfused --json results/fpt_gpu.jsonl > /dev/null
    $B --device gpu --precision "$p" --config "$c" --unfused --no-graph --no-reuse --no-inplace --json results/fpt_gpu.jsonl > /dev/null
  done
  echo "$c done"
done

if [ "${CPU:-0}" = 1 ]; then
  bench/robust_cpu.sh
fi
"$P" bench/report_gpu.py
