#!/usr/bin/env bash
# Time-boxed LLM benchmark: fpt (speculative, 8B + 1B draft), PyTorch int4, PyTorch naive.
# Each system runs for MINUTES on bench/llm_requests.txt, one after another.
# Refuses to start a system when not on AC power.
#   bash bench/run_llm_bench.sh [minutes] [out-dir]
set -u
cd "$(dirname "$0")/.."
MIN=${1:-10}
OUT=${2:-bench/results}
mkdir -p "$OUT"
STAMP=$(date +%Y%m%d-%H%M%S)
JSON="$OUT/llm_${MIN}min_$STAMP.jsonl"
TARGET=models/meta-llama-3.1-8b-instruct-q4_0.gguf
DRAFT=models/Llama-3.2-1B-Instruct-Q4_0.gguf
REQ=bench/llm_requests.txt

ac() { [ "$(cat /sys/class/power_supply/ACAD/online 2>/dev/null)" = "1" ]; }
gpu() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader; }

run() {
  local name=$1; shift
  if ! ac; then echo "== $name: skipped, not on AC power" | tee -a "$OUT/llm_$STAMP.log"; return; fi
  echo "== $name: start $(date +%T), GPU $(gpu)" | tee -a "$OUT/llm_$STAMP.log"
  "$@" 2> >(grep -v -E "^ptxas|Warning" >> "$OUT/llm_$STAMP.log") | tee -a "$OUT/llm_$STAMP.log"
  echo "== $name: end $(date +%T), GPU $(gpu)" | tee -a "$OUT/llm_$STAMP.log"
  sleep 20
}

run fpt-spec4 ./target/release/fpt-llm bench "$TARGET" "$REQ" --draft "$DRAFT" --k 4 --minutes "$MIN" --out "$JSON"
run torch-int4 .venv/bin/python bench/llm_bench_torch.py "$TARGET" int4 "$REQ" "$MIN" "$JSON"
run torch-naive .venv/bin/python bench/llm_bench_torch.py "$TARGET" naive "$REQ" "$MIN" "$JSON"
echo "results: $JSON"
