#!/bin/bash
# Batched serving: decoding stalls with and without interleaved prefill.
# usage: bench/run_serve_cmp.sh <minutes> -- runs each configuration time-boxed
set -e
cd "$(dirname "$0")/.."
MIN=${1:-3}
M=models/meta-llama-3.1-8b-instruct-q4_0.gguf
R=bench/llm_requests.txt
OUT=bench/results/serve_cmp_$(date +%Y%m%d-%H%M%S).jsonl
run() {
  echo "== $* (AC $(cat /sys/class/power_supply/ACAD/online))"
  ./target/release/fpt-llm bench $M $R --slots 16 --minutes $MIN --out $OUT "$@" 2>&1 | grep -E "^\{|weights" 
}
run --kv int8 --interleave 0
run --kv int8 --interleave 1
run --kv q3 --wq models/q/mix_3332.fptq --lm-bits 2 --interleave 1
echo "results: $OUT"
