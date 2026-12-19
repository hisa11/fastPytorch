#!/bin/bash
# Perplexity of GPTQ weight files (and mixes of them): bench/run_wq_eval.sh <w3 file> <w2 file> <mix>...
# each mix is "b0,b1,b2,b3" (qkv, wo, gate/up, down); prints one line per configuration
set -e
M=models/meta-llama-3.1-8b-instruct-q4_0.gguf
T=bench/data/rust_book.txt
W3=$1; W2=$2; shift 2
run() { ./target/release/fpt-llm ppl $M $T --ctx 2048 --windows 20 --pf 64 "$@" 2>&1 | tail -1; }
for mix in "$@"; do
  case $mix in
    3,3,3,3) f=$W3 ;;
    2,2,2,2) f=$W2 ;;
    *) f=models/q/mix_${mix//,/}.fptq
       ./target/release/fpt-llm wq-mix $M --w $mix --out $f $W3 $W2 2>&1 | tail -1 ;;
  esac
  echo "== $mix: $(run --wq $f)"
  case $f in models/q/mix_*) rm -f $f ;; esac
done
