#!/bin/bash
# The from-scratch model end to end: sample with the trainer, export to GGUF,
# generate and score with the inference engine (bench/run_small_e2e.sh <model.fptm>)
set -e
M=${1:-models/small/rust29m.fptm}
B=models/small/bpe8k.txt
G=${M%.fptm}.gguf
T=bench/data/rust_book.txt
./target/release/fpt-train sample $M $B "fn main() {" 120 2>&1 | tail -20
./target/release/fpt-train export $M $B $G 2>&1 | tail -2
./target/release/fpt-llm gen $G "/// Returns the number of elements in the vector" 120 --raw 2>&1 | tail -14
echo "== trainer ppl:  $(./target/release/fpt-train ppl $M $B $T --ctx 256 --windows 40 2>&1 | tail -1)"
echo "== engine ppl:   $(./target/release/fpt-llm ppl $G $T --ctx 256 --windows 40 --lm exact 2>&1 | tail -1)"
