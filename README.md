# fastPytorch (`fpt`)

Fused, statically planned inference runtime in Rust (no external crates), benchmarked
against PyTorch eager / `torch.compile`.  Research log: [docs/REPORT.md](docs/REPORT.md).

- `src/` — engine: SoA graph IR, fusion pass, liveness-based memory planner, huge-page
  arena, AVX-512 kernels (GEMM with LayerNorm prologue + register epilogue, flash
  attention), core-pinned persistent thread team.
- `bench/` — PyTorch baseline (`torch_baseline.py`, `run_baseline.sh`), cross-check
  against PyTorch (`check_vs_torch.py`), fpt benchmark driver (`run_fpt.sh`, `report.py`).
- `tests/` — correctness vs an f64 reference interpreter; zero allocations in `run()`.
- `src/llm/`, `fpt-llm` — Llama GGUF inference on the GPU (CUDA driver API + NVRTC):
  3/2-bit GPTQ weights (2.84 GB for Llama-3.1-8B), 3-bit KV cache (128k context),
  interleaved batched serving, perplexity. See [docs/WEIGHTS.md](docs/WEIGHTS.md),
  [docs/KV_CACHE.md](docs/KV_CACHE.md), [docs/SERVING.md](docs/SERVING.md).
- `src/train/`, `fpt-train` — training without PyTorch: GPU autograd, BPE, AdamW,
  GGUF export, LoRA on a frozen Q4_0 8B model, post-quantisation tuning of the
  low-bit weights. See [docs/TRAINING.md](docs/TRAINING.md).

```bash
cargo test --release
./target/release/fpt-plan --config blk_small
bench/run_baseline.sh && bench/run_fpt.sh && bench/robust_cpu.sh   # on AC power only
```

`.venv/` holds PyTorch 2.15 (CUDA 13.2, ~5.4 GB) for the baseline; remove it with
`rm -rf .venv` when no longer needed.
