//! Decoder-only LLM inference (Llama 3 family) on the GPU backend.
pub mod engine;
pub mod gguf;
pub mod gptq;
pub mod kernels;
pub mod model;
pub mod spec;
pub mod tokenizer;
