//! Training: a GPU autograd (`autograd`), a Llama-style model with AdamW and GGUF
//! export (`model`), byte-level BPE (`bpe`), and a CPU reference for checking the
//! gradients (`reference`).  No external framework: CUDA through the driver API and
//! NVRTC, like the inference engine.

pub mod autograd;
pub mod bpe;
pub mod dev;
pub mod flash;
pub mod gguf_write;
pub mod kernels;
pub mod lora;
pub mod qft;
pub mod model;
pub mod norm;
pub mod qkl;
pub mod reference;
