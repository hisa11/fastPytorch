//! CUDA source of the fused (flash-style) attention kernels for training; appended after
//! `kernels::SRC` and compiled into the same module, so it can use the typedefs, macros
//! and helpers defined there (u64, i64, FI, warp_sum, block_sum, ...).

pub const SRC: &str = r#"
// fused attention kernels: none yet
"#;
