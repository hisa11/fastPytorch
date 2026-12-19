//! Fused normalisation kernels for training (residual add + RMSNorm and its backward).
//!
//! `SRC` is appended after `kernels::SRC` and `flash::SRC` and compiled into the same
//! module, so it may use their typedefs and helpers; its own identifiers take the
//! `nm_` / `NM_` prefix to stay clear of theirs.

pub const SRC: &str = r#"
// fused normalisation kernels: none yet
"#;
