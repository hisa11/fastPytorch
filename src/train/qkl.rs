//! Bit-packed codebook index utilities and top-k teacher KL loss with gradient
//! (`k_unpack_codes` and `k_kl_topk` in `kernels::SRC`).

use super::dev::{A, Buf, Dev};

/// Maximum vocabulary supported by `k_kl_topk`'s fixed shared-memory bitmask
/// (131072 bits = 16 KB).
pub const MAX_VOCAB: usize = 131072;

/// Pack flat codebook indices (`u8`, each `< 2^bits`) into little-endian `u32` words.
/// `per = 32 / bits` codes per word (`bits` in `{2, 3, 4}`: 16, 10, 8), with code `i`
/// placed in word `i / per` at bit offset `(i % per) * bits`.
pub fn pack_codes(codes: &[u8], bits: u32) -> Vec<u32> {
    assert!(matches!(bits, 2 | 3 | 4), "pack_codes: unsupported bits {bits} (expected 2, 3, or 4)");
    let per = 32 / bits as usize;
    let limit = 1u8 << bits;
    let mut out = vec![0u32; codes.len().div_ceil(per)];
    for (i, &c) in codes.iter().enumerate() {
        assert!(c < limit, "pack_codes: code {c} at index {i} exceeds {bits}-bit range");
        out[i / per] |= (c as u32) << ((i % per) * bits as usize);
    }
    out
}

/// Unpack `n` flat little-endian bit-packed codebook indices (`bits` in `{2, 3, 4}`)
/// from `packed` into `out` (which holds `n` bytes, as returned by `Dev::upload_bytes`).
pub fn unpack_codes(dev: &'static Dev, packed: &Buf, n: usize, bits: u32, out: &Buf) -> Result<(), String> {
    assert!(matches!(bits, 2 | 3 | 4), "unpack_codes: unsupported bits {bits} (expected 2, 3, or 4)");
    let per = 32 / bits as usize;
    let need_words = n.div_ceil(per);
    assert!(packed.n >= need_words, "unpack_codes: packed buffer has {} words, need {need_words}", packed.n);
    assert!(out.n * 4 >= n, "unpack_codes: out buffer has {} bytes, need {n}", out.n * 4);
    if n == 0 {
        return Ok(());
    }
    dev.launch(
        "k_unpack_codes",
        Dev::grid1(n),
        256,
        &[A::P(packed.ptr), A::P(out.ptr), A::L(n as i64), A::I(bits as i32)],
    )
}

/// Compute KL(teacher || student) over each row's top-`k` teacher distribution plus
/// the tail mass, overwriting the `rows x v` fp32 logits at device pointer `x` with
/// `w * dKL/dx` and atomically accumulating `(sum_r KL_r, count)` into `loss[0..2]`.
/// Rows whose `idx[r*k] < 0` are masked (zero gradient, nothing added to `loss`).
pub fn kl_topk(
    dev: &'static Dev,
    x: u64,
    rows: usize,
    v: usize,
    idx: u64,
    lp: u64,
    tail: u64,
    k: usize,
    w: f32,
    loss: &Buf,
) -> Result<(), String> {
    assert!(v > 0 && v <= MAX_VOCAB, "kl_topk: vocab {v} out of range 1..={MAX_VOCAB}");
    assert!(k > 0 && k <= v, "kl_topk: k {k} out of range 1..={v}");
    assert!(loss.n >= 2, "kl_topk: loss buffer must hold at least 2 floats");
    if rows == 0 {
        return Ok(());
    }
    dev.launch(
        "k_kl_topk",
        (rows as u32, 1, 1),
        512,
        &[
            A::P(x),
            A::P(idx),
            A::P(lp),
            A::P(tail),
            A::P(loss.ptr),
            A::I(v as i32),
            A::I(k as i32),
            A::F(w),
        ],
    )
}
