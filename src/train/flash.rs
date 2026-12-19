//! Fused causal GQA FlashAttention-2 kernels (forward and backward) for training.
//!
//! `SRC` is appended after `kernels::SRC` and compiled into the same module, so it
//! reuses the typedefs and helpers defined there (`u64`, `i64`, `FI`, `warp_sum`,
//! `mma_tf32`, `tf32`, `GEMM3X`).
//!
//! - When `bf16` is true: bf16 tensor cores (`m16n8k16`) with fp32
//!   accumulation, register-direct P / dS handoff between MMAs, and log2-base
//!   online softmax (`ex2.approx.ftz.f32`).  Q, K, V, O, dO, dQ, dK, dV stay fp32
//!   in DRAM; only the shared-memory tiles and MMA operands are bf16.
//! - When `bf16` is false (TF32 or `FPT_GEMM_EXACT`): 3xTF32 tensor cores with
//!   fp32 shared memory and natural `expf` / `logf` for ~fp32 accuracy.  Both
//!   kernel sets are always compiled; callers pass the forward precision to
//!   `backward` so `lse`'s base (log2 vs natural) always matches.
//! - Backward uses separate dQ and dK/dV kernels; the dK/dV kernel loops over
//!   each KV head's `g = h / hkv` query heads in registers, so dK/dV are
//!   deterministic with zero atomics and no extra reduction buffer.

use super::dev::{A, Buf, Dev};

type R<T> = Result<T, String>;

/// Optional RoPE parameters fused into flash attention Q/K loads and dQ/dK stores.
#[derive(Clone, Copy)]
pub struct RopeArgs {
    pub pos0: usize,
    pub lbase: f32,
    /// Optional device pointer to `hd / 2` inverse frequencies (`0` uses `lbase`).
    pub invf: u64,
}

/// Forward pass: `o = attn(q, k, v)`, plus per-row `lse` (`b * h * s` f32) when `save_lse`.
/// `bf16` selects the bf16 tensor-core path (true) or the 3xTF32 path (false); pass the
/// same flag to `backward`.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    save_lse: bool,
    bf16: bool,
) -> R<(Buf, Option<Buf>)> {
    fwd_impl(dev, q, k, v, b, s, h, hkv, hd, save_lse, bf16, None)
}

/// Forward pass with RoPE fused into the Q and K tile loads.
#[allow(clippy::too_many_arguments)]
pub fn forward_rope(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    save_lse: bool,
    bf16: bool,
    rope: RopeArgs,
) -> R<(Buf, Option<Buf>)> {
    fwd_impl(dev, q, k, v, b, s, h, hkv, hd, save_lse, bf16, Some(rope))
}

#[allow(clippy::too_many_arguments)]
fn fwd_impl(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    save_lse: bool,
    bf16: bool,
    rope: Option<RopeArgs>,
) -> R<(Buf, Option<Buf>)> {
    let o = dev.alloc(b * s * h * hd)?;
    let lse = if save_lse { Some(dev.alloc(b * h * s)?) } else { None };
    let lse_p = lse.as_ref().map_or(0, |x| x.ptr);
    let exact = !bf16;
    let (name, bm, block) = match (rope.is_some(), exact, hd) {
        (false, true, 16) => ("k_flash_fwd_x16", 16, 32),
        (false, true, 32) => ("k_flash_fwd_x32", 16, 32),
        (false, true, 64) => ("k_flash_fwd_x64", 16, 32),
        (false, true, 128) => ("k_flash_fwd_x128", 16, 32),
        (false, false, 16) => ("k_flash_fwd_16", 64, 128),
        (false, false, 32) => ("k_flash_fwd_32", 64, 128),
        (false, false, 64) => ("k_flash_fwd_64", 64, 128),
        (false, false, 128) => ("k_flash_fwd_128", 64, 128),
        (true, true, 16) => ("k_flash_fwd_xr16", 16, 32),
        (true, true, 32) => ("k_flash_fwd_xr32", 16, 32),
        (true, true, 64) => ("k_flash_fwd_xr64", 16, 32),
        (true, true, 128) => ("k_flash_fwd_xr128", 16, 32),
        (true, false, 16) => ("k_flash_fwd_r16", 64, 128),
        (true, false, 32) => ("k_flash_fwd_r32", 64, 128),
        (true, false, 64) => ("k_flash_fwd_r64", 64, 128),
        (true, false, 128) => ("k_flash_fwd_r128", 64, 128),
        _ => return Err(format!("flash attention: unsupported hd={hd}")),
    };
    let grid = (s.div_ceil(bm) as u32, h as u32, b as u32);
    let g = h / hkv;
    let mut args = vec![
        A::P(q),
        A::P(k),
        A::P(v),
        A::P(o.ptr),
        A::P(lse_p),
        A::I(s as i32),
        A::I(h as i32),
        A::I(hkv as i32),
        A::I(g as i32),
    ];
    if let Some(rp) = rope {
        args.push(A::I(rp.pos0 as i32));
        args.push(A::F(rp.lbase));
        args.push(A::P(rp.invf));
    }
    dev.launch_l(
        name,
        grid,
        block,
        &args,
        Some(|| format!("{name} b{b} s{s} h{h} hkv{hkv}")),
    )?;
    Ok((o, lse))
}

/// Backward pass: computes `dQ` (if `dq.is_some()`), `dK` (if `dk.is_some()`), and
/// `dV` (if `dv.is_some()`).  Each `Option<(ptr, acc)>` writes (`acc = false`) or
/// accumulates (`acc = true`).
#[allow(clippy::too_many_arguments)]
pub fn backward(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    lse: u64,
    dout: u64,
    dq: Option<(u64, bool)>,
    dk: Option<(u64, bool)>,
    dv: Option<(u64, bool)>,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    bf16: bool,
) -> R<()> {
    bwd_impl(dev, q, k, v, o, lse, dout, dq, dk, dv, b, s, h, hkv, hd, bf16, None)
}

/// Backward pass with RoPE fused into Q/K recomputation and inverse RoPE on dQ/dK writes.
#[allow(clippy::too_many_arguments)]
pub fn backward_rope(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    lse: u64,
    dout: u64,
    dq: Option<(u64, bool)>,
    dk: Option<(u64, bool)>,
    dv: Option<(u64, bool)>,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    bf16: bool,
    rope: RopeArgs,
) -> R<()> {
    bwd_impl(dev, q, k, v, o, lse, dout, dq, dk, dv, b, s, h, hkv, hd, bf16, Some(rope))
}

#[allow(clippy::too_many_arguments)]
fn bwd_impl(
    dev: &'static Dev,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    lse: u64,
    dout: u64,
    dq: Option<(u64, bool)>,
    dk: Option<(u64, bool)>,
    dv: Option<(u64, bool)>,
    b: usize,
    s: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    bf16: bool,
    rope: Option<RopeArgs>,
) -> R<()> {
    if dq.is_none() && dk.is_none() && dv.is_none() {
        return Ok(());
    }
    let g = h / hkv;
    // D = rowsum(dO * O), layout (b * h * s)
    let d_buf = dev.alloc(b * h * s)?;
    let rows = b * h * s;
    dev.launch_l(
        "k_flash_bwd_prep",
        (rows.div_ceil(8) as u32, 1, 1),
        256,
        &[A::P(o), A::P(dout), A::P(d_buf.ptr), A::I(s as i32), A::I(h as i32), A::I(hd as i32), A::L(rows as i64)],
        Some(|| format!("k_flash_bwd_prep b{b} s{s} h{h} hkv{hkv}")),
    )?;
    let exact = !bf16;
    if let Some((pq, acc_q)) = dq {
        let (name, bm, block) = match (rope.is_some(), exact, hd) {
            (false, true, 16) => ("k_flash_bwd_dq_x16", 16, 32),
            (false, true, 32) => ("k_flash_bwd_dq_x32", 16, 32),
            (false, true, 64) => ("k_flash_bwd_dq_x64", 16, 32),
            (false, true, 128) => ("k_flash_bwd_dq_x128", 16, 32),
            (false, false, 16) => ("k_flash_bwd_dq_16", 64, 128),
            (false, false, 32) => ("k_flash_bwd_dq_32", 64, 128),
            (false, false, 64) => ("k_flash_bwd_dq_64", 64, 128),
            (false, false, 128) => ("k_flash_bwd_dq_128", 32, 64),
            (true, true, 16) => ("k_flash_bwd_dq_xr16", 16, 32),
            (true, true, 32) => ("k_flash_bwd_dq_xr32", 16, 32),
            (true, true, 64) => ("k_flash_bwd_dq_xr64", 16, 32),
            (true, true, 128) => ("k_flash_bwd_dq_xr128", 16, 32),
            (true, false, 16) => ("k_flash_bwd_dq_r16", 64, 128),
            (true, false, 32) => ("k_flash_bwd_dq_r32", 64, 128),
            (true, false, 64) => ("k_flash_bwd_dq_r64", 64, 128),
            (true, false, 128) => ("k_flash_bwd_dq_r128", 32, 64),
            _ => return Err(format!("flash attention: unsupported hd={hd}")),
        };
        let grid = (s.div_ceil(bm) as u32, h as u32, b as u32);
        let mut args = vec![
            A::P(q),
            A::P(k),
            A::P(v),
            A::P(dout),
            A::P(lse),
            A::P(d_buf.ptr),
            A::P(pq),
            A::I(s as i32),
            A::I(h as i32),
            A::I(hkv as i32),
            A::I(g as i32),
            A::I(acc_q as i32),
        ];
        if let Some(rp) = rope {
            args.push(A::I(rp.pos0 as i32));
            args.push(A::F(rp.lbase));
            args.push(A::P(rp.invf));
        }
        dev.launch_l(
            name,
            grid,
            block,
            &args,
            Some(|| format!("{name} b{b} s{s} h{h} hkv{hkv}")),
        )?;
    }
    if dk.is_some() || dv.is_some() {
        let (pk, acc_k) = dk.unwrap_or((0, false));
        let (pv, acc_v) = dv.unwrap_or((0, false));
        let do_k = dk.is_some() as i32;
        let do_v = dv.is_some() as i32;
        let (name, bn, block) = match (rope.is_some(), exact, hd) {
            (false, true, 16) => ("k_flash_bwd_dkv_x16", 16, 32),
            (false, true, 32) => ("k_flash_bwd_dkv_x32", 16, 32),
            (false, true, 64) => ("k_flash_bwd_dkv_x64", 16, 32),
            (false, true, 128) => ("k_flash_bwd_dkv_x128", 16, 32),
            (false, false, 16) => ("k_flash_bwd_dkv_16", 64, 128),
            (false, false, 32) => ("k_flash_bwd_dkv_32", 64, 128),
            (false, false, 64) => ("k_flash_bwd_dkv_64", 64, 128),
            (false, false, 128) => ("k_flash_bwd_dkv_128", 32, 64),
            (true, true, 16) => ("k_flash_bwd_dkv_xr16", 16, 32),
            (true, true, 32) => ("k_flash_bwd_dkv_xr32", 16, 32),
            (true, true, 64) => ("k_flash_bwd_dkv_xr64", 16, 32),
            (true, true, 128) => ("k_flash_bwd_dkv_xr128", 16, 32),
            (true, false, 16) => ("k_flash_bwd_dkv_r16", 64, 128),
            (true, false, 32) => ("k_flash_bwd_dkv_r32", 64, 128),
            (true, false, 64) => ("k_flash_bwd_dkv_r64", 64, 128),
            (true, false, 128) => ("k_flash_bwd_dkv_r128", 32, 64),
            _ => return Err(format!("flash attention: unsupported hd={hd}")),
        };
        let grid = (s.div_ceil(bn) as u32, hkv as u32, b as u32);
        let mut args = vec![
            A::P(q),
            A::P(k),
            A::P(v),
            A::P(dout),
            A::P(lse),
            A::P(d_buf.ptr),
            A::P(pk),
            A::P(pv),
            A::I(s as i32),
            A::I(h as i32),
            A::I(hkv as i32),
            A::I(g as i32),
            A::I(acc_k as i32),
            A::I(acc_v as i32),
            A::I(do_k),
            A::I(do_v),
        ];
        if let Some(rp) = rope {
            args.push(A::I(rp.pos0 as i32));
            args.push(A::F(rp.lbase));
            args.push(A::P(rp.invf));
        }
        dev.launch_l(
            name,
            grid,
            block,
            &args,
            Some(|| format!("{name} b{b} s{s} h{h} hkv{hkv}")),
        )?;
    }
    Ok(())
}

pub const SRC: &str = r#"
// ---------------------------------------------------------------- flash attention
// All local typedefs, macros, template parameters and device helpers use fa_/FA_
// prefixes so nothing collides with `kernels::SRC` in the same translation unit.
typedef unsigned short fa_u16;

// D[(b * h + hi) * S + qi] = sum_d O[b, qi, hi, d] * dO[b, qi, hi, d]; one warp per row.
extern "C" __global__ void __launch_bounds__(256)
k_flash_bwd_prep(const float* __restrict__ O, const float* __restrict__ dO, float* __restrict__ D,
                 int S, int H, int fa_hd, i64 rows) {
  const i64 row = (i64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int q = (int)(row % S);
  const i64 bh = row / S;
  const int hi = (int)(bh % H);
  const int bi = (int)(bh / H);
  const i64 off = (((i64)bi * S + q) * H + hi) * fa_hd;
  const float4* o4 = reinterpret_cast<const float4*>(O + off);
  const float4* d4 = reinterpret_cast<const float4*>(dO + off);
  const int v = fa_hd >> 2;
  float sum = 0.f;
  for (int i = lane; i < v; i += 32) {
    const float4 a = o4[i], b = d4[i];
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  sum = warp_sum(sum);
  if (lane == 0) D[row] = sum;
}

// ================================================================ bf16 path (compiled always)

FI unsigned fa_pack_bf16(float lo, float hi) {
  unsigned r;
  // PTX cvt.rn.bf16x2.f32 d, a, b puts a in upper 16 bits, b in lower 16 bits.
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

FI void fa_unpack_bf16(unsigned p, float& lo, float& hi) {
  lo = __uint_as_float(p << 16);
  hi = __uint_as_float(p & 0xffff0000u);
}

FI float fa_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

FI void fa_ldm_x4(unsigned (&r)[4], const void* smem_ptr) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

FI void fa_ldm_x2(unsigned (&r)[2], const void* smem_ptr) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

FI void fa_ldm_x2_t(unsigned (&r)[2], const void* smem_ptr) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

FI void fa_mma_bf16(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

FI float2 fa_unrope_pair(float2 v, int pos, float invf) {
  float sn, cs;
  sincosf((float)pos * invf, &sn, &cs);
  return {v.x * cs + v.y * sn, -v.x * sn + v.y * cs};
}

template <int FA_HD, int FA_THREADS>
FI void fa_init_invf(float* invf_s, const float* __restrict__ invf_g, float lbase) {
  const int tid = threadIdx.x;
  for (int i = tid; i < FA_HD / 2; i += FA_THREADS) {
    invf_s[i] = invf_g ? invf_g[i] : expf(-2.f * (float)i / (float)FA_HD * lbase);
  }
}

template <int FA_ROWS, int FA_HD, int FA_HD_PAD, int FA_THREADS>
FI void fa_load_bf16(fa_u16 (&smem)[FA_ROWS][FA_HD_PAD], const float* __restrict__ gmem,
                     int row0, int max_rows, int stride) {
  constexpr int FA_VEC = FA_HD / 4;
  constexpr int FA_TOTAL = FA_ROWS * FA_VEC;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = tid; i < FA_TOTAL; i += FA_THREADS) {
    const int r = i / FA_VEC;
    const int v = i - r * FA_VEC;
    const int gr = row0 + r;
    unsigned p0 = 0u, p1 = 0u;
    if (gr < max_rows) {
      const float4 x = *reinterpret_cast<const float4*>(gmem + (i64)gr * stride + v * 4);
      p0 = fa_pack_bf16(x.x, x.y);
      p1 = fa_pack_bf16(x.z, x.w);
    }
    uint2 out;
    out.x = p0;
    out.y = p1;
    *reinterpret_cast<uint2*>(&smem[r][v * 4]) = out;
  }
}

template <int FA_ROWS, int FA_HD, int FA_HD_PAD, int FA_THREADS>
FI void fa_load_bf16_rope(fa_u16 (&smem)[FA_ROWS][FA_HD_PAD], const float* __restrict__ gmem,
                          int row0, int max_rows, int stride, int pos0, const float* invf_s) {
  constexpr int FA_VEC = FA_HD / 4;
  constexpr int FA_TOTAL = FA_ROWS * FA_VEC;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = tid; i < FA_TOTAL; i += FA_THREADS) {
    const int r = i / FA_VEC;
    const int v = i - r * FA_VEC;
    const int gr = row0 + r;
    unsigned p0 = 0u, p1 = 0u;
    if (gr < max_rows) {
      const float4 x = *reinterpret_cast<const float4*>(gmem + (i64)gr * stride + v * 4);
      const float pos = (float)(gr + pos0);
      float sn0, cs0, sn1, cs1;
      sincosf(pos * invf_s[v * 2], &sn0, &cs0);
      sincosf(pos * invf_s[v * 2 + 1], &sn1, &cs1);
      p0 = fa_pack_bf16(x.x * cs0 - x.y * sn0, x.x * sn0 + x.y * cs0);
      p1 = fa_pack_bf16(x.z * cs1 - x.w * sn1, x.z * sn1 + x.w * cs1);
    }
    uint2 out;
    out.x = p0;
    out.y = p1;
    *reinterpret_cast<uint2*>(&smem[r][v * 4]) = out;
  }
}

template <int FA_HD, int FA_BM, int FA_BN, bool FA_ROPE>
FI void fa_fwd_body(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                    float* __restrict__ O, float* __restrict__ LSE, int S, int H, int Hkv, int G,
                    int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 8;
  constexpr int FA_WARPS = FA_BM / 16;
  constexpr int FA_THREADS = FA_WARPS * 32;
  constexpr int FA_NT = FA_BN / 8;
  constexpr int FA_KT = FA_BN / 16;
  constexpr int FA_DT = FA_HD / 8;

  __align__(16) __shared__ fa_u16 Qs[FA_BM][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Ks[FA_BN][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Vs[FA_BN][FA_HD_PAD];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int q0 = blockIdx.x * FA_BM;
  const int hi = blockIdx.y;
  const int bi = blockIdx.z;
  const int hki = hi / G;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16;

  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  float* o_ptr = O + (i64)bi * S * q_stride + (i64)hi * FA_HD;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, FA_THREADS>(invf_s, invf_g, lbase);
    __syncthreads();
    fa_load_bf16_rope<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
  } else {
    fa_load_bf16<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride);
  }

  float o_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
  }
  float m0 = -3.0e38f, m1 = -3.0e38f;
  float l0 = 0.f, l1 = 0.f;

  const float scale_log2 = rsqrtf((float)FA_HD) * 1.4426950408889634f;
  const int gq0 = q0 + r0 + g;
  const int gq1 = gq0 + 8;
  const int q_max = min(S - 1, q0 + FA_BM - 1);

  for (int k0 = 0; k0 <= q_max; k0 += FA_BN) {
    if (FA_ROPE) {
      fa_load_bf16_rope<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
    } else {
      fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride);
    }
    fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Vs, v_ptr, k0, S, kv_stride);
    __syncthreads();

    float s_acc[FA_NT][4];
#pragma unroll
    for (int nt = 0; nt < FA_NT; ++nt) {
      s_acc[nt][0] = 0.f; s_acc[nt][1] = 0.f; s_acc[nt][2] = 0.f; s_acc[nt][3] = 0.f;
    }
#pragma unroll
    for (int d = 0; d < FA_HD; d += 16) {
      unsigned a[4];
      fa_ldm_x4(a, &Qs[r0 + (lane & 15)][d + ((lane >> 4) << 3)]);
#pragma unroll
      for (int nt = 0; nt < FA_NT; ++nt) {
        unsigned b[2];
        fa_ldm_x2(b, &Ks[nt * 8 + (lane & 7)][d + (((lane >> 3) & 1) << 3)]);
        fa_mma_bf16(s_acc[nt], a, b);
      }
    }

    float mt0 = -3.0e38f, mt1 = -3.0e38f;
    const bool is_full = (k0 + FA_BN - 1 <= q0) && (k0 + FA_BN <= S);
    if (is_full) {
#pragma unroll
      for (int nt = 0; nt < FA_NT; ++nt) {
        s_acc[nt][0] *= scale_log2;
        s_acc[nt][1] *= scale_log2;
        s_acc[nt][2] *= scale_log2;
        s_acc[nt][3] *= scale_log2;
        mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < FA_NT; ++nt) {
        const int ke = k0 + nt * 8 + 2 * t;
        const int ko = ke + 1;
        s_acc[nt][0] = (ke <= gq0 && ke < S) ? s_acc[nt][0] * scale_log2 : -3.0e38f;
        s_acc[nt][1] = (ko <= gq0 && ko < S) ? s_acc[nt][1] * scale_log2 : -3.0e38f;
        s_acc[nt][2] = (ke <= gq1 && ke < S) ? s_acc[nt][2] * scale_log2 : -3.0e38f;
        s_acc[nt][3] = (ko <= gq1 && ko < S) ? s_acc[nt][3] * scale_log2 : -3.0e38f;
        mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

    const float mn0 = fmaxf(m0, mt0);
    const float mn1 = fmaxf(m1, mt1);
    const float al0 = (k0 == 0) ? 0.f : fa_exp2f(m0 - mn0);
    const float al1 = (k0 == 0) ? 0.f : fa_exp2f(m1 - mn1);
    m0 = mn0;
    m1 = mn1;
    l0 *= al0;
    l1 *= al1;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      o_acc[dt][0] *= al0;
      o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1;
      o_acc[dt][3] *= al1;
    }

    unsigned p_pack[FA_KT][4];
    if (is_full) {
#pragma unroll
      for (int kt = 0; kt < FA_KT; ++kt) {
        const int n0 = 2 * kt, n1 = 2 * kt + 1;
        const float p00 = fa_exp2f(s_acc[n0][0] - m0);
        const float p01 = fa_exp2f(s_acc[n0][1] - m0);
        const float p02 = fa_exp2f(s_acc[n0][2] - m1);
        const float p03 = fa_exp2f(s_acc[n0][3] - m1);
        const float p10 = fa_exp2f(s_acc[n1][0] - m0);
        const float p11 = fa_exp2f(s_acc[n1][1] - m0);
        const float p12 = fa_exp2f(s_acc[n1][2] - m1);
        const float p13 = fa_exp2f(s_acc[n1][3] - m1);
        l0 += p00 + p01 + p10 + p11;
        l1 += p02 + p03 + p12 + p13;
        p_pack[kt][0] = fa_pack_bf16(p00, p01);
        p_pack[kt][1] = fa_pack_bf16(p02, p03);
        p_pack[kt][2] = fa_pack_bf16(p10, p11);
        p_pack[kt][3] = fa_pack_bf16(p12, p13);
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < FA_KT; ++kt) {
        const int n0 = 2 * kt, n1 = 2 * kt + 1;
        const int ke0 = k0 + n0 * 8 + 2 * t, ko0 = ke0 + 1;
        const int ke1 = k0 + n1 * 8 + 2 * t, ko1 = ke1 + 1;
        const float p00 = (ke0 <= gq0 && ke0 < S) ? fa_exp2f(s_acc[n0][0] - m0) : 0.f;
        const float p01 = (ko0 <= gq0 && ko0 < S) ? fa_exp2f(s_acc[n0][1] - m0) : 0.f;
        const float p02 = (ke0 <= gq1 && ke0 < S) ? fa_exp2f(s_acc[n0][2] - m1) : 0.f;
        const float p03 = (ko0 <= gq1 && ko0 < S) ? fa_exp2f(s_acc[n0][3] - m1) : 0.f;
        const float p10 = (ke1 <= gq0 && ke1 < S) ? fa_exp2f(s_acc[n1][0] - m0) : 0.f;
        const float p11 = (ko1 <= gq0 && ko1 < S) ? fa_exp2f(s_acc[n1][1] - m0) : 0.f;
        const float p12 = (ke1 <= gq1 && ke1 < S) ? fa_exp2f(s_acc[n1][2] - m1) : 0.f;
        const float p13 = (ko1 <= gq1 && ko1 < S) ? fa_exp2f(s_acc[n1][3] - m1) : 0.f;
        l0 += p00 + p01 + p10 + p11;
        l1 += p02 + p03 + p12 + p13;
        p_pack[kt][0] = fa_pack_bf16(p00, p01);
        p_pack[kt][1] = fa_pack_bf16(p02, p03);
        p_pack[kt][2] = fa_pack_bf16(p10, p11);
        p_pack[kt][3] = fa_pack_bf16(p12, p13);
      }
    }

#pragma unroll
    for (int kt = 0; kt < FA_KT; ++kt) {
#pragma unroll
      for (int dt = 0; dt < FA_DT; ++dt) {
        unsigned b[2];
        fa_ldm_x2_t(b, &Vs[kt * 16 + (lane & 15)][dt * 8]);
        fa_mma_bf16(o_acc[dt], p_pack[kt], b);
      }
    }
    __syncthreads();
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (gq0 < S && l0 > 0.f) ? (1.f / l0) : 0.f;
  const float inv1 = (gq1 < S && l1 > 0.f) ? (1.f / l1) : 0.f;

  if (LSE && t == 0) {
    float* lse_p = LSE + (i64)(bi * H + hi) * S;
    if (gq0 < S) lse_p[gq0] = m0 + log2f(l0);
    if (gq1 < S) lse_p[gq1] = m1 + log2f(l1);
  }
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    const int d = dt * 8 + 2 * t;
    if (gq0 < S) {
      float2 v0 = {o_acc[dt][0] * inv0, o_acc[dt][1] * inv0};
      *reinterpret_cast<float2*>(o_ptr + (i64)gq0 * q_stride + d) = v0;
    }
    if (gq1 < S) {
      float2 v1 = {o_acc[dt][2] * inv1, o_acc[dt][3] * inv1};
      *reinterpret_cast<float2*>(o_ptr + (i64)gq1 * q_stride + d) = v1;
    }
  }
}

template <int FA_HD, int FA_BM, int FA_BN, bool FA_ROPE>
FI void fa_bwd_dq_body(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                       const float* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D,
                       float* __restrict__ dQ, int S, int H, int Hkv, int G, int acc,
                       int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 8;
  constexpr int FA_WARPS = FA_BM / 16;
  constexpr int FA_THREADS = FA_WARPS * 32;
  constexpr int FA_NT = FA_BN / 8;
  constexpr int FA_KT = FA_BN / 16;
  constexpr int FA_DT = FA_HD / 8;

  __align__(16) __shared__ fa_u16 Qs[FA_BM][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 dOs[FA_BM][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Ks[FA_BN][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Vs[FA_BN][FA_HD_PAD];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int q0 = blockIdx.x * FA_BM;
  const int hi = blockIdx.y;
  const int bi = blockIdx.z;
  const int hki = hi / G;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16;

  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* do_ptr = dO + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  float* dq_ptr = dQ + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const i64 lse_off = (i64)(bi * H + hi) * S;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, FA_THREADS>(invf_s, invf_g, lbase);
    __syncthreads();
    fa_load_bf16_rope<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
  } else {
    fa_load_bf16<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride);
  }
  fa_load_bf16<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(dOs, do_ptr, q0, S, q_stride);

  const int gq0 = q0 + r0 + g;
  const int gq1 = gq0 + 8;
  const float lse0 = (gq0 < S) ? LSE[lse_off + gq0] : 0.f;
  const float lse1 = (gq1 < S) ? LSE[lse_off + gq1] : 0.f;
  const float d0 = (gq0 < S) ? D[lse_off + gq0] : 0.f;
  const float d1 = (gq1 < S) ? D[lse_off + gq1] : 0.f;

  float dq_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    dq_acc[dt][0] = 0.f; dq_acc[dt][1] = 0.f; dq_acc[dt][2] = 0.f; dq_acc[dt][3] = 0.f;
  }

  const float scale = rsqrtf((float)FA_HD);
  const float scale_log2 = scale * 1.4426950408889634f;
  const int q_max = min(S - 1, q0 + FA_BM - 1);

  for (int k0 = 0; k0 <= q_max; k0 += FA_BN) {
    if (FA_ROPE) {
      fa_load_bf16_rope<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
    } else {
      fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride);
    }
    fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Vs, v_ptr, k0, S, kv_stride);
    __syncthreads();

    float s_acc[FA_NT][4];
    float dp_acc[FA_NT][4];
#pragma unroll
    for (int nt = 0; nt < FA_NT; ++nt) {
      s_acc[nt][0] = 0.f; s_acc[nt][1] = 0.f; s_acc[nt][2] = 0.f; s_acc[nt][3] = 0.f;
      dp_acc[nt][0] = 0.f; dp_acc[nt][1] = 0.f; dp_acc[nt][2] = 0.f; dp_acc[nt][3] = 0.f;
    }
#pragma unroll
    for (int d = 0; d < FA_HD; d += 16) {
      unsigned aq[4], ao[4];
      fa_ldm_x4(aq, &Qs[r0 + (lane & 15)][d + ((lane >> 4) << 3)]);
      fa_ldm_x4(ao, &dOs[r0 + (lane & 15)][d + ((lane >> 4) << 3)]);
#pragma unroll
      for (int nt = 0; nt < FA_NT; ++nt) {
        unsigned bk[2], bv[2];
        fa_ldm_x2(bk, &Ks[nt * 8 + (lane & 7)][d + (((lane >> 3) & 1) << 3)]);
        fa_ldm_x2(bv, &Vs[nt * 8 + (lane & 7)][d + (((lane >> 3) & 1) << 3)]);
        fa_mma_bf16(s_acc[nt], aq, bk);
        fa_mma_bf16(dp_acc[nt], ao, bv);
      }
    }

    const bool is_full = (k0 + FA_BN - 1 <= q0) && (k0 + FA_BN <= S);
    unsigned ds_pack[FA_KT][4];
    if (is_full) {
#pragma unroll
      for (int kt = 0; kt < FA_KT; ++kt) {
        const int n0 = 2 * kt, n1 = 2 * kt + 1;
        const float p00 = fa_exp2f(s_acc[n0][0] * scale_log2 - lse0);
        const float p01 = fa_exp2f(s_acc[n0][1] * scale_log2 - lse0);
        const float p02 = fa_exp2f(s_acc[n0][2] * scale_log2 - lse1);
        const float p03 = fa_exp2f(s_acc[n0][3] * scale_log2 - lse1);
        const float p10 = fa_exp2f(s_acc[n1][0] * scale_log2 - lse0);
        const float p11 = fa_exp2f(s_acc[n1][1] * scale_log2 - lse0);
        const float p12 = fa_exp2f(s_acc[n1][2] * scale_log2 - lse1);
        const float p13 = fa_exp2f(s_acc[n1][3] * scale_log2 - lse1);
        ds_pack[kt][0] = fa_pack_bf16(p00 * (dp_acc[n0][0] - d0), p01 * (dp_acc[n0][1] - d0));
        ds_pack[kt][1] = fa_pack_bf16(p02 * (dp_acc[n0][2] - d1), p03 * (dp_acc[n0][3] - d1));
        ds_pack[kt][2] = fa_pack_bf16(p10 * (dp_acc[n1][0] - d0), p11 * (dp_acc[n1][1] - d0));
        ds_pack[kt][3] = fa_pack_bf16(p12 * (dp_acc[n1][2] - d1), p13 * (dp_acc[n1][3] - d1));
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < FA_KT; ++kt) {
        const int n0 = 2 * kt, n1 = 2 * kt + 1;
        const int ke0 = k0 + n0 * 8 + 2 * t, ko0 = ke0 + 1;
        const int ke1 = k0 + n1 * 8 + 2 * t, ko1 = ke1 + 1;
        const float p00 = (ke0 <= gq0 && ke0 < S) ? fa_exp2f(s_acc[n0][0] * scale_log2 - lse0) : 0.f;
        const float p01 = (ko0 <= gq0 && ko0 < S) ? fa_exp2f(s_acc[n0][1] * scale_log2 - lse0) : 0.f;
        const float p02 = (ke0 <= gq1 && ke0 < S) ? fa_exp2f(s_acc[n0][2] * scale_log2 - lse1) : 0.f;
        const float p03 = (ko0 <= gq1 && ko0 < S) ? fa_exp2f(s_acc[n0][3] * scale_log2 - lse1) : 0.f;
        const float p10 = (ke1 <= gq0 && ke1 < S) ? fa_exp2f(s_acc[n1][0] * scale_log2 - lse0) : 0.f;
        const float p11 = (ko1 <= gq0 && ko1 < S) ? fa_exp2f(s_acc[n1][1] * scale_log2 - lse0) : 0.f;
        const float p12 = (ke1 <= gq1 && ke1 < S) ? fa_exp2f(s_acc[n1][2] * scale_log2 - lse1) : 0.f;
        const float p13 = (ko1 <= gq1 && ko1 < S) ? fa_exp2f(s_acc[n1][3] * scale_log2 - lse1) : 0.f;
        ds_pack[kt][0] = fa_pack_bf16(p00 * (dp_acc[n0][0] - d0), p01 * (dp_acc[n0][1] - d0));
        ds_pack[kt][1] = fa_pack_bf16(p02 * (dp_acc[n0][2] - d1), p03 * (dp_acc[n0][3] - d1));
        ds_pack[kt][2] = fa_pack_bf16(p10 * (dp_acc[n1][0] - d0), p11 * (dp_acc[n1][1] - d0));
        ds_pack[kt][3] = fa_pack_bf16(p12 * (dp_acc[n1][2] - d1), p13 * (dp_acc[n1][3] - d1));
      }
    }

#pragma unroll
    for (int kt = 0; kt < FA_KT; ++kt) {
#pragma unroll
      for (int dt = 0; dt < FA_DT; ++dt) {
        unsigned bk[2];
        fa_ldm_x2_t(bk, &Ks[kt * 16 + (lane & 15)][dt * 8]);
        fa_mma_bf16(dq_acc[dt], ds_pack[kt], bk);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    const int d = dt * 8 + 2 * t;
    if (gq0 < S) {
      float2* dst = reinterpret_cast<float2*>(dq_ptr + (i64)gq0 * q_stride + d);
      float2 v0 = {dq_acc[dt][0] * scale, dq_acc[dt][1] * scale};
      if (FA_ROPE) v0 = fa_unrope_pair(v0, gq0 + pos0, invf_s[d >> 1]);
      if (acc) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
      *dst = v0;
    }
    if (gq1 < S) {
      float2* dst = reinterpret_cast<float2*>(dq_ptr + (i64)gq1 * q_stride + d);
      float2 v1 = {dq_acc[dt][2] * scale, dq_acc[dt][3] * scale};
      if (FA_ROPE) v1 = fa_unrope_pair(v1, gq1 + pos0, invf_s[d >> 1]);
      if (acc) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
      *dst = v1;
    }
  }
}

template <int FA_HD, int FA_BM, int FA_BN, bool FA_ROPE>
FI void fa_bwd_dkv_body(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                        const float* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D,
                        float* __restrict__ dK, float* __restrict__ dV,
                        int S, int H, int Hkv, int G, int acc_k, int acc_v, int do_k, int do_v,
                        int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 8;
  constexpr int FA_WARPS = FA_BN / 16;
  constexpr int FA_THREADS = FA_WARPS * 32;
  constexpr int FA_MT = FA_BM / 8;
  constexpr int FA_KT = FA_BM / 16;
  constexpr int FA_DT = FA_HD / 8;

  __align__(16) __shared__ fa_u16 Ks[FA_BN][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Vs[FA_BN][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 Qs[FA_BM][FA_HD_PAD];
  __align__(16) __shared__ fa_u16 dOs[FA_BM][FA_HD_PAD];
  __shared__ float lse_s[FA_BM];
  __shared__ float d_s[FA_BM];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int k0 = blockIdx.x * FA_BN;
  const int hki = blockIdx.y;
  const int bi = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16;

  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, FA_THREADS>(invf_s, invf_g, lbase);
    __syncthreads();
    fa_load_bf16_rope<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
  } else {
    fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Ks, k_ptr, k0, S, kv_stride);
  }
  fa_load_bf16<FA_BN, FA_HD, FA_HD_PAD, FA_THREADS>(Vs, v_ptr, k0, S, kv_stride);

  float dk_acc[FA_DT][4];
  float dv_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    dk_acc[dt][0] = 0.f; dk_acc[dt][1] = 0.f; dk_acc[dt][2] = 0.f; dk_acc[dt][3] = 0.f;
    dv_acc[dt][0] = 0.f; dv_acc[dt][1] = 0.f; dv_acc[dt][2] = 0.f; dv_acc[dt][3] = 0.f;
  }

  const float scale = rsqrtf((float)FA_HD);
  const float scale_log2 = scale * 1.4426950408889634f;
  const int gk0 = k0 + r0 + g;
  const int gk1 = gk0 + 8;
  const int q0_start = (k0 / FA_BM) * FA_BM;

  for (int jg = 0; jg < G; ++jg) {
    const int hi = hki * G + jg;
    const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
    const float* do_ptr = dO + (i64)bi * S * q_stride + (i64)hi * FA_HD;
    const float* lse_ptr = LSE + (i64)(bi * H + hi) * S;
    const float* d_ptr = D + (i64)(bi * H + hi) * S;

    for (int q0 = q0_start; q0 < S; q0 += FA_BM) {
      if (FA_ROPE) {
        fa_load_bf16_rope<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
      } else {
        fa_load_bf16<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(Qs, q_ptr, q0, S, q_stride);
      }
      fa_load_bf16<FA_BM, FA_HD, FA_HD_PAD, FA_THREADS>(dOs, do_ptr, q0, S, q_stride);
      for (int i = tid; i < FA_BM; i += FA_THREADS) {
        const int gq = q0 + i;
        lse_s[i] = (gq < S) ? lse_ptr[gq] : 0.f;
        d_s[i] = (gq < S) ? d_ptr[gq] : 0.f;
      }
      __syncthreads();

      // S_t = K Q^T (FA_BN x FA_BM)
      float st_acc[FA_MT][4];
#pragma unroll
      for (int mt = 0; mt < FA_MT; ++mt) {
        st_acc[mt][0] = 0.f; st_acc[mt][1] = 0.f; st_acc[mt][2] = 0.f; st_acc[mt][3] = 0.f;
      }
#pragma unroll
      for (int d = 0; d < FA_HD; d += 16) {
        unsigned ak[4];
        fa_ldm_x4(ak, &Ks[r0 + (lane & 15)][d + ((lane >> 4) << 3)]);
#pragma unroll
        for (int mt = 0; mt < FA_MT; ++mt) {
          unsigned bq[2];
          fa_ldm_x2(bq, &Qs[mt * 8 + (lane & 7)][d + (((lane >> 3) & 1) << 3)]);
          fa_mma_bf16(st_acc[mt], ak, bq);
        }
      }

      const bool is_full = (q0 >= k0 + FA_BN - 1) && (q0 + FA_BM <= S);
      unsigned p_pack[FA_KT][4];
      if (is_full) {
#pragma unroll
        for (int kt = 0; kt < FA_KT; ++kt) {
          const int m0 = 2 * kt, m1 = 2 * kt + 1;
          const float l0e = lse_s[m0 * 8 + 2 * t], l0o = lse_s[m0 * 8 + 2 * t + 1];
          const float l1e = lse_s[m1 * 8 + 2 * t], l1o = lse_s[m1 * 8 + 2 * t + 1];
          p_pack[kt][0] = fa_pack_bf16(fa_exp2f(st_acc[m0][0] * scale_log2 - l0e), fa_exp2f(st_acc[m0][1] * scale_log2 - l0o));
          p_pack[kt][1] = fa_pack_bf16(fa_exp2f(st_acc[m0][2] * scale_log2 - l0e), fa_exp2f(st_acc[m0][3] * scale_log2 - l0o));
          p_pack[kt][2] = fa_pack_bf16(fa_exp2f(st_acc[m1][0] * scale_log2 - l1e), fa_exp2f(st_acc[m1][1] * scale_log2 - l1o));
          p_pack[kt][3] = fa_pack_bf16(fa_exp2f(st_acc[m1][2] * scale_log2 - l1e), fa_exp2f(st_acc[m1][3] * scale_log2 - l1o));
        }
      } else {
#pragma unroll
        for (int kt = 0; kt < FA_KT; ++kt) {
          const int m0 = 2 * kt, m1 = 2 * kt + 1;
          const int qe0 = q0 + m0 * 8 + 2 * t, qo0 = qe0 + 1;
          const int qe1 = q0 + m1 * 8 + 2 * t, qo1 = qe1 + 1;
          const float l0e = lse_s[m0 * 8 + 2 * t], l0o = lse_s[m0 * 8 + 2 * t + 1];
          const float l1e = lse_s[m1 * 8 + 2 * t], l1o = lse_s[m1 * 8 + 2 * t + 1];
          const float p00 = (gk0 <= qe0 && qe0 < S && gk0 < S) ? fa_exp2f(st_acc[m0][0] * scale_log2 - l0e) : 0.f;
          const float p01 = (gk0 <= qo0 && qo0 < S && gk0 < S) ? fa_exp2f(st_acc[m0][1] * scale_log2 - l0o) : 0.f;
          const float p02 = (gk1 <= qe0 && qe0 < S && gk1 < S) ? fa_exp2f(st_acc[m0][2] * scale_log2 - l0e) : 0.f;
          const float p03 = (gk1 <= qo0 && qo0 < S && gk1 < S) ? fa_exp2f(st_acc[m0][3] * scale_log2 - l0o) : 0.f;
          const float p10 = (gk0 <= qe1 && qe1 < S && gk0 < S) ? fa_exp2f(st_acc[m1][0] * scale_log2 - l1e) : 0.f;
          const float p11 = (gk0 <= qo1 && qo1 < S && gk0 < S) ? fa_exp2f(st_acc[m1][1] * scale_log2 - l1o) : 0.f;
          const float p12 = (gk1 <= qe1 && qe1 < S && gk1 < S) ? fa_exp2f(st_acc[m1][2] * scale_log2 - l1e) : 0.f;
          const float p13 = (gk1 <= qo1 && qo1 < S && gk1 < S) ? fa_exp2f(st_acc[m1][3] * scale_log2 - l1o) : 0.f;
          p_pack[kt][0] = fa_pack_bf16(p00, p01);
          p_pack[kt][1] = fa_pack_bf16(p02, p03);
          p_pack[kt][2] = fa_pack_bf16(p10, p11);
          p_pack[kt][3] = fa_pack_bf16(p12, p13);
        }
      }

      if (do_v) {
#pragma unroll
        for (int kt = 0; kt < FA_KT; ++kt) {
#pragma unroll
          for (int dt = 0; dt < FA_DT; ++dt) {
            unsigned bo[2];
            fa_ldm_x2_t(bo, &dOs[kt * 16 + (lane & 15)][dt * 8]);
            fa_mma_bf16(dv_acc[dt], p_pack[kt], bo);
          }
        }
      }

      if (do_k) {
        // dP_t = V dO^T (FA_BN x FA_BM)
        float dpt_acc[FA_MT][4];
#pragma unroll
        for (int mt = 0; mt < FA_MT; ++mt) {
          dpt_acc[mt][0] = 0.f; dpt_acc[mt][1] = 0.f; dpt_acc[mt][2] = 0.f; dpt_acc[mt][3] = 0.f;
        }
#pragma unroll
        for (int d = 0; d < FA_HD; d += 16) {
          unsigned av[4];
          fa_ldm_x4(av, &Vs[r0 + (lane & 15)][d + ((lane >> 4) << 3)]);
#pragma unroll
          for (int mt = 0; mt < FA_MT; ++mt) {
            unsigned bo[2];
            fa_ldm_x2(bo, &dOs[mt * 8 + (lane & 7)][d + (((lane >> 3) & 1) << 3)]);
            fa_mma_bf16(dpt_acc[mt], av, bo);
          }
        }
        unsigned ds_pack[FA_KT][4];
#pragma unroll
        for (int kt = 0; kt < FA_KT; ++kt) {
          const int m0 = 2 * kt, m1 = 2 * kt + 1;
          const float d0e = d_s[m0 * 8 + 2 * t], d0o = d_s[m0 * 8 + 2 * t + 1];
          const float d1e = d_s[m1 * 8 + 2 * t], d1o = d_s[m1 * 8 + 2 * t + 1];
          float p00, p01, p02, p03, p10, p11, p12, p13;
          fa_unpack_bf16(p_pack[kt][0], p00, p01);
          fa_unpack_bf16(p_pack[kt][1], p02, p03);
          fa_unpack_bf16(p_pack[kt][2], p10, p11);
          fa_unpack_bf16(p_pack[kt][3], p12, p13);
          ds_pack[kt][0] = fa_pack_bf16(p00 * (dpt_acc[m0][0] - d0e), p01 * (dpt_acc[m0][1] - d0o));
          ds_pack[kt][1] = fa_pack_bf16(p02 * (dpt_acc[m0][2] - d0e), p03 * (dpt_acc[m0][3] - d0o));
          ds_pack[kt][2] = fa_pack_bf16(p10 * (dpt_acc[m1][0] - d1e), p11 * (dpt_acc[m1][1] - d1o));
          ds_pack[kt][3] = fa_pack_bf16(p12 * (dpt_acc[m1][2] - d1e), p13 * (dpt_acc[m1][3] - d1o));
        }
#pragma unroll
        for (int kt = 0; kt < FA_KT; ++kt) {
#pragma unroll
          for (int dt = 0; dt < FA_DT; ++dt) {
            unsigned bq[2];
            fa_ldm_x2_t(bq, &Qs[kt * 16 + (lane & 15)][dt * 8]);
            fa_mma_bf16(dk_acc[dt], ds_pack[kt], bq);
          }
        }
      }
      __syncthreads();
    }
  }

  if (do_v) {
    float* dv_ptr = dV + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      const int d = dt * 8 + 2 * t;
      if (gk0 < S) {
        float2* dst = reinterpret_cast<float2*>(dv_ptr + (i64)gk0 * kv_stride + d);
        float2 v0 = {dv_acc[dt][0], dv_acc[dt][1]};
        if (acc_v) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
        *dst = v0;
      }
      if (gk1 < S) {
        float2* dst = reinterpret_cast<float2*>(dv_ptr + (i64)gk1 * kv_stride + d);
        float2 v1 = {dv_acc[dt][2], dv_acc[dt][3]};
        if (acc_v) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
        *dst = v1;
      }
    }
  }
  if (do_k) {
    float* dk_ptr = dK + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      const int d = dt * 8 + 2 * t;
      if (gk0 < S) {
        float2* dst = reinterpret_cast<float2*>(dk_ptr + (i64)gk0 * kv_stride + d);
        float2 v0 = {dk_acc[dt][0] * scale, dk_acc[dt][1] * scale};
        if (FA_ROPE) v0 = fa_unrope_pair(v0, gk0 + pos0, invf_s[d >> 1]);
        if (acc_k) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
        *dst = v0;
      }
      if (gk1 < S) {
        float2* dst = reinterpret_cast<float2*>(dk_ptr + (i64)gk1 * kv_stride + d);
        float2 v1 = {dk_acc[dt][2] * scale, dk_acc[dt][3] * scale};
        if (FA_ROPE) v1 = fa_unrope_pair(v1, gk1 + pos0, invf_s[d >> 1]);
        if (acc_k) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
        *dst = v1;
      }
    }
  }
}

#define FA_FWD_ENTRY(hd, bm, bn, thr)                                                                       \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_fwd_##hd(const float* Q, const float* K, const float* V, float* O, float* LSE, int S, int H,  \
                       int Hkv, int G) {                                                                    \
    fa_fwd_body<hd, bm, bn, false>(Q, K, V, O, LSE, S, H, Hkv, G, 0, 0.f, nullptr);                         \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_fwd_r##hd(const float* Q, const float* K, const float* V, float* O, float* LSE, int S, int H, \
                        int Hkv, int G, int pos0, float lbase, const float* invf) {                         \
    fa_fwd_body<hd, bm, bn, true>(Q, K, V, O, LSE, S, H, Hkv, G, pos0, lbase, invf);                        \
  }
#define FA_DQ_ENTRY(hd, bm, bn, thr)                                                                        \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_bwd_dq_##hd(const float* Q, const float* K, const float* V, const float* dO,                  \
                          const float* LSE, const float* D, float* dQ, int S, int H, int Hkv, int G,        \
                          int acc) {                                                                        \
    fa_bwd_dq_body<hd, bm, bn, false>(Q, K, V, dO, LSE, D, dQ, S, H, Hkv, G, acc, 0, 0.f, nullptr);         \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_bwd_dq_r##hd(const float* Q, const float* K, const float* V, const float* dO,                 \
                           const float* LSE, const float* D, float* dQ, int S, int H, int Hkv, int G,       \
                           int acc, int pos0, float lbase, const float* invf) {                             \
    fa_bwd_dq_body<hd, bm, bn, true>(Q, K, V, dO, LSE, D, dQ, S, H, Hkv, G, acc, pos0, lbase, invf);        \
  }
#define FA_DKV_ENTRY(hd, bm, bn, thr)                                                                       \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_bwd_dkv_##hd(const float* Q, const float* K, const float* V, const float* dO,                 \
                           const float* LSE, const float* D, float* dK, float* dV, int S, int H, int Hkv,   \
                           int G, int acc_k, int acc_v, int do_k, int do_v) {                               \
    fa_bwd_dkv_body<hd, bm, bn, false>(Q, K, V, dO, LSE, D, dK, dV, S, H, Hkv, G, acc_k, acc_v, do_k, do_v, \
                                       0, 0.f, nullptr);                                                    \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(thr)                                                         \
      k_flash_bwd_dkv_r##hd(const float* Q, const float* K, const float* V, const float* dO,                \
                            const float* LSE, const float* D, float* dK, float* dV, int S, int H, int Hkv,  \
                            int G, int acc_k, int acc_v, int do_k, int do_v, int pos0, float lbase,         \
                            const float* invf) {                                                            \
    fa_bwd_dkv_body<hd, bm, bn, true>(Q, K, V, dO, LSE, D, dK, dV, S, H, Hkv, G, acc_k, acc_v, do_k, do_v,  \
                                      pos0, lbase, invf);                                                   \
  }

FA_FWD_ENTRY(16, 64, 64, 128)
FA_FWD_ENTRY(32, 64, 64, 128)
FA_FWD_ENTRY(64, 64, 64, 128)
FA_FWD_ENTRY(128, 64, 32, 128)

FA_DQ_ENTRY(16, 64, 64, 128)
FA_DQ_ENTRY(32, 64, 64, 128)
FA_DQ_ENTRY(64, 64, 64, 128)
FA_DQ_ENTRY(128, 32, 32, 64)

FA_DKV_ENTRY(16, 64, 64, 128)
FA_DKV_ENTRY(32, 64, 64, 128)
FA_DKV_ENTRY(64, 32, 64, 128)
FA_DKV_ENTRY(128, 32, 32, 64)

// ================================================================ 3xTF32 path (compiled always)

FI void fa_mma_3xtf32(float (&c)[4], const float (&af)[4], const float (&bf)[2]) {
  unsigned a[4], b[2], al[4], bl[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a[i] = tf32(af[i]);
    al[i] = tf32(af[i] - __uint_as_float(a[i]));
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    b[i] = tf32(bf[i]);
    bl[i] = tf32(bf[i] - __uint_as_float(b[i]));
  }
  mma_tf32(c, a, b);
  mma_tf32(c, al, b);
  mma_tf32(c, a, bl);
}

template <int FA_HD, int FA_HD_PAD>
FI void fa_load_f32_16(float (&smem)[16][FA_HD_PAD], const float* __restrict__ gmem,
                       int row0, int max_rows, int stride) {
  const int tid = threadIdx.x;
  for (int i = tid; i < 16 * FA_HD; i += 32) {
    const int r = i / FA_HD;
    const int c = i - r * FA_HD;
    const int gr = row0 + r;
    smem[r][c] = (gr < max_rows) ? gmem[(i64)gr * stride + c] : 0.f;
  }
}

template <int FA_HD, int FA_HD_PAD>
FI void fa_load_f32_16_rope(float (&smem)[16][FA_HD_PAD], const float* __restrict__ gmem,
                            int row0, int max_rows, int stride, int pos0, const float* invf_s) {
  const int tid = threadIdx.x;
  constexpr int FA_PAIRS = FA_HD / 2;
  for (int i = tid; i < 16 * FA_PAIRS; i += 32) {
    const int r = i / FA_PAIRS;
    const int pr = i - r * FA_PAIRS;
    const int gr = row0 + r;
    float y0 = 0.f, y1 = 0.f;
    if (gr < max_rows) {
      const float* src = gmem + (i64)gr * stride + pr * 2;
      const float x0 = src[0], x1 = src[1];
      float sn, cs;
      sincosf((float)(gr + pos0) * invf_s[pr], &sn, &cs);
      y0 = x0 * cs - x1 * sn;
      y1 = x0 * sn + x1 * cs;
    }
    smem[r][pr * 2] = y0;
    smem[r][pr * 2 + 1] = y1;
  }
}

template <int FA_HD, bool FA_ROPE>
FI void fa_fwd_exact_body(const float* __restrict__ Q, const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O,
                          float* __restrict__ LSE, int S, int H, int Hkv, int G,
                          int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 4;
  constexpr int FA_DT = FA_HD / 8;
  __shared__ float Qs[16][FA_HD_PAD];
  __shared__ float Ks[16][FA_HD_PAD];
  __shared__ float Vs[16][FA_HD_PAD];
  __shared__ float Ps[16][20];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int q0 = blockIdx.x * 16;
  const int hi = blockIdx.y;
  const int bi = blockIdx.z;
  const int hki = hi / G;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  float* o_ptr = O + (i64)bi * S * q_stride + (i64)hi * FA_HD;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, 32>(invf_s, invf_g, lbase);
    __syncwarp();
    fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
  } else {
    fa_load_f32_16<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride);
  }
  float o_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
  }
  float m0 = -3.0e38f, m1 = -3.0e38f;
  float l0 = 0.f, l1 = 0.f;
  const float scale = rsqrtf((float)FA_HD);
  const int gq0 = q0 + g;
  const int gq1 = gq0 + 8;
  const int q_max = min(S - 1, q0 + 15);

  for (int k0 = 0; k0 <= q_max; k0 += 16) {
    if (FA_ROPE) {
      fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
    } else {
      fa_load_f32_16<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride);
    }
    fa_load_f32_16<FA_HD, FA_HD_PAD>(Vs, v_ptr, k0, S, kv_stride);
    __syncwarp();

    float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int d = 0; d < FA_HD; d += 8) {
      float af[4] = {Qs[g][d + t], Qs[g + 8][d + t], Qs[g][d + t + 4], Qs[g + 8][d + t + 4]};
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float bf[2] = {Ks[nt * 8 + g][d + t], Ks[nt * 8 + g][d + t + 4]};
        fa_mma_3xtf32(s_acc[nt], af, bf);
      }
    }
    float mt0 = -3.0e38f, mt1 = -3.0e38f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int ke = k0 + nt * 8 + 2 * t, ko = ke + 1;
      s_acc[nt][0] = (ke <= gq0 && ke < S) ? s_acc[nt][0] * scale : -3.0e38f;
      s_acc[nt][1] = (ko <= gq0 && ko < S) ? s_acc[nt][1] * scale : -3.0e38f;
      s_acc[nt][2] = (ke <= gq1 && ke < S) ? s_acc[nt][2] * scale : -3.0e38f;
      s_acc[nt][3] = (ko <= gq1 && ko < S) ? s_acc[nt][3] * scale : -3.0e38f;
      mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
    const float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
    const float al0 = (k0 == 0) ? 0.f : expf(m0 - mn0);
    const float al1 = (k0 == 0) ? 0.f : expf(m1 - mn1);
    m0 = mn0; m1 = mn1;
    l0 *= al0; l1 *= al1;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
      o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = nt * 8 + 2 * t;
      const int ke = k0 + c, ko = ke + 1;
      const float p00 = (ke <= gq0 && ke < S) ? expf(s_acc[nt][0] - m0) : 0.f;
      const float p01 = (ko <= gq0 && ko < S) ? expf(s_acc[nt][1] - m0) : 0.f;
      const float p02 = (ke <= gq1 && ke < S) ? expf(s_acc[nt][2] - m1) : 0.f;
      const float p03 = (ko <= gq1 && ko < S) ? expf(s_acc[nt][3] - m1) : 0.f;
      l0 += p00 + p01;
      l1 += p02 + p03;
      Ps[g][c] = p00; Ps[g][c + 1] = p01;
      Ps[g + 8][c] = p02; Ps[g + 8][c + 1] = p03;
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
      float af[4] = {Ps[g][k + t], Ps[g + 8][k + t], Ps[g][k + t + 4], Ps[g + 8][k + t + 4]};
#pragma unroll
      for (int dt = 0; dt < FA_DT; ++dt) {
        float bf[2] = {Vs[k + t][dt * 8 + g], Vs[k + t + 4][dt * 8 + g]};
        fa_mma_3xtf32(o_acc[dt], af, bf);
      }
    }
    __syncwarp();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float inv0 = (gq0 < S && l0 > 0.f) ? (1.f / l0) : 0.f;
  const float inv1 = (gq1 < S && l1 > 0.f) ? (1.f / l1) : 0.f;
  if (LSE && t == 0) {
    float* lse_p = LSE + (i64)(bi * H + hi) * S;
    if (gq0 < S) lse_p[gq0] = m0 + logf(l0);
    if (gq1 < S) lse_p[gq1] = m1 + logf(l1);
  }
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    const int d = dt * 8 + 2 * t;
    if (gq0 < S) {
      float2 v0 = {o_acc[dt][0] * inv0, o_acc[dt][1] * inv0};
      *reinterpret_cast<float2*>(o_ptr + (i64)gq0 * q_stride + d) = v0;
    }
    if (gq1 < S) {
      float2 v1 = {o_acc[dt][2] * inv1, o_acc[dt][3] * inv1};
      *reinterpret_cast<float2*>(o_ptr + (i64)gq1 * q_stride + d) = v1;
    }
  }
}

template <int FA_HD, bool FA_ROPE>
FI void fa_bwd_dq_exact_body(const float* __restrict__ Q, const float* __restrict__ K,
                             const float* __restrict__ V, const float* __restrict__ dO,
                             const float* __restrict__ LSE, const float* __restrict__ D,
                             float* __restrict__ dQ, int S, int H, int Hkv, int G, int acc,
                             int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 4;
  constexpr int FA_DT = FA_HD / 8;
  __shared__ float Qs[16][FA_HD_PAD];
  __shared__ float dOs[16][FA_HD_PAD];
  __shared__ float Ks[16][FA_HD_PAD];
  __shared__ float Vs[16][FA_HD_PAD];
  __shared__ float DSs[16][20];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int q0 = blockIdx.x * 16;
  const int hi = blockIdx.y;
  const int bi = blockIdx.z;
  const int hki = hi / G;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* do_ptr = dO + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  float* dq_ptr = dQ + (i64)bi * S * q_stride + (i64)hi * FA_HD;
  const i64 lse_off = (i64)(bi * H + hi) * S;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, 32>(invf_s, invf_g, lbase);
    __syncwarp();
    fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
  } else {
    fa_load_f32_16<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride);
  }
  fa_load_f32_16<FA_HD, FA_HD_PAD>(dOs, do_ptr, q0, S, q_stride);
  const int gq0 = q0 + g, gq1 = gq0 + 8;
  const float lse0 = (gq0 < S) ? LSE[lse_off + gq0] : 0.f;
  const float lse1 = (gq1 < S) ? LSE[lse_off + gq1] : 0.f;
  const float d0 = (gq0 < S) ? D[lse_off + gq0] : 0.f;
  const float d1 = (gq1 < S) ? D[lse_off + gq1] : 0.f;
  const float scale = rsqrtf((float)FA_HD);
  const int q_max = min(S - 1, q0 + 15);

  float dq_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    dq_acc[dt][0] = 0.f; dq_acc[dt][1] = 0.f; dq_acc[dt][2] = 0.f; dq_acc[dt][3] = 0.f;
  }

  for (int k0 = 0; k0 <= q_max; k0 += 16) {
    if (FA_ROPE) {
      fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
    } else {
      fa_load_f32_16<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride);
    }
    fa_load_f32_16<FA_HD, FA_HD_PAD>(Vs, v_ptr, k0, S, kv_stride);
    __syncwarp();
    float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float dp_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int d = 0; d < FA_HD; d += 8) {
      float aq[4] = {Qs[g][d + t], Qs[g + 8][d + t], Qs[g][d + t + 4], Qs[g + 8][d + t + 4]};
      float ao[4] = {dOs[g][d + t], dOs[g + 8][d + t], dOs[g][d + t + 4], dOs[g + 8][d + t + 4]};
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float bk[2] = {Ks[nt * 8 + g][d + t], Ks[nt * 8 + g][d + t + 4]};
        float bv[2] = {Vs[nt * 8 + g][d + t], Vs[nt * 8 + g][d + t + 4]};
        fa_mma_3xtf32(s_acc[nt], aq, bk);
        fa_mma_3xtf32(dp_acc[nt], ao, bv);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = nt * 8 + 2 * t;
      const int ke = k0 + c, ko = ke + 1;
      const float p00 = (ke <= gq0 && ke < S) ? expf(s_acc[nt][0] * scale - lse0) : 0.f;
      const float p01 = (ko <= gq0 && ko < S) ? expf(s_acc[nt][1] * scale - lse0) : 0.f;
      const float p02 = (ke <= gq1 && ke < S) ? expf(s_acc[nt][2] * scale - lse1) : 0.f;
      const float p03 = (ko <= gq1 && ko < S) ? expf(s_acc[nt][3] * scale - lse1) : 0.f;
      DSs[g][c] = p00 * (dp_acc[nt][0] - d0);
      DSs[g][c + 1] = p01 * (dp_acc[nt][1] - d0);
      DSs[g + 8][c] = p02 * (dp_acc[nt][2] - d1);
      DSs[g + 8][c + 1] = p03 * (dp_acc[nt][3] - d1);
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
      float af[4] = {DSs[g][k + t], DSs[g + 8][k + t], DSs[g][k + t + 4], DSs[g + 8][k + t + 4]};
#pragma unroll
      for (int dt = 0; dt < FA_DT; ++dt) {
        float bf[2] = {Ks[k + t][dt * 8 + g], Ks[k + t + 4][dt * 8 + g]};
        fa_mma_3xtf32(dq_acc[dt], af, bf);
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    const int d = dt * 8 + 2 * t;
    if (gq0 < S) {
      float2* dst = reinterpret_cast<float2*>(dq_ptr + (i64)gq0 * q_stride + d);
      float2 v0 = {dq_acc[dt][0] * scale, dq_acc[dt][1] * scale};
      if (FA_ROPE) v0 = fa_unrope_pair(v0, gq0 + pos0, invf_s[d >> 1]);
      if (acc) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
      *dst = v0;
    }
    if (gq1 < S) {
      float2* dst = reinterpret_cast<float2*>(dq_ptr + (i64)gq1 * q_stride + d);
      float2 v1 = {dq_acc[dt][2] * scale, dq_acc[dt][3] * scale};
      if (FA_ROPE) v1 = fa_unrope_pair(v1, gq1 + pos0, invf_s[d >> 1]);
      if (acc) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
      *dst = v1;
    }
  }
}

template <int FA_HD, bool FA_ROPE>
FI void fa_bwd_dkv_exact_body(const float* __restrict__ Q, const float* __restrict__ K,
                              const float* __restrict__ V, const float* __restrict__ dO,
                              const float* __restrict__ LSE, const float* __restrict__ D,
                              float* __restrict__ dK, float* __restrict__ dV,
                              int S, int H, int Hkv, int G, int acc_k, int acc_v, int do_k, int do_v,
                              int pos0, float lbase, const float* __restrict__ invf_g) {
  constexpr int FA_HD_PAD = FA_HD + 4;
  constexpr int FA_DT = FA_HD / 8;
  __shared__ float Ks[16][FA_HD_PAD];
  __shared__ float Vs[16][FA_HD_PAD];
  __shared__ float Qs[16][FA_HD_PAD];
  __shared__ float dOs[16][FA_HD_PAD];
  __shared__ float Ps[16][20];
  __shared__ float DSs[16][20];
  __shared__ float lse_s[16];
  __shared__ float d_s[16];
  __shared__ float invf_s[FA_ROPE ? (FA_HD / 2) : 1];

  const int k0 = blockIdx.x * 16;
  const int hki = blockIdx.y;
  const int bi = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_stride = H * FA_HD;
  const int kv_stride = Hkv * FA_HD;
  const float* k_ptr = K + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
  const float* v_ptr = V + (i64)bi * S * kv_stride + (i64)hki * FA_HD;

  if (FA_ROPE) {
    fa_init_invf<FA_HD, 32>(invf_s, invf_g, lbase);
    __syncwarp();
    fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride, pos0, invf_s);
  } else {
    fa_load_f32_16<FA_HD, FA_HD_PAD>(Ks, k_ptr, k0, S, kv_stride);
  }
  fa_load_f32_16<FA_HD, FA_HD_PAD>(Vs, v_ptr, k0, S, kv_stride);

  float dk_acc[FA_DT][4];
  float dv_acc[FA_DT][4];
#pragma unroll
  for (int dt = 0; dt < FA_DT; ++dt) {
    dk_acc[dt][0] = 0.f; dk_acc[dt][1] = 0.f; dk_acc[dt][2] = 0.f; dk_acc[dt][3] = 0.f;
    dv_acc[dt][0] = 0.f; dv_acc[dt][1] = 0.f; dv_acc[dt][2] = 0.f; dv_acc[dt][3] = 0.f;
  }
  const float scale = rsqrtf((float)FA_HD);
  const int gk0 = k0 + g, gk1 = gk0 + 8;

  for (int jg = 0; jg < G; ++jg) {
    const int hi = hki * G + jg;
    const float* q_ptr = Q + (i64)bi * S * q_stride + (i64)hi * FA_HD;
    const float* do_ptr = dO + (i64)bi * S * q_stride + (i64)hi * FA_HD;
    const float* lse_ptr = LSE + (i64)(bi * H + hi) * S;
    const float* d_ptr = D + (i64)(bi * H + hi) * S;

    for (int q0 = k0; q0 < S; q0 += 16) {
      if (FA_ROPE) {
        fa_load_f32_16_rope<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride, pos0, invf_s);
      } else {
        fa_load_f32_16<FA_HD, FA_HD_PAD>(Qs, q_ptr, q0, S, q_stride);
      }
      fa_load_f32_16<FA_HD, FA_HD_PAD>(dOs, do_ptr, q0, S, q_stride);
      if (lane < 16) {
        const int gq = q0 + lane;
        lse_s[lane] = (gq < S) ? lse_ptr[gq] : 0.f;
        d_s[lane] = (gq < S) ? d_ptr[gq] : 0.f;
      }
      __syncwarp();
      float st_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float dpt_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      for (int d = 0; d < FA_HD; d += 8) {
        float ak[4] = {Ks[g][d + t], Ks[g + 8][d + t], Ks[g][d + t + 4], Ks[g + 8][d + t + 4]};
        float av[4] = {Vs[g][d + t], Vs[g + 8][d + t], Vs[g][d + t + 4], Vs[g + 8][d + t + 4]};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          float bq[2] = {Qs[mt * 8 + g][d + t], Qs[mt * 8 + g][d + t + 4]};
          float bo[2] = {dOs[mt * 8 + g][d + t], dOs[mt * 8 + g][d + t + 4]};
          fa_mma_3xtf32(st_acc[mt], ak, bq);
          fa_mma_3xtf32(dpt_acc[mt], av, bo);
        }
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int c = mt * 8 + 2 * t;
        const int qe = q0 + c, qo = qe + 1;
        const float le = lse_s[c], lo = lse_s[c + 1];
        const float de = d_s[c], do_ = d_s[c + 1];
        const float p00 = (gk0 <= qe && qe < S && gk0 < S) ? expf(st_acc[mt][0] * scale - le) : 0.f;
        const float p01 = (gk0 <= qo && qo < S && gk0 < S) ? expf(st_acc[mt][1] * scale - lo) : 0.f;
        const float p02 = (gk1 <= qe && qe < S && gk1 < S) ? expf(st_acc[mt][2] * scale - le) : 0.f;
        const float p03 = (gk1 <= qo && qo < S && gk1 < S) ? expf(st_acc[mt][3] * scale - lo) : 0.f;
        Ps[g][c] = p00; Ps[g][c + 1] = p01;
        Ps[g + 8][c] = p02; Ps[g + 8][c + 1] = p03;
        DSs[g][c] = p00 * (dpt_acc[mt][0] - de);
        DSs[g][c + 1] = p01 * (dpt_acc[mt][1] - do_);
        DSs[g + 8][c] = p02 * (dpt_acc[mt][2] - de);
        DSs[g + 8][c + 1] = p03 * (dpt_acc[mt][3] - do_);
      }
      __syncwarp();
      if (do_v) {
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
          float ap[4] = {Ps[g][k + t], Ps[g + 8][k + t], Ps[g][k + t + 4], Ps[g + 8][k + t + 4]};
#pragma unroll
          for (int dt = 0; dt < FA_DT; ++dt) {
            float bo[2] = {dOs[k + t][dt * 8 + g], dOs[k + t + 4][dt * 8 + g]};
            fa_mma_3xtf32(dv_acc[dt], ap, bo);
          }
        }
      }
      if (do_k) {
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
          float ads[4] = {DSs[g][k + t], DSs[g + 8][k + t], DSs[g][k + t + 4], DSs[g + 8][k + t + 4]};
#pragma unroll
          for (int dt = 0; dt < FA_DT; ++dt) {
            float bq[2] = {Qs[k + t][dt * 8 + g], Qs[k + t + 4][dt * 8 + g]};
            fa_mma_3xtf32(dk_acc[dt], ads, bq);
          }
        }
      }
      __syncwarp();
    }
  }

  if (do_v) {
    float* dv_ptr = dV + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      const int d = dt * 8 + 2 * t;
      if (gk0 < S) {
        float2* dst = reinterpret_cast<float2*>(dv_ptr + (i64)gk0 * kv_stride + d);
        float2 v0 = {dv_acc[dt][0], dv_acc[dt][1]};
        if (acc_v) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
        *dst = v0;
      }
      if (gk1 < S) {
        float2* dst = reinterpret_cast<float2*>(dv_ptr + (i64)gk1 * kv_stride + d);
        float2 v1 = {dv_acc[dt][2], dv_acc[dt][3]};
        if (acc_v) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
        *dst = v1;
      }
    }
  }
  if (do_k) {
    float* dk_ptr = dK + (i64)bi * S * kv_stride + (i64)hki * FA_HD;
#pragma unroll
    for (int dt = 0; dt < FA_DT; ++dt) {
      const int d = dt * 8 + 2 * t;
      if (gk0 < S) {
        float2* dst = reinterpret_cast<float2*>(dk_ptr + (i64)gk0 * kv_stride + d);
        float2 v0 = {dk_acc[dt][0] * scale, dk_acc[dt][1] * scale};
        if (FA_ROPE) v0 = fa_unrope_pair(v0, gk0 + pos0, invf_s[d >> 1]);
        if (acc_k) { float2 old = *dst; v0.x += old.x; v0.y += old.y; }
        *dst = v0;
      }
      if (gk1 < S) {
        float2* dst = reinterpret_cast<float2*>(dk_ptr + (i64)gk1 * kv_stride + d);
        float2 v1 = {dk_acc[dt][2] * scale, dk_acc[dt][3] * scale};
        if (FA_ROPE) v1 = fa_unrope_pair(v1, gk1 + pos0, invf_s[d >> 1]);
        if (acc_k) { float2 old = *dst; v1.x += old.x; v1.y += old.y; }
        *dst = v1;
      }
    }
  }
}

#define FA_EXACT_ENTRY(hd)                                                                                  \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_fwd_x##hd(const float* Q, const float* K, const float* V, float* O, float* LSE, int S,        \
                        int H, int Hkv, int G) {                                                            \
    fa_fwd_exact_body<hd, false>(Q, K, V, O, LSE, S, H, Hkv, G, 0, 0.f, nullptr);                           \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_fwd_xr##hd(const float* Q, const float* K, const float* V, float* O, float* LSE, int S,       \
                         int H, int Hkv, int G, int pos0, float lbase, const float* invf) {                 \
    fa_fwd_exact_body<hd, true>(Q, K, V, O, LSE, S, H, Hkv, G, pos0, lbase, invf);                          \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_bwd_dq_x##hd(const float* Q, const float* K, const float* V, const float* dO,                 \
                           const float* LSE, const float* D, float* dQ, int S, int H, int Hkv, int G,       \
                           int acc) {                                                                       \
    fa_bwd_dq_exact_body<hd, false>(Q, K, V, dO, LSE, D, dQ, S, H, Hkv, G, acc, 0, 0.f, nullptr);           \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_bwd_dq_xr##hd(const float* Q, const float* K, const float* V, const float* dO,                \
                            const float* LSE, const float* D, float* dQ, int S, int H, int Hkv, int G,      \
                            int acc, int pos0, float lbase, const float* invf) {                            \
    fa_bwd_dq_exact_body<hd, true>(Q, K, V, dO, LSE, D, dQ, S, H, Hkv, G, acc, pos0, lbase, invf);          \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_bwd_dkv_x##hd(const float* Q, const float* K, const float* V, const float* dO,                \
                            const float* LSE, const float* D, float* dK, float* dV, int S, int H, int Hkv,  \
                            int G, int acc_k, int acc_v, int do_k, int do_v) {                              \
    fa_bwd_dkv_exact_body<hd, false>(Q, K, V, dO, LSE, D, dK, dV, S, H, Hkv, G, acc_k, acc_v, do_k, do_v,   \
                                     0, 0.f, nullptr);                                                      \
  }                                                                                                         \
  extern "C" __global__ void __launch_bounds__(32)                                                          \
      k_flash_bwd_dkv_xr##hd(const float* Q, const float* K, const float* V, const float* dO,               \
                             const float* LSE, const float* D, float* dK, float* dV, int S, int H, int Hkv, \
                             int G, int acc_k, int acc_v, int do_k, int do_v, int pos0, float lbase,        \
                             const float* invf) {                                                           \
    fa_bwd_dkv_exact_body<hd, true>(Q, K, V, dO, LSE, D, dK, dV, S, H, Hkv, G, acc_k, acc_v, do_k, do_v,    \
                                    pos0, lbase, invf);                                                     \
  }

FA_EXACT_ENTRY(16)
FA_EXACT_ENTRY(32)
FA_EXACT_ENTRY(64)
FA_EXACT_ENTRY(128)
"#;
