//! CUDA source of the training kernels (compiled once with NVRTC).
//!
//! All tensors are fp32 row-major matrices.  Two GEMM families run on the tensor
//! cores with fp32 accumulation: `k_gemm_*` in TF32 (10-bit mantissa, like PyTorch
//! with `allow_tf32`; 3xTF32 with GEMM3X; also the frozen Q4_0 / codebook B operands)
//! and `k_hgemm_*` in bf16 (8-bit mantissa, like PyTorch autocast; split-K partial
//! sums added by `k_splitk_reduce`).  `Dev` picks one; see `Dev::set_gemm_bf16`.

pub const SRC: &str = r#"
typedef unsigned long long u64;
typedef long long i64;
#define FI __device__ __forceinline__

FI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
FI float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// sum over the block (blockDim.x a multiple of 32, at most 1024); all threads get it
FI float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = lane < nw ? red[lane] : 0.f;
  return warp_sum(t);
}
FI float block_max(float v, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = lane < nw ? red[lane] : -3.0e38f;
  return warp_max(t);
}

// ---------------------------------------------------------------- GEMM
// C[z] = alpha op(A[z]) op(B[z]) + beta C[z]; M x N, inner K.
// A(m, k) = A[m lda + k] (AK) or A[k lda + m];  B(k, n) = B[n ldb + k] (BK) or B[k ldb + n].
// Batch z = zo zi_n + zi: operand offset zo so + (zi / div) si (C: zo so + zi si).
#define BM 64
#define BN 64
#define BKK 16
#define LDS (BKK + 4)
FI unsigned tf32(float x) {
  unsigned u;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
  return u;
}
#ifndef GEMM3X
#define GEMM3X 0
#endif
FI void mma_tf32(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// element (row, col) of a GGUF Q4_0 matrix with ld columns: blocks of 32 = fp16
// scale + 16 bytes (element j < 16: low nibble of byte j, else high nibble of j - 16)
FI float q4val(const unsigned char* W, int row, int col, int ld) {
  const unsigned char* blk = W + ((u64)row * (ld >> 5) + (col >> 5)) * 18;
  float d;
  asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(*(const unsigned short*)blk));
  const int j = col & 31;
  const unsigned q = blk[2 + (j & 15)];
  return ((float)(j < 16 ? q & 15u : q >> 4) - 8.f) * d;
}
// codebook matrix: W[row][col] = scale[row][col / gs] cb[code[row][col]] (codes u8
// row-major, scales f32 [rows][ld / gs])
FI float wqval(const unsigned char* codes, const float* sc, const float* cb, int gs, int row, int col, int ld) {
  return sc[(u64)row * (ld / gs) + col / gs] * cb[codes[(u64)row * ld + col]];
}
// BQ = 1: B is a frozen GGUF Q4_0 weight W (out x in, ldb = in): B(k, n) = W[n][k]
// with BK, W[k][n] without.  BQ = 2: B is a codebook matrix (codes; scales, codebook
// and group size passed in b_so, b_si, b_div).
template <bool AK, bool BK, int BQ = 0>
FI void gemm_body(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
                  int lda, int ldb, int ldc, i64 a_so, i64 a_si, int a_div, i64 b_so, i64 b_si, int b_div, i64 c_so,
                  i64 c_si, int zin, float alpha, float beta) {
  __shared__ float As[BM][LDS];
  __shared__ float Bs[BN][LDS];
  const int z = blockIdx.z, zo = z / zin, zi = z - zo * zin;
  A += zo * a_so + (i64)(zi / a_div) * a_si;
  if (!BQ) B += zo * b_so + (i64)(zi / b_div) * b_si;
  C += zo * c_so + (i64)zi * c_si;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  float ra[8], rb[8];
  auto load = [&](int k0) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx = p * 128 + tid;
      int m, k;
      if (AK) { m = idx >> 4; k = idx & 15; } else { k = idx >> 6; m = idx & 63; }
      const int gm = m0 + m, gk = k0 + k;
      ra[p] = (gm < M && gk < K) ? (AK ? A[(i64)gm * lda + gk] : A[(i64)gk * lda + gm]) : 0.f;
      int n, kb;
      if (BK) { n = idx >> 4; kb = idx & 15; } else { kb = idx >> 6; n = idx & 63; }
      const int gn = n0 + n, gkb = k0 + kb;
      if (BQ == 1)
        rb[p] = (gn < N && gkb < K) ? (BK ? q4val((const unsigned char*)B, gn, gkb, ldb) : q4val((const unsigned char*)B, gkb, gn, ldb)) : 0.f;
      else if (BQ == 2)
        rb[p] = (gn < N && gkb < K) ? (BK ? wqval((const unsigned char*)B, (const float*)b_so, (const float*)b_si, b_div, gn, gkb, ldb)
                                          : wqval((const unsigned char*)B, (const float*)b_so, (const float*)b_si, b_div, gkb, gn, ldb))
                                    : 0.f;
      else
        rb[p] = (gn < N && gkb < K) ? (BK ? B[(i64)gn * ldb + gkb] : B[(i64)gkb * ldb + gn]) : 0.f;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx = p * 128 + tid;
      if (AK) As[idx >> 4][idx & 15] = ra[p]; else As[idx & 63][idx >> 6] = ra[p];
      if (BK) Bs[idx >> 4][idx & 15] = rb[p]; else Bs[idx & 63][idx >> 6] = rb[p];
    }
  };
  load(0);
  for (int k0 = 0; k0 < K; k0 += BKK) {
    __syncthreads();
    store();
    __syncthreads();
    if (k0 + BKK < K) load(k0 + BKK);
#pragma unroll
    for (int kk = 0; kk < BKK; kk += 8) {
      float af[2][4], bf[4][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = wm + i * 16;
        af[i][0] = As[r + g][kk + t];
        af[i][1] = As[r + g + 8][kk + t];
        af[i][2] = As[r + g][kk + t + 4];
        af[i][3] = As[r + g + 8][kk + t + 4];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = wn + j * 8;
        bf[j][0] = Bs[c + g][kk + t];
        bf[j][1] = Bs[c + g][kk + t + 4];
      }
      unsigned a[2][4], b[4][2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) a[i][e] = tf32(af[i][e]);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) b[j][e] = tf32(bf[j][e]);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_tf32(acc[i][j], a[i], b[j]);
#if GEMM3X
      // 3xTF32: the products with the rounding residues recover ~fp32 accuracy
      unsigned al[2][4], bl[4][2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) al[i][e] = tf32(af[i][e] - __uint_as_float(a[i][e]));
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) bl[j][e] = tf32(bf[j][e] - __uint_as_float(b[j][e]));
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mma_tf32(acc[i][j], al[i], b[j]);
          mma_tf32(acc[i][j], a[i], bl[j]);
        }
#endif
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = m0 + wm + i * 16 + g + (e >> 1) * 8, c = n0 + wn + j * 8 + 2 * t + (e & 1);
        if (r < M && c < N) {
          float* p = C + (i64)r * ldc + c;
          *p = beta == 0.f ? alpha * acc[i][j][e] : alpha * acc[i][j][e] + beta * *p;
        }
      }
}
#define GEMM_ENTRY(name, ak, bk, bq)                                                                               \
  extern "C" __global__ void __launch_bounds__(128)                                                                \
      name(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, i64 a_so,     \
           i64 a_si, int a_div, i64 b_so, i64 b_si, int b_div, i64 c_so, i64 c_si, int zin, float alpha,           \
           float beta) {                                                                                           \
    gemm_body<ak, bk, bq>(A, B, C, M, N, K, lda, ldb, ldc, a_so, a_si, a_div, b_so, b_si, b_div, c_so, c_si, zin,  \
                          alpha, beta);                                                                            \
  }
GEMM_ENTRY(k_gemm_kk, true, true, 0)
GEMM_ENTRY(k_gemm_kn, true, false, 0)
GEMM_ENTRY(k_gemm_mk, false, true, 0)
GEMM_ENTRY(k_gemm_mn, false, false, 0)
GEMM_ENTRY(k_gemm_kq, true, true, 1)
GEMM_ENTRY(k_gemm_kqn, true, false, 1)
GEMM_ENTRY(k_gemm_kw, true, true, 2)
GEMM_ENTRY(k_gemm_kwn, true, false, 2)

// ---------------------------------------------------------------- bf16 GEMM
// The contract of gemm_body for fp32 operands (BQ = 0), computed on the bf16 tensor
// cores (mma m16n8k16, fp32 accumulation).  The operands are rounded to bf16 (8-bit
// mantissa, as PyTorch autocast does) when they are staged into shared memory; inputs,
// outputs and accumulation stay fp32.  Block tile 128 x 128 x 32, 256 threads (8 warps
// of 64 x 32), two shared-memory stages fed by a register prefetch (one barrier per
// k step).  Split-K: blockIdx.z = batch item * ksplit + split; with ksplit > 1 (batch
// of one only) split s sums k in [s kc, (s + 1) kc) into ws[s] (M x N) and
// k_splitk_reduce adds the partial sums into C (deterministic, no atomics).
// flags: 1 = A, 2 = B may be read as float4 (16-byte aligned rows and offsets; the
// split boundaries kc are multiples of 32, so k offsets keep that alignment), 4 = C
// may be written as float2 (8-byte aligned rows and offsets).
#ifndef HGEMM_MINB
#define HGEMM_MINB 2  // resident blocks per SM the register budget is fitted to
#endif
#define HBM 128
#define HBN 128
#define HBK 32
#define HLD (HBK + 8)   // [row][k] tiles: 80-byte rows, so ldmatrix is bank-conflict free
#define HLDT (HBM + 8)  // [k][row] tiles: 272-byte rows (likewise)
#define HTILE (HBM * HLD)  // bf16 per operand stage (the larger of the two layouts)
static_assert(HBM == HBN && HBM * HLD >= HBK * HLDT, "HLDT and HTILE assume square 128 x 128 tiles");
typedef unsigned short bf16_t;
FI unsigned pack_bf16(float lo, float hi) {
  unsigned u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u) : "f"(hi), "f"(lo));
  return u;
}
FI void mma_bf16(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
FI void ldsm4(unsigned (&r)[4], const bf16_t* p) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
FI void ldsm4t(unsigned (&r)[4], const bf16_t* p) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
// A 128 x 32 tile of an fp32 operand in registers (16 values per thread): rows r0.. (of
// R), k0.. (below ke).  KC: X(row, k) = X[row ld + k], else X[k ld + row].  Shared
// memory keeps the global orientation in bf16 (KC: [row][k], read with ldmatrix; else
// [k][row], read with ldmatrix.trans), so every store is one 8-byte write.
template <bool KC>
struct Tile {
  float v[4][4];
  FI void load(const float* __restrict__ X, int ld, int r0, int R, int k0, int ke, bool vec) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int c = p * 256 + threadIdx.x;
      const int row = KC ? c >> 3 : (c & 31) << 2, k = KC ? (c & 7) << 2 : c >> 5;
      const int gr = r0 + row, gk = k0 + k;
      if (KC) {
        if (vec && gr < R && gk + 3 < ke) {
          const float4 t = *(const float4*)(X + (i64)gr * ld + gk);
          v[p][0] = t.x, v[p][1] = t.y, v[p][2] = t.z, v[p][3] = t.w;
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) v[p][e] = (gr < R && gk + e < ke) ? X[(i64)gr * ld + gk + e] : 0.f;
        }
      } else {
        if (vec && gk < ke && gr + 3 < R) {
          const float4 t = *(const float4*)(X + (i64)gk * ld + gr);
          v[p][0] = t.x, v[p][1] = t.y, v[p][2] = t.z, v[p][3] = t.w;
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) v[p][e] = (gr + e < R && gk < ke) ? X[(i64)gk * ld + gr + e] : 0.f;
        }
      }
    }
  }
  FI void store(bf16_t* S) const {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int c = p * 256 + threadIdx.x;
      const int row = KC ? c >> 3 : (c & 31) << 2, k = KC ? (c & 7) << 2 : c >> 5;
      const uint2 u = make_uint2(pack_bf16(v[p][0], v[p][1]), pack_bf16(v[p][2], v[p][3]));
      *(uint2*)(S + (KC ? row * HLD + k : k * HLDT + row)) = u;
    }
  }
};
// sigm of the SwiGLU kernels below, for the fused epilogues
FI float hsigm(float x) { return 1.f / (1.f + __expf(-x)); }
// EPI: 0 = C = alpha AB + beta C.  1 = SwiGLU forward: the columns of AB are (gate, up)
// pairs (N even, beta 0); C = alpha AB, and X[r ldx + c / 2] = silu(gate) up.  2 =
// SwiGLU backward: AB (alpha AB) is d(silu(gate) up) for N features; X holds the
// (gate, up) pairs (2N columns) and C receives their gradients (2N columns, + beta C).
// The fused epilogues take no split-K, and need 16-byte aligned X and C rows for EPI 2.
template <bool AK, bool BK, int EPI>
FI void hgemm_body(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N,
                   int K, int lda, int ldb, int ldc, i64 a_so, i64 a_si, int a_div, i64 b_so, i64 b_si, int b_div,
                   i64 c_so, i64 c_si, int zin, float alpha, float beta, int ksplit, int kc,
                   float* __restrict__ ws, int flags, float* __restrict__ X, int ldx) {
  __shared__ __align__(16) bf16_t As[2][HTILE];
  __shared__ __align__(16) bf16_t Bs[2][HTILE];
  const int zz = blockIdx.z / ksplit, split = blockIdx.z - zz * ksplit;
  const int zo = zz / zin, zi = zz - zo * zin;
  A += zo * a_so + (i64)(zi / a_div) * a_si;
  B += zo * b_so + (i64)(zi / b_div) * b_si;
  C += zo * c_so + (i64)zi * c_si;
  const int m0 = blockIdx.y * HBM, n0 = blockIdx.x * HBN;
  const int kb = split * kc, ke = min(K, kb + kc);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  const bool va = flags & 1, vb = flags & 2;
  Tile<AK> ta;
  Tile<BK> tb;
  ta.load(A, lda, m0, M, kb, ke, va);
  tb.load(B, ldb, n0, N, kb, ke, vb);
  ta.store(As[0]);
  tb.store(Bs[0]);
  __syncthreads();
  int st = 0;
  for (int k0 = kb; k0 < ke; k0 += HBK) {
    const bool more = k0 + HBK < ke;
    if (more) {
      ta.load(A, lda, m0, M, k0 + HBK, ke, va);
      tb.load(B, ldb, n0, N, k0 + HBK, ke, vb);
    }
    const bf16_t* as = As[st];
    const bf16_t* bs = Bs[st];
#pragma unroll
    for (int kk = 0; kk < HBK; kk += 16) {
      unsigned af[4][4], bfr[4][2];
      // lane l addresses row l & 7 of 8 x 8 matrix l >> 3
      const int mi = lane >> 3, mr = lane & 7;
      // A fragments = matrices (m 0-7, k 0-7), (m 8-15, k 0-7), (m 0-7, k 8-15), (m 8-15, k 8-15)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (AK) ldsm4(af[i], as + (wm + i * 16 + (lane & 15)) * HLD + kk + ((lane >> 4) << 3));
        else ldsm4t(af[i], as + (kk + ((mi >> 1) << 3) + mr) * HLDT + wm + i * 16 + ((mi & 1) << 3));
      }
      // B fragments of two n blocks = matrices (n 0-7, k 0-7), (n 0-7, k 8-15), (n 8-15, k 0-7), (n 8-15, k 8-15)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        unsigned r[4];
        if (BK) ldsm4(r, bs + (wn + j * 16 + (lane & 7) + ((lane >> 4) << 3)) * HLD + kk + (((lane >> 3) & 1) << 3));
        else ldsm4t(r, bs + (kk + ((mi & 1) << 3) + mr) * HLDT + wn + j * 16 + ((mi >> 1) << 3));
        bfr[2 * j][0] = r[0], bfr[2 * j][1] = r[1], bfr[2 * j + 1][0] = r[2], bfr[2 * j + 1][1] = r[3];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], af[i], bfr[j]);
    }
    if (more) {
      ta.store(As[st ^ 1]);
      tb.store(Bs[st ^ 1]);
      __syncthreads();  // the last iteration needs none: the epilogue reads no shared memory
    }
    st ^= 1;
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = m0 + wm + i * 16 + g + h * 8, c = n0 + wn + j * 8 + 2 * t;
        if (r >= M) continue;
        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if (EPI == 1) {
          if (c + 1 >= N) continue;
          const float gt = alpha * v0, up = alpha * v1;
          *(float2*)(C + (i64)r * ldc + c) = make_float2(gt, up);
          X[(i64)r * ldx + (c >> 1)] = gt * hsigm(gt) * up;
          continue;
        }
        if (EPI == 2) {
          if (c >= N) continue;
          // gate c, up c, gate c+1, up c+1; in bounds for an odd N too (c even, ldx % 4 == 0,
          // so 2c + 4 <= ldx), the second pair is then padding and is not stored
          const float4 x = *(const float4*)(X + (i64)r * ldx + 2 * c);
          const float d0 = alpha * v0, d1 = alpha * v1, s0 = hsigm(x.x), s1 = hsigm(x.z);
          float4 o = make_float4(d0 * x.y * s0 * (1.f + x.x * (1.f - s0)), d0 * x.x * s0,
                                 d1 * x.w * s1 * (1.f + x.z * (1.f - s1)), d1 * x.z * s1);
          float* p = C + (i64)r * ldc + 2 * c;
          if (c + 1 >= N) {  // odd N: the last feature alone
            p[0] = beta == 0.f ? o.x : o.x + beta * p[0];
            p[1] = beta == 0.f ? o.y : o.y + beta * p[1];
            continue;
          }
          if (beta != 0.f) {
            const float4 q = *(const float4*)p;
            o.x += beta * q.x, o.y += beta * q.y, o.z += beta * q.z, o.w += beta * q.w;
          }
          *(float4*)p = o;
          continue;
        }
        // c is even, so a pair is 8-byte aligned when the row stride and base are (flags & 4
        // for C; ws rows are N long)
        if (ksplit > 1) {
          float* p = ws + ((i64)split * M + r) * N + c;
          if (c + 1 < N && !(N & 1)) *(float2*)p = make_float2(v0, v1);
          else {
            if (c < N) p[0] = v0;
            if (c + 1 < N) p[1] = v1;
          }
        } else {
          float* p = C + (i64)r * ldc + c;
          if (c + 1 < N && (flags & 4)) {
            float2 o = make_float2(alpha * v0, alpha * v1);
            if (beta != 0.f) {
              const float2 q = *(const float2*)p;
              o.x += beta * q.x, o.y += beta * q.y;
            }
            *(float2*)p = o;
          } else {
            if (c < N) p[0] = beta == 0.f ? alpha * v0 : alpha * v0 + beta * p[0];
            if (c + 1 < N) p[1] = beta == 0.f ? alpha * v1 : alpha * v1 + beta * p[1];
          }
        }
      }
}
#define HGEMM_ENTRY(name, ak, bk, epi)                                                                             \
  extern "C" __global__ void __launch_bounds__(256, HGEMM_MINB)                                                    \
      name(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, i64 a_so,     \
           i64 a_si, int a_div, i64 b_so, i64 b_si, int b_div, i64 c_so, i64 c_si, int zin, float alpha,           \
           float beta, int ksplit, int kc, float* ws, int flags, float* X, int ldx) {                              \
    hgemm_body<ak, bk, epi>(A, B, C, M, N, K, lda, ldb, ldc, a_so, a_si, a_div, b_so, b_si, b_div, c_so, c_si,     \
                            zin, alpha, beta, ksplit, kc, ws, flags, X, ldx);                                      \
  }
HGEMM_ENTRY(k_hgemm_kk, true, true, 0)
HGEMM_ENTRY(k_hgemm_kn, true, false, 0)
HGEMM_ENTRY(k_hgemm_mk, false, true, 0)
HGEMM_ENTRY(k_hgemm_mn, false, false, 0)
// x W_gu^T with the SwiGLU of each (gate, up) column pair; dY W_dn with its backward
HGEMM_ENTRY(k_hgemm_kk_swiglu, true, true, 1)
HGEMM_ENTRY(k_hgemm_kn_dswiglu, true, false, 2)
// C = alpha (sum over the ks partial sums in ws, each M x N) + beta C.  Block (row,
// column chunk); v4: 4 columns per thread (N % 4 == 0, C rows 16-byte aligned).
extern "C" __global__ void k_splitk_reduce(const float* __restrict__ ws, float* __restrict__ C, int M, int N,
                                           int ldc, int ks, float alpha, float beta, int v4) {
  const int r = blockIdx.x;
  const i64 mn = (i64)M * N;
  const float* w = ws + (i64)r * N;
  float* c = C + (i64)r * ldc;
  if (v4) {
    const int j = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (j >= N) return;
    float4 s = *(const float4*)(w + j);
    for (int q = 1; q < ks; ++q) {
      const float4 t = *(const float4*)(w + q * mn + j);
      s.x += t.x, s.y += t.y, s.z += t.z, s.w += t.w;
    }
    float4 o = make_float4(alpha * s.x, alpha * s.y, alpha * s.z, alpha * s.w);
    if (beta != 0.f) {
      const float4 p = *(const float4*)(c + j);
      o.x += beta * p.x, o.y += beta * p.y, o.z += beta * p.z, o.w += beta * p.w;
    }
    *(float4*)(c + j) = o;
  } else {
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= N) return;
    float s = 0.f;
    for (int q = 0; q < ks; ++q) s += w[q * mn + j];
    c[j] = beta == 0.f ? alpha * s : alpha * s + beta * c[j];
  }
}

// d scale[r][g] += sum over the group of dW[r][k] cb[code[r][k]] (one warp per (r, g))
extern "C" __global__ void k_wq_dscale(const float* dw, const unsigned char* codes, const float* cb, float* ds, int rows,
                                       int k, int gs) {
  const u64 w = blockIdx.x * (u64)(blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, ng = k / gs;
  if (w >= (u64)rows * ng) return;
  const u64 r = w / ng, g = w % ng;
  float s = 0.f;
  for (int j = lane; j < gs; j += 32) {
    const u64 i = r * k + g * gs + j;
    s += dw[i] * cb[codes[i]];
  }
  s = warp_sum(s);
  if (lane == 0) ds[w] += s;
}

// orthonormal Walsh-Hadamard transform of each block of B (power of 2, <= 4096)
// consecutive entries of every row (y (+)= H x); its own inverse and transpose
extern "C" __global__ void __launch_bounds__(256) k_fwht(const float* x, float* y, int cols, int B, int acc) {
  __shared__ float sb[4096];
  const u64 base = (u64)blockIdx.y * cols + (u64)blockIdx.x * B;
  for (int i = threadIdx.x; i < B; i += blockDim.x) sb[i] = x[base + i];
  __syncthreads();
  for (int h = 1; h < B; h <<= 1) {
    for (int i = threadIdx.x; i < B / 2; i += blockDim.x) {
      const int j = (i / h) * 2 * h + (i % h);
      const float a = sb[j], b = sb[j + h];
      sb[j] = a + b;
      sb[j + h] = a - b;
    }
    __syncthreads();
  }
  const float s = rsqrtf((float)B);
  for (int i = threadIdx.x; i < B; i += blockDim.x) y[base + i] = acc ? y[base + i] + sb[i] * s : sb[i] * s;
}

// d = s (y - t); loss[0] += sum (y - t)^2
extern "C" __global__ void k_mse(const float* y, const float* t, float* d, u64 n, float s, float* loss) {
  __shared__ float red[32];
  float acc = 0.f;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    const float e = y[i] - t[i];
    d[i] = s * e;
    acc += e * e;
  }
  acc = block_sum(acc, red);
  if (threadIdx.x == 0) atomicAdd(loss, acc);
}

// ---------------------------------------------------------------- elementwise
extern "C" __global__ void k_fill(float* x, u64 n, float v) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] = v;
}
// y = a + s b
extern "C" __global__ void k_add(const float* a, const float* b, float* y, u64 n, float s) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) y[i] = a[i] + s * b[i];
}
// y = s x (acc: y += s x)
extern "C" __global__ void k_axpy(const float* x, float* y, u64 n, float s, int acc) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    y[i] = acc ? y[i] + s * x[i] : s * x[i];
}

// ---------------------------------------------------------------- embedding
extern "C" __global__ void k_embed(const int* ids, const float* tab, float* y, int d) {
  const int r = blockIdx.x;
  const float* src = tab + (u64)ids[r] * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) y[(u64)r * d + i] = src[i];
}
extern "C" __global__ void k_embed_bwd(const int* ids, const float* dy, float* dtab, int d) {
  const int r = blockIdx.x;
  float* dst = dtab + (u64)ids[r] * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) atomicAdd(dst + i, dy[(u64)r * d + i]);
}

// ---------------------------------------------------------------- RMSNorm
// y = x rstd g, rstd = 1 / sqrt(mean x^2 + eps); one block per row
extern "C" __global__ void k_rms(const float* x, const float* gam, float* y, float* rstd, int d, float eps) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const float* xr = x + (u64)r * d;
  float s = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i] * xr[i];
  s = block_sum(s, red);
  const float rs = rsqrtf(s / d + eps);
  if (threadIdx.x == 0) rstd[r] = rs;
  for (int i = threadIdx.x; i < d; i += blockDim.x) y[(u64)r * d + i] = xr[i] * rs * gam[i];
}
// dx = rstd (g dy) - x rstd^3 (sum g dy x) / d (acc: dx +=); dgam += sum_rows dy x rstd.
// A block takes RB rows; thread i owns columns i, i + blockDim, ... (d <= 16 blockDim).
#define RB 16
extern "C" __global__ void k_rms_bwd(const float* x, const float* gam, const float* rstd, const float* dy, float* dx,
                                     float* dgam, int n, int d, int acc) {
  __shared__ float red[32];
  float dg[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) dg[j] = 0.f;
  const int r0 = blockIdx.x * RB;
  for (int r = r0; r < min(n, r0 + RB); ++r) {
    const float* xr = x + (u64)r * d;
    const float* dyr = dy + (u64)r * d;
    const float rs = rstd[r];
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += gam[i] * dyr[i] * xr[i];
    s = block_sum(s, red);
    const float c = s * rs * rs * rs / d;
    float* dxr = dx + (u64)r * d;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int i = threadIdx.x + j * blockDim.x;
      if (i < d) {
        const float v = rs * gam[i] * dyr[i] - xr[i] * c;
        dxr[i] = acc ? dxr[i] + v : v;
        dg[j] += dyr[i] * xr[i] * rs;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int i = threadIdx.x + j * blockDim.x;
    if (i < d) atomicAdd(dgam + i, dg[j]);
  }
}

// ---------------------------------------------------------------- RoPE
// pairs (2i, 2i+1) of each head rotate by angle (row % S + pos0) base^(-2i/hd);
// dir = -1 rotates back (backward).  One thread per pair.
extern "C" __global__ void k_rope(const float* x, float* y, int n, int nh, int hd, int S, int pos0, float lbase,
                                  float dir, int acc, const float* invf) {
  const u64 np = (u64)n * nh * (hd / 2);
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < np; i += (u64)gridDim.x * blockDim.x) {
    const int pr = (int)(i % (hd / 2));
    const u64 rh = i / (hd / 2);
    const int r = (int)(rh / nh);
    const float pos = (float)(r % S + pos0);
    const float ang = pos * (invf ? invf[pr] : __expf(-2.f * pr / hd * lbase));
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn *= dir;
    const u64 o = rh * hd + 2 * pr;
    const float a = x[o], b = x[o + 1];
    const float ya = a * cs - b * sn, yb = a * sn + b * cs;
    if (acc) {
      y[o] += ya;
      y[o + 1] += yb;
    } else {
      y[o] = ya;
      y[o + 1] = yb;
    }
  }
}

// ---------------------------------------------------------------- attention pieces
// P = softmax(scale s) per row with the causal mask (row r is query r % S); one warp per row
extern "C" __global__ void k_softmax_causal(float* s, u64 rows, int S, float scale) {
  const u64 row = blockIdx.x * (u64)(blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int q = (int)(row % S);
  float* r = s + row * S;
  float mx = -3.0e38f;
  for (int j = lane; j <= q; j += 32) mx = fmaxf(mx, r[j] * scale);
  mx = warp_max(mx);
  float sum = 0.f;
  for (int j = lane; j <= q; j += 32) {
    const float e = __expf(r[j] * scale - mx);
    r[j] = e;
    sum += e;
  }
  const float inv = 1.f / warp_sum(sum);
  for (int j = lane; j < S; j += 32) r[j] = j <= q ? r[j] * inv : 0.f;
}
// dS = scale P (dP - sum P dP), in place in dP
extern "C" __global__ void k_softmax_bwd(const float* p, float* dp, u64 rows, int S, float scale) {
  const u64 row = blockIdx.x * (u64)(blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int q = (int)(row % S);
  const float* pr = p + row * S;
  float* d = dp + row * S;
  float s = 0.f;
  for (int j = lane; j <= q; j += 32) s += pr[j] * d[j];
  s = warp_sum(s);
  for (int j = lane; j < S; j += 32) d[j] = j <= q ? scale * pr[j] * (d[j] - s) : 0.f;
}
// grouped-query reduction: y[r, g hd + c] (+)= sum_{j < G} x[r, (g G + j) hd + c]
extern "C" __global__ void k_group_sum(const float* x, float* y, int n, int nkv, int G, int hd, int acc) {
  const u64 tot = (u64)n * nkv * hd;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < tot; i += (u64)gridDim.x * blockDim.x) {
    const int c = (int)(i % hd);
    const u64 rg = i / hd;
    const int g = (int)(rg % nkv);
    const u64 r = rg / nkv;
    const float* src = x + (r * nkv * G + (u64)g * G) * hd + c;
    float s = 0.f;
    for (int j = 0; j < G; ++j) s += src[(u64)j * hd];
    y[i] = acc ? y[i] + s : s;
  }
}

// ---------------------------------------------------------------- SwiGLU
// h = [gate | up] (n x 2F) -> silu(gate) up (n x F)
FI float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// il: gate and up interleaved (columns 2j, 2j + 1) instead of [gate | up]
extern "C" __global__ void k_swiglu(const float* h, float* y, int n, int F, int il) {
  const u64 tot = (u64)n * F;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < tot; i += (u64)gridDim.x * blockDim.x) {
    const u64 r = i / F;
    const int j = (int)(i % F);
    const int cg = il ? 2 * j : j, cu = il ? 2 * j + 1 : F + j;
    const float gt = h[r * 2 * F + cg], up = h[r * 2 * F + cu];
    y[i] = gt * sigm(gt) * up;
  }
}
extern "C" __global__ void k_swiglu_bwd(const float* h, const float* dy, float* dh, int n, int F, int acc, int il) {
  const u64 tot = (u64)n * F;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < tot; i += (u64)gridDim.x * blockDim.x) {
    const u64 r = i / F;
    const int j = (int)(i % F);
    const int cg = il ? 2 * j : j, cu = il ? 2 * j + 1 : F + j;
    const float gt = h[r * 2 * F + cg], up = h[r * 2 * F + cu], s = sigm(gt);
    const float dg = dy[i] * up * s * (1.f + gt * (1.f - s)), du = dy[i] * gt * s;
    float* o = dh + r * 2 * F;
    if (acc) {
      o[cg] += dg;
      o[cu] += du;
    } else {
      o[cg] = dg;
      o[cu] = du;
    }
  }
}

// ---------------------------------------------------------------- loss
// cross entropy of each row against its target (< 0: ignored); the logits are
// replaced by d(mean loss)/d logits; loss[0] += sum of row losses, loss[1] += rows
extern "C" __global__ void k_xent(float* x, const int* tgt, float* loss, int V, float inv_n) {
  __shared__ float red[32];
  const int r = blockIdx.x, t = tgt[r];
  float* xr = x + (u64)r * V;
  if (t < 0) {
    for (int i = threadIdx.x; i < V; i += blockDim.x) xr[i] = 0.f;
    return;
  }
  float mx = -3.0e38f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmaxf(mx, xr[i]);
  mx = block_max(mx, red);
  float s = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) s += __expf(xr[i] - mx);
  s = block_sum(s, red);
  const float lse = mx + __logf(s);
  if (threadIdx.x == 0) {
    atomicAdd(loss, lse - xr[t]);
    atomicAdd(loss + 1, 1.f);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < V; i += blockDim.x) xr[i] = (__expf(xr[i] - lse) - (i == t ? 1.f : 0.f)) * inv_n;
}

// ---------------------------------------------------------------- optimiser
extern "C" __global__ void k_sumsq(const float* g, u64 n, float* acc) {
  __shared__ float red[32];
  float s = 0.f;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) s += g[i] * g[i];
  s = block_sum(s, red);
  if (threadIdx.x == 0) atomicAdd(acc, s);
}
// AdamW with the gradient scaled by min(1, clip / |g|) (|g|^2 in gnorm2[0])
extern "C" __global__ void k_adamw(float* p, const float* g, float* m, float* v, u64 n, float lr, float b1, float b2,
                                   float eps, float wd, float bc1, float bc2, const float* gnorm2, float clip) {
  const float nrm = sqrtf(gnorm2[0]);
  const float sc = clip > 0.f && nrm > clip ? clip / nrm : 1.f;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    const float gi = g[i] * sc;
    const float mi = b1 * m[i] + (1.f - b1) * gi;
    const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * p[i]);
  }
}

// ---------------------------------------------------------------- packed codes & top-k KL
// Unpack flat little-endian bit-packed codebook indices (bits in {2, 3, 4},
// per = 32 / bits codes per u32 word, code i at bit offset (i % per) * bits) to u8.
extern "C" __global__ void k_unpack_codes(const unsigned* __restrict__ packed, unsigned char* __restrict__ out,
                                          u64 n, int bits) {
  if (bits == 2) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
      out[i] = (unsigned char)((packed[i >> 4] >> ((int)(i & 15) << 1)) & 3u);
  } else if (bits == 4) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
      out[i] = (unsigned char)((packed[i >> 3] >> ((int)(i & 7) << 2)) & 15u);
  } else {
    constexpr u64 PER = 10;
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
      const u64 w = i / PER;
      out[i] = (unsigned char)((packed[w] >> ((int)(i - w * PER) * 3)) & 7u);
    }
  }
}

// KL(teacher || student) per row against a teacher's top-K ids (ascending, distinct)
// plus the rest mass as one outcome.  One block per row; logits x are overwritten with
// w * dKL/dx.  A row with idx[r*K] < 0 is masked (zero gradient, nothing added to loss).
// The student's rest mass R is summed directly via a shared-memory bitmask (V <= 131072
// bits = 16 KB, since Dev::launch passes 0 dynamic shared memory) to avoid cancellation
// in 1 - sum q_topk when logits are peaked.
extern "C" __global__ void k_kl_topk(float* x, const int* idx, const float* lp, const float* tail, float* loss,
                                     int V, int K, float w) {
  __shared__ unsigned mask[4096];
  __shared__ float red[32];
  const int r = blockIdx.x;
  float* xr = x + (u64)r * V;
  const int* ri = idx + (u64)r * K;
  if (ri[0] < 0) {
    for (int i = threadIdx.x; i < V; i += blockDim.x) xr[i] = 0.f;
    return;
  }
  const float* rlp = lp + (u64)r * K;
  const float rt = tail[r];
  const int nwords = (V + 31) >> 5;
  for (int i = threadIdx.x; i < nwords; i += blockDim.x) mask[i] = 0u;
  __syncthreads();
  for (int j = threadIdx.x; j < K; j += blockDim.x) {
    const int id = ri[j];
    atomicOr(mask + (id >> 5), 1u << (id & 31));
  }
  __syncthreads();

  float mx = -3.0e38f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmaxf(mx, xr[i]);
  mx = block_max(mx, red);

  float s = 0.f, rsum = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float e = expf(xr[i] - mx);
    s += e;
    if (!((mask[i >> 5] >> (i & 31)) & 1u)) rsum += e;
  }
  const float S = block_sum(s, red);
  const float R = fmaxf(block_sum(rsum, red), 1e-37f);
  const float log_S = logf(S);
  const float inv_S = 1.f / S;

  float p_top = 0.f, kl_top = 0.f;
  for (int j = threadIdx.x; j < K; j += blockDim.x) {
    const float lpj = rlp[j];
    const float pj = expf(lpj);
    p_top += pj;
    kl_top += pj * (lpj - ((xr[ri[j]] - mx) - log_S));
  }
  p_top = block_sum(p_top, red);
  kl_top = block_sum(kl_top, red);

  const float p_rest = rt <= -1e29f ? 0.f : expf(rt);
  const float P = p_top + p_rest;
  if (threadIdx.x == 0) {
    float kl = kl_top;
    if (p_rest > 0.f) kl += p_rest * (rt - (logf(R) - log_S));
    atomicAdd(loss, kl);
    atomicAdd(loss + 1, 1.f);
  }
  __syncthreads();

  const float c_rest = p_rest > 0.f ? p_rest / R : 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float e = expf(xr[i] - mx);
    const bool in_top = (mask[i >> 5] >> (i & 31)) & 1u;
    xr[i] = in_top ? w * (P * (e * inv_S)) : w * (P * (e * inv_S) - c_rest * e);
  }
  __syncthreads();
  for (int j = threadIdx.x; j < K; j += blockDim.x) xr[ri[j]] -= w * expf(rlp[j]);
}
"#;
