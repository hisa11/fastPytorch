//! CUDA source of the training kernels (compiled once with NVRTC).
//!
//! All tensors are fp32 row-major matrices.  The GEMM computes on the tensor cores
//! in TF32 (10-bit mantissa, fp32 accumulation), like PyTorch with `allow_tf32`.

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
"#;
