//! CUDA C++ generation for the fused kernel IR.
//!
//! Every kernel instance is specialised at compile time: shapes, strides, fused
//! prologue/epilogue flags, tile sizes *and the arena addresses of its operands* are
//! template/immediate constants, so the kernels take no parameters at all (ideal for
//! CUDA-graph replay) and the compiler folds all index arithmetic.
//! Only inline PTX is used (cvt / ldmatrix / mma.sync), no CUDA headers.

pub const PRELUDE: &str = r#"
typedef unsigned short h16;
typedef unsigned int u32;
struct alignas(16) v4 { u32 v[4]; };
#define FI __device__ __forceinline__

FI float h2f(h16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
FI h16 f2h(float f) { h16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
FI u32 pack_h2(float lo, float hi) { return (u32)f2h(lo) | ((u32)f2h(hi) << 16); }
FI float lo_f(u32 v) { return h2f((h16)(v & 0xffffu)); }
FI float hi_f(u32 v) { return h2f((h16)(v >> 16)); }
FI u32 smem_addr(const void* p) {
  u32 a; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a;
}
FI void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr(p)) : "memory");
}
FI void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr(p)) : "memory");
}
// 16-byte async global->shared copy; zero-fills when !valid (src must still be a valid address)
FI void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
// ld.global.cg: cached in L2 only.  Activations written by other blocks earlier in the
// same (persistent) kernel must never be served from a stale L1 line.
FI h16 ldcg_h(const h16* p) { h16 v; asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p)); return v; }
FI u32 ldcg_u32(const void* p) { u32 v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
FI float ldcg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
FI v4 ldcg_v4(const void* p) {
  v4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]) : "l"(p));
  return r;
}
// Grid-wide barrier for the persistent megakernel: a monotonically increasing arrival
// counter (barrier i waits for i * gridDim.x arrivals); the last block to leave the
// kernel resets it, so every graph replay starts from zero.
FI void grid_sync(unsigned* bar, unsigned target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(bar, 1u);
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory"); } while (v < target);
  }
  __syncthreads();
}
FI void grid_exit(unsigned* bar, unsigned nb) {
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(bar + 1, 1u) == nb - 1) { atomicExch(bar, 0u); atomicExch(bar + 1, 0u); }
  }
}
FI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> FI void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
FI void mma16816(float* c, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
FI float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
FI float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
// GELU (tanh form) == x * sigmoid(2u)
FI float gelu_f(float x) { const float u = 0.7978845608f * (x + 0.044715f * x * x * x); return x / (1.0f + __expf(-2.0f * u)); }

#if FP16
typedef h16 act_t;
FI float ldf(const act_t* p) { return h2f(*p); }
FI void stf(act_t* p, float v) { *p = f2h(v); }
#else
typedef float act_t;
FI float ldf(const act_t* p) { return *p; }
FI void stf(act_t* p, float v) { *p = v; }
#endif

// ---------------------------------------------------------------------------
// Tensor-core GEMM (fp16 in, fp32 accumulate):  C = epi(A @ W^T)
// STAGES-deep cp.async pipeline (BK=32), WGMxWGN warps, ldmatrix + mma.m16n8k16.
//
// LayerNorm is folded algebraically (host side: W' = W*gamma, bias' = b + W beta,
// csum = rowsum(W')):   LN(x) W^T + b = rstd * (x W'^T - mean * csum) + bias'.
// The main loop therefore multiplies the raw activations; the per-row statistics
// (shifted by x[row][0] for robustness) are accumulated from the A tiles already in
// shared memory, so LN costs no extra global pass and no extra kernel.
// ---------------------------------------------------------------------------
template <int M, int N, int K, int LDA, int LDC, int LDR, bool LN, bool BIAS, bool GELU, bool RES,
          int BM, int BN, int WGM, int WGN, int STAGES>
FI void gemm_tc(const int bx, const int by, const int bz, const h16* __restrict__ A, const h16* __restrict__ W, const float* __restrict__ bias,
                const float* __restrict__ csum, float eps, const h16* res, h16* C) {
  constexpr int NTH = 32 * WGM * WGN, BK = 32, LDS = BK + 8;
  constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8, NKT = K / BK;
  constexpr int ACH = BM * BK / 8, BCH = BN * BK / 8;
  constexpr int TPR = NTH / BM, CH = BK / TPR;
  static_assert(K % BK == 0 && NT % 2 == 0 && MT >= 1 && TPR >= 1 && CH % 2 == 0, "tile config");
  extern __shared__ v4 dyn_smem[];
  h16* As = (h16*)dyn_smem;
  h16* Bs = As + STAGES * BM * LDS;
  float* s_mean = (float*)(Bs + STAGES * BN * LDS);
  float* s_rstd = s_mean + BM;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WGN, wn = warp % WGN;
  const int m0 = by * BM, n0 = bx * BN;

  auto load_stage = [&](int st, int kt) {
    const int k0 = kt * BK;
#pragma unroll
    for (int i = 0; i < (ACH + NTH - 1) / NTH; ++i) {
      const int c = tid + i * NTH;
      if (ACH % NTH == 0 || c < ACH) {
        const int r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        const bool v = m0 + r < M;
        cp_async16(As + (st * BM + r) * LDS + kc, A + (size_t)(v ? m0 + r : 0) * LDA + k0 + kc, v);
      }
    }
#pragma unroll
    for (int i = 0; i < (BCH + NTH - 1) / NTH; ++i) {
      const int c = tid + i * NTH;
      if (BCH % NTH == 0 || c < BCH) {
        const int r = c / (BK / 8), kc = (c % (BK / 8)) * 8;
        const bool v = n0 + r < N;
        cp_async16(Bs + (st * BN + r) * LDS + kc, W + (size_t)(v ? n0 + r : 0) * K + k0 + kc, v);
      }
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const int srow = tid / TPR, spart = tid % TPR;
  float x0 = 0.f, s1 = 0.f, s2 = 0.f;
  if (LN && m0 + srow < M) x0 = h2f(ldcg_h(A + (size_t)(m0 + srow) * LDA));

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < NKT) load_stage(st, st);
    cp_commit();
  }
  for (int kt = 0; kt < NKT; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < NKT) load_stage(nk % STAGES, nk);
      cp_commit();
    }
    const h16* as = As + (kt % STAGES) * BM * LDS;
    const h16* bs = Bs + (kt % STAGES) * BN * LDS;
    if (LN) {
      const h16* p = as + srow * LDS + spart * CH;
#pragma unroll
      for (int j = 0; j < CH / 2; ++j) {
        const u32 w = *(const u32*)(p + 2 * j);
        const float a = lo_f(w) - x0, b = hi_f(w) - x0;
        s1 += a + b;
        s2 = fmaf(a, a, fmaf(b, b, s2));
      }
    }
#pragma unroll
    for (int ks = 0; ks < BK / 16; ++ks) {
      u32 af[MT][4], bf[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                as + (wm * WM + mt * 16 + (lane & 15)) * LDS + ks * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < NT / 2; ++np)
        ldsm_x4(bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0], bf[2 * np + 1][1],
                bs + (wn * WN + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ks * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma16816(acc[mt][nt], af[mt], bf[nt]);
    }
  }
  cp_wait<0>();
  if (LN) {
#pragma unroll
    for (int o = TPR / 2; o > 0; o >>= 1) {
      s1 += __shfl_xor_sync(0xffffffffu, s1, o);
      s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    }
    if (spart == 0) {
      const float mu = s1 * (1.0f / K);
      s_mean[srow] = x0 + mu;
      s_rstd[srow] = rsqrtf(fmaxf(s2 * (1.0f / K) - mu * mu, 0.f) + eps);
    }
    __syncthreads();
  }

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = n0 + wn * WN + nt * 8 + 2 * t;
      if (col >= N) continue;
      float b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f;
      if (BIAS) { b0 = bias[col]; b1 = bias[col + 1]; }
      if (LN) { c0 = csum[col]; c1 = csum[col + 1]; }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = wm * WM + mt * 16 + g + hh * 8, row = m0 + lr;
        if (row >= M) continue;
        float v0 = acc[mt][nt][2 * hh], v1 = acc[mt][nt][2 * hh + 1];
        if (LN) { const float mu = s_mean[lr], rs = s_rstd[lr]; v0 = rs * (v0 - mu * c0); v1 = rs * (v1 - mu * c1); }
        v0 += b0; v1 += b1;
        if (GELU) { v0 = gelu_f(v0); v1 = gelu_f(v1); }
        if (RES) { const u32 r = ldcg_u32(res + (size_t)row * LDR + col); v0 += lo_f(r); v1 += hi_f(r); }
        *(u32*)(C + (size_t)row * LDC + col) = pack_h2(v0, v1);
      }
    }
}

// ---------------------------------------------------------------------------
// FP32 SIMT GEMM (same fusion), 256 threads as 16x16, TMxTN register tile.
// A is staged transposed ([k][m]) so both operands are read as contiguous VM/VN
// vectors; thread (ty,tx) owns rows {g*16*VM + ty*VM + v} (conflict-free LDS.128).
// ---------------------------------------------------------------------------
template <int M, int N, int K, int LDA, int LDC, int LDR, bool LN, bool BIAS, bool GELU, bool RES, int BM, int BN>
FI void gemm_simt(const int bx, const int by, const int bz, const float* __restrict__ A, const float* __restrict__ W, const float* __restrict__ bias,
                  const float* __restrict__ csum, float eps, const float* res, float* C) {
  constexpr int BK = 16, TM = BM / 16, TN = BN / 16, NKT = K / BK;
  constexpr int VM = TM < 4 ? TM : 4, VN = TN < 4 ? TN : 4;
  constexpr int AQ = BM * BK / 4, BQ = BN * BK / 4;                 // float4 per tile
  constexpr int AI = (AQ + 255) / 256, BI = (BQ + 255) / 256;
  static_assert(K % BK == 0, "K % 16");
  constexpr int TPR = 256 / BM, CH = BK / TPR;       // LN statistics: TPR threads per row
  extern __shared__ v4 dyn_smem[];
  float (*As)[BK][BM + 4] = reinterpret_cast<float (*)[BK][BM + 4]>(dyn_smem);          // [2][BK][BM+4]
  float (*Bs)[BK][BN + 4] = reinterpret_cast<float (*)[BK][BN + 4]>(&As[2][0][0]);      // [2][BK][BN+4]
  float* s_mean = &Bs[2][0][0];
  float* s_rstd = s_mean + BM;
  float (*s_red)[TPR][BM] = reinterpret_cast<float (*)[TPR][BM]>(s_rstd + BM);           // [2][TPR][BM]
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = by * BM, n0 = bx * BN;
  const int srow = tid % BM, spart = tid / BM;
  float x0 = 0.f, s1 = 0.f, s2 = 0.f;
  if (LN && m0 + srow < M) x0 = ldcg_f(A + (size_t)(m0 + srow) * LDA);

  v4 ra[AI], rb[BI];
  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < AI; ++i) {
      const int c = tid + i * 256, r = c / (BK / 4), kc = (c % (BK / 4)) * 4;
      if (c < AQ && m0 + r < M) ra[i] = ldcg_v4(A + (size_t)(m0 + r) * LDA + k0 + kc);
      else ra[i].v[0] = ra[i].v[1] = ra[i].v[2] = ra[i].v[3] = 0u;
    }
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int c = tid + i * 256, r = c / (BK / 4), kc = (c % (BK / 4)) * 4;
      if (c < BQ && n0 + r < N) rb[i] = *(const v4*)(W + (size_t)(n0 + r) * K + k0 + kc);
      else rb[i].v[0] = rb[i].v[1] = rb[i].v[2] = rb[i].v[3] = 0u;
    }
  };
  auto store = [&](int buf, int k0) {
#pragma unroll
    for (int i = 0; i < AI; ++i) {
      const int c = tid + i * 256, r = c / (BK / 4), kc = (c % (BK / 4)) * 4;
      if (c >= AQ) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) As[buf][kc + j][r] = __uint_as_float(ra[i].v[j]);
    }
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int c = tid + i * 256, r = c / (BK / 4), kc = (c % (BK / 4)) * 4;
      if (c >= BQ) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) Bs[buf][kc + j][r] = __uint_as_float(rb[i].v[j]);
    }
  };

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  load(0);
  store(0, 0);
  __syncthreads();
  for (int kt = 0; kt < NKT; ++kt) {
    const int buf = kt & 1;
    if (kt + 1 < NKT) load((kt + 1) * BK);
    if (LN) {
#pragma unroll
      for (int j = 0; j < CH; ++j) { const float x = As[buf][spart * CH + j][srow] - x0; s1 += x; s2 = fmaf(x, x, s2); }
    }
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[buf][kk][(i / VM) * 16 * VM + ty * VM + (i % VM)];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[buf][kk][(j / VN) * 16 * VN + tx * VN + (j % VN)];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (kt + 1 < NKT) store(buf ^ 1, (kt + 1) * BK);
    __syncthreads();
  }
  if (LN) {
    s_red[0][spart][srow] = s1;
    s_red[1][spart][srow] = s2;
    __syncthreads();
    if (tid < BM) {
      float a = 0.f, q = 0.f;
#pragma unroll
      for (int p = 0; p < TPR; ++p) { a += s_red[0][p][tid]; q += s_red[1][p][tid]; }
      const float mu = a * (1.0f / K);
      s_mean[tid] = x0 + mu;
      s_rstd[tid] = rsqrtf(fmaxf(q * (1.0f / K) - mu * mu, 0.f) + eps);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int lr = (i / VM) * 16 * VM + ty * VM + (i % VM), row = m0 + lr;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + (j / VN) * 16 * VN + tx * VN + (j % VN);
      if (col >= N) continue;
      float v = acc[i][j];
      if (LN) v = s_rstd[lr] * (v - s_mean[lr] * csum[col]);
      if (BIAS) v += bias[col];
      if (GELU) v = gelu_f(v);
      if (RES) v += ldcg_f(res + (size_t)row * LDR + col);
      C[(size_t)row * LDC + col] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// Tensor-core causal flash attention (fp16 storage, fp32 softmax/accumulation).
// Q/K/V are read in place from the packed QKV tensor; O overwrites the Q columns
// (only this block ever reads those Q elements, and it has them in registers).
// Block = NW warps x 16 query rows; K/V tiles of 64 keys double-buffered with
// cp.async; S = Q K^T and O += P V both on mma.m16n8k16, P stays in registers
// (the S accumulator layout is exactly the A-operand layout).  Heavy (late) query
// tiles are scheduled first; key tiles beyond the causal diagonal are never loaded.
// ---------------------------------------------------------------------------
template <int S, int DH, int LDIN, int QC, int KC, int VC, int LDO, int NW>
FI void attn_tc(const int bx, const int by, const int bz, const h16* qkv, h16* out, float scale_log2) {
  constexpr int BQ = 16 * NW, BKV = 64, LDS = DH + 8, KD = DH / 16, NTS = BKV / 8, NTO = DH / 8;
  constexpr int NQT = (S + BQ - 1) / BQ, NTH = 32 * NW;
  static_assert(DH % 16 == 0 && NTO % 2 == 0, "head dim");
  extern __shared__ v4 dyn_smem[];
  h16* Qs = (h16*)dyn_smem;                                                     // [BQ][LDS]
  h16 (*Ks)[BKV * LDS] = reinterpret_cast<h16 (*)[BKV * LDS]>(Qs + BQ * LDS);  // [2][BKV*LDS]
  h16 (*Vs)[BKV * LDS] = Ks + 2;                                                // [2][BKV*LDS]
  const int qt = NQT - 1 - bz, h = bx, b = by;
  const int q0 = qt * BQ;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const size_t rb = (size_t)b * S;
  const int kend = min(S, q0 + BQ), nkt = (kend + BKV - 1) / BKV;

  for (int c = tid; c < BQ * DH / 8; c += NTH) {
    const int r = c / (DH / 8), dc = (c % (DH / 8)) * 8;
    const bool v = q0 + r < S;
    cp_async16(Qs + r * LDS + dc, qkv + (rb + (v ? q0 + r : 0)) * LDIN + QC + h * DH + dc, v);
  }
  auto load_kv = [&](int buf, int kt) {
    const int k0 = kt * BKV;
    for (int c = tid; c < BKV * DH / 8; c += NTH) {
      const int r = c / (DH / 8), dc = (c % (DH / 8)) * 8;
      const bool v = k0 + r < kend;
      const size_t base = (rb + (v ? k0 + r : 0)) * LDIN + h * DH + dc;
      cp_async16(Ks[buf] + r * LDS + dc, qkv + base + KC, v);
      cp_async16(Vs[buf] + r * LDS + dc, qkv + base + VC, v);
    }
  };
  load_kv(0, 0);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  u32 qf[KD][4];
#pragma unroll
  for (int kd = 0; kd < KD; ++kd)
    ldsm_x4(qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], Qs + (warp * 16 + (lane & 15)) * LDS + kd * 16 + (lane >> 4) * 8);

  float o[NTO][4];
#pragma unroll
  for (int i = 0; i < NTO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mr0 = -1e30f, mr1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int qi0 = q0 + warp * 16 + g, qi1 = qi0 + 8;
  for (int kt = 0; kt < nkt; ++kt) {
    const int buf = kt & 1, k0 = kt * BKV;
    if (kt + 1 < nkt) load_kv(buf ^ 1, kt + 1);
    cp_commit();
    float s[NTS][4];
#pragma unroll
    for (int i = 0; i < NTS; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int kd = 0; kd < KD; ++kd)
#pragma unroll
      for (int np = 0; np < NTS / 2; ++np) {
        u32 b0[2], b1[2];
        ldsm_x4(b0[0], b0[1], b1[0], b1[1],
                Ks[buf] + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LDS + kd * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[2 * np], qf[kd], b0);
        mma16816(s[2 * np + 1], qf[kd], b1);
      }
    float mx0 = mr0, mx1 = mr1;
#pragma unroll
    for (int nt = 0; nt < NTS; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int j = k0 + nt * 8 + 2 * t + (e & 1);
        const int qi = e < 2 ? qi0 : qi1;
        const float v = j <= qi ? s[nt][e] * scale_log2 : -1e30f;
        s[nt][e] = v;
        if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float a0 = exp2f(mr0 - mx0), a1 = exp2f(mr1 - mx1);
    mr0 = mx0;
    mr1 = mx1;
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTS; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - mx0);
      s[nt][1] = exp2f(s[nt][1] - mx0);
      s[nt][2] = exp2f(s[nt][2] - mx1);
      s[nt][3] = exp2f(s[nt][3] - mx1);
      ls0 += s[nt][0] + s[nt][1];
      ls1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * a0 + ls0;
    l1 = l1 * a1 + ls1;
#pragma unroll
    for (int dn = 0; dn < NTO; ++dn) { o[dn][0] *= a0; o[dn][1] *= a0; o[dn][2] *= a1; o[dn][3] *= a1; }
#pragma unroll
    for (int kk = 0; kk < BKV / 16; ++kk) {
      const u32 pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                         pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < NTO / 2; ++dp) {
        u32 v0[2], v1[2];
        ldsm_x4_t(v0[0], v0[1], v1[0], v1[1],
                  Vs[buf] + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDS + dp * 16 + (lane >> 4) * 8);
        mma16816(o[2 * dp], pa, v0);
        mma16816(o[2 * dp + 1], pa, v1);
      }
    }
    cp_wait<0>();
    __syncthreads();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float i0 = 1.0f / l0, i1 = 1.0f / l1;
#pragma unroll
  for (int dn = 0; dn < NTO; ++dn) {
    const int col = h * DH + dn * 8 + 2 * t;
    if (qi0 < S) *(u32*)(out + (rb + qi0) * LDO + col) = pack_h2(o[dn][0] * i0, o[dn][1] * i0);
    if (qi1 < S) *(u32*)(out + (rb + qi1) * LDO + col) = pack_h2(o[dn][2] * i1, o[dn][3] * i1);
  }
}

// ---------------------------------------------------------------------------
// FP32 causal flash attention, register tiled: 256 threads (16x16), 64 queries x
// 64 keys per tile, each thread owns a 4x4 block of S and a 4x(DH/16) block of O.
// Row-wise softmax reductions stay inside the 16 lanes that share a row group.
// Dynamic smem: Q^T, K^T, V, P^T.
// ---------------------------------------------------------------------------
template <int S, int DH, int LDIN, int QC, int KC, int VC, int LDO>
FI void attn_simt(const int bx, const int by, const int bz, const float* qkv, float* out, float scale_log2) {
  constexpr int BQ = 64, BKV = 64, DC = DH / 16, NQT = (S + BQ - 1) / BQ, LQ = BQ + 4, LK = BKV + 4, LV = DH + 4;
  static_assert(DH % 16 == 0, "head dim");
  extern __shared__ v4 dyn_smem[];
  float* Qt = (float*)dyn_smem;   // [DH][LQ]
  float* Kt = Qt + DH * LQ;       // [DH][LK]
  float* Vs = Kt + DH * LK;       // [BKV][LV]
  float* Pt = Vs + BKV * LV;      // [BKV][LQ]
  const int qt = NQT - 1 - bz, h = bx, b = by, q0 = qt * BQ;
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const size_t rb = (size_t)b * S;
  const int kend = min(S, q0 + BQ);
  for (int e = tid; e < BQ * DH; e += 256) {
    const int r = e / DH, d = e % DH;
    Qt[d * LQ + r] = (q0 + r < S) ? ldcg_f(qkv + (rb + q0 + r) * LDIN + QC + h * DH + d) * scale_log2 : 0.f;
  }
  float o[4][DC], m[4], l[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    m[r] = -1e30f;
    l[r] = 0.f;
#pragma unroll
    for (int c = 0; c < DC; ++c) o[r][c] = 0.f;
  }
  for (int k0 = 0; k0 < kend; k0 += BKV) {
    __syncthreads();
    for (int e = tid; e < BKV * DH; e += 256) {
      const int j = e / DH, d = e % DH;
      const bool v = k0 + j < kend;
      const size_t base = (rb + (v ? k0 + j : 0)) * LDIN + h * DH + d;
      Kt[d * LK + j] = v ? ldcg_f(qkv + base + KC) : 0.f;
      Vs[j * LV + d] = v ? ldcg_f(qkv + base + VC) : 0.f;
    }
    __syncthreads();
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.f;
#pragma unroll 8
    for (int d = 0; d < DH; ++d) {
      float qa[4], kb[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) qa[r] = Qt[d * LQ + ty * 4 + r];
#pragma unroll
      for (int c = 0; c < 4; ++c) kb[c] = Kt[d * LK + tx * 4 + c];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) s[r][c] = fmaf(qa[r], kb[c], s[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int i = q0 + ty * 4 + r;
      float mx = m[r];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (k0 + tx * 4 + c > i) s[r][c] = -1e30f;
        mx = fmaxf(mx, s[r][c]);
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float al = exp2f(m[r] - mx);
      m[r] = mx;
      float ps = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) { s[r][c] = exp2f(s[r][c] - mx); ps += s[r][c]; }
      l[r] = l[r] * al + ps;
#pragma unroll
      for (int c = 0; c < DC; ++c) o[r][c] *= al;
#pragma unroll
      for (int c = 0; c < 4; ++c) Pt[(tx * 4 + c) * LQ + ty * 4 + r] = s[r][c];
    }
    __syncthreads();
    const int jn = min(BKV, kend - k0);
    for (int j = 0; j < jn; ++j) {
      float pa[4], vb[DC];
#pragma unroll
      for (int r = 0; r < 4; ++r) pa[r] = Pt[j * LQ + ty * 4 + r];
#pragma unroll
      for (int c = 0; c < DC; ++c) vb[c] = Vs[j * LV + tx * DC + c];
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < DC; ++c) o[r][c] = fmaf(pa[r], vb[c], o[r][c]);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float lr = l[r];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) lr += __shfl_xor_sync(0xffffffffu, lr, off);
    const int i = q0 + ty * 4 + r;
    if (i >= S) continue;
    const float inv = 1.0f / lr;
#pragma unroll
    for (int c = 0; c < DC; ++c) out[(rb + i) * LDO + h * DH + tx * DC + c] = o[r][c] * inv;
  }
}

// ---------------------------------------------------------------------------
// Unfused primitives (one graph op per kernel; used for the fusion ablation).
// ---------------------------------------------------------------------------
// warp per row, 8 rows per 256-thread block
template <int R, int C, int LDX, int LDO>
FI void k_layernorm(const act_t* x, const float* g, const float* b, float eps, act_t* o) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= R) return;
  const act_t* xr = x + (size_t)row * LDX;
  act_t* orow = o + (size_t)row * LDO;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += ldf(xr + c);
  const float mean = warp_sum(s) * (1.0f / C);
  float q = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = ldf(xr + c) - mean; q += d * d; }
  const float rs = rsqrtf(warp_sum(q) * (1.0f / C) + eps);
  for (int c = lane; c < C; c += 32) stf(orow + c, (ldf(xr + c) - mean) * rs * g[c] + b[c]);
}

// OP: 0 = bias add, 1 = GELU, 2 = add, 3 = column slice copy
template <int OP, int R, int C, int LDX, int LDY, int LDO, int START>
FI void k_elem(const act_t* x, const float* bvec, const act_t* y, act_t* o) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < R * C; e += gridDim.x * blockDim.x) {
    const int r = e / C, c = e % C;
    float v = ldf(x + (size_t)r * LDX + START + c);
    if (OP == 0) v += bvec[c];
    if (OP == 1) v = gelu_f(v);
    if (OP == 2) v += ldf(y + (size_t)r * LDY + c);
    stf(o + (size_t)r * LDO + c, v);
  }
}

// block = (query i, head h, batch b); threads over keys j; full SxS like eager
template <int S, int H, int DH, int LDQ, int LDK, int LDO>
FI void k_scores(const act_t* q, const act_t* k, act_t* o, float scale) {
  const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  __shared__ float qs[DH];
  for (int d = threadIdx.x; d < DH; d += blockDim.x) qs[d] = ldf(q + (size_t)(b * S + i) * LDQ + h * DH + d);
  __syncthreads();
  act_t* orow = o + ((size_t)(b * H + h) * S + i) * LDO;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    const act_t* kr = k + (size_t)(b * S + j) * LDK + h * DH;
    float s = 0.f;
    for (int d = 0; d < DH; ++d) s = fmaf(qs[d], ldf(kr + d), s);
    stf(orow + j, s * scale);
  }
}

// warp per row; row r is query r % S
template <int R, int S, int LDX, int LDO>
FI void k_softmax(const act_t* x, act_t* o) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= R) return;
  const int i = row % S;
  const act_t* xr = x + (size_t)row * LDX;
  act_t* orow = o + (size_t)row * LDO;
  float m = -1e30f;
  for (int j = lane; j <= i; j += 32) m = fmaxf(m, ldf(xr + j));
  m = warp_max(m);
  float s = 0.f;
  for (int j = lane; j <= i; j += 32) s += __expf(ldf(xr + j) - m);
  const float inv = 1.0f / warp_sum(s);
  for (int j = lane; j < S; j += 32) stf(orow + j, j <= i ? __expf(ldf(xr + j) - m) * inv : 0.f);
}

// block = (query i, batch b); threads over the H*DH output columns
template <int S, int H, int DH, int LDP, int LDV, int LDO>
FI void k_apply(const act_t* p, const act_t* v, act_t* o) {
  const int i = blockIdx.x, b = blockIdx.y;
  for (int c = threadIdx.x; c < H * DH; c += blockDim.x) {
    const int h = c / DH;
    const act_t* pr = p + ((size_t)(b * H + h) * S + i) * LDP;
    float acc = 0.f;
    for (int j = 0; j <= i; ++j) acc = fmaf(ldf(pr + j), ldf(v + (size_t)(b * S + j) * LDV + c), acc);
    stf(o + (size_t)(b * S + i) * LDO + c, acc);
  }
}
"#;

/// Tensor-core GEMM candidates: (BM, BN, warps_m, warps_n, stages).  The engine
/// times every admissible one on the real operands at compile time and keeps the best.
pub const TC_CANDS: &[(usize, usize, usize, usize, usize)] = &[
    (128, 128, 2, 4, 4),
    (128, 64, 4, 2, 3),
    (64, 128, 2, 4, 3),
    (64, 64, 2, 2, 4),
    (32, 64, 1, 2, 4),
    (32, 32, 1, 2, 4),
    (16, 64, 1, 2, 4),
    (16, 32, 1, 2, 4),
];
/// FP32 SIMT GEMM candidates (BM, BN); 256 threads.
pub const SIMT_CANDS: &[(usize, usize)] = &[(128, 128), (128, 64), (64, 128), (64, 64), (32, 32)];
/// Tensor-core attention: warps per block (16 query rows each).
pub const ATTN_TC_NW: &[usize] = &[4, 2, 1];

/// Megakernel GEMM tiles (exactly 128 threads, so every step shares one block shape).
pub const MEGA_TC: &[(usize, usize, usize, usize, usize)] = &[(64, 128, 2, 2, 3), (64, 64, 2, 2, 4), (32, 64, 1, 4, 4), (16, 64, 1, 4, 4)];

pub fn tc_smem(bm: usize, bn: usize, stages: usize) -> usize {
    stages * (bm + bn) * 40 * 2 + 2 * bm * 4
}

pub fn simt_smem(bm: usize, bn: usize) -> usize {
    (2 * 16 * (bm + 4) + 2 * 16 * (bn + 4) + 2 * bm + 2 * (256 / bm) * bm) * 4
}

pub fn attn_tc_smem(dh: usize, nw: usize) -> usize {
    (16 * nw + 4 * 64) * (dh + 8) * 2
}

pub fn attn_simt_smem(dh: usize) -> usize {
    (dh * 68 + dh * 68 + 64 * (dh + 4) + 64 * 68) * 4
}

/// A tile is admissible if it does not exceed the problem by more than one power of two.
pub fn admissible(m: usize, n: usize, bm: usize, bn: usize) -> bool {
    bm <= m.next_power_of_two().max(32) && bn <= n.next_power_of_two().max(32)
}
