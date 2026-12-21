//! CUDA source of the LLM decode kernels (compiled once per model with NVRTC).
//!
//! Every constant (shapes, device addresses, per-layer stride, RoPE table) is a
//! `#define` emitted by the engine, so the kernels take at most one argument (the
//! layer index) and all address arithmetic folds to immediates.
//!
//! Data flow of one decode step (M tokens, all activations fp32 and L2 resident):
//!   embed -> per layer { rms -> qkv(+RoPE, K/V written to the cache) -> attn
//!   (flash-decoding, last split block combines) -> wo(+residual) -> rms ->
//!   gate/up(+SwiGLU) -> down(+residual) } -> rms -> lm head (+argmax) -> finish
//! The next input token never leaves the device: `finish` writes it into the state
//! block, so consecutive steps are replayed back to back without host round trips.

pub const LLM_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned long long u64;
#define FULLMASK 0xffffffffu
// Layer weights: codes (WQS), scales (WSD) and bit width (WBITS) of matrix i (0 qkv,
// 1 wo, 2 gate/up, 3 down; a literal) of a layer, and its norms.  WT_UNIFORM: every
// block has one layout (stride LSTRIDE, offsets WOFF_*, bits WB0..3); otherwise a
// table of u64 at WTAB: codes [NLAYER][4], scales [NLAYER][4], bits [NLAYER][4],
// attention norms [NLAYER], ffn norms [NLAYER] (absolute addresses), which the host
// may rewrite between steps (LlmEngine::use_alt).
#if WT_UNIFORM
#define WLB(layer, off) ((const u8*)(W_BASE + (u64)(layer) * LSTRIDE + (u64)(off)))
#define WQS(layer, i) WLB(layer, WOFF_QS##i)
#define WSD(layer, i) WLB(layer, WOFF_D##i)
#define WBITS(layer, i) WB##i
#define WNA(layer) ((const float*)WLB(layer, WOFF_NA))
#define WNF(layer) ((const float*)WLB(layer, WOFF_NF))
#else
#define WTE(k) __ldg((const unsigned long long*)WTAB + (k))
#define WQS(layer, i) ((const u8*)WTE((layer) * 4 + (i)))
#define WSD(layer, i) ((const u8*)WTE((NLAYER + (layer)) * 4 + (i)))
#define WBITS(layer, i) ((int)WTE((2 * NLAYER + (layer)) * 4 + (i)))
#define WNA(layer) ((const float*)WTE(12 * NLAYER + (layer)))
#define WNF(layer) ((const float*)WTE(13 * NLAYER + (layer)))
#endif
// device state block: [0] position, [1] tokens output, [2] prompt length,
// [3] exact re-scores done by the two-stage output head (statistic), [4] tau (float)
#define ST_I(i) (((int*)ST)[i])
#define ST_F(i) (((float*)ST)[i])
#define ST_TOKS ((int*)(ST + 64))
#define ST_BEST ((u64*)(ST + 320))
#define ST_AMAX ((unsigned*)(ST + 832))
// split-attention counters: one per (row or slot, kv head), up to 512
#define ST_CNT ((unsigned*)(ST + 2048))
// [5] cache slot of the single-sequence path (prompt processing, plain decoding)
#define ST_SLOT ST_I(5)
// tokens left in the prompt (the last, partial prefill chunk takes all of them)
#define PROMPT_LEFT (ST_I(2) - ST_I(0))
// batched decoding (one token per slot per step; row m of a step = slot m): per slot
// (up to 64) position of its next input token, that token, active flag, tokens emitted
#define BS_POS ((int*)(ST + 4096))
#define BS_TOK ((int*)(ST + 4352))
#define BS_ACT ((int*)(ST + 4608))
#define BS_N ((int*)(ST + 4864))

// 16-byte streaming load of weights: read-only path, do not allocate in L1 (L1 is kept
// for the activation vectors that every warp of the block re-reads).
FI v4 ldw(const void* p) {
  v4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]) : "l"(p));
  return r;
}
FI u32 ord_f(float f) { const u32 u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
FI float unord_f(u32 o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o); }
FI void ldw2(const void* p, u32& x, u32& y) {
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(x), "=r"(y) : "l"(p));
}
FI u32 lop_ao(u32 a, u32 m, u32 o) { u32 d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(m), "r"(o)); return d; }
FI u32 hsub2_u(u32 a, u32 b) { u32 d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
FI u32 hfma2_u(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
FI u32 hmul2_u(u32 a, u32 b) { u32 d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// int8 KV cache decoding, exact: signed byte b of w becomes the float 2^23 + (b + 128)
// by a byte permute under 0x4B000000, or the fp16 1024 + (b + 128) under 0x6400
FI float s8f(u32 w, int i) { return __int_as_float(__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7440 | i)) - 8388736.0f; }
FI u32 s8h2_lo(u32 w) { return hsub2_u(__byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140), 0x64806480u); }
FI u32 s8h2_hi(u32 w) { return hsub2_u(__byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342), 0x64806480u); }
#if KVROT
// Cache codebooks (integer levels in the int8 layout, value = scale * level):
// 0 int8, 1 u4 (15 uniform), 2 u4f (16 uniform), 3 lm4 (Lloyd-Max for a Gaussian),
// 4 u3, 5 lm3, 6 u2, 7 lm2.  Except int8, the scale of a group is searched (12
// candidates, max * 0.45 .. 1.55) for the least squared error.
__constant__ signed char c_cb[8][16] = {
    {0},
    {-127, -109, -91, -73, -54, -36, -18, 0, 18, 36, 54, 73, 91, 109, 127},
    {-127, -110, -93, -76, -59, -42, -25, -8, 8, 25, 42, 59, 76, 93, 110, 127},
    {-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127},
    {-127, -91, -54, -18, 18, 54, 91, 127},
    {-127, -79, -45, -14, 14, 45, 79, 127},
    {-127, -42, 42, 127},
    {-127, -38, 38, 127}};
__constant__ int c_cbn[8] = {255, 15, 16, 16, 8, 8, 4, 4};
FI int cb_near(const signed char* c, int n, float y) {
  int k = 0;
  for (int i = 0; i + 1 < n; ++i) k += y > 0.5f * (float)(c[i] + c[i + 1]);
  return k;
}
// codebook quantisation of a row held by a warp (lane: DPL consecutive elements):
// code indices of the lane's elements, one scale per GLN lanes searched for the least
// squared error
template <int DPL, int GLN>
FI h16 cb_quant(const float (&v)[DPL], int cb, int (&k)[DPL]) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < DPL; ++i) am = fmaxf(am, fabsf(v[i]));
#pragma unroll
  for (int o = 1; o < GLN; o <<= 1) am = fmaxf(am, __shfl_xor_sync(FULLMASK, am, o));
  const signed char* c = c_cb[cb];
  const int n = c_cbn[cb];
  float best = 3.0e38f;
  h16 sh = f2h(0.f);
  for (int j = 0; j < 12; ++j) {
    const h16 s = f2h(am * (0.45f + 0.1f * j) * (1.0f / 127.0f));
    const float sf = h2f(s), inv = sf > 0.f ? 1.0f / sf : 0.f;
    float e = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      const float d = v[i] - sf * (float)c[cb_near(c, n, v[i] * inv)];
      e = fmaf(d, d, e);
    }
#pragma unroll
    for (int o = 1; o < GLN; o <<= 1) e += __shfl_xor_sync(FULLMASK, e, o);
    if (e < best) {
      best = e;
      sh = s;
    }
  }
  const float sf = h2f(sh), inv = sf > 0.f ? 1.0f / sf : 0.f;
#pragma unroll
  for (int i = 0; i < DPL; ++i) k[i] = cb_near(c, n, v[i] * inv);
  return sh;
}
#endif
// Chunks of 32 codes of 2 or 3 bits (packed KV cache, low-bit weights): the codes
// a lane needs, BITS words, read as byte_perm selectors over fp16 level tables.
// word and bit of code bit b of chunk element e: 3 bits: elements 0..23 are the low
// 3 bits of the nibbles of words 0..2, elements 24..31 the top bits (word b);
// 2 bits: elements 0..15 the low 2 bits of words 0..1, elements 16..31 the high 2.
template <int BITS>
FI void chunk_bit(int e, int b, int& wd, int& bit) {
  if constexpr (BITS == 3) {
    if (e < 24) { wd = e >> 3; bit = 4 * (e & 7) + b; }
    else { wd = b; bit = 4 * (e - 24) + 3; }
  } else {
    if (e < 16) { wd = e >> 3; bit = 4 * (e & 7) + b; }
    else { wd = (e - 16) >> 3; bit = 4 * ((e - 16) & 7) + 2 + b; }
  }
}
// the selectors of a chunk: element group jj is xs[jj >> 1] >> (16 (jj & 1))
template <int BITS>
FI void chunk_nibs(const u32* W, u32 (&xs)[4]) {
  if constexpr (BITS == 3) {
    xs[0] = W[0] & 0x77777777u;
    xs[1] = W[1] & 0x77777777u;
    xs[2] = W[2] & 0x77777777u;
    xs[3] = ((W[0] >> 3) & 0x11111111u) | ((W[1] >> 2) & 0x22222222u) | ((W[2] >> 1) & 0x44444444u);
  } else {
    xs[0] = W[0] & 0x33333333u;
    xs[1] = W[1] & 0x33333333u;
    xs[2] = (W[0] >> 2) & 0x33333333u;
    xs[3] = (W[1] >> 2) & 0x33333333u;
  }
}
// fp16 codebook levels split into low / high bytes, so one selector picks 4 levels
struct CbT { u32 l0, l1, h0, h1; };
// levels of the 4 elements of a selector as fp16x2 (e0, e1), (e2, e3)
FI void cb_h2(const CbT& t, u32 sel, u32& h01, u32& h23) {
  const u32 lo = __byte_perm(t.l0, t.l1, sel), hi = __byte_perm(t.h0, t.h1, sel);
  h01 = __byte_perm(lo, hi, 0x5140);
  h23 = __byte_perm(lo, hi, 0x7362);
}
FI u32 movtrans(u32 a) {
  u32 d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
#if KVP
// Packed cache (KVP): positions [64, kv_front(T)) of a sequence of T tokens hold
// codebook indices (KBITS / VBITS bits) plus one fp16 scale per KVG elements, keys
// centred per 64-row block (k_kvpack); the first 64 positions and the latest ones are
// int8 rows (32-element scales) in a ring of RROWS rows: row p for p < 64, else
// 64 + p % 512.
// A packed 64-row block is laid out for the decode kernel's tensor-core fragments
// (attnp_core): it is 4 slices of 16 rows x HD/64 chunks x 32 lanes, a chunk holding
// the 32 codes one lane (g = lane / 4, t = lane % 4) needs, BITS words each, stored
// [slice][chunk][word][lane] (each warp load is one 128-byte line).  Chunk element
// e = 4 jj + i, j = 8 chunk + jj:
//   keys:   row 16 slice + g + 8 (j & 1), dim 16 (j >> 1) + 2 t + (i & 1) + 8 (i >> 1)
//   values: row 16 slice + 2 t + 8 (j & 1) + (i & 1), dim vdim(j >> 1, g) + (i >> 1)
// (vdim: the dims of an m16 tile of V^T lie in one scale group).  The 4 codes of a jj
// form a byte_perm selector (chunk_nibs), which picks fp16 codebook levels (cb_h2).
// Key scales: [row][group]; value scales: [group][row] (pairs of rows are one word).
FI int kv_front(int T) { return max(64, ((T - KVWIN) >> 6) << 6); }
FI int kv_ri(int p) { return p < 64 ? p : 64 + (p & 511); }
// stored dim of row r (0..15) of the V^T m-tile im
FI int vdim(int im, int r) {
  constexpr int MT = KVG / 16;
  return KVG * (im / MT) + 2 * MT * (r & 7) + 2 * (im % MT) + (r >> 3);
}
FI CbT cb_tab(int cb) {
  CbT t = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const u32 h = (u32)f2h((float)c_cb[cb][k]);
    if (k < 4) {
      t.l0 |= (h & 255u) << (8 * k);
      t.h0 |= (h >> 8) << (8 * k);
    } else {
      t.l1 |= (h & 255u) << (8 * (k - 4));
      t.h1 |= (h >> 8) << (8 * (k - 4));
    }
  }
  return t;
}
FI u32 cb_word(int cb, int i) { return *(const u32*)&c_cb[cb][4 * i]; }
#endif
FI void mma_f16(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 8 nibbles at positions (0,4) (1,5) (2,6) (3,7) -> four fp16x2 registers of (q - 8),
// exact: OR-ing a nibble under 0x6400 gives 1024 + q (or 1024 + 16 q).
FI void deq8(u32 w, u32 (&a)[4]) {
  const u32 w8 = w >> 8;
  a[0] = hsub2_u(lop_ao(w, 0x000F000Fu, 0x64006400u), 0x64086408u);
  a[1] = hfma2_u(lop_ao(w, 0x00F000F0u, 0x64006400u), 0x2C002C00u, 0xD480D480u);
  a[2] = hsub2_u(lop_ao(w8, 0x000F000Fu, 0x64006400u), 0x64086408u);
  a[3] = hfma2_u(lop_ao(w8, 0x00F000F0u, 0x64006400u), 0x2C002C00u, 0xD480D480u);
}
// Position of element k of a row in the permuted fp16 activation layout: inside each
// 32-element block, lane t of an mma quad finds its two B fragments (k16 slabs 0 and
// 1: k = 2t,2t+1 | 2t+8,2t+9 | 16+2t,.. | 24+2t,..) as one 16-byte vector.
FI int xp(int k) {
  const int w = k & 31, s = w >> 4, kk = w & 15, hi = kk >> 3, ww = kk & 7;
  return (k & ~31) + ((ww >> 1) << 3) + ((s * 2 + hi) << 1) + (ww & 1);
}

// ---------------------------------------------------------------------------------
// 4-bit weights x fp16 activations on tensor cores (M <= 16 tokens).
// Block = 32 output rows (two m16 tiles) x all M tokens (n8 tiles); the 8 warps split
// K (warp w takes k blocks w, w+8, ...).  Per k block a lane issues one 16-byte
// streaming load of nibbles (its A fragments for 2 tiles x 2 slabs, see
// Q4Mat::to_mma), one 8-byte load of its 4 rows' scales and one 16-byte L1 load of
// activations per n8 tile.  The scale is applied in fp32 after each k block's two
// mma, so the products are as exact as fp16 activations allow.  Partial sums of the
// warps are reduced in shared memory; returns the [32 rows][M] tile.
// ---------------------------------------------------------------------------------
// WB = 2, 3: low-bit weights (WqMat, model.rs): per (row group, k block) the lane's
// 32 codes are WB words ([word][lane], 128-byte warp loads) that become its 4 A
// fragments through fp16 codebook tables (wq_frags); one scale per row and WGS inputs.
#if WQ
template <int BITS>
FI CbT wq_tab() {
  if constexpr (BITS == 3) return CbT{WCB3_L0, WCB3_L1, WCB3_H0, WCB3_H1};
  else return CbT{WCB2_L0, WCB2_L1, WCB2_H0, WCB2_H1};
}
#define WSG (WGS / 32)
#else
#define WSG 1
#endif
FI u32 ldw1(const void* p) {
  u32 r;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
// the A fragments of a chunk: tile mt, slab s -> a[2 mt + s]
template <int BITS>
FI void wq_frags(const u32* w, const CbT& tab, u32 (&a)[4][4]) {
  u32 xs[4];
  chunk_nibs<BITS>(w, xs);
#pragma unroll
  for (int f = 0; f < 4; ++f) {
    cb_h2(tab, xs[f], a[f][0], a[f][1]);
    cb_h2(tab, xs[f] >> 16, a[f][2], a[f][3]);
  }
}
// The reduction buffer of w4_mma, one per token count M: instantiations for several
// bit widths in one kernel share it.
template <int M>
FI float (&w4_red())[8][32 * M] {
  __shared__ float red[8][32 * M];
  return red;
}
template <int K, int M, int WB = 0>
FI const float* w4_mma(const u8* __restrict__ wq, const u8* __restrict__ ws, const h16* __restrict__ xh, int rg) {
  constexpr int NT = (M + 7) / 8, NB = K / 32, SG = WB ? WSG : 1;
  static_assert(K % 256 == 0 && (NB % SG) == 0, "K must be a multiple of 256 and of the scale group");
  float(&red)[8][32 * M] = w4_red<M>();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;
  const u8* pq = wq + (u64)rg * NB * (WB ? WB * 128 : 512) + lane * (WB ? 4 : 16);
  const u8* ps = ws + (u64)rg * (NB / SG) * 64 + g * 8;
#if WQ
  const CbT tab = wq_tab<WB == 2 ? 2 : 3>();
#endif
  const h16* px[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tok = nt * 8 + g;
    px[nt] = xh + (u64)(tok < M ? tok : 0) * K + t * 8;
  }
#pragma unroll 4
  for (int kb = warp; kb < NB; kb += 8) {
    u32 af[4][4];
    if constexpr (WB == 0) {
      const v4 q = ldw(pq + (u64)kb * 512);
#pragma unroll
      for (int f = 0; f < 4; ++f) deq8(q.v[f], af[f]);
    } else {
#if WQ
      u32 w[WB];
#pragma unroll
      for (int b = 0; b < WB; ++b) w[b] = ldw1(pq + ((u64)kb * WB + b) * 128);
      wq_frags<WB>(w, tab, af);
#endif
    }
    u32 s0, s1;
    ldw2(ps + (u64)(kb / SG) * 64, s0, s1);
    uint4 b[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) b[nt] = (nt * 8 + g < M) ? __ldg((const uint4*)(px[nt] + kb * 32)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const u32 sx = mt ? s1 : s0;
      const float dg = lo_f(sx), dg8 = hi_f(sx);
      const u32(&a0)[4] = af[2 * mt];
      const u32(&a1)[4] = af[2 * mt + 1];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        mma_f16(c, a0, b[nt].x, b[nt].y);
        mma_f16(c, a1, b[nt].z, b[nt].w);
        acc[mt][nt][0] = fmaf(dg, c[0], acc[mt][nt][0]);
        acc[mt][nt][1] = fmaf(dg, c[1], acc[mt][nt][1]);
        acc[mt][nt][2] = fmaf(dg8, c[2], acc[mt][nt][2]);
        acc[mt][nt][3] = fmaf(dg8, c[3], acc[mt][nt][3]);
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = mt * 16 + g + ((i & 2) ? 8 : 0), tok = nt * 8 + 2 * t + (i & 1);
        if (tok < M) red[warp][row * M + tok] = acc[mt][nt][i];
      }
  __syncthreads();
  for (int i = threadIdx.x; i < 32 * M; i += 256) {
    float s = red[0][i];
#pragma unroll
    for (int w = 1; w < 8; ++w) s += red[w][i];
    red[0][i] = s;
  }
  __syncthreads();
  return red[0];
}

// one element of a matrix stored in the w4 mma layout (K = D): tied embedding lookup
FI float q4mma_at(const u8* qs, const h16* sd, int r, int k) {
  constexpr int NB = D / 32;
  const int rg = r >> 5, rr = r & 31, mt = rr >> 4, g = rr & 7, rh = (rr >> 3) & 1;
  const int kb = k >> 5, kk = k & 31, s = kk >> 4, c = kk & 15, ch = c >> 3, t = (c & 7) >> 1, e = c & 1;
  const int i = ch * 4 + rh * 2 + e, pos = (i >> 1) | ((i & 1) << 2);
  const u64 blk = (u64)rg * NB + kb;
  const u32 w = *(const u32*)(qs + blk * 512 + (g * 4 + t) * 16 + (mt * 2 + s) * 4);
  return (float)((int)((w >> (4 * pos)) & 15u) - 8) * h2f(sd[blk * 32 + g * 4 + mt * 2 + rh]);
}

// fp16 GEMV (exact output layer): lane handles 8 consecutive halves per step.
template <int K, int M>
FI void gemv_f16(const h16* __restrict__ w, const float* __restrict__ x, int r0, float (&acc)[4][M]) {
  constexpr int NI = K / 256;
  static_assert(K % 256 == 0, "K");
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
#pragma unroll 2
  for (int it = 0; it < NI; ++it) {
    const int k0 = it * 256 + lane * 8;
    v4 wv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) wv[r] = ldw(w + (u64)(r0 + r) * K + k0);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 x0 = __ldg((const float4*)(x + m * K + k0)), x1 = __ldg((const float4*)(x + m * K + k0 + 4));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float s = lo_f(wv[r].v[0]) * x0.x;
        s = fmaf(hi_f(wv[r].v[0]), x0.y, s);
        s = fmaf(lo_f(wv[r].v[1]), x0.z, s);
        s = fmaf(hi_f(wv[r].v[1]), x0.w, s);
        s = fmaf(lo_f(wv[r].v[2]), x1.x, s);
        s = fmaf(hi_f(wv[r].v[2]), x1.y, s);
        s = fmaf(lo_f(wv[r].v[3]), x1.z, s);
        s = fmaf(hi_f(wv[r].v[3]), x1.w, s);
        acc[r][m] += s;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[r][m] = warp_sum(acc[r][m]);
}

// ---------------------------------------------------------------------------------
// token embedding lookup (fp16 rows, possibly in mapped host memory, or 4-bit rows)
// ---------------------------------------------------------------------------------
template <int M, bool BAT = false>
FI void embed_body() {
  const int m = blockIdx.x;
  const int tok = BAT ? BS_TOK[m] : ST_TOKS[m];
  float* x = (float*)X + m * D;
#if EMB_Q4
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = q4mma_at((const u8*)EMB_QS, (const h16*)EMB_SD, tok, i);
#else
  const h16* row = (const h16*)EMB + (u64)tok * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = h2f(row[i]);
#endif
}

// ---------------------------------------------------------------------------------
// RMSNorm: one block per token.  which = 2*layer (+1 for the FFN norm), -1 = final.
// ---------------------------------------------------------------------------------
// src >= 0: normalise only row src of X into row 0 of XN (output head of the last
// token of a prefill chunk).
template <int M>
FI void rms_body(int which, int src) {
  const float* g = which < 0 ? (const float*)OUT_NORM : (which & 1) ? WNF(which >> 1) : WNA(which >> 1);
  // src == -2: the last token of a partial prefill chunk
  if (src == -2) src = PROMPT_LEFT - 1;
  const int m = src >= 0 ? src : (int)blockIdx.x;
  const float* xr = (const float*)X + m * D;
  float* yr = (float*)XN + (src >= 0 ? 0 : m) * D;
  h16* yh = (h16*)XH + (src >= 0 ? 0 : m) * D;
  __shared__ float red[8];
  float ss = 0.f;
  for (int i = threadIdx.x * 4; i < D; i += 1024) {
    const float4 v = *(const float4*)(xr + i);
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
    t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  const float r = 1.0f / sqrtf(red[0] / (float)D + EPS);
  for (int i = threadIdx.x * 4; i < D; i += 1024) {
    float4 v = *(const float4*)(xr + i);
    const float4 gg = *(const float4*)(g + i);
    v.x *= r * gg.x; v.y *= r * gg.y; v.z *= r * gg.z; v.w *= r * gg.w;
    *(float4*)(yr + i) = v;
    *(u32*)(yh + xp(i)) = pack_h2(v.x, v.y);
    *(u32*)(yh + xp(i + 2)) = pack_h2(v.z, v.w);
  }
}

// ---------------------------------------------------------------------------------
// Epilogues on a [R rows][token stride TS] fp32 tile holding rows r0.. of a projection
// for TM tokens t0.. of the step (shared by the M <= 16 kernels and the prefill GEMM).
// ---------------------------------------------------------------------------------
// q|k|v rows: RoPE on adjacent pairs (GGUF order); K and V go straight into the fp16
// cache at their absolute positions, q is pre-scaled by log2(e)/sqrt(hd)
#if KV8
// int8 cache entry of one row pair (x0, x1) at cache column rr (kv head rr / HD) and
// position p.  Called by the 16 lanes of a half warp together, which hold the 32
// columns of one scale group: max |x| over the group -> fp16 scale s = max / 127,
// q = round(x / s) (the rounded scale is the one stored, so |q| <= 127 after clamping).
FI void kv8_put(signed char* c, h16* sc, int rr, int p, float x0, float x1) {
  const u32 hm = 0xFFFFu << (threadIdx.x & 16);
  float am = fmaxf(fabsf(x0), fabsf(x1));
  am = fmaxf(am, __shfl_xor_sync(hm, am, 8));
  am = fmaxf(am, __shfl_xor_sync(hm, am, 4));
  am = fmaxf(am, __shfl_xor_sync(hm, am, 2));
  am = fmaxf(am, __shfl_xor_sync(hm, am, 1));
#if KVQ == 8
  const h16 sh = f2h(am * (1.0f / 127.0f));
  const float sf = h2f(sh), inv = sf > 0.f ? 1.0f / sf : 0.f;
  const int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
  const int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
#elif KVQ == 4
  // 4-bit levels -7..7 (stored in the int8 layout: accuracy study)
  const h16 sh = f2h(am * (1.0f / 7.0f));
  const float sf = h2f(sh), inv = sf > 0.f ? 1.0f / sf : 0.f;
  const int q0 = max(-7, min(7, __float2int_rn(x0 * inv)));
  const int q1 = max(-7, min(7, __float2int_rn(x1 * inv)));
#else
  // 2-bit levels -3, -1, 1, 3 (x scale = max / 3)
  const h16 sh = f2h(am * (1.0f / 3.0f));
  const float sf = h2f(sh), inv = sf > 0.f ? 1.0f / sf : 0.f;
  // nearest odd level: 2 floor(y / 2) + 1
  const int q0 = max(-3, min(3, 2 * __float2int_rd(x0 * inv * 0.5f) + 1));
  const int q1 = max(-3, min(3, 2 * __float2int_rd(x1 * inv * 0.5f) + 1));
#endif
  const u64 row = (u64)(rr / HD) * MAXCTX + p;
  *(unsigned short*)(c + row * HD + (rr % HD)) = (unsigned short)((q0 & 255) | ((q1 & 255) << 8));
  if ((rr & 31) == 0) sc[row * (HD / 32) + (rr % HD) / 32] = sh;
}
#endif
// (int8 cache: R must be a multiple of 32 and r0 of 32, so that the 16 lanes of each
// half warp hold exactly one 32-column scale group of one token)
// bat: token m of the step is slot m at its own position (batched decoding);
// otherwise the tokens are consecutive positions of the sequence in slot ST_SLOT
FI void epi_qkv(const float* tile, int R, int TS, int TM, int r0, int t0, int layer, bool bat) {
  const int pos = ST_I(0), RP = R / 2, slot0 = ST_SLOT;
#if KV8
  signed char* kc = (signed char*)KC + (u64)layer * NKVH * MAXCTX * HD;
  signed char* vc = (signed char*)VC + (u64)layer * NKVH * MAXCTX * HD;
  h16* ks = (h16*)KSC + (u64)layer * NKVH * MAXCTX * (HD / 32);
  h16* vs = (h16*)VSC + (u64)layer * NKVH * MAXCTX * (HD / 32);
#else
  h16* kc = (h16*)KC + (u64)layer * NKVH * MAXCTX * HD;
  h16* vc = (h16*)VC + (u64)layer * NKVH * MAXCTX * HD;
#endif
  for (int i = threadIdx.x; i < RP * TM; i += blockDim.x) {
    const int mm = i / RP, pr = i - mm * RP, r = r0 + 2 * pr, m = t0 + mm;
    // an inactive slot's cache may be in prefill (interleaved with batched steps)
    if (bat && !BS_ACT[m]) continue;
    const int p = bat ? BS_POS[m] : pos + m;
    const u64 sl = bat ? (u64)m : (u64)slot0;
    const float a = tile[(2 * pr) * TS + mm], b = tile[(2 * pr + 1) * TS + mm];
    if (r < NQ + NKV) {
      const int rr = r < NQ ? r : r - NQ;
      float sn, cs;
      sincosf((float)p * c_inv_freq[(rr % HD) >> 1], &sn, &cs);
      const float o0 = a * cs - b * sn, o1 = a * sn + b * cs;
      if (r < NQ) {
        float* q = (float*)QB + (u64)m * NQ + r;
        q[0] = o0 * QSCALE;
        q[1] = o1 * QSCALE;
      } else {
#if KVROT
        *(float2*)((float*)KVST + (u64)m * 2 * NKV + rr) = make_float2(o0, o1);
#elif KV8
        kv8_put(kc + sl * KVS, ks + sl * KSS, rr, p, o0, o1);
#else
        *(u32*)(kc + sl * KVS + ((u64)(rr / HD) * MAXCTX + p) * HD + (rr % HD)) = pack_h2(o0, o1);
#endif
      }
    } else {
      const int rr = r - NQ - NKV;
#if KVROT
      *(float2*)((float*)KVST + (u64)m * 2 * NKV + NKV + rr) = make_float2(a, b);
#elif KV8
      kv8_put(vc + sl * KVS, vs + sl * KSS, rr, p, a, b);
#else
      *(u32*)(vc + sl * KVS + ((u64)(rr / HD) * MAXCTX + p) * HD + (rr % HD)) = pack_h2(a, b);
#endif
    }
  }
}
// residual add into X (wo, down)
FI void epi_resid(const float* tile, int R, int TS, int TM, int r0, int t0) {
  for (int i = threadIdx.x; i < R * TM; i += blockDim.x) {
    const int mm = i / R, row = i - mm * R;
    ((float*)X)[(u64)(t0 + mm) * D + r0 + row] += tile[row * TS + mm];
  }
}
// interleaved gate/up rows (2j, 2j+1) -> SwiGLU -> permuted fp16 input of down
FI void epi_swiglu(const float* tile, int R, int TS, int TM, int r0, int t0) {
  const int RP = R / 2;
  for (int i = threadIdx.x; i < RP * TM; i += blockDim.x) {
    const int mm = i / RP, j = i - mm * RP;
    const float g = tile[(2 * j) * TS + mm], u = tile[(2 * j + 1) * TS + mm];
    ((h16*)HBH)[(u64)(t0 + mm) * FFN + xp((r0 >> 1) + j)] = f2h(g / (1.0f + expf(-g)) * u);
  }
}

// Bit width dispatch for matrix i of a layer: SET has bit b when some layer stores
// that matrix with b bits (bit 0: Q4_0).  One instantiation per width present; with
// several, the width is read at run time (uniform over the grid: no divergence).
template <int SET>
struct WLast {
  static constexpr int v = (SET & 1) ? 0 : (SET & 4) ? 2 : 3;
};
template <int K, int M, int SET>
FI const float* w4_mma_l(const u8* __restrict__ wq, const u8* __restrict__ ws, int b, const h16* __restrict__ xh, int rg) {
  constexpr int L = WLast<SET>::v;
  if constexpr ((SET & 8) != 0 && L != 3) {
    if (b == 3) return w4_mma<K, M, 3>(wq, ws, xh, rg);
  }
  if constexpr ((SET & 4) != 0 && L != 2) {
    if (b == 2) return w4_mma<K, M, 2>(wq, ws, xh, rg);
  }
  return w4_mma<K, M, L>(wq, ws, xh, rg);
}
#define W4_MMA(K, M, layer, i, xh, rg) w4_mma_l<K, M, WSET##i>(WQS(layer, i), WSD(layer, i), WBITS(layer, i), xh, rg)

template <int M, bool BAT = false>
FI void qkv_body(int layer) {
  const float* tile = W4_MMA(D, M, layer, 0, (const h16*)XH, blockIdx.x);
  epi_qkv(tile, 32, M, M, blockIdx.x * 32, 0, layer, BAT);
}

// merge of the splits' partial softmax states of (rows qrow.., head h) by one warp:
// split weights are computed lane-parallel (warp max / sum), then the weighted partial
// outputs are summed with independent (unrolled) loads
template <int M>
FI void split_merge(const float* part, int nsplit, int qrow, int h, float* sww) {
  constexpr int DPL = HD / 32;
  const int lane = threadIdx.x & 31;
  for (int m = 0; m < M; ++m) {
    float mxl = -1e30f;
    for (int ss = lane; ss < nsplit; ss += 32) mxl = fmaxf(mxl, ldcg_f(part + (((u64)ss * PROWS + qrow + m) * NH + h) * (HD + 2)));
    const float MX = warp_max(mxl);
    float ll = 0.f;
    for (int ss = lane; ss < nsplit; ss += 32) {
      const float* pp = part + (((u64)ss * PROWS + qrow + m) * NH + h) * (HD + 2);
      const float w = exp2f(ldcg_f(pp) - MX);
      sww[ss] = w;
      ll = fmaf(w, ldcg_f(pp + 1), ll);
    }
    const float L = warp_sum(ll);
    __syncwarp();
    float o[DPL];
#pragma unroll
    for (int j = 0; j < DPL; ++j) o[j] = 0.f;
#pragma unroll 8
    for (int ss = 0; ss < nsplit; ++ss) {
      const float* pp = part + (((u64)ss * PROWS + qrow + m) * NH + h) * (HD + 2) + 2 + lane * DPL;
      const float w = sww[ss];
#pragma unroll
      for (int j = 0; j < DPL; ++j) o[j] = fmaf(w, ldcg_f(pp + j), o[j]);
    }
    __syncwarp();
    h16* out = (h16*)AOH + (qrow + m) * NQ;
    const float il = 1.0f / L;
#pragma unroll
    for (int j = 0; j < DPL; j += 2) *(u32*)(out + xp(h * HD + lane * DPL + j)) = pack_h2(o[j] * il, o[j + 1] * il);
  }
}

// ---------------------------------------------------------------------------------
// Flash-decoding attention.  Block (kv head, split): the G query heads that share the
// kv head are the G warps, so each K/V tile is fetched once (cp.async, double
// buffered) for all of them.  Lane owns HD/32 dims; the 32 partial dot products of a
// tile are reduced with a 31-shuffle reduce-scatter (lane j ends with position j).
// The last split block to finish (atomic ticket) merges the partial softmax states.
// attn_core: M query tokens of one sequence (rows qrow.. of QB / AOH, positions
// pos.., cache slot `slot`).  This block takes splits sblk*R .. sblk*R+R-1, a
// contiguous range of tiles streamed through one pipeline; the softmax state is
// written out and reset at every split boundary, so the result does not depend on
// R (batched decoding uses R > 1 and gets bit-identical outputs).  cnt: the ticket
// counter of this (row, kv head).
// ---------------------------------------------------------------------------------
template <int M, int R>
FI void attn_core(int layer, const int kvh, const int sblk, const int qrow, const int slot, const int pos, unsigned* cnt) {
  constexpr int NW = G, DPL = HD / 32, TL = 32;
#if KV8
  __shared__ __align__(16) signed char Ks[2][TL][HD];
  __shared__ __align__(16) signed char Vs[2][TL][HD];
  __shared__ __align__(16) h16 Kss[2][TL][HD / 32];
  __shared__ __align__(16) h16 Vss[2][TL][HD / 32];
#else
  __shared__ __align__(16) h16 Ks[2][TL][HD];
  __shared__ __align__(16) h16 Vs[2][TL][HD];
#endif
  __shared__ float sp[NW][TL];
  __shared__ float sw[NW][NSPLIT];
  __shared__ int s_last;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int T = pos + M;
  int chunk = (T + NSPLIT - 1) / NSPLIT;
  chunk = (chunk + TL - 1) / TL * TL;
  const int nsplit = (T + chunk - 1) / chunk, s0 = sblk * R;
  if (s0 >= nsplit) return;
  // positions of this block's splits
  const int p0 = s0 * chunk, p1 = min(T, (s0 + R) * chunk);
  const int h = kvh * NW + warp;
#if KV8
  const signed char* kc = (const signed char*)KC + (u64)slot * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const signed char* vc = (const signed char*)VC + (u64)slot * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const h16* ksc = (const h16*)KSC + (u64)slot * KSS + ((u64)layer * NKVH + kvh) * MAXCTX * (HD / 32);
  const h16* vsc = (const h16*)VSC + (u64)slot * KSS + ((u64)layer * NKVH + kvh) * MAXCTX * (HD / 32);
#else
  const h16* kc = (const h16*)KC + (u64)slot * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const h16* vc = (const h16*)VC + (u64)slot * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
#endif
  float* part = (float*)PART;
  float qv[M][DPL], mx[M], l[M], acc[M][DPL];
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int j = 0; j < DPL; ++j) {
      qv[m][j] = ((const float*)QB)[(qrow + m) * NQ + h * HD + lane * DPL + j];
      acc[m][j] = 0.f;
    }
    mx[m] = -1e30f;
    l[m] = 0.f;
  }
  const int ntile = (p1 - p0 + TL - 1) / TL;
#if KV8
  // int8 rows (16 B chunks) and the tile's scales (contiguous: 8 per 16 B chunk; a
  // chunk is fetched when its first position is in range, later ones read finite data)
  constexpr int CH = TL * HD / 16, CS = TL * (HD / 32) / 8;
  auto load = [&](int t) {
    const int base = p0 + t * TL, buf = t & 1;
    for (int c = tid; c < CH; c += NW * 32) {
      const int row = c / (HD / 16), col = (c % (HD / 16)) * 16;
      const bool ok = base + row < p1;
      const u64 off = (u64)(ok ? base + row : p0) * HD + col;
      cp_async16(&Ks[buf][row][col], kc + off, ok);
      cp_async16(&Vs[buf][row][col], vc + off, ok);
    }
    for (int c = tid; c < CS; c += NW * 32) {
      const int e = c * 8;
      const bool ok = base + e / (HD / 32) < p1;
      const u64 off = ok ? (u64)base * (HD / 32) + e : 0;
      cp_async16(&Kss[buf][0][0] + e, ksc + off, ok);
      cp_async16(&Vss[buf][0][0] + e, vsc + off, ok);
    }
    cp_commit();
  };
#else
  constexpr int CH = TL * HD / 8;
  auto load = [&](int t) {
    const int base = p0 + t * TL, buf = t & 1;
    for (int c = tid; c < CH; c += NW * 32) {
      const int row = c / (HD / 8), col = (c % (HD / 8)) * 8;
      const bool ok = base + row < p1;
      const u64 off = (u64)(ok ? base + row : p0) * HD + col;
      cp_async16(&Ks[buf][row][col], kc + off, ok);
      cp_async16(&Vs[buf][row][col], vc + off, ok);
    }
    cp_commit();
  };
#endif
  load(0);
  for (int t = 0; t < ntile; ++t) {
    if (t + 1 < ntile) {
      load(t + 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int buf = t & 1, base = p0 + t * TL;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v[TL];
#pragma unroll
      for (int j = 0; j < TL; ++j) {
        float sacc = 0.f;
#if KV8
        // a lane's DPL dims lie in one 32-dim scale group
        u32 kk;
        float ksj, kadd = 0.f;
        {
          if constexpr (DPL == 4) kk = *(const u32*)&Ks[buf][j][lane * 4];
          else kk = *(const unsigned short*)&Ks[buf][j][lane * DPL];
          ksj = h2f(Kss[buf][j][(lane * DPL) >> 5]);
        }
        if constexpr (DPL == 4) sacc = (qv[m][0] * s8f(kk, 0) + qv[m][1] * s8f(kk, 1) + qv[m][2] * s8f(kk, 2) + qv[m][3] * s8f(kk, 3)) * ksj + kadd;
        else sacc = (qv[m][0] * s8f(kk, 0) + qv[m][DPL - 1] * s8f(kk, 1)) * ksj + kadd;
#else
        const h16* kr = &Ks[buf][j][lane * DPL];
        if constexpr (DPL == 4) {
          const uint2 kk = *(const uint2*)kr;
          sacc = qv[m][0] * lo_f(kk.x) + qv[m][1] * hi_f(kk.x) + qv[m][2] * lo_f(kk.y) + qv[m][3] * hi_f(kk.y);
        } else {
          const u32 kk = *(const u32*)kr;
          sacc = qv[m][0] * lo_f(kk) + qv[m][DPL - 1] * hi_f(kk);
        }
#endif
        v[j] = sacc;
      }
      // reduce-scatter over the warp: afterwards lane j holds the score of position j
      // (level o: lanes with bit o set keep the upper half of their remaining
      // positions and receive the partner's partial sums for it)
      {
        const bool u16 = (lane & 16) != 0, u8 = (lane & 8) != 0, u4 = (lane & 4) != 0, u2 = (lane & 2) != 0, u1 = (lane & 1) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const float a = v[i], b = v[i + 16]; v[i] = (u16 ? b : a) + __shfl_xor_sync(FULLMASK, u16 ? a : b, 16); }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float a = v[i], b = v[i + 8]; v[i] = (u8 ? b : a) + __shfl_xor_sync(FULLMASK, u8 ? a : b, 8); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float a = v[i], b = v[i + 4]; v[i] = (u4 ? b : a) + __shfl_xor_sync(FULLMASK, u4 ? a : b, 4); }
#pragma unroll
        for (int i = 0; i < 2; ++i) { const float a = v[i], b = v[i + 2]; v[i] = (u2 ? b : a) + __shfl_xor_sync(FULLMASK, u2 ? a : b, 2); }
        { const float a = v[0], b = v[1]; v[0] = (u1 ? b : a) + __shfl_xor_sync(FULLMASK, u1 ? a : b, 1); }
      }
      const int pj = base + lane;
      const float sc = (pj < p1 && pj <= pos + m) ? v[0] : __int_as_float(0xff800000u);
      const float mnew = fmaxf(mx[m], warp_max(sc));
      const float corr = exp2f(mx[m] - mnew);
      const float pr = exp2f(sc - mnew);
      const float wsum = warp_sum(pr);
      l[m] = l[m] * corr + wsum;
      sp[warp][lane] = pr;
      __syncwarp();
#pragma unroll
      for (int j = 0; j < DPL; ++j) acc[m][j] *= corr;
#pragma unroll 8
      for (int j = 0; j < TL; ++j) {
#if KV8
        u32 vv;
        float vsj;
        {
          if constexpr (DPL == 4) vv = *(const u32*)&Vs[buf][j][lane * 4];
          else vv = *(const unsigned short*)&Vs[buf][j][lane * DPL];
          vsj = h2f(Vss[buf][j][(lane * DPL) >> 5]);
        }
        const float pv = sp[warp][j] * vsj;
        if constexpr (DPL == 4) {
          acc[m][0] = fmaf(pv, s8f(vv, 0), acc[m][0]);
          acc[m][1] = fmaf(pv, s8f(vv, 1), acc[m][1]);
          acc[m][2] = fmaf(pv, s8f(vv, 2), acc[m][2]);
          acc[m][3] = fmaf(pv, s8f(vv, 3), acc[m][3]);
        } else {
          acc[m][0] = fmaf(pv, s8f(vv, 0), acc[m][0]);
          acc[m][DPL - 1] = fmaf(pv, s8f(vv, 1), acc[m][DPL - 1]);
        }
#else
        const float pv = sp[warp][j];
        const h16* vr = &Vs[buf][j][lane * DPL];
        if constexpr (DPL == 4) {
          const uint2 vv = *(const uint2*)vr;
          acc[m][0] = fmaf(pv, lo_f(vv.x), acc[m][0]);
          acc[m][1] = fmaf(pv, hi_f(vv.x), acc[m][1]);
          acc[m][2] = fmaf(pv, lo_f(vv.y), acc[m][2]);
          acc[m][3] = fmaf(pv, hi_f(vv.y), acc[m][3]);
        } else {
          const u32 vv = *(const u32*)vr;
          acc[m][0] = fmaf(pv, lo_f(vv), acc[m][0]);
          acc[m][DPL - 1] = fmaf(pv, hi_f(vv), acc[m][DPL - 1]);
        }
#endif
      }
      __syncwarp();
      mx[m] = mnew;
    }
    // end of a split: write its partial softmax state, start the next split afresh
    if (t == ntile - 1 || ((t + 1) * TL) % chunk == 0) {
      const int s = s0 + (t * TL) / chunk;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float* pp = part + (((u64)s * PROWS + qrow + m) * NH + h) * (HD + 2);
        if (lane == 0) {
          pp[0] = mx[m];
          pp[1] = l[m];
        }
#pragma unroll
        for (int j = 0; j < DPL; ++j) {
          pp[2 + lane * DPL + j] = acc[m][j];
          acc[m][j] = 0.f;
        }
        mx[m] = -1e30f;
        l[m] = 0.f;
      }
    }
    __syncthreads();
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt, 1u) == (unsigned)((nsplit + R - 1) / R - 1);
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  split_merge<M>(part, nsplit, qrow, h, sw[warp]);
  if (tid == 0) atomicExch(cnt, 0u);
}
#if KVP
// ---------------------------------------------------------------------------------
// Flash-decoding over the packed cache on tensor cores.  Block (kv head, split): the
// G query heads x M tokens are the columns (n) of S^T = K Q^T and O^T = V^T P^T on
// mma.m16n8k16.  64-row tiles are cut into 16-row slices that the warps take; a warp
// reads its slices straight from global memory into registers, already in fragment
// order (see kv_front), so the main loop has no shared memory and no block barrier,
// and every code is expanded once (not once per query head).  Keys accumulate per
// scale group (S = sum_g s_g C_g + q.mu, the block mean through one more mma); values
// are expanded with their scales (fp16, as in the prefill path).  P is transposed in
// registers (movmatrix) and kept x 2^15 (fp16: P >= 2^-39 stays normal; scaling P by
// the value scales instead underflowed and cost 0.3 % perplexity).  With more than 8 columns the warps split the
// columns instead of (or as well as) the slices.  The warps' states are combined at
// the end of each split; the last block merges the splits.
// ---------------------------------------------------------------------------------
template <int M, int R>
FI void attnp_core(int layer, const int kvh, const int sblk, const int qrow, const int slot, const int pos, unsigned* cnt) {
  constexpr int NW = G, KS = HD / 16, NCH = HD / 64, MT = KVG / 16, NGK = HD / KVG;
  constexpr int ROWS = M * G, NT = (ROWS + 7) / 8;
  constexpr int NTP = NT <= 1 ? 1 : NT <= 2 ? 2 : NT <= 4 ? 4 : 8;
  constexpr int NPW = NTP > NW ? NTP / NW : 1;  // column tiles per warp
  constexpr int WG = NTP >= NW ? 1 : NW / NTP;  // warps sharing a column tile
  constexpr int NGW = NW / WG;
  __shared__ float so[NW][NPW * 8][HD + 2];
  __shared__ float sw[NW][NSPLIT];
  __shared__ int s_last;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int pg = warp / NGW, ng = warp % NGW;
  const int T = pos + M;
  int chunk = (T + NSPLIT - 1) / NSPLIT;
  chunk = (chunk + 63) / 64 * 64;
  const int nsplit = (T + chunk - 1) / chunk, s0 = sblk * R;
  if (s0 >= nsplit) return;
  const int p0 = s0 * chunk, p1 = min(T, (s0 + R) * chunk);
  const u64 hrow = (u64)layer * NKVH + kvh;
  const signed char* krg = (const signed char*)KRG + (u64)slot * RGST + hrow * RROWS * HD;
  const signed char* vrg = (const signed char*)VRG + (u64)slot * RGST + hrow * RROWS * HD;
  const h16* krs = (const h16*)KRGS + (u64)slot * RGSS + hrow * RROWS * (HD / 32);
  const h16* vrs = (const h16*)VRGS + (u64)slot * RGSS + hrow * RROWS * (HD / 32);
  const u32* kpc = (const u32*)((const unsigned char*)KC + (u64)slot * KPST + hrow * MAXCTX * KRB);
  const u32* vpc = (const u32*)((const unsigned char*)VC + (u64)slot * VPST + hrow * MAXCTX * VRB);
  const h16* kps = (const h16*)KSC + (u64)slot * KPSS + hrow * MAXCTX * NSG;
  const h16* vps = (const h16*)VSC + (u64)slot * KPSS + hrow * MAXCTX * NSG;
  const h16* kmb = (const h16*)KMB + (u64)slot * KMBS + hrow * MBLK * HD;
  const int FR = kv_front(pos);
  const CbT ktab = cb_tab(KCB), vtab = cb_tab(VCB);
  float* part = (float*)PART;
  // Q^T fragments (k = dim, n = column); column c: token c / G, head c % G
  u32 qf[NPW][KS][2];
  int lim[NPW][2];
#pragma unroll
  for (int nn = 0; nn < NPW; ++nn) {
    const int col = (ng * NPW + nn) * 8 + g;
    const bool ok = col < ROWS;
    const float* q = (const float*)QB + (u64)(qrow + (ok ? col / G : 0)) * NQ + (kvh * G + col % G) * HD;
#pragma unroll
    for (int s = 0; s < KS; ++s) {
      qf[nn][s][0] = ok ? pack_h2(q[16 * s + 2 * t], q[16 * s + 2 * t + 1]) : 0u;
      qf[nn][s][1] = ok ? pack_h2(q[16 * s + 2 * t + 8], q[16 * s + 2 * t + 9]) : 0u;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) lim[nn][e] = pos + min(((ng * NPW + nn) * 8 + 2 * t + e) / G, M - 1);
  }
  float o[NPW][KS][4], mx[NPW][2], l[NPW][2];
  auto reset = [&]() {
#pragma unroll
    for (int nn = 0; nn < NPW; ++nn) {
#pragma unroll
      for (int i = 0; i < KS; ++i) o[nn][i][0] = o[nn][i][1] = o[nn][i][2] = o[nn][i][3] = 0.f;
      mx[nn][0] = mx[nn][1] = -1e30f;
      l[nn][0] = l[nn][1] = 0.f;
    }
  };
  reset();
  const int ntile = (p1 - p0 + 63) / 64;
  for (int ti = 0; ti < ntile; ++ti) {
    const int base = p0 + ti * 64;
    const bool pk = base >= 64 && base < FR;
    const int rb = kv_ri(base);
    for (int sub = pg; sub < 4; sub += WG) {
      const int r0 = base + 16 * sub;
      float sc[NPW][4];
      if (pk) {
        const u32* kb = kpc + (u64)base * (KRB / 4) + sub * (NCH * KBITS * 32);
        u32 kw[NCH][KBITS];
#pragma unroll
        for (int c = 0; c < NCH; ++c)
#pragma unroll
          for (int b = 0; b < KBITS; ++b) kw[c][b] = kb[(c * KBITS + b) * 32 + lane];
        float ks[2][NGK];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int gr = 0; gr < NGK; ++gr) ks[rr][gr] = h2f(kps[(u64)(r0 + g + 8 * rr) * NSG + gr]);
        const h16* mu = kmb + (u64)(base >> 6) * HD;
        float acc[NPW][NGK][4], cm[NPW][4];
#pragma unroll
        for (int nn = 0; nn < NPW; ++nn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            cm[nn][e] = 0.f;
#pragma unroll
            for (int gr = 0; gr < NGK; ++gr) acc[nn][gr][e] = 0.f;
          }
        }
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
          u32 xs[4];
          chunk_nibs<KBITS>(kw[c], xs);
#pragma unroll
          for (int sp = 0; sp < 4; ++sp) {
            const int s = 4 * c + sp, gr = (16 * s) / KVG;
            u32 a[4], am[4];
            cb_h2(ktab, xs[sp], a[0], a[2]);
            cb_h2(ktab, xs[sp] >> 16, a[1], a[3]);
            am[0] = am[1] = *(const u32*)(mu + 16 * s + 2 * t);
            am[2] = am[3] = *(const u32*)(mu + 16 * s + 2 * t + 8);
#pragma unroll
            for (int nn = 0; nn < NPW; ++nn) {
              mma_f16(acc[nn][gr], a, qf[nn][s][0], qf[nn][s][1]);
              mma_f16(cm[nn], am, qf[nn][s][0], qf[nn][s][1]);
            }
          }
        }
#pragma unroll
        for (int nn = 0; nn < NPW; ++nn)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float v = cm[nn][e];
#pragma unroll
            for (int gr = 0; gr < NGK; ++gr) v = fmaf(ks[e >> 1][gr], acc[nn][gr][e], v);
            sc[nn][e] = v;
          }
      } else {
        // int8 ring rows (natural layout, 32-element scales)
        float acc[NPW][4];
#pragma unroll
        for (int nn = 0; nn < NPW; ++nn) acc[nn][0] = acc[nn][1] = acc[nn][2] = acc[nn][3] = 0.f;
        const int ri = rb + 16 * sub;
#pragma unroll
        for (int s = 0; s < KS; ++s) {
          u32 kk[2], k2[2];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int row = ri + g + 8 * rr;
            const signed char* kr = krg + (u64)row * HD + 16 * s + 4 * (t >> 1);
            kk[rr] = __byte_perm(*(const u32*)kr, *(const u32*)(kr + 8), (t & 1) ? 0x7632 : 0x5410);
            k2[rr] = (u32)krs[(u64)row * (HD / 32) + (s >> 1)] * 0x10001u;
          }
          const u32 a[4] = {hmul2_u(s8h2_lo(kk[0]), k2[0]), hmul2_u(s8h2_lo(kk[1]), k2[1]), hmul2_u(s8h2_hi(kk[0]), k2[0]), hmul2_u(s8h2_hi(kk[1]), k2[1])};
#pragma unroll
          for (int nn = 0; nn < NPW; ++nn) mma_f16(acc[nn], a, qf[nn][s][0], qf[nn][s][1]);
        }
#pragma unroll
        for (int nn = 0; nn < NPW; ++nn)
#pragma unroll
          for (int e = 0; e < 4; ++e) sc[nn][e] = acc[nn][e];
      }
      // causal / range mask and online softmax (base 2, probabilities x 2^15)
      u32 pb[NPW][2];
#pragma unroll
      for (int nn = 0; nn < NPW; ++nn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int pa = r0 + g + 8 * (e >> 1);
          if (!(pa < p1 && pa <= lim[nn][e & 1])) sc[nn][e] = __int_as_float(0xff800000u);
        }
        float rm0 = fmaxf(sc[nn][0], sc[nn][2]), rm1 = fmaxf(sc[nn][1], sc[nn][3]);
#pragma unroll
        for (int of = 4; of < 32; of <<= 1) {
          rm0 = fmaxf(rm0, __shfl_xor_sync(FULLMASK, rm0, of));
          rm1 = fmaxf(rm1, __shfl_xor_sync(FULLMASK, rm1, of));
        }
        const float mn0 = fmaxf(mx[nn][0], rm0), mn1 = fmaxf(mx[nn][1], rm1);
        const float c0 = exp2f(mx[nn][0] - mn0), c1 = exp2f(mx[nn][1] - mn1);
        mx[nn][0] = mn0;
        mx[nn][1] = mn1;
        const float e0 = exp2f(sc[nn][0] - mn0 + 15.f), e1 = exp2f(sc[nn][1] - mn1 + 15.f);
        const float e2 = exp2f(sc[nn][2] - mn0 + 15.f), e3 = exp2f(sc[nn][3] - mn1 + 15.f);
        l[nn][0] = fmaf(l[nn][0], c0, e0 + e2);
        l[nn][1] = fmaf(l[nn][1], c1, e1 + e3);
#pragma unroll
        for (int i = 0; i < KS; ++i) {
          o[nn][i][0] *= c0;
          o[nn][i][1] *= c1;
          o[nn][i][2] *= c0;
          o[nn][i][3] *= c1;
        }
        pb[nn][0] = movtrans(pack_h2(e0, e1));
        pb[nn][1] = movtrans(pack_h2(e2, e3));
      }
      if (pk) {
        const u32* vb = vpc + (u64)base * (VRB / 4) + sub * (NCH * VBITS * 32);
        u32 vw[NCH][VBITS];
#pragma unroll
        for (int c = 0; c < NCH; ++c)
#pragma unroll
          for (int b = 0; b < VBITS; ++b) vw[c][b] = vb[(c * VBITS + b) * 32 + lane];
        // scales of rows (2t, 2t+1) and (2t+8, 2t+9) per group, applied to the levels
        // (fp16, as the prefill path expands them)
        const h16* vsb = vps + (u64)base * NSG + 16 * sub + 2 * t;
        u32 vs[NGK][2];
#pragma unroll
        for (int gr = 0; gr < NGK; ++gr) {
          vs[gr][0] = *(const u32*)(vsb + gr * 64);
          vs[gr][1] = *(const u32*)(vsb + gr * 64 + 8);
        }
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
          u32 xs[4];
          chunk_nibs<VBITS>(vw[c], xs);
#pragma unroll
          for (int ip = 0; ip < 4; ++ip) {
            const int im = 4 * c + ip, gr = im / MT;
            u32 a[4];
            cb_h2(vtab, xs[ip], a[0], a[1]);
            cb_h2(vtab, xs[ip] >> 16, a[2], a[3]);
            a[0] = hmul2_u(a[0], vs[gr][0]);
            a[1] = hmul2_u(a[1], vs[gr][0]);
            a[2] = hmul2_u(a[2], vs[gr][1]);
            a[3] = hmul2_u(a[3], vs[gr][1]);
#pragma unroll
            for (int nn = 0; nn < NPW; ++nn) mma_f16(o[nn][im], a, pb[nn][0], pb[nn][1]);
          }
        }
      } else {
        // ring values: the lane's 2 MT dims of each scale group, rows 2t, 2t+1 (ph 0)
        // and 2t+8, 2t+9 (ph 1) of the slice; rows past the sequence read as zero
        const int ri = rb + 16 * sub;
#pragma unroll
        for (int gr = 0; gr < NGK; ++gr) {
          const int d0 = KVG * gr + 2 * MT * g;
          u32 wv[2][2][(MT + 1) / 2], s2[2];
#pragma unroll
          for (int ph = 0; ph < 2; ++ph) {
            h16 sv[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int rr = 2 * t + 8 * ph + e;
              const bool ok = r0 + rr < T;
              const signed char* vr = vrg + (u64)(ri + rr) * HD + d0;
              if constexpr (MT >= 4) {
                const uint2 x = ok ? *(const uint2*)vr : make_uint2(0u, 0u);
                wv[ph][e][0] = x.x;
                wv[ph][e][1] = x.y;
              } else {
                wv[ph][e][0] = ok ? *(const u32*)vr : 0u;
              }
              sv[e] = ok ? vrs[(u64)(ri + rr) * (HD / 32) + d0 / 32] : (h16)0;
            }
            s2[ph] = (u32)sv[0] | ((u32)sv[1] << 16);
          }
#pragma unroll
          for (int ip = 0; ip < MT; ++ip) {
            const int im = gr * MT + ip;
            const u32 sel = (ip & 1) ? 0x7362 : 0x5140;
            const u32 x0 = __byte_perm(wv[0][0][ip >> 1], wv[0][1][ip >> 1], sel);
            const u32 x1 = __byte_perm(wv[1][0][ip >> 1], wv[1][1][ip >> 1], sel);
            const u32 a[4] = {hmul2_u(s8h2_lo(x0), s2[0]), hmul2_u(s8h2_hi(x0), s2[0]), hmul2_u(s8h2_lo(x1), s2[1]), hmul2_u(s8h2_hi(x1), s2[1])};
#pragma unroll
            for (int nn = 0; nn < NPW; ++nn) mma_f16(o[nn][im], a, pb[nn][0], pb[nn][1]);
          }
        }
      }
    }
    // end of a split: combine the warps' states, write the split's partial state
    if (ti == ntile - 1 || ((ti + 1) * 64) % chunk == 0) {
      const int sidx = s0 + (ti * 64) / chunk;
#pragma unroll
      for (int nn = 0; nn < NPW; ++nn) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float ls = l[nn][e];
          ls += __shfl_xor_sync(FULLMASK, ls, 4);
          ls += __shfl_xor_sync(FULLMASK, ls, 8);
          ls += __shfl_xor_sync(FULLMASK, ls, 16);
          const int cl = nn * 8 + 2 * t + e;
          if (g == 0) {
            so[warp][cl][0] = mx[nn][e];
            so[warp][cl][1] = ls;
          }
#pragma unroll
          for (int i = 0; i < KS; ++i) {
            so[warp][cl][2 + vdim(i, g)] = o[nn][i][e];
            so[warp][cl][2 + vdim(i, g + 8)] = o[nn][i][2 + e];
          }
        }
      }
      __syncthreads();
      for (int idx = tid; idx < NGW * NPW * 8 * (HD + 2); idx += NW * 32) {
        const int ngi = idx / (NPW * 8 * (HD + 2)), rem = idx % (NPW * 8 * (HD + 2)), cl = rem / (HD + 2), d = rem % (HD + 2);
        const int col = ngi * NPW * 8 + cl;
        if (col >= ROWS) continue;
        float MX = -1e30f;
#pragma unroll
        for (int q = 0; q < WG; ++q) MX = fmaxf(MX, so[q * NGW + ngi][cl][0]);
        float v = MX;
        if (d > 0) {
          v = 0.f;
#pragma unroll
          for (int q = 0; q < WG; ++q) v = fmaf(exp2f(so[q * NGW + ngi][cl][0] - MX), so[q * NGW + ngi][cl][d], v);
        }
        part[(((u64)sidx * PROWS + qrow + col / G) * NH + kvh * G + col % G) * (HD + 2) + d] = v;
      }
      __syncthreads();
      reset();
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt, 1u) == (unsigned)((nsplit + R - 1) / R - 1);
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  split_merge<M>(part, nsplit, qrow, kvh * NW + warp, sw[warp]);
  if (tid == 0) atomicExch(cnt, 0u);
}
#endif
// M consecutive tokens of the sequence in slot ST_SLOT (decoding, prompt tails,
// speculative verification)
template <int M>
FI void attn_body(int layer) {
#if KVP
  attnp_core<M, 1>(layer, blockIdx.x, blockIdx.y, 0, ST_SLOT, ST_I(0), ST_CNT + blockIdx.x);
#else
  attn_core<M, 1>(layer, blockIdx.x, blockIdx.y, 0, ST_SLOT, ST_I(0), ST_CNT + blockIdx.x);
#endif
}
// batched decoding: B slots, one token each (grid.y = BNS split blocks x B; a block
// takes BR splits, so a slot needs few blocks).  Inactive slots only zero their
// attention output.
#define BR(B) ((B) >= 2 ? (B) / 2 : 1)
#define BNS(B) ((NSPLIT + BR(B) - 1) / BR(B))
template <int B>
FI void battn_body(int layer) {
  const int m = blockIdx.y / BNS(B), sblk = blockIdx.y % BNS(B), kvh = blockIdx.x;
  if (!BS_ACT[m]) {
    if (sblk == 0)
      for (int i = threadIdx.x; i < G * HD; i += blockDim.x) ((h16*)AOH)[(u64)m * NQ + xp(kvh * G * HD + i)] = 0;
    return;
  }
#if KVP
  attnp_core<1, BR(B)>(layer, kvh, sblk, m, m, BS_POS[m], ST_CNT + m * NKVH + kvh);
#else
  attn_core<1, BR(B)>(layer, kvh, sblk, m, m, BS_POS[m], ST_CNT + m * NKVH + kvh);
#endif
}

// output projection + residual
template <int M>
FI void wo_body(int layer) {
  const float* tile = W4_MMA(NQ, M, layer, 1, (const h16*)AOH, blockIdx.x);
  epi_resid(tile, 32, M, M, blockIdx.x * 32, 0);
}

// interleaved gate/up projection + SwiGLU
template <int M>
FI void gu_body(int layer) {
  const float* tile = W4_MMA(D, M, layer, 2, (const h16*)XH, blockIdx.x);
  epi_swiglu(tile, 32, M, M, blockIdx.x * 32, 0);
}

// down projection + residual
template <int M>
FI void dn_body(int layer) {
  const float* tile = W4_MMA(FFN, M, layer, 3, (const h16*)HBH, blockIdx.x);
  epi_resid(tile, 32, M, M, blockIdx.x * 32, 0);
}

// output layer + greedy argmax (64-bit key: order-preserving value | ~index, so ties
// resolve to the lowest token id); optional logits dump for validation
template <int M>
FI void lm_body(int prow) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if LM_MODE == 1
  const int r0 = blockIdx.x * 32;
  const float* tile = w4_mma<D, M, LM_WB>((const u8*)LM_QS, (const u8*)LM_SD, (const h16*)XH, blockIdx.x);
  for (int m = warp; m < M; m += 8) {
    const float v = tile[lane * M + m];
#if NLOG > 0
    const int pi = ST_I(0) + (prow == -2 ? PROMPT_LEFT - 1 : prow) + m;
    if (pi < NLOG) ((float*)LOGITS)[(u64)pi * V + r0 + lane] = v;
#endif
    u64 key = ((u64)ord_f(v) << 32) | (u64)(0xFFFFFFFFu - (u32)(r0 + lane));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const u64 other = __shfl_xor_sync(FULLMASK, key, o);
      key = other > key ? other : key;
    }
    if (lane == 0) atomicMax(ST_BEST + m, key);
  }
#else
  const int r0 = (blockIdx.x * 8 + warp) * 4;
  __shared__ u64 sb[8][M];
  float acc[4][M];
  const bool ok = r0 < V;
  if (ok) gemv_f16<D, M>((const h16*)LM_W, (const float*)XN, r0, acc);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      u64 best = 0;
      if (ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float v = acc[j][m];
#if NLOG > 0
          const int pi = ST_I(0) + (prow == -2 ? PROMPT_LEFT - 1 : prow) + m;
          if (pi < NLOG) ((float*)LOGITS)[(u64)pi * V + r0 + j] = v;
#endif
          const u64 key = ((u64)ord_f(v) << 32) | (u64)(0xFFFFFFFFu - (u32)(r0 + j));
          best = key > best ? key : best;
        }
      }
      sb[warp][m] = best;
    }
  }
  __syncthreads();
  if (threadIdx.x < M) {
    u64 b = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) b = sb[w][threadIdx.x] > b ? sb[w][threadIdx.x] : b;
    atomicMax(ST_BEST + threadIdx.x, b);
  }
#endif
}

// ---------------------------------------------------------------------------------
// Two-stage output head (LM_MODE 2).  Stage 1: 4-bit copy of the output layer on
// tensor cores -> approximate logits (L2 resident) and their per-token maximum.
// Stage 2: every row whose approximate logit is within tau of that maximum is
// re-scored exactly against the fp16 output layer (pinned host memory, read through
// unified addressing: only the candidate rows cross PCIe); the argmax of the exact
// scores is final, so the result equals the exact head whenever the true argmax is a
// candidate (tau is calibrated against the exact head).
// ---------------------------------------------------------------------------------
template <int M>
FI void lmq_body(int prow) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 32;
  const float* tile = w4_mma<D, M, LM_WB>((const u8*)LM_QS, (const u8*)LM_SD, (const h16*)XH, blockIdx.x);
  for (int m = warp; m < M; m += 8) {
    const float v = tile[lane * M + m];
    ((float*)LGA)[(u64)m * V + r0 + lane] = v;
#if NLOG > 0
    const int pi = ST_I(0) + (prow == -2 ? PROMPT_LEFT - 1 : prow) + m;
    if (pi < NLOG) ((float*)LOGITS)[(u64)pi * V + r0 + lane] = v;
#endif
    u32 o = ord_f(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) o = max(o, __shfl_xor_sync(FULLMASK, o, s));
    if (lane == 0) atomicMax(ST_AMAX + m, o);
  }
}

template <int M>
FI void lmr_body() {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, m = blockIdx.y;
  const int r0 = (blockIdx.x * 8 + warp) * 32;
  if (r0 >= V) return;
  const float thr = unord_f(ST_AMAX[m]) - ST_F(4);
  const float v = r0 + lane < V ? ((const float*)LGA)[(u64)m * V + r0 + lane] : -3.0e38f;
  u32 mask = __ballot_sync(FULLMASK, v >= thr);
  const float* x = (const float*)XN + m * D;
  while (mask) {
    const int row = r0 + __ffs(mask) - 1;
    mask &= mask - 1;
    const h16* w = (const h16*)LM_W + (u64)row * D;
    float s = 0.f;
#pragma unroll 4
    for (int k = lane * 8; k < D; k += 256) {
      const uint4 wv = *(const uint4*)(w + k);
      const float4 x0 = __ldg((const float4*)(x + k)), x1 = __ldg((const float4*)(x + k + 4));
      s = fmaf(lo_f(wv.x), x0.x, s);
      s = fmaf(hi_f(wv.x), x0.y, s);
      s = fmaf(lo_f(wv.y), x0.z, s);
      s = fmaf(hi_f(wv.y), x0.w, s);
      s = fmaf(lo_f(wv.z), x1.x, s);
      s = fmaf(hi_f(wv.z), x1.y, s);
      s = fmaf(lo_f(wv.w), x1.z, s);
      s = fmaf(hi_f(wv.w), x1.w, s);
    }
    s = warp_sum(s);
    if (lane == 0) {
      atomicMax(ST_BEST + m, ((u64)ord_f(s) << 32) | (u64)(0xFFFFFFFFu - (u32)row));
      atomicAdd((unsigned*)ST + 3, 1u);
    }
  }
}

// ---------------------------------------------------------------------------------
// Prefill (chunks of PF prompt tokens): 4-bit weights x fp16 activations as a real
// GEMM.  Block = 128 output rows (4 row groups) x 64 tokens; 8 warps = 4 row groups x
// 2 token halves, each warp 2 m16 tiles x 4 n8 tiles.  Per 32-wide k block the
// weights (4 x 512 B, already in fragment order), their scales and the 64 tokens'
// activations (64 x 64 B, permuted layout) are staged by a 4-deep cp.async pipeline;
// A fragments are dequantised from shared memory exactly as in w4_mma.  Grid x runs
// over token tiles so the blocks that share a row block's weights run together (L2).
// The result tile [128][65] (padded) reuses the pipeline's shared memory.
// ---------------------------------------------------------------------------------
#define PF_STAGES 4
#define PF_TS 65
// int32 tensor-core sum -> float without cvt (see w8_gemm)
#define W8_BIAS 0x4B400000
FI float w8_f(int c) { return __int_as_float(c) - 12582912.f; }
// int8 GEMM pipeline: I8_KS k blocks per stage, I8_STAGES stages (measured on the
// 4060 Laptop, 8B, 256-token chunks: (4, 2) 3020 tok/s > (2, 4) 2779 > (2, 3) 2715 >
// (1, 4) 2592; the tensor cores are not the limit, barriers and load latency are)
#ifndef I8_KS
#define I8_KS 4
#endif
#ifndef I8_STAGES
#define I8_STAGES 2
#endif
#if PF_I8 && I8_STAGES * I8_KS * 4608 > 128 * PF_TS * 4
#define PF_SMEM (I8_STAGES * I8_KS * 4608)
#else
#define PF_SMEM (128 * PF_TS * 4)
#endif
template <int K, int WB = 0>
FI void w4_gemm(const u8* __restrict__ wq, const u8* __restrict__ ws, const h16* __restrict__ xh, int ntok, u8* sm);
// w4_gemm for matrix i of a layer (bit width dispatch as w4_mma_l)
template <int K, int SET>
FI void w4_gemm_l(const u8* __restrict__ wq, const u8* __restrict__ ws, int b, const h16* __restrict__ xh, int ntok, u8* sm) {
  constexpr int L = WLast<SET>::v;
  if constexpr ((SET & 8) != 0 && L != 3) {
    if (b == 3) return w4_gemm<K, 3>(wq, ws, xh, ntok, sm);
  }
  if constexpr ((SET & 4) != 0 && L != 2) {
    if (b == 2) return w4_gemm<K, 2>(wq, ws, xh, ntok, sm);
  }
  w4_gemm<K, L>(wq, ws, xh, ntok, sm);
}
#define W4_GEMM(K, layer, i, xh, nt, sm) w4_gemm_l<K, WSET##i>(WQS(layer, i), WSD(layer, i), WBITS(layer, i), xh, nt, sm)
template <int K, int WB>
FI void w4_gemm(const u8* __restrict__ wq, const u8* __restrict__ ws, const h16* __restrict__ xh, int ntok, u8* sm) {
  constexpr int NB = K / 32, SG = WB ? WSG : 1, RGB = WB ? WB * 128 : 512, NW16 = 4 * RGB / 16;
  static_assert(PF_STAGES * 6400 <= PF_SMEM, "smem");
  u8* Ws = sm;
  u8* Ss = sm + PF_STAGES * 2048;
  u8* Xs = sm + PF_STAGES * 2304;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp & 3, wt = warp >> 2, rb = blockIdx.y, t0 = blockIdx.x * 64;
  auto load = [&](int st, int kb) {
    for (int c = tid; c < NW16 + 16 + 256; c += 256) {
      if (c < NW16) {
        const int i = c / (RGB / 16), j = c % (RGB / 16);
        cp_async16(Ws + st * 2048 + i * RGB + j * 16, wq + ((u64)(rb * 4 + i) * NB + kb) * RGB + j * 16, true);
      } else if (c < NW16 + 16) {
        const int i = (c - NW16) >> 2, j = (c - NW16) & 3;
        cp_async16(Ss + st * 256 + i * 64 + j * 16, ws + ((u64)(rb * 4 + i) * (NB / SG) + kb / SG) * 64 + j * 16, true);
      } else {
        const int tok = (c - NW16 - 16) >> 2, j = (c - NW16 - 16) & 3;
        const bool v = t0 + tok < ntok;
        cp_async16(Xs + st * 4096 + tok * 64 + j * 16, xh + (u64)(v ? t0 + tok : 0) * K + kb * 32 + j * 8, v);
      }
    }
  };
#pragma unroll
  for (int st = 0; st < PF_STAGES - 1; ++st) {
    if (st < NB) load(st, st);
    cp_commit();
  }
  float acc[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;
  for (int kb = 0; kb < NB; ++kb) {
    cp_wait<PF_STAGES - 2>();
    __syncthreads();
    {
      const int nk = kb + PF_STAGES - 1;
      if (nk < NB) load(nk % PF_STAGES, nk);
      cp_commit();
    }
    const int st = kb % PF_STAGES;
    u32 af[4][4];
    if constexpr (WB == 0) {
      const v4 q = *(const v4*)(Ws + st * 2048 + wr * 512 + lane * 16);
#pragma unroll
      for (int f = 0; f < 4; ++f) deq8(q.v[f], af[f]);
    } else {
#if WQ
      u32 w[WB];
#pragma unroll
      for (int b = 0; b < WB; ++b) w[b] = *(const u32*)(Ws + st * 2048 + wr * RGB + (b * 32 + lane) * 4);
      wq_frags<WB>(w, wq_tab<WB>(), af);
#endif
    }
    const uint2 sc = *(const uint2*)(Ss + st * 256 + wr * 64 + g * 8);
    uint4 b[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) b[nt] = *(const uint4*)(Xs + st * 4096 + (wt * 32 + nt * 8 + g) * 64 + t * 16);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const u32 sx = mt ? sc.y : sc.x;
      const float dg = lo_f(sx), dg8 = hi_f(sx);
      const u32(&a0)[4] = af[2 * mt];
      const u32(&a1)[4] = af[2 * mt + 1];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        mma_f16(c, a0, b[nt].x, b[nt].y);
        mma_f16(c, a1, b[nt].z, b[nt].w);
        acc[mt][nt][0] = fmaf(dg, c[0], acc[mt][nt][0]);
        acc[mt][nt][1] = fmaf(dg, c[1], acc[mt][nt][1]);
        acc[mt][nt][2] = fmaf(dg8, c[2], acc[mt][nt][2]);
        acc[mt][nt][3] = fmaf(dg8, c[3], acc[mt][nt][3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  float* tile = (float*)sm;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = wr * 32 + mt * 16 + g + ((i & 2) ? 8 : 0), tok = wt * 32 + nt * 8 + 2 * t + (i & 1);
        tile[row * PF_TS + tok] = acc[mt][nt][i];
      }
  __syncthreads();
}

#if PF_I8
// ---------------------------------------------------------------------------------
// int8 prefill GEMM (PF_I8): activations quantised to int8 per token and group of
// 32 XG inputs (k_q8: XQB bytes, XQS scales), weights as int8 levels (Q4_0: q - 8;
// codebooks: WCB*_I8 levels times WCB*_S), mma.m16n8k32.s8 summed in int32 over a
// weight scale group and then converted with weight scale x activation scale.  The
// 32 inputs of a k block keep the fp16 layout's permutation (xp), so lane t's 8
// bytes are the s8 fragments' k slots 4t..4t+3 and 16+4t..16+4t+3, and the codes of
// w4_gemm's fp16 fragments become the s8 A fragments without being moved: rows g of
// a fragment word are the nibbles that went to its fp16 registers 0 and 2, rows g+8
// those of registers 1 and 3.
// ---------------------------------------------------------------------------------
FI void mma_s8(int (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Q4_0 fragment word (deq8's nibble order) -> int8 (q - 8) of row g and of row g + 8:
// bytes (0, 2, 1, 3) put the nibbles in k order; t = q ^ 8 sign-extended from 4 bits
FI void q4_s8(u32 w, u32& lo, u32& hi) {
  const u32 p = __byte_perm(w, 0, 0x3120);
  const u32 tl = (p & 0x0F0F0F0Fu) ^ 0x08080808u, th = ((p >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
  lo = (tl & 0x08080808u) * 0x1Eu + tl;
  hi = (th & 0x08080808u) * 0x1Eu + th;
}
#if WQ
// codebook codes of a fragment word (cb_h2's order: nibbles 0, 1, 4, 5 -> row g,
// 2, 3, 6, 7 -> row g + 8) -> int8 levels
template <int BITS>
FI void cb_s8(u32 xs, u32& lo, u32& hi) {
  const u32 sg = __byte_perm(xs, 0, 0x0020), sh = __byte_perm(xs, 0, 0x0031);
  if constexpr (BITS == 3) {
    lo = __byte_perm(WCB3_I8L, WCB3_I8H, sg);
    hi = __byte_perm(WCB3_I8L, WCB3_I8H, sh);
  } else {
    lo = __byte_perm(WCB2_I8, 0u, sg);
    hi = __byte_perm(WCB2_I8, 0u, sh);
  }
}
#endif
// I8_KS k blocks per pipeline stage (fewer barriers per mma), I8_STAGES stages
template <int K, int WB>
FI void w8_gemm(const u8* __restrict__ wq, const u8* __restrict__ ws, const u8* __restrict__ xq, int ntok, u8* sm) {
  constexpr int NB = K / 32, SG = WB ? WSG : 1, RGB = WB ? WB * 128 : 512, NW16 = 4 * RGB / 16;
  constexpr int KS = I8_KS, SB = KS * 4608, NC = NW16 + 16 + 128 + 16;
  static_assert(I8_STAGES * SB <= PF_SMEM && NB % KS == 0 && (XG % SG == 0 || SG % XG == 0), "smem / groups");
  // The int32 sums start at the bit pattern of 1.5 * 2^23 (W8_BIAS), so that a sum
  // reads as the float 1.5 * 2^23 + sum: exact while |sum| < 2^22, i.e. for scale
  // groups of up to 256 inputs of |level| <= 127.  One full-rate float subtraction
  // then replaces cvt.rn.f32.s32, which runs at 16 per clock per SM on sm_89 (an
  // eighth of the FMA rate).
  static_assert(32 * (SG < XG ? SG : XG) * 127 * 127 < (1 << 22), "int32 sums must stay below 2^22");
  // stage st, sub-block j: weights, weight scales, int8 activations, activation scales
#define W8_WS(st, j) (sm + (st) * SB + (j) * 2048)
#define W8_SS(st, j) (sm + (st) * SB + KS * 2048 + (j) * 256)
#define W8_XS(st, j) (sm + (st) * SB + KS * 2304 + (j) * 2048)
#define W8_XD(st, j) (sm + (st) * SB + KS * 4352 + (j) * 256)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.y, t0 = blockIdx.x * 64;
  // warp tile: W8_TILE 1 = 16 rows x 64 tokens (half mh of 32-row group rg: every
  // warp decodes only its own weights), else 32 rows x 32 tokens
#if W8_TILE == 1
  constexpr int MT = 1, NT = 8;
  const int rg = warp >> 1, mh = warp & 1, tb = 0;
#else
  constexpr int MT = 2, NT = 4;
  const int rg = warp & 3, mh = 0, tb = (warp >> 2) * 32;
#endif
  // Copy plan of this thread, the same in every sub-block j of every stage: chunk c
  // (16 bytes) of a sub-block is a weight chunk, a weight scale chunk, an activation
  // chunk or an activation scale chunk; its source advances with the k block.  The
  // scale chunks are only copied for the sub-blocks that end a scale group (the
  // conversion reads them there).
  constexpr int NCT = (NC + 255) / 256;
  const u8* csrc[NCT];
  u32 cdst[NCT];
  int ckind[NCT];
  bool cval[NCT];
  const u32 sm0 = smem_addr(sm);
#pragma unroll
  for (int q = 0; q < NCT; ++q) {
    const int c = tid + q * 256;
    ckind[q] = c < NW16 ? 0 : c < NW16 + 16 ? 1 : c < NW16 + 144 ? 2 : c < NC ? 3 : 4;
    cval[q] = true;
    if (c < NW16) {
      const int i = c / (RGB / 16), jj = c % (RGB / 16);
      csrc[q] = wq + (u64)(rb * 4 + i) * NB * RGB + jj * 16;
      cdst[q] = sm0 + i * RGB + jj * 16;
    } else if (c < NW16 + 16) {
      const int i = (c - NW16) >> 2, jj = (c - NW16) & 3;
      csrc[q] = ws + (u64)(rb * 4 + i) * (NB / SG) * 64 + jj * 16;
      cdst[q] = sm0 + KS * 2048 + i * 64 + jj * 16;
    } else if (c < NW16 + 144) {
      const int tok = (c - NW16 - 16) >> 1, jj = (c - NW16 - 16) & 1;
      cval[q] = t0 + tok < ntok;
      csrc[q] = xq + (u64)(cval[q] ? t0 + tok : 0) * K + jj * 16;
      cdst[q] = sm0 + KS * 2304 + tok * 32 + jj * 16;
    } else {
      // the activation scales of the 64 tokens (rows past ntok: whatever the buffer
      // holds; their columns are not stored)
      const int jj = c - NW16 - 144;
      csrc[q] = (const u8*)XQS + (u64)(t0 + jj * 4) * 4;
      cdst[q] = sm0 + KS * 4352 + jj * 16;
    }
  }
  auto load = [&](int st, int kb0) {
#pragma unroll
    for (int j = 0; j < KS; ++j) {
      const int kb = kb0 + j;
      const bool conv = (kb + 1) % SG == 0 || (kb + 1) % XG == 0;
#pragma unroll
      for (int q = 0; q < NCT; ++q) {
        const int k = ckind[q];
        if (k == 4 || ((k == 1 || k == 3) && !conv)) continue;
        const u64 off = k == 0 ? (u64)kb * RGB : k == 1 ? (u64)(kb / SG) * 64 : k == 2 ? (u64)kb * 32 : (u64)(kb / XG) * PF * 4;
        const u32 d = cdst[q] + st * SB + j * (k == 1 || k == 3 ? 256 : 2048);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(csrc[q] + off), "r"(cval[q] ? 16 : 0) : "memory");
      }
    }
  };
#pragma unroll
  for (int st = 0; st < I8_STAGES - 1; ++st) {
    if (st * KS < NB) load(st, st * KS);
    cp_commit();
  }
  float acc[MT][NT][4];
  int ci[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f, ci[mt][nt][i] = W8_BIAS;
#if WQ
  const float cbs = WB == 3 ? WCB3_S : WB == 2 ? WCB2_S : 1.f;
#else
  const float cbs = 1.f;
#endif
  for (int kb0 = 0; kb0 < NB; kb0 += KS) {
#if W8_DIAG == 3
    // diagnostic: no copies after the first stage
    if (kb0 == 0) cp_wait<0>();
    __syncthreads();
    const int st = 0;
#else
    cp_wait<I8_STAGES - 2>();
    __syncthreads();
    {
      const int nk = kb0 + (I8_STAGES - 1) * KS;
      if (nk < NB) load((nk / KS) % I8_STAGES, nk);
      cp_commit();
    }
    const int st = (kb0 / KS) % I8_STAGES;
#endif
#pragma unroll
    for (int j = 0; j < KS; ++j) {
      const int kb = kb0 + j;
      u32 a8[MT][4];
      // fragment words: tile mt slab s -> fw[2 mt + s]
      u32 fw[4];
      if constexpr (WB == 0) {
        const v4 q = *(const v4*)(W8_WS(st, j) + rg * 512 + lane * 16);
#pragma unroll
        for (int f = 0; f < 4; ++f) fw[f] = q.v[f];
      } else {
#if WQ
        u32 w[WB];
#pragma unroll
        for (int bb = 0; bb < WB; ++bb) w[bb] = *(const u32*)(W8_WS(st, j) + rg * RGB + (bb * 32 + lane) * 4);
        chunk_nibs<WB>(w, fw);
#endif
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // MT = 1: the warp's half mh (a select, not a dynamic register index)
        const u32 f0 = MT == 2 ? fw[2 * mt] : (mh ? fw[2] : fw[0]);
        const u32 f1 = MT == 2 ? fw[2 * mt + 1] : (mh ? fw[3] : fw[1]);
#if W8_DIAG == 2
        // diagnostic: no dequant
        a8[mt][0] = f0; a8[mt][1] = f0 ^ 0x1111u; a8[mt][2] = f1; a8[mt][3] = f1 ^ 0x1111u;
        continue;
#endif
        if constexpr (WB == 0) {
          q4_s8(f0, a8[mt][0], a8[mt][1]);
          q4_s8(f1, a8[mt][2], a8[mt][3]);
        } else {
#if WQ
          cb_s8<WB>(f0, a8[mt][0], a8[mt][1]);
          cb_s8<WB>(f1, a8[mt][2], a8[mt][3]);
#endif
        }
      }
      uint2 b[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#if W8_DIAG == 4
        // diagnostic: one activation fragment load per k block
        if (nt) { b[nt] = make_uint2(b[0].x ^ nt, b[0].y); continue; }
#endif
        b[nt] = *(const uint2*)(W8_XS(st, j) + (tb + nt * 8 + g) * 32 + t * 8);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_s8(ci[mt][nt], a8[mt], b[nt].x, b[nt].y);
      if ((kb + 1) % SG == 0 || (kb + 1) % XG == 0) {
        // end of a weight or activation scale group: to f32
        const uint2 sc = *(const uint2*)(W8_SS(st, j) + rg * 64 + g * 8);
        float2 dx[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) dx[nt] = *(const float2*)(W8_XD(st, j) + (tb + nt * 8 + 2 * t) * 4);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const u32 sx = (MT == 2 ? mt : mh) ? sc.y : sc.x;
          const float dg = lo_f(sx) * cbs, dg8 = hi_f(sx) * cbs;
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = fmaf(w8_f(ci[mt][nt][0]), dg * dx[nt].x, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(w8_f(ci[mt][nt][1]), dg * dx[nt].y, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(w8_f(ci[mt][nt][2]), dg8 * dx[nt].x, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(w8_f(ci[mt][nt][3]), dg8 * dx[nt].y, acc[mt][nt][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ci[mt][nt][i] = W8_BIAS;
          }
        }
      }
    }
  }
#undef W8_WS
#undef W8_SS
#undef W8_XS
#undef W8_XD
  cp_wait<0>();
  __syncthreads();
  float* tile = (float*)sm;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = rg * 32 + (MT == 2 ? mt : mh) * 16 + g + ((i & 2) ? 8 : 0), tok = tb + nt * 8 + 2 * t + (i & 1);
        tile[row * PF_TS + tok] = acc[mt][nt][i];
      }
  __syncthreads();
}
template <int K, int SET>
FI void w8_gemm_l(const u8* __restrict__ wq, const u8* __restrict__ ws, int b, const u8* __restrict__ xq, int ntok, u8* sm) {
  constexpr int L = WLast<SET>::v;
  if constexpr ((SET & 8) != 0 && L != 3) {
    if (b == 3) return w8_gemm<K, 3>(wq, ws, xq, ntok, sm);
  }
  if constexpr ((SET & 4) != 0 && L != 2) {
    if (b == 2) return w8_gemm<K, 2>(wq, ws, xq, ntok, sm);
  }
  w8_gemm<K, L>(wq, ws, xq, ntok, sm);
}
#define W8_GEMM(K, layer, i, nt, sm) w8_gemm_l<K, WSET##i>(WQS(layer, i), WSD(layer, i), WBITS(layer, i), (const u8*)XQB, nt, sm)
#if W8_V2
// Version 2 of the int8 GEMM for whole prompt chunks: block = 128 weight rows x 128
// tokens with one block per SM (dynamic shared memory W8_SMEM2, up to 255 registers),
// warp = 32 rows x 64 tokens (2 x 8 m16n8k32 per k block), so each dequantised weight
// fragment and each scale conversion serves twice the tensor work of w8_gemm.  The
// 128 x 128 result goes through the epilogue tile in two halves of 64 tokens:
// epi(tile, h) for tokens t0 + 64 h ...
template <int K, int WB, class E>
FI void w8_gemm2(const u8* __restrict__ wq, const u8* __restrict__ ws, const u8* __restrict__ xq, int ntok, u8* sm, E epi) {
  constexpr int NB = K / 32, SG = WB ? WSG : 1, RGB = WB ? WB * 128 : 512, NW16 = 4 * RGB / 16;
  constexpr int KS = I8_KS, ST = W8_ST2;
  // stage layout (per k block j): weights 4 RGB, weight scales 256, activations 4096,
  // activation scales 512
  constexpr int OS = KS * 4 * RGB, OX = OS + KS * 256, OD = OX + KS * 4096, SB = OD + KS * 512;
  constexpr int NC = NW16 + 16 + 256 + 32, NCT = (NC + 255) / 256;
  static_assert(ST * SB <= W8_SMEM2 && 128 * PF_TS * 4 <= W8_SMEM2 && NB % KS == 0 && (XG % SG == 0 || SG % XG == 0), "smem / groups");
  static_assert(32 * (SG < XG ? SG : XG) * 127 * 127 < (1 << 22), "int32 sums must stay below 2^22");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rb = blockIdx.y, t0 = blockIdx.x * 128, rg = warp & 3, tb = (warp >> 2) * 64;
  // copy plan (see w8_gemm)
  const u8* csrc[NCT];
  u32 cdst[NCT];
  int ckind[NCT];
  bool cval[NCT];
  const u32 sm0 = smem_addr(sm);
#pragma unroll
  for (int q = 0; q < NCT; ++q) {
    const int c = tid + q * 256;
    ckind[q] = c < NW16 ? 0 : c < NW16 + 16 ? 1 : c < NW16 + 272 ? 2 : c < NC ? 3 : 4;
    cval[q] = true;
    if (c < NW16) {
      const int i = c / (RGB / 16), jj = c % (RGB / 16);
      csrc[q] = wq + (u64)(rb * 4 + i) * NB * RGB + jj * 16;
      cdst[q] = sm0 + i * RGB + jj * 16;
    } else if (c < NW16 + 16) {
      const int i = (c - NW16) >> 2, jj = (c - NW16) & 3;
      csrc[q] = ws + (u64)(rb * 4 + i) * (NB / SG) * 64 + jj * 16;
      cdst[q] = sm0 + OS + i * 64 + jj * 16;
    } else if (c < NW16 + 272) {
      const int tok = (c - NW16 - 16) >> 1, jj = (c - NW16 - 16) & 1;
      cval[q] = t0 + tok < ntok;
      csrc[q] = xq + (u64)(cval[q] ? t0 + tok : 0) * K + jj * 16;
      cdst[q] = sm0 + OX + tok * 32 + jj * 16;
    } else {
      // scales of 4 tokens (past ntok: whatever the buffer holds, not stored; the
      // buffer has PF >= t0 + 128 columns only if PF is a multiple of 128, so clamp)
      const int jj = c - NW16 - 272;
      csrc[q] = (const u8*)XQS + (u64)min(t0 + jj * 4, PF - 4) * 4;
      cdst[q] = sm0 + OD + jj * 16;
    }
  }
  auto load = [&](int st, int kb0) {
#pragma unroll
    for (int j = 0; j < KS; ++j) {
      const int kb = kb0 + j;
      const bool conv = (kb + 1) % SG == 0 || (kb + 1) % XG == 0;
#pragma unroll
      for (int q = 0; q < NCT; ++q) {
        const int k = ckind[q];
        if (k == 4 || ((k == 1 || k == 3) && !conv)) continue;
        const u64 off = k == 0 ? (u64)kb * RGB : k == 1 ? (u64)(kb / SG) * 64 : k == 2 ? (u64)kb * 32 : (u64)(kb / XG) * PF * 4;
        const u32 d = cdst[q] + st * SB + j * (k == 0 ? 4 * RGB : k == 1 ? 256 : k == 2 ? 4096 : 512);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(csrc[q] + off), "r"(cval[q] ? 16 : 0) : "memory");
      }
    }
  };
#pragma unroll
  for (int st = 0; st < ST - 1; ++st) {
    if (st * KS < NB) load(st, st * KS);
    cp_commit();
  }
  float acc[2][8][4];
  int ci[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f, ci[mt][nt][i] = W8_BIAS;
#if WQ
  const float cbs = WB == 3 ? WCB3_S : WB == 2 ? WCB2_S : 1.f;
#else
  const float cbs = 1.f;
#endif
  for (int kb0 = 0; kb0 < NB; kb0 += KS) {
    cp_wait<ST - 2>();
    __syncthreads();
    {
      const int nk = kb0 + (ST - 1) * KS;
      if (nk < NB) load((nk / KS) % ST, nk);
      cp_commit();
    }
    const u8* sb = sm + ((kb0 / KS) % ST) * SB;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
      const int kb = kb0 + j;
      u32 a8[2][4], fw[4];
      if constexpr (WB == 0) {
        const v4 q = *(const v4*)(sb + j * 4 * RGB + rg * 512 + lane * 16);
#pragma unroll
        for (int f = 0; f < 4; ++f) fw[f] = q.v[f];
      } else {
#if WQ
        u32 w[WB];
#pragma unroll
        for (int bb = 0; bb < WB; ++bb) w[bb] = *(const u32*)(sb + j * 4 * RGB + rg * RGB + (bb * 32 + lane) * 4);
        chunk_nibs<WB>(w, fw);
#endif
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        if constexpr (WB == 0) {
          q4_s8(fw[2 * mt], a8[mt][0], a8[mt][1]);
          q4_s8(fw[2 * mt + 1], a8[mt][2], a8[mt][3]);
        } else {
#if WQ
          cb_s8<WB>(fw[2 * mt], a8[mt][0], a8[mt][1]);
          cb_s8<WB>(fw[2 * mt + 1], a8[mt][2], a8[mt][3]);
#endif
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint2 b = *(const uint2*)(sb + OX + j * 4096 + (tb + nt * 8 + g) * 32 + t * 8);
        mma_s8(ci[0][nt], a8[0], b.x, b.y);
        mma_s8(ci[1][nt], a8[1], b.x, b.y);
      }
      if ((kb + 1) % SG == 0 || (kb + 1) % XG == 0) {
        const uint2 sc = *(const uint2*)(sb + OS + j * 256 + rg * 64 + g * 8);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const float2 dx = *(const float2*)(sb + OD + j * 512 + (tb + nt * 8 + 2 * t) * 4);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const u32 sx = mt ? sc.y : sc.x;
            const float dg = lo_f(sx) * cbs, dg8 = hi_f(sx) * cbs;
            acc[mt][nt][0] = fmaf(w8_f(ci[mt][nt][0]), dg * dx.x, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(w8_f(ci[mt][nt][1]), dg * dx.y, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(w8_f(ci[mt][nt][2]), dg8 * dx.x, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(w8_f(ci[mt][nt][3]), dg8 * dx.y, acc[mt][nt][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ci[mt][nt][i] = W8_BIAS;
          }
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  float* tile = (float*)sm;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if ((warp >> 2) == h) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = rg * 32 + mt * 16 + g + ((i & 2) ? 8 : 0), tok = nt * 8 + 2 * t + (i & 1);
            tile[row * PF_TS + tok] = acc[mt][nt][i];
          }
    }
    __syncthreads();
    epi(tile, h);
    __syncthreads();
  }
}
template <int K, int SET, class E>
FI void w8_gemm2_l(const u8* __restrict__ wq, const u8* __restrict__ ws, int b, const u8* __restrict__ xq, int ntok, u8* sm, E epi) {
  constexpr int L = WLast<SET>::v;
  if constexpr ((SET & 8) != 0 && L != 3) {
    if (b == 3) return w8_gemm2<K, 3>(wq, ws, xq, ntok, sm, epi);
  }
  if constexpr ((SET & 4) != 0 && L != 2) {
    if (b == 2) return w8_gemm2<K, 2>(wq, ws, xq, ntok, sm, epi);
  }
  w8_gemm2<K, L>(wq, ws, xq, ntok, sm, epi);
}
#define W8_GEMM2(K, layer, i, nt, sm, epi) w8_gemm2_l<K, WSET##i>(WQS(layer, i), WSD(layer, i), WBITS(layer, i), (const u8*)XQB, nt, sm, epi)
#endif
// Quantise the first nt rows of an fp16 activation buffer (K inputs in the permuted
// layout) to int8, one scale per token and group of 32 XG inputs: XQB [token][K] in
// the same order, XQS [group][PF] (a group of zeros gets scale 0).  A warp per group,
// lane l taking elements l, l + 32, ... (coalesced); groups of more than 8 k blocks
// read the inputs twice instead of keeping them in registers.
template <int K, int QM>
FI void q8_rows(const h16* __restrict__ src, int nt) {
  constexpr int GS = 32 * XG, NG = K / GS, R = XG <= 8 ? XG : 1;
  const int m = blockIdx.x;
  if (m >= nt) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int gi = warp; gi < NG; gi += 8) {
    const h16* p = src + (u64)m * K + gi * GS + lane;
    float v[R], amax = 0.f;
#pragma unroll
    for (int i = 0; i < XG; ++i) {
      const float x = h2f(p[i * 32]);
      if constexpr (R == XG) v[i] = x;
      amax = fmaxf(amax, fabsf(x));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, o));
    const float inv = amax > 0.f ? (float)QM / amax : 0.f;
    u8* q = (u8*)XQB + (u64)m * K + gi * GS + lane;
#pragma unroll
    for (int i = 0; i < XG; ++i) {
      const float x = R == XG ? v[i < R ? i : 0] : h2f(p[i * 32]);
      q[i * 32] = (u8)__float2int_rn(x * inv);
    }
    if (lane == 0) ((float*)XQS)[(u64)gi * PF + m] = amax / (float)QM;
  }
}
#endif
// ---------------------------------------------------------------------------------
// Prefill attention on tensor cores (flash attention over the KV cache).  Block =
// one kv head x 16 chunk tokens; its G warps are the G query heads of the group, so
// each K/V tile (64 keys, cp.async double buffer) serves all of them.  S = Q K^T and
// O += P V on mma.m16n8k16 with P kept in registers; base-2 online softmax (q carries
// log2(e)/sqrt(hd)); causal over absolute positions.  Late (heavy) tiles go first.
// ---------------------------------------------------------------------------------
#define PA_BKV 64
#define PA_LDS (HD + 8)
#if KV8
// int8 cache: one fp16 K/V tile pair that the mma read, plus double-buffered int8
// tiles and scales that cp.async fills while the previous tile is computed; each
// tile is dequantised (exact int8 -> fp16, one fp16 multiply) into the fp16 tiles
#define PA_SMEM (2 * PA_BKV * PA_LDS * 2 + 2 * 2 * PA_BKV * HD + 2 * 2 * PA_BKV * (HD / 32) * 2)
#else
#define PA_SMEM (2 * 2 * PA_BKV * PA_LDS * 2)
#endif
FI void attn_pf_body(int layer, int ntok) {
  constexpr int BKV = PA_BKV, LDS = PA_LDS, KD = HD / 16, NTS = BKV / 8, NTO = HD / 8;
  extern __shared__ v4 dyn_smem[];
  const int kvh = blockIdx.x, qt = gridDim.y - 1 - blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int h = kvh * G + warp, pos = ST_I(0), m0 = qt * 16;
  if (m0 >= ntok) return;
  const int kend = pos + m0 + 16, nkt = (kend + BKV - 1) / BKV;
#if KV8
  h16* Kt = reinterpret_cast<h16*>(dyn_smem);
  h16* Vt = Kt + BKV * LDS;
  signed char (*K8)[BKV * HD] = reinterpret_cast<signed char (*)[BKV * HD]>(Vt + BKV * LDS);
  signed char (*V8)[BKV * HD] = K8 + 2;
  h16 (*KS)[BKV * (HD / 32)] = reinterpret_cast<h16 (*)[BKV * (HD / 32)]>(V8 + 2);
  h16 (*VS)[BKV * (HD / 32)] = KS + 2;
#if KVP
  constexpr int DPL = HD / 32;
  const u64 hrow = (u64)layer * NKVH + kvh;
  const signed char* krg = (const signed char*)KRG + (u64)ST_SLOT * RGST + hrow * RROWS * HD;
  const signed char* vrg = (const signed char*)VRG + (u64)ST_SLOT * RGST + hrow * RROWS * HD;
  const h16* krs = (const h16*)KRGS + (u64)ST_SLOT * RGSS + hrow * RROWS * (HD / 32);
  const h16* vrs = (const h16*)VRGS + (u64)ST_SLOT * RGSS + hrow * RROWS * (HD / 32);
  const unsigned char* kpc = (const unsigned char*)KC + (u64)ST_SLOT * KPST + hrow * MAXCTX * KRB;
  const unsigned char* vpc = (const unsigned char*)VC + (u64)ST_SLOT * VPST + hrow * MAXCTX * VRB;
  const h16* kps = (const h16*)KSC + (u64)ST_SLOT * KPSS + hrow * MAXCTX * NSG;
  const h16* vps = (const h16*)VSC + (u64)ST_SLOT * KPSS + hrow * MAXCTX * NSG;
  const int FR = kv_front(pos);
  // offset of a packed key tile's 64-row block (fp16), added when it is expanded
  const h16* kmb = (const h16*)KMB + (u64)ST_SLOT * KMBS + hrow * MBLK * HD;
  __shared__ __align__(16) h16 MK[2][HD];
  auto load_kv = [&](int buf, int kt) {
    const int k0 = kt * BKV;
    if (k0 >= 64 && k0 < FR) {
      for (int c = tid; c < BKV * KRB / 16; c += G * 32) cp_async16(K8[buf] + c * 16, kpc + (u64)k0 * KRB + c * 16, true);
      for (int c = tid; c < BKV * VRB / 16; c += G * 32) cp_async16(V8[buf] + c * 16, vpc + (u64)k0 * VRB + c * 16, true);
      for (int c = tid; c < BKV * NSG / 8; c += G * 32) {
        cp_async16(KS[buf] + c * 8, kps + (u64)k0 * NSG + c * 8, true);
        cp_async16(VS[buf] + c * 8, vps + (u64)k0 * NSG + c * 8, true);
      }
      for (int c = tid; c < HD / 8; c += G * 32) {
        cp_async16(MK[buf] + c * 8, kmb + (u64)(k0 >> 6) * HD + c * 8, true);
      }
    } else {
      const u64 rb = kv_ri(k0);
      for (int c = tid; c < BKV * HD / 16; c += G * 32) {
        const int r = c / (HD / 16), dc = (c % (HD / 16)) * 16;
        const bool v = k0 + r < kend;
        const u64 off = (rb + (v ? r : 0)) * HD + dc;
        cp_async16(K8[buf] + r * HD + dc, krg + off, v);
        cp_async16(V8[buf] + r * HD + dc, vrg + off, v);
      }
      for (int c = tid; c < BKV * (HD / 32) / 8; c += G * 32) {
        const int e = c * 8;
        const bool v = k0 + e / (HD / 32) < kend;
        const u64 off = rb * (HD / 32) + (v ? e : 0);
        cp_async16(KS[buf] + e, krs + off, v);
        cp_async16(VS[buf] + e, vrs + off, v);
      }
    }
  };
  const CbT ktab = cb_tab(KCB), vtab = cb_tab(VCB);
  auto dequant = [&](int buf, int kt) {
    const int k0 = kt * BKV;
    if (k0 >= 64 && k0 < FR) {
      // one fragment-layout chunk per thread and pass (keys, then values)
      constexpr int NCH = HD / 64, NC = 4 * NCH * 32, MT = KVG / 16;
      const u32* smk = (const u32*)MK[buf];
      for (int c = tid; c < 2 * NC; c += G * 32) {
        const bool isv = c >= NC;
        const int cc = isv ? c - NC : c, ln = cc & 31, wc = cc >> 5, w = wc / NCH, ch = wc % NCH, gg = ln >> 2, tt = ln & 3;
        u32 xs[4];
        if (isv) {
          const u32* W = (const u32*)V8[buf];
          u32 w3[VBITS];
#pragma unroll
          for (int b = 0; b < VBITS; ++b) w3[b] = W[((w * NCH + ch) * VBITS + b) * 32 + ln];
          chunk_nibs<VBITS>(w3, xs);
        } else {
          const u32* W = (const u32*)K8[buf];
          u32 w3[KBITS];
#pragma unroll
          for (int b = 0; b < KBITS; ++b) w3[b] = W[((w * NCH + ch) * KBITS + b) * 32 + ln];
          chunk_nibs<KBITS>(w3, xs);
        }
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const u32 sel = xs[jj >> 1] >> (16 * (jj & 1));
          const int j = 8 * ch + jj;
          u32 h01, h23;
          if (isv) {
            cb_h2(vtab, sel, h01, h23);
            const int im = j >> 1, p0 = 16 * w + 2 * tt + 8 * (j & 1), d = vdim(im, gg), grp = im / MT;
            const u32 s0 = (u32)VS[buf][grp * 64 + p0] * 0x10001u, s1 = (u32)VS[buf][grp * 64 + p0 + 1] * 0x10001u;
            *(u32*)(Vt + p0 * LDS + d) = hmul2_u(__byte_perm(h01, h23, 0x5410), s0);
            *(u32*)(Vt + (p0 + 1) * LDS + d) = hmul2_u(__byte_perm(h01, h23, 0x7632), s1);
          } else {
            cb_h2(ktab, sel, h01, h23);
            const int r = 16 * w + gg + 8 * (j & 1), d = 16 * (j >> 1) + 2 * tt;
            const u32 ks2 = (u32)KS[buf][r * NSG + d / KVG] * 0x10001u;
            *(u32*)(Kt + r * LDS + d) = hfma2_u(h01, ks2, smk[d >> 1]);
            *(u32*)(Kt + r * LDS + d + 8) = hfma2_u(h23, ks2, smk[(d >> 1) + 4]);
          }
        }
      }
    } else {
      for (int c = tid; c < BKV * HD / 8; c += G * 32) {
        const int r = c / (HD / 8), dc = (c % (HD / 8)) * 8, sg = r * (HD / 32) + (dc >> 5);
        const u32 ks2 = (u32)KS[buf][sg] * 0x10001u, vs2 = (u32)VS[buf][sg] * 0x10001u;
        const uint2 kq = *(const uint2*)(K8[buf] + r * HD + dc), vq = *(const uint2*)(V8[buf] + r * HD + dc);
        uint4 ko, vo;
        ko.x = hmul2_u(s8h2_lo(kq.x), ks2);
        ko.y = hmul2_u(s8h2_hi(kq.x), ks2);
        ko.z = hmul2_u(s8h2_lo(kq.y), ks2);
        ko.w = hmul2_u(s8h2_hi(kq.y), ks2);
        vo.x = hmul2_u(s8h2_lo(vq.x), vs2);
        vo.y = hmul2_u(s8h2_hi(vq.x), vs2);
        vo.z = hmul2_u(s8h2_lo(vq.y), vs2);
        vo.w = hmul2_u(s8h2_hi(vq.y), vs2);
        *(uint4*)(Kt + r * LDS + dc) = ko;
        *(uint4*)(Vt + r * LDS + dc) = vo;
      }
    }
  };
#else
  const signed char* kc = (const signed char*)KC + (u64)ST_SLOT * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const signed char* vc = (const signed char*)VC + (u64)ST_SLOT * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const h16* ksc = (const h16*)KSC + (u64)ST_SLOT * KSS + ((u64)layer * NKVH + kvh) * MAXCTX * (HD / 32);
  const h16* vsc = (const h16*)VSC + (u64)ST_SLOT * KSS + ((u64)layer * NKVH + kvh) * MAXCTX * (HD / 32);
  auto load_kv = [&](int buf, int kt) {
    const int k0 = kt * BKV;
    for (int c = tid; c < BKV * HD / 16; c += G * 32) {
      const int r = c / (HD / 16), dc = (c % (HD / 16)) * 16;
      const bool v = k0 + r < kend;
      const u64 off = (u64)(v ? k0 + r : 0) * HD + dc;
      cp_async16(K8[buf] + r * HD + dc, kc + off, v);
      cp_async16(V8[buf] + r * HD + dc, vc + off, v);
    }
    for (int c = tid; c < BKV * (HD / 32) / 8; c += G * 32) {
      const int e = c * 8;
      const bool v = k0 + e / (HD / 32) < kend;
      const u64 off = v ? (u64)k0 * (HD / 32) + e : 0;
      cp_async16(KS[buf] + e, ksc + off, v);
      cp_async16(VS[buf] + e, vsc + off, v);
    }
  };
  auto dequant = [&](int buf, int) {
    for (int c = tid; c < BKV * HD / 8; c += G * 32) {
      const int r = c / (HD / 8), dc = (c % (HD / 8)) * 8, sg = r * (HD / 32) + (dc >> 5);
      const u32 ks2 = (u32)KS[buf][sg] * 0x10001u, vs2 = (u32)VS[buf][sg] * 0x10001u;
      const uint2 kq = *(const uint2*)(K8[buf] + r * HD + dc), vq = *(const uint2*)(V8[buf] + r * HD + dc);
      uint4 ko, vo;
      ko.x = hmul2_u(s8h2_lo(kq.x), ks2);
      ko.y = hmul2_u(s8h2_hi(kq.x), ks2);
      ko.z = hmul2_u(s8h2_lo(kq.y), ks2);
      ko.w = hmul2_u(s8h2_hi(kq.y), ks2);
      vo.x = hmul2_u(s8h2_lo(vq.x), vs2);
      vo.y = hmul2_u(s8h2_hi(vq.x), vs2);
      vo.z = hmul2_u(s8h2_lo(vq.y), vs2);
      vo.w = hmul2_u(s8h2_hi(vq.y), vs2);
      *(uint4*)(Kt + r * LDS + dc) = ko;
      *(uint4*)(Vt + r * LDS + dc) = vo;
    }
  };
#endif
#else
  h16 (*Ks)[BKV * LDS] = reinterpret_cast<h16 (*)[BKV * LDS]>(dyn_smem);
  h16 (*Vs)[BKV * LDS] = Ks + 2;
  const h16* kc = (const h16*)KC + (u64)ST_SLOT * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  const h16* vc = (const h16*)VC + (u64)ST_SLOT * KVS + ((u64)layer * NKVH + kvh) * MAXCTX * HD;
  auto load_kv = [&](int buf, int kt) {
    const int k0 = kt * BKV;
    for (int c = tid; c < BKV * HD / 8; c += G * 32) {
      const int r = c / (HD / 8), dc = (c % (HD / 8)) * 8;
      const bool v = k0 + r < kend;
      const u64 off = (u64)(v ? k0 + r : 0) * HD + dc;
      cp_async16(Ks[buf] + r * LDS + dc, kc + off, v);
      cp_async16(Vs[buf] + r * LDS + dc, vc + off, v);
    }
  };
#endif
  load_kv(0, 0);
  cp_commit();
  u32 qf[KD][4];
  {
    const float* q0p = (const float*)QB + (u64)(m0 + g) * NQ + h * HD + 2 * t;
    const float* q1p = q0p + 8 * NQ;
#pragma unroll
    for (int kd = 0; kd < KD; ++kd) {
      const float2 x0 = *(const float2*)(q0p + kd * 16), x1 = *(const float2*)(q1p + kd * 16);
      const float2 x2 = *(const float2*)(q0p + kd * 16 + 8), x3 = *(const float2*)(q1p + kd * 16 + 8);
      qf[kd][0] = pack_h2(x0.x, x0.y);
      qf[kd][1] = pack_h2(x1.x, x1.y);
      qf[kd][2] = pack_h2(x2.x, x2.y);
      qf[kd][3] = pack_h2(x3.x, x3.y);
    }
  }
  cp_wait<0>();
  __syncthreads();
  float o[NTO][4];
#pragma unroll
  for (int i = 0; i < NTO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float mr0 = -1e30f, mr1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int qi0 = pos + m0 + g, qi1 = qi0 + 8;
  for (int kt = 0; kt < nkt; ++kt) {
    const int buf = kt & 1, k0 = kt * BKV;
    if (kt + 1 < nkt) load_kv(buf ^ 1, kt + 1);
    cp_commit();
#if KV8
    // tile kt has landed (only kt + 1 may be in flight); the barrier also ends every
    // warp's reads of the fp16 tiles from tile kt - 1
    cp_wait<1>();
    __syncthreads();
    dequant(buf, kt);
    __syncthreads();
    const h16* KB = Kt;
    const h16* VB = Vt;
#else
    const h16* KB = Ks[buf];
    const h16* VB = Vs[buf];
#endif
    float s[NTS][4];
#pragma unroll
    for (int i = 0; i < NTS; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int kd = 0; kd < KD; ++kd)
#pragma unroll
      for (int np = 0; np < NTS / 2; ++np) {
        u32 b0[2], b1[2];
        ldsm_x4(b0[0], b0[1], b1[0], b1[1], KB + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LDS + kd * 16 + ((lane >> 3) & 1) * 8);
        mma_f16(s[2 * np], qf[kd], b0[0], b0[1]);
        mma_f16(s[2 * np + 1], qf[kd], b1[0], b1[1]);
      }
    float mx0 = mr0, mx1 = mr1;
#pragma unroll
    for (int nt = 0; nt < NTS; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int j = k0 + nt * 8 + 2 * t + (e & 1);
        const float v = j <= (e < 2 ? qi0 : qi1) ? s[nt][e] : -1e30f;
        s[nt][e] = v;
        if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLMASK, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULLMASK, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLMASK, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULLMASK, mx1, 2));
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
    for (int dn = 0; dn < NTO; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
#pragma unroll
    for (int kk = 0; kk < BKV / 16; ++kk) {
      const u32 pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                         pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < NTO / 2; ++dp) {
        u32 v0[2], v1[2];
        ldsm_x4_t(v0[0], v0[1], v1[0], v1[1], VB + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDS + dp * 16 + (lane >> 4) * 8);
        mma_f16(o[2 * dp], pa, v0[0], v0[1]);
        mma_f16(o[2 * dp + 1], pa, v1[0], v1[1]);
      }
    }
#if !KV8
    cp_wait<0>();
    __syncthreads();
#endif
  }
  l0 += __shfl_xor_sync(FULLMASK, l0, 1);
  l0 += __shfl_xor_sync(FULLMASK, l0, 2);
  l1 += __shfl_xor_sync(FULLMASK, l1, 1);
  l1 += __shfl_xor_sync(FULLMASK, l1, 2);
  const float i0 = 1.0f / l0, i1 = 1.0f / l1;
  h16* out = (h16*)AOH;
#pragma unroll
  for (int dn = 0; dn < NTO; ++dn) {
    const int col = xp(h * HD + dn * 8 + 2 * t);
    *(u32*)(out + (u64)(m0 + g) * NQ + col) = pack_h2(o[dn][0] * i0, o[dn][1] * i0);
    *(u32*)(out + (u64)(m0 + g + 8) * NQ + col) = pack_h2(o[dn][2] * i1, o[dn][3] * i1);
  }
}

// end of a step of M tokens.  has_lm: the step computed the output head of its last
// token (argmax in ST_BEST[0]).  Next inputs are the following prompt tokens while
// the prompt lasts, otherwise the argmax (also appended to the output ring).
FI void finish_body(int M, int has_lm) {
  const int pos = ST_I(0), plen = ST_I(2), np = pos + M;
  u32 tok = 0;
  if (has_lm) tok = 0xFFFFFFFFu - (u32)(ST_BEST[0] & 0xFFFFFFFFull);
#pragma unroll
  for (int i = 0; i < MMAX; ++i) {
    ST_BEST[i] = 0;
    ST_AMAX[i] = 0;
  }
  if (np < plen) {
#pragma unroll
    for (int i = 0; i < MMAX; ++i) ST_TOKS[i] = np + i < plen ? ((const int*)PROMPT)[np + i] : 0;
  } else {
    const int n = ST_I(1);
    ((int*)OUTB)[n] = (int)tok;
    ST_I(1) = n + 1;
    ST_TOKS[0] = (int)tok;
  }
  ST_I(0) = np;
}
"#;

/// `extern "C"` entry points for one token count M.
pub fn wrappers(m: usize) -> String {
    format!(
        r#"
extern "C" __global__ void __launch_bounds__(256) k_embed_m{m}() {{ embed_body<{m}>(); }}
extern "C" __global__ void __launch_bounds__(256) k_rms_m{m}(int which, int src) {{ rms_body<{m}>(which, src); }}
extern "C" __global__ void __launch_bounds__(256) k_qkv_m{m}(int layer) {{ qkv_body<{m}>(layer); }}
extern "C" __global__ void __launch_bounds__(G * 32) k_attn_m{m}(int layer) {{ attn_body<{m}>(layer); }}
extern "C" __global__ void __launch_bounds__(256) k_wo_m{m}(int layer) {{ wo_body<{m}>(layer); }}
extern "C" __global__ void __launch_bounds__(256) k_gu_m{m}(int layer) {{ gu_body<{m}>(layer); }}
extern "C" __global__ void __launch_bounds__(256) k_dn_m{m}(int layer) {{ dn_body<{m}>(layer); }}
extern "C" __global__ void __launch_bounds__(256) k_lm_m{m}(int prow) {{ lm_body<{m}>(prow); }}
#if LM_MODE == 2
extern "C" __global__ void __launch_bounds__(256) k_lmq_m{m}(int prow) {{ lmq_body<{m}>(prow); }}
extern "C" __global__ void __launch_bounds__(256) k_lmr_m{m}() {{ lmr_body<{m}>(); }}
#endif
"#
    )
}

/// Batched-decoding entry points for B slots (the other kernels of the step are the
/// plain M = B ones).
pub fn batch_wrappers(b: usize, mmax: usize) -> String {
    let mut s = format!(
        r#"
extern "C" __global__ void __launch_bounds__(256) k_bembed_m{b}() {{ embed_body<{b}, true>(); }}
extern "C" __global__ void __launch_bounds__(G * 32) k_battn_m{b}(int layer) {{ battn_body<{b}>(layer); }}
"#
    );
    // wide batches (more slots than MMAX) take the prefill GEMMs instead (WIDE_SRC)
    if b <= mmax {
        s += &format!("extern \"C\" __global__ void __launch_bounds__(256) k_bqkv_m{b}(int layer) {{ qkv_body<{b}, true>(layer); }}\n");
    }
    s
}

/// Wide batched decoding (more slots than MMAX, up to 64): the step's B rows (row m =
/// slot m) go through the prefill GEMMs (64-token tiles; int8 with PF_I8) with the
/// batched epilogues, and the two-stage output head's first stage is a prefill-style
/// GEMM over the low-bit output layer.  Appended after PREFILL.
pub const WIDE_SRC: &str = r#"
extern "C" __global__ void __launch_bounds__(256) k_wqkv(int layer, int b) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int t0 = blockIdx.x * 64;
  if (t0 >= b) return;
  PGEMM(D, layer, 0, (const h16*)XH, b, sm);
  epi_qkv((const float*)sm, 128, PF_TS, min(64, b - t0), blockIdx.y * 128, t0, layer, true);
}
extern "C" __global__ void __launch_bounds__(256) k_wwo(int layer, int b) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int t0 = blockIdx.x * 64;
  if (t0 >= b) return;
  PGEMM(NQ, layer, 1, (const h16*)AOH, b, sm);
  epi_resid((const float*)sm, 128, PF_TS, min(64, b - t0), blockIdx.y * 128, t0);
}
extern "C" __global__ void __launch_bounds__(256) k_wgu(int layer, int b) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int t0 = blockIdx.x * 64;
  if (t0 >= b) return;
  PGEMM(D, layer, 2, (const h16*)XH, b, sm);
  epi_swiglu((const float*)sm, 128, PF_TS, min(64, b - t0), blockIdx.y * 128, t0);
}
extern "C" __global__ void __launch_bounds__(256) k_wdn(int layer, int b) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int t0 = blockIdx.x * 64;
  if (t0 >= b) return;
  PGEMM(FFN, layer, 3, (const h16*)HBH, b, sm);
  epi_resid((const float*)sm, 128, PF_TS, min(64, b - t0), blockIdx.y * 128, t0);
}
#if LM_MODE == 2
// stage 1 of the two-stage head for b rows: approximate logits into LGA and their
// per-row maximum (fp16 activations: the head is a small part of the step)
extern "C" __global__ void __launch_bounds__(256) k_wlmq(int b) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int t0 = blockIdx.x * 64, r0 = blockIdx.y * 128;
  if (t0 >= b) return;
  w4_gemm<D, LM_WB>((const u8*)LM_QS, (const u8*)LM_SD, (const h16*)XH, b, sm);
  const float* tile = (const float*)sm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tm = min(64, b - t0);
  for (int mm = warp; mm < tm; mm += 8) {
    u32 o = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = j * 32 + lane;
      const float v = tile[row * PF_TS + mm];
      ((float*)LGA)[(u64)(t0 + mm) * V + r0 + row] = v;
      o = max(o, ord_f(v));
    }
#pragma unroll
    for (int sh = 16; sh; sh >>= 1) o = max(o, __shfl_xor_sync(FULLMASK, o, sh));
    if (lane == 0) atomicMax(ST_AMAX + t0 + mm, o);
  }
}
// stage 2 (exact re-scoring of the candidates), grid.y = rows; idle slots skip it
// (their result is dropped, and re-scoring reads host memory over PCIe)
extern "C" __global__ void __launch_bounds__(256) k_wlmr() {
  if (!BS_ACT[blockIdx.y]) return;
  lmr_body<1>();
}
#endif
"#;

/// Batched decoding: slot bookkeeping.
pub const BATCH_SRC: &str = r#"
// after a prompt was processed into slot s by the single-sequence path: the slot
// starts decoding from the first generated token
extern "C" __global__ void k_bslot(int s) {
  BS_POS[s] = ST_I(0);
  BS_TOK[s] = ST_TOKS[0];
  BS_N[s] = 1;
  ((int*)BOUT)[(u64)s * MAXCTX] = ST_TOKS[0];
  BS_ACT[s] = 1;
}
extern "C" __global__ void k_bstop(int s) { BS_ACT[s] = 0; }
// end of a batched step: each active slot appends its argmax and advances
extern "C" __global__ void k_bfinish(int B) {
  const int m = threadIdx.x;
  if (m < B && BS_ACT[m]) {
    const int tok = (int)(0xFFFFFFFFu - (u32)(ST_BEST[m] & 0xFFFFFFFFull));
    const int n = BS_N[m];
    ((int*)BOUT)[(u64)m * MAXCTX + n] = tok;
    BS_N[m] = n + 1;
    BS_TOK[m] = tok;
    BS_POS[m] += 1;
  }
  __syncthreads();
  if (m < PROWS) {
    ST_BEST[m] = 0;
    ST_AMAX[m] = 0;
  }
}
"#;

/// Prefill entry points (chunk of PF prompt tokens).
pub const PREFILL: &str = r#"
// dyn = 0: a full chunk of PF tokens; dyn = 1: the last chunk of the prompt, with
// the PROMPT_LEFT <= PF remaining tokens (blocks past them exit; the GEMM zero-fills
// missing tokens and the epilogues write only real ones)
FI int pf_ntok(int dyn) { return dyn ? min(PF, PROMPT_LEFT) : PF; }
extern "C" __global__ void __launch_bounds__(256) k_pembed(int dyn) {
  const int m = blockIdx.x;
  if (m >= pf_ntok(dyn)) return;
  const int tok = ((const int*)PROMPT)[ST_I(0) + m];
  float* x = (float*)X + (u64)m * D;
#if EMB_Q4
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = q4mma_at((const u8*)EMB_QS, (const h16*)EMB_SD, tok, i);
#else
  const h16* row = (const h16*)EMB + (u64)tok * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = h2f(row[i]);
#endif
}
#if PF_I8 && W8_V2
// 128-token blocks (w8_gemm2): the epilogue runs per half of 64 tokens
#define PK_EPI(call) [&](const float* tile, int h) { const int tt = t0 + 64 * h; if (tt < nt) { const int n64 = min(64, nt - tt); call; } }
extern "C" __global__ void __launch_bounds__(256, 1) k_pqkv(int layer, int dyn) {
  extern __shared__ __align__(16) u8 sm[];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 128;
  if (t0 >= nt) return;
  W8_GEMM2(D, layer, 0, nt, sm, PK_EPI(epi_qkv(tile, 128, PF_TS, n64, blockIdx.y * 128, tt, layer, false)));
}
extern "C" __global__ void __launch_bounds__(256, 1) k_pwo(int layer, int dyn) {
  extern __shared__ __align__(16) u8 sm[];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 128;
  if (t0 >= nt) return;
  W8_GEMM2(NQ, layer, 1, nt, sm, PK_EPI(epi_resid(tile, 128, PF_TS, n64, blockIdx.y * 128, tt)));
}
extern "C" __global__ void __launch_bounds__(256, 1) k_pgu(int layer, int dyn) {
  extern __shared__ __align__(16) u8 sm[];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 128;
  if (t0 >= nt) return;
  W8_GEMM2(D, layer, 2, nt, sm, PK_EPI(epi_swiglu(tile, 128, PF_TS, n64, blockIdx.y * 128, tt)));
}
extern "C" __global__ void __launch_bounds__(256, 1) k_pdn(int layer, int dyn) {
  extern __shared__ __align__(16) u8 sm[];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 128;
  if (t0 >= nt) return;
  W8_GEMM2(FFN, layer, 3, nt, sm, PK_EPI(epi_resid(tile, 128, PF_TS, n64, blockIdx.y * 128, tt)));
}
#else
extern "C" __global__ void __launch_bounds__(256) k_pqkv(int layer, int dyn) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 64;
  if (t0 >= nt) return;
#if PF_I8
  W8_GEMM(D, layer, 0, nt, sm);
#else
  W4_GEMM(D, layer, 0, (const h16*)XH, nt, sm);
#endif
  epi_qkv((const float*)sm, 128, PF_TS, min(64, nt - t0), blockIdx.y * 128, t0, layer, false);
}
extern "C" __global__ void __launch_bounds__(256) k_pwo(int layer, int dyn) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 64;
  if (t0 >= nt) return;
#if PF_I8
  W8_GEMM(NQ, layer, 1, nt, sm);
#else
  W4_GEMM(NQ, layer, 1, (const h16*)AOH, nt, sm);
#endif
  epi_resid((const float*)sm, 128, PF_TS, min(64, nt - t0), blockIdx.y * 128, t0);
}
extern "C" __global__ void __launch_bounds__(256) k_pgu(int layer, int dyn) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 64;
  if (t0 >= nt) return;
#if PF_I8
  W8_GEMM(D, layer, 2, nt, sm);
#else
  W4_GEMM(D, layer, 2, (const h16*)XH, nt, sm);
#endif
  epi_swiglu((const float*)sm, 128, PF_TS, min(64, nt - t0), blockIdx.y * 128, t0);
}
extern "C" __global__ void __launch_bounds__(256) k_pdn(int layer, int dyn) {
  __shared__ __align__(16) u8 sm[PF_SMEM];
  const int nt = pf_ntok(dyn), t0 = blockIdx.x * 64;
  if (t0 >= nt) return;
#if PF_I8
  W8_GEMM(FFN, layer, 3, nt, sm);
#else
  W4_GEMM(FFN, layer, 3, (const h16*)HBH, nt, sm);
#endif
  epi_resid((const float*)sm, 128, PF_TS, min(64, nt - t0), blockIdx.y * 128, t0);
}
#endif
extern "C" __global__ void __launch_bounds__(G * 32) k_pattn(int layer, int dyn) { attn_pf_body(layer, pf_ntok(dyn)); }
#if PF_I8
// int8 activations of a prefill GEMM: which = 0 XH (D), 1 AOH (NQ), 2 HBH (FFN); the
// first pf_ntok(dyn) rows (dyn >= 0) or the first -dyn rows (wide batched steps)
extern "C" __global__ void __launch_bounds__(256) k_q8(int which, int dyn) {
  const int nt = dyn < 0 ? -dyn : pf_ntok(dyn);
  // (A_QMAX*: experiment, 7 simulates int4 activations of qkv/gate-up, o, down)
  if (which == 0) q8_rows<D, A_QMAX>((const h16*)XH, nt);
  else if (which == 1) q8_rows<NQ, A_QMAX_O>((const h16*)AOH, nt);
  else q8_rows<FFN, A_QMAX_DN>((const h16*)HBH, nt);
}
#define PGEMM(K, layer, i, xh, nt, sm) W8_GEMM(K, layer, i, nt, sm)
#else
#define PGEMM(K, layer, i, xh, nt, sm) W4_GEMM(K, layer, i, xh, nt, sm)
#endif
"#;

/// Rotated quantised KV cache (KVROT, with KV8): every head vector of q, k and v is
/// multiplied by the orthonormal Walsh-Hadamard matrix H (H = H^T = H^-1) before k and
/// v are quantised, which spreads the few large channels of K over all dimensions.
/// q.k is unchanged (both rotated); the attention output, a mix of rotated v rows, is
/// rotated back (k_unrot) before the output projection.
pub const ROT_SRC: &str = r#"
// lane holds DPL consecutive elements of a head vector of HD = 32 DPL
template <int DPL>
FI void fwht_warp(float (&v)[DPL]) {
#pragma unroll
  for (int h = 1; h < DPL; h <<= 1)
#pragma unroll
    for (int i = 0; i < DPL; ++i)
      if ((i & h) == 0) {
        const float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      const float x = __shfl_xor_sync(FULLMASK, v[i], o);
      v[i] = (lane & o) ? x - v[i] : v[i] + x;
    }
  const float sc = rsqrtf((float)(DPL * 32));
#pragma unroll
  for (int i = 0; i < DPL; ++i) v[i] *= sc;
}
// quantise one cache row held by a warp (lane: DPL consecutive elements) into the
// int8 layout; one scale per GRP elements (stored into each of its 32-element slots)
template <int DPL, int GRP = KVG>
FI void kvq_store_warp(signed char* row, h16* srow, const float (&v)[DPL], int cb) {
  constexpr int GLN = GRP / DPL;
  const int lane = threadIdx.x & 31;
  int q[DPL];
  h16 sh;
  if (cb == 0) {
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) am = fmaxf(am, fabsf(v[i]));
#pragma unroll
    for (int o = 1; o < GLN; o <<= 1) am = fmaxf(am, __shfl_xor_sync(FULLMASK, am, o));
    sh = f2h(am * (1.0f / 127.0f));
    const float sf = h2f(sh), inv = sf > 0.f ? 1.0f / sf : 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
  } else {
    int k[DPL];
    sh = cb_quant<DPL, GLN>(v, cb, k);
#pragma unroll
    for (int i = 0; i < DPL; ++i) q[i] = c_cb[cb][k[i]];
  }
  u32 w = 0;
#pragma unroll
  for (int i = 0; i < DPL; ++i) w |= (u32)(q[i] & 255) << (8 * i);
  if constexpr (DPL == 4) *(u32*)(row + lane * 4) = w;
  else *(unsigned short*)(row + lane * DPL) = (unsigned short)w;
  if (lane % (32 / DPL) == 0) srow[(lane * DPL) >> 5] = sh;
}
#if KVP
// After a step of cnt tokens (T0 -> T1): pack the 64-row blocks [kv_front(T0),
// kv_front(T1)) from the ring into the fragment layout (see kv_front); key blocks are
// centred on their own mean (fp16, KMB; added back when read, so the scores are
// unchanged).  Centring the values was measured to hurt: rows that draw much attention
// with near-zero values (sinks inside the text) would carry the full offset error.
// grid (2 NKVH x slots, layers); bat: batched step (block slot, one token), else the
// sequence in ST_SLOT.
template <int BITS>
FI void kvp_chunks(u32* blk, const unsigned char (*codes)[HD], bool isv) {
  constexpr int NCH = HD / 64;
  for (int c = threadIdx.x; c < 4 * NCH * 32; c += blockDim.x) {
    const int ln = c & 31, wc = c >> 5, w = wc / NCH, ch = wc % NCH, g = ln >> 2, t = ln & 3;
    u32 W[BITS];
#pragma unroll
    for (int b = 0; b < BITS; ++b) W[b] = 0u;
    for (int e = 0; e < 32; ++e) {
      const int jj = e >> 2, i = e & 3, j = 8 * ch + jj;
      int row, dim;
      if (isv) {
        row = 16 * w + 2 * t + 8 * (j & 1) + (i & 1);
        dim = vdim(j >> 1, g) + (i >> 1);
      } else {
        row = 16 * w + g + 8 * (j & 1);
        dim = 16 * (j >> 1) + 2 * t + (i & 1) + 8 * (i >> 1);
      }
      const u32 code = codes[row][dim];
#pragma unroll
      for (int b = 0; b < BITS; ++b) {
        int wd, bit;
        chunk_bit<BITS>(e, b, wd, bit);
        W[wd] |= ((code >> b) & 1u) << bit;
      }
    }
#pragma unroll
    for (int b = 0; b < BITS; ++b) blk[((w * NCH + ch) * BITS + b) * 32 + ln] = W[b];
  }
}
extern "C" __global__ void __launch_bounds__(256) k_kvpack(int m, int dyn, int bat) {
  constexpr int DPL = HD / 32;
  const int hb = blockIdx.x % (2 * NKVH), sl = bat ? blockIdx.x / (2 * NKVH) : ST_SLOT;
  if (bat && !BS_ACT[sl]) return;
  const int cnt = bat ? 1 : dyn ? pf_ntok(1) : m;
  const int T1 = (bat ? BS_POS[sl] : ST_I(0)) + cnt, f0 = kv_front(T1 - cnt), f1 = kv_front(T1);
  if (f1 <= f0) return;
  const int isv = hb >= NKVH, kh = hb - isv * NKVH, layer = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const u64 hrow = (u64)layer * NKVH + kh;
  const signed char* rg = (const signed char*)(isv ? VRG : KRG) + (u64)sl * RGST + hrow * RROWS * HD;
  const h16* rs = (const h16*)(isv ? VRGS : KRGS) + (u64)sl * RGSS + hrow * RROWS * (HD / 32);
  h16* mb = (h16*)KMB + (u64)sl * KMBS + hrow * MBLK * HD;
  auto ring = [&](int p, float (&v)[DPL]) {
    const u64 r = kv_ri(p);
    const float s = h2f(rs[r * (HD / 32) + ((lane * DPL) >> 5)]);
#pragma unroll
    for (int i = 0; i < DPL; ++i) v[i] = (float)rg[r * HD + lane * DPL + i] * s;
  };
  __shared__ float red[8][HD];
  __shared__ unsigned char codes[64][HD];
  for (int b0 = f0; b0 < f1; b0 += 64) {
    h16* mrow = mb + (u64)(b0 >> 6) * HD;
    if (!isv) {
      float a[DPL];
#pragma unroll
      for (int i = 0; i < DPL; ++i) a[i] = 0.f;
      for (int p = b0 + warp; p < b0 + 64; p += 8) {
        float v[DPL];
        ring(p, v);
#pragma unroll
        for (int i = 0; i < DPL; ++i) a[i] += v[i];
      }
#pragma unroll
      for (int i = 0; i < DPL; ++i) red[warp][lane * DPL + i] = a[i];
      __syncthreads();
      for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) t += red[w][i];
        mrow[i] = f2h(t * (1.0f / 64.0f));
      }
      __syncthreads();
    }
    float mv[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) mv[i] = isv ? 0.f : h2f(mrow[lane * DPL + i]);
    const u64 row0 = hrow * MAXCTX + b0;
    h16* sc = (h16*)(isv ? VSC : KSC) + (u64)sl * KPSS + row0 * NSG;
    for (int p = b0 + warp; p < b0 + 64; p += 8) {
      float v[DPL];
      ring(p, v);
#pragma unroll
      for (int i = 0; i < DPL; ++i) v[i] -= mv[i];
      int k[DPL];
      const h16 sh = cb_quant<DPL, KVG / DPL>(v, isv ? VCB : KCB, k);
#pragma unroll
      for (int i = 0; i < DPL; ++i) codes[p - b0][lane * DPL + i] = (unsigned char)k[i];
      if (lane % (KVG / DPL) == 0) {
        const int grp = (lane * DPL) / KVG;
        sc[isv ? grp * 64 + (p - b0) : (p - b0) * NSG + grp] = sh;
      }
    }
    __syncthreads();
    if (isv) kvp_chunks<VBITS>((u32*)((unsigned char*)VC + (u64)sl * VPST + row0 * VRB), codes, true);
    else kvp_chunks<KBITS>((u32*)((unsigned char*)KC + (u64)sl * KPST + row0 * KRB), codes, false);
    __syncthreads();
  }
}
#endif
// after the qkv projection: rotate the q heads in place; rotate, quantise and store
// the k and v heads (staged in KVST by epi_qkv).  bat: batched step (row m = slot m);
// dyn >= 0: prefill chunk (rows past the chunk's tokens exit).
extern "C" __global__ void __launch_bounds__(256) k_rot(int layer, int bat, int dyn) {
  constexpr int DPL = HD / 32;
  const int m = blockIdx.x;
  if (dyn >= 0 && m >= pf_ntok(dyn)) return;
  // an inactive slot's cache may be in prefill (interleaved with batched steps)
  if (bat && !BS_ACT[m]) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int p = bat ? BS_POS[m] : ST_I(0) + m;
  const u64 sl = bat ? (u64)m : (u64)ST_SLOT;
  for (int hh = warp; hh < NH + 2 * NKVH; hh += 8) {
    float v[DPL];
    if (hh < NH) {
      float* q = (float*)QB + (u64)m * NQ + hh * HD + lane * DPL;
#pragma unroll
      for (int i = 0; i < DPL; ++i) v[i] = q[i];
#if KVCENTER
      {
        const u64 c = (u64)(hh / (NH / NKVH)) * HD + lane * DPL;
        if (ST_I(6) && p >= 1)
#pragma unroll
          for (int i = 0; i < DPL; ++i) atomicAdd((float*)KSUM + ((u64)layer * 4 + 3) * NKV + c + i, v[i] * v[i]);
#pragma unroll
        for (int i = 0; i < DPL; ++i) v[i] /= ((const float*)KSCL)[(u64)layer * NKV + c + i];
      }
#endif
      fwht_warp<DPL>(v);
#pragma unroll
      for (int i = 0; i < DPL; ++i) q[i] = v[i];
    } else {
      const int kv = hh - NH, isv = kv >= NKVH, kh = isv ? kv - NKVH : kv;
      const float* src = (const float*)KVST + (u64)m * 2 * NKV + (isv ? NKV : 0) + kh * HD + lane * DPL;
#pragma unroll
      for (int i = 0; i < DPL; ++i) v[i] = src[i];
#if KVCENTER
      // Calibrated transform per layer / kv head (KSUM: sums of k, v, k^2 and q^2 of the
      // calibration pass ST_I(6)).  Keys: channel scales s (queries divided by s, so q.k
      // is unchanged) balance the quantisation error against the query energy; after
      // the rotation a fixed offset is subtracted from every key (the softmax is
      // unchanged) and from every value (added back after attention, k_unrot).
      const u64 ch = (u64)kh * HD + lane * DPL;
      if (ST_I(6) && p >= 1)
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
          atomicAdd((float*)KSUM + ((u64)layer * 4 + isv) * NKV + ch + i, v[i]);
          if (!isv) atomicAdd((float*)KSUM + ((u64)layer * 4 + 2) * NKV + ch + i, v[i] * v[i]);
        }
      if (!isv)
#pragma unroll
        for (int i = 0; i < DPL; ++i) v[i] *= ((const float*)KSCL)[(u64)layer * NKV + ch + i];
#endif
      fwht_warp<DPL>(v);
#if KVCENTER
#pragma unroll
      for (int i = 0; i < DPL; ++i) v[i] -= ((const float*)KMU)[((u64)layer * 2 + isv) * NKV + ch + i];
#endif
#if KVP
      const u64 row = ((u64)layer * NKVH + kh) * RROWS + kv_ri(p);
      kvq_store_warp<DPL, 32>((signed char*)(isv ? VRG : KRG) + sl * RGST + row * HD, (h16*)(isv ? VRGS : KRGS) + sl * RGSS + row * (HD / 32), v, 0);
#else
      const u64 row = ((u64)layer * NKVH + kh) * MAXCTX + p;
      signed char* c = (signed char*)(isv ? VC : KC) + sl * KVS + row * HD;
      h16* sc = (h16*)(isv ? VSC : KSC) + sl * KSS + row * (HD / 32);
      kvq_store_warp<DPL>(c, sc, v, (p < KVSINK || KVWIN > 0) ? 0 : isv ? VCB : KCB);
#endif
    }
  }
}
// Recent window: rows are written int8 (k_rot with the codebook of the old rows
// only past KVWIN positions back) and re-quantised once KVWIN positions old.  After a
// step of cnt tokens from ST_I(0): positions [pos - KVWIN, pos + cnt - KVWIN).
// grid (2 NKVH, layers): one block per layer and cache head.
extern "C" __global__ void __launch_bounds__(256) k_requant(int m, int dyn) {
#if KVWIN > 0
  constexpr int DPL = HD / 32;
  const int cnt = dyn ? pf_ntok(1) : m;
  const int isv = blockIdx.x >= NKVH, kh = blockIdx.x - isv * NKVH, layer = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int p0 = max(KVSINK, ST_I(0) - KVWIN), p1 = ST_I(0) + cnt - KVWIN;
  for (int p = p0 + warp; p < p1; p += 8) {
    const u64 row = ((u64)layer * NKVH + kh) * MAXCTX + p;
    signed char* c = (signed char*)(isv ? VC : KC) + (u64)ST_SLOT * KVS + row * HD;
    h16* sc = (h16*)(isv ? VSC : KSC) + (u64)ST_SLOT * KSS + row * (HD / 32);
    const float s = h2f(sc[(lane * DPL) >> 5]);
    float v[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) v[i] = (float)c[lane * DPL + i] * s;
    kvq_store_warp<DPL>(c, sc, v, isv ? VCB : KCB);
  }
#endif
}
// after attention: rotate the output heads (fp16, permuted layout) back
extern "C" __global__ void __launch_bounds__(256) k_unrot(int layer, int dyn) {
  constexpr int DPL = HD / 32;
  const int m = blockIdx.x;
  if (dyn >= 0 && m >= pf_ntok(dyn)) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  h16* row = (h16*)AOH + (u64)m * NQ;
  for (int h = warp; h < NH; h += 8) {
    float v[DPL];
    const int k0 = h * HD + lane * DPL;
#pragma unroll
    for (int i = 0; i < DPL; i += 2) {
      const u32 w = *(const u32*)(row + xp(k0 + i));
      v[i] = lo_f(w);
      v[i + 1] = hi_f(w);
    }
#if KVCENTER
    {
      const float* nu = (const float*)KMU + ((u64)layer * 2 + 1) * NKV + (h / (NH / NKVH)) * HD + lane * DPL;
#pragma unroll
      for (int i = 0; i < DPL; ++i) v[i] += nu[i];
    }
#endif
    fwht_warp<DPL>(v);
#pragma unroll
    for (int i = 0; i < DPL; i += 2) *(u32*)(row + xp(k0 + i)) = pack_h2(v[i], v[i + 1]);
  }
}
"#;

/// Hessian accumulation for weight quantisation (GPTQ, `calib`): for the layers
/// [l0, l0 + NCAL) (ST_I(7) = l0 + 1, 0: off) H += X^T X of the fp16 activations
/// entering each layer matrix (XH: qkv and gate/up input, AOH: wo input, HBH: down
/// input; permuted layout, un-permuted on the host).  Per layer HACC holds
/// [qkv D x D][wo NQ x NQ][gu D x D][dn FFN x FFN] fp32; only the upper-triangle
/// 128 x 128 tiles are written.  Block = one tile, 8 warps of 32 x 64 (mma.m16n8k16,
/// A = X^T and B = X both read with ldmatrix.trans from [token][dim] tiles), 32-token
/// steps double-buffered with cp.async.
pub const HACC_SRC: &str = r#"
#define HL ((u64)D * D * 2 + (u64)NQ * NQ + (u64)FFN * FFN)
#define HA_LD 136
template <int K>
FI void hacc(const h16* __restrict__ xa, float* __restrict__ hs, int ntok, h16 (*sa)[32][HA_LD], h16 (*sb)[32][HA_LD]) {
  constexpr int NTL = K / 128;
  int idx = blockIdx.x, ti = 0;
  while (idx >= NTL - ti) { idx -= NTL - ti; ++ti; }
  const int tj = ti + idx;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;
  auto load = [&](int st, int k0) {
#pragma unroll
    for (int c = tid; c < 1024; c += 256) {
      const int m = c >> 9, cc = c & 511, tok = cc >> 4, j = cc & 15;
      const bool v = k0 + tok < ntok;
      const h16* src = xa + (u64)(v ? k0 + tok : 0) * K + (m ? tj : ti) * 128 + j * 8;
      cp_async16(m ? &sb[st][tok][j * 8] : &sa[st][tok][j * 8], src, v);
    }
  };
  float acc[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < 8; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][b][i] = 0.f;
  const int nst = (ntok + 31) / 32;
  load(0, 0);
  cp_commit();
  for (int s = 0; s < nst; ++s) {
    if (s + 1 < nst) load((s + 1) & 1, (s + 1) * 32);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    const int st = s & 1, i8 = lane >> 3, r8 = lane & 7;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      u32 a[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
        ldsm_x4_t(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sa[st][ks * 16 + (i8 >> 1) * 8 + r8][wm * 32 + mt * 16 + (i8 & 1) * 8]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        u32 b0, b1, b2, b3;
        ldsm_x4_t(b0, b1, b2, b3, &sb[st][ks * 16 + (i8 & 1) * 8 + r8][wn * 64 + np * 16 + (i8 >> 1) * 8]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_f16(acc[mt][2 * np], a[mt], b0, b1);
          mma_f16(acc[mt][2 * np + 1], a[mt], b2, b3);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = ti * 128 + wm * 32 + mt * 16 + g + 8 * h, col = tj * 128 + wn * 64 + nt * 8 + 2 * t;
        float2* p = (float2*)(hs + (u64)row * K + col);
        float2 v = *p;
        v.x += acc[mt][nt][2 * h];
        v.y += acc[mt][nt][2 * h + 1];
        *p = v;
      }
}
extern "C" __global__ void __launch_bounds__(256) k_hacc(int layer, int which, int dyn) {
  const int l0 = ST_I(7) - 1;
  if (l0 < 0 || layer < l0 || layer >= l0 + NCAL) return;
  __shared__ __align__(16) h16 sa[2][32][HA_LD];
  __shared__ __align__(16) h16 sb[2][32][HA_LD];
  float* hb = (float*)HACC + (u64)(layer - l0) * HL;
  const int nt = pf_ntok(dyn);
  if (which == 0) hacc<D>((const h16*)XH, hb, nt, sa, sb);
  else if (which == 1) hacc<NQ>((const h16*)AOH, hb + (u64)D * D, nt, sa, sb);
  else if (which == 2) hacc<D>((const h16*)XH, hb + (u64)D * D + (u64)NQ * NQ, nt, sa, sb);
  else if (blockIdx.x < (FFN / 128) * (FFN / 128 + 1) / 2) hacc<FFN>((const h16*)HBH, hb + (u64)D * D * 2 + (u64)NQ * NQ, nt, sa, sb);
}
"#;

/// Rotated weights (WROT): the input dimension of every layer matrix is stored
/// multiplied by a block Walsh-Hadamard matrix (W H, spreading outlier channels before
/// quantisation); the activations entering the matrix (XH, AOH, HBH: fp16, permuted
/// layout) are rotated alike, so W x = (W H)(H x).  Blocks of HB_D / HB_Q / HB_F.
/// grid (rows, row length / block); rows past the step's tokens skip.
pub const WROT_SRC: &str = r#"
FI float rsign_f(int i) {
  u32 h = (u32)i * 0x9E3779B1u;
  h ^= h >> 15;
  h *= 0x85EBCA77u;
  h ^= h >> 13;
  return (h & 1) ? -1.f : 1.f;
}
template <int B>
FI void had_rows(h16* buf, int len, int ntok) {
  __shared__ float sb[B];
  const int m = blockIdx.x;
  if (m >= ntok) return;
  h16* row = buf + (u64)m * len + blockIdx.y * B;
  for (int i = threadIdx.x; i < B; i += blockDim.x) sb[i] = h2f(row[xp(i)]) * (WSIGN ? rsign_f(blockIdx.y * B + i) : 1.f);
  __syncthreads();
  for (int h = 1; h < B; h <<= 1) {
    for (int t = threadIdx.x; t < B / 2; t += blockDim.x) {
      const int i = (t / h) * 2 * h + (t % h), j = i + h;
      const float a = sb[i], b = sb[j];
      sb[i] = a + b;
      sb[j] = a - b;
    }
    __syncthreads();
  }
  const float sc = rsqrtf((float)B);
  for (int i = threadIdx.x; i < B; i += blockDim.x) row[xp(i)] = f2h(sb[i] * sc);
}
extern "C" __global__ void __launch_bounds__(256) k_had_d(int m, int dyn) { had_rows<HB_D>((h16*)XH, D, dyn ? pf_ntok(1) : m); }
extern "C" __global__ void __launch_bounds__(256) k_had_q(int m, int dyn) { had_rows<HB_Q>((h16*)AOH, NQ, dyn ? pf_ntok(1) : m); }
extern "C" __global__ void __launch_bounds__(256) k_had_f(int m, int dyn) { had_rows<HB_F>((h16*)HBH, FFN, dyn ? pf_ntok(1) : m); }
"#;

/// Perplexity evaluation: negative log-likelihood of every next prompt token under the
/// exact fp16 output layer (device copy, `LmMode::Exact`).
///
/// k_pplhead: block = 128 vocabulary rows x 64 tokens of the chunk (8 warps = 4 row
/// groups x 2 token halves, each 2 m16 x 4 n8 mma tiles), 3-stage cp.async over k
/// blocks of 32 (A rows via ldmatrix from a padded tile, B = the permuted fp16 rows of
/// XH as in w4_gemm).  The [128][64] logit tile yields per token the block's max and
/// sum of exp (-> PPL_PART) and, when the target token's row lies in the block, its
/// logit (-> PPL_TGT).  k_pplred: per token, logsumexp over the row blocks minus the
/// target logit -> NLL[position] (natural log).
///
/// PPL_K (teacher KL): k_pplhead also copies the logits of the teacher's top PPL_K ids
/// (TK_IDX, ascending) that lie in its block to PPL_STU and sums exp over the block's
/// other rows (-> PPL_REST, same max as PPL_PART); k_pplred turns them into log-probs
/// and writes KL(teacher || model) over those ids plus the rest as one outcome -> KLB
/// (the model's rest mass summed directly, not 1 - top mass).
/// PPL_DUMP (teacher mode): k_pplhead writes the chunk's logits to PPL_LOGB [PF][V].
pub const PPL_SRC: &str = r#"
#define PPL_NRB ((V + 127) / 128)
#define PPL_LDA 40
extern "C" __global__ void __launch_bounds__(256) k_pplhead(int dyn) {
  constexpr int NB = D / 32, NST = 3, ASZ = 128 * PPL_LDA, BSZ = 64 * 32;
  __shared__ __align__(16) h16 sm[NST * (ASZ + BSZ)];
  static_assert(NST * (ASZ + BSZ) * 2 >= 128 * 65 * 4 + 64 * 16, "epilogue tile and teacher mask");
  const int nt = pf_ntok(dyn), t0 = blockIdx.y * 64, rb = blockIdx.x;
  if (t0 >= nt) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp & 3, wt = warp >> 2;
  const h16* W = (const h16*)LM_W;
  const h16* xh = (const h16*)XH;
  auto load = [&](int st, int kb) {
    h16* As = sm + st * (ASZ + BSZ);
    h16* Bs = As + ASZ;
    for (int c = tid; c < 768; c += 256) {
      if (c < 512) {
        const int r = c >> 2, j = c & 3, row = rb * 128 + r;
        const bool v = row < V;
        cp_async16(As + r * PPL_LDA + j * 8, W + (u64)(v ? row : 0) * D + kb * 32 + j * 8, v);
      } else {
        const int cc = c - 512, tok = cc >> 2, j = cc & 3;
        const bool v = t0 + tok < nt;
        cp_async16(Bs + tok * 32 + j * 8, xh + (u64)(v ? t0 + tok : 0) * D + kb * 32 + j * 8, v);
      }
    }
  };
#pragma unroll
  for (int st = 0; st < NST - 1; ++st) {
    if (st < NB) load(st, st);
    cp_commit();
  }
  float acc[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][n][i] = 0.f;
  for (int kb = 0; kb < NB; ++kb) {
    cp_wait<NST - 2>();
    __syncthreads();
    {
      const int nk = kb + NST - 1;
      if (nk < NB) load(nk % NST, nk);
      cp_commit();
    }
    const h16* As = sm + (kb % NST) * (ASZ + BSZ);
    const h16* Bs = As + ASZ;
    uint4 b[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) b[n] = *(const uint4*)(Bs + (wt * 32 + n * 8 + g) * 32 + t * 8);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        u32 a[4];
        ldsm_x4(a[0], a[1], a[2], a[3], As + (wr * 32 + mt * 16 + (lane & 15)) * PPL_LDA + sl * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_f16(acc[mt][n], a, sl ? b[n].z : b[n].x, sl ? b[n].w : b[n].y);
      }
  }
  cp_wait<0>();
  __syncthreads();
  float* tile = (float*)sm;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = wr * 32 + mt * 16 + g + ((i & 2) ? 8 : 0), tok = wt * 32 + n * 8 + 2 * t + (i & 1);
        tile[row * 65 + tok] = acc[mt][n][i];
      }
  __syncthreads();
  const int nrow = min(128, V - rb * 128);
#ifdef PPL_DUMP
  for (int i = tid; i < 64 * 128; i += 256) {
    const int tk = i >> 7, r = i & 127;
    if (t0 + tk < nt && r < nrow) ((float*)PPL_LOGB)[(u64)(t0 + tk) * V + rb * 128 + r] = tile[r * 65 + tk];
  }
#endif
  // per token: 4 threads x 32 rows each
  const int tok = tid >> 2, sub = tid & 3;
  float mx = -3.0e38f;
  for (int r = sub; r < nrow; r += 4) mx = fmaxf(mx, tile[r * 65 + tok]);
  mx = fmaxf(mx, __shfl_xor_sync(FULLMASK, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(FULLMASK, mx, 2));
#ifdef PPL_K
  // the teacher's ids in this block: logits to PPL_STU, rows marked in a bit mask
  // (after the tile in shared memory) so the rest can be summed without them
  u32* tmask = (u32*)(tile + 128 * 65) + tok * 4;
  if (sub == 0) tmask[0] = tmask[1] = tmask[2] = tmask[3] = 0u;
  __syncwarp();
  if (t0 + tok < nt) {
    const int p = ST_I(0) + t0 + tok;
    const int* ti = (const int*)TK_IDX + (u64)p * PPL_K;
    if (p + 1 < ST_I(2) && ti[PPL_K - 1] >= rb * 128 && ti[0] < rb * 128 + nrow) {
      for (int k = sub; k < PPL_K; k += 4) {
        const int r = ti[k] - rb * 128;
        if (r >= 0 && r < nrow) {
          ((float*)PPL_STU)[(t0 + tok) * PPL_K + k] = tile[r * 65 + tok];
          atomicOr(tmask + (r >> 5), 1u << (r & 31));
        }
      }
    }
  }
  __syncwarp();
  float sr = 0.f;
#endif
  float se = 0.f;
  for (int r = sub; r < nrow; r += 4) {
    const float e = expf(tile[r * 65 + tok] - mx);
    se += e;
#ifdef PPL_K
    if (!((tmask[r >> 5] >> (r & 31)) & 1u)) sr += e;
#endif
  }
  se += __shfl_xor_sync(FULLMASK, se, 1);
  se += __shfl_xor_sync(FULLMASK, se, 2);
#ifdef PPL_K
  sr += __shfl_xor_sync(FULLMASK, sr, 1);
  sr += __shfl_xor_sync(FULLMASK, sr, 2);
  if (sub == 0 && t0 + tok < nt) ((float*)PPL_REST)[(u64)rb * PF + t0 + tok] = sr;
#endif
  if (sub == 0 && t0 + tok < nt) {
    ((float2*)PPL_PART)[(u64)rb * PF + t0 + tok] = make_float2(mx, se);
    const int p = ST_I(0) + t0 + tok;
    if (p + 1 < ST_I(2)) {
      const int tg = ((const int*)PROMPT)[p + 1] - rb * 128;
      if (tg >= 0 && tg < nrow) ((float*)PPL_TGT)[t0 + tok] = tile[tg * 65 + tok];
    }
  }
}
extern "C" __global__ void __launch_bounds__(256) k_pplred(int dyn) {
  const int tok = blockIdx.x;
  if (tok >= pf_ntok(dyn)) return;
  __shared__ float red[8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float2* pp = (const float2*)PPL_PART;
  float mx = -3.0e38f;
  for (int rb = threadIdx.x; rb < PPL_NRB; rb += blockDim.x) mx = fmaxf(mx, pp[(u64)rb * PF + tok].x);
  mx = warp_max(mx);
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  float MX = red[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) MX = fmaxf(MX, red[w]);
  __syncthreads();
  float se = 0.f, sr = 0.f;
  for (int rb = threadIdx.x; rb < PPL_NRB; rb += blockDim.x) {
    const float2 v = pp[(u64)rb * PF + tok];
    const float f = expf(v.x - MX);
    se += v.y * f;
#ifdef PPL_K
    sr += ((const float*)PPL_REST)[(u64)rb * PF + tok] * f;
#endif
  }
  se = warp_sum(se);
  __shared__ float red2[8];
  if (lane == 0) red[warp] = se;
#ifdef PPL_K
  sr = warp_sum(sr);
  if (lane == 0) red2[warp] = sr;
#endif
  __syncthreads();
  float S = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) S += red[w];
  const int p = ST_I(0) + tok;
  if (p + 1 >= ST_I(2)) return;
  const float lse = MX + logf(S);
  if (threadIdx.x == 0) ((float*)NLL)[p] = lse - ((const float*)PPL_TGT)[tok];
#ifdef PPL_K
  float R = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) R += red2[w];
  // sum over the top k of p_t (log p_t - log p_s)
  float a = 0.f;
  for (int k = threadIdx.x; k < PPL_K; k += blockDim.x) {
    const float lt = ((const float*)TK_LP)[(u64)p * PPL_K + k];
    a += expf(lt) * (lt - (((const float*)PPL_STU)[tok * PPL_K + k] - lse));
  }
  a = warp_sum(a);
  __syncthreads();
  if (lane == 0) red[warp] = a;
  __syncthreads();
  if (threadIdx.x == 0) {
    float A = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) A += red[w];
    // the rest as one outcome: p_t,rest (log p_t,rest - log p_s,rest), the model's
    // rest mass R / S summed over the rows outside the teacher's top k
    const float lt = ((const float*)TK_TAIL)[p];
    const float pt = expf(lt);
    ((float*)KLB)[p] = A + (pt > 0.f ? pt * (lt - (logf(fmaxf(R, 1e-37f)) - logf(S))) : 0.f);
  }
#endif
}
"#;

pub const FINISH: &str = r#"
// m < 0: the step was the last, partial prefill chunk (all remaining prompt tokens)
extern "C" __global__ void k_finish(int m, int has_lm) { finish_body(m < 0 ? PROMPT_LEFT : m, has_lm); }
"#;

/// Speculative decoding (compiled into both members of a pair).  Shared block SPEC:
/// [0] target position of tok[0], [1] token at that position - 1, [2] proposals made
/// this round, [4] rounds, [5] accepted drafts, [6] proposed drafts, [16..] tok:
/// tok[0] = last emitted token (not yet in the target's cache), tok[1..=k] = drafts.
pub const SPEC_SRC: &str = r#"
#define SP_I(i) (((int*)SPEC)[i])
#define SP_TOK (((int*)SPEC) + 16)
FI int best_tok(int i) { return (int)(0xFFFFFFFFu - (u32)(ST_BEST[i] & 0xFFFFFFFFull)); }
FI void reset_heads() {
#pragma unroll
  for (int i = 0; i < MMAX; ++i) {
    ST_BEST[i] = 0;
    ST_AMAX[i] = 0;
  }
}
// target, after the prompt: the first generated token opens the first round
extern "C" __global__ void k_spinit() {
  SP_I(0) = ST_I(0);
  SP_I(1) = ((const int*)PROMPT)[ST_I(0) - 1];
  SP_TOK[0] = ST_TOKS[0];
  SP_I(2) = 0;
  SP_I(4) = 0;
  SP_I(5) = 0;
  SP_I(6) = 0;
}
// draft, round start: feed [token before tok0, tok0] at [pos-1, pos]; the first of
// the two re-writes an existing cache entry with identical values
extern "C" __global__ void k_dsync() {
  ST_I(0) = SP_I(0) - 1;
  ST_TOKS[0] = SP_I(1);
  ST_TOKS[1] = SP_TOK[0];
  SP_I(2) = 0;
}
extern "C" __global__ void k_dfinish(int M) {
  const int tok = best_tok(0);
  reset_heads();
  const int j = SP_I(2);
  SP_TOK[1 + j] = tok;
  SP_I(2) = j + 1;
  ST_TOKS[0] = tok;
  ST_I(0) += M;
}
// target, verify step input: [tok0, d1..dk] at pos..pos+k
extern "C" __global__ void k_tsync(int M) {
  ST_I(0) = SP_I(0);
  for (int i = 0; i < M; ++i) ST_TOKS[i] = SP_TOK[i];
}
// target: longest prefix of drafts equal to the target's own argmax, plus the
// target's token after it; emit them and open the next round
extern "C" __global__ void k_accept(int K) {
  const int pos = SP_I(0);
  int n = 0;
  while (n < K && best_tok(n) == SP_TOK[n + 1]) ++n;
  const int bonus = best_tok(n);
  reset_heads();
  int no = ST_I(1);
  for (int i = 1; i <= n; ++i) ((int*)OUTB)[no++] = SP_TOK[i];
  ((int*)OUTB)[no++] = bonus;
  ST_I(1) = no;
  SP_I(1) = SP_TOK[n];
  SP_TOK[0] = bonus;
  SP_I(0) = pos + n + 1;
  ST_I(0) = pos + n + 1;
  ST_TOKS[0] = bonus;
  SP_I(4) += 1;
  SP_I(5) += n;
  SP_I(6) += K;
}
"#;
