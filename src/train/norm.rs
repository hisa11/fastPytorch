//! Fused normalisation kernels for training (residual add + RMSNorm forward, and a
//! deterministic two-stage RMSNorm backward without atomics).
//!
//! `SRC` is appended after `kernels::SRC` and `flash::SRC` and compiled into the same
//! module; its identifiers use the `nm_` / `NM_` prefix to stay clear of theirs.

use super::dev::{A, Buf, Dev};

type R<T> = Result<T, String>;

fn aligned16(p: u64) -> bool {
    p == 0 || (p & 15) == 0
}

/// Fused `x_new = a + b`, `h = rms(x_new, g, eps)` (`rstd` saved for backward).
pub fn add_rms(
    dev: &'static Dev,
    a: u64,
    b: u64,
    g: u64,
    n: usize,
    d: usize,
    eps: f32,
) -> R<(Buf, Buf, Buf)> {
    let x_new = dev.alloc(n * d)?;
    let h = dev.alloc(n * d)?;
    let rstd = dev.alloc(n)?;
    let vec_ok = d % 4 == 0 && d <= 4096 && aligned16(a) && aligned16(b) && aligned16(g) && aligned16(x_new.ptr) && aligned16(h.ptr);
    let (name, block): (&'static str, u32) = if vec_ok {
        if d <= 512 {
            ("k_nm_add_rms_v4_128", 128)
        } else if d <= 1024 {
            ("k_nm_add_rms_v4_256", 256)
        } else {
            ("k_nm_add_rms_v4_1024", 256)
        }
    } else {
        ("k_nm_add_rms_s", 256)
    };
    dev.launch_l(
        name,
        (n as u32, 1, 1),
        block,
        &[
            A::P(a),
            A::P(b),
            A::P(g),
            A::P(x_new.ptr),
            A::P(h.ptr),
            A::P(rstd.ptr),
            A::I(d as i32),
            A::F(eps),
        ],
        Some(|| format!("{name} n{n} d{d}")),
    )?;
    Ok((x_new, h, rstd))
}

/// Deterministic two-stage RMSNorm backward (no atomics).
/// - `dx`: `Some((ptr, acc))` to write or accumulate `dL/dx`, `None` to skip.
/// - `dg`: `Some((ptr, acc))` to write or accumulate `dL/dgamma`, `None` to skip.
#[allow(clippy::too_many_arguments)]
pub fn rms_bwd(
    dev: &'static Dev,
    x: u64,
    g: u64,
    rstd: u64,
    dy: u64,
    dx: Option<(u64, bool)>,
    dg: Option<(u64, bool)>,
    n: usize,
    d: usize,
) -> R<()> {
    if dx.is_none() && dg.is_none() {
        return Ok(());
    }
    let (dxp, acc_x) = dx.unwrap_or((0, false));
    let (dgp, acc_g) = dg.unwrap_or((0, false));
    let do_g = dg.is_some();
    let grid_x = n.min(if d <= 1024 { 96 } else { 48 }).max(1);
    let dg_part = if do_g { Some(dev.alloc(grid_x * d)?) } else { None };
    let part_p = dg_part.as_ref().map_or(0, |b| b.ptr);
    let vec_ok = d % 4 == 0 && d <= 4096 && aligned16(x) && aligned16(g) && aligned16(dy) && aligned16(dxp) && aligned16(part_p);
    let (name, block): (&'static str, u32) = if vec_ok {
        if d <= 512 {
            ("k_nm_rms_bwd_v4_128", 128)
        } else if d <= 1024 {
            ("k_nm_rms_bwd_v4_256", 256)
        } else {
            ("k_nm_rms_bwd_v4_1024", 256)
        }
    } else {
        ("k_nm_rms_bwd_s", 256)
    };
    dev.launch_l(
        name,
        (grid_x as u32, 1, 1),
        block,
        &[
            A::P(x),
            A::P(g),
            A::P(rstd),
            A::P(dy),
            A::P(dxp),
            A::P(part_p),
            A::I(n as i32),
            A::I(d as i32),
            A::I(acc_x as i32),
            A::I(do_g as i32),
        ],
        Some(|| format!("{name} n{n} d{d} g{grid_x}")),
    )?;
    if do_g {
        dev.launch_l(
            "k_nm_rms_bwd_reduce",
            (d.div_ceil(256).clamp(1, 256) as u32, 1, 1),
            256,
            &[
                A::P(part_p),
                A::P(dgp),
                A::I(grid_x as i32),
                A::I(d as i32),
                A::I(acc_g as i32),
            ],
            Some(|| format!("k_nm_rms_bwd_reduce d{d} g{grid_x}")),
        )?;
    }
    Ok(())
}

pub const SRC: &str = r#"
// ---------------------------------------------------------------- fused norm
template <int NM_ITEMS, int NM_THREADS>
FI void nm_add_rms_v4_body(const float* __restrict__ a, const float* __restrict__ b,
                           const float* __restrict__ gam, float* __restrict__ x_new,
                           float* __restrict__ h, float* __restrict__ rstd, int d, float eps) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int v = d >> 2;
  const i64 row_off = (i64)r * v;
  const float4* a4 = reinterpret_cast<const float4*>(a) + row_off;
  const float4* b4 = reinterpret_cast<const float4*>(b) + row_off;
  const float4* g4 = reinterpret_cast<const float4*>(gam);
  float4* x4 = reinterpret_cast<float4*>(x_new) + row_off;
  float4* h4 = reinterpret_cast<float4*>(h) + row_off;

  float4 xv[NM_ITEMS];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < NM_ITEMS; ++j) {
    const int i = tid + j * NM_THREADS;
    if (i < v) {
      const float4 av = a4[i], bv = b4[i];
      const float4 t = {av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w};
      xv[j] = t;
      x4[i] = t;
      s += t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
    }
  }
  s = block_sum(s, red);
  const float rs = rsqrtf(s / (float)d + eps);
  if (tid == 0) rstd[r] = rs;
#pragma unroll
  for (int j = 0; j < NM_ITEMS; ++j) {
    const int i = tid + j * NM_THREADS;
    if (i < v) {
      const float4 gv = g4[i];
      const float4 t = xv[j];
      h4[i] = {t.x * rs * gv.x, t.y * rs * gv.y, t.z * rs * gv.z, t.w * rs * gv.w};
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
k_nm_add_rms_v4_128(const float* a, const float* b, const float* gam, float* x_new, float* h, float* rstd, int d, float eps) {
  nm_add_rms_v4_body<1, 128>(a, b, gam, x_new, h, rstd, d, eps);
}
extern "C" __global__ void __launch_bounds__(256)
k_nm_add_rms_v4_256(const float* a, const float* b, const float* gam, float* x_new, float* h, float* rstd, int d, float eps) {
  nm_add_rms_v4_body<1, 256>(a, b, gam, x_new, h, rstd, d, eps);
}
extern "C" __global__ void __launch_bounds__(256)
k_nm_add_rms_v4_1024(const float* a, const float* b, const float* gam, float* x_new, float* h, float* rstd, int d, float eps) {
  nm_add_rms_v4_body<4, 256>(a, b, gam, x_new, h, rstd, d, eps);
}

// Scalar fallback for arbitrary d (including non-multiples of 4 and d > 4096).
extern "C" __global__ void __launch_bounds__(256)
k_nm_add_rms_s(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ gam,
               float* __restrict__ x_new, float* __restrict__ h, float* __restrict__ rstd, int d, float eps) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const i64 off = (i64)r * d;
  float s = 0.f;
  for (int i = tid; i < d; i += 256) {
    const float v = a[off + i] + b[off + i];
    x_new[off + i] = v;
    s += v * v;
  }
  s = block_sum(s, red);
  const float rs = rsqrtf(s / (float)d + eps);
  if (tid == 0) rstd[r] = rs;
  for (int i = tid; i < d; i += 256) {
    h[off + i] = x_new[off + i] * rs * gam[i];
  }
}

template <int NM_ITEMS, int NM_THREADS>
FI void nm_rms_bwd_v4_body(const float* __restrict__ x, const float* __restrict__ gam,
                           const float* __restrict__ rstd, const float* __restrict__ dy,
                           float* __restrict__ dx, float* __restrict__ dg_part,
                           int n, int d, int acc_x, int do_g) {
  __shared__ float red[32];
  const int tid = threadIdx.x;
  const int v = d >> 2;
  const float4* g4 = reinterpret_cast<const float4*>(gam);
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* dy4 = reinterpret_cast<const float4*>(dy);
  float4* dx4 = dx ? reinterpret_cast<float4*>(dx) : nullptr;
  const float inv_d = 1.f / (float)d;

  float4 gv[NM_ITEMS];
  float4 dga[NM_ITEMS];
#pragma unroll
  for (int j = 0; j < NM_ITEMS; ++j) {
    const int i = tid + j * NM_THREADS;
    gv[j] = (i < v) ? g4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    dga[j] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  for (int r = blockIdx.x; r < n; r += gridDim.x) {
    const i64 row_off = (i64)r * v;
    float4 xv[NM_ITEMS];
    float4 dv[NM_ITEMS];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < NM_ITEMS; ++j) {
      const int i = tid + j * NM_THREADS;
      if (i < v) {
        const float4 xi = x4[row_off + i];
        const float4 di = dy4[row_off + i];
        const float4 gi = gv[j];
        xv[j] = xi;
        dv[j] = {di.x * gi.x, di.y * gi.y, di.z * gi.z, di.w * gi.w};
        s += dv[j].x * xi.x + dv[j].y * xi.y + dv[j].z * xi.z + dv[j].w * xi.w;
        if (do_g) {
          const float rs_g = rstd[r];
          dga[j].x += di.x * xi.x * rs_g;
          dga[j].y += di.y * xi.y * rs_g;
          dga[j].z += di.z * xi.z * rs_g;
          dga[j].w += di.w * xi.w * rs_g;
        }
      }
    }
    s = block_sum(s, red);
    if (dx4) {
      const float rs = rstd[r];
      const float c = s * rs * rs * rs * inv_d;
#pragma unroll
      for (int j = 0; j < NM_ITEMS; ++j) {
        const int i = tid + j * NM_THREADS;
        if (i < v) {
          const float4 xi = xv[j];
          const float4 gd = dv[j];
          float4 out = {rs * gd.x - xi.x * c, rs * gd.y - xi.y * c, rs * gd.z - xi.z * c, rs * gd.w - xi.w * c};
          if (acc_x) {
            const float4 old = dx4[row_off + i];
            out.x += old.x; out.y += old.y; out.z += old.z; out.w += old.w;
          }
          dx4[row_off + i] = out;
        }
      }
    }
  }
  if (do_g) {
    float4* p4 = reinterpret_cast<float4*>(dg_part) + (i64)blockIdx.x * v;
#pragma unroll
    for (int j = 0; j < NM_ITEMS; ++j) {
      const int i = tid + j * NM_THREADS;
      if (i < v) p4[i] = dga[j];
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
k_nm_rms_bwd_v4_128(const float* x, const float* gam, const float* rstd, const float* dy, float* dx,
                    float* dg_part, int n, int d, int acc_x, int do_g) {
  nm_rms_bwd_v4_body<1, 128>(x, gam, rstd, dy, dx, dg_part, n, d, acc_x, do_g);
}
extern "C" __global__ void __launch_bounds__(256)
k_nm_rms_bwd_v4_256(const float* x, const float* gam, const float* rstd, const float* dy, float* dx,
                    float* dg_part, int n, int d, int acc_x, int do_g) {
  nm_rms_bwd_v4_body<1, 256>(x, gam, rstd, dy, dx, dg_part, n, d, acc_x, do_g);
}
extern "C" __global__ void __launch_bounds__(256)
k_nm_rms_bwd_v4_1024(const float* x, const float* gam, const float* rstd, const float* dy, float* dx,
                     float* dg_part, int n, int d, int acc_x, int do_g) {
  nm_rms_bwd_v4_body<4, 256>(x, gam, rstd, dy, dx, dg_part, n, d, acc_x, do_g);
}

// Scalar fallback for arbitrary d (no atomics, deterministic partial sums).
extern "C" __global__ void __launch_bounds__(256)
k_nm_rms_bwd_s(const float* __restrict__ x, const float* __restrict__ gam, const float* __restrict__ rstd,
               const float* __restrict__ dy, float* __restrict__ dx, float* __restrict__ dg_part,
               int n, int d, int acc_x, int do_g) {
  __shared__ float red[32];
  const int tid = threadIdx.x;
  float* pg = do_g ? dg_part + (i64)blockIdx.x * d : nullptr;
  if (pg) {
    for (int i = tid; i < d; i += 256) pg[i] = 0.f;
  }
  const float inv_d = 1.f / (float)d;
  for (int r = blockIdx.x; r < n; r += gridDim.x) {
    const float* xr = x + (i64)r * d;
    const float* dyr = dy + (i64)r * d;
    const float rs = rstd[r];
    float s = 0.f;
    for (int i = tid; i < d; i += 256) s += gam[i] * dyr[i] * xr[i];
    s = block_sum(s, red);
    const float c = s * rs * rs * rs * inv_d;
    float* dxr = dx ? dx + (i64)r * d : nullptr;
    for (int i = tid; i < d; i += 256) {
      if (dxr) {
        const float val = rs * gam[i] * dyr[i] - xr[i] * c;
        dxr[i] = acc_x ? dxr[i] + val : val;
      }
      if (pg) {
        pg[i] += dyr[i] * xr[i] * rs;
      }
    }
  }
}

// Stage 2: deterministic fixed-order reduction of dg_part[groups][d] -> dgam[d].
extern "C" __global__ void __launch_bounds__(256)
k_nm_rms_bwd_reduce(const float* __restrict__ dg_part, float* __restrict__ dgam,
                    int groups, int d, int acc_g) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < d; i += gridDim.x * blockDim.x) {
    float s = 0.f;
    for (int b = 0; b < groups; ++b) s += dg_part[(i64)b * d + i];
    dgam[i] = acc_g ? dgam[i] + s : s;
  }
}
"#;
