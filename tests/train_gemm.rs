//! GPU correctness of the training GEMMs (`Dev::gemm`): the bf16 tensor-core kernels
//! (`k_hgemm_*`, incl. split-K) and the TF32 kernels (`k_gemm_*`) against an f64 CPU
//! reference computed from the same fp32 inputs.  Skipped when there is no CUDA device.
//!
//! One `#[test]` only: `Dev::new` compiles the CUDA module with NVRTC once per process.
use fpt::rng::Rng;
use fpt::train::dev::{Batch, Dev, Gm};

#[derive(Clone)]
struct Case {
    name: String,
    m: usize,
    n: usize,
    k: usize,
    akc: bool,
    bkc: bool,
    lda: usize,
    ldb: usize,
    ldc: usize,
    batch: Batch,
    /// (so, si, div) for A and B; (so, si) for C
    a_off: (usize, usize, usize),
    b_off: (usize, usize, usize),
    c_off: (usize, usize),
    alpha: f32,
    beta: f32,
    /// floats the A / B device pointer is advanced by (1 => misaligned for float4)
    a_pad: usize,
    b_pad: usize,
    /// the case is meant to exercise split-K: assert that `Dev::split_k` splits it
    want_split: bool,
}

impl Case {
    fn new(name: &str, m: usize, n: usize, k: usize, akc: bool, bkc: bool) -> Case {
        Case {
            name: name.to_string(),
            m,
            n,
            k,
            akc,
            bkc,
            lda: if akc { k } else { m },
            ldb: if bkc { k } else { n },
            ldc: n,
            batch: Batch::ONE,
            a_off: (0, 0, 1),
            b_off: (0, 0, 1),
            c_off: (0, 0),
            alpha: 1.0,
            beta: 0.0,
            a_pad: 0,
            b_pad: 0,
            want_split: false,
        }
    }
    fn split(mut self) -> Case {
        self.want_split = true;
        self
    }
    fn ab(mut self, alpha: f32, beta: f32) -> Case {
        self.alpha = alpha;
        self.beta = beta;
        self
    }
}

/// Element offset of batch item (zo, zi) for a Gm-style (so, si, div) triple.
fn off(t: (usize, usize, usize), zo: usize, zi: usize) -> usize {
    zo * t.0 + (zi / t.2) * t.1
}

/// Number of floats one matrix of `rows x cols` logical size spans for the layout.
fn extent(ld: usize, kc: bool, outer: usize, inner: usize) -> usize {
    // kc: element (o, i) at o*ld + i with o in [0, outer), i in [0, inner)
    let _ = kc;
    (outer - 1) * ld + inner
}

fn buf_len(c: &Case, which: u8) -> usize {
    let (t, ext) = match which {
        0 => (c.a_off, if c.akc { extent(c.lda, true, c.m, c.k) } else { extent(c.lda, false, c.k, c.m) }),
        1 => (c.b_off, if c.bkc { extent(c.ldb, true, c.n, c.k) } else { extent(c.ldb, false, c.k, c.n) }),
        _ => ((c.c_off.0, c.c_off.1, 1), extent(c.ldc, true, c.m, c.n)),
    };
    let mut mx = 0;
    for zo in 0..c.batch.outer {
        for zi in 0..c.batch.inner {
            mx = mx.max(off(t, zo, zi));
        }
    }
    mx + ext + match which {
        0 => c.a_pad,
        1 => c.b_pad,
        _ => 0,
    }
}

fn run_case(dev: &'static Dev, c: &Case, bf16: bool, rng_seed: u64) -> Result<f64, String> {
    let (m, n, k) = (c.m, c.n, c.k);
    let mut rng = Rng::new(rng_seed);
    let ha = rng.vec(buf_len(c, 0), 1.0);
    let hb = rng.vec(buf_len(c, 1), 1.0);
    let hc = rng.vec(buf_len(c, 2), 1.0);

    // f64 reference; only written C positions change, the rest must stay untouched
    let mut want: Vec<f64> = hc.iter().map(|&v| v as f64).collect();
    let (mut amax, mut bmax) = (0f64, 0f64);
    let mut ag = vec![0f64; m * k];
    let mut bg = vec![0f64; n * k];
    for zo in 0..c.batch.outer {
        for zi in 0..c.batch.inner {
            let ao = c.a_pad + off(c.a_off, zo, zi);
            let bo = c.b_pad + off(c.b_off, zo, zi);
            let co = zo * c.c_off.0 + zi * c.c_off.1;
            for i in 0..m {
                for l in 0..k {
                    let v = ha[ao + if c.akc { i * c.lda + l } else { l * c.lda + i }] as f64;
                    ag[i * k + l] = v;
                    amax = amax.max(v.abs());
                }
            }
            for j in 0..n {
                for l in 0..k {
                    let v = hb[bo + if c.bkc { j * c.ldb + l } else { l * c.ldb + j }] as f64;
                    bg[j * k + l] = v;
                    bmax = bmax.max(v.abs());
                }
            }
            for i in 0..m {
                let ar = &ag[i * k..(i + 1) * k];
                for j in 0..n {
                    let br = &bg[j * k..(j + 1) * k];
                    let s: f64 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
                    let o = co + i * c.ldc + j;
                    want[o] = c.alpha as f64 * s + c.beta as f64 * hc[o] as f64;
                }
            }
        }
    }

    let da = dev.upload(&ha)?;
    let db = dev.upload(&hb)?;
    let dc = dev.upload(&hc)?;
    dev.set_gemm_bf16(bf16);
    let a = Gm::new(da.ptr + 4 * c.a_pad as u64, c.lda, c.akc).batch(c.a_off.0, c.a_off.1, c.a_off.2);
    let b = Gm::new(db.ptr + 4 * c.b_pad as u64, c.ldb, c.bkc).batch(c.b_off.0, c.b_off.1, c.b_off.2);
    let cg = Gm::new(dc.ptr, c.ldc, true).batch(c.c_off.0, c.c_off.1, 1);
    dev.gemm(m, n, k, a, b, cg, c.alpha, c.beta, c.batch)?;
    let got = dc.read()?;

    let scale = (c.alpha.abs() as f64).max(1e-3) * (k as f64).sqrt() * amax * bmax;
    let mut err = 0f64;
    for (g, w) in got.iter().zip(&want) {
        let e = if g.is_finite() { (*g as f64 - w).abs() } else { f64::INFINITY };
        err = err.max(e);
    }
    Ok(err / scale)
}

fn silu64(g: f64) -> f64 {
    g / (1.0 + (-g).exp())
}

/// Max |got - want| over the whole buffer (non-finite => inf), divided by `scale`.
fn max_err(got: &[f32], want: &[f64], scale: f64) -> f64 {
    let mut err = 0f64;
    for (g, w) in got.iter().zip(want) {
        let e = if g.is_finite() { (*g as f64 - w).abs() } else { f64::INFINITY };
        err = err.max(e);
    }
    err / scale
}

/// `Dev::gemm_swiglu` (bf16): gu = x W^T and h = silu(gate) * up against f64.  `ldh` is the
/// row stride of h (the padding columns must stay untouched).
fn run_swiglu(dev: &'static Dev, m: usize, f: usize, k: usize, ldh: usize, seed: u64) -> Result<(f64, f64), String> {
    let n = 2 * f;
    let mut rng = Rng::new(seed);
    let ha = rng.vec(m * k, 1.0);
    let hb = rng.vec(n * k, 1.0);
    let hgu = rng.vec(m * n, 1.0);
    let hh = rng.vec(m * ldh, 1.0);
    // f64 reference; gu is fully overwritten, h only at [r*ldh + j], j < f
    let mut gu_ref = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            gu_ref[i * n + j] = (0..k).map(|l| ha[i * k + l] as f64 * hb[j * k + l] as f64).sum();
        }
    }
    let mut h_ref: Vec<f64> = hh.iter().map(|&v| v as f64).collect();
    let mut hmax = 0f64;
    for i in 0..m {
        for j in 0..f {
            let v = silu64(gu_ref[i * n + 2 * j]) * gu_ref[i * n + 2 * j + 1];
            h_ref[i * ldh + j] = v;
            hmax = hmax.max(v.abs());
        }
    }
    let (amax, bmax) = (1.0f64, 1.0f64); // uniform(-1, 1) inputs, as in `run_case`
    let gscale = (k as f64).sqrt() * amax * bmax;
    // h = silu(g) u is a product of two bf16-rounded sums, so its absolute error follows
    // the larger of g's and u's, times |silu'(g)| <~ 1.1 and |u|; the largest |h| is the
    // natural yardstick (floored by the GEMM scale so a tiny-m case cannot make it vanish).
    let hscale = hmax.max(0.1 * gscale);

    let (da, db, dgu, dh) = (dev.upload(&ha)?, dev.upload(&hb)?, dev.upload(&hgu)?, dev.upload(&hh)?);
    dev.set_gemm_bf16(true);
    let a = Gm::new(da.ptr, k, true);
    let b = Gm::new(db.ptr, k, true);
    let applied = dev.gemm_swiglu(m, n, k, a, b, Gm::new(dgu.ptr, n, true), dh.ptr, ldh)?;
    if !applied {
        return Err("gemm_swiglu returned Ok(false) in bf16 mode with aligned operands".into());
    }
    let (got_gu, got_h) = (dgu.read()?, dh.read()?);
    Ok((max_err(&got_gu, &gu_ref, gscale), max_err(&got_h, &h_ref, hscale)))
}

/// `Dev::gemm_dswiglu` (bf16): dgu = (d gate, d up) + beta dgu from dF = A B (not stored)
/// and the (gate, up) pairs in gu.  `ld` is the row stride of both dgu and gu.
fn run_dswiglu(dev: &'static Dev, m: usize, f: usize, k: usize, ld: usize, beta: f32, seed: u64) -> Result<f64, String> {
    let mut rng = Rng::new(seed);
    let ha = rng.vec(m * k, 1.0);
    let hb = rng.vec(k * f, 1.0); // B(k, n) = b[k * f + n]: n contiguous
    let hgu = rng.vec(m * ld, 3.0);
    let hd = rng.vec(m * ld, 1.0);
    let mut want: Vec<f64> = hd.iter().map(|&v| v as f64).collect();
    let mut dmax = 0f64;
    for i in 0..m {
        for j in 0..f {
            let df: f64 = (0..k).map(|l| ha[i * k + l] as f64 * hb[l * f + j] as f64).sum();
            let (g, u) = (hgu[i * ld + 2 * j] as f64, hgu[i * ld + 2 * j + 1] as f64);
            let s = 1.0 / (1.0 + (-g).exp());
            let dg = df * u * s * (1.0 + g * (1.0 - s));
            let du = df * g * s;
            let o = i * ld + 2 * j;
            want[o] = dg + beta as f64 * hd[o] as f64;
            want[o + 1] = du + beta as f64 * hd[o + 1] as f64;
        }
    }
    for w in &want {
        dmax = dmax.max(w.abs());
    }
    // padding columns (>= 2F) are in `want` as their initial values: they must stay untouched.
    // Scale: the largest |d| (the outputs are dF times factors of order |gate| <= 3 or |up|).
    let scale = dmax.max(1e-3);

    let (da, db, dgu, dd) = (dev.upload(&ha)?, dev.upload(&hb)?, dev.upload(&hgu)?, dev.upload(&hd)?);
    dev.set_gemm_bf16(true);
    let a = Gm::new(da.ptr, k, true);
    let b = Gm::new(db.ptr, f, false);
    let applied = dev.gemm_dswiglu(m, f, k, a, b, Gm::new(dd.ptr, ld, true), dgu.ptr, ld, beta)?;
    if !applied {
        return Err("gemm_dswiglu returned Ok(false) in bf16 mode with aligned operands".into());
    }
    Ok(max_err(&dd.read()?, &want, scale))
}

/// `Dev::gemm_swiglu` with a padded gu row stride (`ldgu` >= 2F) and a gu pointer advanced by
/// `gu_pad` floats into a larger buffer.  Everything outside the written gu / h entries must
/// stay untouched.  Returns (gu err, h err).
fn run_swiglu_strided(dev: &'static Dev, m: usize, f: usize, k: usize, ldgu: usize, gu_pad: usize, seed: u64) -> Result<(f64, f64), String> {
    let n = 2 * f;
    let mut rng = Rng::new(seed);
    let ha = rng.vec(m * k, 1.0);
    let hb = rng.vec(n * k, 1.0);
    let hgu = rng.vec(gu_pad + m * ldgu, 1.0);
    let hh = rng.vec(m * f, 1.0);
    let mut gu_ref: Vec<f64> = hgu.iter().map(|&v| v as f64).collect();
    let mut h_ref: Vec<f64> = hh.iter().map(|&v| v as f64).collect();
    let mut hmax = 0f64;
    for i in 0..m {
        let mut row = vec![0f64; n];
        for (j, r) in row.iter_mut().enumerate() {
            *r = (0..k).map(|l| ha[i * k + l] as f64 * hb[j * k + l] as f64).sum();
            gu_ref[gu_pad + i * ldgu + j] = *r;
        }
        for j in 0..f {
            let v = silu64(row[2 * j]) * row[2 * j + 1];
            h_ref[i * f + j] = v;
            hmax = hmax.max(v.abs());
        }
    }
    let gscale = (k as f64).sqrt();
    let hscale = hmax.max(0.1 * gscale);
    let (da, db, dgu, dh) = (dev.upload(&ha)?, dev.upload(&hb)?, dev.upload(&hgu)?, dev.upload(&hh)?);
    dev.set_gemm_bf16(true);
    let applied = dev.gemm_swiglu(m, n, k, Gm::new(da.ptr, k, true), Gm::new(db.ptr, k, true), Gm::new(dgu.ptr + 4 * gu_pad as u64, ldgu, true), dh.ptr, f)?;
    if !applied {
        return Err(format!("gemm_swiglu returned Ok(false) (ldgu {ldgu}, gu_pad {gu_pad})"));
    }
    Ok((max_err(&dgu.read()?, &gu_ref, gscale), max_err(&dh.read()?, &h_ref, hscale)))
}

/// `Dev::gemm_dswiglu` with separate row strides for dgu (`ld_d`) and gu (`ld_g`), a beta, and
/// optional NaN poisoning: `nan_d` fills the to-be-written dgu entries with NaN (only
/// meaningful with beta = 0: the old values must not be read), `nan_gpad` fills the padding
/// columns (>= 2F) of every gu row with NaN.  The padding of dgu must stay untouched.
#[allow(clippy::too_many_arguments)]
fn run_dswiglu_strided(dev: &'static Dev, m: usize, f: usize, k: usize, ld_d: usize, ld_g: usize, beta: f32, nan_d: bool, nan_gpad: bool, seed: u64) -> Result<f64, String> {
    let mut rng = Rng::new(seed);
    let ha = rng.vec(m * k, 1.0);
    let hb = rng.vec(k * f, 1.0);
    let mut hgu = rng.vec(m * ld_g, 3.0);
    let mut hd = rng.vec(m * ld_d, 1.0);
    if nan_gpad {
        for i in 0..m {
            for c in 2 * f..ld_g {
                hgu[i * ld_g + c] = f32::NAN;
            }
        }
    }
    if nan_d {
        for i in 0..m {
            for c in 0..2 * f {
                hd[i * ld_d + c] = f32::NAN;
            }
        }
    }
    let mut want: Vec<f64> = hd.iter().map(|&v| v as f64).collect();
    for i in 0..m {
        for j in 0..f {
            let df: f64 = (0..k).map(|l| ha[i * k + l] as f64 * hb[l * f + j] as f64).sum();
            let (g, u) = (hgu[i * ld_g + 2 * j] as f64, hgu[i * ld_g + 2 * j + 1] as f64);
            let s = 1.0 / (1.0 + (-g).exp());
            let o = i * ld_d + 2 * j;
            // beta = 0 must not read the old values (they may be NaN)
            let (old_g, old_u) = if beta == 0.0 { (0.0, 0.0) } else { (hd[o] as f64, hd[o + 1] as f64) };
            want[o] = df * u * s * (1.0 + g * (1.0 - s)) + beta as f64 * old_g;
            want[o + 1] = df * g * s + beta as f64 * old_u;
        }
    }
    let scale = want.iter().fold(0f64, |a, &w| a.max(w.abs())).max(1e-3);
    let (da, db, dgu, dd) = (dev.upload(&ha)?, dev.upload(&hb)?, dev.upload(&hgu)?, dev.upload(&hd)?);
    dev.set_gemm_bf16(true);
    let applied = dev.gemm_dswiglu(m, f, k, Gm::new(da.ptr, k, true), Gm::new(db.ptr, f, false), Gm::new(dd.ptr, ld_d, true), dgu.ptr, ld_g, beta)?;
    if !applied {
        return Err(format!("gemm_dswiglu returned Ok(false) (ld_d {ld_d}, ld_g {ld_g})"));
    }
    Ok(max_err(&dd.read()?, &want, scale))
}

/// Both fused entry points must return Ok(false) and leave every output byte alone in TF32
/// mode and when the alignment requirements fail.
fn check_fused_declines(dev: &'static Dev) -> Result<Vec<String>, String> {
    let (m, f, k) = (40usize, 32usize, 24usize);
    let n = 2 * f;
    let mut rng = Rng::new(77);
    let ha = rng.vec(m * k, 1.0);
    let hbk = rng.vec(n * k, 1.0); // swiglu B, k-contiguous
    let hbn = rng.vec(k * f, 1.0); // dswiglu B, n-contiguous
    let hgu = rng.vec(m * n + 8, 1.0);
    let hh = rng.vec(m * f + 8, 1.0);
    let (da, dbk, dbn) = (dev.upload(&ha)?, dev.upload(&hbk)?, dev.upload(&hbn)?);
    let (dgu, dh) = (dev.upload(&hgu)?, dev.upload(&hh)?);
    let mut bad = Vec::new();
    let a = Gm::new(da.ptr, k, true);
    let bk = Gm::new(dbk.ptr, k, true);
    let bn = Gm::new(dbn.ptr, f, false);
    let same = |what: &str, bad: &mut Vec<String>, applied: bool| -> Result<(), String> {
        if applied {
            bad.push(format!("{what}: returned Ok(true), expected Ok(false)"));
        }
        if dgu.read()? != hgu || dh.read()? != hh {
            bad.push(format!("{what}: an output buffer was modified"));
        }
        Ok(())
    };
    // TF32 mode (skipped when the environment pins bf16)
    dev.set_gemm_bf16(false);
    if !dev.gemm_is_bf16() {
        let r = dev.gemm_swiglu(m, n, k, a, bk, Gm::new(dgu.ptr, n, true), dh.ptr, f)?;
        same("swiglu tf32", &mut bad, r)?;
        let r = dev.gemm_dswiglu(m, f, k, a, bn, Gm::new(dh.ptr, 2 * f, true), dgu.ptr, n, 0.0)?;
        same("dswiglu tf32", &mut bad, r)?;
    } else {
        eprintln!("note: FPT_GEMM pins bf16; skipping the TF32 decline checks");
    }
    dev.set_gemm_bf16(true);
    if dev.gemm_is_bf16() {
        // swiglu: odd n, gu pointer +4 B (not 8-byte aligned), odd gu row stride
        let r = dev.gemm_swiglu(m, n - 1, k, a, bk, Gm::new(dgu.ptr, n, true), dh.ptr, f)?;
        same("swiglu odd n", &mut bad, r)?;
        let r = dev.gemm_swiglu(m, n, k, a, bk, Gm::new(dgu.ptr + 4, n, true), dh.ptr, f)?;
        same("swiglu gu ptr+4B", &mut bad, r)?;
        let r = dev.gemm_swiglu(m, n - 2, k, a, bk, Gm::new(dgu.ptr, n - 1, true), dh.ptr, f)?;
        same("swiglu odd ld", &mut bad, r)?;
        // dswiglu: dgu / gu pointer +4 B, ld not a multiple of 4 (dgu rows 2F = 64 floats)
        let r = dev.gemm_dswiglu(m, f, k, a, bn, Gm::new(dh.ptr + 4, 2 * f, true), dgu.ptr, n, 0.0)?;
        same("dswiglu dgu ptr+4B", &mut bad, r)?;
        let r = dev.gemm_dswiglu(m, f, k, a, bn, Gm::new(dh.ptr, 2 * f, true), dgu.ptr + 4, n, 0.0)?;
        same("dswiglu gu ptr+4B", &mut bad, r)?;
        let r = dev.gemm_dswiglu(m, f, k, a, bn, Gm::new(dh.ptr, 2 * f + 2, true), dgu.ptr, n, 1.0)?;
        same("dswiglu dgu ld%4!=0", &mut bad, r)?;
        let r = dev.gemm_dswiglu(m, f, k, a, bn, Gm::new(dh.ptr, 2 * f, true), dgu.ptr, n + 2, 1.0)?;
        same("dswiglu gu ld%4!=0", &mut bad, r)?;
    }
    Ok(bad)
}

#[test]
fn train_gemm_matches_f64_reference() {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping train GEMM test: {e}");
        return;
    }
    let dev = Dev::new().expect("Dev::new");
    let sms = dev.gpu.sms.max(1) as usize;
    let target = 2 * sms;

    let mut cases: Vec<Case> = Vec::new();
    let layouts = [(true, true), (true, false), (false, true), (false, false)];
    let lname = |a: bool, b: bool| format!("A{}B{}", if a { "k" } else { "m" }, if b { "k" } else { "n" });
    // tile multiples and ragged shapes, all layouts
    for &(m, n, k) in &[(128, 128, 32), (256, 384, 512), (37, 53, 70), (1, 129, 33), (130, 1, 65), (200, 300, 5)] {
        for &(a, b) in &layouts {
            cases.push(Case::new(&format!("{m}x{n}x{k} {}", lname(a, b)), m, n, k, a, b));
        }
    }
    cases.push(Case::new("4096x512x512 Ak,Bk", 4096, 512, 512, true, true));
    // split-K candidates (see `Dev::split_k`); some may not split on a big GPU
    for &(m, n, k) in &[(256, 512, 4096), (512, 512, 4096), (100, 70, 3000)] {
        for &(a, b) in &layouts {
            cases.push(Case::new(&format!("{m}x{n}x{k} {} splitK", lname(a, b)), m, n, k, a, b));
        }
    }
    cases.push(Case::new("256x512x4096 Ak,Bk splitK a=.5", 256, 512, 4096, true, true).ab(0.5, 0.0));
    cases.push(Case::new("256x512x4096 Am,Bn splitK b=1", 256, 512, 4096, false, false).ab(1.0, 1.0));
    cases.push(Case::new("100x70x3000 Ak,Bn splitK a=.5 b=1", 100, 70, 3000, true, false).ab(0.5, 1.0));
    // alpha / beta
    for &(a, b) in &layouts {
        cases.push(Case::new(&format!("200x300x70 {} a=.5 b=0", lname(a, b)), 200, 300, 70, a, b).ab(0.5, 0.0));
        cases.push(Case::new(&format!("200x300x70 {} a=1 b=1", lname(a, b)), 200, 300, 70, a, b).ab(1.0, 1.0));
    }
    cases.push(Case::new("130x77x64 Ak,Bk a=-2 b=.25", 130, 77, 64, true, true).ab(-2.0, 0.25));
    // unaligned leading dimensions (scalar-load fallback)
    for &(a, b) in &layouts {
        let mut c = Case::new(&format!("129x131x70 {} ld+1", lname(a, b)), 129, 131, 70, a, b);
        c.lda += 1;
        c.ldb += 1;
        c.ldc += 3;
        cases.push(c.clone());
        let mut c2 = c;
        c2.name = format!("129x131x70 {} ld+2 b=1", lname(a, b));
        c2.lda += 1;
        c2.ldb += 1;
        c2.beta = 1.0;
        cases.push(c2);
    }
    // new coverage: Am with float4 loads and a ragged row tail (ld % 4 == 0, m % 4 != 0)
    for &bkc in &[true, false] {
        let mut c = Case::new(&format!("131x130x70 Am,B{} vec ragged m", if bkc { "k" } else { "n" }), 131, 130, 70, false, bkc);
        c.lda = 132;
        c.ldb = if bkc { 72 } else { 132 };
        c.ldc = 132;
        cases.push(c);
    }
    // vec = false forced by a misaligned base pointer (ptr % 16 != 0, ld % 4 == 0)
    {
        let mut c = Case::new("130x132x64 Ak,Bk A ptr+4B", 130, 132, 64, true, true);
        c.a_pad = 1;
        cases.push(c);
        let mut c = Case::new("130x132x64 Ak,Bk B ptr+4B", 130, 132, 64, true, true);
        c.b_pad = 1;
        cases.push(c);
        let mut c = Case::new("131x132x64 Am,Bn A+B ptr+4B", 131, 132, 64, false, false);
        c.lda = 132;
        c.a_pad = 1;
        c.b_pad = 1;
        cases.push(c);
    }
    // vec = false forced by a batch stride that is not a multiple of 4
    {
        let (m, n, k, z) = (64usize, 64usize, 32usize, 3usize);
        let mut c = Case::new("batched Ak,Bk odd si", m, n, k, true, true);
        c.batch = Batch { outer: 1, inner: z };
        c.a_off = (0, m * k + 1, 1);
        c.b_off = (0, n * k + 2, 1);
        c.c_off = (0, m * n);
        cases.push(c);
        let mut c = Case::new("batched Ak,Bk odd so", m, n, k, true, true);
        c.batch = Batch { outer: 2, inner: 2 };
        c.a_off = (2 * m * k + 1, m * k, 1);
        c.b_off = (2 * n * k + 3, n * k, 1);
        c.c_off = (2 * m * n, m * n);
        cases.push(c);
    }
    // split-K with k % 4 != 0 while float4 loads stay enabled (padded ld, or m / n contiguous)
    for &(a, b) in &[(true, true), (true, false), (false, true), (false, false)] {
        let mut c = Case::new(&format!("256x512x4097 {} splitK k%4!=0 vec", lname(a, b)), 256, 512, 4097, a, b).split();
        if a {
            c.lda = 4100;
        }
        if b {
            c.ldb = 4100;
        }
        cases.push(c);
    }
    // split-K with beta != 0 and a padded C (ldc != n)
    for &ldc in &[516usize, 515] {
        let mut c = Case::new(&format!("256x512x4096 Ak,Bk splitK a=.5 b=.75 ldc={ldc}"), 256, 512, 4096, true, true).ab(0.5, 0.75).split();
        c.ldc = ldc;
        cases.push(c);
    }
    let mut c = Case::new("100x70x3000 Am,Bn splitK b=1 ldc=n+5", 100, 70, 3000, false, false).ab(1.0, 1.0).split();
    c.ldc = 75;
    cases.push(c);
    // batched: Am,Bk layouts; A-side div > 1
    {
        let (m, n, k) = (48usize, 40usize, 16usize);
        let mut c = Case::new("batched Am,Bk", m, n, k, false, true);
        c.batch = Batch { outer: 2, inner: 3 };
        c.a_off = (3 * k * m, k * m, 1);
        c.b_off = (3 * n * k, n * k, 1);
        c.c_off = (3 * m * n, m * n);
        cases.push(c);
        for &(a, b) in &[(true, true), (false, false)] {
            let mut c = Case::new(&format!("batched {} A div=2", lname(a, b)), m, n, k, a, b);
            c.batch = Batch { outer: 2, inner: 4 };
            c.a_off = (2 * m * k, m * k, 2);
            c.b_off = (4 * n * k, n * k, 1);
            c.c_off = (4 * m * n, m * n);
            cases.push(c);
        }
    }
    // attention-like batched cases mirroring Tape::attn: b = 2, h = 4, hkv = 2 (g = 2), hd = 16;
    // s = 48 (one tile) and s = 200 (2 x 2 tiles of 128 per batch item, ragged tails)
    for &s in &[48usize, 200] {
        let (b, h, hkv, hd) = (2usize, 4usize, 2usize, 16usize);
        let g = h / hkv;
        let bt = Batch { outer: b, inner: h };
        // S = Q K^T: A = q (s x hd, ld h*hd), B = k (div g)
        let mut c = Case::new(&format!("attn s={s} S=QK^T"), s, s, hd, true, true);
        c.lda = h * hd;
        c.ldb = hkv * hd;
        c.ldc = s;
        c.batch = bt;
        c.a_off = (s * h * hd, hd, 1);
        c.b_off = (s * hkv * hd, hd, g);
        c.c_off = (h * s * s, s * s);
        c.alpha = 0.25;
        cases.push(c);
        // O = P V: A = p (k contiguous), B = v with k = s rows, ld hkv*hd (n contiguous)
        let mut c = Case::new(&format!("attn s={s} O=PV"), s, hd, s, true, false);
        c.lda = s;
        c.ldb = hkv * hd;
        c.ldc = h * hd;
        c.batch = bt;
        c.a_off = (h * s * s, s * s, 1);
        c.b_off = (s * hkv * hd, hd, g);
        c.c_off = (s * h * hd, hd);
        cases.push(c);
        // dV-like: A = P^T (m = s kv rows, k = s queries), B = dO (k rows, n = hd contiguous)
        let mut c = Case::new(&format!("attn s={s} dV=P^T dO"), s, hd, s, false, false);
        c.lda = s;
        c.ldb = h * hd;
        c.ldc = h * hd;
        c.batch = bt;
        c.a_off = (h * s * s, s * s, 1);
        c.b_off = (s * h * hd, hd, 1);
        c.c_off = (s * h * hd, hd);
        cases.push(c);
        // dP-like: A = dO (k contiguous), B = V with div g, k contiguous
        let mut c = Case::new(&format!("attn s={s} dP=dO V^T"), s, s, hd, true, true);
        c.lda = h * hd;
        c.ldb = hkv * hd;
        c.ldc = s;
        c.batch = bt;
        c.a_off = (s * h * hd, hd, 1);
        c.b_off = (s * hkv * hd, hd, g);
        c.c_off = (h * s * s, s * s);
        c.beta = 1.0;
        cases.push(c);
        // dS^T-like, A m-contiguous with B k-contiguous over several tiles
        let mut c = Case::new(&format!("attn s={s} Am,Bk"), s, hd, s, false, true);
        c.lda = s;
        c.ldb = hkv * hd;
        c.ldc = h * hd;
        c.batch = bt;
        c.a_off = (h * s * s, s * s, 1);
        c.b_off = (s * hkv * hd, hd, g);
        c.c_off = (s * h * hd, hd);
        cases.push(c);
    }

    let precisions = [(true, "bf16", 1.5e-2f64), (false, "tf32", 2e-3f64)];
    let mut fails = Vec::new();
    let mut runs = 0usize;
    let mut skipped_prec = 0usize;
    for (ci, c) in cases.iter().enumerate() {
        let z = c.batch.outer * c.batch.inner;
        // the split-K decision `Dev::hgemm` makes (bf16 only; TF32 never splits)
        let split = Dev::split_k(c.m, c.n, c.k, z, target).0;
        if c.want_split {
            assert!(
                split > 1,
                "case '{}' is meant to cover split-K but Dev::split_k gives split = 1 \
                 (sms = {sms}); the rule changed or the shape no longer splits",
                c.name
            );
        }
        for &(bf16, pname, tol) in &precisions {
            dev.set_gemm_bf16(bf16);
            if dev.gemm_is_bf16() != bf16 {
                eprintln!("note: FPT_GEMM/FPT_GEMM_EXACT pins the precision; skipping {pname}");
                skipped_prec += 1;
                continue;
            }
            let err = run_case(dev, c, bf16, 1000 + ci as u64).expect("gemm");
            let ok = err <= tol;
            println!(
                "{:<40} m{:<5} n{:<4} k{:<5} z{} ld({},{},{}) a={} b={} splitK={} {pname}: err {:.3e} (tol {:.1e}) {}",
                c.name, c.m, c.n, c.k, z, c.lda, c.ldb, c.ldc, c.alpha, c.beta, split, err, tol,
                if ok { "ok" } else { "FAIL" }
            );
            runs += 1;
            if !ok {
                fails.push(format!("{} [{pname}] err {err:.3e}", c.name));
            }
        }
    }
    // fused SwiGLU epilogues (bf16 only; skipped when the environment pins TF32)
    dev.set_gemm_bf16(true);
    if dev.gemm_is_bf16() {
        let tol = 1.5e-2f64;
        let mut chk = |name: String, errs: &[(&str, f64)]| {
            for &(what, e) in errs {
                let ok = e <= tol;
                println!("{name:<40} {what}: err {e:.3e} (tol {tol:.1e}) {}", if ok { "ok" } else { "FAIL" });
                if !ok {
                    fails.push(format!("{name} {what} err {e:.3e}"));
                }
            }
        };
        for (i, &(m, f, k, ldh)) in [(4096usize, 1536usize, 512usize, 1536usize), (37, 53, 70, 53), (130, 64, 33, 64), (1, 8, 16, 8), (130, 64, 33, 67)].iter().enumerate() {
            let (eg, eh) = run_swiglu(dev, m, f, k, ldh, 5000 + i as u64).expect("gemm_swiglu");
            chk(format!("swiglu m{m} F{f} k{k} ldh{ldh}"), &[("gu", eg), ("h", eh)]);
        }
        for (i, &(m, f, k)) in [(4096usize, 1536usize, 512usize), (37, 53, 70), (130, 64, 33)].iter().enumerate() {
            let ld = (2 * f).div_ceil(4) * 4; // rows must be 16-byte aligned (F = 53: 106 -> 108)
            for beta in [0.0f32, 1.0] {
                let e = run_dswiglu(dev, m, f, k, ld, beta, 6000 + i as u64).expect("gemm_dswiglu");
                chk(format!("dswiglu m{m} F{f} k{k} ld{ld} beta={beta}"), &[("dgu", e)]);
            }
        }
        // padded gu rows; gu pointer 8-byte but not 16-byte aligned (offset by 2 floats)
        for (i, &(m, f, k, ldgu, pad)) in [(130usize, 64usize, 33usize, 134usize, 0usize), (37, 53, 70, 112, 0), (130, 64, 33, 128, 2), (37, 53, 70, 106, 2), (200, 96, 64, 198, 2)].iter().enumerate() {
            let (eg, eh) = run_swiglu_strided(dev, m, f, k, ldgu, pad, 7000 + i as u64).expect("gemm_swiglu strided");
            chk(format!("swiglu m{m} F{f} k{k} ldgu{ldgu} gu+{pad}f"), &[("gu", eg), ("h", eh)]);
        }
        // dswiglu: (m, f, k, ld_d, ld_g, beta, nan_d, nan_gpad)
        let dcases: [(usize, usize, usize, usize, usize, f32, bool, bool, &str); 6] = [
            (130, 64, 33, 132, 128, 1.0, false, false, "dgu.ld!=ldgu"),
            (130, 64, 33, 128, 136, 0.0, false, false, "dgu.ld!=ldgu beta=0"),
            (130, 64, 33, 128, 128, 0.25, false, false, "beta=.25"),
            (130, 64, 33, 132, 128, 0.0, true, false, "beta=0 dgu NaN"),
            (37, 53, 70, 108, 116, 0.0, true, true, "odd F, gu pad NaN, beta=0 dgu NaN"),
            (37, 53, 70, 108, 112, 1.0, false, true, "odd F, gu pad NaN, beta=1"),
        ];
        for (i, &(m, f, k, ld_d, ld_g, beta, nan_d, nan_gpad, what)) in dcases.iter().enumerate() {
            let e = run_dswiglu_strided(dev, m, f, k, ld_d, ld_g, beta, nan_d, nan_gpad, 8000 + i as u64).expect("gemm_dswiglu strided");
            chk(format!("dswiglu m{m} F{f} k{k} ldd{ld_d} ldg{ld_g} b={beta}"), &[(what, e)]);
        }
    } else {
        eprintln!("note: FPT_GEMM/FPT_GEMM_EXACT pins the precision; skipping the fused SwiGLU cases");
    }
    for b in check_fused_declines(dev).expect("fused decline checks") {
        println!("fused decline FAIL: {b}");
        fails.push(b);
    }
    println!("fused SwiGLU decline checks done");
    // leave the precision as the test found it (default: TF32 unless the environment says otherwise)
    dev.set_gemm_bf16(false);
    println!(
        "ran {runs} case x precision runs: {} cases x {} precision(s) (bf16 tol 1.5e-2, tf32 tol 2e-3), {} split-K cases asserted, {skipped_prec} skipped",
        cases.len(),
        precisions.len(),
        cases.iter().filter(|c| c.want_split).count()
    );
    assert!(fails.is_empty(), "{} GEMM case(s) out of tolerance:\n{}", fails.len(), fails.join("\n"));
}
