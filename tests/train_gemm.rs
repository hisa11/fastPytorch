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
    /// the case is meant to exercise split-K: assert the replicated rule splits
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
                "case '{}' is meant to cover split-K but the replicated Dev::hgemm rule gives split = 1 \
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
    println!(
        "ran {runs} case x precision runs: {} cases x {} precision(s) (bf16 tol 1.5e-2, tf32 tol 2e-3), {} split-K cases asserted, {skipped_prec} skipped",
        cases.len(),
        precisions.len(),
        cases.iter().filter(|c| c.want_split).count()
    );
    assert!(fails.is_empty(), "{} GEMM case(s) out of tolerance:\n{}", fails.len(), fails.join("\n"));
}
