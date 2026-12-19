//! Device side of the training framework: the compiled kernel module, one stream,
//! a caching allocator (training steps repeat the same shapes, so freed blocks are
//! reused by size without device synchronisation) and typed kernel launches.

use crate::gpu::cuda::{self, CUdeviceptr, Gpu, Handle, ck};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CString, c_void};

pub struct Dev {
    pub gpu: &'static Gpu,
    module: Handle,
    pub stream: Handle,
    funcs: RefCell<HashMap<&'static str, Handle>>,
    pool: RefCell<HashMap<usize, Vec<CUdeviceptr>>>,
    /// bytes held by live buffers, their peak, and all device bytes allocated
    pub live: Cell<usize>,
    pub peak: Cell<usize>,
    pub reserved: Cell<usize>,
    /// FPT_PROFILE: per-key (launch count, total GPU seconds); None when profiling is off
    prof: Option<RefCell<HashMap<String, (u64, f64)>>>,
    /// FPT_PROFILE: block size of each kernel launched (for the occupancy column)
    prof_blocks: RefCell<HashMap<&'static str, u32>>,
    /// fp32-operand GEMMs on the bf16 tensor cores (`k_hgemm_*`) instead of TF32; see
    /// `set_gemm_bf16`
    gemm_bf16: Cell<bool>,
}

/// A kernel argument.
#[derive(Clone, Copy)]
pub enum A {
    P(CUdeviceptr),
    I(i32),
    F(f32),
    L(i64),
}

/// An fp32 device buffer from the pool (returned to it on drop).
pub struct Buf {
    pub ptr: CUdeviceptr,
    pub n: usize,
    dev: &'static Dev,
}

/// An i32 device buffer (token ids).
pub struct IBuf {
    pub ptr: CUdeviceptr,
    pub n: usize,
    dev: &'static Dev,
}

impl Dev {
    /// Compile the kernels and create the device context (once per process).
    pub fn new() -> Result<&'static Dev, String> {
        let gpu = cuda::gpu()?;
        gpu.bind()?;
        // FPT_GEMM_EXACT: 3xTF32 GEMMs (about fp32 accuracy, 3x the tensor-core work)
        let exact = std::env::var_os("FPT_GEMM_EXACT").is_some();
        // flash::SRC and norm::SRC are appended so their kernels share the typedefs and
        // helpers of kernels::SRC
        let src = format!("{}\n{}\n{}", super::kernels::SRC, super::flash::SRC, super::norm::SRC);
        let cubin = gpu.compile(&src, &["-std=c++17", if exact { "-DGEMM3X=1" } else { "-DGEMM3X=0" }])?;
        let cu = &gpu.cu;
        let mut module = std::ptr::null_mut();
        ck(cu, unsafe { (cu.cuModuleLoadData)(&mut module, cubin.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        let mut stream = std::ptr::null_mut();
        ck(cu, unsafe { (cu.cuStreamCreate)(&mut stream, cuda::CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        Ok(Box::leak(Box::new(Dev {
            gpu,
            module,
            stream,
            funcs: RefCell::new(HashMap::new()),
            pool: RefCell::new(HashMap::new()),
            live: Cell::new(0),
            peak: Cell::new(0),
            reserved: Cell::new(0),
            prof: std::env::var_os("FPT_PROFILE").map(|_| RefCell::new(HashMap::new())),
            prof_blocks: RefCell::new(HashMap::new()),
            gemm_bf16: Cell::new(std::env::var("FPT_GEMM").is_ok_and(|v| v == "bf16") && !exact),
        })))
    }

    /// Use the bf16 tensor-core GEMM for fp32 operands (`want`), unless the environment
    /// pins the precision: FPT_GEMM=tf32|bf16, or FPT_GEMM_EXACT (3xTF32).  Frozen Q4_0
    /// and codebook B operands always take the TF32 kernels.
    pub fn set_gemm_bf16(&self, want: bool) {
        let exact = std::env::var_os("FPT_GEMM_EXACT").is_some();
        let pinned = match std::env::var("FPT_GEMM").ok().as_deref() {
            None | Some("") => None,
            Some("bf16") => Some(true),
            Some("tf32") => Some(false),
            Some(v) => {
                eprintln!("warning: FPT_GEMM={v} ignored (bf16 or tf32)");
                None
            }
        };
        self.gemm_bf16.set(!exact && pinned.unwrap_or(want));
    }

    pub fn gemm_is_bf16(&self) -> bool {
        self.gemm_bf16.get()
    }

    fn raw_alloc(&'static self, bytes: usize) -> Result<CUdeviceptr, String> {
        if let Some(p) = self.pool.borrow_mut().get_mut(&bytes).and_then(|v| v.pop()) {
            return Ok(p);
        }
        let cu = &self.gpu.cu;
        let mut p = 0;
        let mut r = unsafe { (cu.cuMemAlloc_v2)(&mut p, bytes.max(4)) };
        if r != 0 {
            // out of memory: give the cached blocks back and retry
            self.sync()?;
            for (_, v) in self.pool.borrow_mut().drain() {
                for q in v {
                    unsafe { (cu.cuMemFree_v2)(q) };
                }
            }
            self.reserved.set(self.live.get());
            r = unsafe { (cu.cuMemAlloc_v2)(&mut p, bytes.max(4)) };
        }
        ck(cu, r, &format!("cuMemAlloc {bytes} B (live {} MB)", self.live.get() >> 20))?;
        self.reserved.set(self.reserved.get() + bytes);
        Ok(p)
    }

    fn account(&self, bytes: isize) {
        let l = (self.live.get() as isize + bytes) as usize;
        self.live.set(l);
        if l > self.peak.get() {
            self.peak.set(l);
        }
    }

    /// Uninitialised fp32 buffer of n elements.
    pub fn alloc(&'static self, n: usize) -> Result<Buf, String> {
        let ptr = self.raw_alloc(n * 4)?;
        self.account((n * 4) as isize);
        Ok(Buf { ptr, n, dev: self })
    }

    pub fn zeros(&'static self, n: usize) -> Result<Buf, String> {
        let b = self.alloc(n)?;
        self.fill(&b, 0.0)?;
        Ok(b)
    }

    pub fn upload(&'static self, x: &[f32]) -> Result<Buf, String> {
        let b = self.alloc(x.len())?;
        b.write(x)?;
        Ok(b)
    }

    pub fn upload_i32(&'static self, x: &[i32]) -> Result<IBuf, String> {
        let ptr = self.raw_alloc(x.len() * 4)?;
        self.account((x.len() * 4) as isize);
        let b = IBuf { ptr, n: x.len(), dev: self };
        self.htod(ptr, x.as_ptr() as *const c_void, x.len() * 4)?;
        Ok(b)
    }

    /// Host to device copy in stream order, complete on return.  (A synchronous
    /// cuMemcpyHtoD from pageable memory may return before its DMA lands, and
    /// kernels on this non-blocking stream would not wait for it.)
    fn htod(&self, dst: CUdeviceptr, src: *const c_void, bytes: usize) -> Result<(), String> {
        let cu = &self.gpu.cu;
        ck(cu, unsafe { (cu.cuMemcpyHtoDAsync_v2)(dst, src, bytes, self.stream) }, "HtoD")?;
        self.sync()
    }

    pub fn sync(&self) -> Result<(), String> {
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    fn func(&self, name: &'static str) -> Result<Handle, String> {
        if let Some(f) = self.funcs.borrow().get(name) {
            return Ok(*f);
        }
        let mut f = std::ptr::null_mut();
        let c = CString::new(name).unwrap();
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuModuleGetFunction)(&mut f, self.module, c.as_ptr()) }, name)?;
        self.funcs.borrow_mut().insert(name, f);
        Ok(f)
    }

    pub fn launch(&self, name: &'static str, grid: (u32, u32, u32), block: u32, args: &[A]) -> Result<(), String> {
        self.launch_l(name, grid, block, args, None::<fn() -> String>)
    }

    /// FPT_PROFILE=1 times every launch (GPU time, via a stream sync before and after) and
    /// `profile_report` prints the per-kernel table.  This serialises the launches, so the
    /// tok/s printed while profiling is not representative.
    /// `label` builds the profile key (default: the kernel name); it only runs when profiling.
    pub fn launch_l<F: FnOnce() -> String>(&self, name: &'static str, grid: (u32, u32, u32), block: u32, args: &[A], label: Option<F>) -> Result<(), String> {
        let Some(prof) = &self.prof else {
            return self.launch_raw(name, grid, block, args);
        };
        self.sync()?;
        let t = std::time::Instant::now();
        self.launch_raw(name, grid, block, args)?;
        self.sync()?;
        let dt = t.elapsed().as_secs_f64();
        self.prof_blocks.borrow_mut().insert(name, block);
        let key = match label {
            Some(l) => l(),
            None => name.to_string(),
        };
        let mut p = prof.borrow_mut();
        let e = p.entry(key).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += dt;
        Ok(())
    }

    /// Print the FPT_PROFILE table to stderr (nothing when profiling is off).
    pub fn profile_report(&self) {
        let Some(prof) = &self.prof else { return };
        let p = prof.borrow();
        let mut rows: Vec<(&String, u64, f64)> = p.iter().map(|(k, v)| (k, v.0, v.1)).collect();
        rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        let total: f64 = rows.iter().map(|r| r.2).sum();
        let count: u64 = rows.iter().map(|r| r.1).sum();
        eprintln!("{:>10} {:>6} {:>8} {:>10}  key", "total ms", "%", "count", "avg us");
        for (k, n, t) in &rows {
            eprintln!("{:>10.2} {:>5.1}% {:>8} {:>10.1}  {}", t * 1e3, 100.0 * t / total.max(1e-12), n, t * 1e6 / *n as f64, k);
        }
        eprintln!("total {:.2} ms over {} launches", total * 1e3, count);
        // registers, local memory (register spills) and resident blocks per SM of each kernel
        let cu = &self.gpu.cu;
        let mut names: Vec<(&'static str, u32)> = self.prof_blocks.borrow().iter().map(|(k, v)| (*k, *v)).collect();
        names.sort();
        for (name, block) in names {
            let Ok(f) = self.func(name) else { continue };
            let (mut regs, mut local, mut occ) = (0, 0, 0);
            unsafe {
                (cu.cuFuncGetAttribute)(&mut regs, cuda::CU_FUNC_ATTRIBUTE_NUM_REGS, f);
                (cu.cuFuncGetAttribute)(&mut local, cuda::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
                if (cu.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut occ, f, block as i32, 0) != 0 {
                    occ = -1;
                }
            }
            eprintln!("  {name}: {regs} regs/thread, {local} B local (spills), {block} threads, {occ} blocks/SM");
        }
    }

    fn launch_raw(&self, name: &'static str, grid: (u32, u32, u32), block: u32, args: &[A]) -> Result<(), String> {
        let f = self.func(name)?;
        let mut vals: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                A::P(p) => p,
                A::I(i) => i as u32 as u64,
                A::F(x) => x.to_bits() as u64,
                A::L(l) => l as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let cu = &self.gpu.cu;
        ck(
            cu,
            unsafe {
                (cu.cuLaunchKernel)(f, grid.0, grid.1, grid.2, block, 1, 1, 0, self.stream, ptrs.as_mut_ptr(), std::ptr::null_mut())
            },
            name,
        )
    }

    /// Grid of at most 4096 blocks of 256 threads for a grid-stride loop over n.
    pub fn grid1(n: usize) -> (u32, u32, u32) {
        (n.div_ceil(256).clamp(1, 4096) as u32, 1, 1)
    }

    pub fn fill(&self, b: &Buf, v: f32) -> Result<(), String> {
        self.launch("k_fill", Self::grid1(b.n), 256, &[A::P(b.ptr), A::L(b.n as i64), A::F(v)])
    }

    /// y (+)= s x
    pub fn axpy(&self, x: &Buf, y: &Buf, s: f32, acc: bool) -> Result<(), String> {
        assert_eq!(x.n, y.n);
        self.launch("k_axpy", Self::grid1(x.n), 256, &[A::P(x.ptr), A::P(y.ptr), A::L(x.n as i64), A::F(s), A::I(acc as i32)])
    }

    /// Bytes on the device (e.g. a frozen Q4_0 matrix), in a buffer of whole floats.
    pub fn upload_bytes(&'static self, x: &[u8]) -> Result<Buf, String> {
        let b = self.alloc(x.len().div_ceil(4))?;
        self.htod(b.ptr, x.as_ptr() as *const c_void, x.len())?;
        Ok(b)
    }

    /// Batched GEMM C = alpha op(A) op(B) + beta C (see `Gm`).
    pub fn gemm(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, c: Gm, alpha: f32, beta: f32, batch: Batch) -> Result<(), String> {
        self.gemm_x(m, n, k, a, b, c, alpha, beta, batch, 0)
    }

    /// `gemm` with B a GGUF Q4_0 matrix W (b.ld = its columns): B(k, n) = W[n][k]
    /// when b.kc, else W[k][n].  A must be k-contiguous.
    pub fn gemm_q4(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, c: Gm, alpha: f32, beta: f32) -> Result<(), String> {
        assert!(a.kc, "gemm_q4: A must be k-contiguous");
        self.gemm_x(m, n, k, a, b, c, alpha, beta, Batch::ONE, 1)
    }

    /// `gemm` with B a codebook matrix W[r][c] = scales[r][c / gs] cb[codes[r][c]]
    /// (`ld` columns): B(k, n) = W[n][k] when `kc`, else W[k][n].
    pub fn gemm_w(&'static self, m: usize, n: usize, k: usize, a: Gm, codes: u64, ld: usize, kc: bool, scales: u64, cb: u64, gs: usize, c: Gm, alpha: f32, beta: f32) -> Result<(), String> {
        assert!(a.kc, "gemm_w: A must be k-contiguous");
        let b = Gm { ptr: codes, ld, kc, so: scales as i64, si: cb as i64, div: gs };
        self.gemm_x(m, n, k, a, b, c, alpha, beta, Batch::ONE, 2)
    }

    fn gemm_x(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, c: Gm, alpha: f32, beta: f32, batch: Batch, bq: u8) -> Result<(), String> {
        if bq == 0 && self.gemm_bf16.get() {
            return self.hgemm(m, n, k, a, b, c, alpha, beta, batch);
        }
        let name = match (a.kc, b.kc, bq) {
            (true, true, 0) => "k_gemm_kk",
            (true, false, 0) => "k_gemm_kn",
            (false, true, 0) => "k_gemm_mk",
            (false, false, 0) => "k_gemm_mn",
            (_, true, 1) => "k_gemm_kq",
            (_, false, 1) => "k_gemm_kqn",
            (_, true, _) => "k_gemm_kw",
            (_, false, _) => "k_gemm_kwn",
        };
        let z = batch.outer * batch.inner;
        self.launch_l(
            name,
            (n.div_ceil(64) as u32, m.div_ceil(64) as u32, z as u32),
            128,
            &[
                A::P(a.ptr),
                A::P(b.ptr),
                A::P(c.ptr),
                A::I(m as i32),
                A::I(n as i32),
                A::I(k as i32),
                A::I(a.ld as i32),
                A::I(b.ld as i32),
                A::I(c.ld as i32),
                A::L(a.so),
                A::L(a.si),
                A::I(a.div as i32),
                A::L(b.so),
                A::L(b.si),
                A::I(b.div as i32),
                A::L(c.so),
                A::L(c.si),
                A::I(batch.inner as i32),
                A::F(alpha),
                A::F(beta),
            ],
            Some(|| format!("{name} m{m} n{n} k{k} z{z}")),
        )
    }
    /// The bf16 tensor-core GEMM (`k_hgemm_*`, 128 x 128 tiles).  When the output tiles
    /// alone give fewer than two blocks per SM (weight gradients: small output, k = the
    /// tokens), k is split and the partial sums are added by `k_splitk_reduce`.
    fn hgemm(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, c: Gm, alpha: f32, beta: f32, batch: Batch) -> Result<(), String> {
        self.hgemm_e(m, n, k, a, b, c, alpha, beta, batch, Epi::None)
    }

    /// `x W^T` (`a`, `b` k-contiguous; n = 2F columns of (gate, up) pairs, i.e. the
    /// rows of W interleaved) into `gu`, and in the same pass `h[r ldh + j] =
    /// silu(gu[r, 2j]) gu[r, 2j + 1]`.  Ok(false), doing nothing, when the fused kernel
    /// does not apply (TF32 GEMMs, odd n, misaligned gu): the caller runs the GEMM and
    /// `k_swiglu` itself.
    pub fn gemm_swiglu(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, gu: Gm, h: CUdeviceptr, ldh: usize) -> Result<bool, String> {
        if !self.gemm_bf16.get() || !a.kc || !b.kc || n % 2 != 0 || gu.ptr % 8 != 0 || gu.ld % 2 != 0 {
            return Ok(false);
        }
        self.hgemm_e(m, n, k, a, b, gu, 1.0, 0.0, Batch::ONE, Epi::Swiglu(h, ldh))?;
        Ok(true)
    }

    /// The SwiGLU backward fused into the GEMM that makes its input gradient: dF = dY
    /// W_dn (`a` k-contiguous, `b` n-contiguous; n = F features) is not stored; instead
    /// `dgu` (2F columns, (gate, up) pairs) = d(gate, up) + beta dgu, from the pairs in
    /// `gu` (row stride `ldgu`).  Ok(false), doing nothing, when it does not apply (TF32
    /// GEMMs, rows not 16-byte aligned).  `dgu` and `gu` must not overlap (both are
    /// `__restrict__` in the kernel).
    pub fn gemm_dswiglu(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, dgu: Gm, gu: CUdeviceptr, ldgu: usize, beta: f32) -> Result<bool, String> {
        let al16 = |p: CUdeviceptr, ld: usize| p % 16 == 0 && ld % 4 == 0;
        if !self.gemm_bf16.get() || !a.kc || b.kc || !al16(dgu.ptr, dgu.ld) || !al16(gu, ldgu) {
            return Ok(false);
        }
        self.hgemm_e(m, n, k, a, b, dgu, 1.0, beta, Batch::ONE, Epi::DSwiglu(gu, ldgu))?;
        Ok(true)
    }

    fn hgemm_e(&'static self, m: usize, n: usize, k: usize, a: Gm, b: Gm, c: Gm, alpha: f32, beta: f32, batch: Batch, epi: Epi) -> Result<(), String> {
        let name = match (a.kc, b.kc, epi) {
            (true, true, Epi::Swiglu(..)) => "k_hgemm_kk_swiglu",
            (true, false, Epi::DSwiglu(..)) => "k_hgemm_kn_dswiglu",
            (_, _, Epi::Swiglu(..) | Epi::DSwiglu(..)) => return Err("hgemm: fused SwiGLU epilogue in an unsupported layout".into()),
            (true, true, Epi::None) => "k_hgemm_kk",
            (true, false, Epi::None) => "k_hgemm_kn",
            (false, true, Epi::None) => "k_hgemm_mk",
            (false, false, Epi::None) => "k_hgemm_mn",
        };
        let (xp, ldx) = match epi {
            Epi::None => (0, 0),
            Epi::Swiglu(p, ld) | Epi::DSwiglu(p, ld) => (p, ld),
        };
        let z = batch.outer * batch.inner;
        // the fused epilogues work on final sums: no split-K
        let (ks, kc) = if matches!(epi, Epi::None) { Self::split_k(m, n, k, z, 2 * self.gpu.sms.max(1) as usize) } else { (1, k.max(1)) };
        let ws = if ks > 1 { Some(self.alloc(ks * m * n)?) } else { None };
        // float4 loads need 16-byte aligned rows and batch offsets
        let vec = |g: &Gm| g.ptr % 16 == 0 && g.ld % 4 == 0 && g.so % 4 == 0 && g.si % 4 == 0;
        // float2 stores of C need 8-byte aligned rows and batch offsets
        let pair = c.ptr % 8 == 0 && c.ld % 2 == 0 && c.so % 2 == 0 && c.si % 2 == 0;
        let flags = vec(&a) as i32 | (vec(&b) as i32) << 1 | (pair as i32) << 2;
        self.launch_l(
            name,
            (n.div_ceil(128) as u32, m.div_ceil(128) as u32, (z * ks) as u32),
            256,
            &[
                A::P(a.ptr),
                A::P(b.ptr),
                A::P(c.ptr),
                A::I(m as i32),
                A::I(n as i32),
                A::I(k as i32),
                A::I(a.ld as i32),
                A::I(b.ld as i32),
                A::I(c.ld as i32),
                A::L(a.so),
                A::L(a.si),
                A::I(a.div as i32),
                A::L(b.so),
                A::L(b.si),
                A::I(b.div as i32),
                A::L(c.so),
                A::L(c.si),
                A::I(batch.inner as i32),
                A::F(alpha),
                A::F(beta),
                A::I(ks as i32),
                A::I(kc as i32),
                A::P(ws.as_ref().map_or(0, |w| w.ptr)),
                A::I(flags),
                A::P(xp),
                A::I(ldx as i32),
            ],
            Some(|| format!("{name} m{m} n{n} k{k} z{z} s{ks}")),
        )?;
        if let Some(w) = &ws {
            // 4 columns per thread when ws and C rows are 16-byte aligned
            let v4 = n % 4 == 0 && c.ptr % 16 == 0 && c.ld % 4 == 0;
            let per_row = if v4 { n / 4 } else { n };
            self.launch_l(
                "k_splitk_reduce",
                (m as u32, per_row.div_ceil(128) as u32, 1),
                128,
                &[A::P(w.ptr), A::P(c.ptr), A::I(m as i32), A::I(n as i32), A::I(c.ld as i32), A::I(ks as i32), A::F(alpha), A::F(beta), A::I(v4 as i32)],
                Some(|| format!("k_splitk_reduce m{m} n{n} s{ks}")),
            )?;
        }
        Ok(())
    }

    /// Split-K for `hgemm`: (number of splits, k per split, a multiple of 32).  Splits
    /// only unbatched GEMMs with k >= 1024 whose output tiles fill the `slots` (resident
    /// blocks on the GPU) badly: with time per split ~ waves / splits, it takes the
    /// smallest split count that is fastest, if that saves at least 25%.
    pub fn split_k(m: usize, n: usize, k: usize, z: usize, slots: usize) -> (usize, usize) {
        let tiles = m.div_ceil(128) * n.div_ceil(128);
        if z != 1 || k < 1024 || tiles == 0 || slots == 0 {
            return (1, k.max(1));
        }
        let cost = |ks: usize| (tiles * ks).div_ceil(slots) as f64 / ks as f64;
        let mut best = 1;
        for ks in 2..=(k / 256).min(16) {
            if cost(ks) < cost(best) - 1e-9 {
                best = ks;
            }
        }
        if cost(best) > 0.75 * cost(1) {
            return (1, k);
        }
        let kc = k.div_ceil(best).div_ceil(32) * 32;
        (k.div_ceil(kc), kc)
    }
}

/// Fused epilogue of `hgemm_e` (the pointer and row stride of its X operand).
#[derive(Clone, Copy)]
enum Epi {
    None,
    Swiglu(CUdeviceptr, usize),
    DSwiglu(CUdeviceptr, usize),
}

/// A GEMM operand: A(m, k) = A[m ld + k] when `kc` (k contiguous) else A[k ld + m];
/// B(k, n) = B[n ld + k] when `kc` else B[k ld + n]; C(m, n) = C[m ld + n] (`kc`
/// ignored).  Batch item z = zo inner + zi starts at zo so + (zi / div) si.
#[derive(Clone, Copy)]
pub struct Gm {
    pub ptr: CUdeviceptr,
    pub ld: usize,
    pub kc: bool,
    pub so: i64,
    pub si: i64,
    pub div: usize,
}

impl Gm {
    pub fn new(ptr: CUdeviceptr, ld: usize, kc: bool) -> Gm {
        Gm { ptr, ld, kc, so: 0, si: 0, div: 1 }
    }
    pub fn batch(mut self, so: usize, si: usize, div: usize) -> Gm {
        self.so = so as i64;
        self.si = si as i64;
        self.div = div;
        self
    }
}

#[derive(Clone, Copy)]
pub struct Batch {
    pub outer: usize,
    pub inner: usize,
}

impl Batch {
    pub const ONE: Batch = Batch { outer: 1, inner: 1 };
}

impl Buf {
    pub fn write(&self, x: &[f32]) -> Result<(), String> {
        assert_eq!(x.len(), self.n);
        self.dev.htod(self.ptr, x.as_ptr() as *const c_void, x.len() * 4)
    }
    pub fn read(&self) -> Result<Vec<f32>, String> {
        let mut v = vec![0f32; self.n];
        self.dev.sync()?;
        let cu = &self.dev.gpu.cu;
        ck(cu, unsafe { (cu.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, self.ptr, self.n * 4) }, "DtoH")?;
        Ok(v)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        self.dev.account(-((self.n * 4) as isize));
        self.dev.pool.borrow_mut().entry(self.n * 4).or_default().push(self.ptr);
    }
}

impl IBuf {
    pub fn read(&self) -> Result<Vec<i32>, String> {
        let mut v = vec![0i32; self.n];
        self.dev.sync()?;
        let cu = &self.dev.gpu.cu;
        ck(cu, unsafe { (cu.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, self.ptr, self.n * 4) }, "DtoH")?;
        Ok(v)
    }
}

impl Drop for IBuf {
    fn drop(&mut self) {
        self.dev.account(-((self.n * 4) as isize));
        self.dev.pool.borrow_mut().entry(self.n * 4).or_default().push(self.ptr);
    }
}
