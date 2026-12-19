//! GPU execution plan: fusion -> static memory plan (one device arena) ->
//! shape/address-specialised CUDA C++ (NVRTC) -> one CUDA graph per model.
//!
//! `run()` is exactly two driver calls (`cuGraphLaunch` + `cuStreamSynchronize`):
//! no allocation, no per-kernel launch, no parameter marshalling (every kernel has
//! its operand addresses compiled in as immediates).
use super::codegen::{self, PRELUDE};
use super::cuda::{self, AttrValue, CUdeviceptr, Gpu, Handle, ck};
use crate::fusion::{self, Kern};
use crate::ir::{Graph, TId};
use crate::planner::{self, MemPlan, Strategy, round_up};
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// fp32 storage, fp32 SIMT math
    F32,
    /// fp16 storage (activations + GEMM weights), tensor cores with fp32 accumulation;
    /// LayerNorm/softmax/statistics in fp32, bias/LN parameters kept in fp32.
    F16,
}

/// Persistent megakernel: the whole forward as one kernel, grid-wide barriers
/// between the fused steps (removes the per-kernel boundary inside the graph).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mega {
    Off,
    On,
    /// time both at compile time, keep the faster
    Auto,
}

#[derive(Clone, Debug)]
pub struct GpuOptions {
    pub precision: Precision,
    pub fuse: bool,
    pub strategy: Strategy,
    pub inplace: bool,
    /// capture the whole forward into one CUDA graph (else: one launch per kernel)
    pub graph: bool,
    /// mark the weight region persisting in L2 (access-policy window on every node)
    pub l2_persist: bool,
    pub mega: Mega,
}

impl Default for GpuOptions {
    fn default() -> Self {
        GpuOptions { precision: Precision::F16, fuse: true, strategy: Strategy::Greedy, inplace: true, graph: true, l2_persist: true, mega: Mega::Auto }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GpuStats {
    pub kernels: usize,
    pub weight_bytes: usize,
    pub act_bytes: usize,
    pub act_lower_bound: usize,
    pub act_no_reuse: usize,
    pub inplace_merges: usize,
    /// one cuMemAlloc: weights + activations
    pub device_bytes: usize,
    pub l2_window_bytes: usize,
    pub nvrtc_ms: f64,
    /// compile-time autotuning of kernel variants
    pub tune_ms: f64,
    pub regs: Vec<i32>,
    pub spill_bytes: Vec<i32>,
}

struct Launch {
    f: Handle,
    grid: [u32; 3],
    block: u32,
    smem: u32,
}

struct Io {
    off: usize,
    numel: usize,
}

pub struct GpuEngine {
    gpu: &'static Gpu,
    pub opts: GpuOptions,
    dev: CUdeviceptr,
    stream: Handle,
    module: Handle,
    launches: Vec<Launch>,
    graph: Handle,
    exec: Handle,
    ev: [Handle; 2],
    inputs: Vec<Io>,
    outputs: Vec<Io>,
    elem: usize,
    pub stats: GpuStats,
    pub kernel_names: Vec<String>,
    /// useful FLOPs of every kernel (GEMM 2mnk, causal attention 4*B*H*S(S+1)/2*dh)
    pub kernel_flops: Vec<u64>,
    /// the forward runs as one persistent megakernel (grid size, block size)
    pub mega: Option<(u32, u32)>,
    /// compile-time replay times (device us): per-kernel graph, megakernel graph
    pub mode_times_us: (f32, f32),
    /// variant picked by the autotuner for every kernel
    pub variant: Vec<String>,
    pub plan: MemPlan,
    pub source: String,
}

fn launch(cu: &cuda::Cuda, stream: Handle, l: &Launch) -> cuda::CUresult {
    unsafe { (cu.cuLaunchKernel)(l.f, l.grid[0], l.grid[1], l.grid[2], l.block, 1, 1, l.smem, stream, std::ptr::null_mut(), std::ptr::null_mut()) }
}

/// Capture `ls` into a CUDA graph (optionally with an L2 access-policy window on every
/// kernel node) and instantiate it.
fn build_graph(cu: &cuda::Cuda, stream: Handle, ls: &[Launch], policy: Option<&AttrValue>) -> Result<(Handle, Handle), String> {
    let (mut graph, mut exec) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        ck(cu, (cu.cuStreamBeginCapture_v2)(stream, cuda::CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture")?;
        for l in ls {
            let r = launch(cu, stream, l);
            if r != 0 {
                (cu.cuStreamEndCapture)(stream, &mut graph);
                return ck(cu, r, "cuLaunchKernel (capture)").map(|_| (graph, exec));
            }
        }
        ck(cu, (cu.cuStreamEndCapture)(stream, &mut graph), "cuStreamEndCapture")?;
        if let Some(v) = policy {
            let mut n = 0usize;
            ck(cu, (cu.cuGraphGetNodes)(graph, std::ptr::null_mut(), &mut n), "cuGraphGetNodes")?;
            let mut nodes = vec![std::ptr::null_mut(); n];
            ck(cu, (cu.cuGraphGetNodes)(graph, nodes.as_mut_ptr(), &mut n), "cuGraphGetNodes")?;
            for &nd in &nodes {
                let mut ty = -1;
                (cu.cuGraphNodeGetType)(nd, &mut ty);
                if ty == cuda::CU_GRAPH_NODE_TYPE_KERNEL {
                    ck(cu, (cu.cuGraphKernelNodeSetAttribute)(nd, cuda::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, v), "set access policy")?;
                }
            }
        }
        ck(cu, (cu.cuGraphInstantiateWithFlags)(&mut exec, graph, 0), "cuGraphInstantiate")?;
    }
    Ok((graph, exec))
}

fn destroy_graph(cu: &cuda::Cuda, graph: Handle, exec: Handle) {
    unsafe {
        if !exec.is_null() {
            (cu.cuGraphExecDestroy)(exec);
        }
        if !graph.is_null() {
            (cu.cuGraphDestroy)(graph);
        }
    }
}

/// Average device time of one forward (graph replay, or plain launches when `exec` is null).
fn time_replay(cu: &cuda::Cuda, stream: Handle, ev: &[Handle; 2], exec: Handle, ls: &[Launch], warm: usize, reps: usize) -> Result<f32, String> {
    let once = || unsafe {
        if exec.is_null() {
            for l in ls {
                launch(cu, stream, l);
            }
        } else {
            (cu.cuGraphLaunch)(exec, stream);
        }
    };
    let mut ms = 0f32;
    unsafe {
        for _ in 0..warm {
            once();
        }
        ck(cu, (cu.cuStreamSynchronize)(stream), "sync (mode timing)")?;
        (cu.cuEventRecord)(ev[0], stream);
        for _ in 0..reps {
            once();
        }
        (cu.cuEventRecord)(ev[1], stream);
        ck(cu, (cu.cuEventSynchronize)(ev[1]), "mode timing")?;
        (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
    }
    Ok(ms * 1e3 / reps as f32)
}

/// Average device time of `reps` launches of `l` (after `warm` launches), microseconds.
fn time_launch(cu: &cuda::Cuda, stream: Handle, ev: &[Handle; 2], l: &Launch, warm: usize, reps: usize) -> Result<f32, String> {
    let launch = || unsafe {
        (cu.cuLaunchKernel)(l.f, l.grid[0], l.grid[1], l.grid[2], l.block, 1, 1, l.smem, stream, std::ptr::null_mut(), std::ptr::null_mut())
    };
    let mut ms = 0f32;
    unsafe {
        for _ in 0..warm {
            ck(cu, launch(), "cuLaunchKernel (tuning)")?;
        }
        (cu.cuEventRecord)(ev[0], stream);
        for _ in 0..reps {
            launch();
        }
        (cu.cuEventRecord)(ev[1], stream);
        ck(cu, (cu.cuEventSynchronize)(ev[1]), "tuning sync")?;
        (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
    }
    Ok(ms * 1e3 / reps as f32)
}

pub fn kern_flops(k: &Kern) -> u64 {
    match k {
        Kern::Gemm(g) => 2 * (g.m * g.n * g.k) as u64,
        Kern::Attention(a) => (4 * a.b * a.h * a.s * (a.s + 1) / 2 * a.dh) as u64,
        _ => 0,
    }
}

/// IEEE fp32 -> fp16, round to nearest even (handles subnormals, inf, nan).
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1; // may carry into the exponent (correct, incl. overflow to inf)
    }
    sign | r as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn flit(x: f32) -> String {
    format!("{x:.9e}f")
}

/// Host image of the device weight region (256-byte aligned blobs).
#[derive(Default)]
struct WBlob {
    bytes: Vec<u8>,
    cache: HashMap<(TId, bool), usize>,
}

impl WBlob {
    fn push(&mut self, v: &[f32], half: bool) -> usize {
        let off = round_up(self.bytes.len(), 256);
        self.bytes.resize(off, 0);
        if half {
            for &x in v {
                self.bytes.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
        } else {
            for &x in v {
                self.bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        off
    }
    /// A graph weight as is (shared between kernels that read it).
    fn tensor(&mut self, g: &Graph, t: TId, half: bool) -> usize {
        if let Some(&o) = self.cache.get(&(t, half)) {
            return o;
        }
        let o = self.push(&g.t_data[t as usize], half);
        self.cache.insert((t, half), o);
        o
    }
}

/// LayerNorm folded into the GEMM that consumes it:
///   W' = W diag(gamma),  bias' = b + W beta,  csum[n] = sum_k W'[n,k] (as stored).
pub fn fold_ln(w: &[f32], n: usize, k: usize, gamma: &[f32], beta: &[f32], bias: Option<&[f32]>, half: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let wf: Vec<f32> = (0..n * k).map(|i| w[i] * gamma[i % k]).collect();
    let stored = |v: f32| if half { f16_to_f32(f32_to_f16(v)) } else { v };
    let csum = (0..n).map(|r| wf[r * k..(r + 1) * k].iter().map(|&v| stored(v) as f64).sum::<f64>() as f32).collect();
    let bf = (0..n)
        .map(|r| {
            let b0 = bias.map(|b| b[r] as f64).unwrap_or(0.0);
            (b0 + (0..k).map(|c| w[r * k + c] as f64 * beta[c] as f64).sum::<f64>()) as f32
        })
        .collect();
    (wf, bf, csum)
}

/// One compiled variant of a kernel.
/// The same kernel as one step of the persistent megakernel.
struct MegaSpec {
    /// templated device function (block index passed explicitly)
    call: String,
    args: String,
    /// virtual grid
    grid: [u32; 3],
    smem: usize,
    desc: String,
}

const BIDX: &str = "blockIdx.x, blockIdx.y, blockIdx.z";

struct Cand {
    body: String,
    grid: [u32; 3],
    block: u32,
    smem: u32,
    desc: String,
}

impl GpuEngine {
    pub fn compile(g: &Graph, o: &GpuOptions) -> Result<GpuEngine, String> {
        let gpu = cuda::gpu()?;
        gpu.bind()?;
        let cu = &gpu.cu;
        let f16 = o.precision == Precision::F16;
        let elem = if f16 { 2 } else { 4 };
        let kerns = if o.fuse { fusion::fuse(g) } else { fusion::lower_unfused(g) };
        let nk = kerns.len();
        let plan = planner::plan(g, &kerns, &vec![0; nk], o.strategy, o.inplace, 256, elem);

        // ---- weight region: GEMM weights in the compute precision (LN folded), rest fp32 ----
        let mut wb = WBlob::default();
        // per kernel: (w, bias, csum) offsets for GEMMs, (gamma, beta) / (bias) for row ops
        let mut kw: Vec<[Option<usize>; 3]> = vec![[None; 3]; nk];
        for (ki, k) in kerns.iter().enumerate() {
            kw[ki] = match k {
                Kern::Gemm(gk) => match gk.ln {
                    Some((gm, bt, _)) => {
                        let bias = gk.bias.map(|b| g.t_data[b as usize].as_slice());
                        let (wf, bf, cs) = fold_ln(&g.t_data[gk.w as usize], gk.n, gk.k, &g.t_data[gm as usize], &g.t_data[bt as usize], bias, f16);
                        [Some(wb.push(&wf, f16)), Some(wb.push(&bf, false)), Some(wb.push(&cs, false))]
                    }
                    None => [Some(wb.tensor(g, gk.w, f16)), gk.bias.map(|b| wb.tensor(g, b, false)), None],
                },
                Kern::LayerNorm { gamma, beta, .. } => [Some(wb.tensor(g, *gamma, false)), Some(wb.tensor(g, *beta, false)), None],
                Kern::BiasAdd { b, .. } => [Some(wb.tensor(g, *b, false)), None, None],
                _ => [None; 3],
            };
        }
        let woff = round_up(wb.bytes.len(), 256);
        let bar_off = woff; // 2 x u32 grid-barrier counters for the megakernel
        let act_base = round_up(woff + 256, 4096);
        let total = act_base + plan.arena_bytes;
        let mut dev: CUdeviceptr = 0;
        unsafe {
            ck(cu, (cu.cuMemAlloc_v2)(&mut dev, total), "cuMemAlloc")?;
            ck(cu, (cu.cuMemsetD8_v2)(dev, 0, total), "cuMemsetD8")?;
            if !wb.bytes.is_empty() {
                ck(cu, (cu.cuMemcpyHtoD_v2)(dev, wb.bytes.as_ptr() as *const c_void, wb.bytes.len()), "upload weights")?;
            }
        }
        drop(wb);

        // ---- code generation: every admissible variant of every kernel ----
        let ap = |t: TId| dev + (act_base + plan.layout[t as usize].expect("unplanned tensor").off) as u64;
        let ld = |t: TId| plan.layout[t as usize].unwrap().ld;
        let wo = |off: Option<usize>| off.map(|x| dev + x as u64);
        let act = if f16 { "h16" } else { "float" };
        let ptr = |ty: &str, cnst: bool, a: Option<u64>| match a {
            Some(a) => format!("({}{ty}*)0x{a:x}ull", if cnst { "const " } else { "" }),
            None => "nullptr".into(),
        };
        let sms = gpu.sms as usize;
        let mut cands: Vec<Vec<Cand>> = Vec::with_capacity(nk);
        let mut megas: Vec<Option<MegaSpec>> = Vec::with_capacity(nk);
        for (ki, k) in kerns.iter().enumerate() {
            let one = |body: String, grid: [u32; 3], block: u32, smem: usize, desc: String| vec![Cand { body, grid, block, smem: smem as u32, desc }];
            if !matches!(k, Kern::Gemm(_) | Kern::Attention(_)) {
                megas.push(None);
            }
            let c = match k {
                Kern::Gemm(gk) => {
                    let ln = gk.ln.is_some();
                    let eps = gk.ln.map(|x| x.2).unwrap_or(0.0);
                    let [w, bias, csum] = kw[ki];
                    let args = format!(
                        "{}, {}, {}, {}, {}, {}, {}",
                        ptr(act, true, Some(ap(gk.a))),
                        ptr(act, true, wo(w)),
                        ptr("float", true, wo(bias)),
                        ptr("float", true, wo(csum)),
                        flit(eps),
                        ptr(act, true, gk.residual.map(ap)),
                        ptr(act, false, Some(ap(gk.out))),
                    );
                    let head = format!(
                        "{},{},{},{},{},{},{},{},{},{}",
                        gk.m,
                        gk.n,
                        gk.k,
                        ld(gk.a),
                        ld(gk.out),
                        gk.residual.map(ld).unwrap_or(0),
                        ln,
                        bias.is_some(),
                        gk.gelu,
                        gk.residual.is_some()
                    );
                    let mut v = Vec::new();
                    if f16 {
                        if gk.k % 32 != 0 || gk.n % 2 != 0 {
                            return Err(format!("fp16 GEMM needs K % 32 == 0 and even N ({}x{}x{})", gk.m, gk.n, gk.k));
                        }
                        for &(bm, bn, wgm, wgn, st) in codegen::TC_CANDS {
                            if !codegen::admissible(gk.m, gk.n, bm, bn) {
                                continue;
                            }
                            v.push(Cand {
                                body: format!("gemm_tc<{head},{bm},{bn},{wgm},{wgn},{st}>({BIDX}, {args});"),
                                grid: [gk.n.div_ceil(bn) as u32, gk.m.div_ceil(bm) as u32, 1],
                                block: (32 * wgm * wgn) as u32,
                                smem: codegen::tc_smem(bm, bn, st) as u32,
                                desc: format!("tc {bm}x{bn} w{wgm}x{wgn} s{st}"),
                            });
                        }
                    } else {
                        if gk.k % 16 != 0 {
                            return Err(format!("fp32 GEMM needs K % 16 == 0 ({}x{}x{})", gk.m, gk.n, gk.k));
                        }
                        for &(bm, bn) in codegen::SIMT_CANDS {
                            if !codegen::admissible(gk.m, gk.n, bm, bn) {
                                continue;
                            }
                            v.push(Cand {
                                body: format!("gemm_simt<{head},{bm},{bn}>({BIDX}, {args});"),
                                grid: [gk.n.div_ceil(bn) as u32, gk.m.div_ceil(bm) as u32, 1],
                                block: 256,
                                smem: codegen::simt_smem(bm, bn) as u32,
                                desc: format!("simt {bm}x{bn}"),
                            });
                        }
                    }
                    // megakernel variant: one block shape for all steps (128 threads fp16, 256 fp32)
                    let tiles: Vec<(usize, usize, String, usize)> = if f16 {
                        codegen::MEGA_TC
                            .iter()
                            .filter(|&&(bm, bn, ..)| codegen::admissible(gk.m, gk.n, bm, bn))
                            .map(|&(bm, bn, wgm, wgn, st)| (bm, bn, format!("gemm_tc<{head},{bm},{bn},{wgm},{wgn},{st}>"), codegen::tc_smem(bm, bn, st)))
                            .collect()
                    } else {
                        codegen::SIMT_CANDS
                            .iter()
                            .filter(|&&(bm, bn)| codegen::admissible(gk.m, gk.n, bm, bn))
                            .map(|&(bm, bn)| (bm, bn, format!("gemm_simt<{head},{bm},{bn}>"), codegen::simt_smem(bm, bn)))
                            .collect()
                    };
                    let ntiles = |&(bm, bn, ..): &(usize, usize, String, usize)| gk.m.div_ceil(bm) * gk.n.div_ceil(bn);
                    let pick = tiles.iter().find(|t| ntiles(t) >= sms).or_else(|| tiles.iter().max_by_key(|t| (ntiles(t), usize::MAX - t.0 * t.1)));
                    megas.push(pick.map(|t| MegaSpec {
                        call: t.2.clone(),
                        args: args.clone(),
                        grid: [gk.n.div_ceil(t.1) as u32, gk.m.div_ceil(t.0) as u32, 1],
                        smem: t.3,
                        desc: format!("{}x{}", t.0, t.1),
                    }));
                    v
                }
                Kern::Attention(a) => {
                    if a.dh % 16 != 0 || a.dh > 64 {
                        return Err(format!("GPU attention needs head dim % 16 == 0 and <= 64, got {}", a.dh));
                    }
                    let tmpl = format!("{},{},{},{},{},{},{}", a.s, a.dh, ld(a.qkv), a.q_col, a.k_col, a.v_col, ld(a.out));
                    let args = format!(
                        "{}, {}, {}",
                        ptr(act, true, Some(ap(a.qkv))),
                        ptr(act, false, Some(ap(a.out))),
                        flit(a.scale * std::f32::consts::LOG2_E)
                    );
                    megas.push(Some(if f16 {
                        MegaSpec {
                            call: format!("attn_tc<{tmpl},4>"),
                            args: args.clone(),
                            grid: [a.h as u32, a.b as u32, a.s.div_ceil(64) as u32],
                            smem: codegen::attn_tc_smem(a.dh, 4),
                            desc: "tc 4 warps".into(),
                        }
                    } else {
                        MegaSpec {
                            call: format!("attn_simt<{tmpl}>"),
                            args: args.clone(),
                            grid: [a.h as u32, a.b as u32, a.s.div_ceil(64) as u32],
                            smem: codegen::attn_simt_smem(a.dh),
                            desc: "simt 64x64".into(),
                        }
                    }));
                    if f16 {
                        codegen::ATTN_TC_NW
                            .iter()
                            .filter(|&&nw| 16 * nw <= a.s.next_power_of_two().max(16))
                            .map(|&nw| Cand {
                                body: format!("attn_tc<{tmpl},{nw}>({BIDX}, {args});"),
                                grid: [a.h as u32, a.b as u32, a.s.div_ceil(16 * nw) as u32],
                                block: (32 * nw) as u32,
                                smem: codegen::attn_tc_smem(a.dh, nw) as u32,
                                desc: format!("tc {} warps", nw),
                            })
                            .collect()
                    } else {
                        one(
                            format!("attn_simt<{tmpl}>({BIDX}, {args});"),
                            [a.h as u32, a.b as u32, a.s.div_ceil(64) as u32],
                            256,
                            codegen::attn_simt_smem(a.dh),
                            "simt 64x64".into(),
                        )
                    }
                }
                Kern::LayerNorm { x, out, eps, .. } => {
                    let r = g.rows(*out);
                    let [gm, bt, _] = kw[ki];
                    let body = format!(
                        "k_layernorm<{},{},{},{}>({}, {}, {}, {}, {});",
                        r,
                        g.cols(*x),
                        ld(*x),
                        ld(*out),
                        ptr("act_t", true, Some(ap(*x))),
                        ptr("float", true, wo(gm)),
                        ptr("float", true, wo(bt)),
                        flit(*eps),
                        ptr("act_t", false, Some(ap(*out))),
                    );
                    one(body, [r.div_ceil(8) as u32, 1, 1], 256, 0, String::new())
                }
                Kern::BiasAdd { x, out, .. } | Kern::Gelu { x, out } | Kern::Add { a: x, out, .. } | Kern::SliceCols { x, out, .. } => {
                    let (opn, bvec, y, start) = match k {
                        Kern::BiasAdd { .. } => (0, wo(kw[ki][0]), None, 0),
                        Kern::Gelu { .. } => (1, None, None, 0),
                        Kern::Add { b, .. } => (2, None, Some(*b), 0),
                        Kern::SliceCols { start, .. } => (3, None, None, *start),
                        _ => unreachable!(),
                    };
                    let (r, c) = (g.rows(*out), g.cols(*out));
                    let body = format!(
                        "k_elem<{},{},{},{},{},{},{}>({}, {}, {}, {});",
                        opn,
                        r,
                        c,
                        ld(*x),
                        y.map(ld).unwrap_or(0),
                        ld(*out),
                        start,
                        ptr("act_t", true, Some(ap(*x))),
                        ptr("float", true, bvec),
                        ptr("act_t", true, y.map(ap)),
                        ptr("act_t", false, Some(ap(*out))),
                    );
                    one(body, [(r * c).div_ceil(256).min(sms * 16) as u32, 1, 1], 256, 0, String::new())
                }
                Kern::AttnScores { q, k: kk, out, b, s, h, dh, scale } => {
                    let body = format!(
                        "k_scores<{},{},{},{},{},{}>({}, {}, {}, {});",
                        s,
                        h,
                        dh,
                        ld(*q),
                        ld(*kk),
                        ld(*out),
                        ptr("act_t", true, Some(ap(*q))),
                        ptr("act_t", true, Some(ap(*kk))),
                        ptr("act_t", false, Some(ap(*out))),
                        flit(*scale),
                    );
                    one(body, [*s as u32, *h as u32, *b as u32], 128, 0, String::new())
                }
                Kern::CausalSoftmax { x, out, s } => {
                    let r = g.rows(*out);
                    let body = format!(
                        "k_softmax<{},{},{},{}>({}, {});",
                        r,
                        s,
                        ld(*x),
                        ld(*out),
                        ptr("act_t", true, Some(ap(*x))),
                        ptr("act_t", false, Some(ap(*out)))
                    );
                    one(body, [r.div_ceil(8) as u32, 1, 1], 256, 0, String::new())
                }
                Kern::AttnApply { p, v, out, b, s, h, dh } => {
                    let body = format!(
                        "k_apply<{},{},{},{},{},{}>({}, {}, {});",
                        s,
                        h,
                        dh,
                        ld(*p),
                        ld(*v),
                        ld(*out),
                        ptr("act_t", true, Some(ap(*p))),
                        ptr("act_t", true, Some(ap(*v))),
                        ptr("act_t", false, Some(ap(*out))),
                    );
                    one(body, [*s as u32, *b as u32, 1], 128, 0, String::new())
                }
            };
            if c.is_empty() {
                return Err(format!("no admissible GPU variant for {}", k.name()));
            }
            cands.push(c);
        }
        let mut src = String::from(PRELUDE);
        for (ki, cs) in cands.iter().enumerate() {
            writeln!(src, "// {}", kerns[ki].name()).unwrap();
            for (ci, c) in cs.iter().enumerate() {
                writeln!(src, "extern \"C\" __global__ void __launch_bounds__({}) k{ki}_{ci}() {{ {} }}", c.block, c.body).unwrap();
            }
        }

        let mega_block: u32 = if f16 { 128 } else { 256 };
        let want_mega = o.mega != Mega::Off && megas.iter().all(|m| m.is_some());
        let mega_smem = megas.iter().flatten().map(|m| m.smem).max().unwrap_or(0);
        let mega_vb: Vec<u32> = megas.iter().flatten().map(|m| m.grid.iter().product()).collect();
        if want_mega {
            writeln!(src, "// persistent megakernel: {} steps, grid barriers in between", nk).unwrap();
            writeln!(src, "extern \"C\" __global__ void __launch_bounds__({mega_block}) mega() {{").unwrap();
            writeln!(src, "  unsigned* bar = (unsigned*)0x{:x}ull;\n  const unsigned nb = gridDim.x;", dev + bar_off as u64).unwrap();
            for (i, m) in megas.iter().flatten().enumerate() {
                let [gx, gy, _] = m.grid;
                writeln!(
                    src,
                    "  for (unsigned vb = blockIdx.x; vb < {}u; vb += nb) {{ {}(vb % {gx}u, (vb / {gx}u) % {gy}u, vb / {}u, {}); __syncthreads(); }}",
                    mega_vb[i],
                    m.call,
                    gx * gy,
                    m.args
                )
                .unwrap();
                if i + 1 < nk {
                    writeln!(src, "  grid_sync(bar, {}u * nb);", i + 1).unwrap();
                }
            }
            writeln!(src, "  grid_exit(bar, nb);\n}}").unwrap();
        }

        let t0 = std::time::Instant::now();
        let defs = format!("-DFP16={}", f16 as i32);
        let cubin = gpu.compile(&src, &["-std=c++17", &defs, "--extra-device-vectorization"])?;
        let nvrtc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut module = std::ptr::null_mut();
        unsafe { ck(cu, (cu.cuModuleLoadData)(&mut module, cubin.as_ptr() as *const c_void), "cuModuleLoadData")? };

        let mut stream = std::ptr::null_mut();
        let mut ev = [std::ptr::null_mut(); 2];
        unsafe {
            ck(cu, (cu.cuStreamCreate)(&mut stream, cuda::CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;
            ck(cu, (cu.cuEventCreate)(&mut ev[0], 0), "cuEventCreate")?;
            ck(cu, (cu.cuEventCreate)(&mut ev[1], 0), "cuEventCreate")?;
        }

        // ---- resolve variants; autotune kernels that have more than one ----
        let t1 = std::time::Instant::now();
        let mut launches = Vec::with_capacity(nk);
        let (mut regs, mut spill, mut chosen) = (Vec::new(), Vec::new(), Vec::new());
        for (ki, cs) in cands.iter().enumerate() {
            let mut best: Option<(f32, usize, Launch)> = None;
            for (ci, c) in cs.iter().enumerate() {
                let name = CString::new(format!("k{ki}_{ci}")).unwrap();
                let mut f = std::ptr::null_mut();
                unsafe {
                    ck(cu, (cu.cuModuleGetFunction)(&mut f, module, name.as_ptr()), "cuModuleGetFunction")?;
                    if c.smem > 0 && (cu.cuFuncSetAttribute)(f, cuda::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.smem as i32) != 0 {
                        continue; // variant does not fit this device
                    }
                }
                let l = Launch { f, grid: c.grid, block: c.block, smem: c.smem };
                let t = if cs.len() == 1 { 0.0 } else { time_launch(cu, stream, &ev, &l, 3, 10)? };
                if best.as_ref().is_none_or(|b| t < b.0) {
                    best = Some((t, ci, l));
                }
            }
            let (_, ci, l) = best.ok_or_else(|| format!("no runnable variant for {}", kerns[ki].name()))?;
            unsafe {
                let (mut r, mut lb) = (0, 0);
                (cu.cuFuncGetAttribute)(&mut r, cuda::CU_FUNC_ATTRIBUTE_NUM_REGS, l.f);
                (cu.cuFuncGetAttribute)(&mut lb, cuda::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, l.f);
                regs.push(r);
                spill.push(lb);
            }
            chosen.push(cs[ci].desc.clone());
            launches.push(l);
        }
        let mut mega_launch = None;
        if want_mega {
            let name = CString::new("mega").unwrap();
            let mut f = std::ptr::null_mut();
            unsafe {
                ck(cu, (cu.cuModuleGetFunction)(&mut f, module, name.as_ptr()), "cuModuleGetFunction(mega)")?;
                let fits = mega_smem == 0 || (cu.cuFuncSetAttribute)(f, cuda::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, mega_smem as i32) == 0;
                let mut occ = 0;
                if fits {
                    ck(cu, (cu.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut occ, f, mega_block as i32, mega_smem), "occupancy")?;
                }
                // every block must be resident at once (grid barrier), so never exceed sms * occupancy
                let grid = (*mega_vb.iter().max().unwrap()).min((sms as u32) * occ as u32);
                if grid > 0 {
                    mega_launch = Some(Launch { f, grid: [grid, 1, 1], block: mega_block, smem: mega_smem as u32 });
                } else if o.mega == Mega::On {
                    return Err("megakernel does not fit on this device".into());
                }
            }
        }
        let tune_ms = t1.elapsed().as_secs_f64() * 1e3;

        // ---- L2 persistence for the weights ----
        let mut l2_window = 0usize;
        if o.l2_persist && gpu.max_persist_l2 > 0 && woff > 0 {
            let carve = (gpu.max_persist_l2 as usize).min(woff);
            unsafe { ck(cu, (cu.cuCtxSetLimit)(cuda::CU_LIMIT_PERSISTING_L2_CACHE_SIZE, carve), "cuCtxSetLimit")? };
            l2_window = woff.min(gpu.max_window as usize);
        }

        let io = |t: TId| Io { off: act_base + plan.layout[t as usize].unwrap().off, numel: g.numel(t) };
        let mut e = GpuEngine {
            gpu,
            opts: o.clone(),
            dev,
            stream,
            module,
            launches,
            graph: std::ptr::null_mut(),
            exec: std::ptr::null_mut(),
            ev,
            inputs: g.inputs.iter().map(|&t| io(t)).collect(),
            outputs: g.outputs.iter().map(|&t| io(t)).collect(),
            elem,
            stats: GpuStats {
                kernels: nk,
                weight_bytes: woff,
                act_bytes: plan.arena_bytes,
                act_lower_bound: plan.lower_bound,
                act_no_reuse: plan.no_reuse_bytes,
                inplace_merges: plan.inplace_merges,
                device_bytes: total,
                l2_window_bytes: l2_window,
                nvrtc_ms,
                tune_ms,
                regs,
                spill_bytes: spill,
            },
            kernel_names: kerns.iter().map(|k| k.name()).collect(),
            kernel_flops: kerns.iter().map(kern_flops).collect(),
            variant: chosen,
            mega: None,
            mode_times_us: (f32::NAN, f32::NAN),
            plan,
            source: src,
        };

        let policy = (l2_window > 0).then(|| AttrValue {
            base_ptr: dev as *mut c_void,
            num_bytes: l2_window,
            hit_ratio: ((gpu.max_persist_l2 as f64 / l2_window as f64).min(1.0)) as f32,
            hit_prop: cuda::CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: cuda::CU_ACCESS_PROPERTY_STREAMING,
            _pad: [0; 36],
        });
        // candidate execution modes: per-kernel launches and/or the megakernel
        let mut modes: Vec<(bool, Vec<Launch>)> = Vec::new();
        if o.mega != Mega::On || mega_launch.is_none() {
            modes.push((false, std::mem::take(&mut e.launches)));
        }
        if let Some(m) = mega_launch {
            modes.push((true, vec![m]));
        }
        let mut best: Option<(f32, usize, Handle, Handle)> = None;
        let mut times = (f32::NAN, f32::NAN);
        for (mi, (is_mega, ls)) in modes.iter().enumerate() {
            let (graph, exec) = if o.graph { build_graph(cu, e.stream, ls, policy.as_ref())? } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
            let t = if modes.len() == 1 { 0.0 } else { time_replay(cu, e.stream, &e.ev, exec, ls, 5, 20)? };
            if *is_mega { times.1 = t } else { times.0 = t }
            if best.as_ref().is_none_or(|b| t < b.0) {
                if let Some((_, _, g0, x0)) = best.take() {
                    destroy_graph(cu, g0, x0);
                }
                best = Some((t, mi, graph, exec));
            } else {
                destroy_graph(cu, graph, exec);
            }
        }
        let (_, mi, graph, exec) = best.unwrap();
        let (is_mega, ls) = modes.swap_remove(mi);
        e.graph = graph;
        e.exec = exec;
        e.mode_times_us = times;
        if is_mega {
            let l = &ls[0];
            e.mega = Some((l.grid[0], l.block));
            let (mut r, mut lb) = (0, 0);
            unsafe {
                (cu.cuFuncGetAttribute)(&mut r, cuda::CU_FUNC_ATTRIBUTE_NUM_REGS, l.f);
                (cu.cuFuncGetAttribute)(&mut lb, cuda::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, l.f);
            }
            e.stats.regs = vec![r];
            e.stats.spill_bytes = vec![lb];
            e.variant = megas.iter().flatten().map(|m| format!("mega {}", m.desc)).collect();
        }
        e.launches = ls;
        e.sync()?;
        Ok(e)
    }

    unsafe fn launch_all(&self) -> Result<(), String> {
        let cu = &self.gpu.cu;
        for l in &self.launches {
            let r = unsafe {
                (cu.cuLaunchKernel)(
                    l.f,
                    l.grid[0],
                    l.grid[1],
                    l.grid[2],
                    l.block,
                    1,
                    1,
                    l.smem,
                    self.stream,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            if r != 0 {
                return ck(cu, r, "cuLaunchKernel");
            }
        }
        Ok(())
    }

    /// Enqueue one forward (graph replay or per-kernel launches); does not wait.
    #[inline]
    pub fn submit(&self) {
        let cu = &self.gpu.cu;
        unsafe {
            if self.exec.is_null() {
                let _ = self.launch_all();
            } else {
                (cu.cuGraphLaunch)(self.exec, self.stream);
            }
        }
    }

    pub fn sync(&self) -> Result<(), String> {
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    /// One forward + full synchronisation.
    #[inline]
    pub fn run(&self) {
        self.submit();
        unsafe { (self.gpu.cu.cuStreamSynchronize)(self.stream) };
    }

    /// Device time of one forward measured with events (excludes host overhead).
    pub fn device_time_us(&self, reps: usize) -> f32 {
        let cu = &self.gpu.cu;
        let mut ms = 0f32;
        unsafe {
            (cu.cuEventRecord)(self.ev[0], self.stream);
            for _ in 0..reps {
                self.submit();
            }
            (cu.cuEventRecord)(self.ev[1], self.stream);
            (cu.cuEventSynchronize)(self.ev[1]);
            (cu.cuEventElapsedTime)(&mut ms, self.ev[0], self.ev[1]);
        }
        ms * 1e3 / reps as f32
    }

    /// Device time of every kernel in isolation (events around `reps` launches).
    pub fn profile_kernels(&self, reps: usize) -> Vec<f32> {
        let cu = &self.gpu.cu;
        self.launches
            .iter()
            .map(|l| unsafe {
                let mut ms = 0f32;
                (cu.cuEventRecord)(self.ev[0], self.stream);
                for _ in 0..reps {
                    (cu.cuLaunchKernel)(l.f, l.grid[0], l.grid[1], l.grid[2], l.block, 1, 1, l.smem, self.stream, std::ptr::null_mut(), std::ptr::null_mut());
                }
                (cu.cuEventRecord)(self.ev[1], self.stream);
                (cu.cuEventSynchronize)(self.ev[1]);
                (cu.cuEventElapsedTime)(&mut ms, self.ev[0], self.ev[1]);
                ms * 1e3 / reps as f32
            })
            .collect()
    }

    pub fn set_input(&self, i: usize, x: &[f32]) -> Result<(), String> {
        let s = &self.inputs[i];
        assert_eq!(x.len(), s.numel);
        let bytes: Vec<u8> = if self.elem == 2 {
            x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect()
        } else {
            x.iter().flat_map(|&v| v.to_le_bytes()).collect()
        };
        let cu = &self.gpu.cu;
        unsafe { ck(cu, (cu.cuMemcpyHtoD_v2)(self.dev + s.off as u64, bytes.as_ptr() as *const c_void, bytes.len()), "set_input") }
    }

    pub fn output(&self, i: usize) -> Result<Vec<f32>, String> {
        self.sync()?;
        let s = &self.outputs[i];
        let mut bytes = vec![0u8; s.numel * self.elem];
        let cu = &self.gpu.cu;
        unsafe { ck(cu, (cu.cuMemcpyDtoH_v2)(bytes.as_mut_ptr() as *mut c_void, self.dev + s.off as u64, bytes.len()), "output")? };
        Ok(if self.elem == 2 {
            bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        } else {
            bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        })
    }

    pub fn describe(&self) -> String {
        let mut s = String::new();
        let st = &self.stats;
        let g = self.gpu;
        writeln!(
            s,
            "GPU sm_{}{}  {} SMs  L2 {} KiB (persisting max {} KiB, window max {} KiB)",
            g.cc.0,
            g.cc.1,
            g.sms,
            g.l2_bytes / 1024,
            g.max_persist_l2 / 1024,
            g.max_window / 1024
        )
        .unwrap();
        writeln!(
            s,
            "precision {:?}  kernels {}  graph {}  NVRTC {:.0} ms  autotune {:.0} ms",
            self.opts.precision, st.kernels, self.opts.graph, st.nvrtc_ms, st.tune_ms
        )
        .unwrap();
        if let Some((grid, block)) = self.mega {
            let l = &self.launches[0];
            writeln!(
                s,
                "  persistent megakernel: grid {grid} x {block}, smem {} B, regs {}, local {} B (graph {:.2} us vs mega {:.2} us at compile)",
                l.smem, st.regs[0], st.spill_bytes[0], self.mode_times_us.0, self.mode_times_us.1
            )
            .unwrap();
            for (i, n) in self.kernel_names.iter().enumerate() {
                writeln!(s, "  step{i:<2} {n:<40} {}", self.variant[i]).unwrap();
            }
        } else {
            for (i, (n, l)) in self.kernel_names.iter().zip(&self.launches).enumerate() {
                writeln!(
                    s,
                    "  k{i:<2} {n:<40} {:<22} grid {:?} x {:<3} smem {:>5}  regs {:<3} local {} B",
                    self.variant[i], l.grid, l.block, l.smem, st.regs[i], st.spill_bytes[i]
                )
                .unwrap();
            }
        }
        writeln!(
            s,
            "device arena {} B = weights {} B + activations {} B (lower bound {} B, no-reuse {} B, in-place merges {}); L2 window {} B",
            st.device_bytes, st.weight_bytes, st.act_bytes, st.act_lower_bound, st.act_no_reuse, st.inplace_merges, st.l2_window_bytes
        )
        .unwrap();
        s
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        let cu = &self.gpu.cu;
        unsafe {
            (cu.cuStreamSynchronize)(self.stream);
            if !self.exec.is_null() {
                (cu.cuGraphExecDestroy)(self.exec);
            }
            if !self.graph.is_null() {
                (cu.cuGraphDestroy)(self.graph);
            }
            (cu.cuMemFree_v2)(self.dev);
            let _ = self.module;
        }
    }
}
