//! Compiled execution plan ("command buffer") and the engine facade.
//!
//! `Engine::compile` runs  fusion -> memory planning -> weight packing -> step
//! lowering.  Every step stores fully resolved raw pointers into the arena plus a
//! per-thread task list fixed at plan time, so `run()` performs no allocation, no
//! shape logic, no scheduling decisions and no system calls: it is one team
//! dispatch that walks a flat array of steps separated by spin barriers.
use crate::arena::Arena;
use crate::cpu::attn::{Apply, Attn, Scores};
use crate::cpu::gemm::{self, Gemm};
use crate::cpu::pool::{Pool, Team};
use crate::cpu::rowwise::{RowKern, RowOp};
use crate::fusion::{self, Kern};
use crate::ir::{Graph, TId, TKind};
use crate::planner::{self, MemPlan, Strategy, round_up};
use crate::sys;

#[derive(Clone, Debug)]
pub struct Options {
    /// 0 = automatic (1 thread for tiny graphs, else one per physical core).
    pub threads: usize,
    pub fuse: bool,
    pub strategy: Strategy,
    pub inplace: bool,
    pub pin: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { threads: 0, fuse: true, strategy: Strategy::Greedy, inplace: true, pin: true }
    }
}

#[derive(Clone, Copy, Debug)]
enum StepKind {
    Gemm(Gemm),
    Attn(Attn),
    Row(RowKern),
    Scores(Scores),
    Apply(Apply),
}

struct Step {
    kind: StepKind,
    /// tasks of every thread
    assign: Vec<Vec<u32>>,
}
unsafe impl Sync for Step {}
unsafe impl Send for Step {}

impl Step {
    #[inline(always)]
    unsafe fn exec(&self, task: usize, tid: usize) {
        unsafe {
            match &self.kind {
                StepKind::Gemm(k) => k.run_task(task, tid),
                StepKind::Attn(k) => k.run_task(task, tid),
                StepKind::Row(k) => k.run_task(task, tid),
                StepKind::Scores(k) => k.run_task(task, tid),
                StepKind::Apply(k) => k.run_task(task, tid),
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub kernels: usize,
    pub threads: usize,
    /// packed weights region
    pub weight_bytes: usize,
    /// activation + scratch region chosen by the planner (inputs/outputs included)
    pub act_bytes: usize,
    /// max-live lower bound for the activation region
    pub act_lower_bound: usize,
    /// activation region without any reuse
    pub act_no_reuse: usize,
    pub inplace_merges: usize,
    pub arena_bytes: usize,
    pub gemm_flops: u64,
}

struct IoSlot {
    off: usize,
    rows: usize,
    cols: usize,
    ld: usize,
}

pub struct Engine {
    arena: Arena,
    steps: Vec<Step>,
    pool: Pool,
    inputs: Vec<IoSlot>,
    outputs: Vec<IoSlot>,
    pub stats: Stats,
    pub kernel_names: Vec<String>,
    pub plan: MemPlan,
}

fn lpt(costs: &[u64], threads: usize) -> Vec<Vec<u32>> {
    let mut idx: Vec<usize> = (0..costs.len()).collect();
    idx.sort_by(|&a, &b| costs[b].cmp(&costs[a]));
    let mut load = vec![0u64; threads];
    let mut v = vec![Vec::new(); threads];
    for i in idx {
        let t = (0..threads).min_by_key(|&t| load[t]).unwrap();
        v[t].push(i as u32);
        load[t] += costs[i];
    }
    v
}

fn rows_assign(rows: usize, threads: usize) -> (usize, Vec<Vec<u32>>) {
    let nt = threads.min(rows).max(1);
    let mut v = vec![Vec::new(); threads];
    for t in 0..nt {
        v[t].push(t as u32);
    }
    (nt, v)
}

impl Engine {
    pub fn compile(g: &Graph, o: &Options) -> Engine {
        let kerns = if o.fuse { fusion::fuse(g) } else { fusion::lower_unfused(g) };
        let gemm_flops: u64 = kerns
            .iter()
            .map(|k| if let Kern::Gemm(gk) = k { 2 * (gk.m * gk.n * gk.k) as u64 } else { 0 })
            .sum();
        let cores = sys::physical_cores();
        let threads = match o.threads {
            0 if gemm_flops < 1_000_000 => 1,
            0 => cores.len(),
            n => n,
        };

        // per-kernel scratch: LayerNorm-staged MR x K micro-block for every thread
        let scratch: Vec<usize> = kerns
            .iter()
            .map(|k| match k {
                Kern::Gemm(gk) if gk.ln.is_some() => threads * gemm::packed_a_len(gk.k) * 4,
                _ => 0,
            })
            .collect();
        let plan = planner::plan(g, &kerns, &scratch, o.strategy, o.inplace, 64, 4);

        // ---- weight region: GEMM B operands packed, everything else copied ----
        let nt = g.num_tensors();
        let mut packed = vec![false; nt];
        let mut used = vec![false; nt];
        for k in &kerns {
            if let Kern::Gemm(gk) = k {
                packed[gk.w as usize] = true;
            }
            for t in k.reads() {
                used[t as usize] = true;
            }
        }
        let mut w_off = vec![usize::MAX; nt];
        let mut woff = 0usize;
        for t in 0..nt {
            if g.t_kind[t] != TKind::Weight || !used[t] {
                continue;
            }
            let tid = t as TId;
            let size = if packed[t] { gemm::packed_len(g.rows(tid), g.cols(tid)) * 4 } else { g.numel(tid) * 4 };
            w_off[t] = woff;
            woff = round_up(woff + size, 64);
        }
        let act_base = round_up(woff, 4096);
        let arena = Arena::new(act_base + plan.arena_bytes);
        let base = arena.base();
        unsafe {
            for t in 0..nt {
                if w_off[t] == usize::MAX {
                    continue;
                }
                let tid = t as TId;
                let dst = base.add(w_off[t]) as *mut f32;
                if packed[t] {
                    let n = gemm::packed_len(g.rows(tid), g.cols(tid));
                    gemm::pack_b(&g.t_data[t], g.rows(tid), g.cols(tid), std::slice::from_raw_parts_mut(dst, n));
                } else {
                    std::ptr::copy_nonoverlapping(g.t_data[t].as_ptr(), dst, g.numel(tid));
                }
            }
        }

        // ---- lower kernels to steps with resolved pointers ----
        let wp = |t: TId| unsafe { base.add(w_off[t as usize]) as *const f32 };
        let ap = |t: TId| unsafe { base.add(act_base + plan.layout[t as usize].expect("unplanned tensor").off) as *mut f32 };
        let any = |t: TId| if g.kind(t) == TKind::Weight { wp(t) } else { ap(t) as *const f32 };
        let ld = |t: TId| plan.layout[t as usize].unwrap().ld;
        let null = std::ptr::null::<f32>();
        let mut steps = Vec::with_capacity(kerns.len());
        for (ki, k) in kerns.iter().enumerate() {
            let step = match k {
                Kern::Gemm(gk) => {
                    let (mc, n_mt, n_nc) = gemm::partition(gk.m, gk.n, threads);
                    let (lg, lb, le) = match gk.ln {
                        Some((gm, bt, eps)) => (wp(gm), wp(bt), eps),
                        None => (null, null, 0.0),
                    };
                    let gm = Gemm {
                        m: gk.m,
                        n: gk.n,
                        k: gk.k,
                        a: any(gk.a),
                        lda: ld(gk.a),
                        bp: wp(gk.w),
                        bias: gk.bias.map(wp).unwrap_or(null),
                        gelu: gk.gelu,
                        res: gk.residual.map(|r| ap(r) as *const f32).unwrap_or(null),
                        ldr: gk.residual.map(ld).unwrap_or(0),
                        c: ap(gk.out),
                        ldc: ld(gk.out),
                        ln_gamma: lg,
                        ln_beta: lb,
                        ln_eps: le,
                        mc,
                        n_mt,
                        n_nc,
                        scratch: plan.scratch[ki].map(|off| unsafe { base.add(act_base + off) as *mut f32 }).unwrap_or(std::ptr::null_mut()),
                        scratch_stride: gemm::packed_a_len(gk.k),
                    };
                    Step { assign: gm.assign(threads), kind: StepKind::Gemm(gm) }
                }
                Kern::Attention(a) => {
                    assert!(a.dh % 16 == 0 && a.dh <= 128, "head dim must be a multiple of 16 (<=128)");
                    let at = Attn {
                        b: a.b,
                        s: a.s,
                        h: a.h,
                        dh: a.dh,
                        scale: a.scale,
                        qkv: ap(a.qkv),
                        ld_in: ld(a.qkv),
                        q_col: a.q_col,
                        k_col: a.k_col,
                        v_col: a.v_col,
                        out: ap(a.out),
                        ld_out: ld(a.out),
                    };
                    let costs: Vec<u64> = (0..at.ntasks()).map(|t| at.cost(t)).collect();
                    Step { assign: lpt(&costs, threads), kind: StepKind::Attn(at) }
                }
                Kern::AttnScores { q, k: kk, out, b, s, h, dh, scale } => {
                    let sc = Scores {
                        b: *b,
                        s: *s,
                        h: *h,
                        dh: *dh,
                        scale: *scale,
                        q: ap(*q),
                        ldq: ld(*q),
                        k: ap(*kk),
                        ldk: ld(*kk),
                        out: ap(*out),
                        ldo: ld(*out),
                    };
                    let costs = vec![1; sc.ntasks()];
                    Step { assign: lpt(&costs, threads), kind: StepKind::Scores(sc) }
                }
                Kern::AttnApply { p, v, out, b, s, h, dh } => {
                    let a = Apply {
                        b: *b,
                        s: *s,
                        h: *h,
                        dh: *dh,
                        p: ap(*p),
                        ldp: ld(*p),
                        v: ap(*v),
                        ldv: ld(*v),
                        out: ap(*out),
                        ldo: ld(*out),
                    };
                    let costs = vec![1; a.ntasks()];
                    Step { assign: lpt(&costs, threads), kind: StepKind::Apply(a) }
                }
                other => {
                    let (op, x, cols) = match *other {
                        Kern::LayerNorm { x, gamma, beta, eps, .. } => (RowOp::LayerNorm { gamma: wp(gamma), beta: wp(beta), eps }, x, g.cols(x)),
                        Kern::BiasAdd { x, b, .. } => (RowOp::BiasAdd { b: wp(b) }, x, g.cols(x)),
                        Kern::Gelu { x, .. } => (RowOp::Gelu, x, g.cols(x)),
                        Kern::Add { a, b, .. } => (RowOp::Add { y: any(b), ldy: ld(b) }, a, g.cols(a)),
                        Kern::SliceCols { x, start, len, .. } => (RowOp::Slice { start }, x, len),
                        Kern::CausalSoftmax { x, s, .. } => (RowOp::CausalSoftmax { s }, x, g.cols(x)),
                        _ => unreachable!(),
                    };
                    let out = other.out();
                    let rows = g.rows(out);
                    let (ntasks, assign) = rows_assign(rows, threads);
                    let rk = RowKern { op, rows, cols, x: any(x), ldx: ld(x), out: ap(out), ldo: ld(out), ntasks };
                    Step { assign, kind: StepKind::Row(rk) }
                }
            };
            steps.push(step);
        }

        let io = |t: TId| IoSlot {
            off: act_base + plan.layout[t as usize].unwrap().off,
            rows: g.rows(t),
            cols: g.cols(t),
            ld: plan.layout[t as usize].unwrap().ld,
        };
        let inputs = g.inputs.iter().map(|&t| io(t)).collect();
        let outputs = g.outputs.iter().map(|&t| io(t)).collect();
        let cpus: Vec<usize> = if o.pin { cores.iter().copied().cycle().take(threads).collect() } else { Vec::new() };
        let pool = Pool::new(threads, &cpus);
        let stats = Stats {
            kernels: kerns.len(),
            threads,
            weight_bytes: woff,
            act_bytes: plan.arena_bytes,
            act_lower_bound: plan.lower_bound,
            act_no_reuse: plan.no_reuse_bytes,
            inplace_merges: plan.inplace_merges,
            arena_bytes: arena.len(),
            gemm_flops,
        };
        Engine { arena, steps, pool, inputs, outputs, stats, kernel_names: kerns.iter().map(|k| k.name()).collect(), plan }
    }

    /// Input slot `i` (lives in the arena; write it in place, no copy on `run`).
    pub fn input_mut(&mut self, i: usize) -> &mut [f32] {
        let s = &self.inputs[i];
        assert_eq!(s.ld, s.cols);
        unsafe { std::slice::from_raw_parts_mut(self.arena.base().add(s.off) as *mut f32, s.rows * s.cols) }
    }

    pub fn output(&self, i: usize) -> Vec<f32> {
        let s = &self.outputs[i];
        let mut v = Vec::with_capacity(s.rows * s.cols);
        unsafe {
            let p = self.arena.base().add(s.off) as *const f32;
            for r in 0..s.rows {
                v.extend_from_slice(std::slice::from_raw_parts(p.add(r * s.ld), s.cols));
            }
        }
        v
    }

    /// Execute the whole plan: one team dispatch, barriers between steps.
    pub fn run(&self) {
        let steps = &self.steps;
        let n = steps.len();
        self.pool.run(&|team: &mut Team| {
            let tid = team.tid;
            for (i, st) in steps.iter().enumerate() {
                for &t in &st.assign[tid] {
                    unsafe { st.exec(t as usize, tid) };
                }
                if i + 1 < n {
                    team.barrier();
                }
            }
        });
    }

    /// Human readable kernel list + memory plan.
    pub fn describe(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let st = &self.stats;
        writeln!(s, "kernels: {}   threads: {}", st.kernels, st.threads).unwrap();
        for (i, (n, step)) in self.kernel_names.iter().zip(&self.steps).enumerate() {
            let tasks: usize = step.assign.iter().map(|a| a.len()).sum();
            writeln!(s, "  k{i:<2} {n:<44} tasks={tasks}").unwrap();
        }
        writeln!(s, "buffers (offset, size, live interval):").unwrap();
        let mut bufs: Vec<_> = self.plan.bufs.iter().collect();
        bufs.sort_by_key(|b| b.off);
        for b in bufs {
            writeln!(s, "  [{:>9} +{:>9}]  k{:>2}..k{:<2}  {}", b.off, b.size, b.start, b.end, b.label).unwrap();
        }
        writeln!(
            s,
            "activation arena: {} B  (max-live lower bound {} B, no-reuse {} B, in-place merges {})",
            st.act_bytes, st.act_lower_bound, st.act_no_reuse, st.inplace_merges
        )
        .unwrap();
        writeln!(s, "packed weights: {} B   arena mapping: {} B", st.weight_bytes, st.arena_bytes).unwrap();
        s
    }
}
