//! Static memory planner: liveness analysis + in-place aliasing + offset assignment
//! inside one pre-allocated arena.  After planning, executing the model performs
//! zero dynamic allocations.
//!
//! Offset assignment is "greedy by size, best-fit gap" (the heuristic used by
//! TFLite's arena planner / XLA's heap simulator): buffers are placed largest-first
//! at the smallest gap that does not collide with any already-placed buffer whose
//! live interval overlaps.  `lower_bound` (max over time of live bytes) is the
//! optimum any offset assignment could reach for the given lifetimes.
use crate::fusion::{Alias, Kern};
use crate::ir::{Graph, TId, TKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Every tensor gets its own region (what a naive allocator without free would use).
    NoReuse,
    /// Liveness-based sharing.
    Greedy,
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// Byte offset inside the activation region.
    pub off: usize,
    /// Row stride in elements.
    pub ld: usize,
}

#[derive(Clone, Debug)]
pub struct Buf {
    pub size: usize,
    /// Live interval in kernel steps, inclusive.
    pub start: usize,
    pub end: usize,
    pub off: usize,
    pub label: String,
}

pub struct MemPlan {
    pub layout: Vec<Option<Layout>>,
    /// Byte offset of each kernel's scratch block (per-thread slices inside).
    pub scratch: Vec<Option<usize>>,
    pub bufs: Vec<Buf>,
    pub arena_bytes: usize,
    pub lower_bound: usize,
    pub no_reuse_bytes: usize,
    pub inplace_merges: usize,
}

#[inline]
pub fn round_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// `elem` is the activation element size in bytes (4 = fp32, 2 = fp16).
pub fn plan(g: &Graph, kerns: &[Kern], scratch_bytes: &[usize], strat: Strategy, inplace: bool, align: usize, elem: usize) -> MemPlan {
    let nk = kerns.len();
    let nt = g.num_tensors();
    let mut def = vec![usize::MAX; nt];
    let mut last = vec![0usize; nt];
    for &t in &g.inputs {
        def[t as usize] = 0;
    }
    for (k, kern) in kerns.iter().enumerate() {
        for t in kern.reads() {
            if g.kind(t) != TKind::Weight {
                last[t as usize] = last[t as usize].max(k);
            }
        }
        let o = kern.out() as usize;
        def[o] = k;
        last[o] = last[o].max(k);
    }
    // Inputs are preserved (caller-owned between runs); outputs are read after the run.
    for &t in g.inputs.iter().chain(&g.outputs) {
        last[t as usize] = nk;
    }

    let mut buf_of = vec![usize::MAX; nt];
    let mut col_off = vec![0usize; nt];
    let mut ld = vec![0usize; nt];
    let mut bufs: Vec<Buf> = Vec::new();
    let mut scratch_buf = vec![None; nk];
    let mut merges = 0;
    let mut no_reuse = 0usize;

    let new_buf = |t: TId, bufs: &mut Vec<Buf>, buf_of: &mut Vec<usize>, ld: &mut Vec<usize>| {
        let size = round_up(g.numel(t) * elem, align);
        bufs.push(Buf { size, start: def[t as usize], end: last[t as usize], off: 0, label: g.t_name[t as usize].clone() });
        buf_of[t as usize] = bufs.len() - 1;
        ld[t as usize] = g.cols(t);
        size
    };

    for &t in &g.inputs {
        no_reuse += new_buf(t, &mut bufs, &mut buf_of, &mut ld);
    }
    for (k, kern) in kerns.iter().enumerate() {
        let out = kern.out();
        let o = out as usize;
        no_reuse += round_up(g.numel(out) * elem, align);
        let mut merged = false;
        if inplace && strat == Strategy::Greedy {
            if let Some((src, mode)) = kern.inplace() {
                let s = src as usize;
                let b = buf_of[s];
                let ok_kind = g.kind(src) == TKind::Act;
                let dies_here = b != usize::MAX && bufs[b].end == k;
                // no *other* operand of this kernel may live in the buffer we overwrite
                let exclusive = kern
                    .reads()
                    .iter()
                    .all(|&t| t == src || g.kind(t) == TKind::Weight || buf_of[t as usize] != b);
                let fits = match mode {
                    Alias::Same => g.rows(src) == g.rows(out) && g.cols(src) == g.cols(out),
                    Alias::ColumnView { col } => g.rows(src) == g.rows(out) && col + g.cols(out) <= g.cols(src),
                };
                if ok_kind && dies_here && exclusive && fits {
                    buf_of[o] = b;
                    ld[o] = ld[s];
                    col_off[o] = col_off[s] + if let Alias::ColumnView { col } = mode { col } else { 0 };
                    bufs[b].end = last[o];
                    bufs[b].label = format!("{} <- {}", bufs[b].label, g.t_name[o]);
                    merges += 1;
                    merged = true;
                }
            }
        }
        if !merged {
            new_buf(out, &mut bufs, &mut buf_of, &mut ld);
        }
        if scratch_bytes[k] > 0 {
            let size = round_up(scratch_bytes[k], align);
            no_reuse += size;
            bufs.push(Buf { size, start: k, end: k, off: 0, label: format!("scratch[k{k}]") });
            scratch_buf[k] = Some(bufs.len() - 1);
        }
    }

    // ---- offset assignment ----
    match strat {
        Strategy::NoReuse => {
            let mut off = 0;
            for b in bufs.iter_mut() {
                b.off = off;
                off += b.size;
            }
        }
        Strategy::Greedy => {
            let mut order: Vec<usize> = (0..bufs.len()).collect();
            order.sort_by(|&a, &b| bufs[b].size.cmp(&bufs[a].size).then(bufs[a].start.cmp(&bufs[b].start)));
            let mut placed: Vec<usize> = Vec::with_capacity(bufs.len());
            let mut iv: Vec<(usize, usize)> = Vec::new();
            for &bi in &order {
                let (s, e, sz) = (bufs[bi].start, bufs[bi].end, bufs[bi].size);
                iv.clear();
                iv.extend(
                    placed
                        .iter()
                        .filter(|&&p| bufs[p].start <= e && s <= bufs[p].end)
                        .map(|&p| (bufs[p].off, bufs[p].off + bufs[p].size)),
                );
                iv.sort_unstable();
                let mut best: Option<(usize, usize)> = None; // (gap, offset)
                let mut cursor = 0;
                for &(o, eo) in &iv {
                    if o > cursor {
                        let gap = o - cursor;
                        if gap >= sz && best.is_none_or(|(bg, _)| gap < bg) {
                            best = Some((gap, cursor));
                        }
                    }
                    cursor = cursor.max(eo);
                }
                bufs[bi].off = best.map(|(_, o)| o).unwrap_or(cursor);
                placed.push(bi);
            }
        }
    }

    let arena_bytes = bufs.iter().map(|b| b.off + b.size).max().unwrap_or(0);
    let lower_bound = (0..=nk)
        .map(|t| bufs.iter().filter(|b| b.start <= t && t <= b.end).map(|b| b.size).sum::<usize>())
        .max()
        .unwrap_or(0);

    let layout = (0..nt)
        .map(|t| {
            let b = buf_of[t];
            (b != usize::MAX).then(|| Layout { off: bufs[b].off + col_off[t] * elem, ld: ld[t] })
        })
        .collect();
    let scratch = scratch_buf.iter().map(|b| b.map(|b| bufs[b].off)).collect();

    // ---- validation: no two simultaneously-live buffers overlap in memory ----
    for i in 0..bufs.len() {
        for j in i + 1..bufs.len() {
            let (a, b) = (&bufs[i], &bufs[j]);
            let time = a.start <= b.end && b.start <= a.end;
            let space = a.off < b.off + b.size && b.off < a.off + a.size;
            assert!(!(time && space), "planner bug: {} overlaps {}", a.label, b.label);
        }
    }

    MemPlan { layout, scratch, bufs, arena_bytes, lower_bound, no_reuse_bytes: no_reuse, inplace_merges: merges }
}
