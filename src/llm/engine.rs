//! Llama 3 decode engine on the GPU.
//!
//! Memory: one device allocation for all weights (per-layer blocks at a fixed
//! stride, 4-bit split layout), one for the runtime (state, activations, KV cache).
//! The 8B input embedding (fp16, 1 GB) stays in pinned host memory and is read
//! through unified addressing: only one 8 KB row per token crosses PCIe.
//!
//! Execution: one step of M tokens = one CUDA graph (embed, 7 kernels per layer,
//! [final norm + output head of the last token], finish).  The step's input tokens,
//! position and outputs live in a device state block, so a whole prompt (chunks of
//! M = 16, 8, ... tokens) and N decode steps are back-to-back `cuGraphLaunch` calls
//! with no host sync in between.
use super::gguf::Gguf;
use super::kernels;
use super::gptq;
use super::model::{self, LlmConfig, Q4Mat};
use crate::gpu::codegen::PRELUDE;
use crate::gpu::cuda::{self, CUdeviceptr, Gpu, Handle, ck};
use std::ffi::{CString, c_void};
use std::time::Instant;

/// How the output layer (128k x d) is evaluated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LmMode {
    /// exact fp16 rows on the device
    Exact,
    /// 4-bit copy only (argmax of approximate logits)
    Q4,
    /// 4-bit copy on the device finds candidates, exact fp16 rows (pinned host
    /// memory) re-score them
    TwoStage,
}

/// Link to the shared block of a speculative-decoding pair (see `spec.rs`).
#[derive(Clone, Copy, Debug)]
pub struct SpecLink {
    /// device address of the shared spec block
    pub addr: CUdeviceptr,
    /// draft tokens per round
    pub k: usize,
    /// this engine is the draft model
    pub draft: bool,
}

/// A teacher's next-token distributions (`LlmEngine::teacher_topk`): per position its
/// `k` most likely token ids (ascending), their log-probabilities, and the log of the
/// probability outside them (-1e30 when none is left).
#[derive(Clone, Debug, Default)]
pub struct Teacher {
    pub k: usize,
    pub idx: Vec<i32>,
    pub lp: Vec<f32>,
    pub tail: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LlmOptions {
    pub max_ctx: usize,
    /// dump logits of the first `nlog` positions (validation only)
    pub nlog: usize,
    /// output layer evaluation (tied models always use `Q4`)
    pub lm: LmMode,
    /// two-stage head: candidates are the rows within `tau` of the approximate max
    pub tau: f32,
    /// token counts per step to compile (must contain 1; at most MMAX)
    pub ms: Vec<usize>,
    /// member of a speculative-decoding pair
    pub spec: Option<SpecLink>,
    /// prompt chunk processed by the tensor-core GEMM / flash-attention path
    /// (multiple of 64; 0 = prompts only through the M <= 16 steps)
    pub pf: usize,
    /// KV cache in int8 with one fp16 scale per (position, kv head, 32 dims)
    /// (half the bytes of fp16: twice the context, less attention traffic)
    pub kv8: bool,
    /// levels of the int8 cache: 8 (int8), 4 or 2 (fewer levels in the same layout)
    pub kv_bits: u8,
    /// Walsh-Hadamard rotation of q / k / v head vectors around the quantised cache
    pub kv_rot: bool,
    /// codebooks of the rotated cache for K and V (see kernels::ROT_SRC), the number of
    /// elements sharing a scale (32 or the head dim) and the leading positions kept int8
    pub kv_cb: [u8; 2],
    pub kv_group: usize,
    pub kv_sink: usize,
    /// subtract calibrated per-layer / head mean vectors from k and v (`calibrate_kv`)
    pub kv_center: bool,
    /// with kv_center: also balance the key channels against the query energy
    pub kv_qscale: bool,
    /// the latest positions stay int8 (re-quantised to the codebooks when older)
    pub kv_window: usize,
    /// packed cache: K / V codebook indices (2 or 3 bits, kv_cb in 4..=7) as bit planes
    /// with one fp16 scale per kv_group, the first 64 and the latest positions (at least
    /// kv_window) int8 in a ring, per-sequence offsets; needs kv8 + kv_rot
    pub kv_pack: bool,
    /// layer weights: bits of the qkv, wo, gate/up and down matrices (0: the Q4_0
    /// blocks as loaded; 2, 3: codebook indices with one fp16 scale per row and `w_gs`
    /// inputs, see model::WqMat), `w_uniform` uniform levels instead of Lloyd-Max ones,
    /// `w_rot` the input dimension of every layer matrix Walsh-Hadamard rotated (the
    /// activations are rotated at run time)
    pub w_bits: [u8; 4],
    pub w_gs: usize,
    pub w_uniform: bool,
    pub w_rot: bool,
    /// the rotation with pseudo-random input signs first (H D instead of H)
    pub w_signs: bool,
    /// layer blocks read from a file written by `fpt-llm quantize` (its header sets
    /// w_bits, w_gs, w_uniform, w_rot; see `read_wq_header`)
    pub w_file: Option<String>,
    /// bit sets of the layers, one per layer (empty: `w_bits` for every layer); from
    /// an FPTQ2 file's header (`fpt-llm wq-mix --plan`)
    pub w_plan: Vec<[u8; 4]>,
    /// a second weight file (one bit set for all layers; the same group size, rotation
    /// and codebooks), uploaded as well: `LlmEngine::use_alt` switches single matrices
    /// to it between steps (sensitivity scans, `fpt-llm wq-sens`)
    pub w_alt: Option<String>,
    /// Hessian accumulation (GPTQ calibration) for this many layers at a time; 0: off
    pub calib: usize,
    /// GPTQ damping (times the mean Hessian diagonal)
    pub w_damp: f32,
    /// device copy of the output layer (q4 / two-stage modes): 0 Q4_0, 2 or 3 bits
    /// (codebook indices, `w_gs` scales, rows Hadamard-rotated like the layer inputs)
    pub lm_bits: u8,
    /// concurrent sequences for batched decoding (`serve`); 1 = single sequence.
    /// Each slot has its own `max_ctx` KV cache.
    pub slots: usize,
    /// `serve`: batched decoding steps between two pieces (pf-token chunks) of a
    /// prompt in prefill; 0 = a prompt is processed whole while decoding waits
    pub interleave: usize,
    /// process the rest of a prompt (< pf tokens) with M-token steps instead of one
    /// partial prefill chunk (comparison only)
    pub no_pfx: bool,
    /// perplexity evaluation (`nll`): needs the exact output layer on the device
    pub ppl: bool,
    /// with `ppl`: also the KL divergence from a teacher given by its `ppl_k` most
    /// likely tokens per position (`set_teacher`, `nll_kl`); 0 = off
    pub ppl_k: usize,
    /// with `ppl`: keep each chunk's full logits for `teacher_topk` (a teacher engine)
    pub ppl_dump: bool,
    /// int8 tensor-core GEMMs on the prefill path and in wide batched steps: the
    /// activations quantised to int8 per token and group of 32 inputs (w_gs with
    /// low-bit weights), as llama.cpp's MMQ does
    pub pf_i8: bool,
}

impl Default for LlmOptions {
    fn default() -> Self {
        LlmOptions { max_ctx: 8192, nlog: 0, lm: LmMode::TwoStage, tau: 2.0, ms: vec![1, 2, 4, 8, 16], spec: None, pf: 256, kv8: false, kv_bits: 8, kv_rot: false, kv_cb: [0, 0], kv_group: 32, kv_sink: 0, kv_center: false, kv_qscale: false, kv_window: 0, kv_pack: false, w_bits: [0; 4], w_gs: 128, w_uniform: false, w_rot: false, w_signs: false, w_file: None, w_plan: Vec::new(), w_alt: None, calib: 0, w_damp: 0.01, lm_bits: 0, slots: 1, interleave: 1, no_pfx: false, ppl: false, ppl_k: 0, ppl_dump: false, pf_i8: false }
    }
}

const NSPLIT: usize = 64;
pub const MMAX: usize = 16;
/// most slots of batched decoding (above MMAX: wide steps on the prefill GEMMs)
pub const BMAX: usize = 64;

/// Experiment (FPT_W8_V2=1): the int8 prefill GEMM with 128 x 128 blocks, one per SM;
/// its dynamic shared memory (FPT_W8_ST2 stages of FPT_I8_KS k blocks of at most
/// 6912 bytes, at least the 128 x 65 f32 epilogue tile).
fn w8_v2_smem() -> Option<u32> {
    if !std::env::var("FPT_W8_V2").is_ok_and(|v| v == "1") {
        return None;
    }
    let ev = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    Some((ev("FPT_W8_ST2", 3) * ev("FPT_I8_KS", 4) * 6912).max(128 * 65 * 4))
}
const ST_BYTES: usize = 8192;
const ST_TOKS: u64 = 64;
/// start of the batched-decoding slot table in the state block (kept across `begin`)
const ST_BS: usize = 4096;

#[derive(Clone, Debug)]
struct WOffs {
    qkv_qs: usize,
    qkv_d: usize,
    wo_qs: usize,
    wo_d: usize,
    gu_qs: usize,
    gu_d: usize,
    dn_qs: usize,
    dn_d: usize,
    na: usize,
    nf: usize,
    stride: usize,
}

fn al(x: usize) -> usize {
    x.div_ceil(256) * 256
}

impl WOffs {
    fn new(c: &LlmConfig, bits: [u8; 4], gs: usize) -> WOffs {
        let mut i = 0;
        let mut q4 = |rows: usize, k: usize| {
            let b = bits[i] as usize;
            i += 1;
            if b == 0 { (rows * k / 2, rows * k / 32 * 2) } else { (rows * k * b / 8, rows * (k / gs) * 2) }
        };
        let mut o = 0;
        let mut take = |n: usize| {
            let a = o;
            o += al(n);
            a
        };
        let (a, b) = q4(c.nq() + 2 * c.nkv(), c.d);
        let (qkv_qs, qkv_d) = (take(a), take(b));
        let (a, b) = q4(c.d, c.nq());
        let (wo_qs, wo_d) = (take(a), take(b));
        let (a, b) = q4(2 * c.ffn, c.d);
        let (gu_qs, gu_d) = (take(a), take(b));
        let (a, b) = q4(c.d, c.ffn);
        let (dn_qs, dn_d) = (take(a), take(b));
        let na = take(c.d * 4);
        let nf = take(c.d * 4);
        WOffs { qkv_qs, qkv_d, wo_qs, wo_d, gu_qs, gu_d, dn_qs, dn_d, na, nf, stride: o }
    }
}

/// One bit set of a layer plan, four digits 0, 2 or 3 (qkv, wo, gate/up, down; 0 =
/// Q4_0), e.g. "3332".
pub fn parse_bit_set(s: &str) -> Result<[u8; 4], String> {
    let b: Vec<u8> = s.bytes().map(|c| match c {
        b'0' | b'2' | b'3' => Ok(c - b'0'),
        _ => Err(format!("bit set {s}: digits 0, 2 or 3")),
    }).collect::<Result<_, _>>()?;
    b.try_into().map_err(|_| format!("bit set {s}: four digits (qkv, wo, gate/up, down)"))
}

impl LlmOptions {
    /// Bit set (qkv, wo, gate/up, down) of layer l.
    pub fn layer_bits(&self, l: usize) -> [u8; 4] {
        self.w_plan.get(l).copied().unwrap_or(self.w_bits)
    }
}

/// Layer blocks back to back, each laid out (`WOffs`) for its own bit set.
struct Layout {
    offs: Vec<WOffs>,
    base: Vec<usize>,
    total: usize,
}

impl Layout {
    fn new(c: &LlmConfig, sets: &[[u8; 4]], gs: usize) -> Layout {
        let offs: Vec<WOffs> = sets.iter().map(|b| WOffs::new(c, *b, gs)).collect();
        let mut base = Vec::with_capacity(offs.len());
        let mut total = 0;
        for o in &offs {
            base.push(total);
            total += o.stride;
        }
        Layout { offs, base, total }
    }
}

/// Floats of one layer's Hessian sums (calibration): qkv, wo, gate/up, down inputs.
fn hess_len(c: &LlmConfig) -> usize {
    2 * c.d * c.d + c.nq() * c.nq() + c.ffn * c.ffn
}

/// Position of element k of a row in the permuted fp16 activation layout (xp in
/// kernels.rs).
fn xperm(k: usize) -> usize {
    let w = k & 31;
    let (s, kk) = (w >> 4, w & 15);
    let (hi, ww) = (kk >> 3, kk & 7);
    (k & !31) + ((ww >> 1) << 3) + ((s * 2 + hi) << 1) + (ww & 1)
}

/// In-place transpose of a square matrix.
fn transpose_sq(a: &mut [f32], n: usize) {
    const T: usize = 64;
    for bi in (0..n).step_by(T) {
        for bj in (bi..n).step_by(T) {
            for i in bi..(bi + T).min(n) {
                let j0 = if bi == bj { i + 1 } else { bj };
                for j in j0..(bj + T).min(n) {
                    a.swap(i * n + j, j * n + i);
                }
            }
        }
    }
}

/// One layer's block of the weight buffer (layout `WOffs`): its matrices as loaded
/// (Q4_0), or, with `w_rot`, their input dimension block-Hadamard rotated and, with
/// `w_bits`, re-quantised: rounded to nearest, or GPTQ-rounded when `hess` gives the
/// input Hessian of matrix i (0 qkv, 1 wo, 2 gate/up, 3 down; natural order, not
/// rotated).
pub fn layer_block(
    g: &Gguf,
    cfg: &LlmConfig,
    opts: &LlmOptions,
    l: usize,
    hess: Option<&mut dyn FnMut(usize) -> Result<Vec<f32>, String>>,
) -> Result<Vec<u8>, String> {
    Ok(layer_blocks(g, cfg, opts, l, hess, &[opts.w_bits])?.pop().unwrap())
}

/// Matrix i of a layer (0 qkv, 1 wo, 2 gate/up, 3 down): (rows, inputs).
fn mat_dims(c: &LlmConfig, i: usize) -> (usize, usize) {
    [(c.nq() + 2 * c.nkv(), c.d), (c.d, c.nq()), (2 * c.ffn, c.d), (c.d, c.ffn)][i]
}

impl WOffs {
    /// (codes, scales) offsets of matrix i
    fn mat(&self, i: usize) -> (usize, usize) {
        [(self.qkv_qs, self.qkv_d), (self.wo_qs, self.wo_d), (self.gu_qs, self.gu_d), (self.dn_qs, self.dn_d)][i]
    }
}

/// (codes, scales) bytes of a matrix of `rows` x `k` at `bits` (0: Q4_0).
fn mat_bytes(rows: usize, k: usize, bits: u8, gs: usize) -> (usize, usize) {
    if bits == 0 { (rows * k / 2, rows * k / 32 * 2) } else { (rows * k * bits as usize / 8, rows * (k / gs) * 2) }
}

/// `layer_block` for several bit sets at once (one block each): every matrix is
/// loaded, rotated and (with `hess`) factored once, then rounded at each bit width.
pub fn layer_blocks(
    g: &Gguf,
    cfg: &LlmConfig,
    opts: &LlmOptions,
    l: usize,
    mut hess: Option<&mut dyn FnMut(usize) -> Result<Vec<f32>, String>>,
    sets: &[[u8; 4]],
) -> Result<Vec<Vec<u8>>, String> {
    let wos: Vec<WOffs> = sets.iter().map(|b| WOffs::new(cfg, *b, opts.w_gs)).collect();
    let mut blks: Vec<Vec<u8>> = wos.iter().map(|w| vec![0u8; w.stride]).collect();
    let t = |s: &str| g.need(&format!("blk.{l}.{s}.weight"));
    let (nq, nkv, d) = (cfg.nq(), cfg.nkv(), cfg.d);
    let put = |blk: &mut [u8], m: &Q4Mat, (qs_off, d_off): (usize, usize)| {
        let (qs, sd) = m.to_mma();
        blk[qs_off..qs_off + qs.len()].copy_from_slice(&qs);
        blk[d_off..d_off + sd.len() * 2].copy_from_slice(as_bytes(&sd));
    };
    let put_wq = |blk: &mut [u8], q: &model::WqMat, (qs_off, d_off): (usize, usize)| {
        let (words, sd) = q.to_mma();
        blk[qs_off..qs_off + words.len() * 4].copy_from_slice(as_bytes(&words));
        blk[d_off..d_off + sd.len() * 2].copy_from_slice(as_bytes(&sd));
    };
    let (tq, tk, tv) = (t("attn_q")?, t("attn_k")?, t("attn_v")?);
    let offs = [0, nq, nq + nkv];
    for wi in 0..4 {
        let m = match wi {
            0 => model::load_q4(g, &[tq, tk, tv], |ti, r| offs[ti] + r)?,
            1 => model::load_q4(g, &[t("attn_output")?], |_, r| r)?,
            2 => model::load_q4(g, &[t("ffn_gate")?, t("ffn_up")?], |ti, r| 2 * r + ti)?,
            _ => model::load_q4(g, &[t("ffn_down")?], |_, r| r)?,
        };
        if !opts.w_rot && sets.iter().all(|b| b[wi] == 0) {
            for (blk, wo) in blks.iter_mut().zip(&wos) {
                put(blk, &m, wo.mat(wi));
            }
            continue;
        }
        let (rows, k) = (m.rows, m.k);
        let mut w = m.to_f32();
        drop(m);
        if opts.w_rot {
            model::rotate_rows(&mut w, k, opts.w_signs);
        }
        if sets.iter().any(|b| b[wi] == 0) {
            let mut q = Q4Mat::new(rows, k);
            for r in 0..rows {
                q.put_f32_row(r, &w[r * k..(r + 1) * k]);
            }
            for ((blk, wo), b) in blks.iter_mut().zip(&wos).zip(sets) {
                if b[wi] == 0 {
                    put(blk, &q, wo.mat(wi));
                }
            }
        }
        let mut lows: Vec<u8> = sets.iter().map(|b| b[wi]).filter(|&b| b > 0).collect();
        lows.sort_unstable();
        lows.dedup();
        if lows.is_empty() {
            continue;
        }
        // GPTQ: one factorisation for all the bit widths
        let fb = match hess.as_mut() {
            Some(hf) => {
                let mut h = hf(wi)?;
                if opts.w_rot {
                    // R H R (R symmetric): rows, transpose, rows
                    model::rotate_rows(&mut h, k, opts.w_signs);
                    transpose_sq(&mut h, k);
                    model::rotate_rows(&mut h, k, opts.w_signs);
                }
                // FPT_GPTQ_CHECK: output error weighted by H, round to nearest vs GPTQ
                // (relative to tr(W H W^T); the wo matrix only)
                let check = (std::env::var("FPT_GPTQ_CHECK").is_ok() && wi == 1).then(|| h.clone());
                let t0 = Instant::now();
                let (u, dead) = gptq::feedback(h, k, opts.w_damp)?;
                if std::env::var("FPT_GPTQ_LOG").is_ok() {
                    eprintln!("  layer {l} matrix {wi} ({rows} x {k}): factor {:.1} s", t0.elapsed().as_secs_f64());
                }
                Some((u, dead, check))
            }
            None => None,
        };
        for &bits in &lows {
            let cb = model::wq_codebook(bits as u32, opts.w_uniform);
            let t1 = Instant::now();
            let q = match &fb {
                Some((u, dead, check)) => {
                    let q = gptq::quantize(w.clone(), rows, k, u, dead, bits as u32, opts.w_gs, &cb);
                    if let Some(h0) = check {
                        let rtn = model::WqMat::rtn(&w, rows, k, bits as u32, opts.w_gs, &cb);
                        let zero = model::WqMat { rows, k, bits: bits as u32, gs: opts.w_gs, codes: vec![0; rows * k], scales: vec![0; rows * (k / opts.w_gs)] };
                        let base = gptq::weighted_error(&w, &zero, &cb, h0);
                        eprintln!(
                            "  layer {l} wo {bits} bits: weighted error round-to-nearest {:.4e}, gptq {:.4e} (relative to |W|_H)",
                            gptq::weighted_error(&w, &rtn, &cb, h0) / base,
                            gptq::weighted_error(&w, &q, &cb, h0) / base
                        );
                    }
                    q
                }
                None => model::WqMat::rtn(&w, rows, k, bits as u32, opts.w_gs, &cb),
            };
            if std::env::var("FPT_GPTQ_LOG").is_ok() {
                eprintln!("  layer {l} matrix {wi}: {bits} bits rounded in {:.1} s", t1.elapsed().as_secs_f64());
            }
            for ((blk, wo), b) in blks.iter_mut().zip(&wos).zip(sets) {
                if b[wi] == bits {
                    put_wq(blk, &q, wo.mat(wi));
                }
            }
        }
    }
    let na = model::load_f32(g, t("attn_norm")?)?;
    let nf = model::load_f32(g, t("ffn_norm")?)?;
    for (blk, wo) in blks.iter_mut().zip(&wos) {
        blk[wo.na..wo.na + d * 4].copy_from_slice(as_bytes(&na));
        blk[wo.nf..wo.nf + d * 4].copy_from_slice(as_bytes(&nf));
    }
    Ok(blks)
}

/// A layer block of bit set `target` assembled from blocks of other bit sets (same
/// group size and rotation): matrix i is copied from a source whose bits[i] matches.
pub fn mix_block(cfg: &LlmConfig, gs: usize, target: [u8; 4], srcs: &[([u8; 4], &[u8])]) -> Result<Vec<u8>, String> {
    let wt = WOffs::new(cfg, target, gs);
    let mut blk = vec![0u8; wt.stride];
    for i in 0..4 {
        let (bits, src) = srcs.iter().find(|(b, _)| b[i] == target[i]).ok_or(format!("no source with {} bits for matrix {i}", target[i]))?;
        let ws = WOffs::new(cfg, *bits, gs);
        let (rows, k) = mat_dims(cfg, i);
        let (nqs, nd) = mat_bytes(rows, k, target[i], gs);
        let ((tq, td), (sq, sd)) = (wt.mat(i), ws.mat(i));
        blk[tq..tq + nqs].copy_from_slice(&src[sq..sq + nqs]);
        blk[td..td + nd].copy_from_slice(&src[sd..sd + nd]);
    }
    let (b0, s0) = (srcs[0].0, srcs[0].1);
    let w0 = WOffs::new(cfg, b0, gs);
    let d = cfg.d;
    blk[wt.na..wt.na + d * 4].copy_from_slice(&s0[w0.na..w0.na + d * 4]);
    blk[wt.nf..wt.nf + d * 4].copy_from_slice(&s0[w0.nf..w0.nf + d * 4]);
    Ok(blk)
}

/// Byte offsets in a layer block: (codes, scales) of matrices 0..4 (qkv, wo,
/// gate/up interleaved, down), the attention norm and the ffn norm (f32).
pub fn block_offsets(cfg: &LlmConfig, bits: [u8; 4], gs: usize) -> ([(usize, usize); 4], usize, usize) {
    let w = WOffs::new(cfg, bits, gs);
    ([w.mat(0), w.mat(1), w.mat(2), w.mat(3)], w.na, w.nf)
}

/// (rows, inputs) of matrix i of a layer block.
pub fn block_matrix_dims(cfg: &LlmConfig, i: usize) -> (usize, usize) {
    mat_dims(cfg, i)
}

/// Bytes before the first layer block of a quantised weight file.
pub const WQ_HEADER_BYTES: usize = WQ_HDR;

/// Bytes of one layer block for these matrix bit widths.
pub fn layer_stride(cfg: &LlmConfig, bits: [u8; 4], gs: usize) -> usize {
    WOffs::new(cfg, bits, gs).stride
}

/// Header of a quantised weight file (`fpt-llm quantize`): one text line in the first
/// 4096 bytes, then the layer blocks in order.  FPTQ1: every layer has the bit set
/// `bits` (blocks of `stride` bytes); FPTQ2 (`fpt-llm wq-mix --plan`): layer l has the
/// bit set `plan[l]`, each block laid out for its own set (`layer_span`).
#[derive(Clone, Debug, PartialEq)]
pub struct WqHeader {
    pub bits: [u8; 4],
    /// per-layer bit sets (FPTQ2); empty for FPTQ1
    pub plan: Vec<[u8; 4]>,
    pub gs: usize,
    pub uniform: bool,
    pub rot: bool,
    pub signs: bool,
    pub stride: usize,
    pub layers: usize,
}
const WQ_HDR: usize = 4096;

impl WqHeader {
    pub fn for_opts(cfg: &LlmConfig, opts: &LlmOptions) -> WqHeader {
        let plan = opts.w_plan.clone();
        let stride = if plan.is_empty() { WOffs::new(cfg, opts.w_bits, opts.w_gs).stride } else { 0 };
        WqHeader { bits: opts.w_bits, plan, gs: opts.w_gs, uniform: opts.w_uniform, rot: opts.w_rot, signs: opts.w_signs, stride, layers: cfg.n_layer }
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let b = self.bits;
        let plan = if self.plan.is_empty() {
            String::new()
        } else {
            format!(" plan={}", self.plan.iter().map(|s| s.iter().map(|x| x.to_string()).collect::<String>()).collect::<Vec<_>>().join(","))
        };
        let line = format!(
            "FPTQ{} bits={},{},{},{}{plan} gs={} uniform={} rot={} signs={} stride={} layers={}\n",
            if self.plan.is_empty() { 1 } else { 2 },
            b[0], b[1], b[2], b[3], self.gs, self.uniform as u8, self.rot as u8, self.signs as u8, self.stride, self.layers
        );
        assert!(line.len() < WQ_HDR, "weight file header too long");
        let mut v = line.into_bytes();
        v.resize(WQ_HDR, 0);
        v
    }
    /// Bit set of layer l.
    pub fn layer_bits(&self, l: usize) -> [u8; 4] {
        self.plan.get(l).copied().unwrap_or(self.bits)
    }
    /// (file offset, bytes) of the block of layer l.
    pub fn layer_span(&self, cfg: &LlmConfig, l: usize) -> (usize, usize) {
        if self.plan.is_empty() {
            return (WQ_HDR + l * self.stride, self.stride);
        }
        let lay = Layout::new(cfg, &self.plan, self.gs);
        (WQ_HDR + lay.base[l], lay.offs[l].stride)
    }
    /// Bytes of all layer blocks.
    pub fn layers_bytes(&self, cfg: &LlmConfig) -> usize {
        if self.plan.is_empty() { self.stride * self.layers } else { Layout::new(cfg, &self.plan, self.gs).total }
    }
    /// Sets the weight options an engine needs for this file.
    pub fn apply(&self, opts: &mut LlmOptions, path: &str) {
        opts.w_bits = self.bits;
        opts.w_gs = self.gs;
        opts.w_uniform = self.uniform;
        opts.w_rot = self.rot;
        opts.w_signs = self.signs;
        opts.w_plan = self.plan.clone();
        opts.w_file = Some(path.to_string());
    }
}

pub fn read_wq_header(path: &str) -> Result<WqHeader, String> {
    open_wq(path).map(|(h, _)| h)
}

pub fn open_wq(path: &str) -> Result<(WqHeader, std::fs::File), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut b = vec![0u8; WQ_HDR];
    std::io::Read::read_exact(&mut f, &mut b).map_err(|e| format!("{path}: {e}"))?;
    let line = String::from_utf8_lossy(&b[..b.iter().position(|&c| c == b'\n').unwrap_or(0)]).to_string();
    let mut it = line.split_whitespace();
    let v2 = match it.next() {
        Some("FPTQ1") => false,
        Some("FPTQ2") => true,
        _ => return Err(format!("{path}: not a quantised weight file")),
    };
    let mut h = WqHeader { bits: [0; 4], plan: Vec::new(), gs: 0, uniform: false, rot: false, signs: false, stride: 0, layers: 0 };
    for kv in it {
        let (k, v) = kv.split_once('=').ok_or("bad header")?;
        let num = |v: &str| v.parse::<usize>().map_err(|e| format!("header {k}: {e}"));
        match k {
            "bits" => {
                let v: Vec<u8> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                h.bits = v.try_into().map_err(|_| "header bits")?;
            }
            "plan" => {
                for s in v.split(',') {
                    h.plan.push(parse_bit_set(s).map_err(|e| format!("{path}: header plan: {e}"))?);
                }
            }
            "gs" => h.gs = num(v)?,
            "uniform" => h.uniform = num(v)? != 0,
            "rot" => h.rot = num(v)? != 0,
            "signs" => h.signs = num(v)? != 0,
            "stride" => h.stride = num(v)?,
            "layers" => h.layers = num(v)?,
            _ => {}
        }
    }
    if v2 != !h.plan.is_empty() || v2 && h.plan.len() != h.layers {
        return Err(format!("{path}: bad layer plan in the header"));
    }
    if h.gs == 0 || h.layers == 0 || h.bits.iter().any(|&b| b != 0 && b != 2 && b != 3) {
        return Err(format!("{path}: bad header (group size, layers or bits)"));
    }
    Ok((h, f))
}

pub struct GenStats {
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    /// decode steps executed after the first token (>= new_tokens - 1: the device
    /// runs ahead in batches and may pass a stop token)
    pub decode_steps: usize,
    /// wall time from the first launch to the first generated token being available
    pub ttft_ms: f64,
    /// wall time of the generation phase (after the first token)
    pub decode_ms: f64,
}

/// One request of `serve`.
#[derive(Clone, Debug)]
pub struct ServeRec {
    /// index in the order of service (request list index = req % list length)
    pub req: usize,
    pub prompt: usize,
    /// tokens generated (the first comes from the prompt step)
    pub generated: usize,
    /// all `max_new` tokens generated (false: cut off at the deadline)
    pub done: bool,
    /// prompt processing time: the first token is ready after it
    pub prefill_ms: f64,
    /// seconds since the start of `serve`
    pub start_s: f64,
    pub end_s: f64,
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct ServeStats {
    pub prefill_ms: f64,
    pub prompt_tokens: usize,
    pub decode_ms: f64,
    /// batched steps, and tokens they produced (active slots per step, summed)
    pub steps: usize,
    pub slot_steps: usize,
    /// time between consecutive tokens of a sequence (ms), every decoded token
    pub gaps_ms: Vec<f32>,
}

pub struct LlmEngine {
    pub cfg: LlmConfig,
    pub opts: LlmOptions,
    gpu: &'static Gpu,
    module: Handle,
    pub(crate) stream: Handle,
    wbuf: CUdeviceptr,
    rbuf: CUdeviceptr,
    host_emb: *mut c_void,
    host_lm: *mut c_void,
    pub lm_mode: LmMode,
    graphs: Vec<StepGraph>,
    /// prefill chunk (0 = disabled)
    pub pf: usize,
    /// int8 prefill GEMMs (k_q8 before each)
    pf_i8: bool,
    pub(crate) st: CUdeviceptr,
    prompt: CUdeviceptr,
    pub(crate) outb: CUdeviceptr,
    /// per-slot output rings of batched decoding
    bout: CUdeviceptr,
    nll_buf: CUdeviceptr,
    /// teacher KL buffers (see `ppl_k`, `ppl_dump`)
    tk_idx: CUdeviceptr,
    tk_lp: CUdeviceptr,
    tk_tail: CUdeviceptr,
    kl_buf: CUdeviceptr,
    ppl_log: CUdeviceptr,
    /// positions of the teacher last given to `set_teacher`
    tk_len: std::cell::Cell<usize>,
    kmu: CUdeviceptr,
    ksum: CUdeviceptr,
    kscl: CUdeviceptr,
    logits: CUdeviceptr,
    /// Hessian sums of `calib` layers (0: none)
    hacc: CUdeviceptr,
    /// (offset in wbuf, layout) of each layer block, the bit sets, the address table
    /// of the kernels (WTAB; unused when every layer has one layout)
    wlay: Vec<(usize, WOffs)>,
    wsets: Vec<[u8; 4]>,
    wtab: CUdeviceptr,
    /// alternative weights (`w_alt`): device copy, its bit set and block layout
    abuf: CUdeviceptr,
    alt: Option<([u8; 4], WOffs)>,
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    /// all device allocations: weights + runtime buffers (cache, activations) +
    /// calibration sums
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub load_ms: f64,
    pub compile_ms: f64,
    pub kernels_per_step: usize,
}

unsafe impl Send for LlmEngine {}

/// Host to device copy, complete on return: from pageable memory cuMemcpyHtoD may
/// return before the DMA lands, and work on a non-blocking stream does not wait for it.
fn upload(cu: &cuda::Cuda, dst: CUdeviceptr, src: &[u8]) -> Result<(), String> {
    ck(cu, unsafe { (cu.cuMemcpyHtoD_v2)(dst, src.as_ptr() as *const c_void, src.len()) }, "cuMemcpyHtoD")?;
    ck(cu, unsafe { (cu.cuCtxSynchronize)() }, "cuCtxSynchronize")
}

/// Orthonormal Walsh-Hadamard transform (natural order), as the kernels' fwht_warp.
fn fwht(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= s);
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

struct Kern {
    name: &'static str,
    f: Handle,
    grid: (u32, u32),
    block: u32,
    args: Vec<i32>,
    smem: u32,
}

struct StepGraph {
    name: String,
    graph: Handle,
    exec: Handle,
    /// the captured kernels (FPT_NOGRAPH: launched one by one, synchronising after each)
    kerns: Vec<Kern>,
}

/// Which tokens of a step run the final norm + output head.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Head {
    None,
    Last,
    All,
}

impl LlmEngine {
    pub fn load(path: &str, opts: &LlmOptions) -> Result<LlmEngine, String> {
        // positions per sequence rounded up to 64: every per-head row block (cache
        // rows, scales, block offsets) then starts 16-byte aligned for the tile loads
        let opts = &LlmOptions { max_ctx: opts.max_ctx.div_ceil(64) * 64, ..opts.clone() };
        let t0 = Instant::now();
        let gpu = cuda::gpu()?;
        gpu.bind()?;
        let cu = &gpu.cu;
        let g = Gguf::open(path)?;
        let cfg = LlmConfig::from_gguf(&g)?;
        if cfg.hd != 128 && cfg.hd != 64 {
            return Err(format!("head dim {} not supported", cfg.hd));
        }
        if cfg.n_head % cfg.n_kv != 0 || cfg.n_head / cfg.n_kv > 8 {
            return Err("unsupported GQA grouping".into());
        }
        if !opts.w_plan.is_empty() && (opts.w_plan.len() != cfg.n_layer || opts.w_file.is_none()) {
            return Err(format!("a layer plan needs one bit set per layer ({}) and a weight file", cfg.n_layer));
        }
        let sets: Vec<[u8; 4]> = (0..cfg.n_layer).map(|l| opts.layer_bits(l)).collect();
        // the alternative weight file (`use_alt`)
        let alt = match &opts.w_alt {
            Some(p) => {
                let (h, f) = open_wq(p)?;
                if !h.plan.is_empty() || h.layers != cfg.n_layer || h.gs != opts.w_gs || h.uniform != opts.w_uniform || h.rot != opts.w_rot || h.signs != opts.w_signs {
                    return Err(format!("{p}: alternative weights need one bit set and the options of the main weights"));
                }
                Some((h, f))
            }
            None => None,
        };
        let all_bits: Vec<u8> = sets.iter().chain(alt.iter().map(|(h, _)| &h.bits)).flatten().copied().collect();
        if all_bits.iter().any(|&b| b != 0 && b != 2 && b != 3) || (all_bits.iter().any(|&b| b > 0) && (opts.w_gs % 32 != 0 || cfg.d % opts.w_gs != 0 || cfg.ffn % opts.w_gs != 0 || cfg.nq() % opts.w_gs != 0)) {
            return Err(format!("weight bits {:?} (0, 2, 3) / scale group {} (a multiple of 32 dividing the dims)", opts.w_bits, opts.w_gs));
        }
        let lay = Layout::new(&cfg, &sets, opts.w_gs);
        let wo = &lay.offs[0];
        // one layout for every layer: addresses are compile-time arithmetic; otherwise
        // the kernels read them (and the bit widths) from a table (WTAB)
        let wt_uniform = alt.is_none() && sets.iter().all(|s| *s == sets[0]);
        let (d, v) = (cfg.d, cfg.vocab);
        // ---- output layer + embedding placement ----
        let lm_mode = if cfg.tied_output { LmMode::Q4 } else { opts.lm };
        let lm_q4 = lm_mode != LmMode::Exact;
        let lmb = if lm_q4 { opts.lm_bits as usize } else { 0 };
        if lmb != 0 && (lmb != 2 && lmb != 3 || cfg.tied_output || v % 32 != 0 || d % opts.w_gs != 0) {
            return Err("low-bit output layer: 2 or 3 bits, untied output layer, vocabulary a multiple of 32".into());
        }
        let lm_qsb = if lmb > 0 { v * d * lmb / 8 } else { v * d / 2 };
        let lm_bytes = if lm_q4 { al(lm_qsb) + al(if lmb > 0 { v * (d / opts.w_gs) * 2 } else { v * d / 32 * 2 }) } else { al(v * d * 2) };
        let layers_bytes = lay.total;
        let out_norm_off = layers_bytes;
        let lm_off = out_norm_off + al(d * 4);
        let weight_bytes = lm_off + lm_bytes;
        let mut wbuf: CUdeviceptr = 0;
        ck(cu, unsafe { (cu.cuMemAlloc_v2)(&mut wbuf, weight_bytes) }, "cuMemAlloc(weights)")?;

        // ---- runtime buffers ----
        let (nq, nkv, ffn, h) = (cfg.nq(), cfg.nkv(), cfg.ffn, cfg.n_head);
        let mut roff = 0usize;
        let mut take = |n: usize| {
            let a = roff;
            roff += al(n);
            a
        };
        let o_st = take(ST_BYTES);
        let o_wtab = take(cfg.n_layer * 14 * 8);
        let pf = if opts.pf > 0 && (nq + 2 * nkv) % 128 == 0 && d % 128 == 0 && ffn % 128 == 0 && nq % 256 == 0 {
            opts.pf.div_ceil(64) * 64
        } else {
            0
        };
        let slots = opts.slots.max(1);
        // rows of a step: tokens of a prefill chunk, of a plain step, or slots
        let mbuf = MMAX.max(pf).max(slots);
        let prows = MMAX.max(slots);
        let o_x = take(mbuf * d * 4);
        let o_xn = take(mbuf * d * 4);
        let o_qb = take(mbuf * nq * 4);
        let o_xh = take(mbuf * d * 2);
        let o_aoh = take(mbuf * nq * 2);
        let o_hbh = take(mbuf * ffn * 2);
        let o_part = take(NSPLIT * prows * h * (cfg.hd + 2) * 4);
        // int8 prefill GEMMs: a chunk's int8 activations and their scales (one per
        // token and group of 32 inputs, at most)
        let pf_i8 = pf > 0 && opts.pf_i8;
        let kmax = d.max(nq).max(ffn);
        // (rows: a chunk or a wide step's slots; the scales' row stride is PF, which is
        // >= 64 = BMAX)
        let o_xqb = take(if pf_i8 { mbuf * kmax } else { 4 });
        let o_xqs = take(if pf_i8 { kmax / 32 * pf * 4 } else { 4 });
        if slots > BMAX || slots * cfg.n_kv > 512 {
            return Err(format!("{slots} slots: at most {BMAX} and slots x kv heads <= 512"));
        }
        if slots > MMAX && (pf == 0 || lm_mode != LmMode::TwoStage || v % 128 != 0 || opts.spec.is_some()) {
            return Err(format!("{slots} slots (more than {MMAX}) need the prefill path, the two-stage output head, a vocabulary multiple of 128 and no draft model"));
        }
        let o_prompt = take(opts.max_ctx * 4);
        let o_bout = take(slots * opts.max_ctx * 4);
        let ppl = opts.ppl && pf > 0;
        if opts.ppl && (!ppl || lm_mode != LmMode::Exact || cfg.tied_output) {
            return Err("perplexity evaluation needs the prefill path, --lm exact and an untied output layer".into());
        }
        let kv_rot = opts.kv_rot && opts.kv8;
        if kv_rot && (opts.kv_group % 32 != 0 || cfg.hd % opts.kv_group != 0 || opts.kv_cb.iter().any(|&c| c > 7)) {
            return Err("bad rotated cache format".into());
        }
        let o_kvst = take(if kv_rot { mbuf * 2 * nkv * 4 } else { 4 });
        let kv_center = kv_rot && opts.kv_center;
        let o_kmu = take(if kv_center { cfg.n_layer * 2 * nkv * 4 } else { 4 });
        let o_ksum = take(if kv_center { cfg.n_layer * 4 * nkv * 4 } else { 4 });
        let o_kscl = take(if kv_center { cfg.n_layer * nkv * 4 } else { 4 });
        let o_nll = take(if ppl { opts.max_ctx * 4 } else { 4 });
        let o_pplpart = take(if ppl { v.div_ceil(128) * pf * 8 } else { 8 });
        let o_ppltgt = take(if ppl { pf * 4 } else { 4 });
        // teacher KL: the teacher's top-k token ids, log-probabilities and the log of
        // its remaining mass per position, the student logits at those ids per chunk
        // token, and the KL per position; teacher mode: a chunk's logits
        let pk = if ppl { opts.ppl_k } else { 0 };
        let o_tkidx = take((opts.max_ctx * pk * 4).max(4));
        let o_tklp = take((opts.max_ctx * pk * 4).max(4));
        let o_tktail = take(if pk > 0 { opts.max_ctx * 4 } else { 4 });
        let o_pplstu = take((pf * pk * 4).max(4));
        let o_pplrest = take(if pk > 0 { v.div_ceil(128) * pf * 4 } else { 4 });
        let o_klb = take(if pk > 0 { opts.max_ctx * 4 } else { 4 });
        let dump = ppl && opts.ppl_dump;
        let o_ppllog = take(if dump { pf * v * 4 } else { 4 });
        let o_out = take(opts.max_ctx * 4);
        let o_log = take(opts.nlog.max(1) * v * 4);
        let o_lga = take(prows * v * 4);
        if opts.kv8 && cfg.hd % 32 != 0 {
            return Err(format!("int8 KV cache needs a head dim multiple of 32 (got {})", cfg.hd));
        }
        let kv_pack = kv_rot && opts.kv_pack;
        let cb_bits = |c: u8| match c {
            4 | 5 => 3usize,
            6 | 7 => 2,
            _ => 0,
        };
        let (kbits, vbits) = (cb_bits(opts.kv_cb[0]), cb_bits(opts.kv_cb[1]));
        const RROWS: usize = 576;
        if opts.kv_pack {
            if !kv_pack || kbits == 0 || vbits == 0 || opts.kv_center || opts.kv_group < 32 || cfg.hd % opts.kv_group != 0 {
                return Err("packed cache: needs --kv-rot, 2/3-bit codebooks for k and v, a scale group dividing the head dim".into());
            }
            if opts.kv_window < MMAX || opts.kv_window + 63 + pf.max(MMAX) > 512 || (cfg.hd != 64 && cfg.hd != 128) {
                return Err(format!("packed cache: window {} must be >= {MMAX} and window + 63 + prefill chunk <= 512; head dim 64 or 128", opts.kv_window));
            }
        }
        let kv_each = cfg.n_layer * cfg.n_kv * opts.max_ctx * cfg.hd * if opts.kv8 { 1 } else { 2 };
        // int8 cache: fp16 scales, one per (layer, kv head, position, 32 dims); the
        // 256-byte tails keep the 16-byte tile loads past the last position in bounds
        let ksc_each = if opts.kv8 { cfg.n_layer * cfg.n_kv * opts.max_ctx * (cfg.hd / 32) * 2 + 256 } else { 0 };
        // packed cache: codes / scales per slot, int8 ring rows, offsets
        let rows = cfg.n_layer * cfg.n_kv * opts.max_ctx;
        let (krb, vrb, nsg) = (kbits * cfg.hd / 8, vbits * cfg.hd / 8, cfg.hd / opts.kv_group.max(1));
        let rg_each = cfg.n_layer * cfg.n_kv * RROWS * cfg.hd;
        let rgs_each = cfg.n_layer * cfg.n_kv * RROWS * (cfg.hd / 32) * 2;
        let (kc_each, vc_each, sc_each) = if kv_pack { (rows * krb, rows * vrb, rows * nsg * 2) } else { (kv_each, kv_each, ksc_each) };
        let o_kc = take(slots * kc_each + 256);
        let o_vc = take(slots * vc_each + 256);
        let o_ks = take((slots * sc_each).max(1));
        let o_vs = take((slots * sc_each).max(1));
        let ring = if kv_pack { slots } else { 0 };
        let o_krg = take((ring * rg_each).max(1));
        let o_vrg = take((ring * rg_each).max(1));
        let o_krgs = take((ring * rgs_each).max(1));
        let o_vrgs = take((ring * rgs_each).max(1));
        // key block offsets: one fp16 head vector per 64 positions
        let mblk = opts.max_ctx / 64 + 1;
        let mb_each = cfg.n_layer * cfg.n_kv * mblk * cfg.hd * 2;
        let o_kmb = take((ring * mb_each).max(4));
        let rbytes = roff;
        let mut rbuf: CUdeviceptr = 0;
        if let Err(e) = ck(cu, unsafe { (cu.cuMemAlloc_v2)(&mut rbuf, rbytes) }, "cuMemAlloc(runtime)") {
            unsafe { (cu.cuMemFree_v2)(wbuf) };
            return Err(e);
        }
        ck(cu, unsafe { (cu.cuMemsetD8_v2)(rbuf, 0, rbytes) }, "cuMemset")?;
        let mut hacc: CUdeviceptr = 0;
        if opts.calib > 0 {
            if d % 128 != 0 || nq % 128 != 0 || ffn % 128 != 0 || pf == 0 {
                return Err("calibration needs dims that are multiples of 128 and prefill".into());
            }
            ck(cu, unsafe { (cu.cuMemAlloc_v2)(&mut hacc, opts.calib * hess_len(&cfg) * 4) }, "cuMemAlloc(hessians)")?;
        }

        let mut eng = LlmEngine {
            cfg: cfg.clone(),
            opts: opts.clone(),
            gpu,
            module: std::ptr::null_mut(),
            stream: std::ptr::null_mut(),
            wbuf,
            rbuf,
            host_emb: std::ptr::null_mut(),
            host_lm: std::ptr::null_mut(),
            lm_mode,
            graphs: Vec::new(),
            pf: 0,
            pf_i8,
            st: rbuf + o_st as u64,
            prompt: rbuf + o_prompt as u64,
            outb: rbuf + o_out as u64,
            logits: rbuf + o_log as u64,
            weight_bytes,
            kv_bytes: slots * (kc_each + vc_each + 2 * sc_each) + ring * (2 * rg_each + 2 * rgs_each + mb_each),
            bout: rbuf + o_bout as u64,
            nll_buf: rbuf + o_nll as u64,
            tk_idx: rbuf + o_tkidx as u64,
            tk_lp: rbuf + o_tklp as u64,
            tk_tail: rbuf + o_tktail as u64,
            kl_buf: rbuf + o_klb as u64,
            ppl_log: rbuf + o_ppllog as u64,
            tk_len: std::cell::Cell::new(usize::MAX),
            kmu: rbuf + o_kmu as u64,
            ksum: rbuf + o_ksum as u64,
            kscl: rbuf + o_kscl as u64,
            hacc,
            wlay: Vec::new(),
            wsets: Vec::new(),
            wtab: 0,
            abuf: 0,
            alt: None,
            device_bytes: weight_bytes + rbytes + if opts.calib > 0 { opts.calib * hess_len(&cfg) * 4 } else { 0 },
            host_bytes: 0,
            load_ms: 0.0,
            compile_ms: 0.0,
            kernels_per_step: 0,
        };

        // ---- weights: per layer ----
        let mut wfile = match &opts.w_file {
            Some(p) => {
                let (hdr, f) = open_wq(p)?;
                if hdr.layers_bytes(&cfg) != lay.total || hdr.layers != cfg.n_layer || hdr.bits != opts.w_bits || hdr.plan != opts.w_plan || hdr.gs != opts.w_gs || hdr.uniform != opts.w_uniform || hdr.rot != opts.w_rot || hdr.signs != opts.w_signs {
                    return Err(format!("{p}: quantised for other options (set them from its header)"));
                }
                Some(f)
            }
            None => None,
        };
        for l in 0..cfg.n_layer {
            let blk = match wfile.as_mut() {
                Some(f) => {
                    let mut b = vec![0u8; lay.offs[l].stride];
                    std::io::Read::read_exact(f, &mut b).map_err(|e| format!("weight file: {e}"))?;
                    b
                }
                None => layer_block(&g, &cfg, opts, l, None)?,
            };
            upload(cu, wbuf + lay.base[l] as u64, &blk)?;
        }
        if let Some((h, mut f)) = alt {
            let ao = WOffs::new(&cfg, h.bits, h.gs);
            ck(cu, unsafe { (cu.cuMemAlloc_v2)(&mut eng.abuf, ao.stride * cfg.n_layer) }, "cuMemAlloc(alternative weights)")?;
            eng.device_bytes += ao.stride * cfg.n_layer;
            for l in 0..cfg.n_layer {
                let mut b = vec![0u8; ao.stride];
                std::io::Read::read_exact(&mut f, &mut b).map_err(|e| format!("alternative weight file: {e}"))?;
                upload(cu, eng.abuf + (l * ao.stride) as u64, &b)?;
            }
            eng.alt = Some((h.bits, ao));
        }
        eng.wlay = lay.offs.iter().zip(&lay.base).map(|(o, &b)| (b, o.clone())).collect();
        eng.wsets = sets.clone();
        eng.wtab = rbuf + o_wtab as u64;
        // the kernels' table (WTAB): every matrix from the main weights, the norms
        {
            let nl = cfg.n_layer;
            let mut t = vec![0u64; 14 * nl];
            for (l, (b, o)) in eng.wlay.iter().enumerate() {
                let base = wbuf + *b as u64;
                for i in 0..4 {
                    let (q, s) = o.mat(i);
                    t[l * 4 + i] = base + q as u64;
                    t[(nl + l) * 4 + i] = base + s as u64;
                    t[(2 * nl + l) * 4 + i] = sets[l][i] as u64;
                }
                t[12 * nl + l] = base + o.na as u64;
                t[13 * nl + l] = base + o.nf as u64;
            }
            upload(cu, eng.wtab, as_bytes(&t))?;
        }
        let onorm = model::load_f32(&g, g.need("output_norm.weight")?)?;
        upload(cu, wbuf + out_norm_off as u64, as_bytes(&onorm))?;
        let lm_t = g.tensor("output.weight").unwrap_or(g.need("token_embd.weight")?);
        let (lm_qs, lm_sd) = (wbuf + lm_off as u64, wbuf + (lm_off + al(lm_qsb)) as u64);
        let mut lm_w = wbuf + lm_off as u64;
        if lm_q4 && lmb > 0 {
            let mut w: Vec<f32> = model::load_f16(&g, lm_t)?.into_iter().map(super::gguf::f16_to_f32).collect();
            model::rotate_rows(&mut w, d, opts.w_signs);
            let q = model::WqMat::rtn(&w, v, d, lmb as u32, opts.w_gs, &model::wq_codebook(lmb as u32, opts.w_uniform));
            drop(w);
            let (words, sd) = q.to_mma();
            upload(cu, lm_qs, as_bytes(&words))?;
            upload(cu, lm_sd, as_bytes(&sd))?;
        } else if lm_q4 {
            let (qs, sd) = model::load_q4(&g, &[lm_t], |_, r| r)?.to_mma();
            upload(cu, lm_qs, &qs)?;
            upload(cu, lm_sd, as_bytes(&sd))?;
        }
        if lm_mode == LmMode::TwoStage {
            // exact rows in pinned host memory, read by the device through UVA
            let n = v * d * 2;
            let mut p: *mut c_void = std::ptr::null_mut();
            ck(cu, unsafe { (cu.cuMemAllocHost_v2)(&mut p, n) }, "cuMemAllocHost(output layer)")?;
            eng.host_lm = p;
            eng.host_bytes += n;
            if lm_t.ty == super::gguf::F16 {
                g.read_into(lm_t, unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) })?;
            } else {
                let w = model::load_f16(&g, lm_t)?;
                unsafe { std::slice::from_raw_parts_mut(p as *mut u16, n / 2) }.copy_from_slice(&w);
            }
            lm_w = p as u64;
        } else if !lm_q4 {
            let w = model::load_f16(&g, lm_t)?;
            upload(cu, lm_w, as_bytes(&w))?;
        }
        // ---- input embedding ----
        let emb_q4 = cfg.tied_output;
        let emb_addr: u64 = if emb_q4 {
            0
        } else {
            let te = g.need("token_embd.weight")?;
            let n = te.numel() as usize * 2;
            let mut p: *mut c_void = std::ptr::null_mut();
            ck(cu, unsafe { (cu.cuMemAllocHost_v2)(&mut p, n) }, "cuMemAllocHost(embedding)")?;
            eng.host_emb = p;
            eng.host_bytes += n;
            let dst = unsafe { std::slice::from_raw_parts_mut(p as *mut u16, n / 2) };
            if te.ty == super::gguf::F16 {
                g.read_into(te, unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) })?;
            } else {
                dst.copy_from_slice(&model::load_f16(&g, te)?);
            }
            p as u64
        };
        if kv_center {
            upload(cu, eng.kscl, as_bytes(&vec![1f32; cfg.n_layer * nkv]))?;
            upload(cu, eng.kmu, as_bytes(&vec![0f32; cfg.n_layer * 2 * nkv]))?;
        }
        eng.load_ms = t0.elapsed().as_secs_f64() * 1e3;

        // ---- code generation ----
        let t1 = Instant::now();
        let mut src = String::from("#define FP16 1\n");
        src += PRELUDE;
        // bit widths present for matrix i (bit b: b bits, bit 0: Q4_0)
        let wset = |i: usize| -> u32 { sets.iter().map(|s| s[i]).chain(eng.alt.iter().map(|a| a.0[i])).fold(0, |m, b| m | 1 << b) };
        let cb3 = model::cb_tables(&model::wq_codebook(3, opts.w_uniform));
        let cb2 = model::cb_tables(&model::wq_codebook(2, opts.w_uniform));
        let (cb3i, cb2i) = (model::cb_i8(&model::wq_codebook(3, opts.w_uniform)), model::cb_i8(&model::wq_codebook(2, opts.w_uniform)));
        let defs: Vec<(&str, String)> = vec![
            ("D", d.to_string()),
            ("NQ", nq.to_string()),
            ("NKV", nkv.to_string()),
            ("HD", cfg.hd.to_string()),
            ("NH", h.to_string()),
            ("NKVH", cfg.n_kv.to_string()),
            ("G", (h / cfg.n_kv).to_string()),
            ("FFN", ffn.to_string()),
            ("V", v.to_string()),
            ("MAXCTX", opts.max_ctx.to_string()),
            ("NSPLIT", NSPLIT.to_string()),
            ("EPS", format!("{:e}f", cfg.eps)),
            ("QSCALE", format!("{:.9e}f", std::f64::consts::LOG2_E / (cfg.hd as f64).sqrt())),
            ("W_BASE", format!("0x{wbuf:x}ull")),
            ("WT_UNIFORM", (wt_uniform as u8).to_string()),
            ("WTAB", format!("0x{:x}ull", rbuf + o_wtab as u64)),
            ("NLAYER", cfg.n_layer.to_string()),
            ("LSTRIDE", format!("{}ull", wo.stride)),
            ("WOFF_QS0", wo.qkv_qs.to_string()),
            ("WOFF_D0", wo.qkv_d.to_string()),
            ("WOFF_QS1", wo.wo_qs.to_string()),
            ("WOFF_D1", wo.wo_d.to_string()),
            ("WOFF_QS2", wo.gu_qs.to_string()),
            ("WOFF_D2", wo.gu_d.to_string()),
            ("WOFF_QS3", wo.dn_qs.to_string()),
            ("WOFF_D3", wo.dn_d.to_string()),
            ("WOFF_NA", wo.na.to_string()),
            ("WOFF_NF", wo.nf.to_string()),
            ("OUT_NORM", format!("0x{:x}ull", wbuf + out_norm_off as u64)),
            ("LM_MODE", (match lm_mode { LmMode::Exact => 0, LmMode::Q4 => 1, LmMode::TwoStage => 2 }).to_string()),
            ("LM_W", format!("0x{lm_w:x}ull")),
            ("LGA", format!("0x{:x}ull", rbuf + o_lga as u64)),
            ("LM_QS", format!("0x{lm_qs:x}ull")),
            ("LM_SD", format!("0x{lm_sd:x}ull")),
            ("EMB_Q4", (emb_q4 as u8).to_string()),
            ("EMB", format!("0x{emb_addr:x}ull")),
            ("EMB_QS", format!("0x{lm_qs:x}ull")),
            ("EMB_SD", format!("0x{lm_sd:x}ull")),
            ("ST", format!("0x{:x}ull", eng.st)),
            ("X", format!("0x{:x}ull", rbuf + o_x as u64)),
            ("XN", format!("0x{:x}ull", rbuf + o_xn as u64)),
            ("QB", format!("0x{:x}ull", rbuf + o_qb as u64)),
            ("XH", format!("0x{:x}ull", rbuf + o_xh as u64)),
            ("AOH", format!("0x{:x}ull", rbuf + o_aoh as u64)),
            ("HBH", format!("0x{:x}ull", rbuf + o_hbh as u64)),
            ("PART", format!("0x{:x}ull", rbuf + o_part as u64)),
            ("PROMPT", format!("0x{:x}ull", eng.prompt)),
            ("OUTB", format!("0x{:x}ull", eng.outb)),
            ("LOGITS", format!("0x{:x}ull", eng.logits)),
            ("NLOG", opts.nlog.to_string()),
            ("PF", pf.max(64).to_string()),
            ("KC", format!("0x{:x}ull", rbuf + o_kc as u64)),
            ("VC", format!("0x{:x}ull", rbuf + o_vc as u64)),
            ("KV8", (opts.kv8 as u8).to_string()),
            ("PF_I8", (pf_i8 as u8).to_string()),
            // experiment: int8 GEMM warp tile (0: 32 x 32, 1: 16 x 64) and stage shape
            ("W8_TILE", std::env::var("FPT_W8_TILE").unwrap_or("0".into())),
            ("W8_DIAG", std::env::var("FPT_W8_DIAG").unwrap_or("0".into())),
            ("W8_V2", (w8_v2_smem().is_some() as u8).to_string()),
            ("W8_ST2", std::env::var("FPT_W8_ST2").unwrap_or("3".into())),
            ("W8_SMEM2", w8_v2_smem().unwrap_or(0).to_string()),
            ("I8_KS", std::env::var("FPT_I8_KS").unwrap_or("4".into())),
            ("I8_STAGES", std::env::var("FPT_I8_STAGES").unwrap_or("2".into())),
            ("XQB", format!("0x{:x}ull", rbuf + o_xqb as u64)),
            ("XQS", format!("0x{:x}ull", rbuf + o_xqs as u64)),
            // k blocks per activation scale: the weights' scale group with low-bit weights
            // (also for Q4_0 matrices of a mixed plan: 32 w_gs-input groups then)
            ("XG", match std::env::var("FPT_XG").ok().and_then(|v| v.parse::<usize>().ok()) {
                // experiment: a finer activation scale group (must divide w_gs / 32)
                Some(x) => x,
                None => if all_bits.iter().any(|&b| b > 0) { opts.w_gs / 32 } else { 1 },
            }.to_string()),
            // experiment: activation levels +-A_QMAX (7 simulates int4 activations)
            ("A_QMAX", std::env::var("FPT_A_QMAX").unwrap_or("127".into())),
            ("A_QMAX_O", std::env::var("FPT_A_QMAX_O").unwrap_or("127".into())),
            ("A_QMAX_DN", std::env::var("FPT_A_QMAX_DN").unwrap_or("127".into())),
            ("WCB3_I8L", format!("0x{:08x}u", cb3i.0[0])),
            ("WCB3_I8H", format!("0x{:08x}u", cb3i.0[1])),
            ("WCB2_I8", format!("0x{:08x}u", cb2i.0[0])),
            ("WCB3_S", format!("{:.9e}f", cb3i.1)),
            ("WCB2_S", format!("{:.9e}f", cb2i.1)),
            ("KVQ", opts.kv_bits.to_string()),
            ("KVROT", (kv_rot as u8).to_string()),
            ("KCB", opts.kv_cb[0].to_string()),
            ("VCB", opts.kv_cb[1].to_string()),
            ("KVG", opts.kv_group.to_string()),
            ("KVSINK", opts.kv_sink.to_string()),
            ("KVCENTER", (kv_center as u8).to_string()),
            ("KVWIN", opts.kv_window.to_string()),
            ("KVP", (kv_pack as u8).to_string()),
            ("WROT", (opts.w_rot as u8).to_string()),
            ("WSIGN", (opts.w_signs as u8).to_string()),
            ("HACC", format!("0x{hacc:x}ull")),
            ("NCAL", opts.calib.to_string()),
            ("WQ", ((all_bits.iter().any(|&b| b > 0) || lmb > 0) as u8).to_string()),
            ("LM_WB", lmb.to_string()),
            ("WB0", sets[0][0].to_string()),
            ("WB1", sets[0][1].to_string()),
            ("WB2", sets[0][2].to_string()),
            ("WB3", sets[0][3].to_string()),
            ("WSET0", wset(0).to_string()),
            ("WSET1", wset(1).to_string()),
            ("WSET2", wset(2).to_string()),
            ("WSET3", wset(3).to_string()),
            ("WGS", opts.w_gs.to_string()),
            ("WCB3_L0", format!("0x{:08x}u", cb3[0])),
            ("WCB3_L1", format!("0x{:08x}u", cb3[1])),
            ("WCB3_H0", format!("0x{:08x}u", cb3[2])),
            ("WCB3_H1", format!("0x{:08x}u", cb3[3])),
            ("WCB2_L0", format!("0x{:08x}u", cb2[0])),
            ("WCB2_L1", format!("0x{:08x}u", cb2[1])),
            ("WCB2_H0", format!("0x{:08x}u", cb2[2])),
            ("WCB2_H1", format!("0x{:08x}u", cb2[3])),
            ("HB_D", model::had_block(d).to_string()),
            ("HB_Q", model::had_block(nq).to_string()),
            ("HB_F", model::had_block(ffn).to_string()),
            ("KBITS", kbits.to_string()),
            ("VBITS", vbits.to_string()),
            ("KRB", krb.to_string()),
            ("VRB", vrb.to_string()),
            ("NSG", nsg.to_string()),
            ("KPST", format!("{}ull", rows * krb)),
            ("VPST", format!("{}ull", rows * vrb)),
            ("KPSS", format!("{}ull", rows * nsg)),
            ("RROWS", RROWS.to_string()),
            ("RGST", format!("{}ull", rg_each)),
            ("RGSS", format!("{}ull", rgs_each / 2)),
            ("KRG", format!("0x{:x}ull", rbuf + o_krg as u64)),
            ("VRG", format!("0x{:x}ull", rbuf + o_vrg as u64)),
            ("KRGS", format!("0x{:x}ull", rbuf + o_krgs as u64)),
            ("VRGS", format!("0x{:x}ull", rbuf + o_vrgs as u64)),
            ("KMB", format!("0x{:x}ull", rbuf + o_kmb as u64)),
            ("MBLK", mblk.to_string()),
            ("KMBS", format!("{}ull", mb_each / 2)),
            ("KMU", format!("0x{:x}ull", rbuf + o_kmu as u64)),
            ("KSUM", format!("0x{:x}ull", rbuf + o_ksum as u64)),
            ("KSCL", format!("0x{:x}ull", rbuf + o_kscl as u64)),
            ("KVST", format!("0x{:x}ull", rbuf + o_kvst as u64)),
            ("KVS", format!("{}ull", cfg.n_layer * cfg.n_kv * opts.max_ctx * cfg.hd)),
            ("KSS", format!("{}ull", cfg.n_layer * cfg.n_kv * opts.max_ctx * (cfg.hd / 32))),
            ("BOUT", format!("0x{:x}ull", rbuf + o_bout as u64)),
            ("NLL", format!("0x{:x}ull", rbuf + o_nll as u64)),
            ("PPL_PART", format!("0x{:x}ull", rbuf + o_pplpart as u64)),
            ("PPL_TGT", format!("0x{:x}ull", rbuf + o_ppltgt as u64)),
            ("TK_IDX", format!("0x{:x}ull", rbuf + o_tkidx as u64)),
            ("TK_LP", format!("0x{:x}ull", rbuf + o_tklp as u64)),
            ("TK_TAIL", format!("0x{:x}ull", rbuf + o_tktail as u64)),
            ("PPL_STU", format!("0x{:x}ull", rbuf + o_pplstu as u64)),
            ("PPL_REST", format!("0x{:x}ull", rbuf + o_pplrest as u64)),
            ("KLB", format!("0x{:x}ull", rbuf + o_klb as u64)),
            ("PPL_LOGB", format!("0x{:x}ull", rbuf + o_ppllog as u64)),
            ("KSC", format!("0x{:x}ull", rbuf + o_ks as u64)),
            ("VSC", format!("0x{:x}ull", rbuf + o_vs as u64)),
        ];
        for (k, val) in &defs {
            src += &format!("#define {k} {val}\n");
        }
        src += &format!(
            "__constant__ float c_inv_freq[{}] = {{{}}};\n",
            cfg.inv_freq.len(),
            cfg.inv_freq.iter().map(|f| format!("{f:.9e}f")).collect::<Vec<_>>().join(",")
        );
        if !opts.ms.contains(&1) || opts.ms.iter().any(|&m| m == 0 || m > MMAX) {
            return Err(format!("token counts {:?}: need 1 and values in 1..={MMAX}", opts.ms));
        }
        src += &format!("#define MMAX {MMAX}\n#define PROWS {prows}\n");
        let mut ms = opts.ms.clone();
        if slots > 1 && slots <= MMAX && !ms.contains(&slots) {
            ms.push(slots);
        }
        if let Some(sp) = opts.spec {
            if sp.k + 1 > MMAX || sp.k < 1 {
                return Err(format!("draft length {} outside 1..{}", sp.k, MMAX - 1));
            }
            src += &format!("#define SPEC 0x{:x}ull\n", sp.addr);
            for m in [1, 2, sp.k + 1] {
                if !ms.contains(&m) {
                    ms.push(m);
                }
            }
        }
        src += kernels::LLM_SRC;
        for &m in &ms {
            src += &kernels::wrappers(m);
        }
        src += kernels::PREFILL;
        src += kernels::FINISH;
        if slots > 1 {
            src += &kernels::batch_wrappers(slots, MMAX);
            src += kernels::BATCH_SRC;
        }
        if slots > MMAX {
            src += kernels::WIDE_SRC;
        }
        if kv_rot {
            src += kernels::ROT_SRC;
        }
        if opts.w_rot || lmb > 0 {
            src += kernels::WROT_SRC;
        }
        if opts.calib > 0 {
            src += kernels::HACC_SRC;
        }
        if ppl {
            if pk > 0 {
                src += &format!("#define PPL_K {pk}\n");
            }
            if dump {
                src += "#define PPL_DUMP 1\n";
            }
            src += kernels::PPL_SRC;
        }
        if opts.spec.is_some() {
            src += kernels::SPEC_SRC;
        }
        let verbose = std::env::var_os("FPT_NVRTC_LOG").is_some();
        let cubin = gpu.compile(&src, if verbose { &["-std=c++17", "--ptxas-options=-v"][..] } else { &["-std=c++17"][..] })?;
        unsafe {
            ck(cu, (cu.cuModuleLoadData)(&mut eng.module, cubin.as_ptr() as *const c_void), "cuModuleLoadData")?;
            ck(cu, (cu.cuStreamCreate)(&mut eng.stream, cuda::CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;
        }
        eng.compile_ms = t1.elapsed().as_secs_f64() * 1e3;
        for &m in &opts.ms.clone() {
            for head in [Head::None, Head::Last] {
                let mut ks = eng.step_kernels(m, head)?;
                ks.push(eng.kern("finish", "k_finish", (1, 1), 1, vec![m as i32, (head == Head::Last) as i32])?);
                if m == 1 && head == Head::Last {
                    eng.kernels_per_step = ks.len();
                }
                eng.build_graph(Self::step_name(m, head), ks)?;
            }
        }
        eng.pf = pf;
        if pf > 0 {
            for head in [false, true] {
                let mut ks = eng.prefill_kernels(head, false)?;
                ks.push(eng.kern("finish", "k_finish", (1, 1), 1, vec![pf as i32, head as i32])?);
                eng.build_graph(if head { "pfh".into() } else { "pf".into() }, ks)?;
            }
            // the rest of a prompt (< pf tokens) in one chunk, with the output head
            let mut ks = eng.prefill_kernels(true, true)?;
            ks.push(eng.kern("finish", "k_finish", (1, 1), 1, vec![-1, 1])?);
            eng.build_graph("pfx".into(), ks)?;
            if ppl {
                // a prompt chunk, then the final norm and the exact head on all its tokens
                for tail in [false, true] {
                    let pu = pf as u32;
                    let dy = tail as i32;
                    let mut ks = eng.prefill_kernels(false, tail)?;
                    ks.push(eng.kern("rms", "k_rms_m1", (pu, 1), 256, vec![-1, -1])?);
                    ks.push(eng.kern("pplhead", "k_pplhead", (v.div_ceil(128) as u32, pu / 64), 256, vec![dy])?);
                    ks.push(eng.kern("pplred", "k_pplred", (pu, 1), 256, vec![dy])?);
                    ks.push(eng.kern("finish", "k_finish", (1, 1), 1, vec![if tail { -1 } else { pf as i32 }, 0])?);
                    eng.build_graph(if tail { "pplx".into() } else { "ppl".into() }, ks)?;
                }
                // the same through the decoding path: steps of m tokens, exact head on all
                for &m in &opts.ms.clone() {
                    let mu = m as u32;
                    let mut ks = eng.step_kernels(m, Head::None)?;
                    ks.push(eng.kern("rms", "k_rms_m1", (mu, 1), 256, vec![-1, -1])?);
                    ks.push(eng.kern("pplhead", "k_pplhead", (v.div_ceil(128) as u32, 1), 256, vec![0])?);
                    ks.push(eng.kern("pplred", "k_pplred", (mu, 1), 256, vec![0])?);
                    ks.push(eng.kern("finish", "k_finish", (1, 1), 1, vec![m as i32, 0])?);
                    eng.build_graph(format!("ppld{m}"), ks)?;
                }
            }
        }
        if slots > 1 {
            let ks = eng.batch_kernels(slots)?;
            eng.build_graph(format!("b{slots}"), ks)?;
        }
        if let Some(sp) = opts.spec {
            if sp.draft {
                // round start: re-feed the token before the bonus token plus the bonus
                // token (M = 2), then k - 1 single-token steps; each appends its argmax
                // to the proposals
                let mut ks = vec![eng.kern("dsync", "k_dsync", (1, 1), 1, vec![])?];
                ks.extend(eng.step_kernels(2, Head::Last)?);
                ks.push(eng.kern("dfinish", "k_dfinish", (1, 1), 1, vec![2])?);
                eng.build_graph("dfirst".into(), ks)?;
                let mut ks = eng.step_kernels(1, Head::Last)?;
                ks.push(eng.kern("dfinish", "k_dfinish", (1, 1), 1, vec![1])?);
                eng.build_graph("dnext".into(), ks)?;
            } else {
                let m = sp.k + 1;
                let mut ks = vec![eng.kern("tsync", "k_tsync", (1, 1), 1, vec![m as i32])?];
                ks.extend(eng.step_kernels(m, Head::All)?);
                ks.push(eng.kern("accept", "k_accept", (1, 1), 1, vec![sp.k as i32])?);
                eng.build_graph("verify".into(), ks)?;
                eng.build_graph("spinit".into(), vec![eng.kern("spinit", "k_spinit", (1, 1), 1, vec![])?])?;
            }
        }
        Ok(eng)
    }

    fn func(&self, name: &str) -> Result<Handle, String> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuModuleGetFunction)(&mut f, self.module, c.as_ptr()) }, name)?;
        Ok(f)
    }

    fn step_name(m: usize, head: Head) -> String {
        format!("s{m}{}", if head == Head::Last { "h" } else { "" })
    }

    fn kern(&self, name: &'static str, func: &str, grid: (u32, u32), block: u32, args: Vec<i32>) -> Result<Kern, String> {
        Ok(Kern { name, f: self.func(func)?, grid, block, args, smem: 0 })
    }

    /// Final norm of row `src` (or all `hm` rows) + output head for `hm` tokens.
    fn head_kernels(&self, hm: usize, src: i32, prow: i32) -> Result<Vec<Kern>, String> {
        let c = &self.cfg;
        let rows = c.vocab.div_ceil(32) as u32;
        let mut v = vec![self.kern("rms", &format!("k_rms_m{hm}"), (hm as u32, 1), 256, vec![-1, src])?];
        if self.lm_mode != LmMode::Exact && self.opts.lm_bits > 0 {
            // the low-bit output layer's rows are rotated: rotate its input alike
            v.push(self.kern("had", "k_had_d", (hm as u32, (c.d / model::had_block(c.d)) as u32), 256, vec![hm as i32, 0])?);
        }
        if self.lm_mode == LmMode::TwoStage {
            v.push(self.kern("lmq", &format!("k_lmq_m{hm}"), (rows, 1), 256, vec![prow])?);
            v.push(self.kern("lmr", &format!("k_lmr_m{hm}"), ((c.vocab as u32).div_ceil(256), hm as u32), 256, vec![])?);
        } else {
            v.push(self.kern("lm", &format!("k_lm_m{hm}"), (rows, 1), 256, vec![prow])?);
        }
        Ok(v)
    }

    /// One prefill chunk of `pf` prompt tokens: tensor-core GEMMs + flash attention.
    /// `tail`: the last chunk of a prompt, with however many tokens are left (<= pf).
    fn prefill_kernels(&self, head: bool, tail: bool) -> Result<Vec<Kern>, String> {
        let c = &self.cfg;
        let pf = self.pf;
        let pu = pf as u32;
        let rb = |n: usize| (n / 128) as u32;
        let g = c.n_head / c.n_kv;
        // must match PA_SMEM in kernels.rs: fp16 K/V tiles (double buffered, or single
        // plus double-buffered int8 staging with scales for the int8 cache)
        let pa_smem = if self.opts.kv8 {
            (2 * 64 * (c.hd + 8) * 2 + 2 * 2 * 64 * c.hd + 2 * 2 * 64 * (c.hd / 32) * 2) as u32
        } else {
            (2 * 2 * 64 * (c.hd + 8) * 2) as u32
        };
        let cu = &self.gpu.cu;
        let dy = tail as i32;
        let mut v = vec![self.kern("pembed", "k_pembed", (pu, 1), 256, vec![dy])?];
        for l in 0..c.n_layer as i32 {
            v.push(self.kern("rms", "k_rms_m1", (pu, 1), 256, vec![2 * l, -1])?);
            v.extend(self.had_kern("d", pu, pf as i32, dy)?);
            v.extend(self.hacc_kern(l, 0, dy)?);
            v.extend(self.q8_kern(0, pu, dy)?);
            v.push(self.gemm_kern("pqkv", "k_pqkv", rb(c.nq() + 2 * c.nkv()), vec![l, dy])?);
            if self.kv_rot() {
                v.push(self.kern("rot", "k_rot", (pu, 1), 256, vec![l, 0, dy])?);
            }
            let mut a = self.kern("pattn", "k_pattn", (c.n_kv as u32, pu / 16), (g * 32) as u32, vec![l, dy])?;
            a.smem = pa_smem;
            ck(cu, unsafe { (cu.cuFuncSetAttribute)(a.f, cuda::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, pa_smem as i32) }, "smem attr")?;
            v.push(a);
            if self.kv_rot() {
                v.push(self.kern("unrot", "k_unrot", (pu, 1), 256, vec![l, dy])?);
            }
            v.extend(self.had_kern("q", pu, pf as i32, dy)?);
            v.extend(self.hacc_kern(l, 1, dy)?);
            v.extend(self.q8_kern(1, pu, dy)?);
            v.push(self.gemm_kern("pwo", "k_pwo", rb(c.d), vec![l, dy])?);
            v.push(self.kern("rms", "k_rms_m1", (pu, 1), 256, vec![2 * l + 1, -1])?);
            v.extend(self.had_kern("d", pu, pf as i32, dy)?);
            v.extend(self.hacc_kern(l, 2, dy)?);
            v.extend(self.q8_kern(0, pu, dy)?);
            v.push(self.gemm_kern("pgu", "k_pgu", rb(2 * c.ffn), vec![l, dy])?);
            v.extend(self.had_kern("f", pu, pf as i32, dy)?);
            v.extend(self.hacc_kern(l, 3, dy)?);
            v.extend(self.q8_kern(2, pu, dy)?);
            v.push(self.gemm_kern("pdn", "k_pdn", rb(c.d), vec![l, dy])?);
        }
        if let Some(k) = self.requant_kern(pf as i32, dy, 1)? {
            v.push(k);
        }
        if head {
            // -2: the chunk's last token, wherever the prompt ends
            let last = if tail { -2 } else { pf as i32 - 1 };
            v.extend(self.head_kernels(1, last, last)?);
        }
        Ok(v)
    }

    /// Kernels of one step of `m` tokens (without the finish kernel), with the final
    /// norm + output head for none, the last or all of its tokens.
    fn step_kernels(&self, m: usize, head: Head) -> Result<Vec<Kern>, String> {
        let c = &self.cfg;
        let mk = |name: &'static str, fm: usize, grid: (u32, u32), block: u32, args: Vec<i32>| -> Result<Kern, String> {
            self.kern(name, &format!("k_{name}_m{fm}"), grid, block, args)
        };
        let rows = |n: usize| n.div_ceil(32) as u32;
        let mu = m as u32;
        let mut v = vec![mk("embed", m, (mu, 1), 256, vec![])?];
        let attn_block = (c.n_head / c.n_kv * 32) as u32;
        for l in 0..c.n_layer as i32 {
            v.push(mk("rms", m, (mu, 1), 256, vec![2 * l, -1])?);
            v.extend(self.had_kern("d", mu, m as i32, 0)?);
            v.push(mk("qkv", m, (rows(c.nq() + 2 * c.nkv()), 1), 256, vec![l])?);
            if self.kv_rot() {
                v.push(self.kern("rot", "k_rot", (mu, 1), 256, vec![l, 0, -1])?);
            }
            v.push(mk("attn", m, (c.n_kv as u32, NSPLIT as u32), attn_block, vec![l])?);
            if self.kv_rot() {
                v.push(self.kern("unrot", "k_unrot", (mu, 1), 256, vec![l, -1])?);
            }
            v.extend(self.had_kern("q", mu, m as i32, 0)?);
            v.push(mk("wo", m, (rows(c.d), 1), 256, vec![l])?);
            v.push(mk("rms", m, (mu, 1), 256, vec![2 * l + 1, -1])?);
            v.extend(self.had_kern("d", mu, m as i32, 0)?);
            v.push(mk("gu", m, (rows(2 * c.ffn), 1), 256, vec![l])?);
            v.extend(self.had_kern("f", mu, m as i32, 0)?);
            v.push(mk("dn", m, (rows(c.d), 1), 256, vec![l])?);
        }
        if let Some(k) = self.requant_kern(m as i32, 0, 1)? {
            v.push(k);
        }
        // head over hm tokens: the last one (row m-1 normalised into row 0) or all
        let (hm, src, prow) = match head {
            Head::None => return Ok(v),
            Head::Last => (1usize, m as i32 - 1, m as i32 - 1),
            Head::All => (m, -1, 0),
        };
        v.extend(self.head_kernels(hm, src, prow)?);
        Ok(v)
    }

    /// One batched decoding step: token m = slot m (own position and cache), output
    /// head on every row, then each active slot appends its argmax.
    fn batch_kernels(&self, b: usize) -> Result<Vec<Kern>, String> {
        if b > MMAX {
            return self.wide_kernels(b);
        }
        let c = &self.cfg;
        let rows = |n: usize| n.div_ceil(32) as u32;
        let bu = b as u32;
        // must match BR / BNS in kernels.rs: a block takes BR splits of one slot
        let br = if b >= 2 { b / 2 } else { 1 };
        let bns = NSPLIT.div_ceil(br);
        let mut v = vec![self.kern("embed", &format!("k_bembed_m{b}"), (bu, 1), 256, vec![])?];
        let attn_block = (c.n_head / c.n_kv * 32) as u32;
        for l in 0..c.n_layer as i32 {
            v.push(self.kern("rms", &format!("k_rms_m{b}"), (bu, 1), 256, vec![2 * l, -1])?);
            v.extend(self.had_kern("d", bu, b as i32, 0)?);
            v.push(self.kern("qkv", &format!("k_bqkv_m{b}"), (rows(c.nq() + 2 * c.nkv()), 1), 256, vec![l])?);
            if self.kv_rot() {
                v.push(self.kern("rot", "k_rot", (bu, 1), 256, vec![l, 1, -1])?);
            }
            v.push(self.kern("attn", &format!("k_battn_m{b}"), (c.n_kv as u32, (bns * b) as u32), attn_block, vec![l])?);
            if self.kv_rot() {
                v.push(self.kern("unrot", "k_unrot", (bu, 1), 256, vec![l, -1])?);
            }
            v.extend(self.had_kern("q", bu, b as i32, 0)?);
            v.push(self.kern("wo", &format!("k_wo_m{b}"), (rows(c.d), 1), 256, vec![l])?);
            v.push(self.kern("rms", &format!("k_rms_m{b}"), (bu, 1), 256, vec![2 * l + 1, -1])?);
            v.extend(self.had_kern("d", bu, b as i32, 0)?);
            v.push(self.kern("gu", &format!("k_gu_m{b}"), (rows(2 * c.ffn), 1), 256, vec![l])?);
            v.extend(self.had_kern("f", bu, b as i32, 0)?);
            v.push(self.kern("dn", &format!("k_dn_m{b}"), (rows(c.d), 1), 256, vec![l])?);
        }
        if self.kv_pack() {
            v.push(self.kern("kvpack", "k_kvpack", ((2 * c.n_kv * b) as u32, c.n_layer as u32), 256, vec![0, 0, 1])?);
        }
        v.extend(self.head_kernels(b, -1, 0)?);
        v.push(self.kern("bfinish", "k_bfinish", (1, 1), (MMAX.max(b).div_ceil(32) * 32) as u32, vec![b as i32])?);
        Ok(v)
    }

    /// A batched step of more than MMAX slots: the prefill GEMMs over the b rows (row m
    /// = slot m) with the batched epilogues, attention and bookkeeping, and the
    /// two-stage head with a GEMM first stage.
    fn wide_kernels(&self, b: usize) -> Result<Vec<Kern>, String> {
        let c = &self.cfg;
        let bu = b as u32;
        let (tt, bi) = (b.div_ceil(64) as u32, b as i32);
        let rb = |n: usize| (n / 128) as u32;
        let br = b / 2;
        let bns = NSPLIT.div_ceil(br);
        let mut v = vec![self.kern("embed", &format!("k_bembed_m{b}"), (bu, 1), 256, vec![])?];
        let attn_block = (c.n_head / c.n_kv * 32) as u32;
        for l in 0..c.n_layer as i32 {
            v.push(self.kern("rms", "k_rms_m1", (bu, 1), 256, vec![2 * l, -1])?);
            v.extend(self.had_kern("d", bu, bi, 0)?);
            v.extend(self.q8_kern(0, bu, -bi)?);
            v.push(self.kern("qkv", "k_wqkv", (tt, rb(c.nq() + 2 * c.nkv())), 256, vec![l, bi])?);
            if self.kv_rot() {
                v.push(self.kern("rot", "k_rot", (bu, 1), 256, vec![l, 1, -1])?);
            }
            v.push(self.kern("attn", &format!("k_battn_m{b}"), (c.n_kv as u32, (bns * b) as u32), attn_block, vec![l])?);
            if self.kv_rot() {
                v.push(self.kern("unrot", "k_unrot", (bu, 1), 256, vec![l, -1])?);
            }
            v.extend(self.had_kern("q", bu, bi, 0)?);
            v.extend(self.q8_kern(1, bu, -bi)?);
            v.push(self.kern("wo", "k_wwo", (tt, rb(c.d)), 256, vec![l, bi])?);
            v.push(self.kern("rms", "k_rms_m1", (bu, 1), 256, vec![2 * l + 1, -1])?);
            v.extend(self.had_kern("d", bu, bi, 0)?);
            v.extend(self.q8_kern(0, bu, -bi)?);
            v.push(self.kern("gu", "k_wgu", (tt, rb(2 * c.ffn)), 256, vec![l, bi])?);
            v.extend(self.had_kern("f", bu, bi, 0)?);
            v.extend(self.q8_kern(2, bu, -bi)?);
            v.push(self.kern("dn", "k_wdn", (tt, rb(c.d)), 256, vec![l, bi])?);
        }
        if self.kv_pack() {
            v.push(self.kern("kvpack", "k_kvpack", ((2 * c.n_kv * b) as u32, c.n_layer as u32), 256, vec![0, 0, 1])?);
        }
        // output head (two-stage): final norm of every row, stage 1 GEMM, stage 2
        v.push(self.kern("rms", "k_rms_m1", (bu, 1), 256, vec![-1, -1])?);
        if self.opts.lm_bits > 0 {
            v.push(self.kern("had", "k_had_d", (bu, (c.d / model::had_block(c.d)) as u32), 256, vec![bi, 0])?);
        }
        v.push(self.kern("lmq", "k_wlmq", (tt, rb(c.vocab)), 256, vec![bi])?);
        v.push(self.kern("lmr", "k_wlmr", ((c.vocab as u32).div_ceil(256), bu), 256, vec![])?);
        v.push(self.kern("bfinish", "k_bfinish", (1, 1), (MMAX.max(b).div_ceil(32) * 32) as u32, vec![bi])?);
        Ok(v)
    }

    fn kv_rot(&self) -> bool {
        self.opts.kv_rot && self.opts.kv8
    }

    /// Hessian accumulation of the input of matrix `which` of layer `l` (calibration).
    /// A prefill GEMM over a chunk: 64-token blocks, or 128-token blocks with dynamic
    /// shared memory for the int8 GEMM version 2 (`w8_v2_smem`).
    fn gemm_kern(&self, tag: &'static str, name: &str, rblocks: u32, args: Vec<i32>) -> Result<Kern, String> {
        match w8_v2_smem().filter(|_| self.pf_i8) {
            Some(sm) => {
                let mut k = self.kern(tag, name, (self.pf.div_ceil(128) as u32, rblocks), 256, args)?;
                k.smem = sm;
                let cu = &self.gpu.cu;
                ck(cu, unsafe { (cu.cuFuncSetAttribute)(k.f, cuda::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sm as i32) }, "smem attr")?;
                Ok(k)
            }
            None => self.kern(tag, name, ((self.pf / 64) as u32, rblocks), 256, args),
        }
    }

    fn hacc_kern(&self, l: i32, which: i32, dyn_: i32) -> Result<Option<Kern>, String> {
        if self.opts.calib == 0 {
            return Ok(None);
        }
        let c = &self.cfg;
        let nt = [c.d, c.nq(), c.d, c.ffn][which as usize] / 128;
        Ok(Some(self.kern("hacc", "k_hacc", ((nt * (nt + 1) / 2) as u32, 1), 256, vec![l, which, dyn_])?))
    }

    /// The int8 activations of a prefill GEMM (which: 0 XH, 1 AOH, 2 HBH), with int8 GEMMs.
    fn q8_kern(&self, which: i32, rows: u32, dyn_: i32) -> Result<Option<Kern>, String> {
        if !self.pf_i8 {
            return Ok(None);
        }
        Ok(Some(self.kern("q8", "k_q8", (rows, 1), 256, vec![which, dyn_])?))
    }

    /// Online rotation of the activations entering a rotated weight matrix (`w_rot`):
    /// buffer "d" (normed input, XH), "q" (attention output, AOH) or "f" (FFN hidden, HBH).
    fn had_kern(&self, which: &str, rows: u32, m: i32, dyn_: i32) -> Result<Option<Kern>, String> {
        if !self.opts.w_rot {
            return Ok(None);
        }
        let c = &self.cfg;
        let len = match which {
            "d" => c.d,
            "q" => c.nq(),
            _ => c.ffn,
        };
        let name = match which {
            "d" => "k_had_d",
            "q" => "k_had_q",
            _ => "k_had_f",
        };
        Ok(Some(self.kern("had", name, (rows, (len / model::had_block(len)) as u32), 256, vec![m, dyn_])?))
    }

    fn kv_pack(&self) -> bool {
        self.kv_rot() && self.opts.kv_pack
    }

    /// After the layers of a step of m tokens (dyn: the prompt's last chunk): pack the
    /// rows leaving the int8 window (packed cache), or re-quantise them in place (the
    /// accuracy study of the windowed int8-layout cache).
    fn requant_kern(&self, m: i32, dyn_: i32, slots: usize) -> Result<Option<Kern>, String> {
        let c = &self.cfg;
        let grid = ((2 * c.n_kv * slots) as u32, c.n_layer as u32);
        Ok(if self.kv_pack() {
            Some(self.kern("kvpack", "k_kvpack", grid, 256, vec![m, dyn_, 0])?)
        } else if self.kv_rot() && self.opts.kv_window > 0 {
            Some(self.kern("requant", "k_requant", grid, 256, vec![m, dyn_])?)
        } else {
            None
        })
    }

    fn launch_kern(&self, kn: &Kern) -> cuda::CUresult {
        let cu = &self.gpu.cu;
        let mut a = kn.args.clone();
        let mut params: Vec<*mut c_void> = a.iter_mut().map(|x| x as *mut i32 as *mut c_void).collect();
        let pp = if params.is_empty() { std::ptr::null_mut() } else { params.as_mut_ptr() };
        unsafe { (cu.cuLaunchKernel)(kn.f, kn.grid.0, kn.grid.1, 1, kn.block, 1, 1, kn.smem, self.stream, pp, std::ptr::null_mut()) }
    }

    fn build_graph(&mut self, name: String, ks: Vec<Kern>) -> Result<(), String> {
        let cu = &self.gpu.cu;
        let mut sg = StepGraph { name, graph: std::ptr::null_mut(), exec: std::ptr::null_mut(), kerns: Vec::new() };
        unsafe {
            ck(cu, (cu.cuStreamBeginCapture_v2)(self.stream, cuda::CU_STREAM_CAPTURE_MODE_RELAXED), "begin capture")?;
            for kn in &ks {
                let r = self.launch_kern(kn);
                if r != 0 {
                    let mut gph = std::ptr::null_mut();
                    (cu.cuStreamEndCapture)(self.stream, &mut gph);
                    return ck(cu, r, "cuLaunchKernel (capture)");
                }
            }
            ck(cu, (cu.cuStreamEndCapture)(self.stream, &mut sg.graph), "end capture")?;
            ck(cu, (cu.cuGraphInstantiateWithFlags)(&mut sg.exec, sg.graph, 0), "instantiate")?;
        }
        sg.kerns = ks;
        self.graphs.push(sg);
        Ok(())
    }

    /// Launch graph `name` `n` times on `stream` (this engine's stream if null).
    pub(crate) fn launch_on(&self, name: &str, n: usize, stream: Handle) -> Result<(), String> {
        let g = self.graphs.iter().find(|g| g.name == name).ok_or(format!("no graph {name}"))?;
        let st = if stream.is_null() { self.stream } else { stream };
        let cu = &self.gpu.cu;
        if std::env::var_os("FPT_NOGRAPH").is_some() {
            // debugging: kernel by kernel on this engine's stream, each checked
            for _ in 0..n {
                for kn in &g.kerns {
                    ck(cu, self.launch_kern(kn), "cuLaunchKernel")?;
                    ck(cu, unsafe { (cu.cuStreamSynchronize)(self.stream) }, &format!("graph {name}, kernel {} {:?}", kn.name, kn.args))?;
                }
            }
            return Ok(());
        }
        for _ in 0..n {
            ck(cu, unsafe { (cu.cuGraphLaunch)(g.exec, st) }, "cuGraphLaunch")?;
        }
        Ok(())
    }

    fn launch(&self, m: usize, lm: bool, n: usize) -> Result<(), String> {
        self.launch_on(&Self::step_name(m, if lm { Head::Last } else { Head::None }), n, std::ptr::null_mut())
    }

    /// Queue `plen` prompt tokens (from the current position) in chunks of the
    /// largest compiled M; with `head` the last chunk also runs the output head
    /// (-> first new token).
    pub(crate) fn queue_prompt_on(&self, plen: usize, head: bool, stream: Handle) -> Result<(), String> {
        for piece in self.prompt_pieces(plen, head) {
            for g in &piece {
                self.launch_on(g, 1, stream)?;
            }
        }
        Ok(())
    }

    /// The graphs that process `plen` prompt tokens, in pieces: each full chunk of
    /// `pf` tokens is one piece, the rest (a partial chunk or M-token steps) the last.
    fn prompt_pieces(&self, plen: usize, head: bool) -> Vec<Vec<String>> {
        let mut ms = self.opts.ms.clone();
        ms.sort_unstable();
        let mut pieces = Vec::new();
        let mut r = plen;
        if self.pf > 0 {
            while r >= self.pf {
                pieces.push(vec![if head && r == self.pf { "pfh" } else { "pf" }.to_string()]);
                r -= self.pf;
            }
            // the rest in one partial chunk when it ends the prompt (a prompt processed
            // only up to plen - 1, the draft's, keeps the M-token steps for it)
            // (a remainder of at most 3 M-token steps is cheaper as steps: the partial
            // chunk's GEMMs have one token tile, too few blocks to stream at full rate)
            let nsteps = {
                let (mut x, mut k) = (r, 0);
                while x > 0 {
                    x -= *ms.iter().rev().find(|&&m| m <= x).unwrap();
                    k += 1;
                }
                k
            };
            if head && r > 0 && nsteps > 3 && !self.opts.no_pfx {
                pieces.push(vec!["pfx".to_string()]);
                r = 0;
            }
        }
        let mut rest = Vec::new();
        while r > 0 {
            let m = *ms.iter().rev().find(|&&m| m <= r).unwrap();
            rest.push(Self::step_name(m, if head && m == r { Head::Last } else { Head::None }));
            r -= m;
        }
        if !rest.is_empty() {
            pieces.push(rest);
        }
        pieces
    }

    fn queue_prompt(&self, plen: usize) -> Result<(), String> {
        self.queue_prompt_on(plen, true, std::ptr::null_mut())
    }

    pub(crate) fn sync(&self) -> Result<(), String> {
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    pub(crate) fn read_i32(&self, addr: CUdeviceptr, n: usize) -> Result<Vec<i32>, String> {
        let mut v = vec![0i32; n];
        if n > 0 {
            ck(
                &self.gpu.cu,
                unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, addr, n * 4) },
                "cuMemcpyDtoH",
            )?;
        }
        Ok(v)
    }

    /// Reset the device state for a new sequence starting with `prompt`.
    pub(crate) fn begin(&self, prompt: &[u32]) -> Result<(), String> {
        self.begin_slot(prompt, 0)
    }

    /// `begin` for the sequence in cache slot `slot` (the batched-decoding slot table
    /// at the end of the state block is left alone).
    fn begin_slot(&self, prompt: &[u32], slot: usize) -> Result<(), String> {
        if prompt.is_empty() || prompt.len() >= self.opts.max_ctx {
            return Err(format!("prompt length {} outside 1..{}", prompt.len(), self.opts.max_ctx));
        }
        let cu = &self.gpu.cu;
        self.sync()?;
        ck(cu, unsafe { (cu.cuMemsetD8_v2)(self.st, 0, ST_BS) }, "reset state")?;
        upload(cu, self.prompt, as_bytes(prompt))?;
        let head = [0i32, 0, prompt.len() as i32, 0, self.opts.tau.to_bits() as i32, slot as i32];
        upload(cu, self.st, as_bytes(&head))?;
        upload(cu, self.st + ST_TOKS, as_bytes(&prompt[..prompt.len().min(MMAX)]))?;
        Ok(())
    }

    /// Greedy generation.  Stops after `max_new` tokens, at a stop token (when
    /// `stop` is given), or when `deadline` passes.  Tokens are produced on the device
    /// in batches of `chunk` steps between host checks.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: Option<&dyn Fn(u32) -> bool>,
        deadline: Option<Instant>,
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<(Vec<u32>, GenStats), String> {
        let max_new = max_new.min(self.opts.max_ctx - prompt.len());
        self.begin(prompt)?;
        let t0 = Instant::now();
        self.queue_prompt(prompt.len())?;
        self.sync()?;
        let ttft = t0.elapsed().as_secs_f64() * 1e3;
        let mut out: Vec<u32> = self.read_i32(self.outb, 1)?.into_iter().map(|t| t as u32).collect();
        on_tokens(&out);
        let t1 = Instant::now();
        let chunk = 16;
        let mut steps = 0;
        let mut done = max_new <= 1 || stop.is_some_and(|f| f(out[0]));
        while !done {
            let n = chunk.min(max_new - out.len());
            self.launch(1, true, n)?;
            steps += n;
            self.sync()?;
            let new: Vec<u32> = self.read_i32(self.outb + (out.len() * 4) as u64, n)?.into_iter().map(|t| t as u32).collect();
            let mut take = new.len();
            if let Some(f) = stop
                && let Some(i) = new.iter().position(|&t| f(t))
            {
                take = i + 1;
                done = true;
            }
            on_tokens(&new[..take]);
            out.extend_from_slice(&new[..take]);
            if out.len() >= max_new || deadline.is_some_and(|d| Instant::now() >= d) {
                done = true;
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        let st = GenStats { prompt_tokens: prompt.len(), new_tokens: out.len(), decode_steps: steps, ttft_ms: ttft, decode_ms };
        Ok((out, st))
    }

    fn stop_slot(&self, s: usize) -> Result<(), String> {
        let k = self.kern("bstop", "k_bstop", (1, 1), 1, vec![s as i32])?;
        ck(&self.gpu.cu, self.launch_kern(&k), "k_bstop")
    }

    /// Continuous batching over `opts.slots` cache slots.  Requests `(max_new,
    /// prompt)` are taken in order (cycling through `reqs`, at most `limit`); a
    /// request's prompt is processed by the single-sequence path into a free slot,
    /// one prompt at a time and in pieces of `pf` tokens with `opts.interleave`
    /// batched steps of the decoding slots after each (so decoding never waits for a
    /// whole prompt), then the slot joins the batched steps (one token per slot per
    /// step, all slots sharing each weight read); a slot whose request has its
    /// `max_new` tokens (greedy, no stop tokens) takes the next request.  At
    /// `deadline` the requests in flight are cut off (`done` = false); `prefill_ms`
    /// of a record is the time from its admission to its first token.
    pub fn serve(
        &self,
        reqs: &[(usize, Vec<u32>)],
        limit: usize,
        deadline: Option<Instant>,
        keep_tokens: bool,
        mut on_rec: impl FnMut(&ServeRec),
    ) -> Result<ServeStats, String> {
        let b = self.opts.slots;
        if b < 2 {
            return Err("serve needs an engine with slots >= 2".into());
        }
        if reqs.is_empty() {
            return Ok(ServeStats::default());
        }
        // a slot that decodes
        struct Act {
            req: usize,
            prompt: usize,
            left: usize,
            generated: usize,
            prefill_ms: f64,
            start_s: f64,
            /// when its last token was produced
            last_s: f64,
        }
        // a request whose prompt waits for or is in prefill (one at a time: the
        // single-sequence state holds it)
        struct Pre {
            s: usize,
            req: usize,
            max_new: usize,
            pieces: Vec<Vec<String>>,
            next: usize,
            start_s: f64,
        }
        let il = self.opts.interleave;
        let gname = format!("b{b}");
        let mut act: Vec<Option<Act>> = (0..b).map(|_| None).collect();
        let mut pre: std::collections::VecDeque<Pre> = std::collections::VecDeque::new();
        let mut reserved = vec![false; b];
        let mut st = ServeStats::default();
        let t0 = Instant::now();
        let now_s = || t0.elapsed().as_secs_f64();
        let past = || deadline.is_some_and(|d| Instant::now() >= d);
        let tokens_of = |s: usize, n: usize| -> Result<Vec<u32>, String> {
            if !keep_tokens {
                return Ok(Vec::new());
            }
            Ok(self.read_i32(self.bout + (s * self.opts.max_ctx * 4) as u64, n)?.into_iter().map(|t| t as u32).collect())
        };
        let mut next = 0usize;
        loop {
            // admit requests into free slots
            for s in 0..b {
                if act[s].is_some() || reserved[s] || next >= limit || past() {
                    continue;
                }
                let (max_new, prompt) = &reqs[next % reqs.len()];
                let max_new = (*max_new).min(self.opts.max_ctx - prompt.len().min(self.opts.max_ctx)).max(1);
                pre.push_back(Pre { s, req: next, max_new, pieces: self.prompt_pieces(prompt.len(), true), next: 0, start_s: now_s() });
                reserved[s] = true;
                next += 1;
            }
            let live = (0..b).filter(|&s| act[s].is_some()).count();
            if (live == 0 && pre.is_empty()) || past() {
                break;
            }
            // decoding steps to run now: between prompt pieces `il` (0: none until the
            // waiting prompts are done), otherwise until the next slot completes (at
            // most 32 between deadline checks)
            let mut steps = usize::MAX;
            if let Some(p) = pre.front_mut() {
                // the next piece of the oldest waiting prompt; all of it when nothing
                // decodes or without interleaving
                let prompt = &reqs[p.req % reqs.len()].1;
                let tp = Instant::now();
                if p.next == 0 {
                    self.begin_slot(prompt, p.s)?;
                }
                loop {
                    for g in &p.pieces[p.next] {
                        self.launch_on(g, 1, std::ptr::null_mut())?;
                    }
                    p.next += 1;
                    if p.next == p.pieces.len() || (il > 0 && live > 0) {
                        break;
                    }
                }
                let done = p.next == p.pieces.len();
                if done {
                    let k = self.kern("bslot", "k_bslot", (1, 1), 1, vec![p.s as i32])?;
                    ck(&self.gpu.cu, self.launch_kern(&k), "k_bslot")?;
                }
                self.sync()?;
                st.prefill_ms += tp.elapsed().as_secs_f64() * 1e3;
                if done {
                    let p = pre.pop_front().unwrap();
                    reserved[p.s] = false;
                    st.prompt_tokens += prompt.len();
                    let t = now_s();
                    let prefill_ms = (t - p.start_s) * 1e3;
                    let a = Act { req: p.req, prompt: prompt.len(), left: p.max_new - 1, generated: 1, prefill_ms, start_s: p.start_s, last_s: t };
                    if a.left == 0 {
                        self.stop_slot(p.s)?;
                        self.sync()?;
                        let tokens = tokens_of(p.s, 1)?;
                        on_rec(&ServeRec { req: a.req, prompt: a.prompt, generated: 1, done: true, prefill_ms, start_s: a.start_s, end_s: now_s(), tokens });
                    } else {
                        act[p.s] = Some(a);
                    }
                }
                steps = if il > 0 { il } else { 0 };
            }
            let live: Vec<usize> = (0..b).filter(|&s| act[s].is_some()).collect();
            if live.is_empty() || steps == 0 || past() {
                continue;
            }
            let n = live.iter().map(|&s| act[s].as_ref().unwrap().left).min().unwrap().min(32).min(steps);
            let td = Instant::now();
            let ts = now_s();
            self.launch_on(&gname, n, std::ptr::null_mut())?;
            self.sync()?;
            st.decode_ms += td.elapsed().as_secs_f64() * 1e3;
            st.steps += n;
            st.slot_steps += n * live.len();
            let te = now_s();
            // the device produced the n tokens evenly over the steps
            let d = (te - ts) / n as f64;
            for &s in &live {
                let a = act[s].as_mut().unwrap();
                st.gaps_ms.push(((ts + d - a.last_s) * 1e3) as f32);
                st.gaps_ms.extend(std::iter::repeat_n((d * 1e3) as f32, n - 1));
                a.last_s = te;
                a.left -= n;
                a.generated += n;
                if a.left == 0 {
                    let a = act[s].take().unwrap();
                    self.stop_slot(s)?;
                    let tokens = tokens_of(s, a.generated)?;
                    on_rec(&ServeRec { req: a.req, prompt: a.prompt, generated: a.generated, done: true, prefill_ms: a.prefill_ms, start_s: a.start_s, end_s: now_s(), tokens });
                }
            }
        }
        // cut off at the deadline (a prompt in prefill counts with no tokens)
        for s in 0..b {
            if let Some(a) = act[s].take() {
                self.stop_slot(s)?;
                let tokens = tokens_of(s, a.generated)?;
                on_rec(&ServeRec { req: a.req, prompt: a.prompt, generated: a.generated, done: false, prefill_ms: a.prefill_ms, start_s: a.start_s, end_s: now_s(), tokens });
            }
        }
        self.sync()?;
        Ok(st)
    }

    /// Calibrates the transform of a centred cache (`kv_center`) on the given texts
    /// (the first token of each excluded): per layer / kv head the key channel scales
    /// s = (E q^2 / E k^2)^(1/4) (with `kv_qscale`, otherwise 1), which minimise the
    /// error of q.k for an isotropic error of the scaled keys, and the mean scaled +
    /// rotated key and rotated value.  Returns (offsets [layer][k|v][kv dims], scales
    /// [layer][kv dims]).
    pub fn calibrate_kv(&self, texts: &[Vec<u32>]) -> Result<(Vec<f32>, Vec<f32>), String> {
        if !(self.opts.kv_center && self.kv_rot()) {
            return Err("engine was loaded without a centred cache".into());
        }
        let cu = &self.gpu.cu;
        let (nl, nkv, hd) = (self.cfg.n_layer, self.cfg.nkv(), self.cfg.hd);
        self.sync()?;
        ck(cu, unsafe { (cu.cuMemsetD8_v2)(self.ksum, 0, nl * 4 * nkv * 4) }, "clear kv sums")?;
        let one = vec![1f32; nl * nkv];
        upload(cu, self.kscl, as_bytes(&one))?;
        upload(cu, self.kmu, as_bytes(&vec![0f32; nl * 2 * nkv]))?;
        let mut count = 0usize;
        for t in texts {
            self.begin(t)?;
            upload(cu, self.st + 24, as_bytes(&[1i32]))?;
            self.queue_prompt(t.len())?;
            count += t.len() - 1;
        }
        self.sync()?;
        let mut sum = vec![0f32; nl * 4 * nkv];
        ck(cu, unsafe { (cu.cuMemcpyDtoH_v2)(sum.as_mut_ptr() as *mut c_void, self.ksum, sum.len() * 4) }, "kv sums DtoH")?;
        let n = count.max(1) as f64;
        let g = (self.cfg.n_head / self.cfg.n_kv) as f64;
        let mut mu = vec![0f32; nl * 2 * nkv];
        let mut scl = vec![1f32; nl * nkv];
        let mut gains = Vec::new();
        for l in 0..nl {
            let at = |k: usize, i: usize| sum[(l * 4 + k) * nkv + i] as f64 / n;
            for h in 0..self.cfg.n_kv {
                let (mut sab, mut sa, mut sb) = (0f64, 0f64, 0f64);
                for j in 0..hd {
                    let i = h * hd + j;
                    let (a, b) = (at(2, i).max(1e-20), at(3, i).max(1e-20) / g);
                    sab += (a * b).sqrt();
                    sa += a;
                    sb += b;
                    if self.opts.kv_qscale {
                        scl[l * nkv + i] = ((b / a).powf(0.25) as f32).clamp(1e-3, 1e3);
                    }
                }
                gains.push(sab * sab / (sa * sb));
                for (k, sc) in [(0usize, true), (1, false)] {
                    let mut v: Vec<f32> = (0..hd)
                        .map(|j| (at(k, h * hd + j) * if sc { scl[l * nkv + h * hd + j] as f64 } else { 1.0 }) as f32)
                        .collect();
                    fwht(&mut v);
                    mu[(l * 2 + k) * nkv + h * hd..][..hd].copy_from_slice(&v);
                }
            }
        }
        let gm = gains.iter().sum::<f64>() / gains.len() as f64;
        eprintln!("kv calibration: {count} tokens; q.k error variance with channel balancing x{gm:.3} (mean over heads)");
        self.set_kv_center(&mu, &scl)?;
        Ok((mu, scl))
    }

    /// GPTQ calibration: sums of x x^T of the inputs of every matrix of layers
    /// [l0, l0 + calib) over the prompts `texts` (multiples of the prefill chunk).
    pub fn accumulate_hessians(&self, texts: &[Vec<u32>], l0: usize) -> Result<(), String> {
        if self.hacc == 0 {
            return Err("engine was loaded without calib".into());
        }
        let cu = &self.gpu.cu;
        self.sync()?;
        ck(cu, unsafe { (cu.cuMemsetD8_v2)(self.hacc, 0, self.opts.calib * hess_len(&self.cfg) * 4) }, "clear hessians")?;
        for t in texts {
            if t.len() % self.pf != 0 {
                return Err(format!("calibration text of {} tokens: not a multiple of the prefill chunk {}", t.len(), self.pf));
            }
            self.sync()?;
            self.begin(t)?;
            upload(cu, self.st + 28, as_bytes(&[(l0 + 1) as i32]))?;
            self.queue_prompt(t.len())?;
        }
        self.sync()?;
        upload(cu, self.st + 28, as_bytes(&[0i32]))
    }

    /// The accumulated Hessian of matrix `which` (0 qkv, 1 wo, 2 gate/up, 3 down) of
    /// the `li`-th calibrated layer: full, symmetric, natural order.
    pub fn hessian(&self, li: usize, which: usize) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (d, nq) = (c.d, c.nq());
        let k = [d, nq, d, c.ffn][which];
        let off = li * hess_len(c) + [0, d * d, d * d + nq * nq, 2 * d * d + nq * nq][which];
        let mut hp = vec![0f32; k * k];
        let cu = &self.gpu.cu;
        ck(cu, unsafe { (cu.cuMemcpyDtoH_v2)(hp.as_mut_ptr() as *mut c_void, self.hacc + (off * 4) as u64, k * k * 4) }, "hessian DtoH")?;
        let perm: Vec<usize> = (0..k).map(xperm).collect();
        let mut h = vec![0f32; k * k];
        let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let per = k.div_ceil(nt);
        let (hp, perm) = (&hp, &perm);
        std::thread::scope(|sc| {
            for (ci, ch) in h.chunks_mut(per * k).enumerate() {
                sc.spawn(move || {
                    for (li, row) in ch.chunks_mut(k).enumerate() {
                        let a = perm[ci * per + li];
                        for (j, x) in row.iter_mut().enumerate() {
                            let b = perm[j];
                            *x = if a / 128 <= b / 128 { hp[a * k + b] } else { hp[b * k + a] };
                        }
                    }
                });
            }
        });
        Ok(h)
    }

    pub fn set_kv_center(&self, mu: &[f32], scl: &[f32]) -> Result<(), String> {
        let (nl, nkv) = (self.cfg.n_layer, self.cfg.nkv());
        if mu.len() != nl * 2 * nkv || scl.len() != nl * nkv {
            return Err("kv transform: wrong size".into());
        }
        upload(&self.gpu.cu, self.kmu, as_bytes(mu))?;
        upload(&self.gpu.cu, self.kscl, as_bytes(scl))
    }

    /// Negative log-likelihood (natural log) of every next token: element p is
    /// -log P(tokens[p + 1] | tokens[..= p]) under the exact output layer.  Needs an
    /// engine loaded with `ppl`.
    /// Entry (l, i) of the kernels' weight table (WTAB): matrix i of layer l from the
    /// main weights, or (`alt`) from the alternative weights.
    fn write_wtab(&self, l: usize, i: usize, alt: bool) -> Result<(), String> {
        let nl = self.cfg.n_layer;
        let ((qs, sd), bits) = match (&self.alt, alt) {
            (Some((ab, ao)), true) => {
                let base = self.abuf + (l * ao.stride) as u64;
                let (q, s) = ao.mat(i);
                ((base + q as u64, base + s as u64), ab[i])
            }
            (None, true) => return Err("no alternative weights loaded".into()),
            _ => {
                let (b, o) = &self.wlay[l];
                let base = self.wbuf + *b as u64;
                let (q, s) = o.mat(i);
                ((base + q as u64, base + s as u64), self.wsets[l][i])
            }
        };
        let cu = &self.gpu.cu;
        let put = |k: usize, v: u64| upload(cu, self.wtab + (k * 8) as u64, &v.to_le_bytes());
        put(l * 4 + i, qs)?;
        put((nl + l) * 4 + i, sd)?;
        put((2 * nl + l) * 4 + i, bits as u64)
    }

    /// Matrix i (0 qkv, 1 wo, 2 gate/up, 3 down) of layer l from the alternative
    /// weights (`w_alt`) or back from the main ones, for the following steps.  Waits
    /// for all work in the context first (a draft engine may run on another stream).
    pub fn use_alt(&self, l: usize, i: usize, alt: bool) -> Result<(), String> {
        if self.opts.w_alt.is_none() {
            return Err("use_alt needs alternative weights (w_alt)".into());
        }
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuCtxSynchronize)() }, "cuCtxSynchronize")?;
        self.write_wtab(l, i, alt)
    }

    pub fn nll(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if !self.opts.ppl {
            return Err("engine was loaded without ppl".into());
        }
        self.begin(tokens)?;
        let mut r = tokens.len();
        while r >= self.pf {
            self.launch_on("ppl", 1, std::ptr::null_mut())?;
            r -= self.pf;
        }
        if r > 0 {
            self.launch_on("pplx", 1, std::ptr::null_mut())?;
        }
        self.sync()?;
        let n = tokens.len() - 1;
        let mut v = vec![0f32; n];
        if n > 0 {
            ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, self.nll_buf, n * 4) }, "nll DtoH")?;
        }
        Ok(v)
    }

    /// The teacher distributions of `tokens` (positions 0..len-1, each predicting the
    /// next token): per position the `k` most likely token ids, their log-probabilities
    /// and the log of the probability left outside them.  Needs `ppl_dump`.
    pub fn teacher_topk(&self, tokens: &[u32], k: usize) -> Result<Teacher, String> {
        if !self.opts.ppl || !self.opts.ppl_dump || self.pf == 0 {
            return Err("engine was loaded without ppl_dump".into());
        }
        let v = self.cfg.vocab;
        if k == 0 || k > v {
            return Err(format!("teacher k {k} outside 1..={v}"));
        }
        let n = tokens.len().saturating_sub(1);
        let mut t = Teacher { k, idx: vec![0; n * k], lp: vec![0.0; n * k], tail: vec![0.0; n] };
        self.begin(tokens)?;
        let mut logits = vec![0f32; self.pf * v];
        let mut start = 0;
        while start < tokens.len() {
            let nt = (tokens.len() - start).min(self.pf);
            self.launch_on(if nt == self.pf { "ppl" } else { "pplx" }, 1, std::ptr::null_mut())?;
            self.sync()?;
            let rows = nt.min(n.saturating_sub(start));
            if rows > 0 {
                ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(logits.as_mut_ptr() as *mut c_void, self.ppl_log, rows * v * 4) }, "logits DtoH")?;
                let (ib, lb, tb) = (&mut t.idx[start * k..(start + rows) * k], &mut t.lp[start * k..(start + rows) * k], &mut t.tail[start..start + rows]);
                let nth = std::thread::available_parallelism().map_or(4, |x| x.get()).min(rows);
                let per = rows.div_ceil(nth);
                std::thread::scope(|sc| {
                    for (((ic, lc), tc), zc) in ib.chunks_mut(per * k).zip(lb.chunks_mut(per * k)).zip(tb.chunks_mut(per)).zip(logits[..rows * v].chunks(per * v)) {
                        sc.spawn(move || {
                            let mut ord: Vec<u32> = Vec::with_capacity(v);
                            for (r, z) in zc.chunks(v).enumerate() {
                                let mx = z.iter().fold(f32::MIN, |a, &b| a.max(b));
                                let lse = mx as f64 + z.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
                                ord.clear();
                                ord.extend(0..v as u32);
                                ord.select_nth_unstable_by(k - 1, |&a, &b| z[b as usize].total_cmp(&z[a as usize]));
                                let mut top = ord[..k].to_vec();
                                top.sort_unstable();
                                let mut mass = 0f64;
                                for (j, &i) in top.iter().enumerate() {
                                    let l = z[i as usize] as f64 - lse;
                                    ic[r * k + j] = i as i32;
                                    lc[r * k + j] = l as f32;
                                    mass += l.exp();
                                }
                                let rest = 1.0 - mass;
                                tc[r] = if rest > 1e-12 { rest.ln() as f32 } else { -1e30 };
                            }
                        });
                    }
                });
            }
            start += nt;
        }
        Ok(t)
    }

    /// Uploads the teacher distributions for the next `nll_kl` (positions of the same
    /// tokens as given to `teacher_topk`).
    pub fn set_teacher(&self, t: &Teacher) -> Result<(), String> {
        if !self.opts.ppl || self.opts.ppl_k != t.k || self.pf == 0 {
            return Err(format!("engine was loaded without ppl_k = {}", t.k));
        }
        if t.tail.len() >= self.opts.max_ctx {
            return Err("teacher longer than the context".into());
        }
        if t.idx.len() != t.tail.len() * t.k || t.lp.len() != t.idx.len() {
            return Err("teacher arrays of different lengths".into());
        }
        let cu = &self.gpu.cu;
        self.sync()?;
        upload(cu, self.tk_idx, as_bytes(&t.idx))?;
        upload(cu, self.tk_lp, as_bytes(&t.lp))?;
        upload(cu, self.tk_tail, as_bytes(&t.tail))?;
        self.tk_len.set(t.tail.len());
        Ok(())
    }

    /// `nll` and, per position, the KL divergence of this model's next-token
    /// distribution from the teacher's (`set_teacher`; its top k plus the rest as one
    /// outcome).
    pub fn nll_kl(&self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        if self.opts.ppl_k == 0 {
            return Err("engine was loaded without ppl_k".into());
        }
        if self.tk_len.get() != tokens.len().saturating_sub(1) {
            return Err(format!("teacher for {} positions, tokens give {}", self.tk_len.get(), tokens.len().saturating_sub(1)));
        }
        let nll = self.nll(tokens)?;
        let mut kl = vec![0f32; nll.len()];
        if !kl.is_empty() {
            ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(kl.as_mut_ptr() as *mut c_void, self.kl_buf, kl.len() * 4) }, "kl DtoH")?;
        }
        Ok((nll, kl))
    }

    /// `nll` through the decoding step kernels (steps of `m` tokens, one of `ms`): checks
    /// the decode attention against the prefill one.
    pub fn nll_decode(&self, tokens: &[u32], m: usize) -> Result<Vec<f32>, String> {
        if self.opts.ppl_k > 0 || self.opts.ppl_dump {
            return Err("nll_decode does not support ppl_k / ppl_dump".into());
        }
        if !self.opts.ppl || !self.opts.ms.contains(&m) {
            return Err(format!("engine was loaded without ppl or step size {m}"));
        }
        self.begin(tokens)?;
        let name = format!("ppld{m}");
        let mut p = 0;
        while p + 1 < tokens.len() {
            self.launch_on(&name, 1, std::ptr::null_mut())?;
            p += m;
        }
        self.sync()?;
        let n = tokens.len() - 1;
        let mut v = vec![0f32; n];
        if n > 0 {
            ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, self.nll_buf, n * 4) }, "nll DtoH")?;
        }
        Ok(v)
    }

    /// Exact re-scores done by the two-stage output head since `begin`.
    pub fn rescored(&self) -> Result<u32, String> {
        Ok(self.read_i32(self.st + 12, 1)?[0] as u32)
    }

    /// Per-kernel device time of one decode step at the current sequence position
    /// (after `prompt` has been processed): each kernel of the step is launched on
    /// its own between events.  Returns (name, calls per step, total us per step,
    /// registers, local bytes), plus the graph replay time per step.
    pub fn profile_step(&self, prompt: &[u32], reps: usize, m: usize) -> Result<(Vec<(String, usize, f64, i32, i32)>, f64), String> {
        let cu = &self.gpu.cu;
        self.begin(prompt)?;
        self.queue_prompt(prompt.len())?;
        self.sync()?;
        let ks = self.step_kernels(m, Head::Last)?;
        let mut ev = [std::ptr::null_mut(); 2];
        let mut acc: Vec<(String, usize, f64, i32, i32)> = Vec::new();
        unsafe {
            for e in ev.iter_mut() {
                ck(cu, (cu.cuEventCreate)(e, 0), "cuEventCreate")?;
            }
            for kn in ks.iter() {
                let name = kn.name.to_string();
                let mut ms = 0f32;
                (cu.cuEventRecord)(ev[0], self.stream);
                for _ in 0..reps {
                    self.launch_kern(kn);
                }
                (cu.cuEventRecord)(ev[1], self.stream);
                ck(cu, (cu.cuEventSynchronize)(ev[1]), "profile")?;
                (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
                let us = ms as f64 * 1e3 / reps as f64;
                let (mut regs, mut local) = (0, 0);
                (cu.cuFuncGetAttribute)(&mut regs, cuda::CU_FUNC_ATTRIBUTE_NUM_REGS, kn.f);
                (cu.cuFuncGetAttribute)(&mut local, cuda::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kn.f);
                match acc.iter_mut().find(|e| e.0 == name) {
                    Some(e) => {
                        e.1 += 1;
                        e.2 += us;
                    }
                    None => acc.push((name, 1, us, regs, local)),
                }
            }
            // whole-step graph replay (the finish kernel advances the position each time)
            let mut ms = 0f32;
            (cu.cuEventRecord)(ev[0], self.stream);
            self.launch(m, true, reps)?;
            (cu.cuEventRecord)(ev[1], self.stream);
            ck(cu, (cu.cuEventSynchronize)(ev[1]), "profile graph")?;
            (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
            for e in ev {
                (cu.cuEventDestroy_v2)(e);
            }
            Ok((acc, ms as f64 * 1e3 / reps as f64))
        }
    }

    /// Per-kernel device time of prompt processing: `chunks` full chunks of `pf`
    /// tokens (positions 0 .. chunks pf), each kernel of a chunk timed on its own
    /// between events, in order, then the chunk finished as the "pf" graph does.
    /// Returns (name, calls per chunk, mean us per chunk, registers, local bytes) and
    /// the mean replay time of the whole "pf" graph per chunk on a second pass.
    pub fn profile_prefill(&self, chunks: usize) -> Result<(Vec<(String, usize, f64, i32, i32)>, f64), String> {
        if self.pf == 0 || chunks == 0 {
            return Err("profile_prefill needs prefill chunks (pf > 0) and chunks >= 1".into());
        }
        let cu = &self.gpu.cu;
        let vocab = self.cfg.vocab as u32;
        let prompt: Vec<u32> = (0..(chunks * self.pf) as u32).map(|i| (1000 + i % 5000) % vocab).collect();
        let ks = self.prefill_kernels(false, false)?;
        let fin = self.kern("finish", "k_finish", (1, 1), 1, vec![self.pf as i32, 0])?;
        let mut ev = [std::ptr::null_mut(); 2];
        let mut acc: Vec<(String, usize, f64, i32, i32)> = Vec::new();
        unsafe {
            for e in ev.iter_mut() {
                ck(cu, (cu.cuEventCreate)(e, 0), "cuEventCreate")?;
            }
            self.begin(&prompt)?;
            self.sync()?;
            for _ in 0..chunks {
                for kn in ks.iter() {
                    let name = kn.name.to_string();
                    let mut ms = 0f32;
                    (cu.cuEventRecord)(ev[0], self.stream);
                    ck(cu, self.launch_kern(kn), "profiled kernel")?;
                    (cu.cuEventRecord)(ev[1], self.stream);
                    ck(cu, (cu.cuEventSynchronize)(ev[1]), "profile")?;
                    (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
                    let us = ms as f64 * 1e3 / chunks as f64;
                    let (mut regs, mut local) = (0, 0);
                    (cu.cuFuncGetAttribute)(&mut regs, cuda::CU_FUNC_ATTRIBUTE_NUM_REGS, kn.f);
                    (cu.cuFuncGetAttribute)(&mut local, cuda::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kn.f);
                    match acc.iter_mut().find(|e| e.0 == name) {
                        Some(e) => {
                            e.1 += 1;
                            e.2 += us;
                        }
                        None => acc.push((name, 1, us, regs, local)),
                    }
                }
                ck(cu, self.launch_kern(&fin), "k_finish")?;
            }
            self.sync()?;
            for e in acc.iter_mut() {
                e.1 /= chunks;
            }
            // the same chunks through the captured graph
            self.begin(&prompt)?;
            self.sync()?;
            let mut ms = 0f32;
            (cu.cuEventRecord)(ev[0], self.stream);
            for _ in 0..chunks {
                self.launch_on("pf", 1, self.stream)?;
            }
            (cu.cuEventRecord)(ev[1], self.stream);
            ck(cu, (cu.cuEventSynchronize)(ev[1]), "profile graph")?;
            (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
            for e in ev {
                (cu.cuEventDestroy_v2)(e);
            }
            Ok((acc, ms as f64 * 1e3 / chunks as f64))
        }
    }

    /// Wall time (ms) to process a prompt through the normal prompt path, up to and
    /// including the first generated token.
    pub fn time_prompt(&self, prompt: &[u32]) -> Result<f64, String> {
        self.begin(prompt)?;
        let t0 = Instant::now();
        self.queue_prompt(prompt.len())?;
        self.sync()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    /// Logits of the last prompt position, computed through the normal prompt path
    /// (prefill chunks + small steps); requires `nlog` >= prompt length.
    pub fn last_logits(&self, prompt: &[u32]) -> Result<Vec<f32>, String> {
        if self.opts.nlog < prompt.len() {
            return Err("engine was loaded with nlog < prompt length".into());
        }
        self.begin(prompt)?;
        self.queue_prompt(prompt.len())?;
        self.sync()?;
        let v = self.cfg.vocab;
        let mut row = vec![0f32; v];
        let src = self.logits + ((prompt.len() - 1) * v * 4) as u64;
        ck(&self.gpu.cu, unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(row.as_mut_ptr() as *mut c_void, src, v * 4) }, "logits DtoH")?;
        Ok(row)
    }

    /// Run the prompt through the model and return the logits of the first
    /// `min(nlog, len)` positions (requires `nlog` > 0 at load time).
    pub fn prompt_logits(&self, prompt: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let n = self.opts.nlog.min(prompt.len());
        if n == 0 {
            return Err("engine was loaded with nlog = 0".into());
        }
        self.begin(prompt)?;
        self.launch(1, true, n)?;
        self.sync()?;
        let v = self.cfg.vocab;
        let mut flat = vec![0f32; n * v];
        ck(
            &self.gpu.cu,
            unsafe { (self.gpu.cu.cuMemcpyDtoH_v2)(flat.as_mut_ptr() as *mut c_void, self.logits, n * v * 4) },
            "logits DtoH",
        )?;
        Ok(flat.chunks(v).map(|c| c.to_vec()).collect())
    }
}

impl Drop for LlmEngine {
    fn drop(&mut self) {
        let cu = &self.gpu.cu;
        unsafe {
            if !self.stream.is_null() {
                (cu.cuStreamSynchronize)(self.stream);
            }
            for g in &self.graphs {
                (cu.cuGraphExecDestroy)(g.exec);
                (cu.cuGraphDestroy)(g.graph);
            }
            (cu.cuMemFree_v2)(self.wbuf);
            (cu.cuMemFree_v2)(self.rbuf);
            if self.abuf != 0 {
                (cu.cuMemFree_v2)(self.abuf);
            }
            if self.hacc != 0 {
                (cu.cuMemFree_v2)(self.hacc);
            }
            if !self.host_emb.is_null() {
                (cu.cuMemFreeHost)(self.host_emb);
            }
            if !self.host_lm.is_null() {
                (cu.cuMemFreeHost)(self.host_lm);
            }
        }
    }
}
