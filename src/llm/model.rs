//! Llama 3 model description and host-side weight preparation.
//!
//! Every linear layer is stored on the device in a split 4-bit layout derived from
//! GGUF Q4_0 (`[rows][K/32][16 B]` nibbles followed by `[rows][K/32]` fp16 scales), so
//! a warp streams 512 contiguous bytes of nibbles per instruction and the scales in a
//! separate coalesced stream.  Rows are reordered once at load time:
//!   * q, k, v are concatenated into one [q | k | v] matrix (one GEMV per layer),
//!   * gate and up are interleaved row by row (g0, u0, g1, u1, ...) so the warp that
//!     owns a (gate, up) pair applies SwiGLU in registers and writes only h.
//! Tensors stored in other block formats (Q4_1, Q6_K, F16 in some files) are
//! requantised to Q4_0 with ggml's reference rounding where the 4-bit layout is
//! required (only the draft model needs this); the 8B output layer keeps its F16 rows.
use super::gguf::{self, Gguf, TensorInfo};

#[derive(Clone, Debug)]
pub struct LlmConfig {
    pub name: String,
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f64,
    /// per rotation pair: angle = position * inv_freq[i]
    pub inv_freq: Vec<f32>,
    pub tied_output: bool,
}

impl LlmConfig {
    pub fn from_gguf(g: &Gguf) -> Result<LlmConfig, String> {
        let arch = g.str("general.architecture")?;
        if arch != "llama" {
            return Err(format!("architecture {arch} not supported (need llama)"));
        }
        let k = |s: &str| g.u64(&format!("llama.{s}")).map(|v| v as usize);
        let d = k("embedding_length")?;
        let n_head = k("attention.head_count")?;
        let n_kv = k("attention.head_count_kv").unwrap_or(n_head);
        let hd = k("attention.key_length").unwrap_or(d / n_head);
        let vocab = g.need("token_embd.weight")?.dims[1] as usize;
        let rope_base = g.f64("llama.rope.freq_base").unwrap_or(10000.0);
        let rot = k("rope.dimension_count").unwrap_or(hd);
        if rot != hd {
            return Err("partial rotary embeddings not supported".into());
        }
        let factors: Vec<f32> = match g.tensor("rope_freqs.weight") {
            Some(t) => {
                let raw = g.read(t)?;
                let mut f = vec![0f32; t.numel() as usize];
                gguf::dequant(t.ty, &raw, f.len(), &mut f)?;
                f
            }
            None => vec![1.0; hd / 2],
        };
        let inv_freq = (0..hd / 2)
            .map(|i| (rope_base.powf(-2.0 * i as f64 / hd as f64) / factors[i] as f64) as f32)
            .collect();
        Ok(LlmConfig {
            name: g.str("general.name").unwrap_or("?").to_string(),
            n_layer: k("block_count")?,
            d,
            n_head,
            n_kv,
            hd,
            ffn: k("feed_forward_length")?,
            vocab,
            eps: g.f64("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            rope_base,
            inv_freq,
            tied_output: g.tensor("output.weight").is_none(),
        })
    }
    pub fn nq(&self) -> usize {
        self.n_head * self.hd
    }
    pub fn nkv(&self) -> usize {
        self.n_kv * self.hd
    }
}

/// Split 4-bit matrix: nibbles [rows][K/32][16] and fp16 scales [rows][K/32].
pub struct Q4Mat {
    pub rows: usize,
    pub k: usize,
    pub qs: Vec<u8>,
    pub d: Vec<u16>,
}

impl Q4Mat {
    pub fn new(rows: usize, k: usize) -> Q4Mat {
        Q4Mat { rows, k, qs: vec![0; rows * k / 2], d: vec![0; rows * k / 32] }
    }
    /// Copy one source row (raw Q4_0 blocks) into row `dst`.
    fn put_q4_0_row(&mut self, dst: usize, raw: &[u8]) {
        let nb = self.k / 32;
        for b in 0..nb {
            let blk = &raw[b * 18..b * 18 + 18];
            self.d[dst * nb + b] = u16::from_le_bytes([blk[0], blk[1]]);
            self.qs[(dst * nb + b) * 16..(dst * nb + b) * 16 + 16].copy_from_slice(&blk[2..18]);
        }
    }
    /// Quantise one f32 row into row `dst` (ggml quantize_row_q4_0_ref rounding).
    pub fn put_f32_row(&mut self, dst: usize, x: &[f32]) {
        let nb = self.k / 32;
        for b in 0..nb {
            let xs = &x[b * 32..b * 32 + 32];
            let (mut amax, mut max) = (0f32, 0f32);
            for &v in xs {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let dh = f32_to_f16(d);
            self.d[dst * nb + b] = dh;
            for j in 0..16 {
                let q0 = ((xs[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                let q1 = ((xs[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                self.qs[(dst * nb + b) * 16 + j] = q0 | (q1 << 4);
            }
        }
    }
    pub fn bytes(&self) -> usize {
        self.qs.len() + self.d.len() * 2
    }

    /// Repack into the tensor-core layout read by the `w4_mma` kernel.
    ///
    /// Rows are grouped by 32 (two m16 tiles), K by 32 (one Q4_0 block = two k16
    /// slabs).  Each (row group, k block) owns 512 contiguous bytes of nibbles: lane L
    /// (g = L/4, t = L%4) reads 16 bytes = 4 words, word (tile, slab) holding exactly
    /// its mma.m16n8k16 A fragment a0..a7 = (g,2t) (g,2t+1) (g+8,2t) (g+8,2t+1)
    /// (g,2t+8) (g,2t+9) (g+8,2t+8) (g+8,2t+9) at nibble positions 0,4,1,5,2,6,3,7, so
    /// that two LOP3 per nibble pair produce the fp16x2 registers directly.  Scales go
    /// to a separate array, 32 per (row group, k block), ordered [g][g, g+8, 16+g, 24+g]
    /// so lane L reads its four rows' scales with one 8-byte load.
    pub fn to_mma(&self) -> (Vec<u8>, Vec<u16>) {
        assert!(self.rows % 32 == 0 && self.k % 32 == 0, "w4 mma layout needs multiples of 32");
        let nb = self.k / 32;
        let ng = self.rows / 32;
        let mut qs = vec![0u8; self.rows * self.k / 2];
        let mut sd = vec![0u16; self.rows * nb];
        let src = &self.qs;
        let nib = |r: usize, k: usize| -> u32 {
            let byte = src[(r * nb + k / 32) * 16 + (k % 16)];
            (if k % 32 < 16 { byte & 15 } else { byte >> 4 }) as u32
        };
        const POS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let per = ng.div_ceil(nthreads);
        std::thread::scope(|sc| {
            for (ci, (qc, sdc)) in qs.chunks_mut(per * nb * 512).zip(sd.chunks_mut(per * nb * 32)).enumerate() {
                let nib = &nib;
                let d = &self.d;
                sc.spawn(move || {
                    for (li, rg) in (ci * per..(ci * per + qc.len() / (nb * 512))).enumerate() {
                        for kb in 0..nb {
                            let base = (li * nb + kb) * 512;
                            for lane in 0..32 {
                                let (g, t) = (lane / 4, lane % 4);
                                let rows = [g, g, g + 8, g + 8, g, g, g + 8, g + 8];
                                let cols = [2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9];
                                for mt in 0..2 {
                                    for s in 0..2 {
                                        let mut w = 0u32;
                                        for i in 0..8 {
                                            w |= nib(rg * 32 + mt * 16 + rows[i], kb * 32 + s * 16 + cols[i]) << (4 * POS[i]);
                                        }
                                        let off = base + lane * 16 + (mt * 2 + s) * 4;
                                        qc[off..off + 4].copy_from_slice(&w.to_le_bytes());
                                    }
                                }
                            }
                            for g in 0..8 {
                                for (i, rr) in [g, g + 8, 16 + g, 24 + g].into_iter().enumerate() {
                                    sdc[(li * nb + kb) * 32 + g * 4 + i] = d[(rg * 32 + rr) * nb + kb];
                                }
                            }
                        }
                    }
                });
            }
        });
        (qs, sd)
    }
}

impl Q4Mat {
    /// All rows as f32 (rows x k, row-major).
    pub fn to_f32(&self) -> Vec<f32> {
        let (k, nb) = (self.k, self.k / 32);
        let mut out = vec![0f32; self.rows * k];
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let per = self.rows.div_ceil(nthreads);
        std::thread::scope(|sc| {
            for (ci, oc) in out.chunks_mut(per * k).enumerate() {
                sc.spawn(move || {
                    for (li, row) in oc.chunks_mut(k).enumerate() {
                        let r = ci * per + li;
                        for b in 0..nb {
                            let s = gguf::f16_to_f32(self.d[r * nb + b]);
                            for i in 0..32 {
                                let byte = self.qs[(r * nb + b) * 16 + (i % 16)];
                                let nib = if i < 16 { byte & 15 } else { byte >> 4 };
                                row[b * 32 + i] = (nib as f32 - 8.0) * s;
                            }
                        }
                    }
                });
            }
        });
        out
    }
}

/// Codebook of the low-bit layer weights (ascending): Lloyd-Max levels of a unit
/// Gaussian (rotated weights are close to Gaussian) or uniform odd levels.
pub fn wq_codebook(bits: u32, uniform: bool) -> Vec<f32> {
    match (bits, uniform) {
        (3, false) => vec![-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520],
        (2, false) => vec![-1.5104, -0.4528, 0.4528, 1.5104],
        (3, true) => (-7..=7).step_by(2).map(|x| x as f32).collect(),
        _ => vec![-3.0, -1.0, 1.0, 3.0],
    }
}

/// Index of the nearest level of an ascending codebook.
pub fn cb_index(cb: &[f32], y: f32) -> usize {
    let mut i = 0;
    while i + 1 < cb.len() && y > 0.5 * (cb[i] + cb[i + 1]) {
        i += 1;
    }
    i
}

/// Rotate every row (rows x k) by the block Walsh-Hadamard matrix (blocks of
/// had_block(k)), with `signs` after negating the inputs i with rsign(i):
/// W -> W D H, matching the run-time rotation x -> H D x of the activations.
pub fn rotate_rows(w: &mut [f32], k: usize, signs: bool) {
    let hb = had_block(k);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let rows = w.len() / k;
    let per = rows.div_ceil(nthreads);
    std::thread::scope(|sc| {
        for c in w.chunks_mut(per * k) {
            sc.spawn(move || {
                for row in c.chunks_mut(k) {
                    if signs {
                        for (i, x) in row.iter_mut().enumerate() {
                            if rsign(i) {
                                *x = -*x;
                            }
                        }
                    }
                    for blk in row.chunks_mut(hb) {
                        fwht(blk);
                    }
                }
            });
        }
    });
}

/// Pseudo-random sign of input i for the randomised rotation (true: negate); rsign_f
/// in kernels.rs.
pub fn rsign(i: usize) -> bool {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA77);
    h ^= h >> 13;
    h & 1 == 1
}

/// Low-bit layer matrix: per element a `bits`-bit index into the codebook, per row and
/// `gs` inputs one fp16 scale (value = scale x level).  Row-major before `to_mma`.
pub struct WqMat {
    pub rows: usize,
    pub k: usize,
    pub bits: u32,
    pub gs: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u16>,
}

impl WqMat {
    /// Round to nearest, the scale of each group searched (16 candidates) for the
    /// least squared error.
    pub fn rtn(w: &[f32], rows: usize, k: usize, bits: u32, gs: usize, cb: &[f32]) -> WqMat {
        let ng = k / gs;
        let mut codes = vec![0u8; rows * k];
        let mut scales = vec![0u16; rows * ng];
        let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let per = rows.div_ceil(nthreads);
        std::thread::scope(|sc| {
            for (ci, (cc, scs)) in codes.chunks_mut(per * k).zip(scales.chunks_mut(per * ng)).enumerate() {
                sc.spawn(move || {
                    for li in 0..cc.len() / k {
                        let r = ci * per + li;
                        for gi in 0..ng {
                            let x = &w[r * k + gi * gs..r * k + gi * gs + gs];
                            let (sh, _) = best_scale(x, cb, cmax);
                            scs[li * ng + gi] = sh;
                            let sf = gguf::f16_to_f32(sh);
                            let inv = if sf > 0.0 { 1.0 / sf } else { 0.0 };
                            for (i, &y) in x.iter().enumerate() {
                                cc[li * k + gi * gs + i] = cb_index(cb, y * inv) as u8;
                            }
                        }
                    }
                });
            }
        });
        WqMat { rows, k, bits, gs, codes, scales }
    }

    pub fn bytes(&self) -> usize {
        self.rows * self.k * self.bits as usize / 8 + self.rows * (self.k / self.gs) * 2
    }

    /// Inverse of `to_mma`: row-major codes and scales from the tensor-core layout.
    pub fn from_mma(words: &[u32], sd: &[u16], rows: usize, k: usize, bits: u32, gs: usize) -> WqMat {
        let (nb, ng, b) = (k / 32, k / gs, bits as usize);
        let mut codes = vec![0u8; rows * k];
        let mut scales = vec![0u16; rows * ng];
        for rg in 0..rows / 32 {
            for kb in 0..nb {
                for lane in 0..32 {
                    let (g, t) = (lane / 4, lane % 4);
                    let w: Vec<u32> = (0..b).map(|bi| words[((rg * nb + kb) * b + bi) * 32 + lane]).collect();
                    for e in 0..32 {
                        let (f, j) = (e / 8, e % 8);
                        let (r, h) = (j / 2, j % 2);
                        let (mt, slab) = (f / 2, f % 2);
                        let row = rg * 32 + mt * 16 + g + 8 * (r & 1);
                        let kk = kb * 32 + slab * 16 + 2 * t + 8 * (r >> 1) + h;
                        let mut code = 0u8;
                        for bi in 0..b {
                            let (wd, bit) = chunk_bit(b, e, bi);
                            code |= (((w[wd] >> bit) & 1) as u8) << bi;
                        }
                        codes[row * k + kk] = code;
                    }
                }
            }
            for gi in 0..ng {
                for g in 0..8 {
                    for (i, rr) in [g, g + 8, 16 + g, 24 + g].into_iter().enumerate() {
                        scales[(rg * 32 + rr) * ng + gi] = sd[(rg * ng + gi) * 32 + g * 4 + i];
                    }
                }
            }
        }
        WqMat { rows, k, bits, gs, codes, scales }
    }

    /// Tensor-core layout (wq_mma / wq_gemm in kernels.rs): per (32-row group, 32-wide
    /// k block) `bits` x 32 words, word b of lane L at [b][L]; the lane's 32 codes are
    /// its four A fragments (tile mt, slab s: X[2 mt + s]), fragment element j (register
    /// j / 2, half j % 2) being code 8 f + j of the chunk layout of kernels.rs
    /// (chunk_bit).  Scales: per (row group, scale group) 32 fp16 ordered
    /// [g][g, g+8, 16+g, 24+g] as in Q4Mat::to_mma.
    pub fn to_mma(&self) -> (Vec<u32>, Vec<u16>) {
        assert!(self.rows % 32 == 0 && self.k % 32 == 0 && self.gs % 32 == 0);
        let (nb, ng, bits) = (self.k / 32, self.k / self.gs, self.bits as usize);
        let nrg = self.rows / 32;
        let mut words = vec![0u32; nrg * nb * bits * 32];
        let mut sd = vec![0u16; nrg * ng * 32];
        let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let per = nrg.div_ceil(nthreads);
        std::thread::scope(|sc| {
            for (ci, (wc, sdc)) in words.chunks_mut(per * nb * bits * 32).zip(sd.chunks_mut(per * ng * 32)).enumerate() {
                sc.spawn(move || {
                    for li in 0..wc.len() / (nb * bits * 32) {
                        let rg = ci * per + li;
                        for kb in 0..nb {
                            for lane in 0..32 {
                                let (g, t) = (lane / 4, lane % 4);
                                let mut w = [0u32; 3];
                                for e in 0..32 {
                                    let (f, j) = (e / 8, e % 8);
                                    let (r, h) = (j / 2, j % 2);
                                    let (mt, slab) = (f / 2, f % 2);
                                    let row = rg * 32 + mt * 16 + g + 8 * (r & 1);
                                    let kk = kb * 32 + slab * 16 + 2 * t + 8 * (r >> 1) + h;
                                    let code = self.codes[row * self.k + kk] as u32;
                                    for b in 0..bits {
                                        let (wd, bit) = chunk_bit(bits, e, b);
                                        w[wd] |= ((code >> b) & 1) << bit;
                                    }
                                }
                                for b in 0..bits {
                                    wc[((li * nb + kb) * bits + b) * 32 + lane] = w[b];
                                }
                            }
                        }
                        for gi in 0..ng {
                            for g in 0..8 {
                                for (i, rr) in [g, g + 8, 16 + g, 24 + g].into_iter().enumerate() {
                                    sdc[(li * ng + gi) * 32 + g * 4 + i] = self.scales[(rg * 32 + rr) * ng + gi];
                                }
                            }
                        }
                    }
                });
            }
        });
        (words, sd)
    }
}

/// fp16 scale (searched over 16 candidates around max / max level) of a group and its
/// squared error.
pub fn best_scale(x: &[f32], cb: &[f32], cmax: f32) -> (u16, f32) {
    let am = x.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let (mut best, mut bs) = (f32::MAX, 0u16);
    for c in 0..16 {
        let sh = f32_to_f16(am / cmax * (0.55 + 0.03 * c as f32));
        let sf = gguf::f16_to_f32(sh);
        if sf <= 0.0 {
            continue;
        }
        let inv = 1.0 / sf;
        let e: f32 = x.iter().map(|&y| {
            let d = y - cb[cb_index(cb, y * inv)] * sf;
            d * d
        }).sum();
        if e < best {
            best = e;
            bs = sh;
        }
    }
    (bs, best)
}

/// Word and bit of code bit b of chunk element e (same as chunk_bit in kernels.rs).
pub fn chunk_bit(bits: usize, e: usize, b: usize) -> (usize, u32) {
    if bits == 3 {
        if e < 24 { (e >> 3, (4 * (e & 7) + b) as u32) } else { (b, (4 * (e - 24) + 3) as u32) }
    } else if e < 16 {
        (e >> 3, (4 * (e & 7) + b) as u32)
    } else {
        ((e - 16) >> 3, (4 * ((e - 16) & 7) + 2 + b) as u32)
    }
}

/// fp16 tables of a codebook (low bytes, high bytes of levels 0..7) for byte_perm.
pub fn cb_tables(cb: &[f32]) -> [u32; 4] {
    let mut t = [0u32; 4];
    for (k, &v) in cb.iter().enumerate() {
        let h = f32_to_f16(v) as u32;
        let (w, sh) = (k / 4, 8 * (k % 4));
        t[w] |= (h & 255) << sh;
        t[2 + w] |= (h >> 8) << sh;
    }
    t
}

/// A codebook as int8 levels for the int8 tensor-core path: bytes (two's complement,
/// level k in byte k % 4 of word k / 4) and the scale s with level ~= s x byte.  The
/// multiplier 1 / s is searched in [100, 127] / max |level| for the smallest largest
/// rounding error (exact for the uniform odd-integer grids: then the largest exact one).
pub fn cb_i8(cb: &[f32]) -> ([u32; 2], f32) {
    let lmax = cb.iter().fold(0f32, |m, &v| m.max(v.abs()));
    let err = |m: f32| cb.iter().map(|&v| ((v * m).round() / m - v).abs()).fold(0f32, f32::max);
    let mut best = 127.0 / lmax;
    for i in 0..=2700 {
        let m = (100.0 + i as f32 * 0.01) / lmax;
        // ties: the larger multiplier (more of the int8 range)
        if err(m) <= err(best) {
            best = m;
        }
    }
    let mut t = [0u32; 2];
    for (k, &v) in cb.iter().enumerate() {
        t[k / 4] |= ((v * best).round() as i32 as u8 as u32) << (8 * (k % 4));
    }
    (t, 1.0 / best)
}

/// Orthonormal Walsh-Hadamard transform in place (natural order, length a power of 2).
pub fn fwht(v: &mut [f32]) {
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

/// Hadamard block size for an input dimension: its largest power-of-2 factor, at most 4096.
pub fn had_block(k: usize) -> usize {
    let mut b = 1;
    while b < 4096 && k % (2 * b) == 0 {
        b *= 2;
    }
    b
}

pub fn f32_to_f16(v: f32) -> u16 {
    crate::gpu::engine::f32_to_f16(v)
}

/// Load the given tensors (each [rows][K]) row-mapped into one 4-bit matrix.
/// `place(t, r)` gives the destination row of source row `r` of tensor index `t`.
pub fn load_q4(g: &Gguf, ts: &[&TensorInfo], place: impl Fn(usize, usize) -> usize) -> Result<Q4Mat, String> {
    let k = ts[0].dims[0] as usize;
    let rows: usize = ts.iter().map(|t| t.dims[1] as usize).sum();
    let mut m = Q4Mat::new(rows, k);
    let mut f = vec![0f32; k];
    for (ti, t) in ts.iter().enumerate() {
        if t.dims[0] as usize != k {
            return Err(format!("{}: inner dim {} != {k}", t.name, t.dims[0]));
        }
        let raw = g.read(t)?;
        let rb = gguf::row_bytes(t) as usize;
        for r in 0..t.dims[1] as usize {
            let src = &raw[r * rb..(r + 1) * rb];
            let dst = place(ti, r);
            if t.ty == gguf::Q4_0 {
                m.put_q4_0_row(dst, src);
            } else {
                gguf::dequant(t.ty, src, k, &mut f)?;
                m.put_f32_row(dst, &f);
            }
        }
    }
    Ok(m)
}

/// A whole tensor as f32.
pub fn load_f32(g: &Gguf, t: &TensorInfo) -> Result<Vec<f32>, String> {
    let raw = g.read(t)?;
    let mut v = vec![0f32; t.numel() as usize];
    gguf::dequant(t.ty, &raw, v.len(), &mut v)?;
    Ok(v)
}

/// A whole 2-D tensor as raw little-endian fp16 rows (converting from other types).
pub fn load_f16(g: &Gguf, t: &TensorInfo) -> Result<Vec<u16>, String> {
    if t.ty == gguf::F16 {
        let raw = g.read(t)?;
        return Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
    }
    let k = t.dims[0] as usize;
    let mut out = Vec::with_capacity(t.numel() as usize);
    let mut f = vec![0f32; k];
    let rb = gguf::row_bytes(t) as usize;
    let raw = g.read(t)?;
    for r in 0..t.dims[1] as usize {
        gguf::dequant(t.ty, &raw[r * rb..(r + 1) * rb], k, &mut f)?;
        out.extend(f.iter().map(|&v| f32_to_f16(v)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wq_mma_round_trip() {
        for bits in [2u32, 3] {
            let (rows, k, gs) = (64, 256, 128);
            let mut r = crate::rng::Rng::new(bits as u64);
            let w = r.vec(rows * k, 1.0);
            let cb = wq_codebook(bits, false);
            let m = WqMat::rtn(&w, rows, k, bits, gs, &cb);
            let (words, sd) = m.to_mma();
            let back = WqMat::from_mma(&words, &sd, rows, k, bits, gs);
            assert_eq!(back.codes, m.codes);
            assert_eq!(back.scales, m.scales);
        }
    }
}
