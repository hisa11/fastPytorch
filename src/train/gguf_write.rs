//! Minimal GGUF v3 writer (metadata + F32 / F16 tensors), the format the inference
//! engine loads.

use std::io::Write;

pub enum Meta {
    U32(u32),
    F32(f32),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

#[derive(Default)]
pub struct GgufWriter {
    kv: Vec<(String, Meta)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

const ALIGN: usize = 32;

fn put_str(w: &mut Vec<u8>, s: &str) {
    w.extend((s.len() as u64).to_le_bytes());
    w.extend(s.as_bytes());
}

impl GgufWriter {
    pub fn meta(&mut self, k: &str, v: Meta) {
        self.kv.push((k.to_string(), v));
    }

    /// A row-major matrix `rows x cols` (ggml dims [cols, rows]) as F32, or F16
    /// with `f16`.  A vector when rows == 1 and `vector`.
    pub fn tensor(&mut self, name: &str, data: &[f32], rows: usize, cols: usize, f16: bool) {
        assert_eq!(data.len(), rows * cols, "{name}");
        let dims = if rows == 1 { vec![cols as u64] } else { vec![cols as u64, rows as u64] };
        let bytes: Vec<u8> = if f16 {
            data.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
        } else {
            data.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        self.tensors.push((name.to_string(), dims, if f16 { 1 } else { 0 }, bytes));
    }

    pub fn write(&self, path: &str) -> Result<(), String> {
        let mut h = Vec::new();
        h.extend(b"GGUF");
        h.extend(3u32.to_le_bytes());
        h.extend((self.tensors.len() as u64).to_le_bytes());
        h.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            put_str(&mut h, k);
            match v {
                Meta::U32(x) => {
                    h.extend(4u32.to_le_bytes());
                    h.extend(x.to_le_bytes());
                }
                Meta::F32(x) => {
                    h.extend(6u32.to_le_bytes());
                    h.extend(x.to_le_bytes());
                }
                Meta::Str(s) => {
                    h.extend(8u32.to_le_bytes());
                    put_str(&mut h, s);
                }
                Meta::StrArr(a) => {
                    h.extend(9u32.to_le_bytes());
                    h.extend(8u32.to_le_bytes());
                    h.extend((a.len() as u64).to_le_bytes());
                    for s in a {
                        put_str(&mut h, s);
                    }
                }
                Meta::I32Arr(a) => {
                    h.extend(9u32.to_le_bytes());
                    h.extend(5u32.to_le_bytes());
                    h.extend((a.len() as u64).to_le_bytes());
                    for x in a {
                        h.extend(x.to_le_bytes());
                    }
                }
            }
        }
        let mut off = 0usize;
        for (name, dims, ty, data) in &self.tensors {
            put_str(&mut h, name);
            h.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                h.extend(d.to_le_bytes());
            }
            h.extend(ty.to_le_bytes());
            h.extend((off as u64).to_le_bytes());
            off += data.len().div_ceil(ALIGN) * ALIGN;
        }
        h.resize(h.len().div_ceil(ALIGN) * ALIGN, 0);
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        f.write_all(&h).map_err(|e| e.to_string())?;
        for (_, _, _, data) in &self.tensors {
            f.write_all(data).map_err(|e| e.to_string())?;
            let pad = data.len().div_ceil(ALIGN) * ALIGN - data.len();
            f.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
        }
        f.flush().map_err(|e| e.to_string())
    }
}

/// fp32 -> fp16 bits, round to nearest even.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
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
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}
