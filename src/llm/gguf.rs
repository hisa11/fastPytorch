//! GGUF (v2/v3) reader: metadata, tensor directory, positional reads of tensor data,
//! and CPU dequantisation of the block formats used by the Llama 3 files we load
//! (F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q6_K).  The file is never read whole: each tensor is
//! fetched with one positional read straight into the caller's buffer.
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::U16(v) => Some(v as u64),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::U32(v) => Some(v as u64),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::U64(v) => Some(v),
            Value::I64(v) => u64::try_from(v).ok(),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

/// ggml tensor types (ggml.h numbering).
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q8_0: u32 = 8;
pub const Q6_K: u32 = 14;
pub const BF16: u32 = 30;

/// (elements per block, bytes per block, name)
pub fn type_info(ty: u32) -> Option<(usize, usize, &'static str)> {
    Some(match ty {
        F32 => (1, 4, "F32"),
        F16 => (1, 2, "F16"),
        Q4_0 => (32, 18, "Q4_0"),
        Q4_1 => (32, 20, "Q4_1"),
        6 => (32, 22, "Q5_0"),
        7 => (32, 24, "Q5_1"),
        Q8_0 => (32, 34, "Q8_0"),
        10 => (256, 84, "Q2_K"),
        11 => (256, 110, "Q3_K"),
        12 => (256, 144, "Q4_K"),
        13 => (256, 176, "Q5_K"),
        Q6_K => (256, 210, "Q6_K"),
        BF16 => (1, 2, "BF16"),
        _ => return None,
    })
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (inner) dimension
    pub dims: Vec<u64>,
    pub ty: u32,
    /// absolute file offset of the first byte
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn type_name(&self) -> &'static str {
        type_info(self.ty).map(|t| t.2).unwrap_or("?")
    }
}

pub struct Gguf {
    pub path: String,
    file: File,
    pub version: u32,
    pub kv: HashMap<String, Value>,
    pub kv_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    pub data_offset: u64,
}

struct Rd<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).map_err(|e| format!("gguf: truncated header ({e})"))?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > (1 << 30) {
            return Err(format!("gguf: string length {n} is implausible"));
        }
        let mut b = vec![0u8; n as usize];
        self.r.read_exact(&mut b).map_err(|e| format!("gguf: truncated string ({e})"))?;
        self.pos += n;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U8(self.bytes::<1>()?[0]),
            1 => Value::I8(self.bytes::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            3 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.bytes()?)),
            6 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > (1 << 28) {
                    return Err(format!("gguf: array length {n} is implausible"));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(format!("gguf: unknown value type {ty}")),
        })
    }
}

impl Gguf {
    pub fn open(path: &str) -> Result<Gguf, String> {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let flen = file.metadata().map_err(|e| e.to_string())?.len();
        let mut rd = Rd { r: BufReader::with_capacity(1 << 20, file.try_clone().map_err(|e| e.to_string())?), pos: 0 };
        let magic = rd.bytes::<4>()?;
        if &magic != b"GGUF" {
            return Err(format!("{path}: not a GGUF file"));
        }
        let version = rd.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("{path}: unsupported GGUF version {version}"));
        }
        let n_tensors = rd.u64()?;
        let n_kv = rd.u64()?;
        let mut kv = HashMap::new();
        let mut kv_order = Vec::new();
        for _ in 0..n_kv {
            let k = rd.string()?;
            let ty = rd.u32()?;
            let v = rd.value(ty)?;
            kv_order.push(k.clone());
            kv.insert(k, v);
        }
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = rd.string()?;
            let nd = rd.u32()?;
            if nd > 4 {
                return Err(format!("gguf: tensor {name} has {nd} dims"));
            }
            let mut dims = Vec::new();
            for _ in 0..nd {
                dims.push(rd.u64()?);
            }
            let ty = rd.u32()?;
            let offset = rd.u64()?;
            let (be, bb, _) = type_info(ty).ok_or_else(|| format!("gguf: tensor {name} has unsupported type {ty}"))?;
            let numel: u64 = dims.iter().product();
            if dims.first().copied().unwrap_or(1) % be as u64 != 0 {
                return Err(format!("gguf: tensor {name}: inner dim not a multiple of the block size"));
            }
            tensors.push(TensorInfo { name, dims, ty, offset, nbytes: numel / be as u64 * bb as u64 });
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);
        let data_offset = rd.pos.div_ceil(align) * align;
        let _ = rd.r.seek(SeekFrom::Start(0));
        let mut by_name = HashMap::new();
        for (i, t) in tensors.iter_mut().enumerate() {
            t.offset += data_offset;
            if t.offset + t.nbytes > flen {
                return Err(format!("gguf: tensor {} extends past the end of the file", t.name));
            }
            by_name.insert(t.name.clone(), i);
        }
        Ok(Gguf { path: path.to_string(), file, version, kv, kv_order, tensors, by_name, data_offset })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }
    pub fn u64(&self, key: &str) -> Result<u64, String> {
        self.get(key).and_then(|v| v.as_u64()).ok_or_else(|| format!("gguf: missing integer key {key}"))
    }
    pub fn f64(&self, key: &str) -> Result<f64, String> {
        self.get(key).and_then(|v| v.as_f64()).ok_or_else(|| format!("gguf: missing float key {key}"))
    }
    pub fn str(&self, key: &str) -> Result<&str, String> {
        self.get(key).and_then(|v| v.as_str()).ok_or_else(|| format!("gguf: missing string key {key}"))
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }
    pub fn need(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensor(name).ok_or_else(|| format!("gguf: missing tensor {name}"))
    }

    /// Raw bytes of a tensor (one positional read).
    pub fn read_into(&self, t: &TensorInfo, dst: &mut [u8]) -> Result<(), String> {
        assert_eq!(dst.len() as u64, t.nbytes);
        self.file.read_exact_at(dst, t.offset).map_err(|e| format!("{}: reading {}: {e}", self.path, t.name))
    }
    pub fn read(&self, t: &TensorInfo) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; t.nbytes as usize];
        self.read_into(t, &mut v)?;
        Ok(v)
    }
    /// Raw bytes of rows [r0, r1) of a 2-D tensor (rows = dims[1]).
    pub fn read_rows(&self, t: &TensorInfo, r0: u64, r1: u64) -> Result<Vec<u8>, String> {
        let rb = row_bytes(t);
        let mut v = vec![0u8; ((r1 - r0) * rb) as usize];
        self.file
            .read_exact_at(&mut v, t.offset + r0 * rb)
            .map_err(|e| format!("{}: reading {}: {e}", self.path, t.name))?;
        Ok(v)
    }
}

/// Bytes of one row (dims[0] elements) of a tensor.
pub fn row_bytes(t: &TensorInfo) -> u64 {
    let (be, bb, _) = type_info(t.ty).unwrap();
    t.dims[0] / be as u64 * bb as u64
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn h(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Dequantise `n` consecutive elements (a whole number of blocks) of type `ty`.
pub fn dequant(ty: u32, src: &[u8], n: usize, dst: &mut [f32]) -> Result<(), String> {
    let (be, bb, name) = type_info(ty).ok_or("unsupported type")?;
    assert!(n % be == 0 && src.len() >= n / be * bb && dst.len() >= n);
    match ty {
        F32 => {
            for i in 0..n {
                dst[i] = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        F16 => {
            for i in 0..n {
                dst[i] = h(src, 2 * i);
            }
        }
        BF16 => {
            for i in 0..n {
                dst[i] = f32::from_bits((u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32) << 16);
            }
        }
        Q4_0 => {
            for b in 0..n / 32 {
                let blk = &src[b * 18..b * 18 + 18];
                let d = h(blk, 0);
                for j in 0..16 {
                    let q = blk[2 + j];
                    dst[b * 32 + j] = ((q & 0xf) as i32 - 8) as f32 * d;
                    dst[b * 32 + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        Q4_1 => {
            for b in 0..n / 32 {
                let blk = &src[b * 20..b * 20 + 20];
                let (d, m) = (h(blk, 0), h(blk, 2));
                for j in 0..16 {
                    let q = blk[4 + j];
                    dst[b * 32 + j] = (q & 0xf) as f32 * d + m;
                    dst[b * 32 + j + 16] = (q >> 4) as f32 * d + m;
                }
            }
        }
        Q8_0 => {
            for b in 0..n / 32 {
                let blk = &src[b * 34..b * 34 + 34];
                let d = h(blk, 0);
                for j in 0..32 {
                    dst[b * 32 + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        Q6_K => {
            for b in 0..n / 256 {
                let blk = &src[b * 210..b * 210 + 210];
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                let d = h(blk, 208);
                let y = &mut dst[b * 256..b * 256 + 256];
                for half in 0..2 {
                    let (ql, qh, sc, y) = (&ql[half * 64..], &qh[half * 32..], &sc[half * 8..], &mut y[half * 128..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        _ => return Err(format!("dequantisation of {name} not implemented")),
    }
    Ok(())
}
