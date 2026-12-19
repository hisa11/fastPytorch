//! Tiny tensor container shared with Python (bench/models.py::load_export):
//! u32 count, then per tensor: u32 name_len, name, u32 ndim, u64 dims[ndim], f32 data.
use std::io::Write;

pub fn write(path: &str, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&(tensors.len() as u32).to_le_bytes())?;
    for (name, dims, data) in tensors {
        assert_eq!(dims.iter().product::<usize>(), data.len(), "{name}");
        f.write_all(&(name.len() as u32).to_le_bytes())?;
        f.write_all(name.as_bytes())?;
        f.write_all(&(dims.len() as u32).to_le_bytes())?;
        for &d in dims {
            f.write_all(&(d as u64).to_le_bytes())?;
        }
        for &x in data {
            f.write_all(&x.to_le_bytes())?;
        }
    }
    f.flush()
}
