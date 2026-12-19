//! Benchmark workloads.  Must match bench/models.py::CONFIGS.

#[derive(Clone, Copy, Debug)]
pub enum Model {
    /// L x (Linear(D,D) -> GELU(tanh)), input [B, D]
    Mlp { b: usize, d: usize, l: usize },
    /// GPT-2 style pre-LN block with causal MHA, input [B*S, D]
    Block { b: usize, s: usize, d: usize, h: usize },
}

pub const ALL: &[&str] = &["mlp_tiny", "mlp_small", "blk_tiny", "blk_small", "blk_med", "blk_large"];

pub fn get(name: &str) -> Option<Model> {
    Some(match name {
        "mlp_tiny" => Model::Mlp { b: 1, d: 64, l: 4 },
        "mlp_small" => Model::Mlp { b: 8, d: 256, l: 4 },
        "blk_tiny" => Model::Block { b: 1, s: 16, d: 128, h: 4 },
        "blk_small" => Model::Block { b: 1, s: 64, d: 256, h: 4 },
        "blk_med" => Model::Block { b: 4, s: 128, d: 512, h: 8 },
        "blk_large" => Model::Block { b: 8, s: 256, d: 1024, h: 16 },
        _ => return None,
    })
}

/// Forward FLOPs (2 x MAC) of matmul + attention work (same formula as models.py).
pub fn flops(m: &Model) -> u64 {
    match *m {
        Model::Mlp { b, d, l } => (2 * b * d * d * l) as u64,
        Model::Block { b, s, d, .. } => {
            let t = (b * s) as u64;
            let d = d as u64;
            let lin = 2 * t * d * (3 * d + d + 4 * d + 4 * d);
            let attn = 2 * 2 * b as u64 * ((s * (s + 1) / 2) as u64) * d;
            lin + attn
        }
    }
}
