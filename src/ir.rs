//! Primitive computation graph, stored as structure-of-arrays.
//!
//! Every tensor is a 2-D row-major matrix `[rows, cols]` (batch/sequence/head axes
//! are folded into rows).  Ops are appended in topological (program) order, which is
//! also the order in which an eager framework would dispatch them.

pub type TId = u32;
pub const NONE: TId = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TKind {
    Input,
    Weight,
    Act,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// [x, gamma, beta] -> LayerNorm over the last axis.
    LayerNorm { eps: f32 },
    /// [a(M,K), w(N,K)] -> a @ w^T  (PyTorch `Linear` weight layout).
    MatMul,
    /// [x(M,N), b(N)] -> x + b
    BiasAdd,
    /// [x] -> GELU (tanh approximation)
    Gelu,
    /// [a, b] -> a + b
    Add,
    /// [x(M,C)] -> x[:, start..start+len]  (materialised copy, like `.contiguous()`)
    SliceCols { start: u32, len: u32 },
    /// [q(T,D), k(T,D)] -> scores (B*H*S, S) = scale * q_h k_h^T
    AttnScores { b: u32, s: u32, h: u32, dh: u32, scale: f32 },
    /// [x(R,S)] -> row-wise softmax with causal mask (row r is query r % S)
    CausalSoftmax { s: u32 },
    /// [p(B*H*S,S), v(T,D)] -> out(T,D) = p_h @ v_h (heads concatenated)
    AttnApply { b: u32, s: u32, h: u32, dh: u32 },
}

#[derive(Default)]
pub struct Graph {
    // ---- tensor table (SoA) ----
    pub t_rows: Vec<u32>,
    pub t_cols: Vec<u32>,
    pub t_kind: Vec<TKind>,
    pub t_name: Vec<String>,
    /// Host payload of weights (PyTorch layout); empty for non-weights.
    pub t_data: Vec<Vec<f32>>,
    // ---- op table (SoA) ----
    pub op: Vec<Op>,
    pub op_in: Vec<[TId; 3]>,
    pub op_out: Vec<TId>,
    // ---- interface ----
    pub inputs: Vec<TId>,
    pub outputs: Vec<TId>,
}

impl Graph {
    fn add_tensor(&mut self, name: &str, rows: usize, cols: usize, kind: TKind, data: Vec<f32>) -> TId {
        let id = self.t_rows.len() as TId;
        self.t_rows.push(rows as u32);
        self.t_cols.push(cols as u32);
        self.t_kind.push(kind);
        self.t_name.push(name.to_string());
        self.t_data.push(data);
        id
    }

    pub fn input(&mut self, name: &str, rows: usize, cols: usize) -> TId {
        let id = self.add_tensor(name, rows, cols, TKind::Input, Vec::new());
        self.inputs.push(id);
        id
    }

    pub fn weight(&mut self, name: &str, rows: usize, cols: usize, data: Vec<f32>) -> TId {
        assert_eq!(data.len(), rows * cols, "weight {name}");
        self.add_tensor(name, rows, cols, TKind::Weight, data)
    }

    /// Append an op producing a fresh activation tensor.
    pub fn push(&mut self, op: Op, ins: &[TId], rows: usize, cols: usize, name: &str) -> TId {
        assert!(ins.len() <= 3);
        let out = self.add_tensor(name, rows, cols, TKind::Act, Vec::new());
        let mut a = [NONE; 3];
        a[..ins.len()].copy_from_slice(ins);
        self.op.push(op);
        self.op_in.push(a);
        self.op_out.push(out);
        out
    }

    pub fn mark_output(&mut self, t: TId) {
        self.outputs.push(t);
    }

    pub fn num_tensors(&self) -> usize {
        self.t_rows.len()
    }
    pub fn rows(&self, t: TId) -> usize {
        self.t_rows[t as usize] as usize
    }
    pub fn cols(&self, t: TId) -> usize {
        self.t_cols[t as usize] as usize
    }
    pub fn numel(&self, t: TId) -> usize {
        self.rows(t) * self.cols(t)
    }
    pub fn kind(&self, t: TId) -> TKind {
        self.t_kind[t as usize]
    }
    pub fn is_output(&self, t: TId) -> bool {
        self.outputs.contains(&t)
    }

    /// For every tensor: the ops reading it.
    pub fn consumers(&self) -> Vec<Vec<u32>> {
        let mut c = vec![Vec::new(); self.num_tensors()];
        for (i, ins) in self.op_in.iter().enumerate() {
            for &t in ins.iter().filter(|&&t| t != NONE) {
                c[t as usize].push(i as u32);
            }
        }
        c
    }

    /// For every tensor: the op producing it (NONE for inputs/weights).
    pub fn producers(&self) -> Vec<u32> {
        let mut p = vec![NONE; self.num_tensors()];
        for (i, &o) in self.op_out.iter().enumerate() {
            p[o as usize] = i as u32;
        }
        p
    }

    pub fn weight_bytes(&self) -> usize {
        (0..self.num_tensors())
            .filter(|&t| self.t_kind[t] == TKind::Weight)
            .map(|t| self.numel(t as TId) * 4)
            .sum()
    }
}
