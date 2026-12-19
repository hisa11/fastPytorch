//! Straight-line f64 interpreter of the primitive graph: the correctness oracle.
use crate::cpu::simd::gelu_ref;
use crate::ir::{Graph, NONE, Op, TKind};

pub fn run(g: &Graph, inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let nt = g.num_tensors();
    let mut v: Vec<Vec<f64>> = vec![Vec::new(); nt];
    for (i, &t) in g.inputs.iter().enumerate() {
        v[t as usize] = inputs[i].iter().map(|&x| x as f64).collect();
    }
    for t in 0..nt {
        if g.t_kind[t] == TKind::Weight {
            v[t] = g.t_data[t].iter().map(|&x| x as f64).collect();
        }
    }
    for i in 0..g.op.len() {
        let [a, b, c] = g.op_in[i];
        let out = g.op_out[i];
        let (rows, cols) = (g.rows(out), g.cols(out));
        let get = |t| &v[t as usize];
        let mut o = vec![0f64; rows * cols];
        match g.op[i] {
            Op::LayerNorm { eps } => {
                let (x, gm, bt) = (get(a), get(b), get(c));
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let mean = row.iter().sum::<f64>() / cols as f64;
                    let var = row.iter().map(|z| (z - mean) * (z - mean)).sum::<f64>() / cols as f64;
                    let rstd = 1.0 / (var + eps as f64).sqrt();
                    for j in 0..cols {
                        o[r * cols + j] = (row[j] - mean) * rstd * gm[j] + bt[j];
                    }
                }
            }
            Op::MatMul => {
                let (x, w) = (get(a), get(b));
                let k = g.cols(a);
                for r in 0..rows {
                    for n in 0..cols {
                        o[r * cols + n] = (0..k).map(|kk| x[r * k + kk] * w[n * k + kk]).sum();
                    }
                }
            }
            Op::BiasAdd => {
                let (x, bb) = (get(a), get(b));
                for r in 0..rows {
                    for j in 0..cols {
                        o[r * cols + j] = x[r * cols + j] + bb[j];
                    }
                }
            }
            Op::Gelu => o.iter_mut().zip(get(a)).for_each(|(o, &x)| *o = gelu_ref(x)),
            Op::Add => {
                let (x, y) = (get(a), get(b));
                o.iter_mut().enumerate().for_each(|(i, o)| *o = x[i] + y[i]);
            }
            Op::SliceCols { start, len } => {
                let x = get(a);
                let c0 = g.cols(a);
                for r in 0..rows {
                    for j in 0..len as usize {
                        o[r * cols + j] = x[r * c0 + start as usize + j];
                    }
                }
            }
            Op::AttnScores { b: bb, s, h, dh, scale } => {
                let (q, k) = (get(a), get(b));
                let (bb, s, h, dh) = (bb as usize, s as usize, h as usize, dh as usize);
                let d = h * dh;
                for bi in 0..bb {
                    for hi in 0..h {
                        for i in 0..s {
                            for j in 0..s {
                                let mut acc = 0.0;
                                for e in 0..dh {
                                    acc += q[(bi * s + i) * d + hi * dh + e] * k[(bi * s + j) * d + hi * dh + e];
                                }
                                o[((bi * h + hi) * s + i) * s + j] = acc * scale as f64;
                            }
                        }
                    }
                }
            }
            Op::CausalSoftmax { s } => {
                let x = get(a);
                let s = s as usize;
                for r in 0..rows {
                    let valid = r % s + 1;
                    let row = &x[r * cols..r * cols + valid];
                    let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = row.iter().map(|z| (z - mx).exp()).sum();
                    for j in 0..valid {
                        o[r * cols + j] = (row[j] - mx).exp() / sum;
                    }
                }
            }
            Op::AttnApply { b: bb, s, h, dh } => {
                let (p, vv) = (get(a), get(b));
                let (bb, s, h, dh) = (bb as usize, s as usize, h as usize, dh as usize);
                let d = h * dh;
                for bi in 0..bb {
                    for hi in 0..h {
                        for i in 0..s {
                            for e in 0..dh {
                                let mut acc = 0.0;
                                for j in 0..s {
                                    acc += p[((bi * h + hi) * s + i) * s + j] * vv[(bi * s + j) * d + hi * dh + e];
                                }
                                o[(bi * s + i) * d + hi * dh + e] = acc;
                            }
                        }
                    }
                }
            }
        }
        let _ = NONE;
        v[out as usize] = o;
    }
    g.outputs.iter().map(|&t| v[t as usize].iter().map(|&x| x as f32).collect()).collect()
}

/// (max |a-b|, max |a-b| / max(1, |b|))
pub fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut abs = 0f32;
    let mut rel = 0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        abs = abs.max(d);
        rel = rel.max(d / y.abs().max(1.0));
    }
    (abs, rel)
}
