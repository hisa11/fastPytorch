//! Build the benchmark models as *primitive* graphs, op-for-op the way PyTorch eager
//! dispatches them.  All optimisation happens later in `fusion` / `planner`.
use crate::configs::Model;
use crate::ir::{Graph, Op, TId};
use crate::rng::Rng;

/// nn.Linear default init: U(-1/sqrt(in), 1/sqrt(in)) for weight and bias.
fn linear(g: &mut Graph, rng: &mut Rng, name: &str, n_in: usize, n_out: usize) -> (TId, TId) {
    let a = 1.0 / (n_in as f32).sqrt();
    let w = g.weight(&format!("{name}.weight"), n_out, n_in, rng.vec(n_out * n_in, a));
    let b = g.weight(&format!("{name}.bias"), 1, n_out, rng.vec(n_out, a));
    (w, b)
}

/// LayerNorm parameters perturbed around (1, 0) so the affine part is actually tested.
fn layernorm(g: &mut Graph, rng: &mut Rng, name: &str, d: usize) -> (TId, TId) {
    let gamma: Vec<f32> = (0..d).map(|_| 1.0 + rng.uniform(0.1)).collect();
    let beta = rng.vec(d, 0.1);
    (g.weight(&format!("{name}.weight"), 1, d, gamma), g.weight(&format!("{name}.bias"), 1, d, beta))
}

fn linear_apply(g: &mut Graph, x: TId, w: TId, b: TId, name: &str) -> TId {
    let m = g.rows(x);
    let n = g.rows(w);
    let mm = g.push(Op::MatMul, &[x, w], m, n, &format!("{name}.mm"));
    g.push(Op::BiasAdd, &[mm, b], m, n, name)
}

pub fn build(model: &Model, seed: u64) -> Graph {
    let mut g = Graph::default();
    let mut rng = Rng::new(seed);
    match *model {
        Model::Mlp { b, d, l } => {
            let mut h = g.input("x", b, d);
            for i in 0..l {
                let (w, bias) = linear(&mut g, &mut rng, &format!("layers.{i}"), d, d);
                let z = linear_apply(&mut g, h, w, bias, &format!("l{i}.lin"));
                h = g.push(Op::Gelu, &[z], b, d, &format!("l{i}.gelu"));
            }
            g.mark_output(h);
        }
        Model::Block { b, s, d, h } => {
            assert_eq!(d % h, 0);
            let t = b * s;
            let dh = d / h;
            let x = g.input("x", t, d);
            let (g1, b1) = layernorm(&mut g, &mut rng, "ln1", d);
            let (wqkv, bqkv) = linear(&mut g, &mut rng, "qkv", d, 3 * d);
            let (wo, bo) = linear(&mut g, &mut rng, "proj", d, d);
            let (g2, b2) = layernorm(&mut g, &mut rng, "ln2", d);
            let (w1, bb1) = linear(&mut g, &mut rng, "fc1", d, 4 * d);
            let (w2, bb2) = linear(&mut g, &mut rng, "fc2", 4 * d, d);

            let ln1 = g.push(Op::LayerNorm { eps: 1e-5 }, &[x, g1, b1], t, d, "ln1");
            let qkv = linear_apply(&mut g, ln1, wqkv, bqkv, "qkv");
            let q = g.push(Op::SliceCols { start: 0, len: d as u32 }, &[qkv], t, d, "q");
            let k = g.push(Op::SliceCols { start: d as u32, len: d as u32 }, &[qkv], t, d, "k");
            let v = g.push(Op::SliceCols { start: 2 * d as u32, len: d as u32 }, &[qkv], t, d, "v");
            let (bu, su, hu, dhu) = (b as u32, s as u32, h as u32, dh as u32);
            let scale = 1.0 / (dh as f32).sqrt();
            let sc = g.push(Op::AttnScores { b: bu, s: su, h: hu, dh: dhu, scale }, &[q, k], b * h * s, s, "scores");
            let p = g.push(Op::CausalSoftmax { s: su }, &[sc], b * h * s, s, "probs");
            let a = g.push(Op::AttnApply { b: bu, s: su, h: hu, dh: dhu }, &[p, v], t, d, "attn");
            let pr = linear_apply(&mut g, a, wo, bo, "proj");
            let x1 = g.push(Op::Add, &[x, pr], t, d, "x1");
            let ln2 = g.push(Op::LayerNorm { eps: 1e-5 }, &[x1, g2, b2], t, d, "ln2");
            let f = linear_apply(&mut g, ln2, w1, bb1, "fc1");
            let f = g.push(Op::Gelu, &[f], t, 4 * d, "gelu");
            let o = linear_apply(&mut g, f, w2, bb2, "fc2");
            let y = g.push(Op::Add, &[x1, o], t, d, "y");
            g.mark_output(y);
        }
    }
    g
}
