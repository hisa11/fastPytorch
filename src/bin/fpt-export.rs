//! Dump weights, input, engine output and f64 reference output for cross-checking
//! against PyTorch (bench/check_vs_torch.py).
//!   fpt-export --config blk_small --out results/blk_small.bin [--unfused]
use fpt::configs::Model;
use fpt::exec::{Engine, Options};
use fpt::ir::TKind;
use fpt::{builder, configs, reference, rng::Rng, tensorfile};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let name = get("--config").unwrap_or_else(|| "blk_small".into());
    let out = get("--out").unwrap_or_else(|| format!("results/{name}.bin"));
    let model = configs::get(&name).expect("unknown config");
    let g = builder::build(&model, 42);
    let opts = Options { fuse: !args.iter().any(|a| a == "--unfused"), ..Default::default() };
    let mut e = Engine::compile(&g, &opts);
    let x = Rng::new(7).vec(g.numel(g.inputs[0]), 1.0);
    e.input_mut(0).copy_from_slice(&x);
    e.run();
    let y = e.output(0);
    let yr = reference::run(&g, std::slice::from_ref(&x)).remove(0);

    let xshape = match model {
        Model::Mlp { b, d, .. } => vec![b, d],
        Model::Block { b, s, d, .. } => vec![b, s, d],
    };
    let mut ts = Vec::new();
    for t in 0..g.num_tensors() {
        if g.t_kind[t] != TKind::Weight {
            continue;
        }
        let (r, c) = (g.t_rows[t] as usize, g.t_cols[t] as usize);
        let dims = if g.t_name[t].ends_with(".weight") && r > 1 { vec![r, c] } else { vec![r * c] };
        ts.push((g.t_name[t].clone(), dims, g.t_data[t].clone()));
    }
    ts.push(("x".into(), xshape.clone(), x));
    ts.push(("y_engine".into(), xshape.clone(), y.clone()));
    ts.push(("y_ref".into(), xshape, yr.clone()));
    tensorfile::write(&out, &ts).unwrap();
    let (a, r) = reference::compare(&y, &yr);
    println!("wrote {out}: engine vs f64 reference  max_abs={a:e} max_rel={r:e}");
}
