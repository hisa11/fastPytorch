//! Print the fused kernel list and the static memory plan of a workload.
//!   fpt-plan --config blk_small [--unfused] [--no-reuse] [--no-inplace] [--threads N]
use fpt::exec::{Engine, Options};
use fpt::planner::Strategy;
use fpt::{builder, configs};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |n: &str| args.iter().any(|a| a == n);
    let get = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let name = get("--config").unwrap_or_else(|| "blk_small".into());
    let model = configs::get(&name).expect("unknown config");
    let g = builder::build(&model, 42);
    let opts = Options {
        threads: get("--threads").and_then(|v| v.parse().ok()).unwrap_or(0),
        fuse: !flag("--unfused"),
        strategy: if flag("--no-reuse") { Strategy::NoReuse } else { Strategy::Greedy },
        inplace: !flag("--no-inplace"),
        pin: false,
    };
    println!("== {name}: {} primitive ops (eager dispatch count) ==", g.op.len());
    let e = Engine::compile(&g, &opts);
    print!("{}", e.describe());
}
