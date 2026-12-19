//! fpt-llm: inspect GGUF files, tokenize, and run Llama 3 inference.
use fpt::llm::{
    engine::{self, LlmEngine, LlmOptions, LmMode, WqHeader},
    model::LlmConfig,
    spec::SpecDecoder,
    gguf::Gguf,
    tokenizer::Tokenizer,
};
use std::io::Write;

/// `--name value` option
/// A layer plan: one bit set (qkv, wo, gate/up, down) per layer, "3332,3333,..." or
/// whitespace separated, given directly or as a file.
fn parse_plan(spec: &str, n_layer: usize) -> Result<Vec<[u8; 4]>, String> {
    let text = if std::path::Path::new(spec).is_file() { std::fs::read_to_string(spec).map_err(|e| format!("{spec}: {e}"))? } else { spec.to_string() };
    let mut v = Vec::new();
    for s in text.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
        v.push(engine::parse_bit_set(s)?);
    }
    if v.len() != n_layer {
        return Err(format!("plan: {} bit sets for {n_layer} layers", v.len()));
    }
    Ok(v)
}

/// Apply `--alt-plan` on top of the loaded main weights via `use_alt`.
/// Returns a per-layer mask marking which matrices are now taken from the alternative weights.
fn apply_alt_plan(eng: &LlmEngine, o: &LlmOptions, ab: [u8; 4], spec: &str) -> Result<Vec<[bool; 4]>, String> {
    let plan = parse_plan(spec, eng.cfg.n_layer)?;
    let mut in_alt = vec![[false; 4]; eng.cfg.n_layer];
    let mut n = 0usize;
    for (l, s) in plan.iter().enumerate() {
        let lb = o.layer_bits(l);
        for i in 0..4 {
            if s[i] != lb[i] {
                if s[i] != ab[i] {
                    return Err(format!("plan layer {l}: {s:?} needs bits the weights do not have"));
                }
                eng.use_alt(l, i, true)?;
                in_alt[l][i] = true;
                n += 1;
            }
        }
    }
    eprintln!("{n} matrices from {}", o.w_alt.as_deref().unwrap_or(""));
    Ok(in_alt)
}

/// `--teacher-k k`: the Q4_0 model's top-k next-token distributions on `wins`, from
/// an engine loaded for that and freed before the caller loads its own (both do not
/// fit an 8 GB device with the 8B)
fn teachers(path: &str, wins: &[Vec<u32>], ctx: usize, k: usize) -> Result<Vec<engine::Teacher>, String> {
    let t0 = std::time::Instant::now();
    let to = LlmOptions { max_ctx: ctx + 64, lm: LmMode::Exact, ppl: true, ppl_dump: true, ..Default::default() };
    let eng = LlmEngine::load(path, &to)?;
    let v: Result<Vec<_>, String> = wins.iter().map(|w| eng.teacher_topk(w, k)).collect();
    let v = v?;
    let rest: f64 = v.iter().flat_map(|t| t.tail.iter()).map(|&x| (x as f64).exp()).sum::<f64>() / v.iter().map(|t| t.tail.len()).sum::<usize>().max(1) as f64;
    eprintln!("teacher: top {k} of the Q4_0 model on {} windows ({:.1} s), mean mass outside {rest:.4}", wins.len(), t0.elapsed().as_secs_f64());
    Ok(v)
}

/// mean of `x` over all positions and over the second halves (as `ppl` scores)
fn halves(x: &[f32], ctx: usize, acc: &mut [f64; 4]) {
    for (p, &v) in x.iter().enumerate() {
        acc[0] += v as f64;
        acc[1] += 1.0;
        if p >= ctx / 2 {
            acc[2] += v as f64;
            acc[3] += 1.0;
        }
    }
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// engine options from the common flags: --lm exact|q4|two, --tau x, --ctx n
fn engine_opts(args: &[String], max_ctx: usize, nlog: usize) -> LlmOptions {
    let mut o = LlmOptions { max_ctx, nlog, ..Default::default() };
    if let Some(m) = opt(args, "--lm") {
        o.lm = match m {
            "exact" => LmMode::Exact,
            "q4" => LmMode::Q4,
            _ => LmMode::TwoStage,
        };
    }
    if let Some(t) = opt(args, "--tau").and_then(|t| t.parse().ok()) {
        o.tau = t;
    }
    if let Some(c) = opt(args, "--ctx").and_then(|t| t.parse().ok()) {
        o.max_ctx = c;
    }
    if let Some(c) = opt(args, "--pf").and_then(|t| t.parse().ok()) {
        o.pf = c;
    }
    if let Some(k) = opt(args, "--kv") {
        o.kv8 = k.starts_with("int");
        o.kv_bits = match k {
            "int4" => 4,
            "int2" => 2,
            _ => 8,
        };
    }
    if args.iter().any(|a| a == "--kv-rot") {
        o.kv_rot = true;
    }
    const CB: [&str; 8] = ["int8", "u4", "u4f", "lm4", "u3", "lm3", "u2", "lm2"];
    if o.kv_rot {
        // --kv int4 / int2 keep their uniform levels in the rotated cache
        let c = match o.kv_bits {
            4 => 1,
            2 => 6,
            _ => 0,
        };
        o.kv_cb = [c, c];
    }
    for (i, f) in ["--kv-k", "--kv-v"].iter().enumerate() {
        if let Some(n) = opt(args, f) {
            o.kv_cb[i] = CB.iter().position(|c| *c == n).unwrap_or(0) as u8;
            o.kv8 = true;
            o.kv_rot = true;
        }
    }
    if let Some(g) = opt(args, "--kv-group").and_then(|t| t.parse().ok()) {
        o.kv_group = g;
    }
    if let Some(g) = opt(args, "--kv-sink").and_then(|t| t.parse().ok()) {
        o.kv_sink = g;
    }
    if let Some(g) = opt(args, "--kv-window").and_then(|t| t.parse().ok()) {
        o.kv_window = g;
    }
    // layer weights: --w 3 (all matrices 3 bits) or --w 3,3,2,3 (qkv, wo, gate/up,
    // down; 0 = Q4_0 as loaded); low bits imply the Hadamard rotation (--w-norot)
    if let Some(w) = opt(args, "--w") {
        let v: Vec<u8> = w.split(',').filter_map(|x| x.parse().ok()).collect();
        o.w_bits = if v.len() == 1 { [v[0]; 4] } else if v.len() == 4 { [v[0], v[1], v[2], v[3]] } else { [0; 4] };
        o.w_rot = o.w_bits.iter().any(|&b| b > 0);
    }
    if let Some(g) = opt(args, "--w-gs").and_then(|t| t.parse().ok()) {
        o.w_gs = g;
    }
    if args.iter().any(|a| a == "--w-uniform") {
        o.w_uniform = true;
    }
    if args.iter().any(|a| a == "--w-rot") {
        o.w_rot = true;
    }
    if args.iter().any(|a| a == "--w-signs") {
        o.w_signs = true;
    }
    if args.iter().any(|a| a == "--w-norot") {
        o.w_rot = false;
    }
    if let Some(b) = opt(args, "--lm-bits").and_then(|t| t.parse().ok()) {
        o.lm_bits = b;
    }
    if let Some(x) = opt(args, "--w-damp").and_then(|t| t.parse().ok()) {
        o.w_damp = x;
    }
    // quantised layer weights from `fpt-llm quantize`
    if let Some(p) = opt(args, "--wq") {
        match engine::read_wq_header(p) {
            Ok(h) => h.apply(&mut o, p),
            Err(e) => eprintln!("--wq: {e}"),
        }
    }
    if args.iter().any(|a| a == "--kv-pack") {
        o.kv_pack = true;
    }
    // packed cache presets: --kv q3 (k, v 3 bits) / q3k2v (k 3, v 2 bits), 64-element
    // scales, 64-token int8 window
    if let Some(k) = opt(args, "--kv") {
        if let Some(v) = match k {
            "q3" => Some(5u8),
            "q3k2v" => Some(7u8),
            _ => None,
        } {
            o.kv8 = true;
            o.kv_rot = true;
            o.kv_pack = true;
            o.kv_cb = [5, v];
            if opt(args, "--kv-group").is_none() {
                o.kv_group = 64;
            }
            if opt(args, "--kv-window").is_none() {
                o.kv_window = 64;
            }
        }
    }
    if opt(args, "--kv-center").is_some() {
        o.kv_center = true;
        o.kv_qscale = args.iter().any(|a| a == "--kv-qscale");
    }
    if let Some(n) = opt(args, "--slots").and_then(|t| t.parse().ok()) {
        o.slots = n;
    }
    if let Some(n) = opt(args, "--interleave").and_then(|t| t.parse().ok()) {
        o.interleave = n;
    }
    if args.iter().any(|a| a == "--no-pfx") {
        o.no_pfx = true;
    }
    if args.iter().any(|a| a == "--pf-i8") {
        o.pf_i8 = true;
    }
    o
}

/// Request list: one request per line, `<max_new> <token id> ...`.
fn read_requests(path: &str) -> Result<Vec<(usize, Vec<u32>)>, String> {
    Ok(std::fs::read_to_string(path)
        .map_err(|e| format!("{path}: {e}"))?
        .lines()
        .filter_map(|l| {
            let v: Vec<u32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            (v.len() > 1).then(|| (v[0] as usize, v[1..].to_vec()))
        })
        .collect())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    match cmd {
        "info" => {
            let g = Gguf::open(args.get(2).ok_or("usage: fpt-llm info <file.gguf>")?)?;
            println!("GGUF v{}  {} tensors  data at {}", g.version, g.tensors.len(), g.data_offset);
            for k in &g.kv_order {
                let v = &g.kv[k];
                let s = match v {
                    fpt::llm::gguf::Value::Arr(a) => format!("[{} items] {:?}", a.len(), a.iter().take(3).collect::<Vec<_>>()),
                    fpt::llm::gguf::Value::Str(s) if s.len() > 80 => format!("{:?}...", &s[..s.char_indices().nth(80).map(|x| x.0).unwrap_or(s.len())]),
                    _ => format!("{v:?}"),
                };
                println!("  {k} = {s}");
            }
            let mut by_type = std::collections::BTreeMap::<&str, (u64, u64)>::new();
            for t in &g.tensors {
                let e = by_type.entry(t.type_name()).or_default();
                e.0 += 1;
                e.1 += t.nbytes;
            }
            for t in g.tensors.iter().filter(|t| !t.name.starts_with("blk.") || t.name.starts_with("blk.0.")) {
                println!("  {:32} {:5} {:?}", t.name, t.type_name(), t.dims);
            }
            for (ty, (n, b)) in by_type {
                println!("  type {ty:5}: {n:4} tensors, {:.3} GB", b as f64 / 1e9);
            }
        }
        "tokenize" => {
            let g = Gguf::open(args.get(2).ok_or("usage: fpt-llm tokenize <file.gguf> <text>")?)?;
            let tk = Tokenizer::from_gguf(&g)?;
            let text = args.get(3).map(String::as_str).unwrap_or("Hello, world!");
            let ids = tk.encode(text);
            println!("{ids:?}");
            println!("{:?}", ids.iter().map(|&t| tk.tokens[t as usize].clone()).collect::<Vec<_>>());
            println!("roundtrip: {:?}", tk.decode(&ids));
        }
        "gen" => {
            // fpt-llm gen <gguf> <prompt> [max_new] [max_ctx] [--raw]
            let path = args.get(2).ok_or("usage: fpt-llm gen <gguf> <prompt> [max_new] [max_ctx]")?;
            let prompt = args.get(3).map(String::as_str).unwrap_or("The capital of France is");
            let max_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
            let max_ctx: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4096);
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let eng = LlmEngine::load(path, &engine_opts(&args, max_ctx, 0))?;
            eprintln!(
                "{}: {} layers, d {}, load {:.0} ms, NVRTC {:.0} ms, weights {:.2} GB on GPU, KV {:.2} GB, device total {:.2} GB, host {:.2} GB, {} kernels/step",
                eng.cfg.name, eng.cfg.n_layer, eng.cfg.d, eng.load_ms, eng.compile_ms,
                eng.weight_bytes as f64 / 1e9, eng.kv_bytes as f64 / 1e9, eng.device_bytes as f64 / 1e9, eng.host_bytes as f64 / 1e9, eng.kernels_per_step
            );
            // --raw (or a vocabulary without chat tokens, e.g. a model from fpt-train):
            // BOS + the text, no chat template
            let raw = args.iter().any(|a| a == "--raw") || tk.id("<|start_header_id|>").is_none();
            let ids = if raw { [vec![tk.bos], tk.encode(prompt)].concat() } else { tk.chat_prompt(None, prompt) };
            if raw {
                print!("{prompt}");
            }
            let stop = |t: u32| tk.is_stop(t);
            let (out, st) = eng.generate(&ids, max_new, Some(&stop), None, |ts| {
                print!("{}", tk.decode(ts));
                let _ = std::io::stdout().flush();
            })?;
            println!();
            eprintln!("output head {:?}: {} exact re-scores", eng.lm_mode, eng.rescored()?);
            eprintln!(
                "prompt {} tok, TTFT {:.1} ms ({:.0} tok/s); generated {} tok, {} decode steps in {:.1} ms ({:.2} tok/s)",
                st.prompt_tokens, st.ttft_ms, st.prompt_tokens as f64 / st.ttft_ms * 1e3, out.len(), st.decode_steps, st.decode_ms,
                st.decode_steps as f64 / (st.decode_ms / 1e3)
            );
        }
        "profile" => {
            // fpt-llm profile <gguf> [context_len]: per-kernel device time of one decode step
            let path = args.get(2).ok_or("usage: fpt-llm profile <gguf> [ctx]")?;
            // --prefill n: per-kernel device time of prompt chunks instead (n chunks of
            // --pf tokens from position 0, averaged per chunk)
            if let Some(nc) = opt(&args, "--prefill") {
                let nc: usize = nc.parse().map_err(|_| format!("bad --prefill {nc}"))?;
                let o = engine_opts(&args, 0, 0);
                // the engine rounds the chunk up to a multiple of 64
                let pf = o.pf.max(1).div_ceil(64) * 64;
                let eng = LlmEngine::load(path, &engine_opts(&args, nc * pf + 64, 0))?;
                let (rows, graph_us) = eng.profile_prefill(nc)?;
                let total: f64 = rows.iter().map(|r| r.2).sum();
                let c = &eng.cfg;
                let flop = |name: &str| -> f64 {
                    let (l, p) = (c.n_layer as f64, eng.pf as f64);
                    2.0 * p * l * match name {
                        "pqkv" => (c.nq() + 2 * c.nkv()) * c.d,
                        "pwo" => c.d * c.nq(),
                        "pgu" => 2 * c.ffn * c.d,
                        "pdn" => c.d * c.ffn,
                        _ => 0,
                    } as f64
                };
                println!(
                    "{nc} chunks of {} tokens: graph {graph_us:.0} us/chunk ({:.0} tok/s); sum of kernels {total:.0} us",
                    eng.pf,
                    eng.pf as f64 * 1e6 / graph_us
                );
                println!("{:8} {:>5} {:>10} {:>7} {:>8} {:>5} {:>6}", "kernel", "calls", "us/chunk", "share", "TFLOPS", "regs", "local");
                for (n, calls, us, regs, local) in &rows {
                    let f = flop(n);
                    let tf = if f > 0.0 { format!("{:.1}", f / us / 1e6) } else { "-".into() };
                    println!("{n:8} {calls:5} {us:10.1} {:6.1}% {tf:>8} {regs:5} {local:6}", us / total * 100.0);
                }
                return Ok(());
            }
            let ctx: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
            let m: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let reps = 20;
            let eng = LlmEngine::load(path, &engine_opts(&args, (ctx + (reps + 2) * m + 64).max(256), 0))?;
            let prompt: Vec<u32> = (0..ctx as u32).map(|i| 1000 + i % 5000).collect();
            let (rows, graph_us) = eng.profile_step(&prompt, reps, m)?;
            let total: f64 = rows.iter().map(|r| r.2).sum();
            let c = &eng.cfg;
            let q4 = |n: usize, k: usize| (n * k / 2 + n * k / 32 * 2) as f64;
            let bytes = |name: &str| -> f64 {
                let l = c.n_layer as f64;
                match name {
                    "qkv" => q4(c.nq() + 2 * c.nkv(), c.d) * l,
                    "wo" => q4(c.d, c.nq()) * l,
                    "gu" => q4(2 * c.ffn, c.d) * l,
                    "dn" => q4(c.d, c.ffn) * l,
                    "lm" => (c.vocab * c.d * 2) as f64,
                    "attn" => {
                        let per_pos = if eng.opts.kv8 { c.hd + c.hd / 32 * 2 } else { c.hd * 2 };
                        (2 * c.n_layer * c.n_kv * (ctx + 1) * per_pos) as f64
                    }
                    _ => 0.0,
                }
            };
            println!("context {ctx}, M={m}: graph replay {graph_us:.0} us/step ({:.1} tok/s); sum of kernels {total:.0} us", m as f64 * 1e6 / graph_us);
            println!("{:6} {:>5} {:>10} {:>7} {:>9} {:>5} {:>6}", "kernel", "calls", "us/step", "share", "GB/s", "regs", "local");
            for (n, calls, us, regs, local) in &rows {
                let b = bytes(n);
                let bw = if b > 0.0 { format!("{:.0}", b / us / 1e3) } else { "-".into() };
                println!("{n:6} {calls:5} {us:10.1} {:6.1}% {bw:>9} {regs:5} {local:6}", us / total * 100.0);
            }
        }
        "spec" => {
            // fpt-llm spec <target> <draft> <prompt> [max_new] [--k 4]: speculative decoding
            let path = args.get(2).ok_or("usage: fpt-llm spec <target> <draft> <prompt> [max_new] [--k n]")?;
            let dpath = args.get(3).ok_or("draft model")?;
            let prompt = args.get(4).map(String::as_str).unwrap_or("The capital of France is");
            let max_new: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(64);
            let k: usize = opt(&args, "--k").and_then(|s| s.parse().ok()).unwrap_or(4);
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let sd = SpecDecoder::load(path, dpath, &engine_opts(&args, 4096, 0), k)?;
            eprintln!(
                "target {} + draft {} (k = {k}); NVRTC {:.0} + {:.0} ms",
                sd.target.cfg.name, sd.draft.cfg.name, sd.target.compile_ms, sd.draft.compile_ms
            );
            let ids = tk.chat_prompt(None, prompt);
            let stop = |t: u32| tk.is_stop(t);
            let (out, st) = sd.generate(&ids, max_new, Some(&stop), None, |ts| {
                print!("{}", tk.decode(ts));
                let _ = std::io::stdout().flush();
            })?;
            println!();
            let ss = sd.stats()?;
            eprintln!(
                "prompt {} tok, TTFT {:.1} ms; generated {} tok in {:.1} ms ({:.2} tok/s); rounds {}, accepted {}/{} drafts ({:.1}%), {:.2} tok/round",
                st.prompt_tokens, st.ttft_ms, out.len(), st.decode_ms,
                (out.len().saturating_sub(1)) as f64 / (st.decode_ms / 1e3),
                ss.rounds, ss.accepted, ss.proposed, ss.accepted as f64 / ss.proposed.max(1) as f64 * 100.0,
                (ss.accepted + ss.rounds) as f64 / ss.rounds.max(1) as f64
            );
        }
        "encode" => {
            // fpt-llm encode <gguf> <text> [--chat]: token ids (BOS + text, or chat template)
            let g = Gguf::open(args.get(2).ok_or("usage: fpt-llm encode <gguf> <text> [--chat]")?)?;
            let tk = Tokenizer::from_gguf(&g)?;
            let text = args.get(3).map(String::as_str).unwrap_or("");
            let ids = if args.iter().any(|a| a == "--chat") { tk.chat_prompt(None, text) } else { [vec![tk.bos], tk.encode(text)].concat() };
            println!("{}", ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        "decode" => {
            // fpt-llm decode <gguf> "<ids>": text of whitespace/comma separated ids
            let g = Gguf::open(args.get(2).ok_or("usage: fpt-llm decode <gguf> <ids>")?)?;
            let tk = Tokenizer::from_gguf(&g)?;
            let ids: Vec<u32> = args.get(3).map(String::as_str).unwrap_or("").split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
            println!("{}", tk.decode(&ids));
        }
        "bench" => {
            // fpt-llm bench <target> <requests> [--draft <gguf>] [--k n] [--minutes m] [--out file]
            // time-boxed: requests in order (cycling) until the time is up; always
            // max_new tokens per request (no early stop); the request in flight at the
            // deadline is cut off and its tokens so far are counted
            // with --slots B: continuous batching over B sequences (LlmEngine::serve)
            let path = args.get(2).ok_or("usage: fpt-llm bench <target> <requests> [--draft gguf] [--slots b] [--minutes m] [--out file]")?;
            let reqs = read_requests(args.get(3).ok_or("requests file")?)?;
            let minutes: f64 = opt(&args, "--minutes").and_then(|s| s.parse().ok()).unwrap_or(10.0);
            let max_ctx = reqs.iter().map(|(n, p)| p.len() + n).max().unwrap_or(512) + 64;
            let opts = engine_opts(&args, max_ctx, 0);
            if opts.slots > 1 {
                let eng = LlmEngine::load(path, &opts)?;
                eprintln!(
                    "{}: weights {:.2} GB, KV {:.2} GB ({} slots x {} positions, {}), host {:.2} GB",
                    eng.cfg.name, eng.weight_bytes as f64 / 1e9, eng.kv_bytes as f64 / 1e9, opts.slots, max_ctx,
                    if opts.kv8 { "int8" } else { "fp16" }, eng.host_bytes as f64 / 1e9
                );
                let name = format!("fpt-batch{}{}", opts.slots, if opts.kv8 { "-kv8" } else { "" });
                let warm = [(4usize, reqs[0].1[..reqs[0].1.len().min(64)].to_vec())];
                eng.serve(&warm, 1, None, false, |_| {})?;
                let t0 = std::time::Instant::now();
                let deadline = t0 + std::time::Duration::from_secs_f64(minutes * 60.0);
                let mut recs = Vec::new();
                let st = eng.serve(&reqs, usize::MAX, Some(deadline), false, |r| {
                    eprintln!(
                        "[{:7.1} s] req {:3} ({:2}): prompt {:5} tok, prefill {:7.1} ms, gen {:4} tok in {:6.1} s{}",
                        r.end_s, r.req, r.req % reqs.len(), r.prompt, r.prefill_ms, r.generated, r.end_s - r.start_s,
                        if r.done { "" } else { " (cut off)" }
                    );
                    recs.push(r.clone());
                })?;
                let el = t0.elapsed().as_secs_f64();
                let pt: usize = recs.iter().map(|r| r.prompt).sum();
                let gt: usize = recs.iter().map(|r| r.generated).sum();
                let pct = |v: &mut Vec<f64>, q: f64| -> f64 {
                    if v.is_empty() {
                        return 0.0;
                    }
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    v[((v.len() - 1) as f64 * q).round() as usize]
                };
                let mut gaps: Vec<f64> = st.gaps_ms.iter().map(|&g| g as f64).collect();
                let done: Vec<&engine::ServeRec> = recs.iter().filter(|r| r.done).collect();
                let mut ttft: Vec<f64> = done.iter().map(|r| r.prefill_ms).collect();
                let mut lat: Vec<f64> = done.iter().map(|r| r.end_s - r.start_s).collect();
                let summary = format!(
                    "{{\"system\": \"{name}\", \"elapsed_s\": {el:.3}, \"requests\": {}, \"completed\": {}, \"prompt_tokens\": {pt}, \"gen_tokens\": {gt}, \"total_tokens\": {}, \"tokens_per_s\": {:.3}, \"prefill_tok_s\": {:.3}, \"decode_tok_s\": {:.3}, \"slots\": {}, \"interleave\": {}, \"decode_steps\": {}, \"prefill_s\": {:.3}, \"decode_s\": {:.3}, \"tbt_p50_ms\": {:.1}, \"tbt_p90_ms\": {:.1}, \"tbt_p99_ms\": {:.1}, \"tbt_max_ms\": {:.1}, \"ttft_p50_ms\": {:.1}, \"ttft_p90_ms\": {:.1}, \"latency_p50_s\": {:.2}, \"latency_p90_s\": {:.2}}}",
                    recs.len(), done.len(), pt + gt, (pt + gt) as f64 / el,
                    st.prompt_tokens as f64 / (st.prefill_ms / 1e3).max(1e-9), st.slot_steps as f64 / (st.decode_ms / 1e3).max(1e-9),
                    opts.slots, opts.interleave, st.steps, st.prefill_ms / 1e3, st.decode_ms / 1e3,
                    pct(&mut gaps, 0.5), pct(&mut gaps, 0.9), pct(&mut gaps, 0.99), pct(&mut gaps, 1.0),
                    pct(&mut ttft, 0.5), pct(&mut ttft, 0.9), pct(&mut lat, 0.5), pct(&mut lat, 0.9)
                );
                println!("{summary}");
                if let Some(o) = opt(&args, "--out") {
                    let reqj: Vec<String> = recs
                        .iter()
                        .map(|r| {
                            format!(
                                "{{\"req\": {}, \"prompt\": {}, \"gen\": {}, \"ttft_ms\": {:.3}, \"start_s\": {:.3}, \"end_s\": {:.3}, \"done\": {}}}",
                                r.req % reqs.len(), r.prompt, r.generated, r.prefill_ms, r.start_s, r.end_s, r.done
                            )
                        })
                        .collect();
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(o).map_err(|e| e.to_string())?;
                    writeln!(f, "{{\"summary\": {summary}, \"requests\": [{}]}}", reqj.join(", ")).map_err(|e| e.to_string())?;
                }
                return Ok(());
            }
            let draft = opt(&args, "--draft");
            let k: usize = opt(&args, "--k").and_then(|s| s.parse().ok()).unwrap_or(4);
            let (plain, spec) = match draft {
                Some(d) => (None, Some(SpecDecoder::load(path, d, &opts, k)?)),
                None => (Some(LlmEngine::load(path, &opts)?), None),
            };
            let name = if spec.is_some() { format!("fpt-spec{k}") } else { "fpt".to_string() };
            let run = |p: &[u32], n: usize, dl: Option<std::time::Instant>| match (&plain, &spec) {
                (Some(e), _) => e.generate(p, n, None, dl, |_| {}),
                (_, Some(s)) => s.generate(p, n, None, dl, |_| {}),
                _ => unreachable!(),
            };
            let _ = run(&reqs[0].1[..reqs[0].1.len().min(64)], 4, None)?;
            let t0 = std::time::Instant::now();
            let deadline = t0 + std::time::Duration::from_secs_f64(minutes * 60.0);
            let mut recs = Vec::new();
            let mut i = 0;
            while std::time::Instant::now() < deadline {
                let (n, p) = &reqs[i % reqs.len()];
                let (out, st) = run(p, *n, Some(deadline))?;
                let gen_n = out.len().min(*n);
                eprintln!(
                    "[{:7.1} s] req {:2}: prompt {:5} tok, TTFT {:8.1} ms, gen {:4} tok, {:6.2} tok/s",
                    t0.elapsed().as_secs_f64(), i % reqs.len(), p.len(), st.ttft_ms, gen_n,
                    (gen_n.saturating_sub(1)) as f64 / (st.decode_ms / 1e3).max(1e-9)
                );
                recs.push((i % reqs.len(), p.len(), gen_n, st.ttft_ms, st.decode_ms, gen_n >= *n));
                i += 1;
            }
            let el = t0.elapsed().as_secs_f64();
            let pt: usize = recs.iter().map(|r| r.1).sum();
            let gt: usize = recs.iter().map(|r| r.2).sum();
            let pre: f64 = recs.iter().map(|r| r.3).sum::<f64>() / 1e3;
            let dec: f64 = recs.iter().map(|r| r.4).sum::<f64>() / 1e3;
            let gsteps: usize = recs.iter().map(|r| r.2.saturating_sub(1)).sum();
            let summary = format!(
                "{{\"system\": \"{name}\", \"elapsed_s\": {el:.3}, \"requests\": {}, \"completed\": {}, \"prompt_tokens\": {pt}, \"gen_tokens\": {gt}, \"total_tokens\": {}, \"tokens_per_s\": {:.3}, \"prefill_tok_s\": {:.3}, \"decode_tok_s\": {:.3}}}",
                recs.len(), recs.iter().filter(|r| r.5).count(), pt + gt, (pt + gt) as f64 / el, pt as f64 / pre.max(1e-9), gsteps as f64 / dec.max(1e-9)
            );
            println!("{summary}");
            if let Some(o) = opt(&args, "--out") {
                let reqj: Vec<String> = recs
                    .iter()
                    .map(|r| format!("{{\"req\": {}, \"prompt\": {}, \"gen\": {}, \"ttft_ms\": {:.3}, \"decode_ms\": {:.3}, \"done\": {}}}", r.0, r.1, r.2, r.3, r.4, r.5))
                    .collect();
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(o).map_err(|e| e.to_string())?;
                writeln!(f, "{{\"summary\": {summary}, \"requests\": [{}]}}", reqj.join(", ")).map_err(|e| e.to_string())?;
            }
        }
        "quantize" => {
            // fpt-llm quantize <gguf> <calibration text> --out <file> [--w 3 | --w 3,3,2,3]
            //   [--w-gs 128] [--w-uniform] [--w-damp 0.01] [--calib-windows 32] [--calib-group 2]
            // GPTQ: the inputs' Hessians from windows of 2048 tokens taken from the end
            // of the text (ppl scores its first windows), a group of layers per pass
            let path = args.get(2).ok_or("usage: fpt-llm quantize <gguf> <text> --out <file> --w <bits>")?;
            let text = std::fs::read_to_string(args.get(3).ok_or("calibration text")?).map_err(|e| e.to_string())?;
            let out = opt(&args, "--out").ok_or("--out <file>")?;
            let ctx = 2048;
            let nwin: usize = opt(&args, "--calib-windows").and_then(|s| s.parse().ok()).unwrap_or(32);
            let group: usize = opt(&args, "--calib-group").and_then(|s| s.parse().ok()).unwrap_or(2);
            let g = Gguf::open(path)?;
            let cfg = LlmConfig::from_gguf(&g)?;
            let tk = Tokenizer::from_gguf(&g)?;
            let toks = tk.encode(&text);
            if toks.len() < nwin * ctx {
                return Err(format!("calibration text has {} tokens, {} needed", toks.len(), nwin * ctx));
            }
            let cal: Vec<Vec<u32>> = (0..nwin)
                .map(|i| {
                    let e = toks.len() - i * ctx;
                    let mut w = toks[e - ctx..e].to_vec();
                    w[0] = tk.bos;
                    w
                })
                .collect();
            let qo = engine_opts(&args, ctx, 0);
            if qo.w_bits.iter().all(|&b| b == 0) {
                return Err("--w <bits> needed".into());
            }
            if qo.w_file.is_some() || !qo.w_plan.is_empty() || qo.w_alt.is_some() {
                return Err("quantize starts from the GGUF weights (no --wq)".into());
            }
            let co = LlmOptions { w_bits: [0; 4], w_rot: false, w_file: None, w_plan: Vec::new(), w_alt: None, calib: group, lm: LmMode::Q4, pf: 256, max_ctx: ctx + 64, ..qo.clone() };
            let eng = LlmEngine::load(path, &co)?;
            // extra outputs from the same Hessians: --alt <bits>=<file> (all matrices at
            // that width; repeatable), for `wq-mix`
            let mut sets = vec![qo.w_bits];
            let mut outs = vec![out.to_string()];
            for (i, a) in args.iter().enumerate() {
                if a == "--alt" {
                    let (b, p) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--alt <bits>=<file>")?;
                    let b: u8 = b.parse().map_err(|_| "--alt bits")?;
                    sets.push([b; 4]);
                    outs.push(p.to_string());
                }
            }
            let mut files = Vec::new();
            for (set, o) in sets.iter().zip(&outs) {
                let hdr = WqHeader::for_opts(&cfg, &LlmOptions { w_bits: *set, ..qo.clone() });
                let mut f = std::io::BufWriter::new(std::fs::File::create(o).map_err(|e| format!("{o}: {e}"))?);
                f.write_all(&hdr.to_bytes()).map_err(|e| e.to_string())?;
                files.push((f, hdr));
            }
            let t0 = std::time::Instant::now();
            eprintln!("calibration: {nwin} windows of {ctx} tokens; weights {:?}, group {}, {}", sets, qo.w_gs, if qo.w_rot { "rotated" } else { "not rotated" });
            // the device sums group g + 1 while the host rounds group g
            std::thread::scope(|sc| -> Result<(), String> {
                let mut prev: Option<std::thread::ScopedJoinHandle<'_, Result<Vec<Vec<Vec<u8>>>, String>>> = None;
                let mut write = |h: std::thread::ScopedJoinHandle<'_, Result<Vec<Vec<Vec<u8>>>, String>>| -> Result<(), String> {
                    for blks in h.join().map_err(|_| "rounding thread panicked")?? {
                        for ((f, _), b) in files.iter_mut().zip(blks) {
                            f.write_all(&b).map_err(|e| e.to_string())?;
                        }
                    }
                    Ok(())
                };
                for l0 in (0..cfg.n_layer).step_by(group) {
                    let t1 = std::time::Instant::now();
                    eng.accumulate_hessians(&cal, l0)?;
                    let tc = t1.elapsed().as_secs_f64();
                    if let Some(h) = prev.take() {
                        write(h)?;
                    }
                    let n = group.min(cfg.n_layer - l0);
                    let mut hs: Vec<Vec<Vec<f32>>> = Vec::new();
                    for li in 0..n {
                        hs.push((0..4).map(|w| eng.hessian(li, w)).collect::<Result<_, _>>()?);
                    }
                    let (g, cfg, qo, sets) = (&g, &cfg, &qo, &sets);
                    prev = Some(sc.spawn(move || {
                        let mut out = Vec::new();
                        for (li, h) in hs.into_iter().enumerate() {
                            let t2 = std::time::Instant::now();
                            let mut h: Vec<Option<Vec<f32>>> = h.into_iter().map(Some).collect();
                            let mut hf = |which: usize| h[which].take().ok_or_else(|| "hessian used twice".to_string());
                            out.push(engine::layer_blocks(g, cfg, qo, l0 + li, Some(&mut hf), sets)?);
                            eprintln!("[{:7.1} s] layer {:2}: calibration {tc:.1} s (group), gptq {:.1} s", t0.elapsed().as_secs_f64(), l0 + li, t2.elapsed().as_secs_f64());
                        }
                        Ok(out)
                    }));
                }
                if let Some(h) = prev.take() {
                    write(h)?;
                }
                Ok(())
            })?;
            for ((mut f, hdr), o) in files.into_iter().zip(&outs) {
                f.flush().map_err(|e| e.to_string())?;
                eprintln!("wrote {o} ({:.2} GB of layer weights)", hdr.layers_bytes(&cfg) as f64 / 1e9);
            }
        }
        "wq-mix" => {
            // fpt-llm wq-mix <gguf> --w 3,3,2,3 --out <file> <source files...>: a weight
            // file whose matrix i comes from a source with that many bits (sources from
            // one `quantize --alt` run: same group size, rotation and codebooks).
            // --plan <file or list>: one bit set per layer instead ("3332,3333,..."; an
            // FPTQ2 file), e.g. from `wq-sens`
            let path = args.get(2).ok_or("usage: fpt-llm wq-mix <gguf> --w <bits> | --plan <plan> --out <file> <sources>")?;
            let out = opt(&args, "--out").ok_or("--out <file>")?;
            let mut target = engine_opts(&args, 2048, 0).w_bits;
            let cfg = LlmConfig::from_gguf(&Gguf::open(path)?)?;
            let plan: Vec<[u8; 4]> = match opt(&args, "--plan") {
                Some(p) => {
                    let v = parse_plan(p, cfg.n_layer)?;
                    target = [0, 1, 2, 3].map(|i| v.iter().map(|s| s[i]).max().unwrap_or(0));
                    v
                }
                None => Vec::new(),
            };
            let mut srcs = Vec::new();
            let mut skip = false;
            for (i, a) in args.iter().enumerate().skip(3) {
                if skip {
                    skip = false;
                    continue;
                }
                if a.starts_with("--") {
                    skip = !matches!(a.as_str(), "--w-uniform" | "--w-norot");
                    continue;
                }
                let _ = i;
                srcs.push(engine::open_wq(a)?);
            }
            if srcs.iter().any(|(h, _)| !h.plan.is_empty()) {
                return Err("sources must have one bit set for all layers (FPTQ1)".into());
            }
            let h0 = srcs.first().ok_or("no source files")?.0.clone();
            if srcs.iter().any(|(h, _)| h.gs != h0.gs || h.rot != h0.rot || h.signs != h0.signs || h.uniform != h0.uniform) {
                return Err("sources differ in group size, rotation or codebook".into());
            }
            let stride = if plan.is_empty() { engine::layer_stride(&cfg, target, h0.gs) } else { 0 };
            let hdr = WqHeader { bits: target, plan: plan.clone(), stride, ..h0.clone() };
            let mut f = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
            f.write_all(&hdr.to_bytes()).map_err(|e| e.to_string())?;
            for l in 0..cfg.n_layer {
                let lt = plan.get(l).copied().unwrap_or(target);
                let mut blks = Vec::new();
                for (h, fs) in srcs.iter_mut() {
                    let mut b = vec![0u8; h.stride];
                    std::io::Read::read_exact(fs, &mut b).map_err(|e| e.to_string())?;
                    blks.push((h.bits, b));
                }
                let refs: Vec<([u8; 4], &[u8])> = blks.iter().map(|(b, v)| (*b, v.as_slice())).collect();
                f.write_all(&engine::mix_block(&cfg, h0.gs, lt, &refs)?).map_err(|e| e.to_string())?;
            }
            f.flush().map_err(|e| e.to_string())?;
            eprintln!("wrote {out}: bits {} ({:.4} GB of layer weights)", if plan.is_empty() { format!("{target:?}") } else { "per layer".to_string() }, hdr.layers_bytes(&cfg) as f64 / 1e9);
        }
        "wq-plan" => {
            // fpt-llm wq-plan <gguf> <wq-sens tsv> --wq <file> --like <file> [--metric
            // all|half]: a layer plan as small as the layer weights of --like (e.g. the
            // uniform 3,3,3,2 file), choosing the matrices to store with fewer bits by
            // the NLL increase per byte saved that wq-sens measured (greedy, then the
            // costliest choices dropped while the size still fits)
            let path = args.get(2).ok_or("usage: fpt-llm wq-plan <gguf> <tsv> --wq <file> --like <file>")?;
            let tsv = std::fs::read_to_string(args.get(3).ok_or("tsv")?).map_err(|e| e.to_string())?;
            let cfg = LlmConfig::from_gguf(&Gguf::open(path)?)?;
            let o = engine_opts(&args, 2048, 0);
            let main_bytes: usize = (0..cfg.n_layer).map(|l| engine::layer_stride(&cfg, o.layer_bits(l), o.w_gs)).sum();
            let like = engine::read_wq_header(opt(&args, "--like").ok_or("--like <file>")?)?;
            let need = main_bytes as i64 - like.layers_bytes(&cfg) as i64;
            // dnll (all positions / second halves) or, from wq-sens --teacher-k, the
            // KL from the Q4_0 model (columns after `start`)
            let col = match opt(&args, "--metric").unwrap_or("all") {
                "all" => 5,
                "half" => 6,
                "kl" => 8,
                "kl_half" => 9,
                m => return Err(format!("--metric {m}: all, half, kl or kl_half")),
            };
            // (layer, matrix, alt bits, bytes saved, dnll)
            let mut items: Vec<(usize, usize, u8, i64, f64)> = Vec::new();
            for line in tsv.lines().skip(1) {
                if line.trim().is_empty() {
                    continue;
                }
                let f: Vec<&str> = line.split('\t').collect();
                let p = |i: usize| f.get(i).ok_or("short tsv line".to_string());
                items.push((p(0)?.parse().map_err(|_| "layer")?, p(1)?.parse().map_err(|_| "matrix")?, p(3)?.parse().map_err(|_| "bits")?, p(4)?.parse().map_err(|_| "bytes")?, p(col)?.parse().map_err(|_| "dnll")?));
            }
            if need <= 0 {
                return Err(format!("--wq is already within the size of --like ({need} bytes)"));
            }
            if let Some(it) = items.iter().find(|it| it.3 <= 0) {
                return Err(format!("layer {} matrix {}: saves no bytes (were --wq and --alt of wq-sens swapped?)", it.0, it.1));
            }
            items.sort_by(|a, b| (a.4 / a.3 as f64).total_cmp(&(b.4 / b.3 as f64)));
            let mut pick = Vec::new();
            let mut saved = 0i64;
            for it in &items {
                if saved >= need {
                    break;
                }
                saved += it.3;
                pick.push(*it);
            }
            if saved < need {
                return Err(format!("the scan saves at most {saved} bytes, {need} needed"));
            }
            // drop the costliest choices that are not needed for the size
            pick.sort_by(|a, b| b.4.total_cmp(&a.4));
            let mut keep = Vec::new();
            for it in pick {
                if saved - it.3 >= need && it.4 > 0.0 {
                    saved -= it.3;
                } else {
                    keep.push(it);
                }
            }
            let mut plan: Vec<[u8; 4]> = (0..cfg.n_layer).map(|l| o.layer_bits(l)).collect();
            for &(l, i, b, _, _) in &keep {
                plan[l][i] = b;
            }
            let pred: f64 = keep.iter().map(|it| it.4).sum();
            let s: Vec<String> = plan.iter().map(|p| p.iter().map(|x| x.to_string()).collect()).collect();
            eprintln!("{} matrices with fewer bits, {saved} bytes saved ({need} needed), predicted nll increase {pred:+.5} (sum of single swaps)", keep.len());
            for i in 0..4 {
                eprintln!("  matrix {i}: layers {:?}", keep.iter().filter(|it| it.1 == i).map(|it| it.0).collect::<std::collections::BTreeSet<_>>());
            }
            println!("{}", s.join(","));
        }
        "wq-sens" => {
            // fpt-llm wq-sens <gguf> <text file> --wq <file> --alt <file> [--alt-plan <plan>]
            // [--only <file>] [--skip n] [--windows n] [--ctx n] [--out tsv]: what storing
            // one matrix with the bits of the alternative weights (same quantize --alt run)
            // costs.  With --alt-plan, that plan is the baseline and each matrix is flipped
            // once (main->alt or alt->main); TSV bytes_saved and dnll are always relative to
            // main->alt (cost of being at alt bits), and `start` is 1 when the baseline had
            // alt bits.  Windows come from the end of the text unless --skip n takes nwin
            // windows starting after skipping the first n windows.
            let path = args.get(2).ok_or("usage: fpt-llm wq-sens <gguf> <text file> --wq <file> --alt <file>")?;
            let text = std::fs::read_to_string(args.get(3).ok_or("text file")?).map_err(|e| e.to_string())?;
            let ctx: usize = opt(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(2048);
            let nwin: usize = opt(&args, "--windows").and_then(|s| s.parse().ok()).unwrap_or(8);
            if nwin == 0 {
                return Err("--windows must be >= 1".into());
            }
            let alt = opt(&args, "--alt").ok_or("--alt <file>")?;
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let toks = tk.encode(&text);
            let skip_n: Option<usize> = match opt(&args, "--skip") {
                Some(s) => Some(s.parse().map_err(|_| format!("bad --skip {s}"))?),
                None => None,
            };
            let wins: Vec<Vec<u32>> = match skip_n {
                Some(skip) => {
                    let nwin_all = toks.len() / ctx;
                    if skip > nwin_all || nwin > nwin_all - skip {
                        return Err(format!("--skip {skip} --windows {nwin}: text has only {nwin_all} windows of {ctx}"));
                    }
                    (0..nwin)
                        .map(|i| {
                            let mut w = toks[(skip + i) * ctx..(skip + i + 1) * ctx].to_vec();
                            w[0] = tk.bos;
                            w
                        })
                        .collect()
                }
                None => {
                    if toks.len() < nwin * ctx {
                        return Err("text too short for the windows".into());
                    }
                    (0..nwin)
                        .map(|i| {
                            let e = toks.len() - i * ctx;
                            let mut w = toks[e - ctx..e].to_vec();
                            w[0] = tk.bos;
                            w
                        })
                        .collect()
                }
            };
            let only: Option<std::collections::BTreeSet<(usize, usize)>> = match opt(&args, "--only") {
                Some(p) => {
                    let s = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
                    let mut set = std::collections::BTreeSet::new();
                    for line in s.lines() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') {
                            continue;
                        }
                        let mut it = line.split_whitespace();
                        let l: usize = it.next().ok_or("bad --only line")?.parse().map_err(|_| format!("--only layer: {line}"))?;
                        let i: usize = it.next().ok_or(format!("--only needs layer and matrix: {line}"))?.parse().map_err(|_| format!("--only matrix: {line}"))?;
                        if it.next().is_some() || i >= 4 {
                            return Err(format!("--only bad entry: {line}"));
                        }
                        set.insert((l, i));
                    }
                    Some(set)
                }
                None => None,
            };
            let tk_k: usize = opt(&args, "--teacher-k").map(|s| s.parse().map_err(|_| format!("bad --teacher-k {s}"))).transpose()?.unwrap_or(0);
            let ah = engine::read_wq_header(alt)?;
            let tch = if tk_k > 0 { teachers(path, &wins, ctx, tk_k)? } else { Vec::new() };
            let mut o = engine_opts(&args, ctx, 0);
            o.lm = LmMode::Exact;
            o.ppl = true;
            o.ppl_k = tk_k;
            o.max_ctx = ctx + 64;
            o.w_alt = Some(alt.to_string());
            let eng = LlmEngine::load(path, &o)?;
            let cfg = eng.cfg.clone();
            if let Some(ref set) = only {
                if let Some(&(l, _)) = set.iter().find(|&&(l, _)| l >= cfg.n_layer) {
                    return Err(format!("--only layer {l} out of range (0..{})", cfg.n_layer));
                }
            }
            let in_alt = match opt(&args, "--alt-plan") {
                Some(p) => apply_alt_plan(&eng, &o, ah.bits, p)?,
                None => vec![[false; 4]; cfg.n_layer],
            };
            // mean NLL: all positions after the first, and the second halves (as `ppl`)
            // with --teacher-k also the mean KL from the Q4_0 model (kept in `kls`)
            let kls = std::cell::Cell::new((0f64, 0f64));
            let score = || -> Result<(f64, f64), String> {
                let (mut a, mut k) = ([0f64; 4], [0f64; 4]);
                for (j, w) in wins.iter().enumerate() {
                    if tk_k > 0 {
                        eng.set_teacher(&tch[j])?;
                        let (nll, kl) = eng.nll_kl(w)?;
                        halves(&nll, ctx, &mut a);
                        halves(&kl, ctx, &mut k);
                    } else {
                        halves(&eng.nll(w)?, ctx, &mut a);
                    }
                }
                if tk_k > 0 {
                    kls.set((k[0] / k[1], k[2] / k[3]));
                }
                Ok((a[0] / a[1], a[2] / a[3]))
            };
            let t0 = std::time::Instant::now();
            let (b_all, b_half) = score()?;
            let (bk_all, bk_half) = kls.get();
            if tk_k > 0 {
                eprintln!("base: kl {bk_all:.5} (second halves {bk_half:.5})");
            }
            let where_s = match skip_n {
                Some(sk) => format!("after skipping {sk}"),
                None => "from the end".to_string(),
            };
            eprintln!("base: nll {b_all:.5} (second halves {b_half:.5}), {nwin} windows of {ctx} {where_s}, {:.1} s", t0.elapsed().as_secs_f64());
            let mut rows = vec![format!("layer\tmatrix\tbits\talt_bits\tbytes_saved\tdnll_all\tdnll_half\tstart{}", if tk_k > 0 { "\tdkl_all\tdkl_half" } else { "" })];
            const NAMES: [&str; 4] = ["qkv", "wo", "gate/up", "down"];
            for l in 0..cfg.n_layer {
                let lb = o.layer_bits(l);
                for i in 0..4 {
                    if lb[i] == ah.bits[i] {
                        continue;
                    }
                    if only.as_ref().is_some_and(|s| !s.contains(&(l, i))) {
                        continue;
                    }
                    let mut nb = lb;
                    nb[i] = ah.bits[i];
                    let saved = engine::layer_stride(&cfg, lb, o.w_gs) as i64 - engine::layer_stride(&cfg, nb, o.w_gs) as i64;
                    let start = in_alt[l][i];
                    eng.use_alt(l, i, !start)?;
                    let (a, h) = score()?;
                    let (ka, kh) = kls.get();
                    eng.use_alt(l, i, start)?;
                    // Always report the cost of this matrix being at alt bits (main -> alt).
                    let (da, dh) = if start { (b_all - a, b_half - h) } else { (a - b_all, h - b_half) };
                    let (dka, dkh) = if start { (bk_all - ka, bk_half - kh) } else { (ka - bk_all, kh - bk_half) };
                    let ktxt = if tk_k > 0 { format!(", dkl {dka:+.5} (halves {dkh:+.5})") } else { String::new() };
                    let (from_b, to_b) = if start { (ah.bits[i], lb[i]) } else { (lb[i], ah.bits[i]) };
                    eprintln!(
                        "[{:6.0} s] layer {l:2} {:<7} {from_b}->{to_b} ({}): dnll {da:+.5} (halves {dh:+.5}){ktxt}, {saved} bytes",
                        t0.elapsed().as_secs_f64(),
                        NAMES[i],
                        if start { "start=alt" } else { "start=main" }
                    );
                    let kcol = if tk_k > 0 { format!("\t{dka:.6}\t{dkh:.6}") } else { String::new() };
                    rows.push(format!("{l}\t{i}\t{}\t{}\t{saved}\t{da:.6}\t{dh:.6}\t{}{kcol}", lb[i], ah.bits[i], start as u8));
                }
            }
            // switching everything back must give the base again
            let (a, _) = score()?;
            eprintln!("check: nll {a:.5} after restoring (base {b_all:.5}){}", if tk_k > 0 { format!(", kl {:.5} (base {bk_all:.5})", kls.get().0) } else { String::new() });
            if let Some(f) = opt(&args, "--out") {
                std::fs::write(f, rows.join("\n") + "\n").map_err(|e| format!("{f}: {e}"))?;
                eprintln!("wrote {f}");
            }
        }
        "ppl" => {
            // fpt-llm ppl <gguf> <text file> [--ctx n] [--skip n] [--windows n] [--kv int8] [--dump file]
            // perplexity as llama.cpp computes it: the text in windows of ctx tokens (the
            // first replaced by BOS), each scored on its second half
            let path = args.get(2).ok_or("usage: fpt-llm ppl <gguf> <text file> [--ctx n] [--skip n] [--windows n]")?;
            let text = std::fs::read_to_string(args.get(3).ok_or("text file")?).map_err(|e| e.to_string())?;
            let ctx: usize = opt(&args, "--ctx").and_then(|s| s.parse().ok()).unwrap_or(2048);
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let t0 = std::time::Instant::now();
            let toks = tk.encode(&text);
            let nwin_all = toks.len() / ctx;
            let skip_arg = opt(&args, "--skip");
            let skip: usize = match skip_arg {
                Some(s) => s.parse().map_err(|_| format!("bad --skip {s}"))?,
                None => 0,
            };
            if skip > nwin_all {
                return Err(format!("--skip {skip}: text has only {nwin_all} windows of {ctx}"));
            }
            let avail = nwin_all - skip;
            let nwin: usize = match opt(&args, "--windows") {
                Some(s) => {
                    let w: usize = s.parse().map_err(|_| format!("bad --windows {s}"))?;
                    if skip_arg.is_some() && w > avail {
                        return Err(format!("--skip {skip} --windows {w}: text has only {nwin_all} windows of {ctx}"));
                    }
                    w.min(avail)
                }
                None => avail,
            };
            if skip_arg.is_some() && nwin == 0 {
                return Err(format!("--skip {skip}: no windows left (text has {nwin_all} windows of {ctx})"));
            }
            if skip > 0 {
                eprintln!("{} tokens ({:.1} s to tokenize), {nwin} windows of {ctx} (skip {skip})", toks.len(), t0.elapsed().as_secs_f64());
            } else {
                eprintln!("{} tokens ({:.1} s to tokenize), {nwin} windows of {ctx}", toks.len(), t0.elapsed().as_secs_f64());
            }
            // --teacher-k k: also the mean KL from the Q4_0 model's top-k distributions
            let tk_k: usize = opt(&args, "--teacher-k").map(|s| s.parse().map_err(|_| format!("bad --teacher-k {s}"))).transpose()?.unwrap_or(0);
            let window = |w: usize| {
                let mut win = toks[(skip + w) * ctx..(skip + w + 1) * ctx].to_vec();
                win[0] = tk.bos;
                win
            };
            if tk_k > 0 && opt(&args, "--decode").is_some() {
                return Err("--teacher-k goes with the prefill path, not --decode".into());
            }
            let mut o = engine_opts(&args, ctx, 0);
            o.lm = LmMode::Exact;
            o.ppl = true;
            o.ppl_k = tk_k;
            o.max_ctx = ctx + 64;
            if let Some(m) = opt(&args, "--decode").and_then(|t| t.parse::<usize>().ok()) {
                if !o.ms.contains(&m) {
                    o.ms.push(m);
                }
            }
            // --alt <file> --alt-plan <plan>: the matrices whose plan bits are the
            // alternative weights' bits come from that file (a plan evaluated without
            // writing its weight file; see wq-sens)
            match (opt(&args, "--alt"), opt(&args, "--alt-plan")) {
                (Some(a), Some(_)) => o.w_alt = Some(a.to_string()),
                (None, None) => {}
                _ => return Err("--alt and --alt-plan go together".into()),
            }
            let tch = if tk_k > 0 { teachers(path, &(0..nwin).map(window).collect::<Vec<_>>(), ctx, tk_k)? } else { Vec::new() };
            let eng = LlmEngine::load(path, &o)?;
            if let Some(p) = opt(&args, "--alt-plan") {
                let ab = engine::read_wq_header(o.w_alt.as_deref().ok_or("--alt-plan needs --alt")?)?.bits;
                apply_alt_plan(&eng, &o, ab, p)?;
            }
            if let Some(nc) = opt(&args, "--kv-center").and_then(|t| t.parse::<usize>().ok()) {
                // offsets from the end of the text (disjoint from the scored windows)
                let mut cal = Vec::new();
                for i in 0..nc.div_ceil(ctx) {
                    let e = toks.len() - i * ctx;
                    let mut w = toks[e - ctx..e].to_vec();
                    w[0] = tk.bos;
                    cal.push(w);
                }
                eng.calibrate_kv(&cal)?;
                eprintln!("kv offsets calibrated on {} tokens", cal.len() * ctx);
            }
            let t1 = std::time::Instant::now();
            let (mut sum, mut cnt, mut sum_all, mut cnt_all) = (0f64, 0usize, 0f64, 0usize);
            let mut dump = Vec::new();
            let mut ids = Vec::new();
            let mut kacc = [0f64; 4];
            for w in 0..nwin {
                let win = window(w);
                ids.extend_from_slice(&win);
                let nll = match opt(&args, "--decode").and_then(|t| t.parse::<usize>().ok()) {
                    Some(m) => eng.nll_decode(&win, m)?,
                    None if tk_k > 0 => {
                        eng.set_teacher(&tch[w])?;
                        let (nll, kl) = eng.nll_kl(&win)?;
                        halves(&kl, ctx, &mut kacc);
                        nll
                    }
                    None => eng.nll(&win)?,
                };
                for (p, &x) in nll.iter().enumerate() {
                    sum_all += x as f64;
                    cnt_all += 1;
                    if p >= ctx / 2 {
                        sum += x as f64;
                        cnt += 1;
                    }
                }
                dump.extend_from_slice(&nll);
                if w % 10 == 9 || w + 1 == nwin {
                    eprintln!("[{:6.1} s] window {:4}/{nwin}: ppl {:.4}", t1.elapsed().as_secs_f64(), w + 1, (sum / cnt as f64).exp());
                }
            }
            let el = t1.elapsed().as_secs_f64();
            println!(
                "ppl {:.4} (second halves, {cnt} tokens), {:.4} (all positions); {nwin} windows of {ctx} in {el:.1} s ({:.0} tok/s), kv {}",
                (sum / cnt as f64).exp(), (sum_all / cnt_all as f64).exp(), (nwin * ctx) as f64 / el,
                if o.kv_rot {
                    const CB: [&str; 8] = ["int8", "u4", "u4f", "lm4", "u3", "lm3", "u2", "lm2"];
                    format!("rotated k {} v {} group {} sink {}{}{}", CB[o.kv_cb[0] as usize], CB[o.kv_cb[1] as usize], o.kv_group, o.kv_sink, if o.kv_pack { format!(" window {} packed", o.kv_window) } else if o.kv_window > 0 { format!(" window {}", o.kv_window) } else { String::new() }, if o.kv_qscale { " centred+qscaled" } else if o.kv_center { " centred" } else { "" })
                } else if o.kv8 {
                    format!("int{}", o.kv_bits)
                } else {
                    "fp16".to_string()
                }
            );
            if tk_k > 0 {
                println!("kl {:.5} (second halves), {:.5} (all positions) from the Q4_0 model's top {tk_k}", kacc[2] / kacc[3], kacc[0] / kacc[1]);
            }
            if let Some(f) = opt(&args, "--dump") {
                let bytes: Vec<u8> = dump.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(f, bytes).map_err(|e| e.to_string())?;
                let idt: Vec<String> = ids.iter().map(|t| t.to_string()).collect();
                std::fs::write(format!("{f}.ids"), idt.join(" ")).map_err(|e| e.to_string())?;
            }
        }
        "needle" => {
            // fpt-llm needle <gguf> <text file> [--len n] [--depths 0.1,0.5,0.9] [kv options]
            // long-context retrieval: a passphrase sentence is put at each depth of a
            // haystack of about n tokens; the model is asked for it (greedy, 24 tokens)
            let path = args.get(2).ok_or("usage: fpt-llm needle <gguf> <text file> [--len n] [--depths d,..]")?;
            let text = std::fs::read_to_string(args.get(3).ok_or("text file")?).map_err(|e| e.to_string())?;
            let len: usize = opt(&args, "--len").and_then(|s| s.parse().ok()).unwrap_or(32768);
            let depths: Vec<f64> = opt(&args, "--depths").unwrap_or("0.5").split(',').filter_map(|x| x.parse().ok()).collect();
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let eng = LlmEngine::load(path, &engine_opts(&args, len + 256, 0))?;
            eprintln!(
                "{}: weights {:.2} GB on GPU, KV {:.2} GB for {} positions",
                eng.cfg.name, eng.weight_bytes as f64 / 1e9, eng.kv_bytes as f64 / 1e9, len + 256
            );
            let needle = " The secret passphrase is \"harbor-4127\". Remember it. ";
            let question = "\n\nWhat is the secret passphrase mentioned in the text above? Answer with the passphrase only.";
            let byte_at = |c: usize| text.char_indices().nth(c).map(|x| x.0).unwrap_or(text.len());
            let stop = |t: u32| tk.is_stop(t);
            for &d in &depths {
                let mut chars = len * 4;
                let ids = loop {
                    let end = byte_at(chars);
                    let mut cut = byte_at((chars as f64 * d) as usize);
                    while cut < end && !text.as_bytes()[cut].is_ascii_whitespace() {
                        cut += 1;
                    }
                    let body = format!("{}{needle}{}{question}", &text[..cut], &text[cut..end]);
                    let ids = tk.chat_prompt(None, &body);
                    if ids.len() <= len {
                        break ids;
                    }
                    chars = (chars as f64 * len as f64 / ids.len() as f64 * 0.995) as usize;
                };
                let (out, st) = eng.generate(&ids, 24, Some(&stop), None, |_| {})?;
                let ans = tk.decode(&out);
                println!(
                    "{} tokens, depth {d:.2}: {} (prompt {:.1} s, {:.0} tok/s; decode {:.1} tok/s) -> {:?}",
                    ids.len(),
                    if ans.contains("4127") { "FOUND" } else { "MISSED" },
                    st.ttft_ms / 1e3,
                    ids.len() as f64 / st.ttft_ms * 1e3,
                    st.decode_steps as f64 / (st.decode_ms / 1e3),
                    ans.trim()
                );
            }
        }
        "batchcheck" => {
            // fpt-llm batchcheck <gguf> <requests> [n] [--max-new k] --slots B [--kv int8]:
            // the first n requests through batched decoding, then each alone through
            // plain decoding; the outputs must be identical
            let path = args.get(2).ok_or("usage: fpt-llm batchcheck <gguf> <requests> [n] [--max-new k] --slots b")?;
            let mut reqs = read_requests(args.get(3).ok_or("requests file")?)?;
            let max_new: usize = opt(&args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(64);
            for r in reqs.iter_mut() {
                r.0 = max_new;
            }
            let opts0 = engine_opts(&args, reqs.iter().map(|(n, p)| p.len() + n).max().unwrap_or(512) + 64, 0);
            let n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2 * opts0.slots).min(reqs.len());
            let eng = LlmEngine::load(path, &opts0)?;
            let mut got: Vec<Option<Vec<u32>>> = vec![None; n];
            let t = std::time::Instant::now();
            let st = eng.serve(&reqs, n, None, true, |r| got[r.req] = Some(r.tokens.clone()))?;
            eprintln!(
                "batched: {n} requests in {:.2} s (prefill {:.2} s, decode {:.2} s: {} steps, {} tokens, {:.1} tok/s)",
                t.elapsed().as_secs_f64(), st.prefill_ms / 1e3, st.decode_ms / 1e3, st.steps, st.slot_steps,
                st.slot_steps as f64 / (st.decode_ms / 1e3).max(1e-9)
            );
            let t = std::time::Instant::now();
            let mut same = 0;
            let mut steps = 0;
            let mut dec = 0.0;
            for (i, g) in got.iter().enumerate() {
                let (o, gs) = eng.generate(&reqs[i].1, reqs[i].0, None, None, |_| {})?;
                steps += gs.decode_steps;
                dec += gs.decode_ms;
                let g = g.as_ref().ok_or(format!("request {i} missing from the batched run"))?;
                if *g == o {
                    same += 1;
                } else {
                    let d = g.iter().zip(&o).position(|(a, b)| a != b).unwrap_or(g.len().min(o.len()));
                    eprintln!("request {i}: differs at token {d} (lengths {} / {})", g.len(), o.len());
                }
            }
            eprintln!("single: {n} requests in {:.2} s (decode {:.1} tok/s)", t.elapsed().as_secs_f64(), steps as f64 / (dec / 1e3).max(1e-9));
            println!("{same}/{n} requests identical");
        }
        "prefill" => {
            // fpt-llm prefill <gguf> n1,n2,...: prompt processing time for synthetic prompts
            let path = args.get(2).ok_or("usage: fpt-llm prefill <gguf> <n1,n2,..> [--pf n]")?;
            let ns: Vec<usize> = args.get(3).map(String::as_str).unwrap_or("512,2048").split(',').filter_map(|x| x.parse().ok()).collect();
            let maxn = *ns.iter().max().unwrap_or(&512);
            let eng = LlmEngine::load(path, &engine_opts(&args, maxn + 64, 0))?;
            eprintln!("{}: prefill chunk {}", eng.cfg.name, eng.pf);
            for &n in &ns {
                let prompt: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
                let _ = eng.time_prompt(&prompt[..n.min(256)])?;
                let ms = eng.time_prompt(&prompt)?;
                println!("prompt {n:6} tok: {ms:9.1} ms  {:8.0} tok/s", n as f64 / ms * 1e3);
            }
        }
        "logits" => {
            // fpt-llm logits <gguf> <text> <out.bin>: raw f32 logits [n][vocab] of the
            // plain-text prompt (BOS + text), plus the token ids in <out.bin>.ids
            let path = args.get(2).ok_or("usage: fpt-llm logits <gguf> <text> <out.bin>")?;
            let text = args.get(3).ok_or("text")?;
            let outp = args.get(4).ok_or("out")?;
            let tk = Tokenizer::from_gguf(&Gguf::open(path)?)?;
            let mut ids = vec![tk.bos];
            ids.extend(tk.encode(text));
            let eng = LlmEngine::load(path, &engine_opts(&args, ids.len() + 64, ids.len()))?;
            // --last: only the last position, through the normal prompt path (prefill)
            let lg = if args.iter().any(|a| a == "--last") { vec![eng.last_logits(&ids)?] } else { eng.prompt_logits(&ids)? };
            let mut f = std::fs::File::create(outp).map_err(|e| e.to_string())?;
            for row in &lg {
                let b: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&b).map_err(|e| e.to_string())?;
            }
            std::fs::write(format!("{outp}.ids"), ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ")).map_err(|e| e.to_string())?;
            if lg.len() == ids.len() {
                for (i, row) in lg.iter().enumerate() {
                    let (am, mv) = row.iter().enumerate().fold((0, f32::MIN), |a, (j, &v)| if v > a.1 { (j, v) } else { a });
                    eprintln!("pos {i:3} in {:>12?} -> argmax {:>12?} ({mv:.3})", tk.decode(&ids[i..i + 1]), tk.decode(&[am as u32]));
                }
            }
        }
        _ => println!("usage: fpt-llm info <gguf> | tokenize <gguf> <text> | gen <gguf> <prompt> [max_new] [max_ctx] | logits <gguf> <text> <out.bin>"),
    }
    Ok(())
}
