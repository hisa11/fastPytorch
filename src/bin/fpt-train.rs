//! fpt-train: build a language model from scratch with fpt's own GPU autograd.
//!
//!   fpt-train gradcheck                                   autograd vs f64 CPU reference
//!   fpt-train bpe <out.txt> <vocab> <paths..>             learn a byte-level BPE
//!   fpt-train data <bpe.txt> <out.bin> <paths..>          tokenize a corpus
//!   fpt-train train <data.bin> <out.fptm> [options]       train (time-boxed with --minutes)
//!   fpt-train sample <model.fptm> <bpe.txt> <prompt> [n]  generate with the training model
//!   fpt-train export <model.fptm> <bpe.txt> <out.gguf>    GGUF for `fpt-llm`
//!   fpt-train ppl <model.fptm> <bpe.txt> <text>           perplexity as `fpt-llm ppl`
//!   fpt-train lora <gguf> <train.txt> <out.lora> [--test t.txt]   LoRA on a Q4_0 model
//!   fpt-train lora-gen <gguf> <adapter|-> <question>      answer with (or without) an adapter
//!   fpt-train qft <gguf> <in.fptq> <text> <out.fptq>      tune low-bit scales and norms
//!
//! Paths may be files or directories (walked for .rs / .md / .txt files).

use fpt::rng::Rng;
use fpt::train::autograd::Tape;
use fpt::train::bpe::{self, Bpe};
use fpt::train::dev::Dev;
use fpt::train::lora::LoraModel;
use fpt::train::model::{AdamW, Cfg, Model};
use fpt::train::reference;
use std::time::Instant;

fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}
fn optn<T: std::str::FromStr>(args: &[String], k: &str, d: T) -> T {
    opt(args, k).and_then(|s| s.parse().ok()).unwrap_or(d)
}
/// positional arguments (not options or their values)
/// Options without a value (every other `--name` takes the next argument).
const SWITCHES: [&str; 3] = ["--profile", "--exact", "--no-norms"];

fn positional(args: &[String]) -> Vec<String> {
    let mut v = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if SWITCHES.contains(&args[i].as_str()) {
            i += 1;
        } else if args[i].starts_with("--") {
            i += 2;
        } else {
            v.push(args[i].clone());
            i += 1;
        }
    }
    v
}

fn walk(p: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    if p.is_dir() {
        let mut es: Vec<_> = std::fs::read_dir(p).map(|r| r.filter_map(|e| e.ok()).map(|e| e.path()).collect()).unwrap_or_default();
        es.sort();
        for e in es {
            walk(&e, out);
        }
    } else if p.extension().is_some_and(|e| e == "rs" || e == "md" || e == "txt") {
        out.push(p.to_path_buf());
    }
}

/// Documents (UTF-8 files) under the paths, at most max_bytes in all.
fn corpus(paths: &[String], max_bytes: usize) -> Vec<String> {
    let mut files = Vec::new();
    for p in paths {
        walk(std::path::Path::new(p), &mut files);
    }
    let mut docs = Vec::new();
    let mut tot = 0;
    for f in files {
        if let Ok(s) = std::fs::read_to_string(&f) {
            tot += s.len();
            docs.push(s);
            if tot >= max_bytes {
                break;
            }
        }
    }
    docs
}

fn read_data(path: &str) -> Result<(usize, Vec<u16>), String> {
    let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if raw.len() < 8 || &raw[..4] != b"FPTD" {
        return Err(format!("{path}: not a token file"));
    }
    let vocab = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    Ok((vocab, raw[8..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()))
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    // --profile / --exact are FPT_PROFILE / FPT_GEMM_EXACT as flags.  Dev::new reads
    // them, so they are set here, before anything else runs (still single-threaded).
    for (flag, var) in [("--profile", "FPT_PROFILE"), ("--exact", "FPT_GEMM_EXACT")] {
        if args.iter().any(|a| a == flag) {
            unsafe { std::env::set_var(var, "1") };
        }
    }
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let pos = positional(&args);
    match cmd {
        "gradcheck" => gradcheck(),
        "gemm-bench" => gemm_bench(&args),
        "bpe" => {
            let out = pos.first().ok_or("usage: fpt-train bpe <out.txt> <vocab> <paths..>")?;
            let vocab: usize = pos.get(1).and_then(|s| s.parse().ok()).ok_or("vocab size")?;
            let max_mb: usize = optn(&args, "--max-mb", 40);
            let t = Instant::now();
            let docs = corpus(&pos[2..], max_mb << 20);
            let text = docs.join("\n");
            let counts = bpe::word_counts(&text, threads());
            eprintln!("{} documents, {:.1} MB, {} distinct words ({:.1} s)", docs.len(), text.len() as f64 / 1e6, counts.len(), t.elapsed().as_secs_f64());
            let b = Bpe::train(&counts, vocab);
            b.save(out)?;
            eprintln!("{} merges -> {out} ({:.1} s)", b.merges.len(), t.elapsed().as_secs_f64());
            let sample = "fn main() {\n    let v: Vec<u32> = (0..10).collect();\n    println!(\"{:?}\", v);\n}";
            let ids = b.encode(sample, 1);
            eprintln!("sample: {} bytes -> {} tokens, round trip {}", sample.len(), ids.len(), b.decode(&ids) == sample);
            Ok(())
        }
        "data" => {
            let (bp, out) = (pos.first().ok_or("bpe")?, pos.get(1).ok_or("out")?);
            let b = Bpe::load(bp)?;
            let max_mb: usize = optn(&args, "--max-mb", 1 << 20);
            let t = Instant::now();
            let docs = corpus(&pos[2..], max_mb << 20);
            let mut toks: Vec<u16> = Vec::new();
            let mut bytes = 0;
            for d in &docs {
                toks.push(b.bos as u16);
                toks.extend(b.encode(d, threads()).into_iter().map(|t| t as u16));
                toks.push(b.eos as u16);
                bytes += d.len();
            }
            let mut raw = b"FPTD".to_vec();
            raw.extend((b.vocab_size() as u32).to_le_bytes());
            raw.extend(toks.iter().flat_map(|t| t.to_le_bytes()));
            std::fs::write(out, raw).map_err(|e| e.to_string())?;
            eprintln!(
                "{} documents, {:.1} MB -> {} tokens ({:.2} bytes/token) in {:.1} s",
                docs.len(),
                bytes as f64 / 1e6,
                toks.len(),
                bytes as f64 / toks.len() as f64,
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        "train" => train(&args, &pos),
        "sample" => {
            let dev = Dev::new()?;
            let m = Model::load(dev, pos.first().ok_or("model")?)?;
            let b = Bpe::load(pos.get(1).ok_or("bpe")?)?;
            let prompt = pos.get(2).map(String::as_str).unwrap_or("");
            let n: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
            let temp: f32 = optn(&args, "--temp", 0.0);
            let mut ids = vec![b.bos];
            ids.extend(b.encode(prompt, 1));
            let out = m.sample(&ids, n, temp, optn(&args, "--seed", 1))?;
            println!("{prompt}{}", b.decode(&out));
            Ok(())
        }
        "ppl" => {
            // perplexity as `fpt-llm ppl` computes it (windows of ctx tokens, the first
            // replaced by BOS, scored on their second halves), with the fp32 training model
            let dev = Dev::new()?;
            let m = Model::load(dev, pos.first().ok_or("usage: fpt-train ppl <model> <bpe> <text> [--ctx n] [--windows n]")?)?;
            let b = Bpe::load(pos.get(1).ok_or("bpe")?)?;
            let text = std::fs::read_to_string(pos.get(2).ok_or("text")?).map_err(|e| e.to_string())?;
            let ctx: usize = optn(&args, "--ctx", 256);
            let toks = b.encode(&text, threads());
            let nwin = optn(&args, "--windows", toks.len() / ctx).min(toks.len() / ctx);
            let (mut sum, mut cnt, mut sum_all, mut cnt_all) = (0f64, 0f64, 0f64, 0f64);
            for w in 0..nwin {
                let mut win: Vec<i32> = toks[w * ctx..(w + 1) * ctx].iter().map(|&t| t as i32).collect();
                win[0] = b.bos as i32;
                let s = ctx - 1;
                for half in [false, true] {
                    let ids = std::rc::Rc::new(dev.upload_i32(&win[..s])?);
                    let tgt: Vec<i32> = (0..s).map(|p| if half && p < ctx / 2 { -1 } else { win[p + 1] }).collect();
                    let n = tgt.iter().filter(|&&t| t >= 0).count();
                    let tg = dev.upload_i32(&tgt)?;
                    let mut tp = Tape::new(dev, false);
                    let lg = m.forward(&mut tp, &ids, 1, s)?;
                    let l = tp.xent(&lg, &tg, n)?.read()?;
                    if half {
                        sum += l[0] as f64;
                        cnt += l[1] as f64;
                    } else {
                        sum_all += l[0] as f64;
                        cnt_all += l[1] as f64;
                    }
                }
            }
            println!("ppl {:.4} (second halves, {cnt} tokens), {:.4} (all positions); {nwin} windows of {ctx}, fp32 training model", (sum / cnt).exp(), (sum_all / cnt_all).exp());
            Ok(())
        }
        "lora-ppl" => {
            // the frozen model's perplexity, windows as `fpt-llm ppl` (second halves)
            let dev = Dev::new()?;
            let rank: usize = optn(&args, "--rank", 16);
            let mut m = LoraModel::load(dev, pos.first().ok_or("gguf")?, rank, rank as f32, 1)?;
            let adapt = match opt(&args, "--adapter") {
                Some(a) => {
                    m.load_adapters(a)?;
                    true
                }
                None => false,
            };
            let text = std::fs::read_to_string(pos.get(1).ok_or("text")?).map_err(|e| e.to_string())?;
            let ctx: usize = optn(&args, "--ctx", 2048);
            let toks = m.tok.encode(&text);
            let nwin = optn(&args, "--windows", 2usize).min(toks.len() / ctx);
            let (mut sum, mut cnt) = (0f64, 0f64);
            for w in 0..nwin {
                let mut win: Vec<i32> = toks[w * ctx..(w + 1) * ctx].iter().map(|&t| t as i32).collect();
                win[0] = m.tok.bos as i32;
                let s = ctx - 1;
                let tgt: Vec<i32> = (0..s).map(|p| if p < ctx / 2 { -1 } else { win[p + 1] }).collect();
                let n = tgt.iter().filter(|&&t| t >= 0).count() as f64;
                let (l, _) = m.loss(&win[..s], &tgt, 1, s, false, adapt)?;
                if args.iter().any(|a| a == "--host") {
                    let lg = m.logits(&win[..s])?;
                    let v = m.cfg.vocab;
                    let mut hs = 0f64;
                    for p in ctx / 2..s {
                        let r = &lg[p * v..(p + 1) * v];
                        let mx = r.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
                        let lse = mx + r.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
                        hs += lse - r[win[p + 1] as usize] as f64;
                    }
                    eprintln!("window {w}: ppl {:.4} (loss), {:.4} (host log-softmax of the logits)", (l as f64).exp(), (hs / n).exp());
                } else {
                    eprintln!("window {w}: ppl {:.4}", (l as f64).exp());
                }
                sum += l as f64 * n;
                cnt += n;
            }
            println!("ppl {:.4} ({cnt} tokens, {nwin} windows of {ctx}), {}", (sum / cnt).exp(), if adapt { "with the adapter" } else { "without adapters" });
            Ok(())
        }
        "lora-logits" => {
            // compare with `fpt-llm logits <gguf> <text> <file>` (same ids)
            let dev = Dev::new()?;
            let m = LoraModel::load(dev, pos.first().ok_or("gguf")?, 1, 1.0, 1)?;
            let f = pos.get(1).ok_or("engine logits file")?;
            let ids: Vec<i32> = std::fs::read_to_string(format!("{f}.ids")).map_err(|e| e.to_string())?.split_whitespace().map(|t| t.parse().unwrap()).collect();
            let raw = std::fs::read(f).map_err(|e| e.to_string())?;
            let el: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let lg = m.logits(&ids)?;
            let v = m.cfg.vocab;
            for p in 0..ids.len() {
                let (a, b) = (&lg[p * v..(p + 1) * v], &el[p * v..(p + 1) * v]);
                let am = |r: &[f32]| r.iter().enumerate().fold((0, f32::MIN), |acc, (j, &x)| if x > acc.1 { (j, x) } else { acc }).0;
                let md = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                println!("pos {p:3} id {:6}: argmax lora {:6} engine {:6}  max |diff| {md:.3}", ids[p], am(a), am(b));
            }
            Ok(())
        }
        "lora-check" => {
            let dev = Dev::new()?;
            let m = LoraModel::load(dev, pos.first().ok_or("gguf")?, 1, 1.0, 1)?;
            let text = std::fs::read_to_string("bench/data/rust_book.txt").map_err(|e| e.to_string())?;
            let toks = m.tok.encode(&text[..20000]);
            let n = optn(&args, "--n", 12usize);
            let mut ids = vec![m.tok.bos as i32];
            ids.extend(toks[1..n].iter().map(|&t| t as i32));
            let mut x = m.embed_host(&ids)?;
            for l in 0..m.cfg.n_layer {
                let (md, r, y) = m.check_layer(&x, l)?;
                let mx = y.iter().fold(0f32, |a, &b| a.max(b.abs()));
                println!("layer {l}: {} tokens, max |gpu - cpu| {md:.3e}, output rms {r:.3e}, max |y| {mx:.3e}", ids.len());
                x = y;
            }
            Ok(())
        }
        "lora" => lora(&args, &pos),
        "qft-check" => {
            let dev = Dev::new()?;
            let q = fpt::train::qft::Qft::open(dev, pos.first().ok_or("gguf")?, pos.get(1).ok_or("fptq")?)?;
            let tp = pos.get(2).ok_or("text")?;
            let text = std::fs::read_to_string(tp).map_err(|e| format!("{tp}: {e}"))?;
            q.check(&text, optn(&args, "--layer", 0), optn(&args, "--ctx", 256))
        }
        "qft" => {
            let usage = "usage: fpt-train qft <q4_0 gguf> <in.fptq> <calibration text> <out.fptq> [--windows 16] [--epochs 4] [--lr 2e-3] [--no-norms] [--layers n]";
            let (gp, wp, tp, op) = (pos.first().ok_or(usage)?, pos.get(1).ok_or(usage)?, pos.get(2).ok_or(usage)?, pos.get(3).ok_or(usage)?);
            let dev = Dev::new()?;
            let q = fpt::train::qft::Qft::open(dev, gp, wp)?;
            let text = std::fs::read_to_string(tp).map_err(|e| format!("{tp}: {e}"))?;
            let o = fpt::train::qft::QftOpts {
                windows: optn(&args, "--windows", 16),
                ctx: optn(&args, "--ctx", 2048),
                epochs: optn(&args, "--epochs", 4),
                lr: optn(&args, "--lr", 2e-3),
                norms: !args.iter().any(|a| a == "--no-norms"),
                layers: optn(&args, "--layers", 1000),
            };
            q.run(wp, &text, op, &o)
        }
        "qft-kl-check" => {
            // gradient check of the end-to-end KL (use --exact for 3xTF32 GEMMs)
            let usage = "usage: fpt-train qft-kl-check <q4_0 gguf> <in.fptq> <text> [--ctx 256] [--teacher-k 64] [--layers 0,31] [--steps 1e-3,1e-4]";
            let (gp, wp, tp) = (pos.first().ok_or(usage)?, pos.get(1).ok_or(usage)?, pos.get(2).ok_or(usage)?);
            let dev = Dev::new()?;
            let q = fpt::train::qft::Qft::open(dev, gp, wp)?;
            let text = std::fs::read_to_string(tp).map_err(|e| format!("{tp}: {e}"))?;
            let ls: Vec<usize> = opt(&args, "--layers").unwrap_or("0,31").split(',').map(|v| v.parse().map_err(|_| format!("bad --layers {v}"))).collect::<Result<_, String>>()?;
            let rel: Vec<f64> = opt(&args, "--steps").unwrap_or("1e-3").split(',').map(|v| v.parse().map_err(|_| format!("bad --steps {v}"))).collect::<Result<_, String>>()?;
            q.check_kl(gp, &text, optn(&args, "--ctx", 256), optn(&args, "--teacher-k", 64), &ls, &rel)
        }
        "qft-kl" => {
            let usage = "usage: fpt-train qft-kl <q4_0 gguf> <in.fptq> <text> <out.fptq> [--windows 32] [--epochs 2] [--lr 1e-3] [--no-norms] [--teacher-k 64] [--val-skip 60] [--val-windows 4] [--eval-every 16] [--chunk 256]";
            let (gp, wp, tp, op) = (pos.first().ok_or(usage)?, pos.get(1).ok_or(usage)?, pos.get(2).ok_or(usage)?, pos.get(3).ok_or(usage)?);
            let dev = Dev::new()?;
            let q = fpt::train::qft::Qft::open(dev, gp, wp)?;
            let text = std::fs::read_to_string(tp).map_err(|e| format!("{tp}: {e}"))?;
            let o = fpt::train::qft::QftKlOpts {
                windows: optn(&args, "--windows", 32),
                ctx: optn(&args, "--ctx", 2048),
                epochs: optn(&args, "--epochs", 2),
                lr: optn(&args, "--lr", 1e-3),
                norms: !args.iter().any(|a| a == "--no-norms"),
                k: optn(&args, "--teacher-k", 64),
                val_skip: optn(&args, "--val-skip", 60),
                val_windows: optn(&args, "--val-windows", 4),
                eval_every: optn(&args, "--eval-every", 16).max(1),
                chunk: optn(&args, "--chunk", 256).max(1),
            };
            q.run_kl(gp, wp, &text, op, &o)
        }
        "lora-gen" => {
            let dev = Dev::new()?;
            let rank: usize = optn(&args, "--rank", 16);
            let mut m = LoraModel::load(dev, pos.first().ok_or("gguf")?, rank, optn(&args, "--alpha", rank as f32), 1)?;
            let ad = pos.get(1).ok_or("adapter (or -)")?;
            if ad != "-" {
                m.load_adapters(ad)?;
            }
            let q = pos.get(2).ok_or("question")?;
            let ids = m.tok.chat_prompt(None, q);
            let out = m.generate(&ids, optn(&args, "--max-new", 64), ad != "-")?;
            println!("{}", m.tok.decode(&out));
            Ok(())
        }
        "export" => {
            let dev = Dev::new()?;
            let m = Model::load(dev, pos.first().ok_or("model")?)?;
            let b = Bpe::load(pos.get(1).ok_or("bpe")?)?;
            let out = pos.get(2).ok_or("out")?;
            m.export_gguf(&b, opt(&args, "--name").unwrap_or("fpt-small"), out)?;
            eprintln!("wrote {out}");
            Ok(())
        }
        _ => Err("usage: fpt-train gradcheck | bpe | data | train | sample | export (see the source header)".into()),
    }
}

/// Times the GEMM shapes of the 29M training run (b16 x s256, d512, ffn 1536, vocab
/// 8192) in their layouts, so GEMM changes can be measured without a training run.
/// FPT_GEMM=tf32 times the TF32 kernels instead of bf16.
fn gemm_bench(args: &[String]) -> Result<(), String> {
    use fpt::train::dev::{Batch, Gm};
    let dev = Dev::new()?;
    dev.set_gemm_bf16(true);
    let reps: usize = optn(args, "--reps", 10);
    // (m, n, k, a k-contiguous, b k-contiguous)
    let shapes: [(usize, usize, usize, bool, bool); 12] = [
        (4096, 3072, 512, true, true),
        (4096, 512, 3072, true, false),
        (3072, 512, 4096, false, false),
        (4096, 512, 1536, true, true),
        (4096, 512, 512, true, true),
        (4096, 1536, 512, true, false),
        (512, 1536, 4096, false, false),
        (4096, 8192, 512, true, true),
        (4096, 512, 8192, true, false),
        (8192, 512, 4096, false, false),
        (512, 512, 4096, false, false),
        (256, 512, 4096, false, false),
    ];
    let max = shapes.iter().map(|&(m, n, k, ..)| (m * k).max(n * k).max(m * n)).max().unwrap();
    let mut rng = fpt::rng::Rng::new(1);
    let (a, b, c) = (dev.upload(&rng.vec(max, 1.0))?, dev.upload(&rng.vec(max, 1.0))?, dev.alloc(max)?);
    println!("gemm: {}", gemm_name(dev));
    let mut total = 0.0;
    for &(m, n, k, akc, bkc) in &shapes {
        let ga = Gm::new(a.ptr, if akc { k } else { m }, akc);
        let gb = Gm::new(b.ptr, if bkc { k } else { n }, bkc);
        let gc = Gm::new(c.ptr, n, true);
        for _ in 0..3 {
            dev.gemm(m, n, k, ga, gb, gc, 1.0, 0.0, Batch::ONE)?;
        }
        // best of 5 trials: other GPU work (the other agent, tests) only ever adds time
        let mut us = f64::INFINITY;
        for _ in 0..5 {
            dev.sync()?;
            let t = Instant::now();
            for _ in 0..reps {
                dev.gemm(m, n, k, ga, gb, gc, 1.0, 0.0, Batch::ONE)?;
            }
            dev.sync()?;
            us = us.min(t.elapsed().as_secs_f64() * 1e6 / reps as f64);
        }
        total += us;
        let lay = format!("{}{}", if akc { "k" } else { "m" }, if bkc { "k" } else { "n" });
        println!("{lay} m{m:<5} n{n:<5} k{k:<5} {us:8.1} us {:6.2} TFLOPS", 2.0 * (m * n * k) as f64 / us * 1e-6);
    }
    println!("sum {total:.1} us");
    Ok(())
}

/// The precision of the fp32-operand GEMMs (and of flash attention, which follows it).
fn gemm_name(dev: &Dev) -> &'static str {
    if dev.gemm_is_bf16() {
        "bf16"
    } else if std::env::var_os("FPT_GEMM_EXACT").is_some() {
        "3xTF32"
    } else {
        "tf32"
    }
}

/// GPU loss and gradients of a tiny random model against the f64 CPU reference
/// (finite differences on a sample of entries of every parameter).
fn gradcheck() -> Result<(), String> {
    let dev = Dev::new()?;
    let cfg = Cfg { vocab: 96, d: 64, n_layer: 2, n_head: 4, n_kv: 2, hd: 16, ffn: 96, seq: 12, rope_base: 10000.0, eps: 1e-5 };
    let m = Model::new(dev, cfg.clone(), 7)?;
    // larger random weights than the init (and non-unit gains) so every path matters
    let mut rng = Rng::new(3);
    for p in &m.params {
        let n = p.t.n();
        let v: Vec<f32> = if p.t.rows == 1 { (0..n).map(|_| 1.0 + rng.uniform(0.5)).collect() } else { rng.vec(n, 0.25) };
        p.t.buf.write(&v)?;
    }
    let (b, s) = (3, cfg.seq);
    let win: Vec<u32> = (0..b * (s + 1)).map(|_| (rng.next_u64() % cfg.vocab as u64) as u32).collect();
    let mut tp = Tape::new(dev, true);
    let l = m.loss(&mut tp, &win, b, s)?;
    let lv = l.read()?;
    let g = tp.backward(&l)?;
    let ps: Vec<Vec<f64>> = m.params.iter().map(|p| p.t.read().unwrap().iter().map(|&x| x as f64).collect()).collect();
    let lref = reference::loss(&cfg, &ps, &win, b, s);
    println!("loss: gpu {:.6}, cpu f64 {:.6} (rel diff {:.1e})", lv[0] / lv[1], lref, ((lv[0] / lv[1]) as f64 - lref).abs() / lref);
    let mut worst = 0f64;
    for (pi, p) in m.params.iter().enumerate() {
        let gg = g.get(&p.t).ok_or(format!("no gradient for {}", p.name))?.read()?;
        let rmsg = (gg.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / gg.len() as f64).sqrt();
        let mut idx: Vec<usize> = (0..6).map(|_| (rng.next_u64() % gg.len() as u64) as usize).collect();
        idx.push((0..gg.len()).max_by(|&a, &b| gg[a].abs().partial_cmp(&gg[b].abs()).unwrap()).unwrap());
        let mut err = 0f64;
        for &i in &idx {
            let h = 1e-4;
            let mut pp = ps.clone();
            pp[pi][i] += h;
            let lp = reference::loss(&cfg, &pp, &win, b, s);
            pp[pi][i] -= 2.0 * h;
            let lm = reference::loss(&cfg, &pp, &win, b, s);
            let fd = (lp - lm) / (2.0 * h);
            err = err.max((gg[i] as f64 - fd).abs() / rmsg.max(1e-12));
        }
        worst = worst.max(err);
        println!("{:14} grad rms {:.3e}: max |gpu - finite diff| / rms = {:.2e}", p.name, rmsg, err);
    }
    let exact = std::env::var_os("FPT_GEMM_EXACT").is_some();
    let tol = if exact { 1e-3 } else { 3e-2 };
    println!(
        "worst relative error {worst:.2e}: {} (tolerance {tol:.0e}, {} GEMMs)",
        if worst < tol { "PASS" } else { "FAIL" },
        if exact {
            "3xTF32 (fp32-accurate)"
        } else if dev.gemm_is_bf16() {
            "bf16 (FPT_GEMM=bf16; finite differences of a bf16 forward are noisy)"
        } else {
            "TF32"
        }
    );
    Ok(())
}

fn train(args: &[String], pos: &[String]) -> Result<(), String> {
    let (dp, out) = (pos.first().ok_or("usage: fpt-train train <data.bin> <out.fptm>")?, pos.get(1).ok_or("out")?);
    let (vocab, toks) = read_data(dp)?;
    let dev = Dev::new()?;
    // bf16 tensor-core GEMMs unless FPT_GEMM=tf32 or --exact pins the precision
    dev.set_gemm_bf16(true);
    eprintln!("gemm: {}", gemm_name(dev));
    let seq: usize = optn(args, "--seq", 256);
    let mut m = if let Some(r) = opt(args, "--resume") {
        Model::load(dev, r)?
    } else {
        let d: usize = optn(args, "--d", 512);
        let heads: usize = optn(args, "--heads", 8);
        let cfg = Cfg {
            vocab,
            d,
            n_layer: optn(args, "--layers", 8),
            n_head: heads,
            n_kv: optn(args, "--kv", heads / 2),
            hd: optn(args, "--hd", d / heads),
            ffn: optn(args, "--ffn", d * 3),
            seq,
            rope_base: optn(args, "--rope-base", 10000.0),
            eps: 1e-5,
        };
        Model::new(dev, cfg, optn(args, "--seed", 1))?
    };
    let c = m.cfg.clone();
    let b: usize = optn(args, "--batch", 16);
    let steps: usize = optn(args, "--steps", 4000);
    let minutes: f64 = optn(args, "--minutes", 1e9);
    let lr_max: f32 = optn(args, "--lr", 1e-3);
    let lr_min: f32 = optn(args, "--min-lr", lr_max / 10.0);
    let warmup: usize = optn(args, "--warmup", 200);
    let eval_every: usize = optn(args, "--eval-every", 500);
    let opt_ = AdamW { wd: optn(args, "--wd", 0.1), ..Default::default() };
    // last 1% for validation
    let nval = toks.len() / 100;
    let (train_t, val_t) = toks.split_at(toks.len() - nval);
    eprintln!(
        "model: {} params ({} layers, d {}, {} heads / {} kv x {}, ffn {}, vocab {}); data {} train / {} val tokens; batch {} x {}",
        c.params(),
        c.n_layer,
        c.d,
        c.n_head,
        c.n_kv,
        c.hd,
        c.ffn,
        c.vocab,
        train_t.len(),
        val_t.len(),
        b,
        seq
    );
    let mut rng = Rng::new(optn(args, "--data-seed", 11));
    let window = |rng: &mut Rng, t: &[u16]| -> Vec<u32> {
        let o = (rng.next_u64() % (t.len() - seq - 1) as u64) as usize;
        t[o..o + seq + 1].iter().map(|&x| x as u32).collect()
    };
    let mut vrng = Rng::new(99);
    let val_batches: Vec<Vec<u32>> = (0..8).map(|_| (0..b).flat_map(|_| window(&mut vrng, val_t)).collect()).collect();
    let evaluate = |m: &Model| -> Result<f64, String> {
        let mut tot = 0.0;
        let mut cnt = 0.0;
        for w in &val_batches {
            let mut tp = Tape::new(dev, false);
            let l = m.loss(&mut tp, w, b, seq)?.read()?;
            tot += l[0] as f64;
            cnt += l[1] as f64;
        }
        Ok(tot / cnt)
    };
    let t0 = Instant::now();
    let mut tl = Instant::now();
    let mut tok_since = 0usize;
    let start = m.step;
    let mut best = f64::INFINITY;
    while m.step < steps && t0.elapsed().as_secs_f64() < minutes * 60.0 {
        let it = m.step;
        let lr = if it < warmup {
            lr_max * (it + 1) as f32 / warmup as f32
        } else {
            let p = ((it - warmup) as f32 / (steps - warmup).max(1) as f32).min(1.0);
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f32::consts::PI * p).cos())
        };
        let win: Vec<u32> = (0..b).flat_map(|_| window(&mut rng, train_t)).collect();
        let mut tp = Tape::new(dev, true);
        let l = m.loss(&mut tp, &win, b, seq)?;
        let g = tp.backward(&l)?;
        m.update(&g, &opt_, lr)?;
        tok_since += b * seq;
        if m.step % 25 == 0 || m.step == start + 1 {
            let lv = l.read()?;
            let gn = m.grad_norm()?;
            let dt = tl.elapsed().as_secs_f64();
            eprintln!(
                "step {:6}  loss {:.4}  |g| {:.3}  lr {:.2e}  {:.0} tok/s  device {:.2} GB (peak {:.2})  {:.0} s",
                m.step,
                lv[0] / lv[1],
                gn,
                lr,
                tok_since as f64 / dt,
                dev.live.get() as f64 / 1e9,
                dev.peak.get() as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
            tl = Instant::now();
            tok_since = 0;
        }
        if m.step % eval_every == 0 {
            let vl = evaluate(&m)?;
            let better = vl < best;
            eprintln!("step {:6}  val loss {:.4} (ppl {:.2}){}", m.step, vl, vl.exp(), if better { ", best: saved" } else { "" });
            if better {
                best = vl;
                m.save(out)?;
            }
        }
    }
    let vl = evaluate(&m)?;
    eprintln!("final step {}: val loss {:.4} (ppl {:.2}), {:.1} min", m.step, vl, vl.exp(), t0.elapsed().as_secs_f64() / 60.0);
    if vl < best {
        m.save(out)?;
        eprintln!("saved {out}");
    } else {
        m.save(&format!("{out}.last"))?;
        eprintln!("kept {out} (val loss {best:.4}); last state in {out}.last");
    }
    dev.profile_report();
    Ok(())
}

/// Question / answer pairs ("Q: ..", "A: ..", optional "K: key|facts" for the
/// recall check), blank-line separated.
fn read_qa(path: &str) -> Result<Vec<(String, String, Vec<String>)>, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for blk in s.split("\n\n") {
        let (mut q, mut a, mut k) = (String::new(), String::new(), Vec::new());
        for l in blk.lines() {
            if let Some(x) = l.strip_prefix("Q: ") {
                q = x.to_string();
            } else if let Some(x) = l.strip_prefix("A: ") {
                a = x.to_string();
            } else if let Some(x) = l.strip_prefix("K: ") {
                k = x.split('|').map(|t| t.to_string()).collect();
            }
        }
        if !q.is_empty() && !a.is_empty() {
            out.push((q, a, k));
        }
    }
    Ok(out)
}

/// (ids, targets) of a chat example: loss on the answer and the end-of-turn token.
fn qa_example(m: &LoraModel, q: &str, a: &str) -> (Vec<i32>, Vec<i32>) {
    let p = m.tok.chat_prompt(None, q);
    let mut t = p.clone();
    t.extend(m.tok.encode(a));
    t.push(m.tok.eot.unwrap_or(m.tok.eos));
    let ids: Vec<i32> = t[..t.len() - 1].iter().map(|&x| x as i32).collect();
    let tgt: Vec<i32> = (0..t.len() - 1).map(|i| if i + 1 >= p.len() { t[i + 1] as i32 } else { -1 }).collect();
    (ids, tgt)
}

/// A batch of examples padded to the longest (padding: targets -1, after the end,
/// so the causal attention of real tokens never sees it).
fn pad_batch(ex: &[&(Vec<i32>, Vec<i32>)]) -> (Vec<i32>, Vec<i32>, usize) {
    let s = ex.iter().map(|e| e.0.len()).max().unwrap_or(1);
    let (mut ids, mut tgt) = (Vec::new(), Vec::new());
    for e in ex {
        ids.extend_from_slice(&e.0);
        ids.extend(std::iter::repeat_n(0, s - e.0.len()));
        tgt.extend_from_slice(&e.1);
        tgt.extend(std::iter::repeat_n(-1, s - e.1.len()));
    }
    (ids, tgt, s)
}

fn lora(args: &[String], pos: &[String]) -> Result<(), String> {
    let usage = "usage: fpt-train lora <gguf> <train.txt> <out.lora> [--test t.txt] [--rank 16] [--steps 60] [--lr 2e-4] [--batch 4]";
    let (path, trp, out) = (pos.first().ok_or(usage)?, pos.get(1).ok_or(usage)?, pos.get(2).ok_or(usage)?);
    let dev = Dev::new()?;
    let rank: usize = optn(args, "--rank", 16);
    let t0 = Instant::now();
    let mut m = LoraModel::load(dev, path, rank, optn(args, "--alpha", rank as f32), optn(args, "--seed", 1))?;
    eprintln!(
        "{}: frozen Q4_0 weights {:.2} GB on the GPU, LoRA rank {rank}: {} trainable parameters ({:.1} s)",
        m.cfg.name,
        m.base_bytes as f64 / 1e9,
        m.lora_params(),
        t0.elapsed().as_secs_f64()
    );
    let train = read_qa(trp)?;
    let test = match opt(args, "--test") {
        Some(t) => read_qa(t)?,
        None => Vec::new(),
    };
    let tr_ex: Vec<(Vec<i32>, Vec<i32>)> = train.iter().map(|(q, a, _)| qa_example(&m, q, a)).collect();
    let te_ex: Vec<(Vec<i32>, Vec<i32>)> = test.iter().map(|(q, a, _)| qa_example(&m, q, a)).collect();
    let b: usize = optn(args, "--batch", 4);
    let eval = |m: &LoraModel, ex: &[(Vec<i32>, Vec<i32>)], adapt: bool| -> Result<f64, String> {
        let (mut tot, mut cnt) = (0f64, 0f64);
        for c in ex.chunks(b) {
            let refs: Vec<&(Vec<i32>, Vec<i32>)> = c.iter().collect();
            let (ids, tgt, s) = pad_batch(&refs);
            let n = tgt.iter().filter(|&&t| t >= 0).count() as f64;
            let (l, _) = m.loss(&ids, &tgt, c.len(), s, false, adapt)?;
            tot += l as f64 * n;
            cnt += n;
        }
        Ok(tot / cnt.max(1.0))
    };
    let recall = |m: &LoraModel, adapt: bool| -> Result<usize, String> {
        let mut hits = 0;
        for (q, _, keys) in &test {
            let ids = m.tok.chat_prompt(None, q);
            let ans = m.tok.decode(&m.generate(&ids, 48, adapt)?);
            let ok = keys.iter().any(|k| ans.to_lowercase().contains(&k.to_lowercase()));
            hits += ok as usize;
            eprintln!("  [{}] {q}\n      -> {}", if ok { "hit" } else { "miss" }, ans.trim().replace('\n', " "));
        }
        Ok(hits)
    };
    if !te_ex.is_empty() {
        let l0 = eval(&m, &te_ex, false)?;
        eprintln!("before: held-out answer loss {l0:.3} (ppl {:.2})", l0.exp());
        if !args.iter().any(|a| a == "--no-gen") {
            let h = recall(&m, false)?;
            eprintln!("before: key facts recalled in {h}/{} held-out answers", test.len());
        }
    }
    let rep_n: usize = optn(args, "--replay-n", 0);
    let rep_len: usize = optn(args, "--replay-len", 128);
    let rep_toks: Vec<u32> = match opt(args, "--replay") {
        Some(p) if rep_n > 0 => {
            let docs = corpus(&[p.to_string()], optn(args, "--replay-bytes", 2_000_000));
            let t = m.tok.encode(&docs.join("\n"));
            eprintln!("replay: {} tokens from {p}, {rep_n} windows of {rep_len} per step", t.len());
            t
        }
        _ => Vec::new(),
    };
    // general language modelling: perplexity of the first windows of a text
    let ppl_text = match opt(args, "--ppl-text") {
        Some(p) => Some(m.tok.encode(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)),
        None => None,
    };
    let gen_ppl = |m: &LoraModel, adapt: bool| -> Result<f64, String> {
        let toks = ppl_text.as_ref().unwrap();
        let ctx = 512;
        let (mut sum, mut cnt) = (0f64, 0f64);
        for w in 0..8 {
            let mut win: Vec<i32> = toks[w * ctx..(w + 1) * ctx].iter().map(|&t| t as i32).collect();
            win[0] = m.tok.bos as i32;
            let tgt: Vec<i32> = (0..ctx - 1).map(|p| if p < ctx / 2 { -1 } else { win[p + 1] }).collect();
            let n = tgt.iter().filter(|&&t| t >= 0).count() as f64;
            let (l, _) = m.loss(&win[..ctx - 1], &tgt, 1, ctx - 1, false, adapt)?;
            sum += l as f64 * n;
            cnt += n;
        }
        Ok((sum / cnt).exp())
    };
    if ppl_text.is_some() {
        eprintln!("before: text perplexity {:.4} (8 windows of 512)", gen_ppl(&m, false)?);
    }
    let steps: usize = optn(args, "--steps", 60);
    let lr_max: f32 = optn(args, "--lr", 2e-4);
    let opt_ = AdamW { wd: 0.0, ..Default::default() };
    let mut rng = Rng::new(5);
    let mut order: Vec<usize> = Vec::new();
    let t1 = Instant::now();
    for st in 0..steps {
        if order.len() < b {
            let mut o: Vec<usize> = (0..tr_ex.len()).collect();
            for i in (1..o.len()).rev() {
                o.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            order.extend(o);
        }
        let pick: Vec<usize> = order.drain(..b).collect();
        let mut refs: Vec<&(Vec<i32>, Vec<i32>)> = pick.iter().map(|&i| &tr_ex[i]).collect();
        // replay: plain-text windows from another corpus, so that the adapter does
        // not drift away from general language modelling
        let mut rep: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
        for _ in 0..rep_n {
            let i = (rng.next_u64() % (rep_toks.len() - rep_len - 1) as u64) as usize;
            let mut ids: Vec<i32> = rep_toks[i..i + rep_len].iter().map(|&t| t as i32).collect();
            ids[0] = m.tok.bos as i32;
            let tgt: Vec<i32> = (0..rep_len).map(|p| rep_toks[i + p + 1] as i32).collect();
            rep.push((ids, tgt));
        }
        refs.extend(rep.iter());
        let nb = refs.len();
        let (ids, tgt, s) = pad_batch(&refs);
        let lr = lr_max * if st < 5 { (st + 1) as f32 / 5.0 } else { 1.0 - 0.9 * (st - 5) as f32 / (steps - 5).max(1) as f32 };
        let (l, g) = m.loss(&ids, &tgt, nb, s, true, true)?;
        m.update(g.as_ref().unwrap(), &opt_, lr)?;
        if st % 5 == 0 || st + 1 == steps {
            eprintln!(
                "step {:4}  loss {:.4}  |g| {:.3}  lr {:.1e}  {:.1} s/step  device peak {:.2} GB",
                st + 1,
                l,
                m.grad_norm()?,
                lr,
                t1.elapsed().as_secs_f64() / (st + 1) as f64,
                dev.peak.get() as f64 / 1e9
            );
        }
    }
    m.save(out)?;
    eprintln!("saved {out} ({:.1} min of training)", t1.elapsed().as_secs_f64() / 60.0);
    if !te_ex.is_empty() {
        let l1 = eval(&m, &te_ex, true)?;
        eprintln!("after: held-out answer loss {l1:.3} (ppl {:.2})", l1.exp());
        let ltr = eval(&m, &tr_ex, true)?;
        eprintln!("after: training answer loss {ltr:.3}");
        if ppl_text.is_some() {
            eprintln!("after: text perplexity {:.4} (8 windows of 512)", gen_ppl(&m, true)?);
        }
        if !args.iter().any(|a| a == "--no-gen") {
            let h = recall(&m, true)?;
            eprintln!("after: key facts recalled in {h}/{} held-out answers", test.len());
        }
    }
    Ok(())
}
