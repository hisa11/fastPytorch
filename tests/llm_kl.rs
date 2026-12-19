//! Teacher KL in the perplexity head (`LlmOptions::ppl_k`, `LlmEngine::nll_kl`),
//! checked against the same quantity computed on the host from full distributions
//! (`teacher_topk` with k = vocabulary).  Skipped without a CUDA device or the small
//! model (models/small/rust29m.gguf, written by `fpt-train`).
use fpt::llm::engine::{LlmEngine, LlmOptions, LmMode, Teacher};
use fpt::llm::{gguf::Gguf, tokenizer::Tokenizer};

const MODEL: &str = "models/small/rust29m.gguf";

fn ready() -> bool {
    if let Err(e) = fpt::gpu::cuda::gpu() {
        eprintln!("skipping: {e}");
        return false;
    }
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skipping: {MODEL} missing");
        return false;
    }
    true
}

fn opts(n: usize, k: usize) -> LlmOptions {
    LlmOptions { max_ctx: n + 64, lm: LmMode::Exact, ppl: true, ppl_k: k, ppl_dump: true, ..Default::default() }
}

/// 300 tokens: a full chunk (256) and a partial one.  `code`: Rust source (the
/// model's training language) up to 150 tokens, then the same again, where the model
/// predicts with near certainty; else pseudo-random tokens
fn tokens(vocab: usize, code: bool) -> Vec<u32> {
    if code {
        let tk = Tokenizer::from_gguf(&Gguf::open(MODEL).unwrap()).unwrap();
        let src = "use std::collections::HashMap;\n\nfn count_words(text: &str) -> HashMap<String, usize> {\n    let mut counts = HashMap::new();\n    for word in text.split_whitespace() {\n        *counts.entry(word.to_lowercase()).or_insert(0) += 1;\n    }\n    counts\n}\n\nfn main() {\n    let text = std::fs::read_to_string(\"input.txt\").expect(\"read failed\");\n    let counts = count_words(&text);\n    let mut v: Vec<_> = counts.into_iter().collect();\n    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));\n    for (word, n) in v.iter().take(10) {\n        println!(\"{word}: {n}\");\n    }\n}\n";
        let mut t = tk.encode(src);
        t.truncate(150);
        let h = t.clone();
        while t.len() < 300 {
            t.extend_from_slice(&h);
        }
        t.truncate(300);
        return t;
    }
    let mut s = 12345u64;
    (0..300)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // mostly a small set of tokens, so the model has something to predict
            ((s >> 33) as usize % if (s >> 20) & 3 == 0 { vocab } else { 64 }) as u32
        })
        .collect()
}

/// KL(teacher || model) over the teacher's top ids plus the rest as one outcome, and
/// the exact KL, at position p from full log-probabilities (ids 0..v)
fn host_kl(t: &Teacher, top: &Teacher, s: &Teacher, p: usize, v: usize) -> (f64, f64) {
    let (lt, ls) = (&t.lp[p * v..(p + 1) * v], &s.lp[p * v..(p + 1) * v]);
    let exact: f64 = (0..v).map(|i| (lt[i] as f64).exp() * (lt[i] as f64 - ls[i] as f64)).sum();
    let (mut a, mut mt, mut ms) = (0f64, 0f64, 0f64);
    for &i in &top.idx[p * top.k..(p + 1) * top.k] {
        let (x, y) = (lt[i as usize] as f64, ls[i as usize] as f64);
        a += x.exp() * (x - y);
        mt += x.exp();
        ms += y.exp();
    }
    let (rt, rs) = (1.0 - mt, 1.0 - ms);
    (if rt > 1e-12 { a + rt * (rt.ln() - rs.max(1e-30).ln()) } else { a }, exact)
}

#[test]
fn teacher_kl_matches_host() {
    if ready() {
        // a 2-level KV cache: a clearly different distribution
        check(false, LlmOptions { kv8: true, kv_bits: 2, ..opts(300, 64) }, 1e-3);
    }
}

#[test]
fn teacher_kl_peaked() {
    if ready() {
        // near-certain teacher predictions (the model's rest mass is tiny: a top-k
        // mass of 1 - tiny must not decide the rest term); int8 KV cache student
        check(true, LlmOptions { kv8: true, ..opts(300, 64) }, 0.0);
    }
}

/// teacher: the model as is; student: `so`; `min_kl` the student's least mean KL
fn check(code: bool, so: LlmOptions, min_kl: f64) {
    const K: usize = 64;
    // teacher: the model as is; full distributions and the top K from the same run
    let eng = LlmEngine::load(MODEL, &opts(300, K)).unwrap();
    let v = eng.cfg.vocab;
    let toks = tokens(v, code);
    let n = toks.len() - 1;
    let full = eng.teacher_topk(&toks, v).unwrap();
    let top = eng.teacher_topk(&toks, K).unwrap();
    assert_eq!((full.tail.len(), top.idx.len()), (n, n * K));
    if code {
        let sure = (150..n).filter(|&p| full.lp[p * v + toks[p + 1] as usize] > -0.01).count();
        eprintln!("{sure} of {} repeated positions predicted with p > 0.99", n - 150);
        assert!(sure >= 10, "the teacher is not peaked");
    }
    for p in 0..n {
        // the top K are the K largest, ascending ids, log-probs as in the full run
        let ids = &top.idx[p * K..(p + 1) * K];
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        let kth = ids.iter().map(|&i| full.lp[p * v + i as usize]).fold(f32::MAX, f32::min);
        assert!(full.lp[p * v..(p + 1) * v].iter().filter(|&&x| x > kth).count() < K);
        for (j, &i) in ids.iter().enumerate() {
            assert!((top.lp[p * K + j] - full.lp[p * v + i as usize]).abs() < 1e-5);
        }
    }
    // the teacher against itself: no divergence; NLL as the full distributions give it
    eng.set_teacher(&top).unwrap();
    let (nll, kl) = eng.nll_kl(&toks).unwrap();
    for p in 0..n {
        assert!(kl[p].abs() < 2e-4, "position {p}: self KL {}", kl[p]);
        let want = -full.lp[p * v + toks[p + 1] as usize];
        assert!((nll[p] - want).abs() < 2e-3 * want.abs().max(1.0), "position {p}: nll {} vs {want}", nll[p]);
    }
    drop(eng);
    let eng = LlmEngine::load(MODEL, &so).unwrap();
    let sfull = eng.teacher_topk(&toks, v).unwrap();
    eng.set_teacher(&top).unwrap();
    let (_, kl) = eng.nll_kl(&toks).unwrap();
    let (mut sum, mut sum_exact) = (0f64, 0f64);
    for p in 0..n {
        let (want, exact) = host_kl(&full, &top, &sfull, p, v);
        assert!((kl[p] as f64 - want).abs() < 2e-4 + 2e-3 * want, "position {p}: kl {} vs host {want}", kl[p]);
        // merging outcomes never increases the divergence
        assert!(want <= exact + 1e-6, "position {p}: top-k KL {want} > exact {exact}");
        sum += want;
        sum_exact += exact;
    }
    eprintln!("student mean KL {:.5} (top {K} + rest), exact {:.5}", sum / n as f64, sum_exact / n as f64);
    assert!(sum / n as f64 >= min_kl, "student too close to the teacher to test anything");
}
