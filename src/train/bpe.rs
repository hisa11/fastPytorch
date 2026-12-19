//! Byte-level BPE: training on a corpus and fast encoding of training data.
//!
//! Pre-tokenization is the Llama 3 one of the inference tokenizer, and the result
//! is stored in the GGUF form that `llm::tokenizer::Tokenizer::from_gguf` reads
//! (tokens as GPT-2 byte-mapped strings, merges "a b" by rank), so a model trained
//! here runs in the inference engine with the same token ids.

use crate::llm::tokenizer::{bytes_to_unicode, pre_tokenize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub const BOS: &str = "<|begin_of_text|>";
pub const EOS: &str = "<|end_of_text|>";

pub struct Bpe {
    /// token id -> bytes (the special tokens last, with empty bytes)
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<(u32, u32)>,
    pub bos: u32,
    pub eos: u32,
    rank: HashMap<(u32, u32), u32>,
    whole: HashMap<Vec<u8>, u32>,
}

/// Word (pre-token) frequencies of a text, counted on `threads` threads.
pub fn word_counts(text: &str, threads: usize) -> HashMap<Vec<u8>, u64> {
    let chunks = split_text(text, threads);
    let parts: Vec<HashMap<Vec<u8>, u64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|c| {
                sc.spawn(move || {
                    let mut m: HashMap<Vec<u8>, u64> = HashMap::new();
                    for w in pre_tokenize(c) {
                        *m.entry(w.into_bytes()).or_default() += 1;
                    }
                    m
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all = HashMap::new();
    for p in parts {
        for (k, v) in p {
            *all.entry(k).or_default() += v;
        }
    }
    all
}

/// Split at line starts into about n pieces (pre-tokens never cross a "\n" + letter).
fn split_text(text: &str, n: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let step = text.len() / n.max(1) + 1;
    while start < text.len() {
        let mut end = (start + step).min(text.len());
        while end < text.len() && !(text.is_char_boundary(end) && text.as_bytes()[end - 1] == b'\n' && text.as_bytes()[end].is_ascii_alphabetic()) {
            end += 1;
        }
        out.push(&text[start..end]);
        start = end;
    }
    out
}

impl Bpe {
    /// Learn merges until the vocabulary (256 bytes + merges + 2 special tokens) has
    /// `vocab_size` entries.
    pub fn train(counts: &HashMap<Vec<u8>, u64>, vocab_size: usize) -> Bpe {
        let mut words: Vec<(Vec<u32>, i64)> = counts.iter().map(|(w, &c)| (w.iter().map(|&b| b as u32).collect(), c as i64)).collect();
        words.sort();
        let mut pc: HashMap<(u32, u32), i64> = HashMap::new();
        let mut wh: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (wi, (s, c)) in words.iter().enumerate() {
            for p in s.windows(2) {
                let k = (p[0], p[1]);
                *pc.entry(k).or_default() += c;
                wh.entry(k).or_default().push(wi as u32);
            }
        }
        let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> = pc.iter().map(|(&k, &c)| (c, Reverse(k))).collect();
        let n_merges = vocab_size.saturating_sub(258);
        let mut merges = Vec::with_capacity(n_merges);
        let mut stamp = vec![u32::MAX; words.len()];
        while merges.len() < n_merges {
            let Some((c, Reverse(pair))) = heap.pop() else { break };
            if pc.get(&pair).copied().unwrap_or(0) != c || c <= 0 {
                continue; // stale
            }
            let new = 256 + merges.len() as u32;
            let mi = merges.len() as u32;
            merges.push(pair);
            let ws = wh.remove(&pair).unwrap_or_default();
            let mut touched: HashMap<(u32, u32), i64> = HashMap::new();
            for wi in ws {
                if stamp[wi as usize] == mi {
                    continue;
                }
                stamp[wi as usize] = mi;
                let (s, cnt) = &mut words[wi as usize];
                let cnt = *cnt;
                if !s.windows(2).any(|p| (p[0], p[1]) == pair) {
                    continue;
                }
                for p in s.windows(2) {
                    *touched.entry((p[0], p[1])).or_default() -= cnt;
                }
                let mut out = Vec::with_capacity(s.len());
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && (s[i], s[i + 1]) == pair {
                        out.push(new);
                        i += 2;
                    } else {
                        out.push(s[i]);
                        i += 1;
                    }
                }
                *s = out;
                for p in s.windows(2) {
                    let k = (p[0], p[1]);
                    *touched.entry(k).or_default() += cnt;
                    if p[0] == new || p[1] == new {
                        wh.entry(k).or_default().push(wi);
                    }
                }
            }
            for (k, d) in touched {
                if d == 0 {
                    continue;
                }
                let e = pc.entry(k).or_default();
                *e += d;
                if *e > 0 {
                    heap.push((*e, Reverse(k)));
                }
            }
            pc.remove(&pair);
        }
        Self::from_merges(merges)
    }

    pub fn from_merges(merges: Vec<(u32, u32)>) -> Bpe {
        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        for &(a, b) in &merges {
            let v = [vocab[a as usize].clone(), vocab[b as usize].clone()].concat();
            vocab.push(v);
        }
        let bos = vocab.len() as u32;
        vocab.push(Vec::new());
        vocab.push(Vec::new());
        let rank = merges.iter().enumerate().map(|(i, &p)| (p, i as u32)).collect();
        let mut whole = HashMap::new();
        for (i, v) in vocab.iter().enumerate().take(bos as usize) {
            whole.entry(v.clone()).or_insert(i as u32);
        }
        Bpe { vocab, merges, bos, eos: bos + 1, rank, whole }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Token ids of one pre-token (whole-word hits first, as the Llama 3 tokenizer).
    fn encode_word(&self, w: &[u8]) -> Vec<u32> {
        if let Some(&id) = self.whole.get(w) {
            return vec![id];
        }
        let mut s: Vec<u32> = w.iter().map(|&b| b as u32).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for k in 0..s.len().saturating_sub(1) {
                if let Some(&r) = self.rank.get(&(s[k], s[k + 1]))
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, k));
                }
            }
            let Some((r, k)) = best else { break };
            s[k] = 256 + r;
            s.remove(k + 1);
        }
        s
    }

    /// Encode a text on `threads` threads (pre-token results cached per thread).
    pub fn encode(&self, text: &str, threads: usize) -> Vec<u32> {
        let chunks = split_text(text, threads * 4);
        let parts: Vec<Vec<u32>> = std::thread::scope(|sc| {
            let per = chunks.len().div_ceil(threads.max(1));
            let hs: Vec<_> = chunks
                .chunks(per.max(1))
                .map(|cs| {
                    sc.spawn(move || {
                        let mut cache: HashMap<String, Vec<u32>> = HashMap::new();
                        let mut out = Vec::new();
                        for c in cs {
                            for w in pre_tokenize(c) {
                                if let Some(ids) = cache.get(&w) {
                                    out.extend_from_slice(ids);
                                } else {
                                    let ids = self.encode_word(w.as_bytes());
                                    out.extend_from_slice(&ids);
                                    cache.insert(w, ids);
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        parts.concat()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.vocab.get(i as usize).cloned().unwrap_or_default()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// GGUF form: (tokens, token types, merges).
    pub fn gguf_tables(&self) -> (Vec<String>, Vec<i32>, Vec<String>) {
        let enc = bytes_to_unicode();
        let s = |v: &[u8]| -> String { v.iter().map(|&b| enc[b as usize]).collect() };
        let mut tokens: Vec<String> = self.vocab.iter().map(|v| s(v)).collect();
        tokens[self.bos as usize] = BOS.to_string();
        tokens[self.eos as usize] = EOS.to_string();
        let mut types = vec![1i32; tokens.len()];
        types[self.bos as usize] = 3;
        types[self.eos as usize] = 3;
        let merges = self.merges.iter().map(|&(a, b)| format!("{} {}", s(&self.vocab[a as usize]), s(&self.vocab[b as usize]))).collect();
        (tokens, types, merges)
    }

    /// Save / load the merges as text ("a b" ids per line).
    pub fn save(&self, path: &str) -> Result<(), String> {
        let s: String = self.merges.iter().map(|(a, b)| format!("{a} {b}\n")).collect();
        std::fs::write(path, s).map_err(|e| format!("{path}: {e}"))
    }
    pub fn load(path: &str) -> Result<Bpe, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut merges = Vec::new();
        for l in s.lines() {
            let (a, b) = l.split_once(' ').ok_or("bad merges line")?;
            merges.push((a.parse().map_err(|_| "bad id")?, b.parse().map_err(|_| "bad id")?));
        }
        Ok(Self::from_merges(merges))
    }
}
