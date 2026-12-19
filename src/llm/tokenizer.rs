//! Llama 3 tokenizer (byte-level BPE, GGUF `tokenizer.ggml.model = gpt2`,
//! pre-tokenizer `llama-bpe`) built from the vocabulary and merges stored in the GGUF.
//!
//! The pre-tokenizer regex of Llama 3
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! is implemented by hand (no regex crate).  \p{L} is approximated by
//! `char::is_alphabetic` and \p{N} by `char::is_numeric`; they differ only on rare
//! code points (e.g. letter-like numerals, some combining marks).
use super::gguf::Gguf;
use std::collections::HashMap;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_type: Vec<i32>,
    ids: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub bos: u32,
    pub eos: u32,
    pub eot: Option<u32>,
}

/// GPT-2 byte <-> printable unicode mapping.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
fn is_n(c: char) -> bool {
    c.is_numeric()
}
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Split text into pre-tokens following the Llama 3 regex (see module docs).
pub fn pre_tokenize(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match_at(&cs, i);
        out.push(cs[i..end].iter().collect());
        i = end;
    }
    out
}

fn match_at(cs: &[char], i: usize) -> usize {
    let n = cs.len();
    let c = cs[i];
    // 1. contractions (case-insensitive)
    if c == '\'' && i + 1 < n {
        let lower = |k: usize| if i + k < n { cs[i + k].to_ascii_lowercase() } else { '\0' };
        match lower(1) {
            's' | 't' | 'm' | 'd' => return i + 2,
            'r' if lower(2) == 'e' => return i + 3,
            'v' if lower(2) == 'e' => return i + 3,
            'l' if lower(2) == 'l' => return i + 3,
            _ => {}
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
        let mut j = i;
        if !is_crlf(c) && !is_l(c) && !is_n(c) && i + 1 < n && is_l(cs[i + 1]) {
            j = i + 1;
        }
        if is_l(cs[j]) {
            let mut k = j;
            while k < n && is_l(cs[k]) {
                k += 1;
            }
            return k;
        }
    }
    // 3. \p{N}{1,3}
    if is_n(c) {
        let mut k = i;
        while k < n && k < i + 3 && is_n(cs[k]) {
            k += 1;
        }
        return k;
    }
    // 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    {
        let other = |ch: char| !ch.is_whitespace() && !is_l(ch) && !is_n(ch);
        let mut j = i;
        if c == ' ' && i + 1 < n && other(cs[i + 1]) {
            j = i + 1;
        }
        if other(cs[j]) {
            let mut k = j;
            while k < n && other(cs[k]) {
                k += 1;
            }
            while k < n && is_crlf(cs[k]) {
                k += 1;
            }
            return k;
        }
    }
    // whitespace alternatives
    let mut ws_end = i;
    while ws_end < n && cs[ws_end].is_whitespace() {
        ws_end += 1;
    }
    debug_assert!(ws_end > i);
    // 5. \s*[\r\n]+  : the longest prefix of the run ending in a CR/LF
    if let Some(last) = (i..ws_end).rev().find(|&k| is_crlf(cs[k])) {
        return last + 1;
    }
    // 6. \s+(?!\S)
    if ws_end == n {
        return ws_end;
    }
    if ws_end - i >= 2 {
        return ws_end - 1;
    }
    // 7. \s+
    ws_end
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(format!("tokenizer model {model} not supported (need gpt2 byte-level BPE)"));
        }
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .ok_or("missing tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let token_type: Vec<i32> = match g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr()) {
            Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(1) as i32).collect(),
            None => vec![1; tokens.len()],
        };
        let mut merges = HashMap::new();
        if let Some(a) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (r, m) in a.iter().enumerate() {
                if let Some(s) = m.as_str()
                    && let Some((x, y)) = s.split_once(' ')
                {
                    merges.insert((x.to_string(), y.to_string()), r as u32);
                }
            }
        }
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect::<HashMap<_, _>>();
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let bos = g.u64("tokenizer.ggml.bos_token_id").unwrap_or(128000) as u32;
        let eos = g.u64("tokenizer.ggml.eos_token_id").unwrap_or(128009) as u32;
        let eot = ids.get("<|eot_id|>").copied();
        Ok(Tokenizer { tokens, token_type, ids, merges, byte_enc, byte_dec, bos, eos, eot })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn id(&self, tok: &str) -> Option<u32> {
        self.ids.get(tok).copied()
    }
    pub fn is_stop(&self, t: u32) -> bool {
        t == self.eos || Some(t) == self.eot || self.tokens.get(t as usize).map(|s| s == "<|end_of_text|>").unwrap_or(false)
    }

    /// Encode plain text (special tokens are not parsed).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in pre_tokenize(text) {
            let mapped: String = word.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if let Some(&id) = self.ids.get(&mapped) {
                out.push(id); // Llama 3: ignore_merges for whole-word vocabulary hits
                continue;
            }
            let mut sym: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
            loop {
                let mut best: Option<(u32, usize)> = None;
                for k in 0..sym.len().saturating_sub(1) {
                    if let Some(&r) = self.merges.get(&(sym[k].clone(), sym[k + 1].clone()))
                        && best.is_none_or(|(br, _)| r < br)
                    {
                        best = Some((r, k));
                    }
                }
                let Some((_, k)) = best else { break };
                let merged = format!("{}{}", sym[k], sym[k + 1]);
                sym[k] = merged;
                sym.remove(k + 1);
            }
            for s in sym {
                match self.ids.get(&s) {
                    Some(&id) => out.push(id),
                    None => {
                        // unreachable with a complete byte-level vocabulary; fall back to bytes
                        for ch in s.chars() {
                            if let Some(&id) = self.ids.get(&ch.to_string()) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Llama 3 instruct chat prompt (one system + one user turn), ready for generation.
    pub fn chat_prompt(&self, system: Option<&str>, user: &str) -> Vec<u32> {
        let sp = |name: &str| self.id(name).unwrap_or(self.bos);
        let mut v = vec![self.bos];
        let turn = |v: &mut Vec<u32>, role: &str, content: &str| {
            v.push(sp("<|start_header_id|>"));
            v.extend(self.encode(role));
            v.push(sp("<|end_header_id|>"));
            v.extend(self.encode(&format!("\n\n{content}")));
            v.push(sp("<|eot_id|>"));
        };
        if let Some(s) = system {
            turn(&mut v, "system", s);
        }
        turn(&mut v, "user", user);
        v.push(sp("<|start_header_id|>"));
        v.extend(self.encode("assistant"));
        v.push(sp("<|end_header_id|>"));
        v.extend(self.encode("\n\n"));
        v
    }

    /// Bytes of one token (special/control tokens render as their name).
    pub fn token_bytes(&self, t: u32) -> Vec<u8> {
        let Some(s) = self.tokens.get(t as usize) else { return Vec::new() };
        if self.token_type.get(t as usize).copied().unwrap_or(1) == 3 {
            return s.as_bytes().to_vec();
        }
        s.chars().map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?')).collect()
    }

    pub fn decode(&self, ts: &[u32]) -> String {
        let b: Vec<u8> = ts.iter().flat_map(|&t| self.token_bytes(t)).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}
