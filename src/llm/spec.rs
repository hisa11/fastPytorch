//! Speculative decoding with a small draft model of the same family (same tokenizer).
//!
//! One round, entirely on the device and queued without host synchronisation:
//!   draft  : [dsync] step M=2 (token before the last emitted one + the last emitted
//!            one) -> d1, then k-1 single-token steps -> d2..dk
//!   target : [tsync] one step of M = k+1 tokens [last, d1..dk] with the output head
//!            on every token, then [accept]: the longest prefix of drafts equal to the
//!            target's own greedy choices is emitted, followed by the target's token
//!            after it.
//! The target's weights are read once per round instead of once per token; the
//! emitted sequence is exactly the target's greedy output (each M-token step gives
//! bitwise the same results per token as single-token steps).
use super::engine::{GenStats, LlmEngine, LlmOptions, LmMode, MMAX, SpecLink};
use crate::gpu::cuda::{self, CUdeviceptr, ck};
use std::time::Instant;

pub struct SpecDecoder {
    pub target: LlmEngine,
    pub draft: LlmEngine,
    pub k: usize,
    buf: CUdeviceptr,
}

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub rounds: usize,
    pub accepted: usize,
    pub proposed: usize,
}

impl SpecDecoder {
    pub fn load(target: &str, draft: &str, opts: &LlmOptions, k: usize) -> Result<SpecDecoder, String> {
        if k == 0 || k + 1 > MMAX {
            return Err(format!("draft length {k} outside 1..{}", MMAX - 1));
        }
        let gpu = cuda::gpu()?;
        gpu.bind()?;
        let cu = &gpu.cu;
        let mut buf: CUdeviceptr = 0;
        ck(cu, unsafe { (cu.cuMemAlloc_v2)(&mut buf, 4096) }, "cuMemAlloc(spec)")?;
        ck(cu, unsafe { (cu.cuMemsetD8_v2)(buf, 0, 4096) }, "cuMemset(spec)")?;
        let mut to = opts.clone();
        to.spec = Some(SpecLink { addr: buf, k, draft: false });
        let target = LlmEngine::load(target, &to)?;
        let dopt = LlmOptions {
            max_ctx: opts.max_ctx,
            nlog: 0,
            lm: LmMode::Q4,
            tau: opts.tau,
            ms: opts.ms.clone(),
            spec: Some(SpecLink { addr: buf, k, draft: true }),
            pf: opts.pf,
            kv8: opts.kv8,
            kv_bits: opts.kv_bits,
            kv_rot: opts.kv_rot,
            kv_cb: opts.kv_cb,
            kv_group: opts.kv_group,
            kv_sink: opts.kv_sink,
            kv_center: false,
            kv_qscale: false,
            kv_window: opts.kv_window,
            kv_pack: opts.kv_pack,
            w_bits: [0; 4],
            w_gs: 128,
            w_uniform: false,
            w_rot: false,
            w_signs: false,
            w_file: None,
            w_plan: Vec::new(),
            w_alt: None,
            calib: 0,
            w_damp: 0.01,
            lm_bits: 0,
            slots: 1,
            interleave: 1,
            no_pfx: opts.no_pfx,
            ppl: false,
            ppl_k: 0,
            ppl_dump: false,
            pf_i8: opts.pf_i8,
        };
        let draft = LlmEngine::load(draft, &dopt)?;
        if draft.cfg.vocab != target.cfg.vocab {
            return Err(format!("vocabularies differ: target {} draft {}", target.cfg.vocab, draft.cfg.vocab));
        }
        Ok(SpecDecoder { target, draft, k, buf })
    }

    pub fn stats(&self) -> Result<SpecStats, String> {
        let v = self.target.read_i32(self.buf, 8)?;
        Ok(SpecStats { rounds: v[4] as usize, accepted: v[5] as usize, proposed: v[6] as usize })
    }

    /// Greedy generation (identical tokens to `LlmEngine::generate` on the target).
    /// `rounds_per_sync` rounds are queued between host checks.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        stop: Option<&dyn Fn(u32) -> bool>,
        deadline: Option<Instant>,
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<(Vec<u32>, GenStats), String> {
        let t = &self.target;
        let max_ctx = t.opts.max_ctx;
        let k = self.k;
        let rounds_per_sync = 4;
        // positions needed by the rounds in flight: each round may write k+1 entries
        let room = |pos: usize| pos + rounds_per_sync * (k + 1) + k + 1 <= max_ctx;
        t.begin(prompt)?;
        self.draft.begin(prompt)?;
        let ts = t.stream;
        let t0 = Instant::now();
        // the draft only needs the cache of prompt[..plen-1]: its first round re-feeds
        // the last prompt token together with the first generated one
        self.draft.queue_prompt_on(prompt.len() - 1, false, ts)?;
        t.queue_prompt_on(prompt.len(), true, ts)?;
        t.launch_on("spinit", 1, ts)?;
        t.sync()?;
        let ttft = t0.elapsed().as_secs_f64() * 1e3;
        let mut out: Vec<u32> = t.read_i32(t.outb, 1)?.into_iter().map(|x| x as u32).collect();
        on_tokens(&out);
        let t1 = Instant::now();
        let mut steps = 0;
        let mut done = max_new <= 1 || stop.is_some_and(|f| f(out[0]));
        while !done {
            let pos = prompt.len() + out.len();
            if !room(pos) {
                break;
            }
            for _ in 0..rounds_per_sync {
                self.draft.launch_on("dfirst", 1, ts)?;
                self.draft.launch_on("dnext", k - 1, ts)?;
                t.launch_on("verify", 1, ts)?;
            }
            steps += rounds_per_sync;
            t.sync()?;
            let nout = t.read_i32(t.st + 4, 1)?[0] as usize;
            let new: Vec<u32> = t.read_i32(t.outb + (out.len() * 4) as u64, nout - out.len())?.into_iter().map(|x| x as u32).collect();
            let mut take = new.len().min(max_new - out.len());
            if let Some(f) = stop
                && let Some(i) = new[..take].iter().position(|&x| f(x))
            {
                take = i + 1;
                done = true;
            }
            on_tokens(&new[..take]);
            out.extend_from_slice(&new[..take]);
            if out.len() >= max_new || deadline.is_some_and(|d| Instant::now() >= d) {
                done = true;
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        Ok((out.clone(), GenStats { prompt_tokens: prompt.len(), new_tokens: out.len(), decode_steps: steps, ttft_ms: ttft, decode_ms }))
    }
}

impl Drop for SpecDecoder {
    fn drop(&mut self) {
        let _ = self.target.sync();
        if let Ok(g) = cuda::gpu() {
            unsafe {
                (g.cu.cuMemFree_v2)(self.buf);
            }
        }
    }
}
