//! Empirical CPU roofline ceilings: FP32 FMA peak (1 core / all cores) and read
//! bandwidth vs. working-set size (L1 / L2 / L3 / DRAM plateaus).
//!   fpt-roofline [--threads N]
use fpt::cpu::pool::{Pool, Team};
use fpt::sys;
use std::arch::x86_64::*;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// 16 independent FMA chains (> latency 4 x throughput 1/cycle) -> FMA-port bound.
#[inline(never)]
fn fma_loop(iters: u64) -> f32 {
    unsafe {
        let mut acc = [_mm512_set1_ps(1.0); 16];
        let a = _mm512_set1_ps(0.999_999);
        let b = _mm512_set1_ps(1e-7);
        for _ in 0..iters {
            for r in acc.iter_mut() {
                *r = _mm512_fmadd_ps(*r, a, b);
            }
        }
        let mut s = _mm512_setzero_ps();
        for r in acc {
            s = _mm512_add_ps(s, r);
        }
        _mm512_reduce_add_ps(s)
    }
}

#[inline(never)]
fn read_sum(buf: &[f32], reps: usize) -> f32 {
    unsafe {
        let mut acc = [_mm512_setzero_ps(); 8];
        for _ in 0..reps {
            let mut p = buf.as_ptr();
            let end = p.add(buf.len());
            while p < end {
                for (j, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_add_ps(*a, _mm512_load_ps(p.add(j * 16)));
                }
                p = p.add(128);
            }
        }
        let mut s = _mm512_setzero_ps();
        for a in acc {
            s = _mm512_add_ps(s, a);
        }
        _mm512_reduce_add_ps(s)
    }
}

fn aligned(n: usize) -> Vec<f32> {
    // Vec<f32> from the system allocator is 16 B aligned at least; over-allocate and
    // slice at a 64 B boundary by using a u8 arena instead.
    let mut v = vec![1.0f32; n + 16];
    let off = v.as_ptr().align_offset(64);
    v.drain(..off);
    v.truncate(n);
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cores = sys::physical_cores();
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(cores.len());
    let pool = Pool::new(threads, &cores);

    // ---- compute peak ----
    let iters = 50_000_000u64;
    let flop_per_iter = 16.0 * 16.0 * 2.0;
    black_box(fma_loop(iters / 10));
    let t = Instant::now();
    black_box(fma_loop(iters));
    let one = flop_per_iter * iters as f64 / t.elapsed().as_secs_f64() / 1e9;
    let t = Instant::now();
    pool.run(&|_team: &mut Team| {
        black_box(fma_loop(iters));
    });
    let all = flop_per_iter * iters as f64 * threads as f64 / t.elapsed().as_secs_f64() / 1e9;
    println!("{{\"what\":\"fp32_fma_peak\",\"gflops_1core\":{one:.1},\"gflops_all\":{all:.1},\"threads\":{threads}}}");

    // ---- bandwidth sweep (per core, then all cores each on a private buffer) ----
    for kib in [16usize, 32, 128, 512, 768, 2048, 8192, 16384, 65536, 262144] {
        let n = kib * 1024 / 4;
        let buf = aligned(n);
        let reps = (2_000_000_000 / (kib * 1024)).max(2);
        black_box(read_sum(&buf, 1));
        let t = Instant::now();
        black_box(read_sum(&buf, reps));
        let bw1 = (kib * 1024 * reps) as f64 / t.elapsed().as_secs_f64() / 1e9;
        let bufs: Vec<Vec<f32>> = (0..threads).map(|_| aligned(n)).collect();
        let ns = AtomicU64::new(0);
        pool.run(&|team: &mut Team| {
            black_box(read_sum(&bufs[team.tid], 1));
            team.barrier();
            let t = Instant::now();
            black_box(read_sum(&bufs[team.tid], reps));
            ns.fetch_max(t.elapsed().as_nanos() as u64, Relaxed);
        });
        let bwa = (kib * 1024 * reps * threads) as f64 / (ns.load(Relaxed) as f64 * 1e-9) / 1e9;
        println!("{{\"what\":\"read_bw\",\"kib_per_core\":{kib},\"gbs_1core\":{bw1:.1},\"gbs_all\":{bwa:.1}}}");
    }
}
