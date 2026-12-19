//! Persistent, core-pinned worker team.
//!
//! One `run` = one dispatch of a whole compiled plan: every thread walks the step
//! list itself and steps are separated by a sense-reversing spin barrier (the CPU
//! analogue of a persistent GPU kernel with grid-wide sync).  Workers spin on an
//! epoch counter, so dispatch latency is a cache-line transfer (~100 ns), not an
//! OS wake-up; after ~`SPIN_LIMIT` idle spins they park to stop burning the core.
use crate::sys;
use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::thread::JoinHandle;

const SPIN_LIMIT: u32 = 1 << 20;

#[repr(align(128))]
struct Padded<T>(T);

type Job = *const (dyn Fn(usize) + Sync);

struct Inner {
    n: usize,
    epoch: Padded<AtomicU64>,
    done: Padded<AtomicUsize>,
    bar_count: Padded<AtomicUsize>,
    bar_sense: Padded<AtomicBool>,
    shutdown: AtomicBool,
    sleeping: Vec<Padded<AtomicBool>>,
    job: UnsafeCell<Option<Job>>,
}
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

pub struct Pool {
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
}

/// Per-thread view handed to the job: thread id + barrier.
pub struct Team<'a> {
    inner: &'a Inner,
    pub tid: usize,
    sense: bool,
}

impl Team<'_> {
    #[inline]
    pub fn barrier(&mut self) {
        let inner = self.inner;
        if inner.n == 1 {
            return;
        }
        self.sense = !self.sense;
        if inner.bar_count.0.fetch_add(1, AcqRel) + 1 == inner.n {
            inner.bar_count.0.store(0, Relaxed);
            inner.bar_sense.0.store(self.sense, Release);
        } else {
            while inner.bar_sense.0.load(Acquire) != self.sense {
                spin_loop();
            }
        }
    }
}

impl Pool {
    /// `cpus`: logical CPU per thread (thread 0 = caller).  Empty = no pinning.
    pub fn new(n: usize, cpus: &[usize]) -> Pool {
        let n = n.max(1);
        let inner = Arc::new(Inner {
            n,
            epoch: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            bar_count: Padded(AtomicUsize::new(0)),
            bar_sense: Padded(AtomicBool::new(false)),
            shutdown: AtomicBool::new(false),
            sleeping: (0..n).map(|_| Padded(AtomicBool::new(false))).collect(),
            job: UnsafeCell::new(None),
        });
        let mut handles = Vec::new();
        for tid in 1..n {
            let inner = inner.clone();
            let cpu = cpus.get(tid).copied();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("fpt-{tid}"))
                    .spawn(move || {
                        if let Some(c) = cpu {
                            sys::pin_to_cpu(c);
                        }
                        worker(&inner, tid)
                    })
                    .expect("spawn worker"),
            );
        }
        if let Some(&c) = cpus.first() {
            sys::pin_to_cpu(c);
        }
        Pool { inner, handles }
    }

    pub fn threads(&self) -> usize {
        self.inner.n
    }

    /// Run `f(team)` on every thread (caller = tid 0) and wait for all of them.
    pub fn run(&self, f: &(dyn Fn(&mut Team) + Sync)) {
        let inner = &*self.inner;
        let sense = inner.bar_sense.0.load(Acquire);
        let call = move |tid: usize| {
            let mut team = Team { inner, tid, sense };
            f(&mut team);
        };
        if inner.n == 1 {
            call(0);
            return;
        }
        let job: &(dyn Fn(usize) + Sync) = &call;
        // SAFETY: the job pointer is only dereferenced between the epoch bump below
        // and the `done` count reaching n-1, i.e. while `call` is alive.
        unsafe {
            *inner.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job));
        }
        inner.done.0.store(0, Relaxed);
        inner.epoch.0.fetch_add(1, SeqCst);
        for (w, h) in self.handles.iter().enumerate() {
            if inner.sleeping[w + 1].0.load(SeqCst) {
                h.thread().unpark();
            }
        }
        call(0);
        while inner.done.0.load(Acquire) != inner.n - 1 {
            spin_loop();
        }
    }
}

fn worker(inner: &Inner, tid: usize) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            let e = inner.epoch.0.load(Acquire);
            if e != seen {
                seen = e;
                break;
            }
            if inner.shutdown.load(Relaxed) {
                return;
            }
            spins += 1;
            if spins < SPIN_LIMIT {
                spin_loop();
            } else {
                inner.sleeping[tid].0.store(true, SeqCst);
                if inner.epoch.0.load(SeqCst) == seen && !inner.shutdown.load(SeqCst) {
                    std::thread::park();
                }
                inner.sleeping[tid].0.store(false, Relaxed);
                spins = 0;
            }
        }
        if inner.shutdown.load(Acquire) {
            return;
        }
        let job = unsafe { (*inner.job.get()).expect("job") };
        unsafe { (*job)(tid) };
        inner.done.0.fetch_add(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, SeqCst);
        self.inner.epoch.0.fetch_add(1, SeqCst);
        for h in &self.handles {
            h.thread().unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
