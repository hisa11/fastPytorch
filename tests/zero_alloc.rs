//! The compiled plan must execute with zero heap allocations (all memory is in the
//! pre-planned arena).  Counting global allocator around `run()`.
use fpt::exec::{Engine, Options};
use fpt::{builder, configs, rng::Rng};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static GA: Counting = Counting;

#[test]
fn run_performs_no_heap_allocation() {
    for name in ["mlp_tiny", "blk_small"] {
        for threads in [1, 4] {
            let g = builder::build(&configs::get(name).unwrap(), 3);
            let mut e = Engine::compile(&g, &Options { threads, pin: false, ..Default::default() });
            let x = Rng::new(1).vec(g.numel(g.inputs[0]), 1.0);
            e.input_mut(0).copy_from_slice(&x);
            e.run(); // first run (workers already spawned in compile)
            let before = ALLOCS.load(SeqCst);
            for _ in 0..5 {
                e.run();
            }
            let n = ALLOCS.load(SeqCst) - before;
            assert_eq!(n, 0, "{name} threads={threads}: {n} allocations in run()");
        }
    }
}
