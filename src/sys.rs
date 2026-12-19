//! Minimal raw libc FFI (no `libc` crate): virtual memory and CPU affinity.
use std::ffi::c_void;

unsafe extern "C" {
    pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    pub fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}

pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const MAP_PRIVATE: i32 = 0x02;
pub const MAP_ANONYMOUS: i32 = 0x20;
pub const MADV_HUGEPAGE: i32 = 14;
pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

/// Pin the calling thread to one logical CPU.
pub fn pin_to_cpu(cpu: usize) -> bool {
    let mut set = [0u64; 16]; // cpu_set_t = 1024 bits
    if cpu >= 1024 {
        return false;
    }
    set[cpu / 64] |= 1u64 << (cpu % 64);
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
}

/// One logical CPU per physical core (lowest id of every SMT sibling set), sorted.
pub fn physical_cores() -> Vec<usize> {
    let mut cores = Vec::new();
    for cpu in 0..1024 {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let Ok(s) = std::fs::read_to_string(&p) else { break };
        let first: usize = s
            .trim()
            .split([',', '-'])
            .next()
            .and_then(|x| x.parse().ok())
            .unwrap_or(cpu);
        if first == cpu {
            cores.push(cpu);
        }
    }
    if cores.is_empty() {
        cores = (0..std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)).collect();
    }
    cores
}
