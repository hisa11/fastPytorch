//! The single pre-allocated memory arena (weights + activations + scratch).
//!
//! * 2 MiB aligned and `madvise(MADV_HUGEPAGE)`: one TLB entry per 2 MiB instead of
//!   512, so streaming weights does not thrash the dTLB.
//! * Pre-faulted at construction: the hot loop never takes a page fault.
use crate::sys;
use std::ffi::c_void;

pub const HUGE_PAGE: usize = 2 << 20;

pub struct Arena {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub fn new(bytes: usize) -> Arena {
        let len = bytes.max(1).div_ceil(HUGE_PAGE) * HUGE_PAGE;
        let map_len = len + HUGE_PAGE;
        unsafe {
            let p = sys::mmap(
                std::ptr::null_mut(),
                map_len,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_PRIVATE | sys::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert!(p != sys::MAP_FAILED, "arena mmap of {map_len} bytes failed");
            let base = p as usize;
            let aligned = base.div_ceil(HUGE_PAGE) * HUGE_PAGE;
            let head = aligned - base;
            if head > 0 {
                sys::munmap(p, head);
            }
            let tail = map_len - head - len;
            if tail > 0 {
                sys::munmap((aligned + len) as *mut c_void, tail);
            }
            sys::madvise(aligned as *mut c_void, len, sys::MADV_HUGEPAGE);
            std::ptr::write_bytes(aligned as *mut u8, 0, len); // first touch
            Arena { ptr: aligned as *mut u8, len }
        }
    }

    #[inline]
    pub fn base(&self) -> *mut u8 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        unsafe {
            sys::munmap(self.ptr as *mut c_void, self.len);
        }
    }
}
