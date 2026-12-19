//! Raw CUDA driver API + NVRTC bindings, resolved at runtime with dlopen (no CUDA
//! toolkit, no crates).  Only the entry points the engine needs.
#![allow(non_snake_case, non_camel_case_types)]
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type Handle = *mut c_void;

// enum values used (cuda.h)
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
pub const CU_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

/// CUaccessPolicyWindow inside the 64-byte CUlaunchAttributeValue union.
#[repr(C, align(8))]
pub struct AttrValue {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
    pub _pad: [u8; 36],
}

macro_rules! api {
    ($st:ident { $($name:ident : fn($($arg:ty),*) -> $ret:ty;)* }) => {
        pub struct $st { $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        impl $st {
            unsafe fn load(h: *mut c_void) -> Result<$st, String> {
                unsafe {
                    Ok($st { $($name: {
                        let n = CString::new(stringify!($name)).unwrap();
                        let p = dlsym(h, n.as_ptr());
                        if p.is_null() { return Err(format!("missing symbol {}", stringify!($name))); }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                    },)* })
                }
            }
        }
    };
}

api!(Cuda {
    cuInit: fn(c_uint) -> CUresult;
    cuDeviceGet: fn(*mut CUdevice, c_int) -> CUresult;
    cuDeviceGetAttribute: fn(*mut c_int, c_int, CUdevice) -> CUresult;
    cuDevicePrimaryCtxRetain: fn(*mut Handle, CUdevice) -> CUresult;
    cuCtxSetCurrent: fn(Handle) -> CUresult;
    cuCtxSetLimit: fn(c_int, usize) -> CUresult;
    cuModuleLoadData: fn(*mut Handle, *const c_void) -> CUresult;
    cuModuleGetFunction: fn(*mut Handle, Handle, *const c_char) -> CUresult;
    cuFuncGetAttribute: fn(*mut c_int, c_int, Handle) -> CUresult;
    cuFuncSetAttribute: fn(Handle, c_int, c_int) -> CUresult;
    cuOccupancyMaxActiveBlocksPerMultiprocessor: fn(*mut c_int, Handle, c_int, usize) -> CUresult;
    cuMemAlloc_v2: fn(*mut CUdeviceptr, usize) -> CUresult;
    cuMemFree_v2: fn(CUdeviceptr) -> CUresult;
    cuMemAllocHost_v2: fn(*mut *mut c_void, usize) -> CUresult;
    cuMemFreeHost: fn(*mut c_void) -> CUresult;
    cuMemcpyHtoD_v2: fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    cuMemcpyHtoDAsync_v2: fn(CUdeviceptr, *const c_void, usize, Handle) -> CUresult;
    cuCtxSynchronize: fn() -> CUresult;
    cuMemcpyDtoH_v2: fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
    cuMemsetD8_v2: fn(CUdeviceptr, u8, usize) -> CUresult;
    cuStreamCreate: fn(*mut Handle, c_uint) -> CUresult;
    cuStreamSynchronize: fn(Handle) -> CUresult;
    cuStreamBeginCapture_v2: fn(Handle, c_int) -> CUresult;
    cuStreamEndCapture: fn(Handle, *mut Handle) -> CUresult;
    cuGraphInstantiateWithFlags: fn(*mut Handle, Handle, u64) -> CUresult;
    cuGraphLaunch: fn(Handle, Handle) -> CUresult;
    cuGraphGetNodes: fn(Handle, *mut Handle, *mut usize) -> CUresult;
    cuGraphNodeGetType: fn(Handle, *mut c_int) -> CUresult;
    cuGraphKernelNodeSetAttribute: fn(Handle, c_int, *const AttrValue) -> CUresult;
    cuGraphDestroy: fn(Handle) -> CUresult;
    cuGraphExecDestroy: fn(Handle) -> CUresult;
    cuLaunchKernel: fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> CUresult;
    cuEventCreate: fn(*mut Handle, c_uint) -> CUresult;
    cuEventRecord: fn(Handle, Handle) -> CUresult;
    cuEventSynchronize: fn(Handle) -> CUresult;
    cuEventElapsedTime: fn(*mut f32, Handle, Handle) -> CUresult;
    cuEventDestroy_v2: fn(Handle) -> CUresult;
    cuGetErrorString: fn(CUresult, *mut *const c_char) -> CUresult;
});

api!(Nvrtc {
    nvrtcVersion: fn(*mut c_int, *mut c_int) -> c_int;
    nvrtcCreateProgram: fn(*mut Handle, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
    nvrtcCompileProgram: fn(Handle, c_int, *const *const c_char) -> c_int;
    nvrtcGetProgramLogSize: fn(Handle, *mut usize) -> c_int;
    nvrtcGetProgramLog: fn(Handle, *mut c_char) -> c_int;
    nvrtcGetCUBINSize: fn(Handle, *mut usize) -> c_int;
    nvrtcGetCUBIN: fn(Handle, *mut c_char) -> c_int;
    nvrtcDestroyProgram: fn(*mut Handle) -> c_int;
});

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}
unsafe impl Send for Nvrtc {}
unsafe impl Sync for Nvrtc {}

fn open_first(cands: &[String]) -> Result<*mut c_void, String> {
    for c in cands {
        let s = CString::new(c.as_str()).unwrap();
        let h = unsafe { dlopen(s.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err(format!("could not dlopen any of {cands:?}"))
}

pub struct Gpu {
    pub cu: Cuda,
    pub rtc: Nvrtc,
    pub dev: CUdevice,
    pub ctx: Handle,
    pub sms: i32,
    pub l2_bytes: i32,
    pub max_persist_l2: i32,
    pub max_window: i32,
    pub cc: (i32, i32),
}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

/// The process-wide GPU (device 0, primary context).
pub fn gpu() -> Result<&'static Gpu, String> {
    GPU.get_or_init(init).as_ref().map_err(|e| e.clone())
}

fn init() -> Result<Gpu, String> {
    let hc = open_first(&["libcuda.so.1".into(), "libcuda.so".into()])?;
    let cu = unsafe { Cuda::load(hc)? };
    let mut cands: Vec<String> = std::env::var("FPT_NVRTC").into_iter().collect();
    cands.extend(["libnvrtc.so.13".into(), "libnvrtc.so.12".into(), "libnvrtc.so".into()]);
    let venv = concat!(env!("CARGO_MANIFEST_DIR"), "/.venv/lib");
    if let Ok(rd) = std::fs::read_dir(venv) {
        for e in rd.flatten() {
            for cu_ver in ["cu13", "cu12"] {
                cands.push(format!("{}/site-packages/nvidia/{cu_ver}/lib/libnvrtc.so.{}", e.path().display(), &cu_ver[2..]));
            }
            cands.push(format!("{}/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12", e.path().display()));
        }
    }
    let rtc = unsafe { Nvrtc::load(open_first(&cands)?)? };
    unsafe {
        ck(&cu, (cu.cuInit)(0), "cuInit")?;
        let mut dev = 0;
        ck(&cu, (cu.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
        let mut ctx = std::ptr::null_mut();
        ck(&cu, (cu.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        ck(&cu, (cu.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
        let attr = |a| {
            let mut v = 0;
            (cu.cuDeviceGetAttribute)(&mut v, a, dev);
            v
        };
        Ok(Gpu {
            sms: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
            l2_bytes: attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
            max_persist_l2: attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE),
            max_window: attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE),
            cc: (attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR), attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)),
            cu,
            rtc,
            dev,
            ctx,
        })
    }
}

pub fn ck(cu: &Cuda, r: CUresult, what: &str) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    unsafe { (cu.cuGetErrorString)(r, &mut s) };
    let msg = if s.is_null() { "?".into() } else { unsafe { CStr::from_ptr(s).to_string_lossy().into_owned() } };
    Err(format!("{what} failed: CUDA error {r} ({msg})"))
}

impl Gpu {
    /// Make the primary context current on the calling thread.
    pub fn bind(&self) -> Result<(), String> {
        ck(&self.cu, unsafe { (self.cu.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }

    /// Compile CUDA C++ source to a cubin for this device with NVRTC.
    pub fn compile(&self, src: &str, opts: &[&str]) -> Result<Vec<u8>, String> {
        let r = &self.rtc;
        unsafe {
            let csrc = CString::new(src).unwrap();
            let name = CString::new("fpt.cu").unwrap();
            let mut prog = std::ptr::null_mut();
            if (r.nvrtcCreateProgram)(&mut prog, csrc.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
                return Err("nvrtcCreateProgram failed".into());
            }
            let arch = format!("-arch=sm_{}{}", self.cc.0, self.cc.1);
            let mut all: Vec<CString> = vec![CString::new(arch).unwrap()];
            all.extend(opts.iter().map(|o| CString::new(*o).unwrap()));
            let ptrs: Vec<*const c_char> = all.iter().map(|c| c.as_ptr()).collect();
            let res = (r.nvrtcCompileProgram)(prog, ptrs.len() as c_int, ptrs.as_ptr());
            let mut n = 0;
            (r.nvrtcGetProgramLogSize)(prog, &mut n);
            let mut log = vec![0u8; n.max(1)];
            (r.nvrtcGetProgramLog)(prog, log.as_mut_ptr() as *mut c_char);
            if res != 0 {
                (r.nvrtcDestroyProgram)(&mut prog);
                return Err(format!("NVRTC compile error:\n{}", String::from_utf8_lossy(&log)));
            }
            if std::env::var_os("FPT_NVRTC_LOG").is_some() {
                eprintln!("{}", String::from_utf8_lossy(&log));
            }
            let mut sz = 0;
            (r.nvrtcGetCUBINSize)(prog, &mut sz);
            let mut cubin = vec![0u8; sz];
            (r.nvrtcGetCUBIN)(prog, cubin.as_mut_ptr() as *mut c_char);
            (r.nvrtcDestroyProgram)(&mut prog);
            Ok(cubin)
        }
    }
}
