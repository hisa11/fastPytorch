//! GPU ceilings for the roofline / termination analysis:
//!   * host round trip: launch + synchronise of an empty kernel, of a 1-node CUDA
//!     graph, and the per-node cost inside a graph (device-side, events)
//!   * FP32 FMA peak (SIMT) and FP16 tensor-core peak with FP32 accumulation
//!   * read bandwidth for L2-resident and DRAM-resident working sets
//!
//!   fpt-gpu-roofline [--json results/gpu_roofline.jsonl]
use fpt::gpu::cuda::{self, CUdeviceptr, Handle, ck};
use std::ffi::{CString, c_void};
use std::io::Write;
use std::time::Instant;

const SRC: &str = r#"
typedef unsigned int u32;
struct alignas(16) v4 { u32 v[4]; };
extern "C" __global__ void empty() {}

// 8 independent FMA chains per thread
extern "C" __global__ void __launch_bounds__(256) fma_peak(float* out, int iters) {
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = threadIdx.x * 1e-3f + i;
  const float b = 0.999f, c = 1e-4f;
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], b, c);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += a[i];
  if (s == 12345.f) out[0] = s;
}

// 4 independent m16n8k16 accumulators per warp (fp16 x fp16 -> fp32)
extern "C" __global__ void __launch_bounds__(128) mma_peak(float* out, int iters) {
  float c[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
  u32 a[4] = {0x3c003c00u ^ threadIdx.x, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
  u32 b[2] = {0x3c003c00u, 0x3c003c00u ^ threadIdx.x};
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (s == 12345.f) out[0] = s;
}

// grid-stride 16-byte reads
extern "C" __global__ void __launch_bounds__(256) read_bw(const v4* p, size_t n, float* out) {
  u32 x = 0;
  for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
    const v4 v = p[i];
    x ^= v.v[0] ^ v.v[1] ^ v.v[2] ^ v.v[3];
  }
  if (x == 0x12345678u) out[0] = 1.f;
}
"#;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let json_path = args.iter().position(|a| a == "--json").and_then(|i| args.get(i + 1)).cloned();
    let gpu = cuda::gpu()?;
    gpu.bind()?;
    let cu = &gpu.cu;
    let cubin = gpu.compile(SRC, &["-std=c++17"])?;
    let mut module = std::ptr::null_mut();
    let mut stream: Handle = std::ptr::null_mut();
    let mut ev = [std::ptr::null_mut(); 2];
    unsafe {
        ck(cu, (cu.cuModuleLoadData)(&mut module, cubin.as_ptr() as *const c_void), "load")?;
        ck(cu, (cu.cuStreamCreate)(&mut stream, cuda::CU_STREAM_NON_BLOCKING), "stream")?;
        (cu.cuEventCreate)(&mut ev[0], 0);
        (cu.cuEventCreate)(&mut ev[1], 0);
    }
    let func = |name: &str| -> Result<Handle, String> {
        let n = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        unsafe { ck(cu, (cu.cuModuleGetFunction)(&mut f, module, n.as_ptr()), name)? };
        Ok(f)
    };
    let launch = |f: Handle, grid: u32, block: u32, params: &mut [*mut c_void]| unsafe {
        (cu.cuLaunchKernel)(f, grid, 1, 1, block, 1, 1, 0, stream, if params.is_empty() { std::ptr::null_mut() } else { params.as_mut_ptr() }, std::ptr::null_mut())
    };
    let sync = || unsafe { (cu.cuStreamSynchronize)(stream) };
    let dev_ms = |body: &dyn Fn()| -> f64 {
        let mut ms = 0f32;
        unsafe {
            (cu.cuEventRecord)(ev[0], stream);
            body();
            (cu.cuEventRecord)(ev[1], stream);
            (cu.cuEventSynchronize)(ev[1]);
            (cu.cuEventElapsedTime)(&mut ms, ev[0], ev[1]);
        }
        ms as f64
    };
    let mut lines = Vec::new();

    // ---- launch / sync round trips ----
    let empty = func("empty")?;
    let n = 20000;
    for _ in 0..2000 {
        launch(empty, 1, 32, &mut []);
        sync();
    }
    let mut lat = Vec::with_capacity(n);
    for _ in 0..n {
        let t = Instant::now();
        launch(empty, 1, 32, &mut []);
        sync();
        lat.push(t.elapsed().as_nanos() as f64 / 1e3);
    }
    let launch_sync_us = median(lat);
    let mut graph_wall = Vec::new();
    let mut graph_dev = Vec::new();
    for nodes in [1usize, 5, 20] {
        let (mut graph, mut exec) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            ck(cu, (cu.cuStreamBeginCapture_v2)(stream, cuda::CU_STREAM_CAPTURE_MODE_RELAXED), "capture")?;
            for _ in 0..nodes {
                launch(empty, 1, 32, &mut []);
            }
            ck(cu, (cu.cuStreamEndCapture)(stream, &mut graph), "end capture")?;
            ck(cu, (cu.cuGraphInstantiateWithFlags)(&mut exec, graph, 0), "instantiate")?;
        }
        for _ in 0..2000 {
            unsafe { (cu.cuGraphLaunch)(exec, stream) };
            sync();
        }
        let mut lat = Vec::with_capacity(n);
        for _ in 0..n {
            let t = Instant::now();
            unsafe { (cu.cuGraphLaunch)(exec, stream) };
            sync();
            lat.push(t.elapsed().as_nanos() as f64 / 1e3);
        }
        let reps = 2000;
        let d = dev_ms(&|| {
            for _ in 0..reps {
                unsafe { (cu.cuGraphLaunch)(exec, stream) };
            }
        }) * 1e3
            / reps as f64;
        graph_wall.push((nodes, median(lat)));
        graph_dev.push((nodes, d));
        unsafe {
            (cu.cuGraphExecDestroy)(exec);
            (cu.cuGraphDestroy)(graph);
        }
    }
    let per_node_us = (graph_dev[2].1 - graph_dev[1].1) / 15.0;
    lines.push(format!(
        "{{\"what\":\"latency\",\"launch_sync_us\":{launch_sync_us:.2},\"graph1_sync_us\":{:.2},\"graph5_sync_us\":{:.2},\"graph20_sync_us\":{:.2},\"graph5_device_us\":{:.2},\"graph20_device_us\":{:.2},\"per_node_device_us\":{per_node_us:.3}}}",
        graph_wall[0].1, graph_wall[1].1, graph_wall[2].1, graph_dev[1].1, graph_dev[2].1
    ));

    // ---- compute peaks ----
    let mut scratch: CUdeviceptr = 0;
    unsafe { ck(cu, (cu.cuMemAlloc_v2)(&mut scratch, 1 << 20), "alloc")? };
    let sms = gpu.sms as u32;
    let fma = func("fma_peak")?;
    let iters: i32 = 1 << 16;
    let blocks = sms * 8;
    let mut p0 = scratch;
    let mut it = iters;
    let mut params: [*mut c_void; 2] = [&mut p0 as *mut _ as *mut c_void, &mut it as *mut _ as *mut c_void];
    launch(fma, blocks, 256, &mut params);
    sync();
    let ms = (0..5).map(|_| dev_ms(&|| {
        let mut params: [*mut c_void; 2] = [&mut p0.clone() as *mut _ as *mut c_void, &mut it.clone() as *mut _ as *mut c_void];
        launch(fma, blocks, 256, &mut params);
    }));
    let best = ms.fold(f64::MAX, f64::min);
    let fp32_tflops = 2.0 * 8.0 * iters as f64 * (blocks * 256) as f64 / (best * 1e-3) / 1e12;
    let mma = func("mma_peak")?;
    let mi: i32 = 1 << 14;
    let mblocks = sms * 8;
    let best_mma = (0..5)
        .map(|_| {
            dev_ms(&|| {
                let (mut a, mut b) = (p0, mi);
                let mut params: [*mut c_void; 2] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void];
                launch(mma, mblocks, 128, &mut params);
            })
        })
        .fold(f64::MAX, f64::min);
    let tc_tflops = 2.0 * 16.0 * 8.0 * 16.0 * 4.0 * mi as f64 * (mblocks * 4) as f64 / (best_mma * 1e-3) / 1e12;
    lines.push(format!("{{\"what\":\"compute\",\"sms\":{sms},\"fp32_simt_tflops\":{fp32_tflops:.2},\"fp16_tc_fp32acc_tflops\":{tc_tflops:.2}}}"));

    // ---- read bandwidth ----
    let rbw = func("read_bw")?;
    let max_bytes = 512usize << 20;
    let mut buf: CUdeviceptr = 0;
    unsafe {
        ck(cu, (cu.cuMemAlloc_v2)(&mut buf, max_bytes), "alloc bw")?;
        ck(cu, (cu.cuMemsetD8_v2)(buf, 1, max_bytes), "memset")?;
    }
    for &mb in &[2usize, 8, 16, 24, 64, 256, 512] {
        let bytes = mb << 20;
        let nv = bytes / 16;
        let reps = (4096 / mb).clamp(4, 512);
        let run = || {
            for _ in 0..reps {
                let (mut a, mut b, mut c) = (buf, nv, scratch);
                let mut params: [*mut c_void; 3] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut c as *mut _ as *mut c_void];
                launch(rbw, sms * 16, 256, &mut params);
            }
        };
        run();
        sync();
        let best = (0..3).map(|_| dev_ms(&run)).fold(f64::MAX, f64::min);
        let gbs = (bytes * reps) as f64 / (best * 1e-3) / 1e9;
        lines.push(format!("{{\"what\":\"read_bw\",\"mib\":{mb},\"gb_s\":{gbs:.1}}}"));
    }
    unsafe {
        (cu.cuMemFree_v2)(buf);
        (cu.cuMemFree_v2)(scratch);
    }

    for l in &lines {
        println!("{l}");
    }
    if let Some(p) = json_path {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| e.to_string())?;
        for l in &lines {
            writeln!(f, "{l}").map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
