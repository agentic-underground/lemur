//! The VRAM tier: weight matrices copied to the GPU once, and a Q8_0 matvec run there.
//!
//! The rest of the forward pass — norms, RoPE, attention, the KV cache — stays on the CPU for now,
//! so a GPU layer costs a small upload of `x` and a download of `y` per matrix. That is the
//! walking version of the tier; moving whole layers on-device is its "works well".

use crate::gguf::DType;
use crate::qwen3::Mat;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const KERNEL: &str = r#"
__device__ float h2f(unsigned int h) {
    unsigned int s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = ldexpf((float)m, -24);
    else if (e == 31) v = __int_as_float(m ? 0x7fc00000 : 0x7f800000);
    else v = ldexpf((float)(m | 0x400u), (int)e - 25);
    return s ? -v : v;
}

// One warp per row; each lane takes whole 32-element blocks.
extern "C" __global__ void q8_0_matvec(const unsigned char* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols / 32;
    const unsigned char* r = w + (size_t)row * nb * 34;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const unsigned char* blk = r + b * 34;
        float d = h2f((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
        const signed char* q = (const signed char*)(blk + 2);
        const float* xs = x + b * 32;
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) s += (float)q[i] * xs[i];
        acc += d * s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}
"#;

fn e(what: &'static str) -> impl Fn(cudarc::driver::DriverError) -> String {
    move |err| format!("GPU: {what}: {err}")
}

struct Buffers {
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
}

pub struct Gpu {
    stream: Arc<CudaStream>,
    matvec: CudaFunction,
    /// Weight matrices in VRAM, keyed by their offset in the file.
    weights: HashMap<usize, CudaSlice<u8>>,
    bufs: Mutex<Buffers>,
    pub placed_bytes: u64,
}

impl Gpu {
    /// Open device 0 and copy `mats` into VRAM. `max_len` sizes the x/y staging buffers.
    pub fn place(file: &[u8], mats: &[Mat], max_len: usize) -> Result<Gpu, String> {
        let ctx = CudaContext::new(0).map_err(e("cannot open device 0"))?;
        let stream = ctx.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(KERNEL).map_err(|err| format!("GPU: kernel compile: {err}"))?;
        let module = ctx.load_module(ptx).map_err(e("load kernel"))?;
        let matvec = module.load_function("q8_0_matvec").map_err(e("find kernel"))?;
        let mut weights = HashMap::new();
        let mut placed_bytes = 0u64;
        for m in mats {
            if m.dtype != DType::Q8_0 {
                return Err(format!("GPU: only Q8_0 matrices go to VRAM yet; this one is {:?}", m.dtype));
            }
            if weights.contains_key(&m.offset) {
                continue;
            }
            let bytes = &file[m.offset..m.offset + m.bytes()];
            let d = stream.clone_htod(bytes).map_err(e("copy weights to VRAM"))?;
            placed_bytes += bytes.len() as u64;
            weights.insert(m.offset, d);
        }
        let bufs = Buffers {
            x: stream.alloc_zeros::<f32>(max_len).map_err(e("alloc x"))?,
            y: stream.alloc_zeros::<f32>(max_len).map_err(e("alloc y"))?,
        };
        stream.synchronize().map_err(e("sync"))?;
        Ok(Gpu { stream, matvec, weights, bufs: Mutex::new(bufs), placed_bytes })
    }

    pub fn holds(&self, m: &Mat) -> bool {
        self.weights.contains_key(&m.offset)
    }

    /// out = W·x on the GPU. Only for a matrix this placement holds.
    pub fn matvec(&self, m: &Mat, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let w = &self.weights[&m.offset];
        let mut b = self.bufs.lock().unwrap();
        let Buffers { x: dx, y: dy } = &mut *b;
        self.stream.memcpy_htod(x, &mut dx.slice_mut(0..x.len())).map_err(e("upload x"))?;
        let (rows, cols) = (m.rows as i32, m.cols as i32);
        let warps_per_block = 8u32;
        let cfg = LaunchConfig {
            grid_dim: ((m.rows as u32).div_ceil(warps_per_block), 1, 1),
            block_dim: (32 * warps_per_block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = self.stream.launch_builder(&self.matvec);
        l.arg(w).arg(&*dx).arg(&mut *dy).arg(&rows).arg(&cols);
        // SAFETY: the kernel reads rows*cols/32 blocks of w, cols floats of x, writes rows floats of y;
        // w was copied whole, and x/y were sized to the largest dimension of the model.
        unsafe { l.launch(cfg) }.map_err(e("launch"))?;
        self.stream.memcpy_dtoh(&dy.slice(0..out.len()), out).map_err(e("download y"))?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(())
    }
}
