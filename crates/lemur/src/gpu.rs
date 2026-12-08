//! The VRAM tier: the first N layers run whole on the GPU — norms, QK-norm and RoPE, attention over
//! a KV cache held in VRAM, SwiGLU, residuals — so the hidden state crosses the bus once on the way
//! in and once on the way out (or, with every layer and the head placed, only the logits come back).
//!
//! The arithmetic mirrors `qwen3.rs` operation for operation; the CPU path is its reference.

use crate::gguf::DType;
use crate::qwen3::{Config, Mat, Qwen3};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::{Arc, Mutex};

const KERNELS: &str = r#"
__device__ float h2f(unsigned int h) {
    unsigned int s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = ldexpf((float)m, -24);
    else if (e == 31) v = __int_as_float(m ? 0x7fc00000 : 0x7f800000);
    else v = ldexpf((float)(m | 0x400u), (int)e - 25);
    return s ? -v : v;
}

// Sum (or max) over the block; every thread gets the result. red holds 32 floats.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? red[threadIdx.x] : -3.0e38f;
    if (wid == 0) for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

// One warp per row. Eight lanes share each 32-element Q8_0 block, four bytes apiece, so a warp
// reads four neighbouring blocks per step and its loads coalesce.
extern "C" __global__ void q8_0_matvec(const unsigned char* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int nb = cols / 32;
    int sub = lane >> 3, j = lane & 7;
    const unsigned char* r = w + (size_t)row * nb * 34;
    float acc = 0.0f;
    for (int b = sub; b < nb; b += 4) {
        const unsigned char* blk = r + b * 34;
        float d = h2f((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
        const signed char* q = (const signed char*)(blk + 2 + 4 * j);
        const float* xs = x + b * 32 + 4 * j;
        acc += d * ((float)q[0] * xs[0] + (float)q[1] * xs[1] + (float)q[2] * xs[2] + (float)q[3] * xs[3]);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// out = x * rsqrt(mean(x^2) + eps) * w; one block.
extern "C" __global__ void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * r * w[i];
}

// Per head (one block each, hd threads): RMSNorm with w, then NeoX RoPE at pos.
extern "C" __global__ void qk_norm_rope(float* v, const float* w, int hd, int pos, float theta, float eps) {
    __shared__ float red[32];
    __shared__ float buf[256];
    float* h = v + blockIdx.x * hd;
    int i = threadIdx.x;
    float a = h[i];
    float s = block_sum(a * a, red);
    float r = 1.0f / sqrtf(s / (float)hd + eps);
    buf[i] = a * r * w[i];
    __syncthreads();
    int half = hd / 2;
    if (i < half) {
        float freq = powf(theta, -((float)(2 * i)) / (float)hd);
        float sn, cs;
        sincosf((float)pos * freq, &sn, &cs);
        float x0 = buf[i], x1 = buf[i + half];
        h[i] = x0 * cs - x1 * sn;
        h[i + half] = x0 * sn + x1 * cs;
    }
}

// One block per query head: softmax(q·K / sqrt(hd)) · V over positions 0..pos.
extern "C" __global__ void attention(float* out, const float* q, const float* kc, const float* vc,
                                     int nh, int nkv, int hd, int pos, float scale) {
    extern __shared__ float sc[];
    __shared__ float red[32];
    int h = blockIdx.x, kvh = h / (nh / nkv), kvd = nkv * hd, n = pos + 1;
    const float* qh = q + h * hd;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const float* k = kc + (size_t)t * kvd + kvh * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++) s += qh[d] * k[d];
        sc[t] = s * scale;
    }
    __syncthreads();
    float m = -3.0e38f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, sc[t]);
    m = block_max(m, red);
    float sum = 0.0f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) { float e = expf(sc[t] - m); sc[t] = e; sum += e; }
    sum = block_sum(sum, red);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < n; t++) acc += (sc[t] / sum) * vc[(size_t)t * kvd + kvh * hd + d];
        out[h * hd + d] = acc;
    }
}

extern "C" __global__ void swiglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = g[i]; g[i] = a / (1.0f + expf(-a)) * u[i]; }
}

extern "C" __global__ void add(float* x, const float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += h[i];
}
"#;

fn e(what: &'static str) -> impl Fn(cudarc::driver::DriverError) -> String {
    move |err| format!("GPU: {what}: {err}")
}

struct DevMat {
    w: CudaSlice<u8>,
    rows: i32,
    cols: i32,
}

struct DevLayer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    q: DevMat,
    k: DevMat,
    v: DevMat,
    o: DevMat,
    gate: DevMat,
    up: DevMat,
    down: DevMat,
}

struct DevHead {
    norm: CudaSlice<f32>,
    w: DevMat,
}

struct Kernels {
    matvec: CudaFunction,
    rmsnorm: CudaFunction,
    qk_norm_rope: CudaFunction,
    attention: CudaFunction,
    swiglu: CudaFunction,
    add: CudaFunction,
}

/// Activations and the KV cache, in VRAM. Reallocated by `begin` for each sequence.
struct State {
    x: CudaSlice<f32>,
    h: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    att: CudaSlice<f32>,
    g: CudaSlice<f32>,
    u: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    kc: Vec<CudaSlice<f32>>,
    vc: Vec<CudaSlice<f32>>,
    /// Positions the caches hold room for now; grown a chunk at a time, never past `cap`.
    held: usize,
    cap: usize,
}

/// The KV cache grows in chunks of this many positions — for Qwen3-0.6B, 2 MiB per layer for K
/// and the same for V, the driver's allocation granule — so VRAM tracks the context rather than
/// being reserved for the longest one up front.
const KV_CHUNK: usize = 512;

pub struct Gpu {
    stream: Arc<CudaStream>,
    f: Kernels,
    cfg: Config,
    layers: Vec<DevLayer>,
    head: Option<DevHead>,
    state: Mutex<Option<State>>,
    /// Weight bytes copied to VRAM (matrices and norms).
    pub placed_bytes: u64,
}

impl Gpu {
    /// Open device 0 and copy the first `n` layers (and the head, when `n` is every layer) to VRAM.
    pub fn place(file: &[u8], net: &Qwen3, n: usize) -> Result<Gpu, String> {
        let cfg = net.cfg.clone();
        if cfg.head_dim > 256 || cfg.head_dim % 32 != 0 {
            return Err(format!("GPU: head_dim {} is not supported (a multiple of 32, at most 256)", cfg.head_dim));
        }
        let ctx = CudaContext::new(0).map_err(e("cannot open device 0"))?;
        let stream = ctx.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(KERNELS).map_err(|err| format!("GPU: kernel compile: {err}"))?;
        let module = ctx.load_module(ptx).map_err(e("load kernels"))?;
        let k = |name: &str| module.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"));
        let f = Kernels {
            matvec: k("q8_0_matvec")?,
            rmsnorm: k("rmsnorm")?,
            qk_norm_rope: k("qk_norm_rope")?,
            attention: k("attention")?,
            swiglu: k("swiglu")?,
            add: k("add")?,
        };
        let mut placed = 0u64;
        let mut mat = |m: Mat| -> Result<DevMat, String> {
            if m.dtype != DType::Q8_0 {
                return Err(format!("GPU: only Q8_0 matrices go to VRAM yet; this one is {:?}", m.dtype));
            }
            let bytes = &file[m.offset..m.offset + m.bytes()];
            placed += bytes.len() as u64;
            Ok(DevMat { w: stream.clone_htod(bytes).map_err(e("copy weights"))?, rows: m.rows as i32, cols: m.cols as i32 })
        };
        let mut layers = Vec::with_capacity(n);
        let mut norms = Vec::new();
        for l in &net.layers[..n] {
            layers.push(DevLayer {
                q: mat(l.q)?,
                k: mat(l.k)?,
                v: mat(l.v)?,
                o: mat(l.o)?,
                gate: mat(l.gate)?,
                up: mat(l.up)?,
                down: mat(l.down)?,
                attn_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                ffn_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                q_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                k_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
            });
            norms.push([l.attn_norm, l.ffn_norm, l.q_norm, l.k_norm]);
        }
        let head_mats = (n == cfg.n_layer).then_some((net.out_norm, net.lm_head));
        let head_w = match head_mats {
            Some((_, w)) => Some(mat(w)?),
            None => None,
        };
        let f32s = |m: Mat| -> Result<CudaSlice<f32>, String> {
            let v = crate::qwen3::vec_of(file, m);
            stream.clone_htod(&v).map_err(e("copy norm"))
        };
        for (dl, [an, fnm, qn, kn]) in layers.iter_mut().zip(norms) {
            dl.attn_norm = f32s(an)?;
            dl.ffn_norm = f32s(fnm)?;
            dl.q_norm = f32s(qn)?;
            dl.k_norm = f32s(kn)?;
            placed += 4 * (an.cols + fnm.cols + qn.cols + kn.cols) as u64;
        }
        let head = match (head_mats, head_w) {
            (Some((norm, _)), Some(w)) => Some(DevHead { norm: f32s(norm)?, w }),
            _ => None,
        };
        stream.synchronize().map_err(e("sync"))?;
        Ok(Gpu { stream, f, cfg, layers, head, state: Mutex::new(None), placed_bytes: placed })
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Fresh activations and a zeroed KV cache for a sequence of up to `cap` positions.
    pub fn begin(&self, cap: usize) -> Result<(), String> {
        let c = &self.cfg;
        let kvd = c.n_kv * c.head_dim;
        let z = |n: usize| self.stream.alloc_zeros::<f32>(n.max(1)).map_err(e("alloc activations"));
        let st = State {
            x: z(c.d_model)?,
            h: z(c.d_model)?,
            q: z(c.n_head * c.head_dim)?,
            k: z(kvd)?,
            v: z(kvd)?,
            att: z(c.n_head * c.head_dim)?,
            g: z(c.d_ff)?,
            u: z(c.d_ff)?,
            logits: z(if self.head.is_some() { c.vocab } else { 1 })?,
            kc: (0..self.layers.len()).map(|_| z(KV_CHUNK.min(cap) * kvd)).collect::<Result<_, _>>()?,
            vc: (0..self.layers.len()).map(|_| z(KV_CHUNK.min(cap) * kvd)).collect::<Result<_, _>>()?,
            held: KV_CHUNK.min(cap),
            cap,
        };
        *self.state.lock().unwrap() = Some(st);
        Ok(())
    }

    fn matvec(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let wpb = 8u32;
        let cfg = LaunchConfig { grid_dim: ((m.rows as u32).div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.matvec);
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols);
        // SAFETY: w holds rows*cols/32 Q8_0 blocks; x has cols floats; y has rows floats.
        unsafe { l.launch(cfg) }.map_err(e("matvec")).map(|_| ())
    }

    fn rmsnorm(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, w: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.rmsnorm);
        l.arg(out).arg(x).arg(w).arg(&n).arg(&self.cfg.eps);
        // SAFETY: out, x and w each hold n floats.
        unsafe { l.launch(cfg) }.map_err(e("rmsnorm")).map(|_| ())
    }

    fn elementwise(&self, f: &CudaFunction, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(a).arg(b).arg(&n);
        // SAFETY: a and b each hold n floats.
        unsafe { l.launch(cfg) }.map_err(e("elementwise")).map(|_| ())
    }

    /// Run the placed layers on `x` at position `pos`. With the head placed, returns the logits;
    /// otherwise writes the hidden state back into `x` and returns None.
    pub fn forward(&self, x: &mut [f32], pos: usize) -> Result<Option<Vec<f32>>, String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let kvd = c.n_kv * c.head_dim;
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: forward before begin")?;
        if pos >= st.cap {
            return Err(format!("GPU: context full at {} tokens", st.cap));
        }
        let shared = (pos + 1) * 4;
        if shared > 48 * 1024 {
            return Err(format!("GPU: attention over {} positions exceeds this kernel's shared memory", pos + 1));
        }
        if pos >= st.held {
            let grown = (st.held + KV_CHUNK).min(st.cap);
            for cache in [&mut st.kc, &mut st.vc] {
                for c in cache.iter_mut() {
                    let mut bigger = self.stream.alloc_zeros::<f32>(grown * kvd).map_err(e("grow KV cache"))?;
                    self.stream.memcpy_dtod(&*c, &mut bigger.slice_mut(0..st.held * kvd)).map_err(e("copy KV cache"))?;
                    *c = bigger;
                }
            }
            st.held = grown;
        }
        let State { x: dx, h, q, k, v, att, g, u, logits, kc, vc, .. } = st;
        self.stream.memcpy_htod(x, dx).map_err(e("upload x"))?;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let p = pos as i32;
        for (li, l) in self.layers.iter().enumerate() {
            self.rmsnorm(h, dx, &l.attn_norm, d)?;
            self.matvec(&l.q, h, q)?;
            self.matvec(&l.k, h, k)?;
            self.matvec(&l.v, h, v)?;
            for (vec, w, heads) in [(&mut *q, &l.q_norm, nh), (&mut *k, &l.k_norm, nkv)] {
                let cfg = LaunchConfig { grid_dim: (heads as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.qk_norm_rope);
                b.arg(vec).arg(w).arg(&hd).arg(&p).arg(&c.rope_theta).arg(&c.eps);
                // SAFETY: vec holds heads*hd floats, w holds hd; hd ≤ 256 was checked at placement.
                unsafe { b.launch(cfg) }.map_err(e("qk_norm_rope"))?;
            }
            let at = pos * kvd..(pos + 1) * kvd;
            self.stream.memcpy_dtod(&*k, &mut kc[li].slice_mut(at.clone())).map_err(e("store k"))?;
            self.stream.memcpy_dtod(&*v, &mut vc[li].slice_mut(at)).map_err(e("store v"))?;
            {
                let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: shared as u32 };
                let mut b = self.stream.launch_builder(&self.f.attention);
                b.arg(&mut *att).arg(&*q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&p).arg(&scale);
                // SAFETY: the caches hold cap*kvd floats and pos < cap; shared memory is (pos+1) floats.
                unsafe { b.launch(cfg) }.map_err(e("attention"))?;
            }
            self.matvec(&l.o, att, h)?;
            self.elementwise(&self.f.add, dx, h, d)?;
            self.rmsnorm(h, dx, &l.ffn_norm, d)?;
            self.matvec(&l.gate, h, g)?;
            self.matvec(&l.up, h, u)?;
            self.elementwise(&self.f.swiglu, g, u, dff)?;
            self.matvec(&l.down, g, h)?;
            self.elementwise(&self.f.add, dx, h, d)?;
        }
        let out = match &self.head {
            Some(hd_) => {
                self.rmsnorm(h, dx, &hd_.norm, d)?;
                self.matvec(&hd_.w, h, logits)?;
                Some(self.stream.clone_dtoh(&*logits).map_err(e("download logits"))?)
            }
            None => {
                self.stream.memcpy_dtoh(&*dx, x).map_err(e("download x"))?;
                None
            }
        };
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(out)
    }
}
