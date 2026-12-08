//! The VRAM tier: the first N layers run on the GPU — norms, QK-norm and RoPE, attention over
//! a KV cache held in VRAM, SwiGLU, residuals — so the hidden state crosses the bus once on the way
//! in and once on the way out (or, with every layer and the head placed, only the logits come back).
//!
//! A mixture-of-experts layer splits: attention, norms and the router run here, and its experts —
//! too many for the card — run on the CPU from RAM. Given an expert budget, the card holds the
//! experts tokens choose most: the ones counted hottest by earlier runs are loaded up front, the
//! rest of the budget fills on first use, and once it is full a newcomer chosen SWAP_MARGIN more
//! times than the coldest resident takes its place. The CPU's share overlaps the GPU's.
//!
//! The arithmetic mirrors `qwen3.rs` operation for operation; the CPU path is its reference.

use crate::gguf::DType;
use crate::qwen3::{Config, Mat, Qwen3};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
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

// One warp per row of an F32 matrix.
extern "C" __global__ void f32_matvec(const float* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* r = w + (size_t)row * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc += r[i] * x[i];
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

// Split-K attention. attn_partial: one block per (KV head, run of ATT_SPLIT positions) serves every
// query head sharing that KV head, so each K and V row is read once per token. A warp takes whole
// positions and its lanes neighbouring dimensions, so every read of the cache coalesces. It writes,
// per (query head, split): the run's max score m, its sum of exp l, and its unnormalised V sum.
// attn_combine rescales the runs to one softmax.
#define ATT_SPLIT 64
extern "C" __global__ void attn_partial(float* part, const float* q, const float* kc, const float* vc,
                                        int nh, int nkv, int hd, int pos, float scale, int S) {
    __shared__ float qs[8 * 256];
    __shared__ float sc[8][ATT_SPLIT];
    __shared__ float ml[8][2];
    int kvh = blockIdx.x, s = blockIdx.y, G = nh / nkv, kvd = nkv * hd, n = pos + 1;
    int t0 = s * ATT_SPLIT, L = min(n, t0 + ATT_SPLIT) - t0;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) qs[i] = q[kvh * G * hd + i];
    __syncthreads();
    for (int t = w; t < L; t += nw) {
        const float* k = kc + (size_t)(t0 + t) * kvd + kvh * hd;
        float kr[8];
        for (int i = 0; i < 8; i++) kr[i] = (lane + 32 * i < hd) ? k[lane + 32 * i] : 0.0f;
        for (int j = 0; j < G; j++) {
            float a = 0.0f;
            for (int i = 0; lane + 32 * i < hd; i++) a += qs[j * hd + lane + 32 * i] * kr[i];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
            if (lane == 0) sc[j][t] = a * scale;
        }
    }
    __syncthreads();
    if (threadIdx.x < G) {
        int j = threadIdx.x;
        float m = -3.0e38f, l = 0.0f;
        for (int t = 0; t < L; t++) m = fmaxf(m, sc[j][t]);
        for (int t = 0; t < L; t++) { float e = expf(sc[j][t] - m); sc[j][t] = e; l += e; }
        ml[j][0] = m;
        ml[j][1] = l;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < G * hd; o += blockDim.x) {
        int j = o / hd, d = o % hd;
        float a = 0.0f;
        for (int t = 0; t < L; t++) a += sc[j][t] * vc[(size_t)(t0 + t) * kvd + kvh * hd + d];
        float* p = part + ((size_t)(kvh * G + j) * S + s) * (hd + 2);
        p[2 + d] = a;
        if (d == 0) { p[0] = ml[j][0]; p[1] = ml[j][1]; }
    }
}

// One block per query head, hd threads: the runs' partial softmaxes rescaled to their common max.
extern "C" __global__ void attn_combine(float* out, const float* part, int hd, int S) {
    int h = blockIdx.x, d = threadIdx.x;
    const float* p = part + (size_t)h * S * (hd + 2);
    float M = -3.0e38f;
    for (int s = 0; s < S; s++) M = fmaxf(M, p[s * (hd + 2)]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < S; s++) {
        const float* ps = p + s * (hd + 2);
        float c = expf(ps[0] - M);
        num += c * ps[2 + d];
        den += c * ps[1];
    }
    out[h * hd + d] = num / den;
}

extern "C" __global__ void swiglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = g[i]; g[i] = a / (1.0f + expf(-a)) * u[i]; }
}

extern "C" __global__ void add(float* x, const float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += h[i];
}

extern "C" __global__ void axpy(float* y, const float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
"#;

fn dev_mat(stream: &Arc<CudaStream>, file: &[u8], m: Mat) -> Result<DevMat, String> {
    if m.dtype != DType::Q8_0 && m.dtype != DType::F32 {
        return Err(format!("GPU: only Q8_0 and F32 matrices go to VRAM yet; this one is {:?}", m.dtype));
    }
    let w = stream.clone_htod(&file[m.offset..m.offset + m.bytes()]).map_err(e("copy weights"))?;
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: m.dtype == DType::F32 })
}

fn e(what: &'static str) -> impl Fn(cudarc::driver::DriverError) -> String {
    move |err| format!("GPU: {what}: {err}")
}

struct DevMat {
    w: CudaSlice<u8>,
    rows: i32,
    cols: i32,
    /// F32 rows; otherwise Q8_0 blocks.
    f32: bool,
}

enum DevFfn {
    Dense { gate: DevMat, up: DevMat, down: DevMat },
    /// The router only: the experts stay in RAM and run on the CPU.
    Moe { router: DevMat },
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
    ffn: DevFfn,
}

struct DevHead {
    norm: CudaSlice<f32>,
    w: DevMat,
}

struct Kernels {
    matvec: CudaFunction,
    f32_matvec: CudaFunction,
    rmsnorm: CudaFunction,
    qk_norm_rope: CudaFunction,
    attn_partial: CudaFunction,
    attn_combine: CudaFunction,
    swiglu: CudaFunction,
    add: CudaFunction,
    axpy: CudaFunction,
}

/// Experts held in VRAM, keyed by (layer, expert), within `budget` bytes; and how many times each
/// expert of each placed layer has been chosen, at `layer * experts + expert`.
#[derive(Default)]
struct ExpertCache {
    budget: u64,
    held: u64,
    mats: HashMap<(usize, usize), ([DevMat; 3], u64)>,
    uses: Vec<u32>,
    per_layer: usize,
}

/// A newcomer replaces the coldest resident only once it has been chosen this many more times, so
/// two experts of equal heat do not trade places on every token.
const SWAP_MARGIN: u32 = 2;

impl ExpertCache {
    fn admit(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<bool, String> {
        let mats = m.expert(ex);
        let bytes: u64 = mats.iter().map(|x| x.bytes() as u64).sum();
        if self.held + bytes > self.budget {
            return Ok(false);
        }
        let [a, b, c] = mats.map(|x| dev_mat(stream, file, x));
        self.mats.insert((li, ex), ([a?, b?, c?], bytes));
        self.held += bytes;
        Ok(true)
    }

    /// Count a choice of expert `ex` of layer `li`, and bring it to VRAM if it has earned a place.
    fn chosen(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<(), String> {
        let i = li * self.per_layer + ex;
        self.uses[i] += 1;
        if self.budget == 0 || self.mats.contains_key(&(li, ex)) || self.admit(stream, file, li, ex, m)? {
            return Ok(());
        }
        let coldest = self.mats.keys().copied().min_by_key(|&(l, x)| self.uses[l * self.per_layer + x]);
        if let Some((l, x)) = coldest {
            if self.uses[i] >= self.uses[l * self.per_layer + x] + SWAP_MARGIN {
                let (_, bytes) = self.mats.remove(&(l, x)).expect("a resident");
                self.held -= bytes;
                self.admit(stream, file, li, ex, m)?;
            }
        }
        Ok(())
    }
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
    /// The router's score for every expert, for a MoE layer.
    scores: CudaSlice<f32>,
    /// One VRAM expert's output, and the VRAM experts' weighted sum.
    ey: CudaSlice<f32>,
    moe: CudaSlice<f32>,
    /// Split-K partials: per query head and run of ATT_SPLIT positions, (max, sum, hd floats).
    part: CudaSlice<f32>,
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

/// Positions per attention run; must match `ATT_SPLIT` in the kernel source.
const ATT_SPLIT: usize = 64;

pub struct Gpu {
    stream: Arc<CudaStream>,
    f: Kernels,
    cfg: Config,
    layers: Vec<DevLayer>,
    head: Option<DevHead>,
    /// Experts per MoE layer; 0 for a dense model.
    experts: usize,
    state: Mutex<Option<State>>,
    cache: Mutex<ExpertCache>,
    /// Weight bytes copied to VRAM (matrices and norms).
    pub placed_bytes: u64,
}

impl Gpu {
    /// Open device 0 and copy the first `n` layers to VRAM, and the output norm and head when `head`
    /// is asked for or `n` is every layer.
    pub fn place(file: &[u8], net: &Qwen3, n: usize, head: bool) -> Result<Gpu, String> {
        let cfg = net.cfg.clone();
        if cfg.head_dim > 256 || cfg.head_dim % 32 != 0 {
            return Err(format!("GPU: head_dim {} is not supported (a multiple of 32, at most 256)", cfg.head_dim));
        }
        if cfg.n_head % cfg.n_kv != 0 || cfg.n_head / cfg.n_kv > 8 {
            return Err(format!("GPU: {} query heads over {} KV heads is not supported (at most 8 per KV head)", cfg.n_head, cfg.n_kv));
        }
        let ctx = CudaContext::new(0).map_err(e("cannot open device 0"))?;
        let stream = ctx.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(KERNELS).map_err(|err| format!("GPU: kernel compile: {err}"))?;
        let module = ctx.load_module(ptx).map_err(e("load kernels"))?;
        let k = |name: &str| module.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"));
        let f = Kernels {
            matvec: k("q8_0_matvec")?,
            f32_matvec: k("f32_matvec")?,
            rmsnorm: k("rmsnorm")?,
            qk_norm_rope: k("qk_norm_rope")?,
            attn_partial: k("attn_partial")?,
            attn_combine: k("attn_combine")?,
            swiglu: k("swiglu")?,
            add: k("add")?,
            axpy: k("axpy")?,
        };
        let mut placed = 0u64;
        let mut mat = |m: Mat| -> Result<DevMat, String> {
            placed += m.bytes() as u64;
            dev_mat(&stream, file, m)
        };
        let mut layers = Vec::with_capacity(n);
        let mut norms = Vec::new();
        for l in &net.layers[..n] {
            let ffn = match &l.ffn {
                crate::qwen3::Ffn::Dense { gate, up, down } => DevFfn::Dense { gate: mat(*gate)?, up: mat(*up)?, down: mat(*down)? },
                crate::qwen3::Ffn::Moe(m) => DevFfn::Moe { router: mat(m.router)? },
            };
            layers.push(DevLayer {
                q: mat(l.q)?,
                k: mat(l.k)?,
                v: mat(l.v)?,
                o: mat(l.o)?,
                ffn,
                attn_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                ffn_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                q_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
                k_norm: stream.alloc_zeros::<f32>(1).map_err(e("alloc"))?,
            });
            norms.push([l.attn_norm, l.ffn_norm, l.q_norm, l.k_norm]);
        }
        let head_mats = (head || n == cfg.n_layer).then_some((net.out_norm, net.lm_head));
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
        let experts = net.moe_layers().first().map_or(0, |m| m.experts);
        let cache = Mutex::new(ExpertCache { uses: vec![0; layers.len() * experts], per_layer: experts, ..Default::default() });
        Ok(Gpu { stream, f, cfg, layers, head, experts, state: Mutex::new(None), cache, placed_bytes: placed })
    }

    /// Give MoE experts up to `bytes` of VRAM. With `prior` — the use counts an earlier run left —
    /// the hottest experts are copied now, hottest first, until the budget is spent.
    pub fn cache_experts(&self, bytes: u64, prior: Option<Vec<u32>>, net: &Qwen3, file: &[u8]) -> Result<(), String> {
        let mut cache = self.cache.lock().unwrap();
        cache.budget = bytes;
        let Some(prior) = prior else { return Ok(()) };
        if prior.len() != cache.uses.len() {
            return Err(format!("the expert use counts hold {} experts; this placement has {}", prior.len(), cache.uses.len()));
        }
        cache.uses = prior;
        let mut hot: Vec<usize> = (0..cache.uses.len()).filter(|&i| cache.uses[i] > 0).collect();
        hot.sort_by(|&a, &b| cache.uses[b].cmp(&cache.uses[a]).then(a.cmp(&b)));
        for i in hot {
            let (li, ex) = (i / self.experts, i % self.experts);
            let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else { continue };
            if !cache.admit(&self.stream, file, li, ex, m)? {
                break;
            }
        }
        self.stream.synchronize().map_err(e("sync"))
    }

    /// How many times each expert of each placed layer has been chosen, earlier runs included:
    /// `experts_per_layer` counts per layer.
    pub fn expert_uses(&self) -> (usize, Vec<u32>) {
        (self.experts, self.cache.lock().unwrap().uses.clone())
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// The logits for the final hidden state `x`, when the head is in VRAM and the last layers ran on
    /// the CPU: `x` crosses to the card once. None without the head placed.
    pub fn head_logits(&self, x: &[f32]) -> Result<Option<Vec<f32>>, String> {
        let Some(hd_) = &self.head else { return Ok(None) };
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: head before begin")?;
        let d = self.cfg.d_model as i32;
        self.stream.memcpy_htod(x, &mut st.x).map_err(e("upload x"))?;
        self.rmsnorm(&mut st.h, &st.x, &hd_.norm, d)?;
        self.matvec(&hd_.w, &st.h, &mut st.logits)?;
        let logits = self.stream.clone_dtoh(&st.logits).map_err(e("download logits"))?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(Some(logits))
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
            scores: z(self.experts)?,
            ey: z(c.d_model)?,
            moe: z(c.d_model)?,
            part: z(c.n_head * cap.div_ceil(ATT_SPLIT) * (c.head_dim + 2))?,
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
        let mut l = self.stream.launch_builder(if m.f32 { &self.f.f32_matvec } else { &self.f.matvec });
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols);
        // SAFETY: w holds rows*cols floats, or rows*cols/32 Q8_0 blocks; x has cols floats; y has rows.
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
    /// otherwise writes the hidden state back into `x` and returns None. A MoE layer's experts run
    /// here when cached in VRAM, and on the CPU from `file` otherwise.
    pub fn forward(&self, x: &mut [f32], pos: usize, net: &Qwen3, file: &[u8]) -> Result<Option<Vec<f32>>, String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let kvd = c.n_kv * c.head_dim;
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: forward before begin")?;
        if pos >= st.cap {
            return Err(format!("GPU: context full at {} tokens", st.cap));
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
        let State { x: dx, h, q, k, v, att, g, u, logits, scores, ey, moe, part, kc, vc, .. } = st;
        let (mut hv, mut sv, mut ev, mut yv) =
            (vec![0.0f32; c.d_model], vec![0.0f32; self.experts], vec![0.0f32; c.d_model], vec![0.0f32; c.d_model]);
        let mut cache = self.cache.lock().unwrap();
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
                let splits = (pos + 1).div_ceil(ATT_SPLIT) as i32;
                let cfg = LaunchConfig { grid_dim: (nkv as u32, splits as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.attn_partial);
                b.arg(&mut *part).arg(&*q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&p).arg(&scale).arg(&splits);
                // SAFETY: the caches hold held*kvd floats and pos < held; part holds nh*cap/ATT_SPLIT
                // runs of hd+2; nh/nkv ≤ 8 and hd ≤ 256 were checked at placement.
                unsafe { b.launch(cfg) }.map_err(e("attn_partial"))?;
                let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.attn_combine);
                b.arg(&mut *att).arg(&*part).arg(&hd).arg(&splits);
                // SAFETY: part holds nh*splits runs written above; att holds nh*hd floats.
                unsafe { b.launch(cfg) }.map_err(e("attn_combine"))?;
            }
            self.matvec(&l.o, att, h)?;
            self.elementwise(&self.f.add, dx, h, d)?;
            self.rmsnorm(h, dx, &l.ffn_norm, d)?;
            match &l.ffn {
                DevFfn::Dense { gate, up, down } => {
                    self.matvec(gate, h, g)?;
                    self.matvec(up, h, u)?;
                    self.elementwise(&self.f.swiglu, g, u, dff)?;
                    self.matvec(down, g, h)?;
                }
                DevFfn::Moe { router } => {
                    let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else {
                        return Err(format!("GPU: layer {li} was placed as MoE and the model's is dense"));
                    };
                    self.matvec(router, h, scores)?;
                    self.stream.memcpy_dtoh(&*h, &mut hv).map_err(e("download h"))?;
                    self.stream.memcpy_dtoh(&*scores, &mut sv).map_err(e("download scores"))?;
                    self.stream.synchronize().map_err(e("sync"))?;
                    // The VRAM experts are queued first, so the CPU's run while the GPU works.
                    self.stream.memset_zeros(&mut *moe).map_err(e("zero experts"))?;
                    let mut on_cpu = Vec::new();
                    for (ex, w) in crate::qwen3::route(&mut sv, m.used) {
                        cache.chosen(&self.stream, file, li, ex, m)?;
                        match cache.mats.get(&(li, ex)) {
                            Some(([gm, um, dm], _)) => {
                                self.matvec(gm, h, g)?;
                                self.matvec(um, h, u)?;
                                self.elementwise(&self.f.swiglu, g, u, dff)?;
                                self.matvec(dm, g, ey)?;
                                let cfg = LaunchConfig { grid_dim: ((d as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                                let mut b = self.stream.launch_builder(&self.f.axpy);
                                b.arg(&mut *moe).arg(&*ey).arg(&w).arg(&d);
                                // SAFETY: moe and ey each hold d floats.
                                unsafe { b.launch(cfg) }.map_err(e("axpy"))?;
                            }
                            None => on_cpu.push((ex, w)),
                        }
                    }
                    ev.fill(0.0);
                    for (ex, w) in on_cpu {
                        crate::qwen3::expert_ffn(file, m, ex, c.d_ff, &hv, &mut yv);
                        for (o, y) in ev.iter_mut().zip(&yv) {
                            *o += w * y;
                        }
                    }
                    self.stream.memcpy_htod(&ev, h).map_err(e("upload experts"))?;
                    self.elementwise(&self.f.add, h, moe, d)?;
                }
            }
            self.elementwise(&self.f.add, dx, h, d)?;
        }
        let out = match self.head.as_ref().filter(|_| self.layers.len() == c.n_layer) {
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
