//! The VRAM tier: the first N layers run on the GPU — norms, QK-norm and RoPE, attention over
//! a KV cache held in VRAM, SwiGLU, residuals — so the hidden state crosses the bus once on the way
//! in and once on the way out (or, with every layer and the head placed, only the greedy next token
//! comes back).
//!
//! A mixture-of-experts layer splits: attention, norms and the router run here, and its experts —
//! too many for the card — run on the CPU from RAM. Given an expert budget, the card holds the
//! experts tokens choose most: the ones counted hottest by earlier runs are loaded up front, the
//! rest of the budget fills on first use, and once it is full a newcomer chosen SWAP_MARGIN more
//! times than the coldest resident takes its place. Once the prompt is read, a long prompt's choices
//! weigh as a short one's would, so decode is not held to its routing. The CPU's share overlaps the GPU's.
//!
//! The arithmetic mirrors `qwen3.rs` operation for operation; the CPU path is its reference.

use crate::gguf::DType;
use crate::qwen3::{Config, Mat, Qwen3};
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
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

// A Q8_0 matrix as `dev_mat` lays it out: every row's quants, rows*cols signed bytes, then every
// block's f16 scale, rows*cols/32 of them. One warp per row; lane l takes the four quants at
// 4l + 128k, so every load of a step — 128 bytes of quants, 512 of x — is contiguous across the warp.
__device__ void q8_0_row(const unsigned char* w, const float* x, float* y, int rows, int cols, int row, int lane);
extern "C" __global__ void q8_0_matvec(const unsigned char* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row < rows) q8_0_row(w, x, y, rows, cols, row, threadIdx.x & 31);
}

// Up to three Q8_0 matrices of the same input in one launch — Q, K and V; gate and up — their rows
// numbered on in order across the grid. Each row is computed exactly as q8_0_matvec computes it.
extern "C" __global__ void q8_0_matvec3(const float* x, int cols,
                                        const unsigned char* w0, float* y0, int r0,
                                        const unsigned char* w1, float* y1, int r1,
                                        const unsigned char* w2, float* y2, int r2) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row < r0) { q8_0_row(w0, x, y0, r0, cols, row, lane); return; }
    row -= r0;
    if (row < r1) { q8_0_row(w1, x, y1, r1, cols, row, lane); return; }
    row -= r1;
    if (row < r2) q8_0_row(w2, x, y2, r2, cols, row, lane);
}

__device__ void q8_0_row(const unsigned char* w, const float* x, float* y, int rows, int cols, int row, int lane) {
    const signed char* q = (const signed char*)w + (size_t)row * cols;
    const unsigned short* d = (const unsigned short*)(w + (size_t)rows * cols) + (size_t)row * (cols / 32);
    float acc = 0.0f;
    #pragma unroll 4
    for (int c = 4 * lane; c < cols; c += 128) {
        int v = *(const int*)(q + c);
        float4 a = *(const float4*)(x + c);
        float s = (float)(signed char)v * a.x + (float)(signed char)(v >> 8) * a.y
                + (float)(signed char)(v >> 16) * a.z + (float)(signed char)(v >> 24) * a.w;
        float sc;
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc) : "h"(d[c >> 5]));
        acc += sc * s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// A Q8_0 matrix times B columns of x, row after row in x and y: y[b * rows + row]. One warp per row
// and MM_COLS columns, so a row's weights are read once for all of them; every column's sum is the
// same operations in the same order as q8_0_row's, so each equals q8_0_matvec of that column alone.
#define MM_COLS 8
extern "C" __global__ void q8_0_matmul(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int b0 = blockIdx.y * MM_COLS;
    if (row >= rows) return;
    int nb = min(MM_COLS, B - b0);
    const signed char* q = (const signed char*)w + (size_t)row * cols;
    const unsigned short* d = (const unsigned short*)(w + (size_t)rows * cols) + (size_t)row * (cols / 32);
    float acc[MM_COLS];
    #pragma unroll
    for (int j = 0; j < MM_COLS; j++) acc[j] = 0.0f;
    #pragma unroll 4
    for (int c = 4 * lane; c < cols; c += 128) {
        int v = *(const int*)(q + c);
        float sc;
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc) : "h"(d[c >> 5]));
        #pragma unroll
        for (int j = 0; j < MM_COLS; j++) {
            if (j < nb) {
                float4 a = *(const float4*)(x + (size_t)(b0 + j) * cols + c);
                float s = (float)(signed char)v * a.x + (float)(signed char)(v >> 8) * a.y
                        + (float)(signed char)(v >> 16) * a.z + (float)(signed char)(v >> 24) * a.w;
                acc[j] += sc * s;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < MM_COLS; j++) {
        float a = acc[j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0 && j < nb) y[(size_t)(b0 + j) * rows + row] = a;
    }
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

// out = x * rsqrt(mean(x^2) + eps) * w; one block per row of n.
extern "C" __global__ void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    __shared__ float red[32];
    out += (size_t)blockIdx.x * n;
    x += (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * r * w[i];
}

// The index of the largest of x[0..n], as qwen3::argmax picks it: the first index of the maximum,
// NaN never chosen, 0 when nothing exceeds -inf. argmax_part: each block takes a strided share and
// writes its best (value, index); argmax_final: one block picks the best of those. A share with
// nothing above -inf carries index INT_MAX, which never wins a tie.
__device__ bool am_better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
// The block's best (v, idx), left in thread 0.
__device__ void am_block(float& v, int& idx) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float ninf = __int_as_float(0xff800000);
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (am_better(ov, oi, v, idx)) { v = ov; idx = oi; }
    }
    int w = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (lane == 0) { sv[w] = v; si[w] = idx; }
    __syncthreads();
    if (w == 0) {
        int nw = blockDim.x / 32;
        v = lane < nw ? sv[lane] : ninf;
        idx = lane < nw ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (am_better(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
    }
}
extern "C" __global__ void argmax_part(const float* x, int n, float* pv, int* pi) {
    float v = __int_as_float(0xff800000);
    int idx = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (x[i] > v) { v = x[i]; idx = i; }
    am_block(v, idx);
    if (threadIdx.x == 0) { pv[blockIdx.x] = v; pi[blockIdx.x] = idx; }
}
extern "C" __global__ void argmax_final(const float* pv, const int* pi, int nb, int* out) {
    float v = __int_as_float(0xff800000);
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < nb; i += blockDim.x)
        if (am_better(pv[i], pi[i], v, idx)) { v = pv[i]; idx = pi[i]; }
    am_block(v, idx);
    if (threadIdx.x == 0) out[0] = idx == 0x7fffffff ? 0 : idx;
}

// x += h, then h = rmsnorm(x) * w: the residual add and the next norm in one block. Each thread
// reads and writes only its own indices, so h may be both the addend and the output, and every
// value is what add followed by rmsnorm computes. One block per row of n.
extern "C" __global__ void add_rmsnorm(float* x, float* h, const float* w, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.x * n;
    h += (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float a = x[i] + h[i]; x[i] = a; s += a * a; }
    s = block_sum(s, red);
    float r = 1.0f / sqrtf(s / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = x[i] * r * w[i];
}

// The position is read from device memory, here and below, so a captured graph replays every token.

// One head, hd threads: RMSNorm with w, then NeoX RoPE at pos, written to h and, when `also` is not
// null, to `also` as well.
__device__ void head_norm_rope(float* h, float* also, const float* w, int hd, int pos, float theta, float eps) {
    __shared__ float red[32];
    __shared__ float buf[256];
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
        float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
        h[i] = y0;
        h[i + half] = y1;
        if (also) { also[i] = y0; also[i + half] = y1; }
    }
}

// One launch per layer, nh + nkv blocks of hd threads: the query heads are normed and rotated in
// place; each KV head's k is normed and rotated into the cache at *posp, and its v copied beside it.
// blockIdx.y is a row of a chunk: position *posp + y, its q, k and v the y-th row of each.
extern "C" __global__ void qk_rope_store(float* q, float* k, const float* v, const float* qw, const float* kw,
                                         float* kc, float* vc, int nh, int hd, const int* posp, float theta, float eps) {
    int pos = *posp + blockIdx.y;
    int b = blockIdx.x;
    int kvd = (gridDim.x - nh) * hd;
    q += (size_t)blockIdx.y * nh * hd;
    k += (size_t)blockIdx.y * kvd;
    v += (size_t)blockIdx.y * kvd;
    if (b < nh) { head_norm_rope(q + b * hd, 0, qw, hd, pos, theta, eps); return; }
    int kh = b - nh;
    float* kcs = kc + (size_t)pos * kvd + kh * hd;
    head_norm_rope(k + kh * hd, kcs, kw, hd, pos, theta, eps);
    vc[(size_t)pos * kvd + kh * hd + threadIdx.x] = v[kh * hd + threadIdx.x];
}

// Split-K attention. attn_partial: one block per (KV head, run of positions) serves every query head
// sharing that KV head, so each K and V row is read once per token. A warp takes whole positions and
// its lanes neighbouring dimensions, so every read of the cache coalesces. It writes, per (query
// head, run): the run's max score m, its sum of exp l, and its unnormalised V sum. attn_combine
// rescales the runs to one softmax. attn_rows is the same arithmetic for a chunk.
//
// A position's runs are ATT_RUN_SHORT long while its cache holds at most ATT_SHORT positions, and
// ATT_RUN_LONG past that: short runs keep a short cache spread over many blocks, long runs read a
// long cache in fewer, larger pieces. The length depends on the position alone, so a chunk and a
// token at a time split every position's cache the same way.
//
// The arithmetic, which both kernels follow to the bit: a score is 32 lane sums, lane l the fmaf over
// dimensions l, l + 32, ... in order, folded by the __shfl_down tree (offsets 16, 8, 4, 2, 1) and
// scaled; the run's softmax is one thread's max, then exp and sum over its positions in order; each
// output element is one thread's fmaf over the run's positions in order.
#define ATT_RUN_SHORT 16
#define ATT_RUN_LONG 64
#define ATT_SHORT 1024
__device__ __forceinline__ int att_run(int n) { return n <= ATT_SHORT ? ATT_RUN_SHORT : ATT_RUN_LONG; }

// S runs are launched, enough for the whole cache; a run starting past the position has nothing to
// do. blockIdx.z is a row of a chunk: position *posp + z, its query the z-th row of q, its runs the
// z-th nh * S of part.
extern "C" __global__ void attn_partial(float* part, const float* q, const float* kc, const float* vc,
                                        int nh, int nkv, int hd, const int* posp, float scale, int S) {
    __shared__ float qs[8 * 256];
    __shared__ float sc[8][ATT_RUN_LONG];
    __shared__ float ml[8][2];
    int kvh = blockIdx.x, s = blockIdx.y, G = nh / nkv, kvd = nkv * hd, n = *posp + blockIdx.z + 1;
    q += (size_t)blockIdx.z * nh * hd;
    part += (size_t)blockIdx.z * nh * S * (hd + 2);
    int R = att_run(n), t0 = s * R;
    if (t0 >= n) return;
    int L = min(n, t0 + R) - t0;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) qs[i] = q[kvh * G * hd + i];
    __syncthreads();
    for (int t = w; t < L; t += nw) {
        const float* k = kc + (size_t)(t0 + t) * kvd + kvh * hd;
        float kr[8];
        for (int i = 0; i < 8; i++) kr[i] = (lane + 32 * i < hd) ? k[lane + 32 * i] : 0.0f;
        for (int j = 0; j < G; j++) {
            float a = 0.0f;
            for (int i = 0; lane + 32 * i < hd; i++) a = fmaf(qs[j * hd + lane + 32 * i], kr[i], a);
            for (int o = 16; o > 0; o >>= 1) a = a + __shfl_down_sync(0xffffffffu, a, o);
            if (lane == 0) sc[j][t] = a * scale;
        }
    }
    __syncthreads();
    if (threadIdx.x < G) {
        int j = threadIdx.x;
        float m = -3.0e38f, l = 0.0f;
        for (int t = 0; t < L; t++) m = fmaxf(m, sc[j][t]);
        for (int t = 0; t < L; t++) { float e = expf(sc[j][t] - m); sc[j][t] = e; l = l + e; }
        ml[j][0] = m;
        ml[j][1] = l;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < G * hd; o += blockDim.x) {
        int j = o / hd, d = o % hd;
        float a = 0.0f;
        for (int t = 0; t < L; t++) a = fmaf(sc[j][t], vc[(size_t)(t0 + t) * kvd + kvh * hd + d], a);
        float* p = part + ((size_t)(kvh * G + j) * S + s) * (hd + 2);
        p[2 + d] = a;
        if (d == 0) { p[0] = ml[j][0]; p[1] = ml[j][1]; }
    }
}

// A chunk's attention for hd <= 128 and a multiple of 4, over its rows z0 .. z0 + B, whose runs are all R long: one block
// per (KV head, run, group of ROWS_QN query vectors), the run's K and then its V held in shared
// memory once for every query of the group. Query vector g is head kvh*G + g%G of row z0 + g/G.
// A thread scores two queries against two positions at once, so each value it reads from shared
// memory feeds two products; it folds each score's 32 lane sums depth first in the order the
// shuffle tree adds them (leaf k is lane BREV5(k), and the tree adds neighbours), so every partial
// is attn_partial's bits.
#define ROWS_QN 16
#define BREV5(k) ((((k) & 1) << 4) | (((k) & 2) << 2) | ((k) & 4) | (((k) & 8) >> 2) | (((k) & 16) >> 4))
struct S4 { float aa, ab, ba, bb; };
__device__ __forceinline__ S4 add4(S4 x, S4 y) { return S4{x.aa + y.aa, x.ab + y.ab, x.ba + y.ba, x.bb + y.bb}; }
template <int K0, int N> struct Tree {
    static __device__ __forceinline__ S4 sum(const float* qa, const float* qb, const float* ka, const float* kb, int hd) {
        return add4(Tree<K0, N / 2>::sum(qa, qb, ka, kb, hd), Tree<K0 + N / 2, N / 2>::sum(qa, qb, ka, kb, hd));
    }
};
template <int K0> struct Tree<K0, 1> {
    // Lane BREV5(K0)'s sums: the fmaf over its dimensions in order, as a lane of attn_partial does.
    static __device__ __forceinline__ S4 sum(const float* qa, const float* qb, const float* ka, const float* kb, int hd) {
        S4 s{0.0f, 0.0f, 0.0f, 0.0f};
        for (int d = BREV5(K0); d < hd; d += 32) {
            float x = qa[d], y = qb[d], u = ka[d * 65], v = kb[d * 65];
            s.aa = fmaf(x, u, s.aa);
            s.ab = fmaf(x, v, s.ab);
            s.ba = fmaf(y, u, s.ba);
            s.bb = fmaf(y, v, s.bb);
        }
        return s;
    }
};
// A block's share of a run's R rows of one KV head from a cache, four floats at a time, every read
// issued before any is used: thread x takes floats 4 (x + 256 u). Rows past Lmax read as zero.
// hd % 4 == 0, and R * hd <= 8192.
__device__ __forceinline__ void rows_read(float4* r, const float* c, int t0, int Lmax, int R, int hd, int kvd, int kvh) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
        int i = 4 * (threadIdx.x + 256 * u), t = i / hd, d = i % hd;
        r[u] = t < Lmax && t < R ? *(const float4*)&c[(size_t)(t0 + t) * kvd + kvh * hd + d] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
extern "C" __global__ void attn_rows(float* part, const float* q, const float* kc, const float* vc,
                                     int nh, int nkv, int hd, const int* posp, float scale, int S,
                                     int z0, int B, int R) {
    // K is held dimension-major, kv[d * 65 + t], so a warp's lanes read neighbouring positions; V
    // position-major, kv[t * 128 + d], so they read neighbouring dimensions.
    __shared__ float kv[128 * 65];
    __shared__ float qs[ROWS_QN][128];
    __shared__ float sc[ROWS_QN][ATT_RUN_LONG + 1];
    __shared__ int ls[ROWS_QN];
    int kvh = blockIdx.x, s = blockIdx.y, G = nh / nkv, kvd = nkv * hd, p0 = *posp + z0;
    int t0 = s * R, top = p0 + B;
    if (t0 >= top) return;
    int Lmax = min(top, t0 + R) - t0, g0 = blockIdx.z * ROWS_QN;
    {
        float4 r[8];
        rows_read(r, kc, t0, Lmax, R, hd, kvd, kvh);
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int i = 4 * (threadIdx.x + 256 * u), t = i / hd, d = i % hd;
            if (t < R) {
                kv[d * 65 + t] = r[u].x;
                kv[(d + 1) * 65 + t] = r[u].y;
                kv[(d + 2) * 65 + t] = r[u].z;
                kv[(d + 3) * 65 + t] = r[u].w;
            }
        }
    }
    for (int i = threadIdx.x; i < ROWS_QN * hd; i += blockDim.x) {
        int l = i / hd, d = i % hd, g = g0 + l;
        qs[l][d] = g < B * G ? q[((size_t)(z0 + g / G) * nh + kvh * G + g % G) * hd + d] : 0.0f;
    }
    if (threadIdx.x < ROWS_QN) {
        int g = g0 + threadIdx.x;
        ls[threadIdx.x] = g < B * G ? min(p0 + g / G + 1, t0 + R) - t0 : 0;
    }
    __syncthreads();
    // Query pair (2w, 2w+1) for warp w, positions lane and lane + 32.
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, a = 2 * w, b = a + 1;
    int ta = lane, tb = lane + 32 < R ? lane + 32 : lane;
    if (ta < R) {
        S4 r = Tree<0, 32>::sum(qs[a], qs[b], kv + ta, kv + tb, hd);
        sc[a][ta] = r.aa * scale;
        sc[b][ta] = r.ba * scale;
        if (tb != ta) { sc[a][tb] = r.ab * scale; sc[b][tb] = r.bb * scale; }
    }
    __syncthreads();
    if (threadIdx.x < ROWS_QN && ls[threadIdx.x] > 0) {
        int li = threadIdx.x, g = g0 + li, L = ls[li];
        float* p = part + (size_t)(z0 + g / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + g % G) * S + s) * (hd + 2);
        float m = -3.0e38f, l = 0.0f;
        for (int t = 0; t < L; t++) m = fmaxf(m, sc[li][t]);
        for (int t = 0; t < L; t++) { float e = expf(sc[li][t] - m); sc[li][t] = e; l = l + e; }
        p[0] = m;
        p[1] = l;
    }
    __syncthreads();
    {
        float4 r[8];
        rows_read(r, vc, t0, Lmax, R, hd, kvd, kvh);
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int i = 4 * (threadIdx.x + 256 * u), t = i / hd, d = i % hd;
            if (t < R) *(float4*)&kv[t * 128 + d] = r[u];
        }
    }
    __syncthreads();
    int La = ls[a], Lb = ls[b];
    if (La == 0 && Lb == 0) return;
    float oa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < max(La, Lb); t++) {
        float ea = sc[a][t], eb = sc[b][t];
#pragma unroll
        for (int m = 0; m < 4; m++) {
            int d = lane + 32 * m;
            if (d < hd) {
                float v = kv[t * 128 + d];
                if (t < La) oa[m] = fmaf(ea, v, oa[m]);
                if (t < Lb) ob[m] = fmaf(eb, v, ob[m]);
            }
        }
    }
    float* pa = part + (size_t)(z0 + (g0 + a) / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + (g0 + a) % G) * S + s) * (hd + 2);
    float* pb = part + (size_t)(z0 + (g0 + b) / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + (g0 + b) % G) * S + s) * (hd + 2);
#pragma unroll
    for (int m = 0; m < 4; m++) {
        int d = lane + 32 * m;
        if (d < hd) {
            if (La > 0) pa[2 + d] = oa[m];
            if (Lb > 0) pb[2 + d] = ob[m];
        }
    }
}

// One block per query head, hd threads: the runs' partial softmaxes rescaled to their common max.
// part holds S runs per head; those covering the position, at its run length, were written.
// blockIdx.y is a row of a chunk, as in attn_partial.
extern "C" __global__ void attn_combine(float* out, const float* part, int hd, int S, const int* posp) {
    int h = blockIdx.x, d = threadIdx.x, nh = gridDim.x;
    part += (size_t)blockIdx.y * nh * S * (hd + 2);
    out += (size_t)blockIdx.y * nh * hd;
    const float* p = part + (size_t)h * S * (hd + 2);
    int n = *posp + blockIdx.y + 1, R = att_run(n);
    int used = (n + R - 1) / R;
    float M = -3.0e38f;
    for (int s = 0; s < used; s++) M = fmaxf(M, p[s * (hd + 2)]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < used; s++) {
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
    let raw = &file[m.offset..m.offset + m.bytes()];
    let w = if m.dtype == DType::Q8_0 {
        stream.clone_htod(&split_q8_0(raw, m.cols)).map_err(e("copy weights"))?
    } else {
        stream.clone_htod(raw).map_err(e("copy weights"))?
    };
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: m.dtype == DType::F32 })
}

/// A Q8_0 matrix's GGUF blocks (an f16 scale then 32 quants, 34 bytes) split into the layout the
/// kernel reads: all the quants, row-major, then all the scales in the same order. Same size, and
/// every row of quants starts 16-byte aligned.
fn split_q8_0(raw: &[u8], cols: usize) -> Vec<u8> {
    debug_assert!(cols % 32 == 0 && raw.len() % 34 == 0);
    let blocks = raw.len() / 34;
    let mut out = vec![0u8; raw.len()];
    let (quants, scales) = out.split_at_mut(blocks * 32);
    for (b, blk) in raw.chunks_exact(34).enumerate() {
        scales[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        quants[32 * b..32 * b + 32].copy_from_slice(&blk[2..]);
    }
    out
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
    matvec3: CudaFunction,
    matmul: CudaFunction,
    f32_matvec: CudaFunction,
    rmsnorm: CudaFunction,
    add_rmsnorm: CudaFunction,
    argmax_part: CudaFunction,
    argmax_final: CudaFunction,
    qk_rope_store: CudaFunction,
    attn_partial: CudaFunction,
    attn_rows: CudaFunction,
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
    /// `uses` when the prompt ended; empty until then. Swaps are judged on the choices made since,
    /// so a long prompt's counts cannot hold the cache against what decode chooses.
    base: Vec<u32>,
    per_layer: usize,
    stats: ExpertStats,
    /// `stats` when the prompt ended; None until then.
    at_decode: Option<ExpertStats>,
}

/// What the expert cache did with this run's choices. Every choice is exactly one of `in_vram`,
/// `copied_in` or `on_cpu`; `preloaded` experts were copied before the run, from earlier counts;
/// `evicted` made room for a copy. `held` experts, `held_bytes` of VRAM, are resident now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertStats {
    pub chosen: u64,
    pub in_vram: u64,
    pub copied_in: u64,
    pub copied_bytes: u64,
    pub on_cpu: u64,
    pub preloaded: u64,
    pub evicted: u64,
    pub held: u64,
    pub held_bytes: u64,
    /// `timed_copies` copies to VRAM took `copy_ns`; `cpu_runs` experts run on the CPU took `cpu_ns`.
    pub timed_copies: u64,
    pub copy_ns: u64,
    pub cpu_runs: u64,
    pub cpu_ns: u64,
    /// The margin a newcomer must now beat a resident by, from those costs.
    pub margin: u32,
}

impl ExpertStats {
    /// The choices made, and what was copied and evicted, since `earlier`; what is held is as now.
    pub fn since(&self, earlier: &ExpertStats) -> ExpertStats {
        ExpertStats {
            chosen: self.chosen - earlier.chosen,
            in_vram: self.in_vram - earlier.in_vram,
            copied_in: self.copied_in - earlier.copied_in,
            copied_bytes: self.copied_bytes - earlier.copied_bytes,
            on_cpu: self.on_cpu - earlier.on_cpu,
            evicted: self.evicted - earlier.evicted,
            ..*self
        }
    }
}

/// A newcomer replaces the coldest resident only once it has been chosen this many more times, so
/// two experts of equal heat do not trade places on every token.
const SWAP_MARGIN: u32 = 2;

/// At the end of a prompt, its counts weigh against decode's as if it were at most this many tokens.
const PROMPT_WEIGHT_TOKENS: usize = 256;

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

    /// `admit`, counted as a copy made during the run.
    fn copy_in(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<bool, String> {
        let t = std::time::Instant::now();
        let admitted = self.admit(stream, file, li, ex, m)?;
        if admitted {
            self.copied(t.elapsed().as_nanos() as u64);
            self.stats.copied_in += 1;
            self.stats.copied_bytes += self.mats[&(li, ex)].1;
        }
        Ok(admitted)
    }

    /// Count a choice of expert `ex` of layer `li`, and bring it to VRAM if it has earned a place.
    fn chosen(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<(), String> {
        self.count(li, ex);
        self.place(stream, file, li, ex, m)
    }

    /// Count a choice of expert `ex` of layer `li`. Every choice is counted, in the order tokens make
    /// them, however it is then placed.
    fn count(&mut self, li: usize, ex: usize) {
        self.uses[li * self.per_layer + ex] += 1;
        self.stats.chosen += 1;
    }

    /// Run a counted choice of expert `ex` of layer `li` where it now belongs: in VRAM if resident,
    /// copied in if the budget has room or it has been chosen SWAP_MARGIN more times than the coldest
    /// resident, on the CPU otherwise.
    fn place(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<(), String> {
        let i = li * self.per_layer + ex;
        if self.mats.contains_key(&(li, ex)) {
            self.stats.in_vram += 1;
            return Ok(());
        }
        if self.budget > 0 && self.copy_in(stream, file, li, ex, m)? {
            return Ok(());
        }
        let coldest = self.mats.keys().copied().min_by_key(|&(l, x)| self.heat(l * self.per_layer + x));
        if let Some((l, x)) = coldest {
            if self.displaces(i, l * self.per_layer + x) {
                let (_, bytes) = self.mats.remove(&(l, x)).expect("a resident");
                self.held -= bytes;
                self.stats.evicted += 1;
                if self.copy_in(stream, file, li, ex, m)? {
                    return Ok(());
                }
            }
        }
        self.stats.on_cpu += 1;
        Ok(())
    }

    /// Whether the expert at count index `newcomer` has earned the place of the resident at `resident`.
    fn displaces(&self, newcomer: usize, resident: usize) -> bool {
        self.heat(newcomer) >= self.heat(resident) + self.margin()
    }

    /// How many more choices a newcomer needs than the resident it would displace: the CPU runs its
    /// copy must save to pay for itself, from what a copy and a CPU run have cost on this machine so
    /// far — and never fewer than SWAP_MARGIN.
    fn margin(&self) -> u32 {
        let s = &self.stats;
        if s.timed_copies == 0 || s.cpu_runs == 0 || s.cpu_ns == 0 {
            return SWAP_MARGIN;
        }
        // copy / cpu, each a mean: (copy_ns / copies) / (cpu_ns / runs), rounded up.
        let (num, den) = (u128::from(s.copy_ns) * u128::from(s.cpu_runs), u128::from(s.cpu_ns) * u128::from(s.timed_copies));
        (num.div_ceil(den).min(u128::from(u32::MAX)) as u32).max(SWAP_MARGIN)
    }

    /// Record a copy to VRAM that took `ns`.
    fn copied(&mut self, ns: u64) {
        self.stats.timed_copies += 1;
        self.stats.copy_ns += ns;
    }

    /// Record `experts` experts run on the CPU in `ns`.
    fn ran_on_cpu(&mut self, experts: u64, ns: u64) {
        self.stats.cpu_runs += experts;
        self.stats.cpu_ns += ns;
    }

    /// How many times the expert at count index `i` has been chosen since the prompt ended, or in
    /// all, before it has.
    fn heat(&self, i: usize) -> u32 {
        self.uses[i] - self.base.get(i).copied().unwrap_or(0)
    }

    /// Mark the end of a prompt of `prompt_tokens` tokens: residents keep their places, and the counts
    /// swaps are judged on keep the prompt's choices scaled to PROMPT_WEIGHT_TOKENS tokens' worth. A
    /// prompt no longer than that is left as it is.
    fn rebase(&mut self, prompt_tokens: usize) {
        if prompt_tokens <= PROMPT_WEIGHT_TOKENS {
            self.base.clear();
            return;
        }
        let (w, p) = (PROMPT_WEIGHT_TOKENS as u64, prompt_tokens as u64);
        self.base = self.uses.iter().map(|&u| u - (u64::from(u) * w / p) as u32).collect();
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
    /// Split-K partials: per query head and run of `att_runs` of the cache, (max, sum, hd floats).
    part: CudaSlice<f32>,
    kc: Vec<CudaSlice<f32>>,
    vc: Vec<CudaSlice<f32>>,
    /// The position being computed, for the kernels to read.
    pos: CudaSlice<i32>,
    /// The greedy next token, picked from the logits on the device, and the per-block bests it is
    /// picked from.
    next: CudaSlice<i32>,
    am_v: CudaSlice<f32>,
    am_i: CudaSlice<i32>,
    /// A dense forward captured once and replayed each token; dropped when the caches move.
    graph: Option<Graph>,
    /// Positions the caches hold room for now; grown a chunk at a time, never past `cap`.
    held: usize,
    cap: usize,
}

struct Graph(CudaGraph);
// SAFETY: the graph is only launched or dropped with the state's mutex held.
unsafe impl Send for Graph {}

/// The KV cache grows in chunks of this many positions — for Qwen3-0.6B, 2 MiB per layer for K
/// and the same for V, the driver's allocation granule — so VRAM tracks the context rather than
/// being reserved for the longest one up front.
const KV_CHUNK: usize = 512;

/// Positions per attention run while a position's cache holds at most `ATT_SHORT`, and past it; each
/// must match its namesake in the kernel source.
const ATT_RUN_SHORT: usize = 16;
const ATT_RUN_LONG: usize = 64;
const ATT_SHORT: usize = 1024;

/// Runs per head enough for every position of a cache of `n`: the short runs up to `ATT_SHORT`, the
/// long ones past it.
fn att_runs(n: usize) -> usize {
    n.min(ATT_SHORT).div_ceil(ATT_RUN_SHORT).max(n.div_ceil(ATT_RUN_LONG))
}

/// Query vectors per block of `attn_rows`; must match `ROWS_QN` in the kernel source.
const ROWS_QN: usize = 16;
/// Columns per warp of `q8_0_matmul`; must match `MM_COLS` in the kernel source.
const MM_COLS: u32 = 8;
/// Blocks in the first pass of the device argmax; the second pass is one block of this many threads.
const AM_BLOCKS: u32 = 128;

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
        // SAFETY: everything runs on the one stream made below, so no buffer needs cross-stream
        // events — and a capture may not wait on an event recorded outside it.
        unsafe { ctx.disable_event_tracking() };
        // A graph cannot be captured on the legacy default stream.
        let stream = ctx.new_stream().map_err(e("create stream"))?;
        let ptx = cudarc::nvrtc::compile_ptx(KERNELS).map_err(|err| format!("GPU: kernel compile: {err}"))?;
        let module = ctx.load_module(ptx).map_err(e("load kernels"))?;
        let k = |name: &str| module.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"));
        let f = Kernels {
            matvec: k("q8_0_matvec")?,
            matvec3: k("q8_0_matvec3")?,
            matmul: k("q8_0_matmul")?,
            f32_matvec: k("f32_matvec")?,
            rmsnorm: k("rmsnorm")?,
            add_rmsnorm: k("add_rmsnorm")?,
            argmax_part: k("argmax_part")?,
            argmax_final: k("argmax_final")?,
            qk_rope_store: k("qk_rope_store")?,
            attn_partial: k("attn_partial")?,
            attn_rows: k("attn_rows")?,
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
            cache.stats.preloaded += 1;
        }
        self.stream.synchronize().map_err(e("sync"))
    }

    /// How many times each expert of each placed layer has been chosen, earlier runs included:
    /// `experts_per_layer` counts per layer.
    pub fn expert_uses(&self) -> (usize, Vec<u32>) {
        (self.experts, self.cache.lock().unwrap().uses.clone())
    }

    /// A prompt of `prompt_tokens` tokens has been read and decode begins: from here the prompt's
    /// expert counts weigh no more than PROMPT_WEIGHT_TOKENS tokens' worth, so its routing cannot
    /// freeze the cache against decode.
    pub fn prompt_done(&self, prompt_tokens: usize) {
        let mut c = self.cache.lock().unwrap();
        c.rebase(prompt_tokens);
        c.at_decode = Some(c.stats);
    }

    /// What the expert cache did with this run's choices so far.
    pub fn expert_stats(&self) -> ExpertStats {
        let c = self.cache.lock().unwrap();
        ExpertStats { held: c.mats.len() as u64, held_bytes: c.held, margin: c.margin(), ..c.stats }
    }

    /// What the expert cache did with decode's choices alone, once a prompt has been read.
    pub fn decode_expert_stats(&self) -> Option<ExpertStats> {
        let at = self.cache.lock().unwrap().at_decode?;
        Some(self.expert_stats().since(&at))
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// The greedy next token for the final hidden state `x`, when the head is in VRAM and the last
    /// layers ran on the CPU: `x` crosses to the card once. None without the head placed.
    pub fn head_next(&self, x: &[f32]) -> Result<Option<u32>, String> {
        let Some(hd_) = &self.head else { return Ok(None) };
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: head before begin")?;
        let d = self.cfg.d_model as i32;
        self.stream.memcpy_htod(x, &mut st.x).map_err(e("upload x"))?;
        self.rmsnorm(&mut st.h, &st.x, &hd_.norm, d)?;
        self.matvec(&hd_.w, &st.h, &mut st.logits)?;
        self.argmax(&st.logits, &mut st.am_v, &mut st.am_i, &mut st.next)?;
        self.download_next(st).map(Some)
    }

    /// Queue the argmax of the logits into `next`, on the device: AM_BLOCKS partial bests into
    /// `pv`/`pi`, then one block over those.
    fn argmax(&self, logits: &CudaSlice<f32>, pv: &mut CudaSlice<f32>, pi: &mut CudaSlice<i32>, next: &mut CudaSlice<i32>) -> Result<(), String> {
        let (n, nb) = (self.cfg.vocab as i32, AM_BLOCKS as i32);
        let cfg = LaunchConfig { grid_dim: (AM_BLOCKS, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.argmax_part);
        l.arg(logits).arg(&n).arg(&mut *pv).arg(&mut *pi);
        // SAFETY: logits holds vocab floats when the head is placed; pv and pi hold AM_BLOCKS each.
        unsafe { l.launch(cfg) }.map_err(e("argmax_part"))?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (AM_BLOCKS, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.argmax_final);
        l.arg(&*pv).arg(&*pi).arg(&nb).arg(next);
        // SAFETY: pv and pi hold AM_BLOCKS each, all written above; next holds one int.
        unsafe { l.launch(cfg) }.map_err(e("argmax_final")).map(|_| ())
    }

    /// The four bytes of the token the last argmax picked, after the stream has drained.
    fn download_next(&self, st: &State) -> Result<u32, String> {
        let mut t = [0i32; 1];
        self.stream.memcpy_dtoh(&st.next, &mut t).map_err(e("download next token"))?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(t[0] as u32)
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
            part: z(c.n_head * att_runs(cap) * (c.head_dim + 2))?,
            kc: (0..self.layers.len()).map(|_| z(KV_CHUNK.min(cap) * kvd)).collect::<Result<_, _>>()?,
            vc: (0..self.layers.len()).map(|_| z(KV_CHUNK.min(cap) * kvd)).collect::<Result<_, _>>()?,
            pos: self.stream.alloc_zeros::<i32>(1).map_err(e("alloc activations"))?,
            next: self.stream.alloc_zeros::<i32>(1).map_err(e("alloc activations"))?,
            am_v: z(AM_BLOCKS as usize)?,
            am_i: self.stream.alloc_zeros::<i32>(AM_BLOCKS as usize).map_err(e("alloc activations"))?,
            graph: None,
            held: KV_CHUNK.min(cap),
            cap,
        };
        *self.state.lock().unwrap() = Some(st);
        Ok(())
    }

    fn matvec(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<(), String> {
        let wpb = 4u32;
        let cfg = LaunchConfig { grid_dim: ((m.rows as u32).div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(if m.f32 { &self.f.f32_matvec } else { &self.f.matvec });
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols);
        // SAFETY: w holds rows*cols floats, or rows*cols/32 Q8_0 blocks; x has cols floats; y has rows.
        unsafe { l.launch(cfg) }.map_err(e("matvec")).map(|_| ())
    }

    /// Two or three matrices of the same input `x` in one launch, when all are Q8_0 of one width;
    /// otherwise one launch each. Every row is computed as `matvec` computes it.
    fn matvec_group(&self, x: &CudaSlice<f32>, mats: &mut [(&DevMat, &mut CudaSlice<f32>)]) -> Result<(), String> {
        let cols = mats[0].0.cols;
        if mats.len() > 3 || mats.iter().any(|(m, _)| m.f32 || m.cols != cols) {
            for (m, y) in mats.iter_mut() {
                self.matvec(m, x, y)?;
            }
            return Ok(());
        }
        let rows: Vec<i32> = (0..3).map(|i| mats.get(i).map_or(0, |(m, _)| m.rows)).collect();
        let wpb = 4u32;
        let total: u32 = rows.iter().map(|&r| r as u32).sum();
        let cfg = LaunchConfig { grid_dim: (total.div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.matvec3);
        l.arg(x).arg(&cols);
        let n = mats.len();
        let (head, tail) = mats.split_at_mut(1);
        let (m0, y0) = &mut head[0];
        l.arg(&m0.w).arg(&mut **y0).arg(&rows[0]);
        match tail {
            [(m1, y1)] => {
                l.arg(&m1.w).arg(&mut **y1).arg(&rows[1]);
                // An absent third: no row reaches it (r2 = 0), so its pointers are never read.
                l.arg(&m1.w).arg(&m1.w).arg(&rows[2]);
            }
            [(m1, y1), (m2, y2)] => {
                l.arg(&m1.w).arg(&mut **y1).arg(&rows[1]);
                l.arg(&m2.w).arg(&mut **y2).arg(&rows[2]);
            }
            _ => return Err(format!("GPU: matvec_group takes two or three matrices, not {n}")),
        }
        // SAFETY: each w holds its rows*cols/32 Q8_0 blocks; x has cols floats; each y has its rows.
        unsafe { l.launch(cfg) }.map_err(e("matvec3")).map(|_| ())
    }

    fn rmsnorm(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, w: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        self.rmsnorm_rows(out, x, w, n, 1)
    }

    /// `rmsnorm` of each of `rows` rows of n.
    fn rmsnorm_rows(&self, out: &mut CudaSlice<f32>, x: &CudaSlice<f32>, w: &CudaSlice<f32>, n: i32, rows: u32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.rmsnorm);
        l.arg(out).arg(x).arg(w).arg(&n).arg(&self.cfg.eps);
        // SAFETY: out and x each hold rows*n floats, w n.
        unsafe { l.launch(cfg) }.map_err(e("rmsnorm")).map(|_| ())
    }

    /// `x += h`, then `h = rmsnorm(x) * w`, in one launch.
    fn add_rmsnorm(&self, x: &mut CudaSlice<f32>, h: &mut CudaSlice<f32>, w: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        self.add_rmsnorm_rows(x, h, w, n, 1)
    }

    /// `add_rmsnorm` of each of `rows` rows of n.
    fn add_rmsnorm_rows(&self, x: &mut CudaSlice<f32>, h: &mut CudaSlice<f32>, w: &CudaSlice<f32>, n: i32, rows: u32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.add_rmsnorm);
        l.arg(x).arg(h).arg(w).arg(&n).arg(&self.cfg.eps);
        // SAFETY: x and h each hold rows*n floats, w n.
        unsafe { l.launch(cfg) }.map_err(e("add_rmsnorm")).map(|_| ())
    }

    /// `y = m · x` for `b` columns of x, row after row in x and in y. Q8_0 only.
    fn matmul(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize) -> Result<(), String> {
        let wpb = 4u32;
        let cfg = LaunchConfig {
            grid_dim: ((m.rows as u32).div_ceil(wpb), (b as u32).div_ceil(MM_COLS), 1),
            block_dim: (32 * wpb, 1, 1),
            shared_mem_bytes: 0,
        };
        let bi = b as i32;
        let mut l = self.stream.launch_builder(&self.f.matmul);
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
        // SAFETY: w holds rows*cols/32 Q8_0 blocks; x has b*cols floats; y has b*rows.
        unsafe { l.launch(cfg) }.map_err(e("matmul")).map(|_| ())
    }

    /// Room in the KV caches for positions below `upto`, grown a chunk at a time.
    fn grow(&self, st: &mut State, upto: usize) -> Result<(), String> {
        let kvd = self.cfg.n_kv * self.cfg.head_dim;
        while upto > st.held {
            let grown = (st.held + KV_CHUNK).min(st.cap);
            for cache in [&mut st.kc, &mut st.vc] {
                for c in cache.iter_mut() {
                    let mut bigger = self.stream.alloc_zeros::<f32>(grown * kvd).map_err(e("grow KV cache"))?;
                    self.stream.memcpy_dtod(&*c, &mut bigger.slice_mut(0..st.held * kvd)).map_err(e("copy KV cache"))?;
                    *c = bigger;
                }
            }
            st.held = grown;
            // The captured graph points at the caches just replaced.
            st.graph = None;
        }
        Ok(())
    }

    /// What is on the card: the last logits, and every layer's K and V cache for the first `n`
    /// positions.
    #[cfg(test)]
    pub(crate) fn on_card(&self, n: usize) -> Result<(Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let kvd = self.cfg.n_kv * self.cfg.head_dim;
        let guard = self.state.lock().unwrap();
        let st = guard.as_ref().ok_or("GPU: nothing begun")?;
        let get = |s: &CudaSlice<f32>, len: usize| -> Result<Vec<f32>, String> {
            let mut v = vec![0.0f32; s.len()];
            self.stream.memcpy_dtoh(s, &mut v).map_err(e("download"))?;
            v.truncate(len);
            Ok(v)
        };
        let logits = get(&st.logits, self.cfg.vocab)?;
        let kc = st.kc.iter().map(|c| get(c, n * kvd)).collect::<Result<_, _>>()?;
        let vc = st.vc.iter().map(|c| get(c, n * kvd)).collect::<Result<_, _>>()?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok((logits, kc, vc))
    }

    /// Whether `prefill` can read a prompt on this placement: a dense model with every layer and the
    /// head in VRAM, every matrix Q8_0.
    pub fn can_prefill(&self) -> bool {
        let q8 = |m: &DevMat| !m.f32;
        self.experts == 0
            && self.layers.len() == self.cfg.n_layer
            && self.head.as_ref().is_some_and(|h| q8(&h.w))
            && self.layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.o].into_iter().all(q8)
                    && matches!(&l.ffn, DevFfn::Dense { gate, up, down } if q8(gate) && q8(up) && q8(down))
            })
    }

    /// Read `b` positions from `pos0` at once, `xs` their embeddings row after row, through every
    /// layer and the head; returns the greedy token after the last. Every position's keys and values
    /// land in the cache, and every value is the one `forward` computes for that position alone: each
    /// kernel runs per row exactly as it runs for one. Needs `can_prefill`.
    pub fn prefill(&self, xs: &[f32], pos0: usize, b: usize) -> Result<u32, String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
        if !self.can_prefill() || b == 0 || xs.len() != b * c.d_model {
            return Err("GPU: prefill needs a dense model wholly in VRAM, and one embedding per position".into());
        }
        let head = self.head.as_ref().expect("can_prefill");
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: prefill before begin")?;
        if pos0 + b > st.cap {
            return Err(format!("GPU: context full at {} tokens", st.cap));
        }
        self.grow(st, pos0 + b)?;
        let runs = att_runs(st.held) as i32;
        let z = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(e("alloc chunk"));
        let mut x = self.stream.clone_htod(xs).map_err(e("upload chunk"))?;
        let (mut h, mut q, mut k, mut v, mut att) = (z(b * c.d_model)?, z(b * qd)?, z(b * kvd)?, z(b * kvd)?, z(b * qd)?);
        let (mut g, mut u) = (z(b * c.d_ff)?, z(b * c.d_ff)?);
        let mut part = z(b * c.n_head * runs as usize * (c.head_dim + 2))?;
        self.stream.memcpy_htod(&[pos0 as i32], &mut st.pos).map_err(e("upload position"))?;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let rows = b as u32;
        // Rows z with pos0 + z + 1 ≤ ATT_SHORT attend in short runs.
        let short = ATT_SHORT.saturating_sub(pos0).min(b);
        let State { h: h1, kc, vc, pos: p, logits, next, am_v, am_i, .. } = st;
        self.rmsnorm_rows(&mut h, &x, &self.layers[0].attn_norm, d, rows)?;
        for (li, l) in self.layers.iter().enumerate() {
            self.matmul(&l.q, &h, &mut q, b)?;
            self.matmul(&l.k, &h, &mut k, b)?;
            self.matmul(&l.v, &h, &mut v, b)?;
            {
                let cfg = LaunchConfig { grid_dim: ((nh + nkv) as u32, rows, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let mut l2 = self.stream.launch_builder(&self.f.qk_rope_store);
                l2.arg(&mut q).arg(&mut k).arg(&v).arg(&l.q_norm).arg(&l.k_norm).arg(&mut kc[li]).arg(&mut vc[li]);
                l2.arg(&nh).arg(&hd).arg(&*p).arg(&c.rope_theta).arg(&c.eps);
                // SAFETY: q holds b*nh*hd floats, k and v b*kvd, each norm hd; the caches hold held*kvd
                // floats and pos0 + b ≤ held; hd ≤ 256 was checked at placement.
                unsafe { l2.launch(cfg) }.map_err(e("qk_rope_store"))?;
            }
            {
                // The run's K and V in shared memory once for a group of queries where they fit;
                // a larger head attends row by row. Both are attn_partial's arithmetic.
                if hd <= 128 && hd % 4 == 0 {
                    // The rows whose cache is short, then the rest: one run length per launch.
                    for (z0, nb, r) in [(0, short, ATT_RUN_SHORT), (short, b - short, ATT_RUN_LONG)] {
                        if nb == 0 {
                            continue;
                        }
                        let groups = (nb * c.n_head / c.n_kv).div_ceil(ROWS_QN) as u32;
                        let ys = (pos0 + z0 + nb).div_ceil(r) as u32;
                        let (z0i, nbi, ri) = (z0 as i32, nb as i32, r as i32);
                        let cfg = LaunchConfig { grid_dim: (nkv as u32, ys, groups), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let mut l2 = self.stream.launch_builder(&self.f.attn_rows);
                        l2.arg(&mut part).arg(&q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&*p).arg(&scale).arg(&runs);
                        l2.arg(&z0i).arg(&nbi).arg(&ri);
                        // SAFETY: every position of the chunk was stored above, and attends below its own;
                        // part holds b*nh*runs runs of hd+2, and ys ≤ runs; hd ≤ 128 and a multiple of 4 here.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_rows"))?;
                    }
                } else {
                    let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, rows), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    let mut l2 = self.stream.launch_builder(&self.f.attn_partial);
                    l2.arg(&mut part).arg(&q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&*p).arg(&scale).arg(&runs);
                    // SAFETY: every position of the chunk was stored above, and attends below its own;
                    // part holds b*nh*runs runs of hd+2; nh/nkv ≤ 8 and hd ≤ 256 were checked at placement.
                    unsafe { l2.launch(cfg) }.map_err(e("attn_partial"))?;
                }
                let cfg = LaunchConfig { grid_dim: (nh as u32, rows, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let mut l2 = self.stream.launch_builder(&self.f.attn_combine);
                l2.arg(&mut att).arg(&part).arg(&hd).arg(&runs).arg(&*p);
                // SAFETY: part holds b*nh*runs runs, each position's written above; att holds b*nh*hd floats.
                unsafe { l2.launch(cfg) }.map_err(e("attn_combine"))?;
            }
            self.matmul(&l.o, &att, &mut h, b)?;
            self.add_rmsnorm_rows(&mut x, &mut h, &l.ffn_norm, d, rows)?;
            let DevFfn::Dense { gate, up, down } = &l.ffn else { unreachable!("can_prefill") };
            self.matmul(gate, &h, &mut g, b)?;
            self.matmul(up, &h, &mut u, b)?;
            self.elementwise(&self.f.swiglu, &mut g, &u, b as i32 * dff)?;
            self.matmul(down, &g, &mut h, b)?;
            let norm = self.layers.get(li + 1).map_or(&head.norm, |n| &n.attn_norm);
            self.add_rmsnorm_rows(&mut x, &mut h, norm, d, rows)?;
        }
        // The head reads the last position's normed state only.
        let dm = c.d_model;
        self.stream.memcpy_dtod(&h.slice((b - 1) * dm..b * dm), h1).map_err(e("last row"))?;
        self.matvec(&head.w, h1, logits)?;
        self.argmax(logits, am_v, am_i, next)?;
        self.download_next(st)
    }

    fn elementwise(&self, f: &CudaFunction, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(a).arg(b).arg(&n);
        // SAFETY: a and b each hold n floats.
        unsafe { l.launch(cfg) }.map_err(e("elementwise")).map(|_| ())
    }

    /// Run the placed layers on `x` at position `pos`. With the head placed, returns the greedy next
    /// token, picked on the device so only its four bytes come back; otherwise writes the hidden
    /// state back into `x` and returns None. A MoE layer's experts run here when cached in VRAM, and
    /// on the CPU from `file` otherwise.
    pub fn forward(&self, x: &mut [f32], pos: usize, net: &Qwen3, file: &[u8]) -> Result<Option<u32>, String> {
        let c = &self.cfg;
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: forward before begin")?;
        if pos >= st.cap {
            return Err(format!("GPU: context full at {} tokens", st.cap));
        }
        self.grow(st, pos + 1)?;
        self.stream.memcpy_htod(x, &mut st.x).map_err(e("upload x"))?;
        self.stream.memcpy_htod(&[pos as i32], &mut st.pos).map_err(e("upload position"))?;
        let head = self.head.as_ref().filter(|_| self.layers.len() == c.n_layer);
        if self.experts == 0 {
            // A dense forward has no host step inside it: capture it once, then replay it each token,
            // one launch for every kernel of every layer.
            if st.graph.is_none() {
                let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
                self.stream.begin_capture(mode).map_err(e("begin capture"))?;
                let body = self.layers_on(st, net, file);
                let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).map_err(e("end capture"));
                body?;
                st.graph = Some(Graph(graph?.ok_or("GPU: the captured forward was empty")?));
            }
            st.graph.as_ref().expect("captured above").0.launch().map_err(e("launch forward"))?;
        } else {
            self.layers_on(st, net, file)?;
        }
        if head.is_some() {
            return self.download_next(st).map(Some);
        }
        self.stream.memcpy_dtoh(&st.x, x).map_err(e("download x"))?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(None)
    }

    /// Queue every placed layer, and the head when it is placed with every layer, on the stream. The
    /// position is read from `st.pos` on the device; nothing here depends on it.
    fn layers_on(&self, st: &mut State, net: &Qwen3, file: &[u8]) -> Result<(), String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let runs = att_runs(st.held) as i32;
        let State { x: dx, h, q, k, v, att, g, u, logits, scores, ey, moe, part, kc, vc, pos: p, next, am_v, am_i, .. } = st;
        let (mut hv, mut sv, mut ev) = (vec![0.0f32; c.d_model], vec![0.0f32; self.experts], vec![0.0f32; c.d_model]);
        let mut cache = self.cache.lock().unwrap();
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let head = self.head.as_ref().filter(|_| self.layers.len() == c.n_layer);
        // Each residual add is folded into the norm after it; the first layer's norm has none before it.
        if let Some(l0) = self.layers.first() {
            self.rmsnorm(h, dx, &l0.attn_norm, d)?;
        }
        for (li, l) in self.layers.iter().enumerate() {
            self.matvec_group(h, &mut [(&l.q, &mut *q), (&l.k, &mut *k), (&l.v, &mut *v)])?;
            {
                let cfg = LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let (kcl, vcl) = (&mut kc[li], &mut vc[li]);
                let mut b = self.stream.launch_builder(&self.f.qk_rope_store);
                b.arg(&mut *q).arg(&mut *k).arg(&*v).arg(&l.q_norm).arg(&l.k_norm).arg(kcl).arg(vcl);
                b.arg(&nh).arg(&hd).arg(&*p).arg(&c.rope_theta).arg(&c.eps);
                // SAFETY: q holds nh*hd floats, k and v nkv*hd = kvd, each norm hd; the caches hold
                // held*kvd floats and the position is below held; hd ≤ 256 was checked at placement.
                unsafe { b.launch(cfg) }.map_err(e("qk_rope_store"))?;
            }
            {
                let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.attn_partial);
                b.arg(&mut *part).arg(&*q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&*p).arg(&scale).arg(&runs);
                // SAFETY: the caches hold held*kvd floats and the position is below held; part holds
                // nh*att_runs(cap) ≥ nh*runs runs of hd+2; nh/nkv ≤ 8 and hd ≤ 256 were checked at placement.
                unsafe { b.launch(cfg) }.map_err(e("attn_partial"))?;
                let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.attn_combine);
                b.arg(&mut *att).arg(&*part).arg(&hd).arg(&runs).arg(&*p);
                // SAFETY: part holds nh*runs runs, those up to the position written above; att holds nh*hd floats.
                unsafe { b.launch(cfg) }.map_err(e("attn_combine"))?;
            }
            self.matvec(&l.o, att, h)?;
            self.add_rmsnorm(dx, h, &l.ffn_norm, d)?;
            match &l.ffn {
                DevFfn::Dense { gate, up, down } => {
                    self.matvec_group(h, &mut [(gate, &mut *g), (up, &mut *u)])?;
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
                    let t = std::time::Instant::now();
                    crate::qwen3::experts_ffn(file, m, c.d_ff, &hv, &on_cpu, &mut ev);
                    if !on_cpu.is_empty() {
                        cache.ran_on_cpu(on_cpu.len() as u64, t.elapsed().as_nanos() as u64);
                    }
                    self.stream.memcpy_htod(&ev, h).map_err(e("upload experts"))?;
                    self.elementwise(&self.f.add, h, moe, d)?;
                }
            }
            match (self.layers.get(li + 1), head) {
                (Some(next), _) => self.add_rmsnorm(dx, h, &next.attn_norm, d)?,
                (None, Some(hd_)) => self.add_rmsnorm(dx, h, &hd_.norm, d)?,
                (None, None) => self.elementwise(&self.f.add, dx, h, d)?,
            }
        }
        if let Some(hd_) = head {
            self.matvec(&hd_.w, h, logits)?;
            self.argmax(logits, am_v, am_i, next)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{split_q8_0, ExpertCache, PROMPT_WEIGHT_TOKENS, SWAP_MARGIN};

    #[test]
    fn a_short_prompt_leaves_the_counts_decode_swaps_on_as_they_were() {
        // A prompt no longer than the window chose expert 0 a hundred times: decode is judged as before.
        let mut c = ExpertCache { uses: vec![100, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.rebase(PROMPT_WEIGHT_TOKENS);
        c.uses[1] += 100 + SWAP_MARGIN - 1;
        assert!(!c.displaces(1, 0), "a short prompt's counts were discounted: {:?}", c.uses);
        c.uses[1] += 1;
        assert!(c.displaces(1, 0), "a newcomer past the margin did not displace: {:?}", c.uses);
    }

    #[test]
    fn a_long_prompt_weighs_no_more_than_a_window_of_tokens_against_decode() {
        // A prompt sixteen windows long chose expert 0 1600 times: decode meets it as 100.
        let mut c = ExpertCache { uses: vec![1600, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.rebase(16 * PROMPT_WEIGHT_TOKENS);
        c.uses[1] += 100 + SWAP_MARGIN - 1;
        assert!(!c.displaces(1, 0), "the long prompt's counts were thrown away, not scaled: {:?}", c.uses);
        c.uses[1] += 1;
        assert!(c.displaces(1, 0), "the long prompt's counts still hold the cache: {:?}", c.uses);
        assert_eq!(c.uses, vec![1600, 100 + SWAP_MARGIN, 0, 0], "the lifetime counts changed");
    }

    #[test]
    fn decode_stats_count_only_what_happened_after_the_prompt() {
        let at = super::ExpertStats { chosen: 100, in_vram: 60, copied_in: 10, copied_bytes: 1000, on_cpu: 30, preloaded: 5, evicted: 4, held: 9, held_bytes: 900, ..Default::default() };
        let now = super::ExpertStats { chosen: 150, in_vram: 95, copied_in: 13, copied_bytes: 1300, on_cpu: 42, preloaded: 5, evicted: 6, held: 10, held_bytes: 1000, ..Default::default() };
        let d = now.since(&at);
        assert_eq!((d.chosen, d.in_vram, d.copied_in, d.copied_bytes, d.on_cpu, d.evicted), (50, 35, 3, 300, 12, 2), "{d:?}");
        assert_eq!((d.preloaded, d.held, d.held_bytes), (5, 10, 1000), "what is held is as now: {d:?}");
    }

    #[test]
    fn a_swap_must_win_back_its_copy_in_runs_the_cpu_no_longer_makes() {
        // On this machine a copy took 2 ms and an expert ran on the CPU in 0.2 ms: a newcomer must be
        // chosen ten more times than the resident before the copy pays for itself.
        let mut c = ExpertCache { uses: vec![0, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.copied(2_000_000);
        c.copied(2_000_000);
        c.ran_on_cpu(5, 1_000_000);
        assert_eq!(c.margin(), 10, "the margin is not the measured copy over the measured CPU run");
        c.uses[1] = 9;
        assert!(!c.displaces(1, 0), "a newcomer short of what its copy costs displaced: {:?}", c.uses);
        c.uses[1] = 10;
        assert!(c.displaces(1, 0), "a newcomer that pays for its copy did not displace: {:?}", c.uses);
    }

    #[test]
    fn where_a_copy_is_cheaper_than_a_cpu_run_the_margin_still_stops_two_equals_trading_places() {
        let mut c = ExpertCache::default();
        assert_eq!(c.margin(), SWAP_MARGIN, "before anything is measured");
        c.copied(100_000);
        c.ran_on_cpu(1, 1_000_000);
        assert_eq!(c.margin(), SWAP_MARGIN, "a cheap copy took the margin below the floor");
    }

    #[test]
    fn a_q8_0_matrix_splits_into_all_its_quants_then_all_its_scales_in_the_same_order() {
        // Two rows of 64 columns: four blocks, scale bytes [10+b, 20+b], quants 100*b+i (wrapping).
        let (rows, cols) = (2usize, 64usize);
        let mut raw = Vec::new();
        for b in 0..rows * cols / 32 {
            raw.extend([10 + b as u8, 20 + b as u8]);
            raw.extend((0..32).map(|i| (100 * b + i) as u8));
        }
        let s = split_q8_0(&raw, cols);
        assert_eq!(s.len(), raw.len(), "the split keeps the size, so VRAM accounting is unchanged");
        for b in 0..4 {
            for i in 0..32 {
                assert_eq!(s[b * 32 + i], (100 * b + i) as u8, "quant {i} of block {b}");
            }
            assert_eq!(&s[rows * cols + 2 * b..rows * cols + 2 * b + 2], &[10 + b as u8, 20 + b as u8], "scale of block {b}");
        }
    }
}
