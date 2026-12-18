//! The VRAM tier: the first N layers run on the GPU — norms, QK-norm and RoPE, attention over
//! a KV cache held in VRAM, SwiGLU, residuals — so the hidden state crosses the bus once on the way
//! in and once on the way out (or, with every layer and the head placed, only the greedy next token
//! comes back).
//!
//! A mixture-of-experts layer splits: attention, norms and the router run here, and its experts —
//! too many for the card — run on the CPU from RAM. Given an expert budget, the card holds the
//! experts tokens choose most: the ones counted hottest by earlier runs are loaded up front, the
//! rest of the budget fills on first use while enough of the run is left to repay it, and once it
//! is full a newcomer chosen COPY_PRICE more times than the coldest resident takes its place. Every
//! such decision is made from the tokens' choices and fixed prices, never a timing taken in the run,
//! so the same tokens hold the same experts every run. Once the prompt is read, a long prompt's choices
//! weigh as a short one's would, so decode is not held to its routing. The CPU's share overlaps the GPU's.
//!
//! The arithmetic mirrors `qwen3.rs` operation for operation; the CPU path is its reference.

use crate::gguf::DType;
use crate::qwen3::{Config, Mat, Qwen3};
use cudarc::driver::{sys, CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtrMut, LaunchConfig, PushKernelArg};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// The device helpers that read a 4-bit expert matrix, shared by both kernel sources.
macro_rules! q4_weights {
    () => {
        r#"
// 4-bit experts (warp level 5, G05): Q4_0 in split_q4_0's layout — every row's nibbles, rows*cols/2
// bytes, each block of 32 as ggml lays a Q4_0 block out (weights 0-15 the low nibbles of its 16
// bytes, 16-31 the high ones), then every block's f16 scale, as Q8_0's split layout has them. A
// weight is (nibble - 8) * scale: the kernels unpack it to that int8 in registers and run their Q8_0
// arithmetic unchanged, so a 4-bit matrix gives the bits of its Q8_0 widening (q - 8, same scale).
template <bool Q4> __device__ __forceinline__ const unsigned short* wscales(const unsigned char* w, int rows, int cols) {
    return (const unsigned short*)(w + (Q4 ? (size_t)rows * cols / 2 : (size_t)rows * cols));
}
// Four nibbles, low (or high) halves of four bytes, as four int8 of nibble - 8, low byte first.
__device__ __forceinline__ int q4_unpack(int v, bool hi) {
    unsigned n = (hi ? ((unsigned)v >> 4) : (unsigned)v) & 0x0f0f0f0fu;
    return (int)__vsub4(n, 0x08080808u);
}
// Weights c..c+3 of a row (c a multiple of 4) as four int8 in one int, low byte first.
template <bool Q4> __device__ __forceinline__ int wq4(const unsigned char* w, int cols, size_t row, int c) {
    if (!Q4) return *(const int*)(w + row * cols + c);
    int o = c & 31;
    return q4_unpack(*(const int*)(w + row * (cols / 2) + (size_t)(c >> 5) * 16 + (o & 15)), o >= 16);
}
// Weights 16h..16h+15 of block kb of a row as sixteen int8.
template <bool Q4> __device__ __forceinline__ int4 wq16(const unsigned char* w, int cols, size_t row, int kb, int h) {
    if (!Q4) return *(const int4*)(w + row * cols + (size_t)kb * 32 + h * 16);
    int4 v = *(const int4*)(w + row * (cols / 2) + (size_t)kb * 16);
    return make_int4(q4_unpack(v.x, h), q4_unpack(v.y, h), q4_unpack(v.z, h), q4_unpack(v.w, h));
}
"#
    };
}

/// The device helpers that turn and round a head of 128 to int8 (warp level 3's keys and queries),
/// shared by both kernel sources: the rope that rounds its queries is in one, keys_q8 in the other.
macro_rules! head_q8 {
    () => {
        r#"
// One warp rounds 128 values to i8 at amax / 127, ties to even (quant::round_row), lane l holding
// values 4l..4l+3; their bytes go to q[0 .. 128] and the scale to *d.
__device__ __forceinline__ void round_head(const float (&v)[4], signed char* q, float* d, int lane) {
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float s = a / 127.0f;
    float id = s > 0.0f ? 1.0f / s : 0.0f;
    char4 b = make_char4((signed char)__float2int_rn(v[0] * id), (signed char)__float2int_rn(v[1] * id),
                         (signed char)__float2int_rn(v[2] * id), (signed char)__float2int_rn(v[3] * id));
    *(char4*)&q[4 * lane] = b;
    if (lane == 0) *d = s;
}

// attn8::turn on one warp's head of 128, lane l holding dims 4l..4l+3: q4h::hadamard's butterflies in
// its order (pairs 1 and 2 apart in the lane, 4 to 64 apart across lanes), each the lower index's
// a + c and the upper's a - c, then times hs (1 / sqrt(128), from the host).
__device__ __forceinline__ void turn_head(float (&v)[4], int lane, float hs) {
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    v[0] = a0 + a1; v[1] = a0 - a1; v[2] = a2 + a3; v[3] = a2 - a3;
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        bool up = lane & o;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float p = __shfl_xor_sync(0xffffffffu, v[j], o);
            v[j] = up ? p - v[j] : v[j] + p;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= hs;
}
"#
    };
}

/// Prefixed to the kernel sources, warp's arithmetic: the card's intrinsics where the kernels
/// exponentiate, take a reciprocal square root or divide.
const FAST_MATH: &str = "#define LX_FAST 1\n";

const KERNELS: &str = concat!(q4_weights!(), head_q8!(), r#"
#ifdef LX_FAST
#define LX_EXP(x) __expf(x)
#define LX_RSQRT(x) rsqrtf(x)
#define LX_DIV(a, b) __fdividef((a), (b))
#else
#define LX_EXP(x) expf(x)
#define LX_RSQRT(x) (1.0f / sqrtf(x))
#define LX_DIV(a, b) ((a) / (b))
#endif
__device__ float h2f(unsigned int h) {
    unsigned int s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v;
    if (e == 0) v = ldexpf((float)m, -24);
    else if (e == 31) v = __int_as_float(m ? 0x7fc00000 : 0x7f800000);
    else v = ldexpf((float)(m | 0x400u), (int)e - 25);
    return s ? -v : v;
}

// Row ids[blockIdx.y] of a Q8_0 matrix in split_q8_0's layout (rows of d quants, then every scale),
// dequantized into row blockIdx.y of x, as quant::dequant does it: (float)q * (float)scale.
extern "C" __global__ void embed_q8(float* x, const unsigned char* w, const int* ids, int rows, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= d) return;
    size_t t = (size_t)ids[r];
    const unsigned short* sc = (const unsigned short*)(w + (size_t)rows * d);
    float s = h2f(sc[t * (d / 32) + i / 32]);
    x[(size_t)r * d + i] = (float)(signed char)w[t * d + i] * s;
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

template <bool Q4>
__device__ void q8_0_row_t(const unsigned char* w, const float* x, float* y, int rows, int cols, int row, int lane) {
    const unsigned short* d = wscales<Q4>(w, rows, cols) + (size_t)row * (cols / 32);
    float acc = 0.0f;
    #pragma unroll 4
    for (int c = 4 * lane; c < cols; c += 128) {
        int v = wq4<Q4>(w, cols, row, c);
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
__device__ void q8_0_row(const unsigned char* w, const float* x, float* y, int rows, int cols, int row, int lane) {
    q8_0_row_t<false>(w, x, y, rows, cols, row, lane);
}
// q8_0_matvec over a 4-bit matrix (split_q4_0's layout): each row's arithmetic is q8_0_matvec's on
// the int8 its nibbles unpack to.
extern "C" __global__ void q4_0_matvec(const unsigned char* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row < rows) q8_0_row_t<true>(w, x, y, rows, cols, row, threadIdx.x & 31);
}

// A Q8_0 matrix times B columns of x, row after row in x and y: y[b * rows + row]. One warp per row
// and MM_COLS columns, so a row's weights are read once for all of them; every column's sum is the
// same operations in the same order as q8_0_row's, so each equals q8_0_matvec of that column alone.
#define MM_COLS 8
template <bool Q4>
__device__ __forceinline__ void matmul_t(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int b0 = blockIdx.y * MM_COLS;
    if (row >= rows) return;
    int nb = min(MM_COLS, B - b0);
    const unsigned short* d = wscales<Q4>(w, rows, cols) + (size_t)row * (cols / 32);
    float acc[MM_COLS];
    #pragma unroll
    for (int j = 0; j < MM_COLS; j++) acc[j] = 0.0f;
    #pragma unroll 4
    for (int c = 4 * lane; c < cols; c += 128) {
        int v = wq4<Q4>(w, cols, row, c);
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
extern "C" __global__ void q8_0_matmul(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    matmul_t<false>(w, x, y, rows, cols, B);
}
extern "C" __global__ void q4_0_matmul(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    matmul_t<true>(w, x, y, rows, cols, B);
}

// A Q8_0 matrix times B columns of x for a chunk of a prompt: y[b * rows + row]. A block of 256
// threads owns 64 rows and 64 columns; it steps along the row 32 values at a time — one Q8_0 block,
// one scale — dequantizing that slice of its 64 rows into shared memory beside the 64 columns' slice
// of x, and each thread keeps 4 rows by 4 columns of sums. A row's weights are read once per 64
// columns and a column once per 64 rows. The sums run in another order than q8_0_row's, so a column
// can differ from q8_0_matvec's in its last bits.
#define GM_T 64
#define GM_K 32
// One tile of q8_0_gemm at rows row0.., columns b0..: column b of x is x's row b, or with GATHER its
// row xrow[b]. The values read are the same either way, so a tile's bits are too.
template <bool GATHER, bool Q4 = false>
__device__ __forceinline__ void gemm_tile(const unsigned char* w, const float* x, const int* xrow, float* y, int rows, int cols, int B, int row0, int b0) {
    __shared__ __align__(16) float ws[GM_K][GM_T + 4];
    __shared__ __align__(16) float xs[GM_K][GM_T + 4];
    int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const unsigned short* d = wscales<Q4>(w, rows, cols);
    int nblk = cols / 32;
    // Each thread fetches four 4-wide pieces of the weights and four of x for every slice.
    int pr[4], pc[4];
    bool rok[4], bok[4];
    const float* xr_[4];
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        int idx = t + p * 128;
        pr[p] = idx >> 3;
        pc[p] = (idx & 7) * 4;
        rok[p] = row0 + pr[p] < rows;
        bok[p] = b0 + pr[p] < B;
        size_t xb = GATHER ? (bok[p] ? (size_t)xrow[b0 + pr[p]] : 0) : (size_t)(b0 + pr[p]);
        xr_[p] = x + xb * cols;
    }
    int qv[4];
    unsigned short dv[4];
    float4 xv4[4];
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            size_t row = (size_t)(row0 + pr[p]);
            qv[p] = rok[p] ? wq4<Q4>(w, cols, row, k0 + pc[p]) : 0;
            dv[p] = rok[p] ? d[row * nblk + (k0 >> 5)] : (unsigned short)0;
            xv4[p] = bok[p] ? *(const float4*)(xr_[p] + k0 + pc[p]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            float sc;
            asm("cvt.f32.f16 %0, %1;" : "=f"(sc) : "h"(dv[p]));
            int v = qv[p], r = pr[p], c4 = pc[p];
            ws[c4 + 0][r] = sc * (float)(signed char)v;
            ws[c4 + 1][r] = sc * (float)(signed char)(v >> 8);
            ws[c4 + 2][r] = sc * (float)(signed char)(v >> 16);
            ws[c4 + 3][r] = sc * (float)(signed char)(v >> 24);
            xs[c4 + 0][r] = xv4[p].x;
            xs[c4 + 1][r] = xv4[p].y;
            xs[c4 + 2][r] = xv4[p].z;
            xs[c4 + 3][r] = xv4[p].w;
        }
    };
    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    fetch(0);
    store();
    __syncthreads();
    for (int k0 = 0; k0 < cols; k0 += GM_K) {
        bool more = k0 + GM_K < cols;
        if (more) fetch(k0 + GM_K);
        #pragma unroll 8
        for (int k = 0; k < GM_K; k++) {
            float4 wa = *(const float4*)&ws[k][ty * 8];
            float4 wb = *(const float4*)&ws[k][ty * 8 + 4];
            float4 xv = *(const float4*)&xs[k][tx * 4];
            float wr[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w}, xr[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += wr[i] * xr[j];
        }
        __syncthreads();
        if (more) {
            store();
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = row0 + ty * 8 + i;
        if (row >= rows) continue;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int b = b0 + tx * 4 + j;
            if (b < B) y[(size_t)b * rows + row] = acc[i][j];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) q8_0_gemm(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    gemm_tile<false>(w, x, nullptr, y, rows, cols, B, blockIdx.x * GM_T, blockIdx.y * GM_T);
}
extern "C" __global__ void __launch_bounds__(128) q4_0_gemm(const unsigned char* w, const float* x, float* y, int rows, int cols, int B) {
    gemm_tile<false, true>(w, x, nullptr, y, rows, cols, B, blockIdx.x * GM_T, blockIdx.y * GM_T);
}

// A MoE layer's experts' gate and up, every tile of every expert in one launch: q8_0_gemm's tiles,
// each to the bit of the expert's own launch over its gathered rows. jobs holds 8 per expert: gate,
// up, its row indices into x, its g and its u (n rows of `rows` each), n, its first tile, unused.
// An expert's tiles run gate then up, each column-tile by column-tile over its row-tiles.
template <bool Q4>
__device__ __forceinline__ void gemm_experts_t(const float* x, int cols, int rows, const long long* jobs, int njobs) {
    int t = blockIdx.x, lo = 0, hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (jobs[mid * 8 + 6] <= t) lo = mid; else hi = mid - 1;
    }
    const long long* j = jobs + lo * 8;
    int n = (int)j[5], local = t - (int)j[6];
    int rt = (rows + GM_T - 1) / GM_T, per = rt * ((n + GM_T - 1) / GM_T);
    int up = local / per, rem = local % per;
    const unsigned char* w = (const unsigned char*)j[up];
    float* y = (float*)j[3 + up];
    gemm_tile<true, Q4>(w, x, (const int*)j[2], y, rows, cols, n, (rem % rt) * GM_T, (rem / rt) * GM_T);
}
extern "C" __global__ void __launch_bounds__(128) q8_0_gemm_experts(const float* x, int cols, int rows, const long long* jobs, int njobs) {
    gemm_experts_t<false>(x, cols, rows, jobs, njobs);
}
extern "C" __global__ void __launch_bounds__(128) q4_0_gemm_experts(const float* x, int cols, int rows, const long long* jobs, int njobs) {
    gemm_experts_t<true>(x, cols, rows, jobs, njobs);
}

// A run of experts' down, every tile of every expert in one launch: each tile is q8_0_gemm's over the
// expert's own n contiguous rows of x, so each to the bit of the expert's own launch. jobs holds 6
// per expert: down, its x (n rows of cols), its y (n rows of `rows`), n, its first tile, unused.
template <bool Q4>
__device__ __forceinline__ void gemm_experts_down_t(int cols, int rows, const long long* jobs, int njobs) {
    int t = blockIdx.x, lo = 0, hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (jobs[mid * 6 + 4] <= t) lo = mid; else hi = mid - 1;
    }
    const long long* j = jobs + lo * 6;
    int n = (int)j[3], local = t - (int)j[4];
    int rt = (rows + GM_T - 1) / GM_T;
    // q8_0_gemm's grid: x over row-tiles, y over column-tiles.
    gemm_tile<false, Q4>((const unsigned char*)j[0], (const float*)j[1], nullptr, (float*)j[2], rows, cols, n, (local % rt) * GM_T, (local / rt) * GM_T);
}
extern "C" __global__ void __launch_bounds__(128) q8_0_gemm_experts_down(int cols, int rows, const long long* jobs, int njobs) {
    gemm_experts_down_t<false>(cols, rows, jobs, njobs);
}
// The same over 4-bit experts (split_q4_0's layout): each tile q4_0_gemm's.
extern "C" __global__ void __launch_bounds__(128) q4_0_gemm_experts_down(int cols, int rows, const long long* jobs, int njobs) {
    gemm_experts_down_t<true>(cols, rows, jobs, njobs);
}

// One warp per row of an F32 matrix. blockIdx.y is a column of a chunk: x and y its blockIdx.y-th.
extern "C" __global__ void f32_matvec(const float* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    x += (size_t)blockIdx.y * cols;
    y += (size_t)blockIdx.y * rows;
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
    float r = LX_RSQRT(s / (float)n + eps);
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

// qwen3::exp_less's expf on one float: glibc's e_expf.c step for step in double, every step fused as
// the host's EXPF_CONTRACT = 31 has it, rounded once to float. Below glibc's underflow bound it is 0.
// Only ever given x - max, so x <= 0 and the overflow side never arises.
__constant__ unsigned long long EXP2F_T[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull, 0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull, 0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull, 0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull, 0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};
__device__ float expf_glibc(float x) {
    if (x < -0x1.9fe368p6f) return 0.0f;
    const double inv = __longlong_as_double(0x3ff71547652b82feLL) * 32.0;
    const double shift = __longlong_as_double(0x4338000000000000LL);
    const double c0 = __longlong_as_double(0x3fac6af84b912394LL) / 32768.0;
    const double c1 = __longlong_as_double(0x3fcebfce50fac4f3LL) / 1024.0;
    const double c2 = __longlong_as_double(0x3fe62e42ff0c52d6LL) / 32.0;
    double xd = (double)x;
    double kd = __fma_rn(inv, xd, shift);
    unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd = __dsub_rn(kd, shift);
    double r = __fma_rn(inv, xd, -kd);
    double s = __longlong_as_double((long long)(EXP2F_T[ki & 31] + (ki << 47)));
    double z = __fma_rn(c0, r, c1);
    double r2 = __dmul_rn(r, r);
    double y = __fma_rn(c2, r, 1.0);
    y = __fma_rn(z, r2, y);
    return __double2float_rn(__dmul_rn(y, s));
}

// G24's pruning (REAP, --warp level 7): row blockIdx.x of `scores` (ne each) has the layer's `nd`
// dropped experts `drop` set to -inf, as qwen3::Moe::mask does, so moe_route never chooses them.
extern "C" __global__ void mask_experts(float* scores, int ne, const int* drop, int nd) {
    const float ninf = __int_as_float(0xff800000);
    for (int i = threadIdx.x; i < nd; i += blockDim.x) scores[(size_t)blockIdx.x * ne + drop[i]] = ninf;
}

// A MoE router on the card, to qwen3::route's bits: row blockIdx.x of logits (ne scores, ne floats of
// dynamic shared memory) to its k experts, best first, and their weights. Softmax over every score
// (the max, expf of each less it, their sum in index order, each divided by it), then the k largest,
// the lower index first on a tie, each divided by their sum in that order.
extern "C" __global__ void moe_route(const float* logits, int ne, int k, int* ids, float* w) {
    extern __shared__ float p[];
    __shared__ float shared_v;
    __shared__ float chosen_w[32];
    const float ninf = __int_as_float(0xff800000);
    const float* x = logits + (size_t)blockIdx.x * ne;
    float v = ninf;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < ne; i += blockDim.x)
        if (am_better(x[i], i, v, idx)) { v = x[i]; idx = i; }
    am_block(v, idx);
    if (threadIdx.x == 0) shared_v = v;
    __syncthreads();
    const float m = shared_v;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) p[i] = expf_glibc(__fsub_rn(x[i], m));
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < ne; i++) sum = __fadd_rn(sum, p[i]);
        shared_v = sum;
    }
    __syncthreads();
    const float sum = shared_v;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) p[i] = __fdiv_rn(p[i], sum);
    __syncthreads();
    for (int j = 0; j < k; j++) {
        v = ninf;
        idx = 0x7fffffff;
        for (int i = threadIdx.x; i < ne; i += blockDim.x)
            if (am_better(p[i], i, v, idx)) { v = p[i]; idx = i; }
        am_block(v, idx);
        if (threadIdx.x == 0) {
            ids[blockIdx.x * k + j] = idx;
            chosen_w[j] = v;
            p[idx] = ninf;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int j = 0; j < k; j++) s = __fadd_rn(s, chosen_w[j]);
        for (int j = 0; j < k; j++) w[blockIdx.x * k + j] = __fdiv_rn(chosen_w[j], s);
    }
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
    float r = LX_RSQRT(s / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = x[i] * r * w[i];
}

// G19 (warp level 4): add_rmsnorm, its h rounded for the fast prompt at a static scale s (act.clip's
// amax / 127) into tq's row, clamped to [-127, 127], and t[row] = s: q8_tokens' format, with no
// search for the row's maximum and no f32 h written.
extern "C" __global__ void add_rmsnorm_tokens(float* x, const float* h, const float* w, int n, float eps, float s, unsigned char* tq, float* t) {
    __shared__ float red[32];
    x += (size_t)blockIdx.x * n;
    h += (size_t)blockIdx.x * n;
    signed char* q = (signed char*)tq + (size_t)blockIdx.x * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float a = x[i] + h[i]; x[i] = a; sum += a * a; }
    sum = block_sum(sum, red);
    float r = 1.0f / sqrtf(sum / (float)n + eps);
    float inv = 1.0f / s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i] * r * w[i];
        q[i] = (signed char)min(127, max(-127, __float2int_rn(v * inv)));
    }
    if (threadIdx.x == 0) t[blockIdx.x] = s;
}

// Value i, held by a lane, rounded to int8 with its warp's 32 values as one Q8_0 block, scale
// amax / 127, as quant_q8 rounds them: the lanes hold values 32k..32k+31 in order, lane 0 the first,
// and all 32 are active.
__device__ __forceinline__ void q8_lane(float v, signed char* q, float* dq, size_t i) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float s = a / 127.0f;
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    q[i] = (signed char)__float2int_rn(v * inv);
    if ((threadIdx.x & 31) == 0) dq[i / 32] = s;
}

// add_rmsnorm that writes only h rounded to int8, for the next matmuls: n a multiple of 32. h is read
// as the addend and left holding it; nothing after the rounding reads the f32 norm.
extern "C" __global__ void add_rmsnorm_q8(float* x, const float* h, const float* w, int n, float eps, signed char* q, float* dq) {
    __shared__ float red[32];
    size_t row = (size_t)blockIdx.x * n;
    x += row;
    h += row;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float a = x[i] + h[i]; x[i] = a; s += a * a; }
    s = block_sum(s, red);
    float r = LX_RSQRT(s / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i] * r * w[i];
        q8_lane(v, q, dq, row + i);
    }
}
// add_rmsnorm_q8 for n at most 1024 in 256 threads, to its bits: thread t holds values t, t + 256,
// t + 512 and t + 768, so each warp still sums whole 32s by the shuffle-down tree, and the 32 sums (0
// past n) are folded by block_sum's second tree over 1024 threads' warps, in the same order.
extern "C" __global__ void __launch_bounds__(256) add_rmsnorm_q8w(float* x, const float* h, const float* w, int n, float eps, signed char* q, float* dq) {
    __shared__ float red[32];
    size_t row = (size_t)blockIdx.x * n;
    x += row;
    h += row;
    int t = threadIdx.x, lane = t & 31;
    float a[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = t + 256 * j;
        float s = 0.0f;
        if (i < n) { a[j] = x[i] + h[i]; x[i] = a[j]; s = a[j] * a[j]; }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) red[(t >> 5) + 8 * j] = s;
    }
    __syncthreads();
    if (t < 32) {
        float s = red[lane];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) red[0] = s;
    }
    __syncthreads();
    float r = LX_RSQRT(red[0] / (float)n + eps);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = t + 256 * j;
        if (i < n) q8_lane(a[j] * r * w[i], q, dq, row + i);
    }
}

// The position is read from device memory, here and below, so a captured graph replays every token.

// The KV cache holds f16 by default (C = unsigned short, the f16's bits), or f32 under --kv-f32. kv_ld reads
// one value as f32; kv_ld4 four neighbouring ones, 16 bytes of f32 or 8 of f16, from an index that
// is a multiple of 4; kv_st stores one, an f16 rounded to nearest even. Every kernel that reads a
// cache reads it through these, so a chunk and a token at a time see the same values.
__device__ __forceinline__ float kv_ld(const float* c, size_t i) { return c[i]; }
__device__ __forceinline__ float kv_ld(const unsigned short* c, size_t i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(c[i]));
    return f;
}
__device__ __forceinline__ float4 kv_ld4(const float* c, size_t i) { return *(const float4*)&c[i]; }
__device__ __forceinline__ float4 kv_ld4(const unsigned short* c, size_t i) {
    uint2 u = *(const uint2*)&c[i];
    unsigned short a = (unsigned short)(u.x & 0xffffu), b = (unsigned short)(u.x >> 16);
    unsigned short e = (unsigned short)(u.y & 0xffffu), g = (unsigned short)(u.y >> 16);
    float4 r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r.x) : "h"(a));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r.y) : "h"(b));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r.z) : "h"(e));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r.w) : "h"(g));
    return r;
}
__device__ __forceinline__ void kv_st(float* c, size_t i, float v) { c[i] = v; }
__device__ __forceinline__ void kv_st(unsigned short* c, size_t i, float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    c[i] = h;
}

// NeoX RoPE's pair i of hd at pos: (x0, x1) turned to (y0, y1). The one definition of the rotation,
// so every kernel that rotates a head gives the same bits.
__device__ __forceinline__ void rope_pair(int i, int hd, int pos, float theta, float yfs, float ylo, float yhi, float yms,
                                          float x0, float x1, float* y0, float* y1) {
    float freq = powf(theta, -((float)(2 * i)) / (float)hd);
    // YaRN (yfs, the frequency scale, is 0 when off): the same ramp as qwen3.rs's Yarn::freq.
    if (yfs != 0.0f) {
        float y = ((float)i - ylo) / fmaxf(0.001f, yhi - ylo);
        float keep = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        freq = freq * yfs * (1.0f - keep) + freq * keep;
    }
    float sn, cs;
    sincosf((float)pos * freq, &sn, &cs);
    if (yfs != 0.0f) { sn *= yms; cs *= yms; }
    *y0 = x0 * cs - x1 * sn;
    *y1 = x0 * sn + x1 * cs;
}

// One head, hd threads: RMSNorm with w, then NeoX RoPE at pos, written to h and, when `also` is not
// null, to `also` as well.
template <typename C>
__device__ void head_norm_rope(float* h, C* also, const float* w, int hd, int pos, float theta, float eps,
                               float yfs, float ylo, float yhi, float yms) {
    __shared__ float red[32];
    __shared__ float buf[256];
    int i = threadIdx.x;
    float a = h[i];
    float s = block_sum(a * a, red);
    float r = LX_RSQRT(s / (float)hd + eps);
    buf[i] = a * r * w[i];
    __syncthreads();
    int half = hd / 2;
    if (i < half) {
        float y0, y1;
        rope_pair(i, hd, pos, theta, yfs, ylo, yhi, yms, buf[i], buf[i + half], &y0, &y1);
        h[i] = y0;
        h[i + half] = y1;
        if (also) { kv_st(also, i, y0); kv_st(also, i + half, y1); }
    }
}

// One launch per layer, nh + nkv blocks of hd threads: the query heads are normed and rotated in
// place; each KV head's k is normed and rotated into the cache at *posp, and its v copied beside it.
// blockIdx.y is a row of a chunk: position *posp + y, its q, k and v the y-th row of each.
template <typename C>
__device__ __forceinline__ void qk_rope_store_t(float* q, float* k, const float* v, const float* qw, const float* kw,
                                                C* kc, C* vc, int nh, int hd, const int* posp, float theta, float eps,
                                                float yfs, float ylo, float yhi, float yms) {
    int pos = *posp + blockIdx.y;
    int b = blockIdx.x;
    int kvd = (gridDim.x - nh) * hd;
    q += (size_t)blockIdx.y * nh * hd;
    k += (size_t)blockIdx.y * kvd;
    v += (size_t)blockIdx.y * kvd;
    if (b < nh) { head_norm_rope(q + b * hd, (C*)0, qw, hd, pos, theta, eps, yfs, ylo, yhi, yms); return; }
    int kh = b - nh;
    C* kcs = kc + (size_t)pos * kvd + kh * hd;
    head_norm_rope(k + kh * hd, kcs, kw, hd, pos, theta, eps, yfs, ylo, yhi, yms);
    kv_st(vc, (size_t)pos * kvd + kh * hd + threadIdx.x, v[kh * hd + threadIdx.x]);
}
extern "C" __global__ void qk_rope_store(float* q, float* k, const float* v, const float* qw, const float* kw,
                                         float* kc, float* vc, int nh, int hd, const int* posp, float theta, float eps,
                                         float yfs, float ylo, float yhi, float yms) {
    qk_rope_store_t(q, k, v, qw, kw, kc, vc, nh, hd, posp, theta, eps, yfs, ylo, yhi, yms);
}
extern "C" __global__ void qk_rope_store_h(float* q, float* k, const float* v, const float* qw, const float* kw,
                                           unsigned short* kc, unsigned short* vc, int nh, int hd, const int* posp, float theta, float eps,
                                           float yfs, float ylo, float yhi, float yms) {
    qk_rope_store_t(q, k, v, qw, kw, kc, vc, nh, hd, posp, theta, eps, yfs, ylo, yhi, yms);
}
// qk_rope_store for heads 128 wide, a warp a head and four to a block of 128 threads, with no shared
// memory and no barrier: lane l holds dimensions l, l + 32, l + 64 and l + 96, so both of its rotation
// pairs are its own. block_sum's order is kept: each 32's shuffle-down tree, then (r0 + r2) + (r1 + r3),
// which is what its second tree makes of four warps' sums. Grid: (heads / 4, rows). With RQ, each
// query head is then turned and rounded to int8 as queries_q8 does, into qq and qd at (row * nh + head).
template <typename C, bool RQ = false>
__device__ __forceinline__ void qk_rope_store_wt(float* q, float* k, const float* v, const float* qw, const float* kw,
                                                 C* kc, C* vc, int nh, const int* posp, float theta, float eps,
                                                 float yfs, float ylo, float yhi, float yms, int nkv,
                                                 signed char* qq = nullptr, float* qd = nullptr, float hs = 0.0f) {
    const int hd = 128;
    int lane = threadIdx.x & 31, head = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (head >= nh + nkv) return;
    int pos = *posp + blockIdx.y, kvd = nkv * hd, kh = head - nh;
    float* h;
    const float* w;
    if (head < nh) {
        h = q + (size_t)blockIdx.y * nh * hd + head * hd;
        w = qw;
    } else {
        h = k + (size_t)blockIdx.y * kvd + kh * hd;
        w = kw;
    }
    float a[4], r[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        a[j] = h[j * 32 + lane];
        r[j] = a[j] * a[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) r[j] += __shfl_down_sync(0xffffffffu, r[j], o);
    }
    float s = __shfl_sync(0xffffffffu, (r[0] + r[2]) + (r[1] + r[3]), 0);
    float rs = LX_RSQRT(s / (float)hd + eps);
    float x[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) x[j] = a[j] * rs * w[j * 32 + lane];
    C* also = head < nh ? (C*)0 : kc + (size_t)pos * kvd + kh * hd;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        int i = lane + 32 * p;
        float y0, y1;
        rope_pair(i, hd, pos, theta, yfs, ylo, yhi, yms, x[p], x[p + 2], &y0, &y1);
        h[i] = y0;
        h[i + 64] = y1;
        if (also) { kv_st(also, i, y0); kv_st(also, i + 64, y1); }
    }
    if (RQ && head < nh) {
        // The warp's own writes, read back four adjacent dimensions a lane: queries_q8's layout.
        __syncwarp();
        float4 t = *(const float4*)&h[4 * lane];
        float u[4] = {t.x, t.y, t.z, t.w};
        turn_head(u, lane, hs);
        size_t at = (size_t)blockIdx.y * nh + head;
        round_head(u, qq + at * 128, qd + at, lane);
        return;
    }
    if (head >= nh) {
        const float* vr = v + (size_t)blockIdx.y * kvd + kh * hd;
        #pragma unroll
        for (int j = 0; j < 4; j++) kv_st(vc, (size_t)pos * kvd + kh * hd + j * 32 + lane, vr[j * 32 + lane]);
    }
}
extern "C" __global__ void __launch_bounds__(128) qk_rope_store_w(float* q, float* k, const float* v, const float* qw, const float* kw,
                                           float* kc, float* vc, int nh, int hd, const int* posp, float theta, float eps,
                                           float yfs, float ylo, float yhi, float yms, int nkv) {
    qk_rope_store_wt(q, k, v, qw, kw, kc, vc, nh, posp, theta, eps, yfs, ylo, yhi, yms, nkv);
}
extern "C" __global__ void __launch_bounds__(128) qk_rope_store_hw(float* q, float* k, const float* v, const float* qw, const float* kw,
                                            unsigned short* kc, unsigned short* vc, int nh, int hd, const int* posp, float theta, float eps,
                                            float yfs, float ylo, float yhi, float yms, int nkv) {
    qk_rope_store_wt(q, k, v, qw, kw, kc, vc, nh, posp, theta, eps, yfs, ylo, yhi, yms, nkv);
}
extern "C" __global__ void __launch_bounds__(128) qk_rope_store_hwq(float* q, float* k, const float* v, const float* qw, const float* kw,
                                            unsigned short* kc, unsigned short* vc, int nh, int hd, const int* posp, float theta, float eps,
                                            float yfs, float ylo, float yhi, float yms, int nkv, signed char* qq, float* qd, float hs) {
    qk_rope_store_wt<unsigned short, true>(q, k, v, qw, kw, kc, vc, nh, posp, theta, eps, yfs, ylo, yhi, yms, nkv, qq, qd, hs);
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
#define ATT_KS 136
#define ATT_SHORT 1024
__device__ __forceinline__ int att_run(int n) { return n <= ATT_SHORT ? ATT_RUN_SHORT : ATT_RUN_LONG; }

// S runs are launched, enough for the whole cache; a run starting past the position has nothing to
// do. blockIdx.z is a row of a chunk: position *posp + z, its query the z-th row of q, its runs the
// z-th nh * S of part.
template <typename C>
__device__ __forceinline__ void attn_partial_t(float* part, const float* q, const C* kc, const C* vc,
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
        const C* k = kc + (size_t)(t0 + t) * kvd + kvh * hd;
        float kr[8];
        for (int i = 0; i < 8; i++) kr[i] = (lane + 32 * i < hd) ? kv_ld(k, lane + 32 * i) : 0.0f;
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
        for (int t = 0; t < L; t++) { float e = LX_EXP(sc[j][t] - m); sc[j][t] = e; l = l + e; }
        ml[j][0] = m;
        ml[j][1] = l;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < G * hd; o += blockDim.x) {
        int j = o / hd, d = o % hd;
        float a = 0.0f;
        for (int t = 0; t < L; t++) a = fmaf(sc[j][t], kv_ld(vc, (size_t)(t0 + t) * kvd + kvh * hd + d), a);
        float* p = part + ((size_t)(kvh * G + j) * S + s) * (hd + 2);
        p[2 + d] = a;
        if (d == 0) { p[0] = ml[j][0]; p[1] = ml[j][1]; }
    }
}
extern "C" __global__ void attn_partial(float* part, const float* q, const float* kc, const float* vc,
                                        int nh, int nkv, int hd, const int* posp, float scale, int S) {
    attn_partial_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S);
}
// attn_partial_t's arithmetic to the bit, for an f16 cache, heads of 128, G <= 8 and 256 threads: the
// run's K and V rows come into shared at its start, 16 bytes a load and every load of a thread issued
// before any is used, so the cache streams instead of waiting a row at a time; a warp scores its
// positions against all G heads at once; and a thread sums one dimension of V for heads jh, jh + 2,
// ..., as attn_partial_t's stride of 256 hands them out, each value of V read from shared once.
// BS-14: where kslots is not null, rows of the first `packed` tiles whose slot is packed come from
// the slots instead (kvp_read8), the same bits.

// BS-14's slot of a full tile of 64 positions by one 128-wide KV head (kv_pack::to_slot's bytes).
#define KVP_ROWS_AT 128
#define KVP_COUNT_AT 256
#define KVP_WORDS_AT 272
#define KVP_ESCAPES_AT (KVP_WORDS_AT + 64 * 128 / 16 * 7 * 4)
#define KVP_ROOM 384
#define KVP_SLOT (KVP_ESCAPES_AT + 2 * KVP_ROOM)
// The f16 bits of columns cc..cc+7 of row r of a packed slot, as one 16-byte load would give them.
// Every lane of the warp calls it (the escape index is a scan across the 16 lanes of a row's
// half-warp); only lanes with `pk` read the slot, and only their result is meant.
__device__ __forceinline__ uint4 kvp_read8(const unsigned char* slot, int r, int cc, bool pk) {
    unsigned short code[8];
    int ne = 0;
    if (pk) {
        const unsigned* words = (const unsigned*)(slot + KVP_WORDS_AT);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int idx = r * 128 + cc + k, bit = 14 * (idx & 15), w = (idx >> 4) * 7 + (bit >> 5), s = bit & 31;
            unsigned v = words[w] >> s;
            if (s > 18) v |= words[w + 1] << (32 - s);
            code[k] = (unsigned short)(v & 0x3fffu);
            ne += ((code[k] >> 10) & 7) == 7;
        }
    }
    int x = ne, lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, x, d, 16);
        if ((lane & 15) >= d) x += y;
    }
    unsigned short out[8];
    if (pk) {
        int e = ((const unsigned short*)(slot + KVP_ROWS_AT))[r] + x - ne;
        const unsigned short* esc = (const unsigned short*)(slot + KVP_ESCAPES_AT);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            unsigned off = (code[k] >> 10) & 7;
            out[k] = off == 7 ? esc[e++] : (unsigned short)((code[k] >> 13) << 15 | (slot[cc + k] + off) << 10 | (code[k] & 0x3ffu));
        }
    }
    uint4 v4;
    v4.x = pk ? (unsigned)out[0] | (unsigned)out[1] << 16 : 0u;
    v4.y = pk ? (unsigned)out[2] | (unsigned)out[3] << 16 : 0u;
    v4.z = pk ? (unsigned)out[4] | (unsigned)out[5] << 16 : 0u;
    v4.w = pk ? (unsigned)out[6] | (unsigned)out[7] << 16 : 0u;
    return v4;
}
__device__ __forceinline__ void attn_partial_h128(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                  int nh, int nkv, const int* posp, float scale, int S,
                                                  const unsigned char* kslots = nullptr, const unsigned char* vslots = nullptr, int packed = 0) {
    // One buffer for the run's K, then its V: K is read only before the scores' barrier and V only
    // after it, so the block needs 16 KB for rows, not 32, and more blocks fit an SM.
    // A row of K or V is ATT_KS halves apart: 272 bytes, so the 8 rows a quarter-warp reads 16
    // bytes of land on 8 different groups of 4 banks.
    __shared__ __align__(16) unsigned short kv[ATT_RUN_LONG * ATT_KS];
    __shared__ __align__(16) float qs[8][128];
    unsigned short* ks = kv;
    unsigned short* vs = kv;
    __shared__ float sc[8][ATT_RUN_LONG];
    __shared__ float ml[8][2];
    const int hd = 128;
    int kvh = blockIdx.x, s = blockIdx.y, G = nh / nkv, kvd = nkv * hd, n = *posp + blockIdx.z + 1;
    q += (size_t)blockIdx.z * nh * hd;
    part += (size_t)blockIdx.z * nh * S * (hd + 2);
    int R = att_run(n), t0 = s * R;
    if (t0 >= n) return;
    int L = min(n, t0 + R) - t0;
    // A row is 16 loads of 16 bytes; ATT_RUN_LONG rows are 4 a thread for K and 4 for V.
    uint4 kr4[4], vr4[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = threadIdx.x + 256 * u, t = i >> 4;
        if (kslots) {
            // A tile's slot is read where it is below `packed` and packed; else the f16 row.
            int p = t0 + t, T = p >> 6;
            bool in = t < L && T < packed;
            const unsigned char* ksl = in ? kslots + ((size_t)T * nkv + kvh) * KVP_SLOT : nullptr;
            const unsigned char* vsl = in ? vslots + ((size_t)T * nkv + kvh) * KVP_SLOT : nullptr;
            bool kp = in && ((const unsigned short*)(ksl + KVP_COUNT_AT))[1] != 0;
            bool vp = in && ((const unsigned short*)(vsl + KVP_COUNT_AT))[1] != 0;
            uint4 kx = kvp_read8(ksl, p & 63, (i & 15) * 8, kp);
            uint4 vx = kvp_read8(vsl, p & 63, (i & 15) * 8, vp);
            if (t < L) {
                size_t o = (size_t)p * kvd + kvh * hd + (i & 15) * 8;
                kr4[u] = kp ? kx : *(const uint4*)&kc[o];
                vr4[u] = vp ? vx : *(const uint4*)&vc[o];
            }
        } else if (t < L) {
            size_t o = (size_t)(t0 + t) * kvd + kvh * hd + (i & 15) * 8;
            kr4[u] = *(const uint4*)&kc[o];
            vr4[u] = *(const uint4*)&vc[o];
        }
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = threadIdx.x + 256 * u, j = i >> 7;
        qs[j][i & 127] = j < G ? q[(kvh * G + j) * hd + (i & 127)] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = threadIdx.x + 256 * u;
        if ((i >> 4) < L) ((uint4*)ks)[(i >> 4) * (ATT_KS / 8) + (i & 15)] = kr4[u];
    }
    __syncthreads();
    // Warp w scores head w, a position a lane. Partial l is lane l's sum in a warp-wide score,
    // fmaf over dimensions l, l + 32, l + 64, l + 96 in that order; the 31 adds pair them as the
    // shuffle tree does (offsets 16, 8, 4, 2, 1), so each score keeps its bits.
    if (w < G)
        for (int h = 0; h < ATT_RUN_LONG / 32; h++) {
            int t = h * 32 + lane;
            if (t >= L) break;
            float pl[32];
#pragma unroll
            for (int l = 0; l < 32; l++) pl[l] = 0.0f;
#pragma unroll 1
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    uint4 k4 = ((const uint4*)ks)[t * (ATT_KS / 8) + 4 * i + c];
                    const unsigned short* kh = (const unsigned short*)&k4;
                    float4 qa = *(const float4*)&qs[w][32 * i + 8 * c], qb = *(const float4*)&qs[w][32 * i + 8 * c + 4];
                    pl[8 * c + 0] = fmaf(qa.x, kv_ld(kh, 0), pl[8 * c + 0]);
                    pl[8 * c + 1] = fmaf(qa.y, kv_ld(kh, 1), pl[8 * c + 1]);
                    pl[8 * c + 2] = fmaf(qa.z, kv_ld(kh, 2), pl[8 * c + 2]);
                    pl[8 * c + 3] = fmaf(qa.w, kv_ld(kh, 3), pl[8 * c + 3]);
                    pl[8 * c + 4] = fmaf(qb.x, kv_ld(kh, 4), pl[8 * c + 4]);
                    pl[8 * c + 5] = fmaf(qb.y, kv_ld(kh, 5), pl[8 * c + 5]);
                    pl[8 * c + 6] = fmaf(qb.z, kv_ld(kh, 6), pl[8 * c + 6]);
                    pl[8 * c + 7] = fmaf(qb.w, kv_ld(kh, 7), pl[8 * c + 7]);
                }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int l = 0; l < o; l++) pl[l] = pl[l] + pl[l + o];
            sc[w][t] = pl[0] * scale;
        }
    // The same warp's softmax over head w: a max is the same in any order, each exp is its own, and
    // lane 0 adds them in position order as one thread did.
    if (w < G) {
        __syncwarp();
        float s0 = lane < L ? sc[w][lane] : -3.0e38f, s1 = lane + 32 < L ? sc[w][lane + 32] : -3.0e38f;
        float m = fmaxf(s0, s1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane < L) sc[w][lane] = LX_EXP(s0 - m);
        if (lane + 32 < L) sc[w][lane + 32] = LX_EXP(s1 - m);
        __syncwarp();
        if (lane == 0) {
            float l = 0.0f;
            for (int t = 0; t < L; t++) l = l + sc[w][t];
            ml[w][0] = m;
            ml[w][1] = l;
        }
    }
    __syncthreads();
    // Every warp is past its last K read: the run's V goes where its K was.
#pragma unroll
    for (int u = 0; u < 4; u++) {
        int i = threadIdx.x + 256 * u;
        if ((i >> 4) < L) ((uint4*)vs)[(i >> 4) * (ATT_KS / 8) + (i & 15)] = vr4[u];
    }
    __syncthreads();
    int d = threadIdx.x & 127, jh = threadIdx.x >> 7;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < L; t++) {
        float v = kv_ld(vs, t * ATT_KS + d);
#pragma unroll
        for (int u = 0; u < 4; u++)
            if (jh + 2 * u < G) a[u] = fmaf(sc[jh + 2 * u][t], v, a[u]);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
        int j = jh + 2 * u;
        if (j < G) {
            float* p = part + ((size_t)(kvh * G + j) * S + s) * (hd + 2);
            p[2 + d] = a[u];
            if (d == 0) { p[0] = ml[j][0]; p[1] = ml[j][1]; }
        }
    }
}
// Heads of 128, G = nh / nkv <= 8, blocks of 256 (partial_h_fits): attn_partial_h128 alone, so the
// block's static shared is that path's and not also attn_partial_t's. Any other f16 shape takes
// attn_partial_ht.
extern "C" __global__ void __launch_bounds__(256, 3) attn_partial_h(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                          int nh, int nkv, int hd, const int* posp, float scale, int S) {
    attn_partial_h128(part, q, kc, vc, nh, nkv, posp, scale, S);
}
extern "C" __global__ void attn_partial_ht(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                           int nh, int nkv, int hd, const int* posp, float scale, int S) {
    attn_partial_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S);
}

// A chunk's attention for hd == 128, its B rows at positions *posp.., written to att directly: one
// block per (KV head, 64 query vectors), walking the cache in tiles of 64 positions with a running
// max and sum. Query vector g is head kvh*G + g%G of row g/G. Thread (ty, tx) holds queries 4ty..4ty+3
// against positions tx + 16j, and their output dimensions tx + 16j. Its sums run in another order
// than attn_partial's, so its bits are not decode's.
template <typename C>
__device__ __forceinline__ void attn_flash_t(float* att, const float* q, const C* kc, const C* vc,
                                             int nh, int nkv, const int* posp, float scale, int B) {
    // Qs[128][64]: the block's 64 query vectors, read from q once; then Ks[32][68] for a slice of 32
    // dimensions, or Vs[16][128] and Ps[16][68] for a quarter of a tile, in the 12.25 KiB after them.
    __shared__ __align__(16) float sh[128 * 64 + 16 * 128 + 16 * 68];
    float *Qs = sh, *Ks = sh + 128 * 64, *Vs = sh + 128 * 64, *Ps = Vs + 16 * 128;
    const int hd = 128;
    int kvh = blockIdx.x, G = nh / nkv, kvd = nkv * hd, p0 = *posp;
    int g0 = blockIdx.y * 64, ng = B * G;
    int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    int top = p0 + (min(g0 + 64, ng) - 1) / G + 1;
    int qpos[4];
    float m[4], l[4], o[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int g = g0 + 4 * ty + i;
        qpos[i] = g < ng ? p0 + g / G : -1;
        m[i] = -3.0e38f;
        l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) o[i][j] = 0.0f;
    }
#pragma unroll 4
    for (int u = 0; u < 32; u++) {
        int i = tid + 256 * u, r = i >> 7, d = i & 127, g = g0 + r;
        Qs[d * 64 + r] = g < ng ? q[((size_t)(g / G) * nh + kvh * G + g % G) * hd + d] : 0.0f;
    }
    for (int t0 = 0; t0 < top; t0 += 64) {
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.0f;
        for (int d0 = 0; d0 < hd; d0 += 32) {
            __syncthreads();
            // Ks[32][68], positions x, x+16, x+32, x+48 side by side at 4x: the four a thread scores
            // come in one 16-byte read. Thread (dd, x) stores one such run of four.
#pragma unroll
            for (int u = 0; u < 2; u++) {
                int dd = tid & 31, x = (tid >> 5) + 8 * u;
                float k4[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int t = t0 + x + 16 * j;
                    k4[j] = t < top ? kv_ld(kc, (size_t)t * kvd + kvh * hd + d0 + dd) : 0.0f;
                }
                *(float4*)&Ks[dd * 68 + 4 * x] = make_float4(k4[0], k4[1], k4[2], k4[3]);
            }
            __syncthreads();
#pragma unroll 8
            for (int dd = 0; dd < 32; dd++) {
                float4 qv = *(const float4*)&Qs[(d0 + dd) * 64 + 4 * ty];
                float4 k4 = *(const float4*)&Ks[dd * 68 + 4 * tx];
                float qa[4] = {qv.x, qv.y, qv.z, qv.w}, kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) s[i][j] = fmaf(qa[i], kv[j], s[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float mx = m[i];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int t = t0 + tx + 16 * j;
                s[i][j] = t <= qpos[i] ? s[i][j] * scale : -3.0e38f;
                mx = fmaxf(mx, s[i][j]);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            float alpha = LX_EXP(m[i] - mx), sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = LX_EXP(s[i][j] - mx);
                s[i][j] = p;
                sum += p;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            l[i] = l[i] * alpha + sum;
            m[i] = mx;
#pragma unroll
            for (int j = 0; j < 8; j++) o[i][j] *= alpha;
        }
        // Quarter h of the tile is positions 16h + r, whose probabilities thread (ty, r) holds as
        // s[.][h]: each thread stores its four in Ps once, and every thread reads a position's four
        // for its queries in one 16-byte read. The values themselves pass, so every product and its
        // order are main's. Rows 68 apart: a quarter-warp's stores fall in distinct banks.
#pragma unroll
        for (int h = 0; h < 4; h++) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < 2; u++) {
                int i = tid + 256 * u, r = i >> 5, d4 = (i & 31) * 4, t = t0 + 16 * h + r;
                *(float4*)&Vs[r * 128 + d4] = t < top ? kv_ld4(vc, (size_t)t * kvd + kvh * hd + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            *(float4*)&Ps[tx * 68 + 4 * ty] = make_float4(s[0][h], s[1][h], s[2][h], s[3][h]);
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 16; r++) {
                float p[4], v[8];
                float4 pv = *(const float4*)&Ps[r * 68 + 4 * ty];
                p[0] = pv.x, p[1] = pv.y, p[2] = pv.z, p[3] = pv.w;
                // Output dimensions 4tx..4tx+3 and 64+4tx..64+4tx+3: two 16-byte reads of V a
                // position. No sum crosses threads here, so which thread owns a dimension is free.
                float4 va = *(const float4*)&Vs[r * 128 + 4 * tx], vb = *(const float4*)&Vs[r * 128 + 64 + 4 * tx];
                v[0] = va.x, v[1] = va.y, v[2] = va.z, v[3] = va.w, v[4] = vb.x, v[5] = vb.y, v[6] = vb.z, v[7] = vb.w;
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 8; j++) o[i][j] = fmaf(p[i], v[j], o[i][j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int g = g0 + 4 * ty + i;
        if (g < ng) {
            float* out = att + ((size_t)(g / G) * nh + kvh * G + g % G) * hd;
#pragma unroll
            for (int j = 0; j < 8; j++) out[(j >> 2) * 64 + 4 * tx + (j & 3)] = o[i][j] / l[i];
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 2) attn_flash(float* att, const float* q, const float* kc, const float* vc,
                                                             int nh, int nkv, const int* posp, float scale, int B) {
    attn_flash_t(att, q, kc, vc, nh, nkv, posp, scale, B);
}
extern "C" __global__ void __launch_bounds__(256, 2) attn_flash_h(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                               int nh, int nkv, const int* posp, float scale, int B) {
    attn_flash_t(att, q, kc, vc, nh, nkv, posp, scale, B);
}

// A chunk's attention for hd <= 128 and a multiple of 4, over its rows z0 .. z0 + B, whose runs are all R long: one block
// per (KV head, run, group of ROWS_QN query vectors), the run's K and then its V held in shared
// memory once for every query of the group. Query vector g is head kvh*G + g%G of row z0 + g/G.
// A thread scores two queries against two positions at once, so each value it reads from shared
// memory feeds two products; it folds each score's 32 lane sums depth first in the order the
// shuffle tree adds them (leaf k is lane BREV5(k), and the tree adds neighbours), so every partial
// is attn_partial's bits.
// Part rows are counted from pz, so a chunk can attend in slices, each with a part of its own.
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
template <typename C>
__device__ __forceinline__ void rows_read(float4* r, const C* c, int t0, int Lmax, int R, int hd, int kvd, int kvh) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
        int i = 4 * (threadIdx.x + 256 * u), t = i / hd, d = i % hd;
        r[u] = t < Lmax && t < R ? kv_ld4(c, (size_t)(t0 + t) * kvd + kvh * hd + d) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
template <typename C>
__device__ __forceinline__ void attn_rows_t(float* part, const float* q, const C* kc, const C* vc,
                                            int nh, int nkv, int hd, const int* posp, float scale, int S,
                                            int z0, int B, int R, int pz) {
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
        float* p = part + (size_t)(z0 - pz + g / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + g % G) * S + s) * (hd + 2);
        float m = -3.0e38f, l = 0.0f;
        for (int t = 0; t < L; t++) m = fmaxf(m, sc[li][t]);
        for (int t = 0; t < L; t++) { float e = LX_EXP(sc[li][t] - m); sc[li][t] = e; l = l + e; }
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
    float* pa = part + (size_t)(z0 - pz + (g0 + a) / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + (g0 + a) % G) * S + s) * (hd + 2);
    float* pb = part + (size_t)(z0 - pz + (g0 + b) / G) * nh * S * (hd + 2) + ((size_t)(kvh * G + (g0 + b) % G) * S + s) * (hd + 2);
#pragma unroll
    for (int m = 0; m < 4; m++) {
        int d = lane + 32 * m;
        if (d < hd) {
            if (La > 0) pa[2 + d] = oa[m];
            if (Lb > 0) pb[2 + d] = ob[m];
        }
    }
}
extern "C" __global__ void attn_rows(float* part, const float* q, const float* kc, const float* vc,
                                     int nh, int nkv, int hd, const int* posp, float scale, int S,
                                     int z0, int B, int R, int pz) {
    attn_rows_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S, z0, B, R, pz);
}
extern "C" __global__ void attn_rows_h(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                       int nh, int nkv, int hd, const int* posp, float scale, int S,
                                       int z0, int B, int R, int pz) {
    attn_rows_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S, z0, B, R, pz);
}

#define ATT_COMBINE_X 8192
// The runs' partial softmaxes rescaled to their common max. One block per (query head, row,
// blockIdx.z), the z-th of gridDim.z equal slices of the head's hd dimensions, D = hd / gridDim.z
// of them (combine_cfg: 32, in blocks of 256); blockDim.x >= D and <= 256. part holds S runs per
// head; those covering the position, at its run length, were written. blockIdx.y is row
// zb + blockIdx.y of a chunk, its runs the blockIdx.y-th nh * S of part.
// Every thread loads a tile of runs into shared, coalesced, so many loads are in flight; then the
// first D threads, a dimension each, add the tile's runs in order: num and den are the same sums of
// the same products in the same order as one thread a dimension over the whole head, so the bits
// do not depend on D, the tile or the block.
extern "C" __global__ void attn_combine(float* out, const float* part, int hd, int S, const int* posp, int zb) {
    int h = blockIdx.x, t = threadIdx.x, nh = gridDim.x, B = blockDim.x;
    int D = hd / gridDim.z, d0 = blockIdx.z * D;
    part += (size_t)blockIdx.y * nh * S * (hd + 2);
    out += (size_t)(zb + blockIdx.y) * nh * hd;
    const float* p = part + (size_t)h * S * (hd + 2);
    int n = *posp + zb + blockIdx.y + 1, R = att_run(n);
    int used = (n + R - 1) / R;
    int TT = min(256, ATT_COMBINE_X / D);
    // M: the largest run max, by a tree (fmaxf takes the same value in any order).
    __shared__ float red[256];
    __shared__ float cs[256];
    __shared__ float ls[256];
    __shared__ float xs[ATT_COMBINE_X];
    float M = -3.0e38f;
    for (int s = t; s < used; s += B) M = fmaxf(M, p[s * (hd + 2)]);
    red[t] = M;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (t < o && t + o < B) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    M = red[0];
    float num = 0.0f, den = 0.0f;
    for (int s0 = 0; s0 < used; s0 += TT) {
        int T = min(used - s0, TT);
        __syncthreads();
        for (int i = t; i < T; i += B) {
            const float* ps = p + (s0 + i) * (hd + 2);
            cs[i] = LX_EXP(ps[0] - M);
            ls[i] = ps[1];
        }
#pragma unroll 8
        for (int k = t; k < T * D; k += B) {
            int i = k / D, j = k - i * D;
            xs[k] = p[(s0 + i) * (hd + 2) + 2 + d0 + j];
        }
        __syncthreads();
        if (t < D) {
#pragma unroll 8
            for (int i = 0; i < T; i++) {
                float c = cs[i];
                num += c * xs[i * D + t];
                den += c * ls[i];
            }
        }
    }
    if (t < D) out[h * hd + d0 + t] = num / den;
}

// Warp decode attention (G25): llama.cpp's shape, one long streaming block per (KV head, split), P
// splits sized to the card (about two blocks an SM), then one fixed-order combine over the P. An
// f16 cache, heads of 128, G = nh / nkv <= 8 query heads to a KV head. Each warp takes tiles of 32
// positions in turn, a lane a position: its key read 16 bytes at a time, its G scores against the
// queries in shared; the tile's max and sum by shuffles, an online softmax over the tiles; then each
// lane sums 4 dimensions of V for all G heads. It changes the order softmax and V are summed in, so
// its bits are not STRICT's: it is a warp gear. blockIdx.z is a row of a verify, as attn_partial's.
#define ATS_TILE 32
__device__ __forceinline__ float ats_h(unsigned int w, int hi) {
    float f;
    unsigned short h = hi ? (unsigned short)(w >> 16) : (unsigned short)(w & 0xffffu);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
extern "C" __global__ void __launch_bounds__(128) attn_stream_h(float* part, const float* q, const unsigned short* kc,
                                                                const unsigned short* vc, int nh, int nkv, const int* posp,
                                                                float scale, int P) {
    __shared__ __align__(16) float qs[8][128];
    __shared__ __align__(16) float ps[4][ATS_TILE][8];
    __shared__ float wm[4][8], wl[4][8];
    __shared__ float wo[4][8][128];
    int kvh = blockIdx.x, sp = blockIdx.y, G = nh / nkv, kvd = nkv * 128, n = *posp + blockIdx.z + 1;
    q += (size_t)blockIdx.z * nh * 128;
    part += (size_t)blockIdx.z * nh * P * 130;
    int per = ((n + P - 1) / P + ATS_TILE - 1) / ATS_TILE * ATS_TILE;
    int a = sp * per, b = min(n, a + per);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 8 * 128; i += blockDim.x) {
        int j = i >> 7;
        qs[j][i & 127] = j < G ? q[(size_t)(kvh * G + j) * 128 + (i & 127)] : 0.0f;
    }
    __syncthreads();
    float m[8], l[8], o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        m[j] = -3.0e38f;
        l[j] = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; e++) o[j][e] = 0.0f;
    }
    for (int t0 = a + w * ATS_TILE; t0 < b; t0 += 4 * ATS_TILE) {
        int t = t0 + lane;
        float s[8];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = 0.0f;
        if (t < b) {
            const uint4* kr = (const uint4*)(kc + (size_t)t * kvd + kvh * 128);
#pragma unroll 4
            for (int c = 0; c < 16; c++) {
                uint4 u = kr[c];
                float k8[8] = {ats_h(u.x, 0), ats_h(u.x, 1), ats_h(u.y, 0), ats_h(u.y, 1),
                               ats_h(u.z, 0), ats_h(u.z, 1), ats_h(u.w, 0), ats_h(u.w, 1)};
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    float4 qa = *(const float4*)&qs[j][c * 8], qb = *(const float4*)&qs[j][c * 8 + 4];
                    s[j] = fmaf(qa.x, k8[0], s[j]);
                    s[j] = fmaf(qa.y, k8[1], s[j]);
                    s[j] = fmaf(qa.z, k8[2], s[j]);
                    s[j] = fmaf(qa.w, k8[3], s[j]);
                    s[j] = fmaf(qb.x, k8[4], s[j]);
                    s[j] = fmaf(qb.y, k8[5], s[j]);
                    s[j] = fmaf(qb.z, k8[6], s[j]);
                    s[j] = fmaf(qb.w, k8[7], s[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = t < b ? s[j] * scale : -3.0e38f, mt = x;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            float mn = fmaxf(m[j], mt), alpha = LX_EXP(m[j] - mn), p = t < b ? LX_EXP(x - mn) : 0.0f, ls = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            ps[w][lane][j] = p;
            l[j] = fmaf(l[j], alpha, ls);
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] *= alpha;
            m[j] = mn;
        }
        __syncwarp();
        int tn = min(ATS_TILE, b - t0);
        const unsigned short* vb = vc + (size_t)t0 * kvd + kvh * 128 + lane * 4;
        for (int r = 0; r < tn; r++) {
            uint2 vv = *(const uint2*)(vb + (size_t)r * kvd);
            float v4[4] = {ats_h(vv.x, 0), ats_h(vv.x, 1), ats_h(vv.y, 0), ats_h(vv.y, 1)};
            float4 pa = *(const float4*)&ps[w][r][0], pb = *(const float4*)&ps[w][r][4];
            float pr[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) o[j][e] = fmaf(pr[j], v4[e], o[j][e]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (lane == 0) { wm[w][j] = m[j]; wl[w][j] = l[j]; }
#pragma unroll
        for (int e = 0; e < 4; e++) wo[w][j][lane * 4 + e] = o[j][e];
    }
    __syncthreads();
    int d = threadIdx.x;
    for (int j = 0; j < G; j++) {
        float M = fmaxf(fmaxf(wm[0][j], wm[1][j]), fmaxf(wm[2][j], wm[3][j])), num = 0.0f, den = 0.0f;
#pragma unroll
        for (int x = 0; x < 4; x++) {
            float c = LX_EXP(wm[x][j] - M);
            num = fmaf(c, wo[x][j][d], num);
            den = fmaf(c, wl[x][j], den);
        }
        float* p = part + ((size_t)(kvh * G + j) * P + sp) * 130;
        p[2 + d] = num;
        if (d == 0) { p[0] = M; p[1] = den; }
    }
}

// attn_stream_h's P partials of a query head, rescaled to their common max in split order; nh
// blocks of 128 threads, blockIdx.y a row of a verify from zb. A split with nothing in it holds
// max -3e38 and sums 0, so it weighs 0.
extern "C" __global__ void attn_stream_combine(float* out, const float* part, int P, int zb) {
    int h = blockIdx.x, d = threadIdx.x, nh = gridDim.x;
    part += (size_t)blockIdx.y * nh * P * 130;
    out += (size_t)(zb + blockIdx.y) * nh * 128;
    const float* p = part + (size_t)h * P * 130;
    float M = -3.0e38f;
    for (int s = 0; s < P; s++) M = fmaxf(M, p[s * 130]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < P; s++) {
        float c = LX_EXP(p[s * 130] - M);
        num = fmaf(c, p[s * 130 + 2 + d], num);
        den = fmaf(c, p[s * 130 + 1], den);
    }
    out[h * 128 + d] = num / den;
}

extern "C" __global__ void swiglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = g[i]; g[i] = LX_DIV(a, 1.0f + LX_EXP(-a)) * u[i]; }
}

// swiglu that writes only g rounded to int8, for the down matmul: n a multiple of 32, g and u 16-byte
// aligned. g is left holding the gate. Each thread takes four neighbouring values, read 16 bytes at a
// time, so a Q8_0 block of 32 is 8 lanes and its absmax their shuffle max: a max in any order, and
// every value's arithmetic is q8_lane's. Launch n / 4 threads.
extern "C" __global__ void swiglu_q8(const float* g, const float* u, int n, signed char* q, float* dq) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    bool on = i < n;
    float4 a = on ? *(const float4*)&g[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b = on ? *(const float4*)&u[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v;
    v.x = LX_DIV(a.x, 1.0f + LX_EXP(-a.x)) * b.x;
    v.y = LX_DIV(a.y, 1.0f + LX_EXP(-a.y)) * b.y;
    v.z = LX_DIV(a.z, 1.0f + LX_EXP(-a.z)) * b.z;
    v.w = LX_DIV(a.w, 1.0f + LX_EXP(-a.w)) * b.w;
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = m / 127.0f;
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (on) {
        *(char4*)&q[i] = make_char4((signed char)__float2int_rn(v.x * inv), (signed char)__float2int_rn(v.y * inv),
                                    (signed char)__float2int_rn(v.z * inv), (signed char)__float2int_rn(v.w * inv));
        if ((threadIdx.x & 7) == 0) dq[i / 32] = s;
    }
}

extern "C" __global__ void add(float* x, const float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += h[i];
}

// Row rows[blockIdx.y] of x into row blockIdx.y of out; rows of n.
extern "C" __global__ void gather_rows(float* out, const float* x, const int* rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n) out[(size_t)r * n + i] = x[(size_t)rows[r] * n + i];
}

// Row r of y is the sum of its k slots of s, slot j weighted by w[r * k + j], in slot order: the
// same sum as adding y += w * x one slot at a time to a zeroed y, in the same expression.
// Row r of x to row rows[r] of y, as it is: an expert's output into its slots, each written once.
extern "C" __global__ void scatter_rows(float* y, const float* x, const int* rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n) y[(size_t)rows[r] * n + i] = x[(size_t)r * n + i];
}

extern "C" __global__ void moe_reduce(float* y, const float* s, const float* w, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) acc += w[r * k + j] * s[((size_t)r * k + j) * n + i];
    y[(size_t)r * n + i] = acc;
}

// G09's LDA on row blockIdx.y of y: y = a * y + b per dimension, the product and the sum each rounded
// (lda::affine's bits; a fused multiply-add would round once and part from the CPU's).
extern "C" __global__ void moe_affine(float* y, const float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n) y[(size_t)r * n + i] = __fadd_rn(__fmul_rn(a[i], y[(size_t)r * n + i]), b[i]);
}

// A layer's chosen experts in VRAM, MOE_MAX at most, for one token. moe_gate_up: blockIdx.y is
// expert k; one warp per row of its gate and up, the same sums q8_0_row makes, and act[k * rows +
// row] = silu(gate) * up as swiglu computes it. moe_down: one warp per output row, expert k's down
// row times act's k-th row as q8_0_row sums it, unweighted, into row s[k] of slots; moe_reduce
// then sums the slots in order, as one fused chain from zero.
#define MOE_MAX 8
template <bool Q4 = false>
__device__ float q8_0_dot(const unsigned char* w, const float* x, int rows, int cols, int row, int lane) {
    const unsigned short* d = wscales<Q4>(w, rows, cols) + (size_t)row * (cols / 32);
    float acc = 0.0f;
    #pragma unroll 4
    for (int c = 4 * lane; c < cols; c += 128) {
        int v = wq4<Q4>(w, cols, row, c);
        float4 a = *(const float4*)(x + c);
        float s = (float)(signed char)v * a.x + (float)(signed char)(v >> 8) * a.y
                + (float)(signed char)(v >> 16) * a.z + (float)(signed char)(v >> 24) * a.w;
        float sc;
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc) : "h"(d[c >> 5]));
        acc += sc * s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    return acc;
}
struct MoePtrs { const unsigned char* w[MOE_MAX]; };
struct MoePairs { const unsigned char* g[MOE_MAX]; const unsigned char* u[MOE_MAX]; };
struct MoeSlots { int s[MOE_MAX]; };
template <bool Q4>
__device__ __forceinline__ void moe_gate_up_t(const float* x, float* act, int rows, int cols, MoePairs p) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31, k = blockIdx.y;
    if (row >= rows) return;
    float g = q8_0_dot<Q4>(p.g[k], x, rows, cols, row, lane);
    float u = q8_0_dot<Q4>(p.u[k], x, rows, cols, row, lane);
    if (lane == 0) act[(size_t)k * rows + row] = LX_DIV(g, 1.0f + LX_EXP(-g)) * u;
}
template <bool Q4>
__device__ __forceinline__ void moe_down_t(const float* act, float* slots, int rows, int cols, int K, MoePtrs p, MoeSlots s) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    for (int k = 0; k < K; k++) {
        float y = q8_0_dot<Q4>(p.w[k], act + (size_t)k * cols, rows, cols, row, lane);
        if (lane == 0) slots[(size_t)s.s[k] * rows + row] = y;
    }
}
extern "C" __global__ void moe_gate_up(const float* x, float* act, int rows, int cols, MoePairs p) { moe_gate_up_t<false>(x, act, rows, cols, p); }
extern "C" __global__ void moe_down(const float* act, float* slots, int rows, int cols, int K, MoePtrs p, MoeSlots s) { moe_down_t<false>(act, slots, rows, cols, K, p, s); }
// The same over 4-bit experts (split_q4_0's layout).
extern "C" __global__ void moe_gate_up_q4(const float* x, float* act, int rows, int cols, MoePairs p) { moe_gate_up_t<true>(x, act, rows, cols, p); }
extern "C" __global__ void moe_down_q4(const float* act, float* slots, int rows, int cols, int K, MoePtrs p, MoeSlots s) { moe_down_t<true>(act, slots, rows, cols, K, p, s); }

// Level 8's decode (G23, W4A16): y = W x for one token over q4h::card_rows' rotated 4-bit rows (row r's
// cols/2 bytes of signed nibbles, low nibble the even index; then every row's f16 scales, a block of
// 32 each). Each block turns x by quant_q4h's butterflies into shared memory (cols floats), times hs;
// then a warp a row, lane l summing blocks l, l + 32, ... in order, each block's 32 products fused
// in index order and scaled once, the lanes' sums added by xor shuffle. Column blockIdx.y of x and y,
// each column alone: a chunk's columns have one token's bits.
__device__ __forceinline__ void q4h_turn(const float* x, float* xs, int cols, float hs) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int hb = warp; hb < cols / 128; hb += nw) {
        const float* xp = x + hb * 128 + lane * 4;
        float v[4] = {xp[0], xp[1], xp[2], xp[3]};
        float a, c;
        a = v[0], c = v[1], v[0] = __fadd_rn(a, c), v[1] = __fsub_rn(a, c);
        a = v[2], c = v[3], v[2] = __fadd_rn(a, c), v[3] = __fsub_rn(a, c);
        a = v[0], c = v[2], v[0] = __fadd_rn(a, c), v[2] = __fsub_rn(a, c);
        a = v[1], c = v[3], v[1] = __fadd_rn(a, c), v[3] = __fsub_rn(a, c);
        for (int s = 1; s < 32; s <<= 1) {
            for (int i = 0; i < 4; i++) {
                float o = __shfl_xor_sync(0xffffffffu, v[i], s);
                v[i] = (lane & s) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
            }
        }
        for (int i = 0; i < 4; i++) xs[hb * 128 + lane * 4 + i] = __fmul_rn(v[i], hs);
    }
    __syncthreads();
}
// Row r of w (card_rows' layout) times the turned token xs, summed by the warp; every lane gets it.
__device__ __forceinline__ float q4h_dot(const unsigned char* w, const float* xs, int rows, int cols, int r, int lane) {
    size_t rb = cols / 2;
    const unsigned char* wr = w + (size_t)r * rb;
    const unsigned short* sc = (const unsigned short*)(w + (size_t)rows * rb) + (size_t)r * (cols / 32);
    float acc = 0.0f;
    for (int blk = lane; blk < cols / 32; blk += 32) {
        uint4 q4 = *(const uint4*)(wr + blk * 16);
        const unsigned char* q = (const unsigned char*)&q4;
        const float* xb = xs + blk * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            int lo = ((int)q[j] << 28) >> 28, hi = ((int)q[j] << 24) >> 28;
            s = fmaf((float)lo, xb[2 * j], s);
            s = fmaf((float)hi, xb[2 * j + 1], s);
        }
        acc = fmaf(h2f(sc[blk]), s, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}
extern "C" __global__ void q4h_matvec(const unsigned char* w, const float* x, float* y, int rows, int cols, float hs) {
    extern __shared__ float xs[];
    x += (size_t)blockIdx.y * cols;
    y += (size_t)blockIdx.y * rows;
    q4h_turn(x, xs, cols, hs);
    int lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    float acc = q4h_dot(w, xs, rows, cols, r, lane);
    if (lane == 0) y[r] = acc;
}
// moe_gate_up and moe_down as the card routes them itself: rank k's expert is ids[k], as moe_route
// wrote it, and its gate, up and down are tab[3 ids[k] ..], the layer's table of what the card
// holds; 0 where it holds none, which this skips and the host runs. Each rank's act row and slot are
// its own, and each value is the same operations as moe_gate_up's and moe_down's, so the same bits.
// W is the layer's gate and up: 0 Q8_0, 1 Q4_0 (split_q4_0), 2 rotated 4-bit rows (card_rows), the
// last turning the token into shared memory first as moe_gate_up_q4h does. An expert the card does
// not hold has t[0] 0 for every thread of its block (k is the block's), so the return before the
// turn's barrier is the whole block's.
template <int W>
__device__ __forceinline__ void moe_gate_up_routed_t(const float* x, float* act, int rows, int cols, const int* ids, const unsigned long long* tab, float hs) {
    extern __shared__ float xs[];
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31, k = blockIdx.y;
    const unsigned long long* t = tab + 3 * (size_t)ids[k];
    if (t[0] == 0) return;
    float g, u;
    if (W == 2) {
        q4h_turn(x, xs, cols, hs);
        if (row >= rows) return;
        g = q4h_dot((const unsigned char*)t[0], xs, rows, cols, row, lane);
        u = q4h_dot((const unsigned char*)t[1], xs, rows, cols, row, lane);
    } else {
        if (row >= rows) return;
        g = q8_0_dot<W == 1>((const unsigned char*)t[0], x, rows, cols, row, lane);
        u = q8_0_dot<W == 1>((const unsigned char*)t[1], x, rows, cols, row, lane);
    }
    if (lane == 0) act[(size_t)k * rows + row] = LX_DIV(g, 1.0f + LX_EXP(-g)) * u;
}
template <bool Q4>
__device__ __forceinline__ void moe_down_routed_t(const float* act, float* slots, int rows, int cols, int K, const int* ids, const unsigned long long* tab) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    for (int k = 0; k < K; k++) {
        const unsigned long long* t = tab + 3 * (size_t)ids[k];
        if (t[0] == 0) continue;
        float y = q8_0_dot<Q4>((const unsigned char*)t[2], act + (size_t)k * cols, rows, cols, row, lane);
        if (lane == 0) slots[(size_t)k * rows + row] = y;
    }
}
extern "C" __global__ void moe_gate_up_routed(const float* x, float* act, int rows, int cols, const int* ids, const unsigned long long* tab) { moe_gate_up_routed_t<0>(x, act, rows, cols, ids, tab, 0.0f); }
extern "C" __global__ void moe_gate_up_routed_q4(const float* x, float* act, int rows, int cols, const int* ids, const unsigned long long* tab) { moe_gate_up_routed_t<1>(x, act, rows, cols, ids, tab, 0.0f); }
extern "C" __global__ void moe_gate_up_routed_q4h(const float* x, float* act, int rows, int cols, const int* ids, const unsigned long long* tab, float hs) { moe_gate_up_routed_t<2>(x, act, rows, cols, ids, tab, hs); }
extern "C" __global__ void moe_down_routed(const float* act, float* slots, int rows, int cols, int K, const int* ids, const unsigned long long* tab) { moe_down_routed_t<false>(act, slots, rows, cols, K, ids, tab); }
extern "C" __global__ void moe_down_routed_q4(const float* act, float* slots, int rows, int cols, int K, const int* ids, const unsigned long long* tab) { moe_down_routed_t<true>(act, slots, rows, cols, K, ids, tab); }
// Level 10's experts (G23, W4A16): moe_gate_up over each expert's gate and up as rotated 4-bit rows
// (p's pointers at card_rows' layout), the token turned once a block as q4h_matvec turns it.
extern "C" __global__ void moe_gate_up_q4h(const float* x, float* act, int rows, int cols, MoePairs p, float hs) {
    extern __shared__ float xs[];
    q4h_turn(x, xs, cols, hs);
    int lane = threadIdx.x & 31, k = blockIdx.y, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float g = q4h_dot(p.g[k], xs, rows, cols, row, lane);
    float u = q4h_dot(p.u[k], xs, rows, cols, row, lane);
    if (lane == 0) act[(size_t)k * rows + row] = LX_DIV(g, 1.0f + LX_EXP(-g)) * u;
}

// BS-14: kv_pack's slot of a full tile of 64 positions by one 128-wide KV head (kv_pack::to_slot's
// bytes), or its packed flag left 0 where its escapes overflow the slot's room. One block of 128 a
// (tile, KV head); tiles tile0.. of an f16 cache of kvd halves a position. kept[(tile, head)] is 1
// where the tile stays f16, else 0.
// One tile of one KV head into its slot, by a block of 128 threads (one a column): `tile` is the
// head's first value at the tile's row 0, `keep` its keep byte (1: the escapes overflowed).
__device__ void kvp_pack(unsigned char* slot, unsigned char* keep, const unsigned short* tile, int kvd) {
    __shared__ unsigned short codes[128];
    __shared__ int wt[4];
    int c = threadIdx.x, lane = c & 31, w = c >> 5;
    const unsigned short* col = tile + c;
    // The column's base: the lowest of the windows of 7 exponents that hold the most of it.
    int count[32];
#pragma unroll
    for (int e = 0; e < 32; e++) count[e] = 0;
    for (int r = 0; r < 64; r++) count[(col[(size_t)r * kvd] >> 10) & 31]++;
    int base = 0, most = 0;
    for (int b = 0; b <= 25; b++) {
        int held = 0;
        for (int e = b; e < b + 7; e++) held += count[e];
        if (held > most) { base = b; most = held; }
    }
    slot[c] = (unsigned char)base;
    int seen = 0;
    for (int r = 0; r < 64; r++) {
        unsigned short v = col[(size_t)r * kvd];
        unsigned off = (unsigned)(((v >> 10) & 31) - base) & 0xffffu;
        bool esc = off >= 7;
        codes[c] = (unsigned short)((v >> 15) << 13 | (esc ? 7u : off) << 10 | (v & 0x3ffu));
        unsigned ball = __ballot_sync(0xffffffffu, esc);
        if (lane == 0) wt[w] = __popc(ball);
        __syncthreads();
        int before = seen + __popc(ball & ((1u << lane) - 1));
        for (int u = 0; u < w; u++) before += wt[u];
        if (esc && before < KVP_ROOM) ((unsigned short*)(slot + KVP_ESCAPES_AT))[before] = v;
        if (c == 0) ((unsigned short*)(slot + KVP_ROWS_AT))[r] = (unsigned short)seen;
        // Eight groups of 16 codes a row, 7 words each: word ww of group g holds bits 32ww.. of
        // the group's 224, code j at bit 14j.
        if (c < 56) {
            int g = c / 7, ww = c % 7;
            unsigned word = 0;
            for (int j = 0; j < 16; j++) {
                int s = 14 * j - 32 * ww;
                unsigned code = codes[16 * g + j];
                if (s >= 0 && s < 32) word |= code << s;
                else if (s < 0 && s > -14) word |= code >> -s;
            }
            ((unsigned*)(slot + KVP_WORDS_AT))[(r * 8 + g) * 7 + ww] = word;
        }
        seen += wt[0] + wt[1] + wt[2] + wt[3];
        __syncthreads();
    }
    for (int i = seen + c; i < KVP_ROOM; i += 128) ((unsigned short*)(slot + KVP_ESCAPES_AT))[i] = 0;
    if (c < 8) ((unsigned short*)(slot + KVP_COUNT_AT))[c] = c == 0 ? (unsigned short)seen : c == 1 ? (seen <= KVP_ROOM) : 0;
    if (c == 0) *keep = seen > KVP_ROOM;
}

extern "C" __global__ void kv_pack_tiles(unsigned char* slots, unsigned char* kept, const unsigned short* cache, int kvd, int tile0) {
    size_t j = (size_t)blockIdx.x * gridDim.y + blockIdx.y;
    kvp_pack(slots + j * KVP_SLOT, kept + j, cache + (size_t)(tile0 + blockIdx.x) * 64 * kvd + blockIdx.y * 128, kvd);
}

// BS-14, in decode (inside its graphs, so the position is read on the card): the tile that position
// *posp completes is packed into its slot (slots and kept from tile 0 of this half-layer). With
// `bump`, the first layer's call first moves *packed past the tile the position before completed,
// when every tile below it is packed (else a prompt is pending and leaves *packed to prompt_done).
extern "C" __global__ void kv_pack_fill(unsigned char* slots, unsigned char* kept, const unsigned short* cache, int kvd, const int* posp, int* packed, int bump) {
    int pos = *posp;
    if (bump && blockIdx.y == 0 && threadIdx.x == 0 && pos > 0 && (pos & 63) == 0 && *packed == (pos >> 6) - 1) *packed = pos >> 6;
    if (((pos + 1) & 63) != 0) return;
    size_t j = (size_t)(((pos + 1) >> 6) - 1) * gridDim.y + blockIdx.y;
    kvp_pack(slots + j * KVP_SLOT, kept + j, cache + (size_t)(((pos + 1) >> 6) - 1) * 64 * kvd + blockIdx.y * 128, kvd);
}

// BS-14: the f16 rows of tiles tile0.. written back from their slots, where the slot is packed (a
// tile that stayed f16 is left as it is). One block of 256 a (tile, KV head): 16 rows of 16 lanes
// a pass, four passes.
extern "C" __global__ void kv_unpack_tiles(unsigned short* cache, const unsigned char* slots, int kvd, int tile0) {
    const unsigned char* slot = slots + ((size_t)blockIdx.x * gridDim.y + blockIdx.y) * KVP_SLOT;
    bool pk = ((const unsigned short*)(slot + KVP_COUNT_AT))[1] != 0;
    int cc = (threadIdx.x & 15) * 8;
#pragma unroll
    for (int pass = 0; pass < 4; pass++) {
        int r = pass * 16 + (threadIdx.x >> 4);
        uint4 v = kvp_read8(slot, r, cc, pk);
        if (pk) *(uint4*)&cache[((size_t)(tile0 + blockIdx.x) * 64 + r) * kvd + blockIdx.y * 128 + cc] = v;
    }
}

// BS-14: attn_partial_h over a cache whose first *packedp tiles are read from their slots (kslots,
// vslots: kv_pack_tiles' layout from tile 0) where their keep byte was 0. The same partials, bit
// for bit, as attn_partial_h over the f16 the slots were packed from.
extern "C" __global__ void attn_partial_hp(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                           int nh, int nkv, int hd, const int* posp, float scale, int S,
                                           const unsigned char* kslots, const unsigned char* vslots, const int* packedp) {
    attn_partial_h128(part, q, kc, vc, nh, nkv, posp, scale, S, kslots, vslots, *packedp);
}
"#);

/// Kernels that need `mma.sync` over s8, compute capability 8.0 on; compiled for compute_80 only on
/// such a card, so every other kernel keeps its own compile.
const KERNELS_MMA: &str = concat!(q4_weights!(), head_q8!(), r#"
#ifdef LX_FAST
#define LX_EXP(x) __expf(x)
#define LX_RSQRT(x) rsqrtf(x)
#define LX_DIV(a, b) __fdividef((a), (b))
#else
#define LX_EXP(x) expf(x)
#define LX_RSQRT(x) (1.0f / sqrtf(x))
#define LX_DIV(a, b) ((a) / (b))
#endif
// One warp rounds 32 consecutive values of x to int8 with one scale, amax / 127: Q8_0, as the
// weights are. x is b rows of cols, cols a multiple of 32, so block i is values 32i..32i+31.
extern "C" __global__ void quant_q8(const float* x, signed char* q, float* d, int nblocks) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= nblocks) return;
    float v = x[(size_t)blk * 32 + lane];
    float a = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float s = a / 127.0f;
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    q[(size_t)blk * 32 + lane] = (signed char)__float2int_rn(v * inv);
    if (lane == 0) d[blk] = s;
}

// y = W x for B columns: W Q8_0 (rows x cols), x int8 rows of cols with a scale per 32. A block of
// four warps owns 64 rows by 64 columns; each warp 32 x 32 as 2 x 4 mma tiles of 16 x 8. A stage is
// four Q8_0 blocks (128 values), double-buffered in shared memory: the next stage is read into
// registers while this one is summed, so one barrier serves four blocks. Each block of 32 is summed
// exactly in int32 by one mma, then d_w * d_x scales it into f32, block after block in order.
// Shared rows are 36 words (32 + 4 of padding), so a fragment load touches 32 distinct banks.
#define MS 36
#define KB 4
// q8_mma_sum's stage: 2 blocks of 32 columns, its shared rows 20 words (16 + 4 of padding, so the 8
// rows of a fragment load start 20 words apart and touch 32 distinct banks). Half q4h_mma_gemm's
// stage, so more blocks share an SM.
#define MS2 20
#define KB2 2
// (float)c for an mma's int32 sum of one block of 32, exactly: c + 0x4B400000 in the bits of a float
// is 12582912 + c while |c| < 2^22, and subtracting 12582912 leaves c. One integer add and one float
// add, where an I2F runs at a quarter of the float rate. A block's sum is at most 32 * 128 * 127 in
// size; a whole row's (the fast prompt's) is not, and keeps the cast.
__device__ __forceinline__ float i2f_exact(int c) {
    return __int_as_float(c + 0x4B400000) - 12582912.0f;
}
// The tile of rows row0.. and columns b0.. of one launch: every launch shape runs this, so a tile's
// bits do not depend on which launch it was in. FAST is the opt-in fast prompt's arithmetic, which
// changes the numbers: w is q8_rows' int8 rows then one f32 scale a row, xq and xd q8_tokens' int8
// tokens and one scale a token, and each output is its whole int32 sum times the two scales.
// The tile's sums into acc (ci for FAST), which the epilogue then writes: a lane's acc[mi][ni][k] is
// row row0 + wm * 32 + mi * 16 + g (+ 8 for k >= 2), column b0 + wn * 32 + ni * 8 + 2 * tq + (k & 1).
// Ends on a barrier, so a block may run it again over the same shared memory.
// Q4: w is a 4-bit matrix (split_q4_0's layout), its nibbles unpacked to int8 as they are read.
template <bool FAST, bool Q4 = false>
__device__ __forceinline__ void q8_mma_sum(const unsigned char* w, const signed char* xq, const float* xd, int rows, int cols, int B, int row0, int b0, float (&acc)[2][4][4], int (&ci)[2][4][4]) {
    __shared__ __align__(16) int as_[2][64 * MS2];
    __shared__ __align__(16) int bs_[2][64 * MS2];
    __shared__ float dw[2][64 * KB2], dx[2][64 * KB2];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int g = lane >> 2, tq = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    const unsigned short* d = wscales<Q4>(w, rows, cols);
    int nblk = cols / 32;
    int nst = (nblk + KB2 - 1) / KB2;
    int4 ra[2], rb[2];
    float sa, sb;
    // Stage st into registers: 16-byte chunk i (of 256) is row i / 4, chunk i % 4 of its 64 bytes;
    // scale i (of 128) is row i / 2, block i % 2. Past the last block, zeros: they add nothing.
    auto load = [&](int st) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int i = t + 128 * j, r = i >> 2, c = i & 3, kb = st * KB2 + (c >> 1);
            bool k = kb < nblk;
            ra[j] = (k && row0 + r < rows) ? wq16<Q4>(w, cols, (size_t)(row0 + r), kb, c & 1) : make_int4(0, 0, 0, 0);
            rb[j] = (k && b0 + r < B) ? *(const int4*)(xq + (size_t)(b0 + r) * cols + kb * 32 + (c & 1) * 16) : make_int4(0, 0, 0, 0);
        }
        if (!FAST) {
            int r = t >> 1, kb = st * KB2 + (t & 1);
            float x = 0.0f, v = 0.0f;
            if (kb < nblk && row0 + r < rows) asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(d[(size_t)(row0 + r) * nblk + kb]));
            if (kb < nblk && b0 + r < B) v = xd[(size_t)(b0 + r) * nblk + kb];
            sa = x;
            sb = v;
        }
    };
    auto store = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int i = t + 128 * j, r = i >> 2, c = i & 3;
            *(int4*)&as_[buf][r * MS2 + c * 4] = ra[j];
            *(int4*)&bs_[buf][r * MS2 + c * 4] = rb[j];
        }
        if (!FAST) {
            dw[buf][t] = sa;
            dx[buf][t] = sb;
        }
    };
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f, ci[i][j][r] = 0;
    load(0);
    store(0);
    __syncthreads();
    for (int st = 0; st < nst; st++) {
        int buf = st & 1;
        if (st + 1 < nst) load(st + 1);
        const int* A = as_[buf];
        const int* Bs = bs_[buf];
        #pragma unroll
        for (int kk = 0; kk < KB2; kk++) {
            // Fragments by ldmatrix: lanes 8m..8m+7 name the rows of 8 x 16-byte matrix m, and lane l
            // receives word l % 4 of row l / 4 of each, which is the fragment the scalar loads of
            // A[(rbase + g) * MS + kk * 8 + tq] and its neighbours gave. A's matrices: rows +0 / +8,
            // words +0 / +4. B's: column tile ni = 2p + m / 2, words +0 / +4.
            int af[2][4], bf[4][2];
            float xs[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int* p = &A[(wm * 32 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * MS2 + kk * 8 + (lane >> 4) * 4];
                unsigned s = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3]) : "r"(s));
            }
            #pragma unroll
            for (int pr = 0; pr < 2; pr++) {
                int m = lane >> 3;
                const int* p = &Bs[(wn * 32 + (2 * pr + (m >> 1)) * 8 + (lane & 7)) * MS2 + kk * 8 + (m & 1) * 4];
                unsigned s = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(bf[2 * pr][0]), "=r"(bf[2 * pr][1]), "=r"(bf[2 * pr + 1][0]), "=r"(bf[2 * pr + 1][1]) : "r"(s));
            }
            #pragma unroll
            for (int ni = 0; ni < 4 && !FAST; ni++) {
                int cb = wn * 32 + ni * 8;
                xs[ni][0] = dx[buf][(cb + 2 * tq) * KB2 + kk];
                xs[ni][1] = dx[buf][(cb + 2 * tq + 1) * KB2 + kk];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int rbase = wm * 32 + mi * 16;
                int a0 = af[mi][0], a1 = af[mi][1], a2 = af[mi][2], a3 = af[mi][3];
                float w0 = FAST ? 0.0f : dw[buf][(rbase + g) * KB2 + kk], w1 = FAST ? 0.0f : dw[buf][(rbase + g + 8) * KB2 + kk];
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int bb0 = bf[ni][0], bb1 = bf[ni][1];
                    if (FAST) {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(ci[mi][ni][0]), "+r"(ci[mi][ni][1]), "+r"(ci[mi][ni][2]), "+r"(ci[mi][ni][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1));
                        continue;
                    }
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1));
                    float x0 = xs[ni][0], x1 = xs[ni][1];
                    acc[mi][ni][0] += i2f_exact(c0) * (w0 * x0);
                    acc[mi][ni][1] += i2f_exact(c1) * (w0 * x1);
                    acc[mi][ni][2] += i2f_exact(c2) * (w1 * x0);
                    acc[mi][ni][3] += i2f_exact(c3) * (w1 * x1);
                }
            }
        }
        if (st + 1 < nst) store(buf ^ 1);
        __syncthreads();
    }
}

template <bool FAST, bool Q4 = false>
__device__ __forceinline__ void q8_mma_tile(const unsigned char* w, const signed char* xq, const float* xd, float* y, int rows, int cols, int B, int row0, int b0) {
    float acc[2][4][4];
    int ci[2][4][4];
    q8_mma_sum<FAST, Q4>(w, xq, xd, rows, cols, B, row0, b0, acc, ci);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, tq = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    const float* ws = (const float*)(w + (size_t)rows * cols);
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int r0 = row0 + wm * 32 + mi * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int cc = b0 + wn * 32 + ni * 8 + 2 * tq;
            if (FAST) {
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int r = k < 2 ? r0 : r1, c = cc + (k & 1);
                    if (r < rows && c < B) y[(size_t)c * rows + r] = (float)ci[mi][ni][k] * ws[r] * xd[c];
                }
                continue;
            }
            if (r0 < rows) {
                if (cc < B) y[(size_t)cc * rows + r0] = acc[mi][ni][0];
                if (cc + 1 < B) y[(size_t)(cc + 1) * rows + r0] = acc[mi][ni][1];
            }
            if (r1 < rows) {
                if (cc < B) y[(size_t)cc * rows + r1] = acc[mi][ni][2];
                if (cc + 1 < B) y[(size_t)(cc + 1) * rows + r1] = acc[mi][ni][3];
            }
        }
    }
}

// Column tiles along x, row tiles along y: blocks are scheduled x first, so the blocks that read
// one 64-row slice of W run together and all but the first find it in L2.
extern "C" __global__ void __launch_bounds__(128) q8_mma_gemm(const unsigned char* w, const signed char* xq, const float* xd, float* y, int rows, int cols, int B) {
    q8_mma_tile<false>(w, xq, xd, y, rows, cols, B, blockIdx.y * 64, blockIdx.x * 64);
}
// STRICT's sliced activations (slice8::slice), one thread a block of 32: token c's block k as one
// scale and four balanced base-128 digits an entry, digit plane d written as token d * B + c of xq
// ([4 B][cols]) with the scale times 2^(7 (3 - d)) in xd ([4 B][cols / 32]), so q8_mma_gemm over the
// 4 B tokens sums each plane's blocks exactly.
extern "C" __global__ void slice8_quant(const float* x, signed char* xq, float* xd, int B, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, nblk = cols / 32;
    if (i >= B * nblk) return;
    int c = i / nblk, k = i - c * nblk;
    const float* v = x + (size_t)c * cols + k * 32;
    float m = 0.0f;
    for (int j = 0; j < 32; j++) m = fmaxf(m, fabsf(v[j]));
    // The largest magnitude at 2^27 - 1 steps, the step taken in f64 and rounded once to f32.
    float s = m == 0.0f ? 0.0f : (float)((double)m / 134217727.0);
    for (int d = 0; d < 4; d++) xd[((size_t)d * B + c) * nblk + k] = s * (float)(1 << (7 * (3 - d)));
    for (int j = 0; j < 32; j++) {
        long long n = m == 0.0f ? 0 : llround((double)v[j] / (double)s);
        // Least significant first, each digit balanced into [-64, 63]; the top one takes the rest.
        for (int d = 3; d >= 1; d--) {
            long long r = n & 127;
            if (r >= 64) r -= 128;
            xq[((size_t)d * B + c) * cols + k * 32 + j] = (signed char)r;
            n = (n - r) >> 7;
        }
        xq[(size_t)c * cols + k * 32 + j] = (signed char)n;
    }
}
// The four planes of q8_mma_gemm's y4 ([4][n]) added most significant first: slice8::gemm's order.
extern "C" __global__ void slice8_sum(const float* y4, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = ((y4[i] + y4[n + i]) + y4[2 * (size_t)n + i]) + y4[3 * (size_t)n + i];
}
// q8_mma_gemm over a 4-bit matrix (split_q4_0's layout).
extern "C" __global__ void __launch_bounds__(128) q4_mma_gemm(const unsigned char* w, const signed char* xq, const float* xd, float* y, int rows, int cols, int B) {
    q8_mma_tile<false, true>(w, xq, xd, y, rows, cols, B, blockIdx.y * 64, blockIdx.x * 64);
}

// Up to three matrices of the same input in one launch (q, k and v; gate and up): their row tiles
// one after another along x, each written to its own y. A matrix of 0 rows has no tiles.
extern "C" __global__ void __launch_bounds__(128) q8_mma_gemm3(const unsigned char* w0, float* y0, int r0, const unsigned char* w1, float* y1, int r1, const unsigned char* w2, float* y2, int r2, const signed char* xq, const float* xd, int cols, int B) {
    int t = blockIdx.y, t0 = (r0 + 63) / 64, t1 = (r1 + 63) / 64;
    if (t < t0) q8_mma_tile<false>(w0, xq, xd, y0, r0, cols, B, t * 64, blockIdx.x * 64);
    else if (t < t0 + t1) q8_mma_tile<false>(w1, xq, xd, y1, r1, cols, B, (t - t0) * 64, blockIdx.x * 64);
    else q8_mma_tile<false>(w2, xq, xd, y2, r2, cols, B, (t - t0 - t1) * 64, blockIdx.x * 64);
}

// A feed-forward's gate and up of one input, and swiglu over them in the epilogue: y = silu(gate) * up
// in swiglu_q8's expression, so quant_q8 of y gives swiglu_q8's bytes and scales. A block owns the
// same 64 rows of both, summed as q8_mma_gemm sums them, one after the other.
extern "C" __global__ void __launch_bounds__(128) q8_mma_gate_up(const unsigned char* wg, const unsigned char* wu, float* y, int rows, const signed char* xq, const float* xd, int cols, int B) {
    float ag[2][4][4], au[2][4][4];
    int ci[2][4][4];
    int row0 = blockIdx.y * 64, b0 = blockIdx.x * 64;
    q8_mma_sum<false>(wg, xq, xd, rows, cols, B, row0, b0, ag, ci);
    q8_mma_sum<false>(wu, xq, xd, rows, cols, B, row0, b0, au, ci);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, tq = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = row0 + wm * 32 + mi * 16 + g + (k < 2 ? 0 : 8), c = b0 + wn * 32 + ni * 8 + 2 * tq + (k & 1);
                float a = ag[mi][ni][k];
                if (r < rows && c < B) y[(size_t)c * rows + r] = LX_DIV(a, 1.0f + LX_EXP(-a)) * au[mi][ni][k];
            }
        }
    }
}

// q8_mma_gate_up rounded as quant_q8 rounds its y, in the epilogue: q and d are y's bytes and scales,
// and y is never written. rows a multiple of 32, so a warp's 32 rows of one column are one block:
// lane (g, tq) holds rows g, g + 8, g + 16 and g + 24 of it, and the lanes of one tq the rest.
extern "C" __global__ void __launch_bounds__(128) q8_mma_gate_up_q8(const unsigned char* wg, const unsigned char* wu, signed char* q, float* d, int rows, const signed char* xq, const float* xd, int cols, int B) {
    float ag[2][4][4], au[2][4][4];
    int ci[2][4][4];
    int row0 = blockIdx.y * 64, b0 = blockIdx.x * 64;
    q8_mma_sum<false>(wg, xq, xd, rows, cols, B, row0, b0, ag, ci);
    q8_mma_sum<false>(wu, xq, xd, rows, cols, B, row0, b0, au, ci);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, tq = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int rb = row0 + wm * 32, nb = rows / 32;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            float v[4], a = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                // Row g + 8j: fragment mi = j / 2, its upper half (k 2, 3) for odd j; k's low bit the column.
                int mi = j >> 1, k = (j & 1) * 2 + p;
                float x = ag[mi][ni][k];
                v[j] = LX_DIV(x, 1.0f + LX_EXP(-x)) * au[mi][ni][k];
                a = fmaxf(a, fabsf(v[j]));
            }
            #pragma unroll
            for (int o = 4; o < 32; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            int c = b0 + wn * 32 + ni * 8 + 2 * tq + p;
            if (rb < rows && c < B) {
                float s = a / 127.0f;
                float inv = s > 0.0f ? 1.0f / s : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; j++) q[(size_t)c * rows + rb + g + 8 * j] = (signed char)__float2int_rn(v[j] * inv);
                if (g == 0) d[(size_t)c * nb + rb / 32] = s;
            }
        }
    }
}

// G23 (W4A4): each token turned by the Hadamard transform in blocks of 128 and rounded to int4,
// q4h::round_act of q4h::hadamard to the bit. A warp a block of 128, lane l holding values 4l..4l+3:
// the butterflies pair j with j + h where bit h of j is clear, as the CPU's loops do, the lower one
// taking a + c and the upper a - c; h = 1 and 2 within a lane, h = 4..64 across lanes l ^ h / 4.
// Then hs (1 / sqrt(128), as the host computes it), and each block of 32 (8 lanes) rounded with
// scale amax / 7 to the nearest step, clamped to [-8, 7], packed two a byte as q4h::pack_s4 packs.
extern "C" __global__ void quant_q4h(const float* x, unsigned char* q, float* d, float hs, int cols, int B) {
    int lane = threadIdx.x & 31, wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nh = cols / 128;
    if (wid >= nh * B) return;
    int tok = wid / nh, hb = wid % nh;
    const float* xs = x + (size_t)tok * cols + hb * 128 + lane * 4;
    float v[4] = {xs[0], xs[1], xs[2], xs[3]};
    float a, c;
    a = v[0], c = v[1], v[0] = __fadd_rn(a, c), v[1] = __fsub_rn(a, c);
    a = v[2], c = v[3], v[2] = __fadd_rn(a, c), v[3] = __fsub_rn(a, c);
    a = v[0], c = v[2], v[0] = __fadd_rn(a, c), v[2] = __fsub_rn(a, c);
    a = v[1], c = v[3], v[1] = __fadd_rn(a, c), v[3] = __fsub_rn(a, c);
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float o = __shfl_xor_sync(0xffffffffu, v[i], s);
            v[i] = (lane & s) ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
        }
    }
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = __fmul_rn(v[i], hs);
        m = fmaxf(m, fabsf(v[i]));
    }
    #pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sc = m / 7.0f;
    float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    int qi[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) qi[i] = min(7, max(-8, __float2int_rn(__fmul_rn(v[i], inv)))) & 15;
    *(unsigned short*)(q + (size_t)tok * (cols / 2) + hb * 64 + lane * 2) = (unsigned short)(qi[0] | (qi[1] << 4) | (qi[2] << 8) | (qi[3] << 12));
    if ((lane & 7) == 0) d[(size_t)tok * (cols / 32) + hb * 4 + (lane >> 3)] = sc;
}

// G23 (W4A4): y = W x for B columns, W q4h::card_rows' rotated 4-bit rows (signed nibbles, then an
// f16 scale a block), x quant_q4h's tokens. q8_mma_sum's tiling and staging over half-width rows: a
// stage is 8 blocks of 32 (16 bytes each), so one int8 step of 32 bytes is two int4 blocks, and its
// fragments are the int8 kernel's: A's registers 0/1 rows +0/+8 of block 2kk, 2/3 of block 2kk + 1;
// B's register 0 block 2kk, 1 block 2kk + 1. Each block is one s4 m16n8k32, summed exactly in int32,
// then d_w * d_x scales it into f32, block after block in order.
#define KB4 8
extern "C" __global__ void __launch_bounds__(128) q4h_mma_gemm(const unsigned char* w, const unsigned char* xq, const float* xd, float* y, int rows, int cols, int B) {
    __shared__ __align__(16) int as_[2][64 * MS];
    __shared__ __align__(16) int bs_[2][64 * MS];
    __shared__ float dw[2][64 * KB4], dx[2][64 * KB4];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int g = lane >> 2, tq = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int row0 = blockIdx.y * 64, b0 = blockIdx.x * 64;
    size_t rb = cols / 2;
    const unsigned short* d = (const unsigned short*)(w + (size_t)rows * rb);
    int nblk = cols / 32, nst = (nblk + KB4 - 1) / KB4;
    int4 ra[4], rx[4];
    float sa[4], sb[4];
    float acc[2][4][4];
    // Stage st into registers: 16-byte chunk i (of 512) is row i / 8, block st * 8 + i % 8 of it; so
    // is scale i. Past the last block, zeros: they add nothing.
    auto load = [&](int st) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = t + 128 * j, r = i >> 3, kb = st * KB4 + (i & 7);
            bool k = kb < nblk;
            ra[j] = (k && row0 + r < rows) ? *(const int4*)(w + (size_t)(row0 + r) * rb + kb * 16) : make_int4(0, 0, 0, 0);
            rx[j] = (k && b0 + r < B) ? *(const int4*)(xq + (size_t)(b0 + r) * rb + kb * 16) : make_int4(0, 0, 0, 0);
            float a = 0.0f, v = 0.0f;
            if (k && row0 + r < rows) asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(d[(size_t)(row0 + r) * nblk + kb]));
            if (k && b0 + r < B) v = xd[(size_t)(b0 + r) * nblk + kb];
            sa[j] = a;
            sb[j] = v;
        }
    };
    auto store = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = t + 128 * j, r = i >> 3, c = i & 7;
            *(int4*)&as_[buf][r * MS + c * 4] = ra[j];
            *(int4*)&bs_[buf][r * MS + c * 4] = rx[j];
            dw[buf][i] = sa[j];
            dx[buf][i] = sb[j];
        }
    };
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    for (int st = 0; st < nst; st++) {
        int buf = st & 1;
        if (st + 1 < nst) load(st + 1);
        const int* A = as_[buf];
        const int* Bs = bs_[buf];
        #pragma unroll
        for (int kk = 0; kk < KB4 / 2; kk++) {
            int af[2][4], bf[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int* p = &A[(wm * 32 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * MS + kk * 8 + (lane >> 4) * 4];
                unsigned s = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3]) : "r"(s));
            }
            #pragma unroll
            for (int pr = 0; pr < 2; pr++) {
                int m = lane >> 3;
                const int* p = &Bs[(wn * 32 + (2 * pr + (m >> 1)) * 8 + (lane & 7)) * MS + kk * 8 + (m & 1) * 4];
                unsigned s = (unsigned)__cvta_generic_to_shared(p);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(bf[2 * pr][0]), "=r"(bf[2 * pr][1]), "=r"(bf[2 * pr + 1][0]), "=r"(bf[2 * pr + 1][1]) : "r"(s));
            }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int blk = 2 * kk + h;
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    int rbase = wm * 32 + mi * 16;
                    float w0 = dw[buf][(rbase + g) * KB4 + blk], w1 = dw[buf][(rbase + g + 8) * KB4 + blk];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ni++) {
                        int cb = wn * 32 + ni * 8;
                        float x0 = dx[buf][(cb + 2 * tq) * KB4 + blk], x1 = dx[buf][(cb + 2 * tq + 1) * KB4 + blk];
                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                            : "r"(af[mi][2 * h]), "r"(af[mi][2 * h + 1]), "r"(bf[ni][h]));
                        acc[mi][ni][0] += i2f_exact(c0) * (w0 * x0);
                        acc[mi][ni][1] += i2f_exact(c1) * (w0 * x1);
                        acc[mi][ni][2] += i2f_exact(c2) * (w1 * x0);
                        acc[mi][ni][3] += i2f_exact(c3) * (w1 * x1);
                    }
                }
            }
        }
        if (st + 1 < nst) store(buf ^ 1);
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int r0 = row0 + wm * 32 + mi * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int cc = b0 + wn * 32 + ni * 8 + 2 * tq;
            if (r0 < rows) {
                if (cc < B) y[(size_t)cc * rows + r0] = acc[mi][ni][0];
                if (cc + 1 < B) y[(size_t)(cc + 1) * rows + r0] = acc[mi][ni][1];
            }
            if (r1 < rows) {
                if (cc < B) y[(size_t)cc * rows + r1] = acc[mi][ni][2];
                if (cc + 1 < B) y[(size_t)(cc + 1) * rows + r1] = acc[mi][ni][3];
            }
        }
    }
}

// The opt-in fast prompt: q8_mma_gemm and q8_mma_gemm3 over q8_rows' weights and q8_tokens' tokens.
extern "C" __global__ void __launch_bounds__(128) q8_fast_gemm(const unsigned char* w, const signed char* xq, const float* xd, float* y, int rows, int cols, int B) {
    q8_mma_tile<true>(w, xq, xd, y, rows, cols, B, blockIdx.y * 64, blockIdx.x * 64);
}

extern "C" __global__ void __launch_bounds__(128) q8_fast_gemm3(const unsigned char* w0, float* y0, int r0, const unsigned char* w1, float* y1, int r1, const unsigned char* w2, float* y2, int r2, const signed char* xq, const float* xd, int cols, int B) {
    int t = blockIdx.y, t0 = (r0 + 63) / 64, t1 = (r1 + 63) / 64;
    if (t < t0) q8_mma_tile<true>(w0, xq, xd, y0, r0, cols, B, t * 64, blockIdx.x * 64);
    else if (t < t0 + t1) q8_mma_tile<true>(w1, xq, xd, y1, r1, cols, B, (t - t0) * 64, blockIdx.x * 64);
    else q8_mma_tile<true>(w2, xq, xd, y2, r2, cols, B, (t - t0 - t1) * 64, blockIdx.x * 64);
}

// One block a row: n int8 values, value i scaled by scale(i / 32), rounded again to int8 with one
// scale for the whole row, amax / 127, nearest even, into out and *s. blockDim a multiple of 32.
template <typename Q, typename S>
__device__ __forceinline__ void round_row_by(Q q, S scale, signed char* out, float* s, int n) {
    __shared__ float red[32];
    float a = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a = fmaxf(a, fabsf((float)q(i) * scale(i / 32)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if (threadIdx.x == 0) red[0] = a;
    }
    __syncthreads();
    float sc = red[0] / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (signed char)__float2int_rn((float)q(i) * scale(i / 32) * inv);
    if (threadIdx.x == 0) *s = sc;
}
template <typename S>
__device__ __forceinline__ void round_row(const signed char* q, S scale, signed char* out, float* s, int n) {
    round_row_by([&](int i) { return (int)q[i]; }, scale, out, s, n);
}

// The fast prompt's weights, once at placement: each row of a split Q8_0 matrix (rows x cols) rounded
// again with one scale for the row. out holds rows*cols int8, then rows f32 scales.
extern "C" __global__ void q8_rows(const unsigned char* w, unsigned char* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* d = (const unsigned short*)(w + (size_t)rows * cols) + (size_t)r * (cols / 32);
    auto scale = [&](int k) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(d[k])); return f; };
    round_row((const signed char*)w + (size_t)r * cols, scale, (signed char*)out + (size_t)r * cols, (float*)(out + (size_t)rows * cols) + r, cols);
}
// q8_rows over a 4-bit matrix (split_q4_0's layout): each weight read as its Q8_0 widening,
// nibble - 8 with the block's scale, so a row rounds to the bits of its widening's q8_rows.
extern "C" __global__ void q4_rows(const unsigned char* w, unsigned char* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* d = wscales<true>(w, rows, cols) + (size_t)r * (cols / 32);
    auto scale = [&](int k) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(d[k])); return f; };
    const unsigned char* q = w + (size_t)r * (cols / 2);
    auto nib = [&](int i) { int o = i & 31; unsigned b = q[(size_t)(i >> 5) * 16 + (o & 15)]; return (int)((o >= 16 ? b >> 4 : b) & 15u) - 8; };
    round_row_by(nib, scale, (signed char*)out + (size_t)r * cols, (float*)(out + (size_t)rows * cols) + r, cols);
}

// One block of 256 rounds one token's values, held four to a float4 in v (cols a multiple of 4, at most
// 4096; slots past the row zero), to int8 with one scale, amax / 127, nearest even: into tq's row and
// t[blockIdx.x].
__device__ __forceinline__ void round_token(float4 (&v)[4], unsigned char* tq, float* t, int cols) {
    __shared__ float red[8];
    int n4 = cols / 4;
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; j++) a = fmaxf(a, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    a = red[0];
    #pragma unroll
    for (int w = 1; w < 8; w++) a = fmaxf(a, red[w]);
    float s = a / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    char4* out = (char4*)(tq + (size_t)blockIdx.x * cols);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = threadIdx.x + 256 * j;
        if (i < n4) out[i] = make_char4(__float2int_rn(v[j].x * inv), __float2int_rn(v[j].y * inv), __float2int_rn(v[j].z * inv), __float2int_rn(v[j].w * inv));
    }
    if (threadIdx.x == 0) t[blockIdx.x] = s;
}

// The fast prompt's tokens: each token's f32 values rounded once with one scale for the token, into
// tq and t[token]. One block of 256 a token; the values are read once and held in registers.
extern "C" __global__ void __launch_bounds__(256) q8_tokens(const float* x, unsigned char* tq, float* t, int cols) {
    const float4* xr = (const float4*)(x + (size_t)blockIdx.x * cols);
    float4 v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = threadIdx.x + 256 * j;
        v[j] = i < cols / 4 ? xr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    round_token(v, tq, t, cols);
}

// The fast prompt's swiglu: silu(gate) * up, each value as swiglu computes it, rounded per token as
// q8_tokens rounds it, in one pass: the f32 product is never stored. g and u 16-byte aligned.
extern "C" __global__ void __launch_bounds__(256) swiglu_tokens(const float* g, const float* u, unsigned char* tq, float* t, int cols) {
    const float4* gr = (const float4*)(g + (size_t)blockIdx.x * cols);
    const float4* ur = (const float4*)(u + (size_t)blockIdx.x * cols);
    float4 v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = threadIdx.x + 256 * j;
        float4 a = i < cols / 4 ? gr[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = i < cols / 4 ? ur[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v[j] = make_float4(LX_DIV(a.x, 1.0f + LX_EXP(-a.x)) * b.x, LX_DIV(a.y, 1.0f + LX_EXP(-a.y)) * b.y,
                           LX_DIV(a.z, 1.0f + LX_EXP(-a.z)) * b.z, LX_DIV(a.w, 1.0f + LX_EXP(-a.w)) * b.w);
    }
    round_token(v, tq, t, cols);
}

// Two f32 to one f16 pair, lo in the low half: the order an mma fragment holds neighbouring columns in.
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
// dhalf::split's low half of x as a float: x less x rounded to f16 (exact in f32), times 2^11.
__device__ __forceinline__ float h_lo(float x) {
    unsigned short h;
    float hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(h));
    return (x - hi) * 2048.0f;
}
__device__ __forceinline__ void mma16816(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Halves per shared row of a K or V tile: 128 + 8, so the eight rows one fragment or ldmatrix reads
// start in eight different groups of four banks.
#define AM_P 136

// --warp level 3's attention scores (G15, as attn8.rs on the CPU): the keys of one KV head, centred
// by their mean over the positions scored, each position's head rounded to i8 at one scale; each
// query head to i8 at one scale; a score the exact int32 dot, turned to f32 once and scaled by
// (query scale * scale) * key scale. Each step is attn8's arithmetic in attn8's order.
//
__device__ __forceinline__ float f16f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
// Blocks of (32, 32) threads, one a 32 dimensions of the cache (prep_columns): all 1024 load a tile
// of 256 positions into shared memory as f32, then thread (x, 0) takes dimension x's in position
// order, a full tile unrolled so its reads run ahead of the chain of steps.
// PREP_WALK_FROM starts at position `from`, so a walk carried on from an earlier chunk takes the
// same positions in the same order as one from position 0.
#define PREP_WALK(cache, e, kvd, top, x, y, STEP) PREP_WALK_FROM(cache, e, kvd, 0, top, x, y, STEP)
#define PREP_WALK_FROM(cache, e, kvd, from, top, x, y, STEP)                                      \
    __shared__ float tile[256][33];                                                               \
    for (int t0 = from; t0 < top; t0 += 256) {                                                    \
        for (int r = y; r < 256; r += 32) {                                                       \
            int t = t0 + r;                                                                       \
            tile[r][x] = (t < top && e < kvd) ? f16f(cache[(size_t)t * kvd + e]) : 0.0f;           \
        }                                                                                         \
        __syncthreads();                                                                          \
        if (y == 0) {                                                                             \
            int n = min(256, top - t0);                                                           \
            if (n == 256) {                                                                       \
                _Pragma("unroll 64") for (int r = 0; r < 256; r++) STEP(tile[r][x]);               \
            } else {                                                                              \
                for (int r = 0; r < n; r++) STEP(tile[r][x]);                                     \
            }                                                                                     \
        }                                                                                         \
        __syncthreads();                                                                          \
    }

// The centre: dimension e's mean over positions 0..top-1 of the f16 cache, summed in order.
extern "C" __global__ void key_centre(const unsigned short* kc, float* centre, int top, int kvd) {
    int x = threadIdx.x, y = threadIdx.y, e = blockIdx.x * 32 + x;
    float s = 0.0f;
#define CENTRE_STEP(v) s = s + (v)
    PREP_WALK(kc, e, kvd, top, x, y, CENTRE_STEP)
#undef CENTRE_STEP
    if (y == 0 && e < kvd) centre[e] = s / (float)max(top, 1);
}

// Positions 0..top-1 of every KV head: block (t, kvh) of one warp. kq is laid out as the cache is
// (t * kvd + kvh * 128 + d), ks one scale per (t, kvh). Each centred head is turned before it rounds.
extern "C" __global__ void keys_q8(const unsigned short* kc, const float* centre, signed char* kq, float* ks, int nkv, float hs) {
    int t = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x, kvd = nkv * 128;
    size_t at = (size_t)t * kvd + kvh * 128 + 4 * lane;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] = f16f(kc[at + j]) - centre[kvh * 128 + 4 * lane + j];
    turn_head(v, lane, hs);
    round_head(v, kq + at - 4 * lane, ks + (size_t)t * nkv + kvh, lane);
}

// n query heads of 128, one warp each, each turned before it rounds.
extern "C" __global__ void queries_q8(const float* q, signed char* qq, float* qd, int n, float hs) {
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;
    float4 x = *(const float4*)&q[(size_t)i * 128 + 4 * lane];
    float v[4] = {x.x, x.y, x.z, x.w};
    turn_head(v, lane, hs);
    round_head(v, qq + (size_t)i * 128, qd + i, lane);
}

// A chunk's attention for hd == 128 over an f16 cache, on tensor cores (FlashAttention-2): one block
// of four warps per (KV head, 64 query vectors), each warp 16 of them, walking the cache in tiles of
// 64 positions with a running max and sum. Q and the probabilities are rounded to f16 for the
// products; every sum is f32. Query vector g is head kvh*G + g%G of row g/G, as attn_flash's.
// Lane (r, c) = (lane / 4, lane % 4) holds query vectors 16w + r and 16w + r + 8 of the block.
// Q8: the scores are level 3's, from queries_q8's qq and qd and keys_q8's kq and ks; the key tile is
// then 64 rows of 144 bytes in Ks's room, with the tile's 64 key scales after them.
// Level 6 (W-L6a): attn8::exp_q_bits, bit for bit. 2^(n / 2^16): the whole part into the exponent
// field, the Q16 fraction f into the mantissa as f*(C1 + (2^16 - C1)*f/2^16)/2^16; 0 below 2^-126.
__device__ __forceinline__ float exp_q(int n) {
    int i = n >> 16;
    if (i < -126) return 0.0f;
    i = min(i, 127);
    unsigned long long f = (unsigned)(n & 0xffff);
    unsigned long long m = (f * (43274ull + (((65536ull - 43274ull) * f) >> 16))) >> 16;
    return __uint_as_float(((unsigned)(i + 127) << 23) | ((unsigned)m << 7));
}

// Level 10 (§3 [A]): attn8::exp_s_bits, bit for bit. 2^(n / 2^16) as the float whose bits are
// n*2^7 + 127*2^23 - attn8::EXP_S_C, the fraction landing in the mantissa linearly; 0 where the
// exponent field would fall below 1.
__device__ __forceinline__ float exp_s(int n) {
    long long b = (long long)n * 128 + (127ll << 23) - 486408ll;
    if (b < (1ll << 23)) return 0.0f;
    return __uint_as_float((unsigned)min(b, 0x7f7fffffll));
}

// The softmax's e^d: expf (IX 0), or of d * attn8::EXP_SCALE to nearest even (saturating, so a
// masked score gives 0) exp_q at level 6 (IX 1) and exp_s at level 10 (IX 2).
template <int IX>
__device__ __forceinline__ float sm_exp(float d) {
    if (IX == 1) return exp_q(__float2int_rn(d * (1.44269504088896340736f * 65536.0f)));
    if (IX == 2) return exp_s(__float2int_rn(d * (1.44269504088896340736f * 65536.0f)));
    return LX_EXP(d);
}

// Level 9 (W-L9a): the values as attn8::ValsQ8 rounds them, each (KV head, dimension) to i8 at its
// amax over positions 0..top-1 / 127, ties to even. vals_scale makes the scales, one thread a
// (KV head, dimension) as key_centre's walk, the maximum taken in position order.
extern "C" __global__ void vals_scale(const unsigned short* vc, float* vs, int top, int kvd) {
    int x = threadIdx.x, y = threadIdx.y, e = blockIdx.x * 32 + x;
    float m = 0.0f;
#define AMAX_STEP(v) m = fmaxf(m, fabsf(v))
    PREP_WALK(vc, e, kvd, top, x, y, AMAX_STEP)
#undef AMAX_STEP
    if (y == 0 && e < kvd) vs[e] = m / 127.0f;
}

// key_centre and vals_scale carried across a prompt's chunks: the sum (or the maximum) over positions
// 0..from-1, left in sums (maxes) by the chunk before, is walked on over from..top-1 and left there
// for the next. The adds are key_centre's, in its order, so the centre has the same bits; a maximum
// has no order. from 0 starts afresh.
extern "C" __global__ void key_centre_carry(const unsigned short* kc, float* centre, float* sums, int from, int top, int kvd) {
    int x = threadIdx.x, y = threadIdx.y, e = blockIdx.x * 32 + x;
    float s = (from > 0 && e < kvd) ? sums[e] : 0.0f;
#define CENTRE_STEP(v) s = s + (v)
    PREP_WALK_FROM(kc, e, kvd, from, top, x, y, CENTRE_STEP)
#undef CENTRE_STEP
    if (y == 0 && e < kvd) {
        sums[e] = s;
        centre[e] = s / (float)max(top, 1);
    }
}
extern "C" __global__ void vals_scale_carry(const unsigned short* vc, float* vs, float* maxes, int from, int top, int kvd) {
    int x = threadIdx.x, y = threadIdx.y, e = blockIdx.x * 32 + x;
    float m = (from > 0 && e < kvd) ? maxes[e] : 0.0f;
#define AMAX_STEP(v) m = fmaxf(m, fabsf(v))
    PREP_WALK_FROM(vc, e, kvd, from, top, x, y, AMAX_STEP)
#undef AMAX_STEP
    if (y == 0 && e < kvd) {
        maxes[e] = m;
        vs[e] = m / 127.0f;
    }
}

// Where position j (0..63) of a tile goes in a dimension's 64 bytes: the order in which a lane's u8 P
// fragments of attn_mma_body hold their positions, so a lane's four positions are four adjacent bytes.
__device__ __forceinline__ int pv_slot(int j) {
    int nt = j >> 3, w = j & 7;
    return (nt >> 2) * 32 + ((nt & 3) >> 1) * 16 + (w >> 1) * 4 + (nt & 1) * 2 + (w & 1);
}

// The bytes, block (tile, kvh) of 128 threads, one a dimension: vq[((tile * nkv + kvh) * 128 + d) * 64
// + pv_slot(t % 64)] for position t of the tile, 0 past top.
extern "C" __global__ void vals_q8(const unsigned short* vc, const float* vs, signed char* vq, int top, int nkv) {
    int tile = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x, kvd = nkv * 128;
    float s = vs[kvh * 128 + d];
    float id = s > 0.0f ? 1.0f / s : 0.0f;
    signed char* out = vq + ((size_t)(tile * nkv + kvh) * 128 + d) * 64;
    // Slot 4g + k holds position j of nt = 4(g / 8) + 2((g / 4) % 2) + k / 2, w = 2(g % 4) + k % 2
    // (pv_slot's inverse), so each group of four slots is one 32-bit store.
    #pragma unroll
    for (int g = 0; g < 16; g++) {
        unsigned word = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int nt = 4 * (g >> 3) + 2 * ((g >> 2) & 1) + (k >> 1), w = 2 * (g & 3) + (k & 1);
            int t = tile * 64 + nt * 8 + w;
            signed char b = t < top ? (signed char)__float2int_rn(__fmul_rn(f16f(vc[(size_t)t * kvd + kvh * 128 + d]), id)) : 0;
            word |= (unsigned)(unsigned char)b << (8 * k);
        }
        *(unsigned*)&out[4 * g] = word;
    }
}

// A weight against the running maximum (at most 1) to u8 in steps of 1/255, down after the dither, as
// attn8::p_bytes rounds each weight (no contraction: the multiply and the add each round).
__device__ __forceinline__ unsigned pv_byte(float w, float dt) {
    return (unsigned)min(max((int)floorf(__fadd_rn(__fmul_rn(w, 255.0f), dt)), 0), 255);
}
__device__ __forceinline__ unsigned pv_pack(float w0, float w1, float w2, float w3, const float* dt) {
    return pv_byte(w0, dt[0]) | (pv_byte(w1, dt[1]) << 8) | (pv_byte(w2, dt[8]) << 16) | (pv_byte(w3, dt[9]) << 24);
}

// RQ: att is not written; aq and ad get the bytes and scales quant_q8 would make of it.
// DH (BS-05): Q and P each as two f16 halves (dhalf::split), the low halves' products scaled by 2^-11
// into the scores and into each key tile's P V, which starts from zero and is folded into o on the
// CUDA cores, so no accumulator chains across tiles.
// SP (WB11): after the keys' tiles come tiles of pages, each page one key (kqp, ksp, vp); dm holds a
// byte a (group of gr rows, KV head, block of 128 keys), set where the group reads the block key by
// key, and the pages before the band keys ahead of the group's first row are read where it is not.
// KM: blockIdx.x the row group and blockIdx.y the KV head, so a KV head's blocks are launched
// together and the blocks on the card at once read one head's keys.
template <bool Q8, int IX, bool PV, bool RQ = false, bool DH = false, bool SP = false, bool KM = false>
__device__ __forceinline__ void attn_mma_body(float* att, const float* q, const signed char* qq, const float* qd, const unsigned short* kc,
                                              const signed char* kq, const float* ksc, const unsigned short* vc,
                                              const signed char* vq, const float* vsc,
                                              int nh, int nkv, const int* posp, float scale, int B,
                                              signed char* aq = nullptr, float* ad = nullptr,
                                              const float* sb = nullptr, int seg = 1, int ns = 0,
                                              const signed char* kqp = nullptr, const float* ksp = nullptr, const unsigned short* vp = nullptr,
                                              const unsigned char* dm = nullptr, int nblk = 0, int gr = 1, int band = 0) {
    __shared__ __align__(16) unsigned short Ks[64 * AM_P];
    __shared__ __align__(16) unsigned short Vs[64 * AM_P];
    signed char* K8 = (signed char*)Ks;
    float* kss = (float*)(K8 + 64 * 144);
    // PV: the tile's value bytes, 128 dimensions of 80 (64 and a pad, so a warp's loads take every bank
    // once), then the tile's 64 dithers.
    signed char* V8 = (signed char*)Vs;
    float* dth = (float*)(V8 + 128 * 80);
    const int hd = 128;
    int kvh = KM ? blockIdx.y : blockIdx.x, G = nh / nkv, kvd = nkv * hd, p0 = *posp, ng = B * G;
    // The last query vectors see the most positions, so their blocks start first.
    int g0 = (KM ? gridDim.x - 1 - blockIdx.x : gridDim.y - 1 - blockIdx.y) * 64;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    int top = p0 + (min(g0 + 64, ng) - 1) / G + 1;
    int ga = g0 + 16 * warp + r, gb = ga + 8;
    int pa = ga < ng ? p0 + ga / G : -1, pb = gb < ng ? p0 + gb / G : -1;
    size_t ia = ((size_t)(ga / G) * nh + kvh * G + ga % G), ib = ((size_t)(gb / G) * nh + kvh * G + gb % G);
    const float* qa = ga < ng ? q + ia * hd : nullptr;
    const float* qb = gb < ng ? q + ib * hd : nullptr;
    unsigned qf[8][4], ql[DH ? 8 : 1][4];
    int qi[4][4];
    float fa = 0.0f, fb = 0.0f;
    if (Q8) {
        // m16n8k32's A: a0 row r bytes 4c.., a1 row r+8, a2 and a3 the same 16 bytes on.
        const signed char* xa = ga < ng ? qq + ia * hd : nullptr;
        const signed char* xb = gb < ng ? qq + ib * hd : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int d = 32 * ks + 4 * c;
            qi[ks][0] = xa ? *(const int*)&xa[d] : 0;
            qi[ks][1] = xb ? *(const int*)&xb[d] : 0;
            qi[ks][2] = xa ? *(const int*)&xa[d + 16] : 0;
            qi[ks][3] = xb ? *(const int*)&xb[d + 16] : 0;
        }
        fa = ga < ng ? qd[ia] * scale : 0.0f;
        fb = gb < ng ? qd[ib] * scale : 0.0f;
    } else {
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int d = 16 * ks + 2 * c;
            float2 x0 = qa ? *(const float2*)&qa[d] : make_float2(0.0f, 0.0f), x2 = qa ? *(const float2*)&qa[d + 8] : make_float2(0.0f, 0.0f);
            float2 x1 = qb ? *(const float2*)&qb[d] : make_float2(0.0f, 0.0f), x3 = qb ? *(const float2*)&qb[d + 8] : make_float2(0.0f, 0.0f);
            qf[ks][0] = h2(x0.x, x0.y);
            qf[ks][1] = h2(x1.x, x1.y);
            qf[ks][2] = h2(x2.x, x2.y);
            qf[ks][3] = h2(x3.x, x3.y);
            if (DH) {
                ql[ks][0] = h2(h_lo(x0.x), h_lo(x0.y));
                ql[ks][1] = h2(h_lo(x1.x), h_lo(x1.y));
                ql[ks][2] = h2(h_lo(x2.x), h_lo(x2.y));
                ql[ks][3] = h2(h_lo(x3.x), h_lo(x3.y));
            }
        }
    }
    float ma = -3.0e38f, mb = -3.0e38f, la = 0.0f, lb = 0.0f, o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const int top_all = top, tiles_r = (top + 63) >> 6;
    const int pages = SP ? max(p0 + g0 / G / gr * gr - band, 0) / 128 * 8 : 0, tiles_p = SP ? (pages + 63) >> 6 : 0;
    const unsigned char* const dmg = SP ? dm + (size_t)(g0 / G / gr * nkv + kvh) * nblk : nullptr;
    const signed char* const kq_all = kq;
    const float* const ks_all = ksc;
    const unsigned short* const vc_all = vc;
    for (int ti = 0; ti < tiles_r + tiles_p; ti++) {
        const bool far = SP && ti >= tiles_r;
        const int t0 = (far ? ti - tiles_r : ti) * 64, top = far ? pages : top_all;
        const signed char* const kq = far ? kqp : kq_all;
        const float* const ksc = far ? ksp : ks_all;
        const unsigned short* const vc = far ? vp : vc_all;
        if (SP) {
            // A tile of keys in a block read a page at a time, or of pages all read key by key, is passed over.
            bool read = !far && dmg[t0 >> 7];
#pragma unroll
            for (int j = 0; j < 8; j++) read = read || (far && (t0 >> 3) + j < (pages >> 3) && !dmg[(t0 >> 3) + j]);
            if (!read) continue;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int i = threadIdx.x + 128 * u, row = i >> 4, col = (i & 15) * 8, t = t0 + row;
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            size_t at = (size_t)t * kvd + kvh * hd + col;
            if (!Q8) *(uint4*)&Ks[row * AM_P + col] = t < top ? *(const uint4*)&kc[at] : z;
            if (!PV) *(uint4*)&Vs[row * AM_P + col] = t < top ? *(const uint4*)&vc[at] : z;
        }
        if (PV) {
            // vals_q8 wrote the tile 0 past the chunk's last position; this block reads to its own top.
            const signed char* src = vq + (size_t)((t0 >> 6) * nkv + kvh) * 128 * 64;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = threadIdx.x + 128 * u, row = i >> 2, col = (i & 3) * 16;
                *(uint4*)&V8[row * 80 + col] = *(const uint4*)&src[row * 64 + col];
            }
            // attn8::dither, in double as it is there.
            if (threadIdx.x < 64) {
                double x = (double)(t0 + threadIdx.x) * 0.6180339887498949;
                dth[threadIdx.x] = (float)(x - trunc(x));
            }
        }
        if (Q8) {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = threadIdx.x + 128 * u, row = i >> 3, col = (i & 7) * 16, t = t0 + row;
                *(uint4*)&K8[row * 144 + col] = t < top ? *(const uint4*)&kq[(size_t)t * kvd + kvh * hd + col] : make_uint4(0u, 0u, 0u, 0u);
            }
            if (threadIdx.x < 64) kss[threadIdx.x] = t0 + threadIdx.x < top ? ksc[(size_t)(t0 + threadIdx.x) * nkv + kvh] : 0.0f;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            if (Q8) {
                // m16n8k32's B: b0 key nt*8 + r, bytes 4c..; b1 the same 16 bytes on.
                const signed char* kr = &K8[(nt * 8 + r) * 144 + 4 * c];
                int ci[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ks++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3])
                        : "r"(qi[ks][0]), "r"(qi[ks][1]), "r"(qi[ks][2]), "r"(qi[ks][3]), "r"(*(const int*)&kr[32 * ks]), "r"(*(const int*)&kr[32 * ks + 16]));
                float k0 = kss[nt * 8 + 2 * c], k1 = kss[nt * 8 + 2 * c + 1];
                s[nt][0] = (float)ci[0] * (fa * k0);
                s[nt][1] = (float)ci[1] * (fa * k1);
                s[nt][2] = (float)ci[2] * (fb * k0);
                s[nt][3] = (float)ci[3] * (fb * k1);
                if (sb) {
                    // A tile of 64 keys lies in one segment: each query head's score of its centre.
                    // A page stands for 16 keys: ln 16 on its score, and 16 times fewer pages a segment.
                    int sg = far ? t0 / (seg >> 4) : t0 / seg;
                    float ca = ga < ng ? (far ? sb[ia * ns + sg] + 2.7725887f : sb[ia * ns + sg]) : 0.0f;
                    float cb = gb < ng ? (far ? sb[ib * ns + sg] + 2.7725887f : sb[ib * ns + sg]) : 0.0f;
                    s[nt][0] += ca;
                    s[nt][1] += ca;
                    s[nt][2] += cb;
                    s[nt][3] += cb;
                }
                continue;
            }
            const unsigned short* kr = &Ks[(nt * 8 + r) * AM_P + 2 * c];
#pragma unroll
            for (int ks = 0; ks < 8; ks++)
                mma16816(s[nt], qf[ks], *(const unsigned*)&kr[16 * ks], *(const unsigned*)&kr[16 * ks + 8]);
            if (DH) {
                float sl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 8; ks++)
                    mma16816(sl, ql[ks], *(const unsigned*)&kr[16 * ks], *(const unsigned*)&kr[16 * ks + 8]);
#pragma unroll
                for (int e = 0; e < 4; e++) s[nt][e] += sl[e] * (1.0f / 2048.0f);
            }
        }
        float xa = ma, xb = mb;
        // Level 3's scores carry their scale already.
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int t = t0 + nt * 8 + 2 * c;
            // A page is read by every row, where its block is not read key by key.
            bool f0 = far && t < top && !dmg[t >> 3], f1 = far && t + 1 < top && !dmg[(t + 1) >> 3];
            s[nt][0] = (far ? f0 && pa >= 0 : t <= pa) ? (Q8 ? s[nt][0] : s[nt][0] * scale) : -3.0e38f;
            s[nt][1] = (far ? f1 && pa >= 0 : t + 1 <= pa) ? (Q8 ? s[nt][1] : s[nt][1] * scale) : -3.0e38f;
            s[nt][2] = (far ? f0 && pb >= 0 : t <= pb) ? (Q8 ? s[nt][2] : s[nt][2] * scale) : -3.0e38f;
            s[nt][3] = (far ? f1 && pb >= 0 : t + 1 <= pb) ? (Q8 ? s[nt][3] : s[nt][3] * scale) : -3.0e38f;
            xa = fmaxf(xa, fmaxf(s[nt][0], s[nt][1]));
            xb = fmaxf(xb, fmaxf(s[nt][2], s[nt][3]));
        }
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
        float aa = sm_exp<IX>(ma - xa), ab = sm_exp<IX>(mb - xb);
        ma = xa;
        mb = xb;
        la *= aa;
        lb *= ab;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = sm_exp<IX>(s[nt][0] - xa);
            s[nt][1] = sm_exp<IX>(s[nt][1] - xa);
            s[nt][2] = sm_exp<IX>(s[nt][2] - xb);
            s[nt][3] = sm_exp<IX>(s[nt][3] - xb);
            la += s[nt][0] + s[nt][1];
            lb += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            o[j][0] *= aa;
            o[j][1] *= aa;
            o[j][2] *= ab;
            o[j][3] *= ab;
        }
        if (PV) {
            // Each tile's u8 P x i8 V summed exactly in i32 on m16n8k32 (u8.s8), then into the f32 sums
            // in steps of 1/255. A lane's A bytes for k-step kk: row r's positions 2c, 2c+1 of n-tiles
            // 4kk and 4kk+1 (a0) and of 4kk+2 and 4kk+3 (a2), row r+8's the same (a1, a3), in the
            // order vals_q8 laid each dimension's bytes (pv_slot).
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const float* dt = dth + 32 * kk + 2 * c;
                pa[kk][0] = pv_pack(s[4 * kk][0], s[4 * kk][1], s[4 * kk + 1][0], s[4 * kk + 1][1], dt);
                pa[kk][1] = pv_pack(s[4 * kk][2], s[4 * kk][3], s[4 * kk + 1][2], s[4 * kk + 1][3], dt);
                pa[kk][2] = pv_pack(s[4 * kk + 2][0], s[4 * kk + 2][1], s[4 * kk + 3][0], s[4 * kk + 3][1], dt + 16);
                pa[kk][3] = pv_pack(s[4 * kk + 2][2], s[4 * kk + 2][3], s[4 * kk + 3][2], s[4 * kk + 3][3], dt + 16);
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const signed char* vr = &V8[(8 * j + r) * 80 + 4 * c];
                int ci[4] = {0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < 2; kk++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3])
                        : "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]), "r"(*(const int*)&vr[32 * kk]), "r"(*(const int*)&vr[32 * kk + 16]));
#pragma unroll
                for (int e = 0; e < 4; e++) o[j][e] += (float)ci[e] * (1.0f / 255.0f);
            }
            continue;
        }
        if (DH) {
            // P's halves as A fragments, then each pair of dimension tiles summed over the key tile's
            // four k-steps from zero, high and low apart, and folded into o.
            unsigned ph[4][4], pl[4][4];
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const float* a = s[2 * kk];
                const float* b = s[2 * kk + 1];
                ph[kk][0] = h2(a[0], a[1]);
                ph[kk][1] = h2(a[2], a[3]);
                ph[kk][2] = h2(b[0], b[1]);
                ph[kk][3] = h2(b[2], b[3]);
                pl[kk][0] = h2(h_lo(a[0]), h_lo(a[1]));
                pl[kk][1] = h2(h_lo(a[2]), h_lo(a[3]));
                pl[kk][2] = h2(h_lo(b[0]), h_lo(b[1]));
                pl[kk][3] = h2(h_lo(b[2]), h_lo(b[3]));
            }
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                float th[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                float tl[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const unsigned short* vr = &Vs[(kk * 16 + (lane & 15)) * AM_P + ((lane >> 4) << 3)];
                    unsigned b0, b1, b2, b3;
                    unsigned addr = (unsigned)__cvta_generic_to_shared(vr + 8 * j);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                    mma16816(th[0], ph[kk], b0, b1);
                    mma16816(th[1], ph[kk], b2, b3);
                    mma16816(tl[0], pl[kk], b0, b1);
                    mma16816(tl[1], pl[kk], b2, b3);
                }
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    o[j][e] += th[0][e] + tl[0][e] * (1.0f / 2048.0f);
                    o[j + 1][e] += th[1][e] + tl[1][e] * (1.0f / 2048.0f);
                }
            }
            continue;
        }
        // The scores' accumulator layout over two n-tiles is the A fragment of one k-step of 16 positions.
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            unsigned pf[4] = {h2(s[2 * kk][0], s[2 * kk][1]), h2(s[2 * kk][2], s[2 * kk][3]),
                              h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
            const unsigned short* vr = &Vs[(kk * 16 + (lane & 15)) * AM_P + ((lane >> 4) << 3)];
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                unsigned b0, b1, b2, b3;
                unsigned addr = (unsigned)__cvta_generic_to_shared(vr + 8 * j);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma16816(o[j], pf, b0, b1);
                mma16816(o[j + 1], pf, b2, b3);
            }
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    // PV: each dimension's value scale, which the integer sums left out.
    if (PV) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float2 v = *(const float2*)&vsc[kvh * hd + 8 * j + 2 * c];
            o[j][0] *= v.x;
            o[j][1] *= v.y;
            o[j][2] *= v.x;
            o[j][3] *= v.y;
        }
    }
    if (RQ) {
        // A row's block of 32 dimensions 32m.. is j = 4m..4m+3 of the four lanes sharing r (c = 0..3),
        // two values each: its largest magnitude in two shuffles, then quant_q8's rounding.
        size_t ra = ((size_t)(ga / G) * nh + kvh * G + ga % G) * hd, rb = ((size_t)(gb / G) * nh + kvh * G + gb % G) * hd;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            float va[8], vb[8], xa = 0.0f, xb = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                int j = 4 * m + jj;
                va[2 * jj] = o[j][0] / la;
                va[2 * jj + 1] = o[j][1] / la;
                vb[2 * jj] = o[j][2] / lb;
                vb[2 * jj + 1] = o[j][3] / lb;
                xa = fmaxf(xa, fmaxf(fabsf(va[2 * jj]), fabsf(va[2 * jj + 1])));
                xb = fmaxf(xb, fmaxf(fabsf(vb[2 * jj]), fabsf(vb[2 * jj + 1])));
            }
#pragma unroll
            for (int o2 = 1; o2 < 4; o2 <<= 1) {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, o2));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, o2));
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                if ((h ? gb : ga) >= ng) continue;
                const float* v = h ? vb : va;
                float s = (h ? xb : xa) / 127.0f;
                float inv = s > 0.0f ? 1.0f / s : 0.0f;
                size_t base = h ? rb : ra;
#pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    char2 b2 = make_char2((signed char)__float2int_rn(v[2 * jj] * inv), (signed char)__float2int_rn(v[2 * jj + 1] * inv));
                    *(char2*)&aq[base + 8 * (4 * m + jj) + 2 * c] = b2;
                }
                if (c == 0) ad[(base >> 5) + m] = s;
            }
        }
        return;
    }
    if (ga < ng) {
        float* out = att + ((size_t)(ga / G) * nh + kvh * G + ga % G) * hd + 2 * c;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2*)&out[8 * j] = make_float2(o[j][0] / la, o[j][1] / la);
    }
    if (gb < ng) {
        float* out = att + ((size_t)(gb / G) * nh + kvh * G + gb % G) * hd + 2 * c;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2*)&out[8 * j] = make_float2(o[j][2] / lb, o[j][3] / lb);
    }
}

extern "C" __global__ void __launch_bounds__(128) attn_mma_h(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                             int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<false, 0, false>(att, q, nullptr, nullptr, kc, nullptr, nullptr, vc, nullptr, nullptr, nh, nkv, posp, scale, B);
}
extern "C" __global__ void __launch_bounds__(128) attn_mma_hq(signed char* aq, float* ad, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                              int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<false, 0, false, true>(nullptr, q, nullptr, nullptr, kc, nullptr, nullptr, vc, nullptr, nullptr, nh, nkv, posp, scale, B, aq, ad);
}

// O-40: decode attention on the tensor cores, in attn_stream_h's splits and partials (attn_stream_combine
// reads them): K and V the cache's halves, every sum in f32 on m16n8k16. A KV head's G <= 8 query heads are rows 0..G-1 of the A fragment (rows
// 8..15 are zero), positions its columns, so each K and V row is read from shared once for all G.
// A block of 4 warps walks its split in tiles of 64 positions, warp w the tile's positions
// 16w..16w+15, each warp an online softmax of its own. K and V come into shared by cp.async: the
// tile's V while its scores are taken, the next tile's K while its P V is. The warps are merged at
// the end as attn_stream_h merges them. blockIdx.z is a row of a verify, as attn_stream_h's.
// DH takes Q and P each as two f16 halves (dhalf::split), as attn_mma_hh does: every tile's
// low-half products summed apart from zero and folded in at 2^-11. The high halves' scores are summed
// eight products at a time from zero (m16n8k8) and added in f32, because the tensor cores' chained
// accumulator rounds its adds coarser than f32 does: chained, the decode erred 3 to 4.6 times
// attn_partial_h against f64; so, 0.6 to 1.9 times. P8 (attn_stream_dh_h, the one launched) sums the
// high half of P V the same way; without it P V is sixteen at a time: 4% faster, and 1.93 times on the worst seed.
// Without DH, Q and P are rounded to f16 alone (attn_mma_h's rounding): about 1,000 times
// attn_partial_h's error against f64, which changes the 30B's text.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool on) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(src), "r"(on ? 16 : 0) : "memory");
}
// STRICT's prefill attention on the tensor cores: Q and P each as two f16 halves (dhalf::split),
// every key tile's products folded into the row's f32 sums. A block of W warps takes 16 W rows of one
// KV head's query heads, each warp 16 rows of the A fragment. K and V come into shared by cp.async (AS):
// the tile's V while its scores are taken, the next tile's K while its P V is.
// KM: a KV head's row groups are consecutive blocks (blockIdx.x the group, blockIdx.y the KV head),
// so the blocks on the card at once read fewer heads' keys. LM: K's fragments by ldmatrix.
// PROBE (tests only): 1 streams K and V as the kernel does and computes nothing, a checksum of what
// it read written to att; 2 reads one tile of K and V and computes every tile from it.
template <int W, bool AS, bool KM, bool LM, int PROBE = 0>
__device__ __forceinline__ void attn_hh_body(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                             int nh, int nkv, const int* posp, float scale, int B) {
    __shared__ __align__(16) unsigned short Ks[64 * AM_P];
    __shared__ __align__(16) unsigned short Vs[64 * AM_P];
    const int hd = 128, NT = 32 * W, R = 16 * W;
    int kvh = KM ? blockIdx.y : blockIdx.x, G = nh / nkv, kvd = nkv * hd, p0 = *posp, ng = B * G;
    int g0 = KM ? (gridDim.x - 1 - blockIdx.x) * R : (gridDim.y - 1 - blockIdx.y) * R;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    const int top = p0 + (min(g0 + R, ng) - 1) / G + 1, tiles = (top + 63) >> 6;
    int ga = g0 + 16 * warp + r, gb = ga + 8;
    int pa = ga < ng ? p0 + ga / G : -1, pb = gb < ng ? p0 + gb / G : -1;
    size_t ia = ((size_t)(ga / G) * nh + kvh * G + ga % G), ib = ((size_t)(gb / G) * nh + kvh * G + gb % G);
    const float* qa = ga < ng ? q + ia * hd : nullptr;
    const float* qb = gb < ng ? q + ib * hd : nullptr;
    unsigned qf[8][4], ql[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int d = 16 * ks + 2 * c;
        float2 x0 = qa ? *(const float2*)&qa[d] : make_float2(0.0f, 0.0f), x2 = qa ? *(const float2*)&qa[d + 8] : make_float2(0.0f, 0.0f);
        float2 x1 = qb ? *(const float2*)&qb[d] : make_float2(0.0f, 0.0f), x3 = qb ? *(const float2*)&qb[d + 8] : make_float2(0.0f, 0.0f);
        qf[ks][0] = h2(x0.x, x0.y);
        qf[ks][1] = h2(x1.x, x1.y);
        qf[ks][2] = h2(x2.x, x2.y);
        qf[ks][3] = h2(x3.x, x3.y);
        ql[ks][0] = h2(h_lo(x0.x), h_lo(x0.y));
        ql[ks][1] = h2(h_lo(x1.x), h_lo(x1.y));
        ql[ks][2] = h2(h_lo(x2.x), h_lo(x2.y));
        ql[ks][3] = h2(h_lo(x3.x), h_lo(x3.y));
    }
    float ma = -3.0e38f, mb = -3.0e38f, la = 0.0f, lb = 0.0f, o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    unsigned ck = 0u;
    // A tile's 64 rows of 128 halves are 1024 pieces of 16 bytes, NT threads a pass.
#define HH_LOAD(S, SRC, T0) _Pragma("unroll") for (int u = 0; u < 1024 / NT; u++) { \
        int i = threadIdx.x + NT * u, row = i >> 4, col = (i & 15) * 8, t = (T0) + row; \
        size_t at = (size_t)t * kvd + kvh * hd + col; \
        if (AS) cp_async16(&S[row * AM_P + col], t < top ? (const void*)&SRC[at] : (const void*)SRC, t < top); \
        else *(uint4*)&S[row * AM_P + col] = t < top ? *(const uint4*)&SRC[at] : make_uint4(0u, 0u, 0u, 0u); }
    if (AS) {
        HH_LOAD(Ks, kc, 0)
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (int ti = 0; ti < tiles; ti++) {
        const int t0 = ti * 64;
        if (AS) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (PROBE != 2 || ti == 0) {
                HH_LOAD(Vs, vc, t0)
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (PROBE == 1) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                ck += (unsigned)Ks[threadIdx.x] + (unsigned)Vs[threadIdx.x];
                if (ti + 1 < tiles) {
                    HH_LOAD(Ks, kc, t0 + 64)
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                continue;
            }
        } else {
            __syncthreads();
            HH_LOAD(Ks, kc, t0)
            HH_LOAD(Vs, vc, t0)
            __syncthreads();
        }
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            // The B fragments of the tile's keys nt*8.. for each k-step: kb[ks][0] dimensions 16ks + 2c
            // of key r, kb[ks][1] eight on; by ldmatrix (LM), lane L naming key L % 8 at 16ks + 8(L / 8),
            // two k-steps an ldmatrix.
            unsigned kb[8][2];
            if (LM) {
#pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    unsigned addr = (unsigned)__cvta_generic_to_shared(&Ks[(nt * 8 + (lane & 7)) * AM_P + 16 * ks + 8 * (lane >> 3)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(kb[ks][0]), "=r"(kb[ks][1]), "=r"(kb[ks + 1][0]), "=r"(kb[ks + 1][1]) : "r"(addr));
                }
            } else {
                const unsigned short* kr = &Ks[(nt * 8 + r) * AM_P + 2 * c];
#pragma unroll
                for (int ks = 0; ks < 8; ks++) {
                    kb[ks][0] = *(const unsigned*)&kr[16 * ks];
                    kb[ks][1] = *(const unsigned*)&kr[16 * ks + 8];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 8; ks++) mma16816(s[nt], qf[ks], kb[ks][0], kb[ks][1]);
            float sl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 8; ks++) mma16816(sl, ql[ks], kb[ks][0], kb[ks][1]);
#pragma unroll
            for (int e = 0; e < 4; e++) s[nt][e] += sl[e] * (1.0f / 2048.0f);
        }
        float xa = ma, xb = mb;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int t = t0 + nt * 8 + 2 * c;
            s[nt][0] = t <= pa ? s[nt][0] * scale : -3.0e38f;
            s[nt][1] = t + 1 <= pa ? s[nt][1] * scale : -3.0e38f;
            s[nt][2] = t <= pb ? s[nt][2] * scale : -3.0e38f;
            s[nt][3] = t + 1 <= pb ? s[nt][3] * scale : -3.0e38f;
            xa = fmaxf(xa, fmaxf(s[nt][0], s[nt][1]));
            xb = fmaxf(xb, fmaxf(s[nt][2], s[nt][3]));
        }
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
        xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
        xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
        float aa = sm_exp<0>(ma - xa), ab = sm_exp<0>(mb - xb);
        ma = xa;
        mb = xb;
        la *= aa;
        lb *= ab;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s[nt][0] = sm_exp<0>(s[nt][0] - xa);
            s[nt][1] = sm_exp<0>(s[nt][1] - xa);
            s[nt][2] = sm_exp<0>(s[nt][2] - xb);
            s[nt][3] = sm_exp<0>(s[nt][3] - xb);
            la += s[nt][0] + s[nt][1];
            lb += s[nt][2] + s[nt][3];
        }
        // o's rescale by aa and ab is fused with the tile's fold below, one rounding, as attn_mma_body's
        // compiles to: the cp.async barriers between them would otherwise keep the two apart.
        const float rs[4] = {aa, aa, ab, ab};
        unsigned ph[4][4], pl[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const float* a = s[2 * kk];
            const float* b = s[2 * kk + 1];
            ph[kk][0] = h2(a[0], a[1]);
            ph[kk][1] = h2(a[2], a[3]);
            ph[kk][2] = h2(b[0], b[1]);
            ph[kk][3] = h2(b[2], b[3]);
            pl[kk][0] = h2(h_lo(a[0]), h_lo(a[1]));
            pl[kk][1] = h2(h_lo(a[2]), h_lo(a[3]));
            pl[kk][2] = h2(h_lo(b[0]), h_lo(b[1]));
            pl[kk][3] = h2(h_lo(b[2]), h_lo(b[3]));
        }
        if (AS) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (ti + 1 < tiles && PROBE != 2) {
                HH_LOAD(Ks, kc, t0 + 64)
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            float th[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float tl[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const unsigned short* vr = &Vs[(kk * 16 + (lane & 15)) * AM_P + ((lane >> 4) << 3)];
                unsigned b0, b1, b2, b3;
                unsigned addr = (unsigned)__cvta_generic_to_shared(vr + 8 * j);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma16816(th[0], ph[kk], b0, b1);
                mma16816(th[1], ph[kk], b2, b3);
                mma16816(tl[0], pl[kk], b0, b1);
                mma16816(tl[1], pl[kk], b2, b3);
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                o[j][e] = __fmaf_rn(o[j][e], rs[e], th[0][e] + tl[0][e] * (1.0f / 2048.0f));
                o[j + 1][e] = __fmaf_rn(o[j + 1][e], rs[e], th[1][e] + tl[1][e] * (1.0f / 2048.0f));
            }
        }
    }
#undef HH_LOAD
    if (PROBE == 1) {
        att[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * NT + threadIdx.x] = (float)ck;
        return;
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
    if (ga < ng) {
        float* out = att + ((size_t)(ga / G) * nh + kvh * G + ga % G) * hd + 2 * c;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2*)&out[8 * j] = make_float2(o[j][0] / la, o[j][1] / la);
    }
    if (gb < ng) {
        float* out = att + ((size_t)(gb / G) * nh + kvh * G + gb % G) * hd + 2 * c;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2*)&out[8 * j] = make_float2(o[j][2] / lb, o[j][3] / lb);
    }
}
// BS-05, STRICT's prefill attention: attn_hh_body on 8 warps. Launched by hh_launch, which reads the
// block's size from this __launch_bounds__.
extern "C" __global__ void __launch_bounds__(256) attn_mma_hh(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                              int nh, int nkv, const int* posp, float scale, int B) {
    attn_hh_body<8, true, true, true>(att, q, kc, vc, nh, nkv, posp, scale, B);
}
// d0, d1 += rows 0..7 of A times B, where A's rows 8..15 are zero and their sums are dropped.
__device__ __forceinline__ void mma16816_top(float& d0, float& d1, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    float z2 = 0.0f, z3 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(z2), "+f"(z3)
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// d0, d1 = rows 0..7 of A (16x8, rows 8..15 zero) times B (8x8), from zero.
__device__ __forceinline__ void mma1688_top(float& d0, float& d1, unsigned a0, unsigned b0) {
    float z2 = 0.0f, z3 = 0.0f;
    d0 = 0.0f;
    d1 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(z2), "+f"(z3)
                 : "r"(a0), "r"(0u), "r"(b0));
}
#define ASM_TILE 64
// A tile's 64 rows of one KV head from t0 into dst, 16 bytes a copy, 8 copies a thread of 128, then
// one commit; rows at or past b are zeros (a copy of none of its source).
__device__ __forceinline__ void asm_load(unsigned short* dst, const unsigned short* src, int t0, int a, int b, int kvd) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
        int i = threadIdx.x + 128 * u, row = i >> 4, col = (i & 15) * 8, t = t0 + row;
        bool on = t < b;
        cp_async16(&dst[row * AM_P + col], src + (size_t)(on ? t : a) * kvd + col, on);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <bool DH, bool P8 = false>
__device__ __forceinline__ void attn_stream_mma_body(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                     int nh, int nkv, const int* posp, float scale, int P) {
    __shared__ __align__(16) unsigned short kvs[2 * ASM_TILE * AM_P];
    unsigned short* Ks = kvs;
    unsigned short* Vs = kvs + ASM_TILE * AM_P;
    int kvh = blockIdx.x, sp = blockIdx.y, G = nh / nkv, kvd = nkv * 128, n = *posp + blockIdx.z + 1;
    q += (size_t)blockIdx.z * nh * 128;
    part += (size_t)blockIdx.z * nh * P * 130;
    int per = ((n + P - 1) / P + ASM_TILE - 1) / ASM_TILE * ASM_TILE;
    int a = sp * per, b = min(n, a + per);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
    // attn_mma_h's A fragment of Q, row r its query head r, dimensions 16ks + 2c.. and 8 on.
    const float* qa = r < G ? q + (size_t)(kvh * G + r) * 128 : nullptr;
    unsigned qf[8][2], ql[DH ? 8 : 1][2];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        int d = 16 * ks + 2 * c;
        float2 x0 = qa ? *(const float2*)&qa[d] : make_float2(0.0f, 0.0f), x2 = qa ? *(const float2*)&qa[d + 8] : make_float2(0.0f, 0.0f);
        qf[ks][0] = h2(x0.x, x0.y);
        qf[ks][1] = h2(x2.x, x2.y);
        if (DH) {
            ql[ks][0] = h2(h_lo(x0.x), h_lo(x0.y));
            ql[ks][1] = h2(h_lo(x2.x), h_lo(x2.y));
        }
    }
    float ma = -3.0e38f, la = 0.0f, o[16][2];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = 0.0f;
    const unsigned short* kb = kc + kvh * 128;
    const unsigned short* vb = vc + kvh * 128;
    if (a < b) asm_load(Ks, kb, a, a, b, kvd);
    for (int t0 = a; t0 < b; t0 += ASM_TILE) {
        // The tile's K is in; every warp is past the last tile's P V, so its V may be overwritten.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        asm_load(Vs, vb, t0, a, b, kvd);
        // Scores of warp w's 16 positions, two n-tiles of 8: B is K's row (position) r, dimensions
        // 16ks + 2c.. and 8 on, as attn_mma_h reads it.
        int tw = t0 + 16 * warp;
        float s[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            s[nt][0] = s[nt][1] = 0.0f;
            const unsigned short* kr = &Ks[(16 * warp + 8 * nt + r) * AM_P + 2 * c];
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                if (DH) {
                    float z0, z1, w0, w1;
                    mma1688_top(z0, z1, qf[ks][0], *(const unsigned*)&kr[16 * ks]);
                    mma1688_top(w0, w1, qf[ks][1], *(const unsigned*)&kr[16 * ks + 8]);
                    s[nt][0] += z0 + w0;
                    s[nt][1] += z1 + w1;
                } else {
                    mma16816_top(s[nt][0], s[nt][1], qf[ks][0], qf[ks][1], *(const unsigned*)&kr[16 * ks], *(const unsigned*)&kr[16 * ks + 8]);
                }
            }
            if (DH) {
                float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 8; ks++)
                    mma16816_top(l0, l1, ql[ks][0], ql[ks][1], *(const unsigned*)&kr[16 * ks], *(const unsigned*)&kr[16 * ks + 8]);
                s[nt][0] += l0 * (1.0f / 2048.0f);
                s[nt][1] += l1 * (1.0f / 2048.0f);
            }
        }
        __syncthreads();
        if (t0 + ASM_TILE < b) asm_load(Ks, kb, t0 + ASM_TILE, a, b, kvd);
        // The online softmax of head r over this warp's positions; a position past the split weighs 0.
        float x = ma;
        bool in[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                in[nt][e] = tw + 8 * nt + 2 * c + e < b;
                s[nt][e] = s[nt][e] * scale;
                if (in[nt][e]) x = fmaxf(x, s[nt][e]);
            }
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
        float al = LX_EXP(ma - x);
        ma = x;
        la *= al;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[nt][e] = in[nt][e] ? LX_EXP(s[nt][e] - x) : 0.0f;
                la += s[nt][e];
            }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            o[j][0] *= al;
            o[j][1] *= al;
        }
        // The tile's V is in (the next tile's K may not be).
        if (t0 + ASM_TILE < b) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // P V: the scores' accumulators are the A fragment of one k-step of the warp's 16 positions;
        // V's rows by ldmatrix.trans, as attn_mma_h reads them.
        unsigned p0 = h2(s[0][0], s[0][1]), p2 = h2(s[1][0], s[1][1]);
        unsigned q0 = DH ? h2(h_lo(s[0][0]), h_lo(s[0][1])) : 0u, q2 = DH ? h2(h_lo(s[1][0]), h_lo(s[1][1])) : 0u;
        const unsigned short* vr = &Vs[(16 * warp + (lane & 15)) * AM_P + ((lane >> 4) << 3)];
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            unsigned b0, b1, b2, b3;
            unsigned addr = (unsigned)__cvta_generic_to_shared(vr + 8 * j);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
            if (DH) {
                // The tile's products, high and low apart from zero, then folded into o.
                float h0 = 0.0f, h1 = 0.0f, h2_ = 0.0f, h3 = 0.0f, l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                if (P8) {
                    float e0, e1, f0, f1, e2, e3, f2, f3;
                    mma1688_top(e0, e1, p0, b0);
                    mma1688_top(f0, f1, p2, b1);
                    mma1688_top(e2, e3, p0, b2);
                    mma1688_top(f2, f3, p2, b3);
                    h0 = e0 + f0;
                    h1 = e1 + f1;
                    h2_ = e2 + f2;
                    h3 = e3 + f3;
                } else {
                    mma16816_top(h0, h1, p0, p2, b0, b1);
                    mma16816_top(h2_, h3, p0, p2, b2, b3);
                }
                mma16816_top(l0, l1, q0, q2, b0, b1);
                mma16816_top(l2, l3, q0, q2, b2, b3);
                o[j][0] += h0 + l0 * (1.0f / 2048.0f);
                o[j][1] += h1 + l1 * (1.0f / 2048.0f);
                o[j + 1][0] += h2_ + l2 * (1.0f / 2048.0f);
                o[j + 1][1] += h3 + l3 * (1.0f / 2048.0f);
            } else {
                mma16816_top(o[j][0], o[j][1], p0, p2, b0, b1);
                mma16816_top(o[j + 1][0], o[j + 1][1], p0, p2, b2, b3);
            }
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    // Every warp is past its last read of the tiles: they become the merge's wm[4][8], wl[4][8], wo[4][8][128].
    __syncthreads();
    float* fs = (float*)kvs;
    if (c == 0) {
        fs[warp * 8 + r] = ma;
        fs[32 + warp * 8 + r] = la;
    }
#pragma unroll
    for (int j = 0; j < 16; j++) *(float2*)&fs[64 + (warp * 8 + r) * 128 + 8 * j + 2 * c] = make_float2(o[j][0], o[j][1]);
    __syncthreads();
    int d = threadIdx.x;
    for (int j = 0; j < G; j++) {
        float M = fmaxf(fmaxf(fs[j], fs[8 + j]), fmaxf(fs[16 + j], fs[24 + j])), num = 0.0f, den = 0.0f;
#pragma unroll
        for (int x = 0; x < 4; x++) {
            float cw = LX_EXP(fs[x * 8 + j] - M);
            num = fmaf(cw, fs[64 + (x * 8 + j) * 128 + d], num);
            den = fmaf(cw, fs[32 + x * 8 + j], den);
        }
        float* p = part + ((size_t)(kvh * G + j) * P + sp) * 130;
        p[2 + d] = num;
        if (d == 0) {
            p[0] = M;
            p[1] = den;
        }
    }
}
extern "C" __global__ void __launch_bounds__(128, 2) attn_stream_dh_h(float* part, const float* q, const unsigned short* kc,
                                                                      const unsigned short* vc, int nh, int nkv, const int* posp,
                                                                      float scale, int P) {
    attn_stream_mma_body<true, true>(part, q, kc, vc, nh, nkv, posp, scale, P);
}

// Level 3: queries_q8's and keys_q8's bytes and scales for the scores, the f16 cache's values.
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                              const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<true, 0, false>(att, nullptr, qq, qd, nullptr, kq, ks, vc, nullptr, nullptr, nh, nkv, posp, scale, B);
}

// Level 6: level 3's, with the softmax's exponentials in integers (exp_q).
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8x(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                               const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<true, 1, false>(att, nullptr, qq, qd, nullptr, kq, ks, vc, nullptr, nullptr, nh, nkv, posp, scale, B);
}

// Level 9: level 6's, with the weighted sums u8 P x i8 V (vals_scale's and vals_q8's).
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8p(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                               const signed char* vq, const float* vs, int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<true, 1, true>(att, nullptr, qq, qd, nullptr, kq, ks, nullptr, vq, vs, nh, nkv, posp, scale, B);
}

// Level 10: every gear, so level 9's u8 P x i8 V with the softmax's exponentials first-order (exp_s).
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8ps(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                                const signed char* vq, const float* vs, int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<true, 2, true>(att, nullptr, qq, qd, nullptr, kq, ks, nullptr, vq, vs, nh, nkv, posp, scale, B);
}

// WB10: level 3's over keys each rounded about its own segment's centre (seg positions a segment, ns
// segments), sb a score of every segment's centre for each query head, added to that segment's scores.
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8s(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                               const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B,
                                                               const float* sb, int seg, int ns) {
    attn_mma_body<true, 0, false>(att, nullptr, qq, qd, nullptr, kq, ks, vc, nullptr, nullptr, nh, nkv, posp, scale, B, nullptr, nullptr, sb, seg, ns);
}
// The same with level 6's exponentials.
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8xs(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                                const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B,
                                                                const float* sb, int seg, int ns) {
    attn_mma_body<true, 1, false>(att, nullptr, qq, qd, nullptr, kq, ks, vc, nullptr, nullptr, nh, nkv, posp, scale, B, nullptr, nullptr, sb, seg, ns);
}

// Query head i of n (a block of 128 each, nh to a row): its scaled score of each of ns segment
// centres of its KV head, sb[i * ns + sg].
extern "C" __global__ void seg_bias(float* sb, const float* q, const float* centre, int n, int ns, int nh, int nkv, float scale) {
    __shared__ float part[4];
    int i = blockIdx.x, d = threadIdx.x, kvh = (i % nh) / (nh / nkv), kvd = nkv * 128;
    if (i >= n) return;
    float x = q[(size_t)i * 128 + d];
    for (int sg = 0; sg < ns; sg++) {
        float v = x * centre[(size_t)sg * kvd + kvh * 128 + d];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((d & 31) == 0) part[d >> 5] = v;
        __syncthreads();
        if (d == 0) sb[(size_t)i * ns + sg] = (part[0] + part[1] + part[2] + part[3]) * scale;
        __syncthreads();
    }
}

// The values of x[0..n) that are inf or NaN, added to bad[0].
extern "C" __global__ void nonfinite_count(const float* x, int n, unsigned long long* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i])) atomicAdd(bad, 1ull);
}

// WB11: level 6's over stored keys, the far blocks a page at a time (attn_mma_body's SP).
extern "C" __global__ void __launch_bounds__(128) attn_mma_q8xf(float* att, const signed char* qq, const float* qd, const signed char* kq, const float* ks,
                                                                const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B,
                                                                const float* sb, int seg, int ns, const signed char* kqp, const float* ksp,
                                                                const unsigned short* vp, const unsigned char* dm, int nblk, int gr, int band) {
    attn_mma_body<true, 1, false, false, false, true>(att, nullptr, qq, qd, nullptr, kq, ks, vc, nullptr, nullptr, nh, nkv, posp, scale, B, nullptr, nullptr,
                                                      sb, seg, ns, kqp, ksp, vp, dm, nblk, gr, band);
}

// Page blockIdx.x of the 16 keys from position 16 * page of kc, KV head blockIdx.y, one warp: the
// keys' mean less the centre, turned and rounded as keys_q8 rounds a key.
extern "C" __global__ void page_keys_q8(const unsigned short* kc, const float* centre, signed char* kq, float* ks, int nkv, float hs) {
    int pg = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x, kvd = nkv * 128;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float s = 0.0f;
        for (int t = 0; t < 16; t++) s += f16f(kc[(size_t)(pg * 16 + t) * kvd + kvh * 128 + 4 * lane + j]);
        v[j] = s * 0.0625f - centre[kvh * 128 + 4 * lane + j];
    }
    turn_head(v, lane, hs);
    round_head(v, kq + (size_t)pg * kvd + kvh * 128, ks + (size_t)pg * nkv + kvh, lane);
}

// Each of `pages` pages' mean value in f16, kvd a page, from the 16 positions of vc it is of.
extern "C" __global__ void page_vals(const unsigned short* vc, unsigned short* pv, int pages, int kvd) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)pages * kvd) return;
    size_t pg = i / kvd, el = i % kvd;
    float s = 0.0f;
    for (int t = 0; t < 16; t++) s += f16f(vc[(pg * 16 + t) * kvd + el]);
    pv[i] = (unsigned short)(h2(s * 0.0625f, 0.0f) & 0xffffu);
}

// Sample head blockIdx.y of nkv * nrows * G (nrows sample rows of the chunk, rows[], G query heads of
// each to a KV head): its score of every page as one key, ps[y * pages + page], as attn_mma_body's
// SP scores it less the ln 16 every page carries.
extern "C" __global__ void page_scores(float* ps, const signed char* qq, const float* qd, const signed char* kqp, const float* ksp, const float* sb,
                                       const int* rows, int nrows, int nh, int nkv, int pages, int segp, int ns, float scale) {
    int G = nh / nkv, S = nrows * G, y = blockIdx.y, kvh = y / S, j = y % S, pg = blockIdx.x * blockDim.x + threadIdx.x;
    if (pg >= pages) return;
    size_t i = (size_t)rows[j / G] * nh + kvh * G + j % G;
    const signed char* x = qq + i * 128;
    const signed char* k = kqp + ((size_t)pg * nkv + kvh) * 128;
    int dot = 0;
    for (int d = 0; d < 128; d++) dot += (int)x[d] * (int)k[d];
    ps[(size_t)y * pages + pg] = (float)dot * ((qd[i] * scale) * ksp[(size_t)pg * nkv + kvh]) + sb[i * ns + pg / segp];
}

// Sample head blockIdx.x: its softmax over the whole pages its row sees (vis[] a sample row, G heads
// a row), summed a block of 8 pages: bw[y * nblk + block].
extern "C" __global__ void blk_weights(float* bw, const float* ps, const int* vis, int nrows, int G, int pages, int nblk) {
    __shared__ float red[256];
    int y = blockIdx.x, tid = threadIdx.x, n = min(pages, vis[(y % (nrows * G)) / G]);
    const float* p = ps + (size_t)y * pages;
    float m = -3.0e38f;
    for (int pg = tid; pg < n; pg += 256) m = fmaxf(m, p[pg]);
    red[tid] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float s = 0.0f;
    for (int pg = tid; pg < n; pg += 256) s += expf(p[pg] - m);
    red[tid] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) red[tid] += red[tid + o];
        __syncthreads();
    }
    s = red[0];
    for (int b = tid; b < nblk; b += 256) {
        float w = 0.0f;
        for (int pg = b * 8; pg < min(b * 8 + 8, n); pg++) w += expf(p[pg] - m);
        bw[(size_t)y * nblk + b] = s > 0.0f ? w / s : 0.0f;
    }
}

// est[kvh * nblk + block]: the sum over a KV head's S sample heads of bw, in their order.
extern "C" __global__ void est_sum(float* est, const float* bw, int S, int nkv, int nblk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nkv * nblk) return;
    int kvh = i / nblk, b = i % nblk;
    float s = 0.0f;
    for (int j = 0; j < S; j++) s += bw[(size_t)(kvh * S + j) * nblk + b];
    est[i] = s;
}

// Rows of 128 values, n of them: each counted in cnt[0], and in cnt[1] where a is further than bar of
// b's largest value from b.
extern "C" __global__ void rows_off(const float* a, const float* b, int n, float bar, unsigned long long* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float err = 0.0f, top = 0.0f;
    for (int d = 0; d < 128; d++) {
        err = fmaxf(err, fabsf(a[(size_t)i * 128 + d] - b[(size_t)i * 128 + d]));
        top = fmaxf(top, fabsf(b[(size_t)i * 128 + d]));
    }
    atomicAdd(&cnt[0], 1ull);
    if (!(err <= bar * top)) atomicAdd(&cnt[1], 1ull);
}
"#);

/// Room on the card for matrix `m`, laid out as [`dev_mat`] lays it, with nothing copied yet.
fn dev_alloc(stream: &Arc<CudaStream>, m: Mat) -> Result<DevMat, String> {
    if m.dtype != DType::Q8_0 && m.dtype != DType::F32 {
        return Err(format!("GPU: only Q8_0 and F32 matrices go to VRAM yet; this one is {:?}", m.dtype));
    }
    // SAFETY: filled by a staged copy before any kernel reads it.
    let w = unsafe { stream.alloc::<u8>(m.bytes()) }.map_err(e("copy weights"))?;
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: m.dtype == DType::F32, q4: false, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false })
}

/// Room on the card for a 4-bit matrix of `m`'s shape whose Q4_0 blocks take `bytes`, as
/// [`dev_mat_q4`] makes it, for a staged copy ([`Ring::fill_q4`]) to fill.
fn dev_alloc_q4(stream: &Arc<CudaStream>, bytes: usize, m: &Mat) -> Result<DevMat, String> {
    // SAFETY: filled by a staged copy before any kernel reads it.
    let w = unsafe { stream.alloc::<u8>(bytes) }.map_err(e("copy weights"))?;
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: false, q4: true, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false })
}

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
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: m.dtype == DType::F32, q4: false, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false })
}

/// A 4-bit matrix of `m`'s shape on the card from its Q4_0 blocks `raw` (an expert's matrix in a
/// `.warp` sidecar record), split as the 4-bit kernels read it.
fn dev_mat_q4(stream: &Arc<CudaStream>, raw: &[u8], m: &Mat) -> Result<DevMat, String> {
    if !m.cols.is_multiple_of(32) || raw.len() != m.rows * m.cols / 32 * 18 {
        return Err(format!("GPU: a 4-bit expert matrix of {} x {} needs {} bytes of Q4_0; its record holds {}", m.rows, m.cols, m.rows * m.cols / 32 * 18, raw.len()));
    }
    let w = stream.clone_htod(&split_q4_0(raw)).map_err(e("copy weights"))?;
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: false, q4: true, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false })
}

/// A Q8_0 matrix's GGUF blocks (an f16 scale then 32 quants, 34 bytes) split into the layout the
/// kernel reads: all the quants, row-major, then all the scales in the same order. Same size, and
/// every row of quants starts 16-byte aligned.
fn split_q8_0(raw: &[u8], cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    split_q8_0_into(raw, cols, &mut out);
    out
}

/// A 4-bit matrix's Q4_0 blocks (an f16 scale then 16 bytes of nibbles, 18 bytes, as ggml and the
/// `.warp` sidecar lay them out) split into the layout the 4-bit kernels read: all the nibble bytes,
/// row-major, then all the scales in the same order. Same size; every row's nibbles start 16-byte
/// aligned, since a row is a whole number of 16-byte blocks.
fn split_q4_0(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    split_q4_0_into(raw, &mut out);
    out
}

/// [`split_q4_0`] into `out`, of `raw`'s size.
fn split_q4_0_into(raw: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), raw.len(), "a split keeps the size");
    let (nib, sc) = out.split_at_mut(16 * (raw.len() / 18));
    for ((blk, n), s) in raw.chunks_exact(18).zip(nib.chunks_exact_mut(16)).zip(sc.chunks_exact_mut(2)) {
        s.copy_from_slice(&blk[..2]);
        n.copy_from_slice(&blk[2..]);
    }
}

/// Page-locked slots each copy of a prompt's experts passes through, so the copy runs on its own
/// stream while the compute stream works: the CPU lays a matrix out in a free slot, the copy
/// stream carries it to the card, and the slot is free again once its copy has run. A ring of
/// pinned slots instead of pinning the model file: measured on a 3090, 11.6 GB/s with 10 MiB
/// pinned against 12.6 GB/s with all 28.7 GB of the 30B's experts locked in a person's RAM.
///
/// `spares` are experts' worth of VRAM for a prompt's misses the cache does not hold, each with the
/// event its last reader recorded on the compute stream; a copy into one waits for that event.
struct Stager {
    ring: Ring,
    spares: Vec<([DevMat; 3], CudaEvent)>,
}

/// The copy stream and its pinned slots, each with the event its last copy recorded.
struct Ring {
    copy: Arc<CudaStream>,
    slots: Vec<(cudarc::driver::PinnedHostSlice<u8>, *mut u8, CudaEvent)>,
    slot_bytes: usize,
    next: usize,
    /// Expert matrices this ring has copied to the card, from the arena or repacked.
    mats_copied: u64,
    /// Repack on the calling thread alone, not the global pool: decode's copy worker, whose repack
    /// must not take cores from the CPU experts running beside it.
    serial: bool,
}

// SAFETY: the raw pointers address the slots' own pinned memory, written only behind the Gpu's
// mutex and only after the slot's event says its last copy has run.
unsafe impl Send for Ring {}

/// Pinned slots in the ring: two experts' three matrices, so the CPU lays out one expert while the
/// copy stream carries the last.
const STAGE_SLOTS: usize = 6;
/// Experts copied ahead of the one the compute stream is about to run.
const STAGE_AHEAD: usize = 2;
/// Prompt rows a chunk's routing guess is pinned for while loading: past a 3090's whole-wave chunk
/// of 1,312. A longer chunk pins a larger one in its place, once.
const GUESS_ROWS: usize = 2048;
/// Spare experts on the card: as many as an open run of the joined GEMM holds, those copied ahead,
/// and one the compute stream may still be reading.
const STAGE_SPARES: usize = if cfg!(test) { STAGE_AHEAD + 1 } else { RUN_COPIES + STAGE_AHEAD + 1 };
// Tests stage through the fewest spares that are safe, so a tiny model with four experts a layer
// refills one an open run holds and flushes the run first.

impl Stager {
    /// A ring sized for the experts of `m`, which all share one set of shapes.
    fn new(compute: &Arc<CudaStream>, m: &crate::qwen3::Moe) -> Result<Stager, String> {
        let shapes = m.expert(0);
        let slot_bytes = shapes.iter().map(|x| x.bytes()).max().unwrap_or(0);
        let ctx = compute.context();
        let copy = ctx.new_stream().map_err(e("create copy stream"))?;
        let mut slots = Vec::with_capacity(STAGE_SLOTS);
        for _ in 0..STAGE_SLOTS {
            // SAFETY: a slot is written in full before its copy is queued, and never read here.
            let mut buf = unsafe { ctx.alloc_pinned_with_flags::<u8>(slot_bytes, 0) }.map_err(e("pin a staging slot"))?;
            let ptr = buf.as_mut_ptr().map_err(e("staging slot"))?;
            let done = copy.record_event(None).map_err(e("staging event"))?;
            slots.push((buf, ptr, done));
        }
        let mut spares = Vec::with_capacity(STAGE_SPARES);
        for _ in 0..STAGE_SPARES {
            let mut mats = Vec::with_capacity(3);
            for x in &shapes {
                // SAFETY: filled by a staged copy before any kernel reads it.
                let w = unsafe { compute.alloc::<u8>(x.bytes()) }.map_err(e("spare expert"))?;
                mats.push(DevMat { w, rows: x.rows as i32, cols: x.cols as i32, f32: x.dtype == DType::F32, q4: false, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false });
            }
            let mats = <[DevMat; 3]>::try_from(mats).map_err(|_| "GPU: three expert matrices".to_string())?;
            spares.push((mats, compute.record_event(None).map_err(e("staging event"))?));
        }
        // The copy stream may not write the spares before the compute stream has allocated them.
        copy.join(compute).map_err(e("staging wait"))?;
        Ok(Stager { ring: Ring { copy, slots, slot_bytes, next: 0, mats_copied: 0, serial: false }, spares })
    }

    /// Copy `mats` into spare `s`, once the compute stream has finished with what it held.
    fn fill_spare(&mut self, file: &[u8], mats: [Mat; 3], s: usize, arena: Option<&Arena>) -> Result<CudaEvent, String> {
        self.ring.copy.wait(&self.spares[s].1).map_err(e("staging wait"))?;
        self.ring.fill(file, mats, &mut self.spares[s].0, arena)
    }
}

impl Ring {
    /// A copy stream of its own, and STAGE_SLOTS pinned slots of `slot_bytes` each: an expert's
    /// largest matrix.
    fn sized(ctx: &Arc<CudaContext>, slot_bytes: usize) -> Result<Ring, String> {
        let copy = ctx.new_stream().map_err(e("create copy stream"))?;
        let mut slots = Vec::with_capacity(STAGE_SLOTS);
        for _ in 0..STAGE_SLOTS {
            // SAFETY: a slot is written in full before its copy is queued, and never read here.
            let mut buf = unsafe { ctx.alloc_pinned_with_flags::<u8>(slot_bytes, 0) }.map_err(e("pin a staging slot"))?;
            let ptr = buf.as_mut_ptr().map_err(e("staging slot"))?;
            let done = copy.record_event(None).map_err(e("staging event"))?;
            slots.push((buf, ptr, done));
        }
        Ok(Ring { copy, slots, slot_bytes, next: 0, mats_copied: 0, serial: false })
    }

    /// Lay `mats` out in the ring and copy them into `dst` on the copy stream, or copy them straight
    /// from `arena` where it holds them; the returned event fires once all three have landed, and a
    /// kernel reading `dst` must wait on it.
    fn fill(&mut self, file: &[u8], mats: [Mat; 3], dst: &mut [DevMat; 3], arena: Option<&Arena>) -> Result<CudaEvent, String> {
        for (m, dm) in mats.iter().zip(dst.iter_mut()) {
            if m.dtype != DType::Q8_0 && m.dtype != DType::F32 {
                return Err(format!("GPU: only Q8_0 and F32 matrices go to VRAM yet; this one is {:?}", m.dtype));
            }
            let n = m.bytes();
            if n > self.slot_bytes || n > dm.w.len() {
                return Err(format!("GPU: an expert matrix of {n} bytes is larger than its staging slot or its place on the card"));
            }
            self.mats_copied += 1;
            if let Some(a) = arena {
                if a.copy(&self.copy, m, dm)? {
                    continue;
                }
            }
            let (_, ptr, done) = &self.slots[self.next];
            self.next = (self.next + 1) % self.slots.len();
            done.synchronize().map_err(e("staging slot"))?;
            // SAFETY: the slot holds slot_bytes ≥ n, and its last copy has run.
            let slot = unsafe { std::slice::from_raw_parts_mut(*ptr, n) };
            let raw = &file[m.offset..m.offset + n];
            if m.dtype == DType::Q8_0 && self.serial {
                split_q8_0_serial(raw, slot);
            } else if m.dtype == DType::Q8_0 {
                split_q8_0_into(raw, m.cols, slot);
            } else {
                slot.copy_from_slice(raw);
            }
            dm.rows = m.rows as i32;
            dm.cols = m.cols as i32;
            dm.f32 = m.dtype == DType::F32;
            let (dptr, _sync) = dm.w.device_ptr_mut(&self.copy);
            // SAFETY: dptr holds at least n bytes; the slot stays untouched until `done` fires.
            unsafe { cudarc::driver::result::memcpy_htod_async(dptr, &*slot, self.copy.cu_stream()) }.map_err(e("copy weights"))?;
            done.record(&self.copy).map_err(e("staging event"))?;
        }
        self.copy.record_event(None).map_err(e("staging event"))
    }

    /// [`Ring::fill`] for a 4-bit expert: its three matrices' Q4_0 blocks, `ranges` of `rec`, laid out
    /// as [`split_q4_0`] lays them and copied into `dst`, which [`dev_alloc_q4`] sized for them.
    fn fill_q4(&mut self, rec: &[u8], ranges: [std::ops::Range<usize>; 3], dst: &mut [DevMat; 3]) -> Result<CudaEvent, String> {
        for (r, dm) in ranges.into_iter().zip(dst.iter_mut()) {
            let raw = rec.get(r).ok_or("GPU: a 4-bit expert's range is past its record")?;
            let n = raw.len();
            if n > self.slot_bytes || n > dm.w.len() || !n.is_multiple_of(18) {
                return Err(format!("GPU: a 4-bit expert matrix of {n} bytes is larger than its staging slot or its place on the card, or not whole Q4_0 blocks"));
            }
            self.mats_copied += 1;
            let (_, ptr, done) = &self.slots[self.next];
            self.next = (self.next + 1) % self.slots.len();
            done.synchronize().map_err(e("staging slot"))?;
            // SAFETY: the slot holds slot_bytes ≥ n, and its last copy has run.
            let slot = unsafe { std::slice::from_raw_parts_mut(*ptr, n) };
            split_q4_0_into(raw, slot);
            let (dptr, _sync) = dm.w.device_ptr_mut(&self.copy);
            // SAFETY: dptr holds at least n bytes; the slot stays untouched until `done` fires.
            unsafe { cudarc::driver::result::memcpy_htod_async(dptr, &*slot, self.copy.cu_stream()) }.map_err(e("copy weights"))?;
            done.record(&self.copy).map_err(e("staging event"))?;
        }
        self.copy.record_event(None).map_err(e("staging event"))
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let _ = self.copy.synchronize();
    }
}

/// Blocks one task of [`split_q8_0_into`] repacks: 139 KB of GGUF, so an expert matrix of the 30B
/// is a dozen tasks.
const SPLIT_BLOCKS: usize = 4096;

/// [`split_q8_0_into`] on the calling thread alone.
fn split_q8_0_serial(raw: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), raw.len(), "a split keeps the size");
    let blocks = raw.len() / 34;
    let (quants, scales) = out.split_at_mut(blocks * 32);
    for (b, blk) in raw.chunks_exact(34).enumerate() {
        scales[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        quants[32 * b..32 * b + 32].copy_from_slice(&blk[2..]);
    }
}

/// Decode's warm fill copies on a thread of its own: it lays each expert out in its own pinned ring,
/// repacking on that thread alone, and queues the copy on its own stream, so the decode thread only
/// queues the expert and later lands it. Results come back in the order the jobs went in.
struct CopyWorker {
    jobs: Option<std::sync::mpsc::Sender<WarmJob>>,
    done: std::sync::mpsc::Receiver<Result<WarmDone, String>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Jobs sent; jobs the thread has finished, and the matrices its ring has copied by then.
    sent: u64,
    finished: Arc<std::sync::atomic::AtomicU64>,
    copied: Arc<std::sync::atomic::AtomicU64>,
}

/// One expert for the copy worker: its matrices in the file, its room on the card, and the event
/// the compute stream recorded once that room was allocated.
struct WarmJob {
    src: WarmSrc,
    dst: [DevMat; 3],
    after: CudaEvent,
}

/// Where a warm copy's expert comes from: its Q8_0 matrices in the model file, or its 4-bit record
/// (expert `.2` of layer `.1`) in the sidecar's records.
enum WarmSrc {
    Q8([Mat; 3]),
    Q4(Arc<dyn Q4Source>, usize, usize),
}

/// A copy the worker queued: the room it fills, and the event that fires once it has landed.
struct WarmDone {
    dst: [DevMat; 3],
    landed: CudaEvent,
}

/// The model file's mapping, for the copy worker.
struct FileRef(*const u8, usize);

// SAFETY: the mapping is read only, and outlives the worker: the cache stops it (and joins its
// thread) at every prompt and when the model is dropped, before the mapping goes.
unsafe impl Send for FileRef {}

impl CopyWorker {
    fn start(ctx: Arc<CudaContext>, slot_bytes: usize, file: &[u8], arena: Option<Arc<Arena>>) -> Result<CopyWorker, String> {
        let (jobs, rx) = std::sync::mpsc::channel::<WarmJob>();
        let (tx, done) = std::sync::mpsc::channel();
        let mut ring = Ring::sized(&ctx, slot_bytes)?;
        ring.serial = true;
        let file = FileRef(file.as_ptr(), file.len());
        let finished = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let copied = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (fin, cop) = (finished.clone(), copied.clone());
        let thread = std::thread::Builder::new()
            .name("lemur-warm".into())
            .spawn(move || {
                crate::threads::off_the_decode_pin();
                let file = file;
                // SAFETY: see FileRef.
                let file = unsafe { std::slice::from_raw_parts(file.0, file.1) };
                if let Err(err) = ctx.bind_to_thread() {
                    let _ = tx.send(Err(format!("GPU: the warm copier could not bind the card: {err:?}")));
                    return;
                }
                for mut job in rx {
                    let r = ring
                        .copy
                        .wait(&job.after)
                        .map_err(e("warm wait"))
                        .and_then(|_| match &job.src {
                            WarmSrc::Q8(mats) => ring.fill(file, *mats, &mut job.dst, arena.as_deref()),
                            WarmSrc::Q4(src, li, ex) => match src.expert_q4(*li, *ex) {
                                Some((rec, ranges)) => ring.fill_q4(rec, ranges, &mut job.dst),
                                None => Err(format!("GPU: the 4-bit experts have no record of expert {ex} of layer {li}")),
                            },
                        })
                        .map(|landed| WarmDone { dst: job.dst, landed });
                    cop.store(ring.mats_copied, std::sync::atomic::Ordering::Release);
                    fin.fetch_add(1, std::sync::atomic::Ordering::Release);
                    if tx.send(r).is_err() {
                        break;
                    }
                }
                let _ = ring.copy.synchronize();
            })
            .map_err(|err| format!("GPU: the warm copier did not start: {err}"))?;
        Ok(CopyWorker { jobs: Some(jobs), done, thread: Some(thread), sent: 0, finished, copied })
    }

    /// The matrices copied once every job sent is finished: the thread's count, waited for, so it
    /// agrees with the arena's.
    fn copied_settled(&self) -> u64 {
        use std::sync::atomic::Ordering::Acquire;
        while self.finished.load(Acquire) < self.sent && self.thread.as_ref().is_some_and(|t| !t.is_finished()) {
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
        self.copied.load(Acquire)
    }

    /// Stops the thread once its jobs are done, and returns what its ring copied.
    fn finish(mut self) -> u64 {
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.copied.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Drop for CopyWorker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// [`split_q8_0`] into `out`, which is `raw`'s size and is written whole, on every core.
fn split_q8_0_into(raw: &[u8], cols: usize, out: &mut [u8]) {
    use rayon::prelude::*;
    debug_assert!(cols % 32 == 0 && raw.len() % 34 == 0);
    assert_eq!(out.len(), raw.len(), "a split keeps the size");
    let blocks = raw.len() / 34;
    let (quants, scales) = out.split_at_mut(blocks * 32);
    quants.par_chunks_mut(32 * SPLIT_BLOCKS).zip(scales.par_chunks_mut(2 * SPLIT_BLOCKS)).zip(raw.par_chunks(34 * SPLIT_BLOCKS)).for_each(
        |((q, s), r)| {
            for (b, blk) in r.chunks_exact(34).enumerate() {
                s[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
                q[32 * b..32 * b + 32].copy_from_slice(&blk[2..]);
            }
        },
    );
}

/// Every expert of the card's MoE layers in page-locked RAM, each matrix already in
/// [`split_q8_0`]'s layout: built once while the model loads, so a copy of an expert to the card is
/// one DMA from here, with no repack on the host and no staging slot to wait for. Never written
/// after it is built, so a copy from it needs no event; the context is synchronized before it is
/// freed.
pub(crate) struct Arena {
    ctx: Arc<CudaContext>,
    _buf: cudarc::driver::PinnedHostSlice<u8>,
    ptr: *const u8,
    /// `(file offset, bytes, one expert's bytes, arena offset)` of each expert stack.
    spans: Vec<(usize, usize, usize, usize)>,
    bytes: usize,
    /// Expert matrices copied from here.
    served: std::sync::atomic::AtomicU64,
}

// SAFETY: `ptr` addresses the arena's own pinned memory, written only while it is built, before it
// is shared, and read only after.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// The arena of `stacks`, the expert stacks of the card's layers, each `(stack, experts)`; None
    /// when one is not Q8_0. Err when the host will not lock the memory.
    fn build(ctx: &Arc<CudaContext>, file: &[u8], stacks: &[(Mat, usize)]) -> Result<Option<Arena>, String> {
        if stacks.is_empty() || stacks.iter().any(|(s, _)| s.dtype != DType::Q8_0) {
            return Ok(None);
        }
        let bytes: usize = stacks.iter().map(|(s, _)| s.bytes()).sum();
        // SAFETY: every byte is written below, before the arena is read.
        let mut buf = unsafe { ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }.map_err(e("pin the expert arena"))?;
        let ptr = buf.as_mut_ptr().map_err(e("expert arena"))?;
        // SAFETY: the allocation holds `bytes` bytes, and nothing else refers to it yet.
        let all = unsafe { std::slice::from_raw_parts_mut(ptr, bytes) };
        let mut spans = Vec::with_capacity(stacks.len());
        let mut at = 0;
        for &(s, experts) in stacks {
            let per = s.rows / experts;
            let eb = s.bytes() / experts;
            for x in 0..experts {
                let m = s.rows_slice(x * per, per);
                split_q8_0_into(&file[m.offset..m.offset + eb], m.cols, &mut all[at + x * eb..at + (x + 1) * eb]);
            }
            spans.push((s.offset, s.bytes(), eb, at));
            at += s.bytes();
        }
        Ok(Some(Arena { ctx: ctx.clone(), _buf: buf, ptr, spans, bytes, served: Default::default() }))
    }

    /// Expert matrix `m`, split, if it is one whole expert of a stack the arena holds.
    fn get(&self, m: &Mat) -> Option<&[u8]> {
        let n = m.bytes();
        let &(off, len, eb, at) = self.spans.iter().find(|(off, len, _, _)| (*off..off + len).contains(&m.offset))?;
        let rel = m.offset - off;
        if n != eb || !rel.is_multiple_of(eb) || rel + n > len || m.dtype != DType::Q8_0 {
            return None;
        }
        // SAFETY: [at + rel, at + rel + n) lies inside the arena, which is never written again.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(at + rel), n) })
    }

    /// Copy expert matrix `m` into `dst` on `stream` from the arena, counted; false, with nothing
    /// queued, where the arena does not hold it.
    fn copy(&self, stream: &CudaStream, m: &Mat, dst: &mut DevMat) -> Result<bool, String> {
        let Some(src) = self.get(m) else { return Ok(false) };
        if src.len() > dst.w.len() {
            return Err(format!("GPU: an expert matrix of {} bytes is larger than its place on the card", src.len()));
        }
        dst.rows = m.rows as i32;
        dst.cols = m.cols as i32;
        dst.f32 = false;
        copy_from_arena(stream, src, &mut dst.w)?;
        self.served.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }
}

impl Drop for Arena {
    /// A copy may still be reading the arena on any stream: all of them finish first.
    fn drop(&mut self) {
        let _ = self.ctx.synchronize();
    }
}

/// The RAM the host could give without swapping: MemAvailable, in bytes; None where it is not said.
fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

/// RAM left to the rest of the machine once the arena is locked.
const ARENA_HEADROOM: u64 = 8 << 30;

/// The context a run reaches from which [`pin_hint`] speaks: the board's long-row band. The gain it
/// quotes was measured at 121,700 tokens, and none was measured at chat length.
const PIN_HINT_FROM: usize = 65_536;

/// The line that tells a run not asking for --pin-experts what it would buy: only on a long
/// `context`, where the card's experts are copied during the run (`budget` of the card's `all`
/// expert bytes) and the host has `ram` for the arena with its headroom left. None otherwise.
pub(crate) fn pin_hint(asked: bool, context: usize, budget: u64, all: u64, ram: Option<u64>) -> Option<String> {
    if asked || context < PIN_HINT_FROM || budget == 0|| budget >= all || ram? < all + ARENA_HEADROOM {
        return None;
    }
    Some(format!(
        "lemur: --pin-experts would lock ~{:.0} GiB of RAM so expert copies are a pure transfer: about 1.4% faster decode, measured at 121,700 tokens of the 30B on an RTX 3090",
        all as f64 / (1u64 << 30) as f64
    ))
}

/// [`pin_hint`] on this host's RAM now.
pub(crate) fn pin_hint_here(asked: bool, context: usize, budget: u64, all: u64) -> Option<String> {
    pin_hint(asked, context, budget, all, mem_available())
}

/// Copy `src` into `dst` on `stream`; `src` must stay as it is until the copy has run.
fn copy_from_arena(stream: &CudaStream, src: &[u8], dst: &mut CudaSlice<u8>) -> Result<(), String> {
    let (dptr, _sync) = dst.device_ptr_mut(stream);
    // SAFETY: dst holds at least src.len() bytes (the caller sized it from the same matrix); src is
    // pinned arena memory, never written after it was built.
    unsafe { cudarc::driver::result::memcpy_htod_async(dptr, src, stream.cu_stream()) }.map_err(e("copy weights"))
}

/// How many page-locked buffers [`Staging`] cycles through: two experts' three matrices, so one
/// expert's repack overlaps the copy of the one before.
const STAGING_SLOTS: usize = 6;

/// Page-locked host buffers an expert's Q8_0 matrices are repacked into and copied to the card
/// from: a copy from them runs on the card's copy engine while the host goes on, where one from
/// ordinary memory is staged by the driver and holds the host until it is done. Made on first use
/// and kept, in a ring; a slot is rewritten or freed only once its last copy has finished.
///
/// Each slot carries its own event, recorded after its copy is queued. The slice's built-in event
/// cannot be relied on: with the context's event tracking off, as [`Gpu::place`] sets it, cudarc never
/// records it, so its wait returns at once and a slot would be rewritten under a copy in flight.
#[derive(Default)]
struct Staging {
    slots: Vec<(cudarc::driver::PinnedHostSlice<u8>, cudarc::driver::CudaEvent)>,
    next: usize,
}

impl Staging {
    /// The index of the next slot, `raw`'s size and holding `raw` repacked in [`split_q8_0`]'s
    /// layout, once any copy still reading it has finished. Queue its copy, then [`Self::copied`].
    /// Err when the host will not lock the memory, or the wait for the slot's last copy fails.
    fn fill(&mut self, ctx: &Arc<CudaContext>, raw: &[u8], cols: usize) -> Result<usize, cudarc::driver::DriverError> {
        let i = self.next;
        if i < self.slots.len() {
            self.slots[i].1.synchronize()?;
        }
        if i == self.slots.len() || self.slots[i].0.len() != raw.len() {
            // SAFETY: split_q8_0_into writes every byte before the slot is read.
            let slot = (unsafe { ctx.alloc_pinned::<u8>(raw.len()) }?, ctx.new_event(None)?);
            if i == self.slots.len() {
                self.slots.push(slot);
            } else {
                self.slots[i] = slot;
            }
        }
        self.next = (i + 1) % STAGING_SLOTS;
        split_q8_0_into(raw, cols, self.slots[i].0.as_mut_slice()?);
        Ok(i)
    }

    /// Slot `i`'s copy is queued on `stream`: the slot is not to be touched until it is done.
    fn copied(&self, i: usize, stream: &CudaStream) -> Result<(), cudarc::driver::DriverError> {
        self.slots[i].1.record(stream)
    }
}

impl Drop for Staging {
    /// A slot's memory is freed only once its last copy has finished.
    fn drop(&mut self) {
        for (_, done) in &self.slots {
            let _ = done.synchronize();
        }
    }
}

/// [`dev_mat`], with a Q8_0 matrix copied through `staging`; the same bytes reach the card. Should
/// the host not lock a slot's memory, the copy takes [`dev_mat`]'s way, so a failure of the host's
/// is never read as the card running out of room.
fn dev_mat_staged(stream: &Arc<CudaStream>, staging: &mut Staging, file: &[u8], m: Mat) -> Result<DevMat, String> {
    if m.dtype != DType::Q8_0 {
        return dev_mat(stream, file, m);
    }
    let raw = &file[m.offset..m.offset + m.bytes()];
    let Ok(i) = staging.fill(stream.context(), raw, m.cols) else {
        *staging = Staging::default();
        return dev_mat(stream, file, m);
    };
    let w = stream.clone_htod(&staging.slots[i].0).map_err(e("copy weights"))?;
    staging.copied(i, stream).map_err(e("copy weights"))?;
    Ok(DevMat { w, rows: m.rows as i32, cols: m.cols as i32, f32: false, q4: false, fast: None, q4h: None, only_q4h: false, q4h_decode_only: false })
}

fn e(what: &'static str) -> impl Fn(cudarc::driver::DriverError) -> String {
    move |err| format!("GPU: {what}: {err}")
}

/// How many chosen experts one fused launch runs: MOE_MAX in the kernel source.
const MOE_MAX: usize = 8;

/// The fused kernels' arguments, laid out as the kernel source's structs of the same names.
#[repr(C)]
#[derive(Clone, Copy)]
struct MoePairs {
    g: [u64; MOE_MAX],
    u: [u64; MOE_MAX],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MoePtrs {
    w: [u64; MOE_MAX],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MoeSlots {
    s: [i32; MOE_MAX],
}
// SAFETY: plain C structs of device addresses and floats, as the kernels declare them.
unsafe impl cudarc::driver::DeviceRepr for MoePairs {}
unsafe impl cudarc::driver::DeviceRepr for MoePtrs {}
unsafe impl cudarc::driver::DeviceRepr for MoeSlots {}

struct DevMat {
    w: CudaSlice<u8>,
    rows: i32,
    cols: i32,
    /// F32 rows; otherwise Q8_0 blocks.
    f32: bool,
    /// Q4_0 blocks in split_q4_0's layout instead: an expert streamed from the `.warp` sidecar.
    q4: bool,
    /// With the opt-in fast prompt, `q8_rows`' copy of a Q8_0 matrix: int8 rows, then a scale a row.
    fast: Option<CudaSlice<u8>>,
    /// G23 (`Gpu::rotated`): the matrix's rotated 4-bit rows as `q4h::card_rows` lays them out.
    q4h: Option<CudaSlice<u8>>,
    /// `w` holds nothing (one byte): the matrix is its rotated rows in `q4h` alone, as a level-10
    /// expert's gate and up are in the 4-bit stream (`Gpu::experts_q4h`). Nothing may read `w`.
    only_q4h: bool,
    /// Level 10's body (`Gpu::q4_body`, a dense layer's down): `q4h` is decode's alone (and a chunk's
    /// under GEMM_MIN, which multiplies as decode does); a prompt's GEMM keeps the matrix's own copy.
    q4h_decode_only: bool,
}

/// Whether rotated rows `r` fit matrix `m` (layer `li`'s `name`): its shape, whole Hadamard blocks,
/// and a turned token within decode's 48 KiB of shared memory (12,288 columns).
fn rotated_fits(r: &crate::q4h::RotatedQ4, m: &DevMat, li: usize, name: &str) -> Result<(), String> {
    if (r.rows, r.cols) != (m.rows as usize, m.cols as usize) || !r.cols.is_multiple_of(crate::q4h::HAD) || r.cols * 4 > 48 * 1024 {
        return Err(format!("GPU: layer {li}'s rotated {name} is {} x {}, the matrix {} x {}", r.rows, r.cols, m.rows, m.cols));
    }
    Ok(())
}

/// The format decode's routed kernels (G12) read every expert of a layer in, set by the cache's
/// gears: gate and up as Q8_0, as Q4_0 (G05, `ExpertCache::q4`) or as rotated 4-bit rows (level 10,
/// `ExpertCache::q4h`, with or without G05); down as Q4_0 under G05, else Q8_0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Routed {
    Q8,
    Q4,
    /// Gate and up as rotated rows; whether down is Q4_0.
    Rotated { down_q4: bool },
}

impl Routed {
    fn down_q4(self) -> bool {
        matches!(self, Routed::Q4 | Routed::Rotated { down_q4: true })
    }
}

/// Whether decode's card runs this resident expert from its own routing (G12): it is in the
/// layer's routed format `r` — not F32, and gate, up and down each as `r` reads them. The table
/// `Gpu::write_tables` writes and the host step's record of what the card ran both ask this.
fn card_routable(ms: &[DevMat; 3], r: Routed) -> bool {
    let gate_up = ms[..2].iter().all(|m| match r {
        Routed::Rotated { .. } => m.q4h.is_some(),
        Routed::Q4 => m.q4 && m.q4h.is_none(),
        Routed::Q8 => !m.q4 && m.q4h.is_none(),
    });
    ms.iter().all(|m| !m.f32) && gate_up && ms[2].q4 == r.down_q4()
}

/// A chunk's activations rounded to Q8_0 for the int8 GEMM: 32 values a block, one scale. With the
/// fast prompt, also each token rounded again with one scale (`q8_tokens`): tq and t.
struct Q8x {
    q: Lent<u8>,
    d: Lent<f32>,
    tq: Lent<u8>,
    t: Lent<f32>,
}

/// A buffer cut from a larger allocation: a `CudaSlice` over part of its bytes that, dropped, hands
/// its pointer back unfreed. The allocation it was cut from frees the whole, and must outlive it.
struct Lent<T>(std::mem::ManuallyDrop<CudaSlice<T>>);

impl<T> Lent<T> {
    /// `n` values of `T` at byte `off` of `base`.
    ///
    /// # Safety
    /// `off` is aligned for `T`, `off + n * size_of::<T>()` lies within `base`, and `base` is freed
    /// only after every `Lent` cut from it is dropped or never used again.
    unsafe fn cut(stream: &Arc<CudaStream>, base: sys::CUdeviceptr, off: usize, n: usize) -> Lent<T> {
        Lent(std::mem::ManuallyDrop::new(unsafe { stream.upgrade_device_ptr(base + off as u64, n) }))
    }
}

impl<T> Drop for Lent<T> {
    fn drop(&mut self) {
        // SAFETY: taken once, here, and never touched again.
        let _ = unsafe { std::mem::ManuallyDrop::take(&mut self.0) }.leak();
    }
}

impl<T> std::ops::Deref for Lent<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &CudaSlice<T> {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Lent<T> {
    fn deref_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.0
    }
}

// SAFETY: a kernel argument exactly as the CudaSlice inside it, which cudarc's own impls push.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b Lent<T>> for cudarc::driver::LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b Lent<T>) -> &mut Self {
        let inner: &'b CudaSlice<T> = &arg.0;
        self.arg(inner)
    }
}

// SAFETY: as above.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b mut Lent<T>> for cudarc::driver::LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut Lent<T>) -> &mut Self {
        let inner: &'b mut CudaSlice<T> = &mut arg.0;
        self.arg(inner)
    }
}

/// A prompt chunk's scratch, every buffer zeroed and cut from one allocation, `base`, made and
/// cleared in two calls rather than 25 and 24: `ChunkFloats` sizes most of it.
struct ChunkScratch {
    /// Holds every buffer below; it must be kept while any of them is in use.
    base: CudaSlice<u8>,
    /// The chunk's embeddings, then the residual stream.
    x: Lent<f32>,
    h: Lent<f32>,
    q: Lent<f32>,
    k: Lent<f32>,
    v: Lent<f32>,
    att: Lent<f32>,
    g: Lent<f32>,
    u: Lent<f32>,
    part: Lent<f32>,
    qx: Q8x,
    qg: Q8x,
    sc: Lent<f32>,
    moe: Lent<f32>,
    hg: Lent<f32>,
    ey: Lent<f32>,
    slots: Lent<f32>,
    route_ids: Lent<i32>,
    route_w: Lent<f32>,
}

enum DevFfn {
    Dense { gate: DevMat, up: DevMat, down: DevMat },
    /// The router only: the experts stay in RAM and run on the CPU. `fix`: the layer's LDA (a, b),
    /// applied to the experts' sum where it runs fewer experts than it was trained with (G09).
    /// `drop`: the experts the layer's keep-list drops (G24, --warp level 7), masked out of its
    /// scores before routing.
    Moe { router: DevMat, fix: Option<(CudaSlice<f32>, CudaSlice<f32>)>, drop: Option<CudaSlice<i32>> },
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

/// key_centre's and vals_scale's launch over a cache row of `kvd` halves: a block of (32, 32)
/// threads a 32 of them (PREP_WALK).
fn prep_columns(kvd: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (kvd.div_ceil(32) as u32, 1, 1), block_dim: (32, 32, 1), shared_mem_bytes: 0 }
}

/// What `Gpu::prefill` reads a chunk from: each position's embedding, made by the caller, or each
/// position's token, whose embedding the card gathers from a head that is the embedding.
#[derive(Clone, Copy)]
pub enum PromptRows<'a> {
    Embeds(&'a [f32]),
    Tokens(&'a [u32]),
}

/// What makes a chunk's embeddings from its tokens, for `Gpu::prefill_chunks`.
pub type ChunkEmbeds<'a> = &'a (dyn Fn(&[u32]) -> Vec<f32> + Sync);

/// A prompt's chunks read as a wavefront (BS-07), each on a host thread of its own, all on the one
/// compute stream: chunk i queues layer L's attention only once chunk i-1 has queued layer L's keys
/// and values, which is all it reads of the chunks before it. `stored[i]` is how many of chunk i's
/// layers have queued their store, `usize::MAX` once it has ended (or failed).
struct Wave {
    stored: Mutex<Vec<usize>>,
    moved: std::sync::Condvar,
    /// Chunks between their first layer and their end.
    active: std::sync::atomic::AtomicUsize,
}

impl Wave {
    fn new(chunks: usize) -> Wave {
        Wave { stored: Mutex::new(vec![0; chunks]), moved: std::sync::Condvar::new(), active: 0.into() }
    }

    /// Waits until chunk i - 1 has queued layer `li`'s store.
    fn before(&self, i: usize, li: usize) {
        if i == 0 {
            return;
        }
        let mut s = self.stored.lock().unwrap();
        while s[i - 1] <= li {
            s = self.moved.wait(s).unwrap();
        }
    }

    /// Waits until chunk i - 1 has ended (its `Lap` dropped), head and all.
    fn ended(&self, i: usize) {
        self.before(i, usize::MAX - 2);
    }

    /// Chunk i has queued its stores through layer `li`.
    fn stored(&self, i: usize, li: usize) {
        self.stored.lock().unwrap()[i] = li + 1;
        self.moved.notify_all();
    }

    /// Whether another chunk is between its first layer and its end.
    fn others(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Relaxed) > 1
    }
}

/// Chunk i's place in a wavefront: while held, the chunk counts as active; dropped (at its end, by
/// error or not), every chunk after it may pass all its layers.
struct Lap<'w> {
    wave: &'w Wave,
    i: usize,
}

impl<'w> Lap<'w> {
    fn start(wave: &'w Wave, i: usize) -> Lap<'w> {
        wave.active.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Lap { wave, i }
    }
}

impl Drop for Lap<'_> {
    fn drop(&mut self) {
        self.wave.active.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        self.wave.stored(self.i, usize::MAX - 1);
    }
}

struct DevHead {
    norm: CudaSlice<f32>,
    w: DevMat,
}

/// How a launch came by its kernels: modules read from the kernel cache, modules compiled, and a note
/// for each entry that could not be read or kept.
#[derive(Debug, Default)]
struct KernelTally {
    cached: usize,
    compiled: usize,
    notes: Vec<String>,
}

impl KernelTally {
    fn add(&mut self, from: crate::kernel_cache::From) {
        match from {
            crate::kernel_cache::From::Cached => self.cached += 1,
            crate::kernel_cache::From::Compiled(note) => {
                self.compiled += 1;
                self.notes.extend(note);
            }
        }
    }

    /// The launch line's account: where the kernels came from.
    fn said(&self) -> String {
        match (self.cached, self.compiled) {
            (_, 0) => "from the kernel cache".into(),
            (0, _) => "compiled".into(),
            (c, n) => format!("{c} of {} modules from the kernel cache, {n} compiled", c + n),
        }
    }
}

/// Every kernel, compiled and loaded: strict, or with warp's arithmetic (`FAST_MATH`) when `fast`.
/// Read from the kernel cache where this build has been run on this card before; one stderr line says
/// which, and how long it took.
fn load_kernels(ctx: &Arc<CudaContext>, fast: bool) -> Result<Kernels, String> {
    let t = std::time::Instant::now();
    let dir = crate::kernel_cache::dir(|k| std::env::var(k).ok());
    let (k, tally) = load_kernels_in(ctx, fast, dir.as_deref())?;
    for n in &tally.notes {
        eprintln!("lemur: kernel cache: {n}");
    }
    eprintln!("lemur: kernels {} in {:.2} s", tally.said(), t.elapsed().as_secs_f64());
    Ok(k)
}

/// The key a module's cubin is kept under: everything that decides its machine code.
fn kernel_key(ctx: &Arc<CudaContext>, src: &str, arch: Option<&'static str>) -> Result<String, String> {
    let (major, minor) = ctx.compute_capability().map_err(e("compute capability"))?;
    let mut driver = 0;
    // SAFETY: writes one int.
    unsafe { sys::cuDriverGetVersion(&mut driver) }.result().map_err(e("driver version"))?;
    let (mut a, mut b) = (0, 0);
    // SAFETY: writes two ints.
    let r = unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut a, &mut b) };
    if r != cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS {
        return Err(format!("NVRTC version: {r:?}"));
    }
    Ok(format!(
        "nvrtc-cubin src {:032x} len {} arch {arch:?} nvrtc {a}.{b} sm {major}.{minor} driver {driver}",
        crate::kernel_cache::hash128(src.as_bytes()),
        src.len()
    ))
}

/// The card's machine code for `src`, compiled by NVRTC as one whole program for the card's own
/// architecture (`sm_XY`). Not the driver's linker: that compiles PTX as relocatable code for linking,
/// and the prompt read measurably slower through it (+0.28 ms of 10.84 at 528 tokens on a 3090).
fn nvrtc_cubin(ctx: &Arc<CudaContext>, src: &str) -> Result<Vec<u8>, String> {
    use cudarc::nvrtc::{result, sys as nv};
    let (major, minor) = ctx.compute_capability().map_err(e("compute capability"))?;
    let code = std::ffi::CString::new(src).map_err(|_| "the source holds a NUL".to_string())?;
    let prog = result::create_program(&code, None).map_err(|err| format!("NVRTC program: {err:?}"))?;
    // SAFETY: prog is made above and destroyed on every path below; each buffer is sized by NVRTC
    // before NVRTC writes into it.
    unsafe {
        let made = (|| {
            if let Err(err) = result::compile_program(prog, &[format!("--gpu-architecture=sm_{major}{minor}")]) {
                let log = result::get_program_log(prog).map(|l| l.iter().map(|&c| c as u8 as char).collect::<String>()).unwrap_or_default();
                return Err(format!("NVRTC sm_{major}{minor}: {err:?} {}", log.trim_end_matches('\0').trim()));
            }
            let mut size = 0usize;
            let r = nv::nvrtcGetCUBINSize(prog, &mut size);
            if r != nv::nvrtcResult::NVRTC_SUCCESS || size == 0 {
                return Err(format!("NVRTC cubin size: {r:?}"));
            }
            let mut out = vec![0u8; size];
            let r = nv::nvrtcGetCUBIN(prog, out.as_mut_ptr() as *mut std::ffi::c_char);
            if r != nv::nvrtcResult::NVRTC_SUCCESS {
                return Err(format!("NVRTC cubin: {r:?}"));
            }
            Ok(out)
        })();
        let _ = result::destroy_program(prog);
        made
    }
}

/// One module, loaded from `dir`'s entry for exactly this source, options, card and driver, or
/// compiled (and kept there): `what` names it in errors, `name` in the cache.
fn load_module_cached(
    ctx: &Arc<CudaContext>,
    dir: Option<&std::path::Path>,
    name: &str,
    what: &str,
    src: &str,
    arch: Option<&'static str>,
    tally: &mut KernelTally,
) -> Result<Arc<cudarc::driver::CudaModule>, String> {
    let compile = || cudarc::nvrtc::compile_ptx_with_opts(src, cudarc::nvrtc::CompileOptions { arch, ..Default::default() }).map_err(|err| format!("GPU: {what} compile: {err}"));
    let load = |ptx| ctx.load_module(ptx).map_err(|err| format!("GPU: load {what}s: {err}"));
    let key = match dir.map(|_| kernel_key(ctx, src, arch)) {
        Some(Ok(key)) => key,
        Some(Err(err)) => {
            tally.add(crate::kernel_cache::From::Compiled(Some(format!("{name}: no key ({err}); compiled"))));
            return load(compile()?);
        }
        None => {
            tally.add(crate::kernel_cache::From::Compiled(None));
            return load(compile()?);
        }
    };
    // NVRTC that cannot build this card's code (a card newer than it knows): the PTX path, noted.
    let (cubin, from) = match crate::kernel_cache::get(dir, name, &key, || nvrtc_cubin(ctx, src)) {
        Ok(got) => got,
        Err(err) => {
            tally.add(crate::kernel_cache::From::Compiled(Some(format!("{name}: no machine code ({err}); compiled"))));
            return load(compile()?);
        }
    };
    match load(cudarc::nvrtc::Ptx::from_binary(cubin)) {
        Ok(m) => {
            tally.add(from);
            Ok(m)
        }
        // A cubin the driver refuses (a damaged entry the checks passed): compile as the PTX path.
        Err(err) => {
            tally.add(crate::kernel_cache::From::Compiled(Some(format!("{name}: the driver refused its kept code ({err}); compiled"))));
            load(compile()?)
        }
    }
}

/// `load_kernels` with the cache at `dir` (None: compile everything), and its tally.
fn load_kernels_in(ctx: &Arc<CudaContext>, fast: bool, dir: Option<&std::path::Path>) -> Result<(Kernels, KernelTally), String> {
    let mut tally = KernelTally::default();
    let prefix = if fast { FAST_MATH } else { "" };
    let (name, mma_name) = if fast { ("fast", "mma.fast") } else { ("strict", "mma.strict") };
    let module = load_module_cached(ctx, dir, name, "kernel", &format!("{prefix}{KERNELS}"), None, &mut tally)?;
    let k = |name: &str| module.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"));
    let mma_module = match ctx.compute_capability().map_err(e("compute capability"))? {
        (major, _) if major >= 8 => Some(load_module_cached(ctx, dir, mma_name, "int8 kernel", &format!("{prefix}{KERNELS_MMA}"), Some("compute_80"), &mut tally)?),
        _ => None,
    };
    let km = |name: &str| mma_module.as_ref().map(|m| m.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"))).transpose();
    let kernels = Kernels {
        matvec: k("q8_0_matvec")?,
        matvec3: k("q8_0_matvec3")?,
        matmul: k("q8_0_matmul")?,
        gemm: k("q8_0_gemm")?,
        gemm_experts: k("q8_0_gemm_experts")?,
        gemm_experts_down: k("q8_0_gemm_experts_down")?,
        quant: km("quant_q8")?,
        mma: km("q8_mma_gemm")?,
        mma3: km("q8_mma_gemm3")?,
        gate_up: km("q8_mma_gate_up")?,
        gate_up_q8: km("q8_mma_gate_up_q8")?,
        fast: km("q8_fast_gemm")?,
        fast3: km("q8_fast_gemm3")?,
        fast_rows: km("q8_rows")?,
        quant_q4h: km("quant_q4h")?,
        q4_mma: km("q4h_mma_gemm")?,
        fast_tokens: km("q8_tokens")?,
        fast_swiglu: km("swiglu_tokens")?,
        attn_mma: km("attn_mma_h")?,
        attn_mma_hh: km("attn_mma_hh")?,
        attn_stream_dh: km("attn_stream_dh_h")?,
        attn_mma_q: km("attn_mma_hq")?,
        attn_q8: match (
            km("key_centre")?,
            km("keys_q8")?,
            km("queries_q8")?,
            km("attn_mma_q8")?,
            km("attn_mma_q8x")?,
            km("vals_scale")?,
            km("vals_q8")?,
            km("attn_mma_q8p")?,
            km("attn_mma_q8ps")?,
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(x), Some(vs), Some(vq), Some(p), Some(ps)) => Some([a, b, c, d, x, vs, vq, p, ps]),
            _ => None,
        },
        attn_q8s: match (km("seg_bias")?, km("attn_mma_q8s")?, km("attn_mma_q8xs")?, km("nonfinite_count")?) {
            (Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
            _ => None,
        },
        attn_q8f: match (km("page_keys_q8")?, km("page_vals")?, km("page_scores")?, km("blk_weights")?, km("est_sum")?, km("attn_mma_q8xf")?, km("rows_off")?) {
            (Some(page_keys), Some(page_vals), Some(page_scores), Some(blk_weights), Some(est_sum), Some(attn), Some(rows_off)) => {
                Some(stored::SparseFns { page_keys, page_vals, page_scores, blk_weights, est_sum, attn, rows_off })
            }
            _ => None,
        },
        prep_carry: match (km("key_centre_carry")?, km("vals_scale_carry")?) {
            (Some(c), Some(v)) => Some([c, v]),
            _ => None,
        },
        f32_matvec: k("f32_matvec")?,
        q4h_matvec: k("q4h_matvec")?,
        moe_gate_up_q4h: k("moe_gate_up_q4h")?,
        rmsnorm: k("rmsnorm")?,
        add_rmsnorm: k("add_rmsnorm")?,
        argmax_part: k("argmax_part")?,
        argmax_final: k("argmax_final")?,
        moe_route: k("moe_route")?,
        mask_experts: k("mask_experts")?,
        qk_rope_store: k("qk_rope_store")?,
        attn_partial: k("attn_partial")?,
        attn_rows: k("attn_rows")?,
        attn_flash: k("attn_flash")?,
        attn_combine: k("attn_combine")?,
        swiglu: k("swiglu")?,
        add_rmsnorm_q8: k("add_rmsnorm_q8")?,
        add_rmsnorm_q8w: k("add_rmsnorm_q8w")?,
        add_rmsnorm_tokens: k("add_rmsnorm_tokens")?,
        swiglu_q8: k("swiglu_q8")?,
        embed_q8: k("embed_q8")?,
        add: k("add")?,
        moe_reduce: k("moe_reduce")?,
        moe_affine: k("moe_affine")?,
        scatter_rows: k("scatter_rows")?,
        moe_gate_up: k("moe_gate_up")?,
        moe_down: k("moe_down")?,
        q4: Q4Kernels {
            matvec: k("q4_0_matvec")?,
            matmul: k("q4_0_matmul")?,
            gemm: k("q4_0_gemm")?,
            gemm_experts: k("q4_0_gemm_experts")?,
            gemm_experts_down: k("q4_0_gemm_experts_down")?,
            moe_gate_up: k("moe_gate_up_q4")?,
            moe_down: k("moe_down_q4")?,
            mma: km("q4_mma_gemm")?,
            rows: km("q4_rows")?,
        },
        moe_gate_up_routed: k("moe_gate_up_routed")?,
        moe_down_routed: k("moe_down_routed")?,
        moe_gate_up_routed_q4: k("moe_gate_up_routed_q4")?,
        moe_gate_up_routed_q4h: k("moe_gate_up_routed_q4h")?,
        moe_down_routed_q4: k("moe_down_routed_q4")?,
        gather_rows: k("gather_rows")?,
        qk_rope_store_h: k("qk_rope_store_h")?,
        qk_rope_store_w: k("qk_rope_store_w")?,
        qk_rope_store_hw: k("qk_rope_store_hw")?,
        qk_rope_store_hwq: k("qk_rope_store_hwq")?,
        attn_partial_h: k("attn_partial_h")?,
        attn_partial_ht: k("attn_partial_ht")?,
        attn_rows_h: k("attn_rows_h")?,
        attn_flash_h: k("attn_flash_h")?,
        attn_stream_h: k("attn_stream_h")?,
        attn_stream_combine: k("attn_stream_combine")?,
        kv_pack_tiles: k("kv_pack_tiles")?,
        kv_unpack_tiles: k("kv_unpack_tiles")?,
        kv_pack_fill: k("kv_pack_fill")?,
        attn_partial_hp: k("attn_partial_hp")?,
    };
    Ok((kernels, tally))
}

struct Kernels {
    matvec: CudaFunction,
    matvec3: CudaFunction,
    matmul: CudaFunction,
    gemm: CudaFunction,
    gemm_experts: CudaFunction,
    gemm_experts_down: CudaFunction,
    /// The int8 tensor-core GEMM and its activation rounding, on a card with mma over s8.
    quant: Option<CudaFunction>,
    mma: Option<CudaFunction>,
    /// The same GEMM over up to three matrices of one input in one launch.
    mma3: Option<CudaFunction>,
    /// A feed-forward's gate and up with swiglu in the epilogue.
    gate_up: Option<CudaFunction>,
    /// The same, rounding swiglu's output to int8 for down in the epilogue.
    gate_up_q8: Option<CudaFunction>,
    /// The opt-in fast prompt's GEMMs, the rounding of its weight rows and tokens, and its swiglu that
    /// rounds each token as it goes.
    fast: Option<CudaFunction>,
    fast3: Option<CudaFunction>,
    fast_rows: Option<CudaFunction>,
    /// G23: a token turned by the Hadamard transform and rounded to int4, and the int4 GEMM.
    quant_q4h: Option<CudaFunction>,
    q4_mma: Option<CudaFunction>,
    fast_tokens: Option<CudaFunction>,
    fast_swiglu: Option<CudaFunction>,
    /// A prompt's attention over an f16 cache on tensor cores, on a card with mma over f16.
    attn_mma: Option<CudaFunction>,
    /// The same with Q and P in two f16 halves (BS-05): STRICT's prompt attention for a model with experts.
    attn_mma_hh: Option<CudaFunction>,
    /// O-40: decode attention on the tensor cores in attn_stream_h's splits, Q and P in two f16 halves,
    /// f32-class against f64: the 30B's STRICT decode, and every warp level's.
    attn_stream_dh: Option<CudaFunction>,
    /// The same, writing its output rounded to int8 for o (quant_q8's bytes and scales) in its place.
    attn_mma_q: Option<CudaFunction>,
    /// Warp level 3's: key_centre, keys_q8, queries_q8 and attn_mma_q8, on a card with mma over s8;
    /// then level 6's attn_mma_q8x, the same with the softmax's exponentials in integers; then level
    /// 9's vals_scale, vals_q8 and attn_mma_q8p, which sum the weights as u8 P x i8 V; then level
    /// 10's attn_mma_q8ps, level 9's with the exponentials first-order.
    attn_q8: Option<[CudaFunction; 9]>,
    /// WB10's: seg_bias, attn_mma_q8s, attn_mma_q8xs and nonfinite_count.
    attn_q8s: Option<[CudaFunction; 4]>,
    /// WB11's.
    attn_q8f: Option<stored::SparseFns>,
    /// key_centre and vals_scale carried across a prompt's chunks: key_centre_carry, vals_scale_carry.
    prep_carry: Option<[CudaFunction; 2]>,
    f32_matvec: CudaFunction,
    /// Level 8's decode: one token at a time over G23's rotated 4-bit rows.
    q4h_matvec: CudaFunction,
    moe_gate_up_q4h: CudaFunction,
    rmsnorm: CudaFunction,
    add_rmsnorm: CudaFunction,
    argmax_part: CudaFunction,
    argmax_final: CudaFunction,
    moe_route: CudaFunction,
    mask_experts: CudaFunction,
    qk_rope_store: CudaFunction,
    attn_partial: CudaFunction,
    attn_rows: CudaFunction,
    attn_flash: CudaFunction,
    attn_combine: CudaFunction,
    swiglu: CudaFunction,
    /// add_rmsnorm and swiglu that also round their output to int8, for the int8 GEMM after them.
    add_rmsnorm_q8: CudaFunction,
    /// add_rmsnorm_q8 for rows of at most 1024 values in 256 threads: the same bits.
    add_rmsnorm_q8w: CudaFunction,
    add_rmsnorm_tokens: CudaFunction,
    swiglu_q8: CudaFunction,
    embed_q8: CudaFunction,
    add: CudaFunction,
    moe_reduce: CudaFunction,
    moe_affine: CudaFunction,
    scatter_rows: CudaFunction,
    moe_gate_up: CudaFunction,
    moe_down: CudaFunction,
    /// The 4-bit twins of matvec, matmul, gemm, gemm_experts, moe_gate_up, moe_down and mma, for
    /// experts streamed from the `.warp` sidecar ([`Gpu::experts_q4`]).
    q4: Q4Kernels,
    moe_gate_up_routed: CudaFunction,
    moe_down_routed: CudaFunction,
    moe_gate_up_routed_q4: CudaFunction,
    moe_gate_up_routed_q4h: CudaFunction,
    moe_down_routed_q4: CudaFunction,
    gather_rows: CudaFunction,
    /// The cache kernels over an f16 cache, the default; those above read an f32 one (`--kv-f32`).
    qk_rope_store_h: CudaFunction,
    /// qk_rope_store over a chunk with heads 128 wide, a warp a head: the same bits, f32 and f16 cache.
    qk_rope_store_w: CudaFunction,
    qk_rope_store_hw: CudaFunction,
    /// qk_rope_store_hw that also rounds its query heads as queries_q8 does, for warp level 3's attention.
    qk_rope_store_hwq: CudaFunction,
    attn_partial_h: CudaFunction,
    attn_partial_ht: CudaFunction,
    attn_rows_h: CudaFunction,
    attn_flash_h: CudaFunction,
    /// G25: warp's decode attention over an f16 cache, and its combine (`Gpu::stream_parts`).
    attn_stream_h: CudaFunction,
    attn_stream_combine: CudaFunction,
    /// BS-14: full tiles of an f16 cache into kv_pack's slots.
    kv_pack_tiles: CudaFunction,
    kv_unpack_tiles: CudaFunction,
    kv_pack_fill: CudaFunction,
    /// BS-14: attn_partial_h reading the packed tiles from their slots.
    attn_partial_hp: CudaFunction,
}

struct Q4Kernels {
    matvec: CudaFunction,
    matmul: CudaFunction,
    gemm: CudaFunction,
    gemm_experts: CudaFunction,
    gemm_experts_down: CudaFunction,
    moe_gate_up: CudaFunction,
    moe_down: CudaFunction,
    mma: Option<CudaFunction>,
    /// q4_rows: a 4-bit matrix as warp's int8 rows (matmul_expert), with the mma kernels.
    rows: Option<CudaFunction>,
}

/// Where a run's 4-bit experts come from (warp level 5, G05): the `.warp` sidecar's `experts.q4_0`
/// section. One record per (layer, expert) holds its gate, up and down rows as ggml Q4_0 blocks (an
/// f16 scale, then 16 bytes of nibbles: weights 0-15 low, 16-31 high), in the GGUF tensors' row
/// order; with each matrix's byte range in the record.
pub trait Q4Source: Send + Sync {
    /// Expert `expert` of layer `layer` (the model's own layer index), None when the source has no
    /// record of it.
    fn expert_q4(&self, layer: usize, expert: usize) -> Option<(&[u8], [std::ops::Range<usize>; 3])>;
}

/// Where level 10's experts take their rotated 4-bit gate and up from (G23): the `.warp` sidecar's
/// `expert.q4h` section, each matrix's rows as `q4h::rotate_and_round` writes them.
pub trait Q4hSource: Send + Sync {
    /// Layer `layer`'s expert `expert`'s gate (`matrix` 0) or up (1), or None.
    fn expert_q4h(&self, layer: usize, expert: usize, matrix: usize) -> Option<crate::q4h::RotatedQ4<'_>>;
}

/// Experts held in VRAM, keyed by (layer, expert), within `budget` bytes; and how many times each
/// expert of each placed layer has been chosen, at `layer * experts + expert`.
#[derive(Default)]
struct ExpertCache {
    /// What the card may hold: [`expert_limit`] of `asked` and `q4_total`.
    budget: u64,
    /// The VRAM the run asked for its experts ([`Gpu::cache_experts`]); 0 when none was asked.
    asked: u64,
    /// Every 4-bit expert's bytes with the 4-bit gear ([`Gpu::experts_q4`]); 0 without it.
    q4_total: u64,
    held: u64,
    /// BS-14: bytes a packed cache lent the budget while decode reads it packed, and the experts
    /// admitted while it was lent, oldest first, with their bytes.
    lent: u64,
    on_loan: Vec<((usize, usize), u64)>,
    /// O-41: with `kv_lends`, the bytes of the reachable context's f16 KV not mapped yet, lent to a
    /// budget that was fitted beside all of it; each segment decode maps takes its share back.
    kv_unmapped: u64,
    kv_lends: bool,
    /// The loan is open between a prompt's end and the next prompt: a prompt reads under the budget
    /// fitted, so its chunks' scratch finds the room it was fitted beside.
    kv_open: bool,
    /// The KV bytes of the context the budget was fitted beside: what is lent is this less what the
    /// cache has mapped, so a context the run can never reach (`--ctx` past `--max-tokens`) is lent too.
    kv_fit: u64,
    mats: HashMap<(usize, usize), ([DevMat; 3], u64)>,
    /// Every resident of `mats` by (heat, key), so the coldest is the first in [`coldest`]'s order:
    /// kept as `count`, `resident_in`, `resident_out` and `rebase` change a heat or the residents.
    cold: std::collections::BTreeSet<(u32, (usize, usize))>,
    /// This run's choices of each expert; what earlier runs chose is `carried`.
    uses: Vec<u32>,
    /// The counts earlier runs left, kept only to be saved with this run's: a run that chose its
    /// experts by them was slower to its first token and decoded slower on both a 3090 and a 3060.
    carried: Vec<u32>,
    /// `uses` when the prompt ended; empty until then. Swaps are judged on the choices made since,
    /// so a long prompt's counts cannot hold the cache against what decode chooses.
    base: Vec<u32>,
    /// Each expert's share of its heat from the prompt, as it stands: halved every
    /// [`PROMPT_HALF_LIFE`] decode tokens, its loss added to `base`.
    prompt_heat: Vec<u32>,
    /// Decode tokens since the prompt ended.
    decode_tokens: u64,
    per_layer: usize,
    /// Experts each token chooses in a layer.
    used: usize,
    /// Positions left in the run at the token being decoded, set by `forward`.
    left: usize,
    stats: ExpertStats,
    /// `stats` when the prompt ended; None until then.
    at_decode: Option<ExpertStats>,
    /// Rows of the prompt being read, all its chunks together; None outside a prompt, or when the
    /// caller did not say.
    prompt_rows: Option<usize>,
    /// The prompt begun has not made its room yet ([`Gpu::prompt_room`]).
    room_due: bool,
    /// While a prompt reads as a wavefront (BS-07): the arena the other chunk in flight allocates
    /// beside this one's ([`Self::keep_floor`]); 0 outside a wavefront.
    wave_arena: u64,
    /// Where `upload` repacks an expert's matrices for their copy to the card.
    staging: Staging,
    /// Every expert already split in pinned RAM, when the load built it ([`Gpu::pin_experts`]).
    arena: Option<Arc<Arena>>,
    /// While a prompt chunk's choices are placed with a [`Stager`]: an admitted expert gets its
    /// VRAM now and its weights later, staged in the order the chunk runs them; `pending` holds it
    /// until then.
    defer: bool,
    pending: Vec<(usize, usize)>,
    /// With the 4-bit gear ([`Gpu::experts_q4`]): where every expert's 4-bit record comes from. An
    /// expert is then streamed to the card the first time it is chosen and kept: nothing is evicted,
    /// nothing runs on the CPU while the card has room, and the records are all that is copied.
    q4: Option<Arc<dyn Q4Source>>,
    /// At warp level 10 ([`Gpu::experts_q4h`]): where each admitted expert's gate and up take a
    /// copy of their rotated 4-bit rows from, which decode multiplies in place of their Q8_0.
    q4h: Option<Arc<dyn Q4hSource>>,
    /// Residents [`ExpertCache::prefetch`] queued on the copy stream ahead of their layer, each with
    /// the event that fires once it has landed: a kernel reading one must wait on it first.
    landed: HashMap<(usize, usize), CudaEvent>,
    /// Layers whose residents changed since decode's tables of them were last written
    /// ([`Gpu::write_tables`]); an evicted expert's VRAM must leave its table before a span runs.
    changed: std::collections::BTreeSet<usize>,
    /// Decode's warm fill: experts the prompt chose that the card does not hold, most chosen
    /// first, still to be copied to fill the budget ([`ExpertCache::warm_issue`]).
    warm: std::collections::VecDeque<(usize, usize)>,
    /// The queue is built at decode's first token, from the prompt's counts.
    warm_due: bool,
    /// Warm copies handed to the worker, in the order it takes them: each expert, its bytes and the
    /// decode token it joins the residents at, [`WARM_DELAY`] after the one that queued it.
    warming: std::collections::VecDeque<((usize, usize), u64, u64)>,
    /// The warm fill's copier, kept only while it has copies to make.
    warm_worker: Option<CopyWorker>,
    /// Matrices the copiers that have stopped copied: added to `mats_copied` when stats are read.
    warm_copied: u64,
    /// Decode tokens begun since the warm fill's queue was built.
    warm_token: u64,
    /// Warm copies started in the token being decoded.
    warm_this_token: usize,
}

/// What copying one 30B expert to the card costs a prompt, in microseconds: 1,880.4 ms for 4,460
/// copies at 949 tokens on a 3090.
const COPY_US: f64 = 421.6;

/// What the CPU takes to run one expert for this many of a chunk's rows, in the card's order, in
/// microseconds: measured at 1, 2, 4, 8 and 16 rows on the desktop's pool (0.119, 0.166, 0.287,
/// 0.488, 1.000 ms), straight between them and on at the last slope past 16.
fn cpu_us(rows: usize) -> f64 {
    const AT: [(f64, f64); 5] = [(1.0, 119.0), (2.0, 166.0), (4.0, 287.0), (8.0, 488.0), (16.0, 1000.0)];
    let r = rows as f64;
    let i = AT.iter().position(|&(n, _)| n >= r).unwrap_or(AT.len() - 1).max(1);
    let ((n0, t0), (n1, t1)) = (AT[i - 1], AT[i]);
    t0 + (r - n0) * (t1 - t0) / (n1 - n0)
}

/// `cpu_us` for an expert the CPU runs under warp, in int8 (`quant::matmul_q8_warp`, G04): measured
/// at 1, 4, 16, 64 and 256 rows on the desktop's pool (0.114, 0.156, 0.392, 1.089, 3.946 ms, the
/// best of its packed and unpacked arms), straight between them and on at the last slope past 256.
fn cpu_warp_us(rows: usize) -> f64 {
    const AT: [(f64, f64); 5] = [(1.0, 114.0), (4.0, 156.0), (16.0, 392.0), (64.0, 1089.0), (256.0, 3946.0)];
    let r = rows as f64;
    let i = AT.iter().position(|&(n, _)| n >= r).unwrap_or(AT.len() - 1).max(1);
    let ((n0, t0), (n1, t1)) = (AT[i - 1], AT[i]);
    t0 + (r - n0) * (t1 - t0) / (n1 - n0)
}

/// An expert the CPU runs is chosen by at most one row in this many of the prompt. Decode leaves
/// it off the card until it earns a copy, so the prompt's own common experts stay on the card: in a
/// six-token prompt every expert is common, and running them on the CPU only moved their copies
/// into decode (the colours prompt, token 32 13% later on a 3090).
const CPU_EXPERT_SHARE: usize = 32;

/// A gate no warp level's rerouting drops, however little of the budget is spent.
const REROUTE_KEEP_GATE: f32 = 0.2;

/// The share of a prompt chunk's gate mass warp level `level` lets tail-expert rerouting drop
/// (`reroute_tail`): 1% at levels 4 and 5, 3% at 6, 6% at 7 and 8, 10% from 9. None below 4: every choice stands.
fn reroute_budget(level: u8) -> Option<f32> {
    match level {
        0..=3 => None,
        4 | 5 => Some(0.01),
        6 => Some(0.03),
        7 | 8 => Some(0.06),
        _ => Some(0.10),
    }
}

/// The threads a prompt's CPU experts run on, apart from the global pool: the ring's repack runs
/// there, on the copy path, and must not queue behind them. A quarter of the cores: on a 32-thread
/// host, 8 beat 4 at both prompt lengths and 16 at 240 tokens (1.905 s against 1.966 s).
fn cpu_expert_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let n = (cores / 4).max(1);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("cpu-experts-{i}")).build().expect("a thread pool")
    })
}

/// A decoded token's gate and up for expert `ex` on `hv`, in q8_0's warp order, so the card's swiglu
/// and the CPU's down after it give the bits the card would have. None when the expert is not Q8_0
/// with columns in 128s: it then runs whole in the CPU's own arithmetic.
fn decode_gate_up(m: &crate::qwen3::Moe, file: &[u8], hv: &[f32], ex: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    let [gm, um, dm] = m.expert(ex);
    if ![gm, um, dm].iter().all(|w| w.dtype == crate::gguf::DType::Q8_0 && w.cols.is_multiple_of(128)) {
        return None;
    }
    let mat = |w: crate::qwen3::Mat| &file[w.offset..w.offset + w.bytes()];
    let (mut g, mut u) = (vec![0.0f32; gm.rows], vec![0.0f32; um.rows]);
    rayon::join(
        || crate::quant::matmul_card_order(mat(gm), gm.rows, gm.cols, hv, 1, &mut g),
        || crate::quant::matmul_card_order(mat(um), um.rows, um.cols, hv, 1, &mut u),
    );
    Some((g, u))
}

/// What a prompt allocates beside the experts ([`Gpu::prompt_room`]): the KV it maps, `arena`, the
/// scratch of one chunk, and the stored keys. `wave`: the chunks read as a wavefront (BS-07).
fn prompt_need(kv: u64, arena: u64, keys: u64, wave: bool) -> u64 {
    // A wavefront holds two chunks' scratch at once (`prefill_chunks`).
    kv + if wave { 2 * arena } else { arena } + keys
}

/// Which of a layer's experts a prompt of `prompt_rows` rows runs on the CPU, given how many of a
/// chunk's rows chose each (`rows_of`) and which the card holds (`resident`). The candidates are the
/// experts the card would copy in, below GEMM_MIN rows and a small share of the prompt; they go to
/// the CPU fewest rows first for as long as that shortens the longer queue, the CPU's runs or the
/// link's copies of the rest, an expert's run priced by `price` (`cpu_us`, or `cpu_warp_us` when the
/// CPU multiplies in int8). Ties keep the expert on the link.
fn cpu_runs(rows_of: &[usize], resident: impl Fn(usize) -> bool, prompt_rows: Option<usize>, price: fn(usize) -> f64) -> Vec<bool> {
    let mut cpu = vec![false; rows_of.len()];
    let Some(rows) = prompt_rows else { return cpu };
    let copies = (0..rows_of.len()).filter(|&ex| rows_of[ex] > 0 && !resident(ex)).count();
    let mut cand: Vec<usize> =
        (0..rows_of.len()).filter(|&ex| (1..GEMM_MIN).contains(&rows_of[ex]) && rows_of[ex] * CPU_EXPERT_SHARE <= rows && !resident(ex)).collect();
    cand.sort_by_key(|&ex| rows_of[ex]);
    let (mut on_cpu, mut best) = (0.0, copies as f64 * COPY_US);
    for (k, &ex) in cand.iter().enumerate() {
        on_cpu += price(rows_of[ex]);
        let span = on_cpu.max((copies - k - 1) as f64 * COPY_US);
        if span >= best {
            break;
        }
        best = span;
        cpu[ex] = true;
    }
    cpu
}

/// The experts of the next layer a prompt copies ahead, from `scores`, each row's guess at that
/// layer's router scores (`ne` an expert, overwritten): those the guess chooses that the card does
/// not hold and that the next layer's own rule ([`cpu_runs`]) would not run on the CPU.
fn prefetch_set(scores: &mut [f32], ne: usize, used: usize, resident: impl Fn(usize) -> bool, prompt_rows: Option<usize>, price: fn(usize) -> f64) -> Vec<usize> {
    let mut rows_of = vec![0usize; ne];
    for row in scores.chunks_exact_mut(ne) {
        crate::qwen3::route(row, used).into_iter().for_each(|(ex, _)| rows_of[ex] += 1);
    }
    let cpu = cpu_runs(&rows_of, &resident, prompt_rows, price);
    (0..ne).filter(|&ex| rows_of[ex] > 0 && !cpu[ex] && !resident(ex)).collect()
}

/// The CPU's experts' outputs on the card, one block of rows an expert, and where each block starts.
type CpuExpertsOut = (CudaSlice<f32>, HashMap<usize, usize>);

/// What packing an f16 cache for decode has done since `begin` (BS-14), counted in tiles of one
/// layer's K or V for one KV head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvPackStats {
    /// Tiles packed: at a prompt's end, and as decode filled them.
    pub packed: u64,
    /// Tiles whose escapes overflowed their room, kept f16 whole.
    pub kept_f16: u64,
    /// Tiles unpacked back to f16 at a prompt's start.
    pub unpacked: u64,
    /// The f16 cache's bytes unmapped now: whole segments every tile of which is packed.
    pub freed_bytes: u64,
    /// The packed store's bytes mapped now. What decode gains is `freed_bytes - slot_bytes`, which
    /// a cache of a few segments rounds to nothing and a long one does not.
    pub slot_bytes: u64,
}

/// What the expert cache did with this run's choices. Every choice is exactly one of `in_vram`,
/// `copied_in`, `for_a_chunk` (a prompt copied it to the card for its chunk only) or `on_cpu`;
/// `evicted` made room for a copy. `held` experts, `held_bytes` of VRAM, are resident now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertStats {
    /// Expert matrices copied to the card, `from_arena` of them from the pinned arena, and the
    /// arena's bytes; 0 without one.
    pub mats_copied: u64,
    pub from_arena: u64,
    pub arena_bytes: u64,
    pub chosen: u64,
    pub in_vram: u64,
    pub copied_in: u64,
    pub copied_bytes: u64,
    /// Every expert copied to the card and its bytes, by any route: a choice copied in, a prompt's
    /// copy ahead of its layer, or one copied for a chunk only. What the run moved over the link.
    pub uploaded: u64,
    pub uploaded_bytes: u64,
    pub for_a_chunk: u64,
    pub on_cpu: u64,
    pub evicted: u64,
    /// Experts a prompt copied ahead of their layer on the guess at its routing (G13's prefetch).
    pub prefetched: u64,
    /// A prompt's waits for its CPU experts while the card had the next chunk's work queued (BS-07).
    pub overlapped: u64,
    pub held: u64,
    pub held_bytes: u64,
    /// `timed_copies` copies to VRAM took `copy_ns`; `cpu_runs` experts run on the CPU took `cpu_ns`.
    pub timed_copies: u64,
    pub copy_ns: u64,
    pub cpu_runs: u64,
    pub cpu_ns: u64,
    /// The margin a newcomer must now beat a resident by, from those costs.
    pub margin: u32,
    /// VRAM the run asked for experts, and what was held the first time the card had no room for
    /// another: from then the budget is what is held, and misses run on the CPU.
    pub asked_bytes: u64,
    pub ran_out_at: Option<u64>,
    /// Decode's choices of experts the card already held, which the card ran from its own routing
    /// inside the captured span, with no launch from the host (a subset of `in_vram`).
    pub card_routed: u64,
    /// Experts decode ran with gate and up as their rotated 4-bit rows (level 10, `Gpu::experts_q4h`).
    pub q4h_runs: u64,
    /// Experts decode's warm fill copied to the card after the first token, and their bytes.
    pub warm: u64,
    pub warm_bytes: u64,
    /// Warm copies not yet landed when their token came, so the decode thread waited for them.
    pub warm_stalls: u64,
    /// O-41: times the f16 KV mapped more of its reachable context, and the experts that went to
    /// make its room (a part of `evicted`).
    pub kv_maps: u64,
    pub kv_evicted: u64,
    /// Prompts that counted their KV and scratch against the card's free memory, the bytes the last
    /// one cut from the experts' budget, and the experts it evicted.
    pub prompt_rooms: u64,
    pub prompt_room_cut: u64,
    pub prompt_room_evicted: u64,
    /// Where the warm fill stopped: the experts' bytes held then, and why — [`WARM_BUDGET_FULL`],
    /// [`WARM_CARD_FULL`] or [`WARM_ALL_HELD`]. None while it runs, or when there was none.
    pub warm_end: Option<(u64, u8)>,
    /// The card's experts are the 4-bit gear's (`Gpu::experts_q4`); those on the CPU stay Q8_0.
    pub q4: bool,
    /// A MoE layer's host round trip, a token at a time: the times the host waited for the card
    /// (each a readback it needed before going on) and the copies it made to the card. The card is
    /// idle for each wait, so these are what a decode token spends between its layers.
    pub host_waits: u64,
    pub host_uploads: u64,
    /// LEMUR_DECODE_CLOCK=1: decode tokens clocked, and their nanoseconds — the token's wall on the
    /// host; on the card (CUDA events) its spans, the attention inside them, the experts the spans
    /// ran from the card's routing, and the experts the host launched; on the host its waits for
    /// the card, its time launching between waits, the CPU experts' tail and copies to the card.
    pub clock_tokens: u64,
    pub clock_wall_ns: u64,
    pub clock_span_ns: u64,
    pub clock_attn_ns: u64,
    pub clock_card_span_ns: u64,
    pub clock_card_host_ns: u64,
    pub clock_wait_ns: u64,
    pub clock_launch_ns: u64,
    pub clock_cpu_ns: u64,
    pub clock_copy_ns: u64,
}

impl ExpertStats {
    /// The choices made, and what was copied and evicted, since `earlier`; what is held is as now.
    pub fn since(&self, earlier: &ExpertStats) -> ExpertStats {
        ExpertStats {
            chosen: self.chosen - earlier.chosen,
            in_vram: self.in_vram - earlier.in_vram,
            copied_in: self.copied_in - earlier.copied_in,
            copied_bytes: self.copied_bytes - earlier.copied_bytes,
            uploaded: self.uploaded - earlier.uploaded,
            uploaded_bytes: self.uploaded_bytes - earlier.uploaded_bytes,
            for_a_chunk: self.for_a_chunk - earlier.for_a_chunk,
            on_cpu: self.on_cpu - earlier.on_cpu,
            evicted: self.evicted - earlier.evicted,
            prefetched: self.prefetched - earlier.prefetched,
            card_routed: self.card_routed - earlier.card_routed,
            q4h_runs: self.q4h_runs - earlier.q4h_runs,
            warm: self.warm - earlier.warm,
            warm_bytes: self.warm_bytes - earlier.warm_bytes,
            host_waits: self.host_waits - earlier.host_waits,
            host_uploads: self.host_uploads - earlier.host_uploads,
            clock_tokens: self.clock_tokens - earlier.clock_tokens,
            clock_wall_ns: self.clock_wall_ns - earlier.clock_wall_ns,
            clock_span_ns: self.clock_span_ns - earlier.clock_span_ns,
            clock_attn_ns: self.clock_attn_ns - earlier.clock_attn_ns,
            clock_card_span_ns: self.clock_card_span_ns - earlier.clock_card_span_ns,
            clock_card_host_ns: self.clock_card_host_ns - earlier.clock_card_host_ns,
            clock_wait_ns: self.clock_wait_ns - earlier.clock_wait_ns,
            clock_launch_ns: self.clock_launch_ns - earlier.clock_launch_ns,
            clock_cpu_ns: self.clock_cpu_ns - earlier.clock_cpu_ns,
            clock_copy_ns: self.clock_copy_ns - earlier.clock_copy_ns,
            ..*self
        }
    }
}

/// What a copy of an expert to VRAM costs, in CPU runs of it: a newcomer replaces the coldest
/// resident only once it has been chosen this many more times, and a preload must expect this many
/// uses. Fixed, so the same tokens make the same decisions every run — a price timed in the run
/// changed which experts were held from run to run. A 3090 measured a copy at 11 CPU runs.
const COPY_PRICE: u32 = 11;

/// What a copy into free room during decode costs, in uses of the expert before the run ends: more
/// than COPY_PRICE, because decode waits for it. On a 3090 the 30B decoded slower filling with 256
/// positions left (39.1 against 52.6 tok/s) and faster with 1024 (60.4 against 57.1).
const FILL_PRICE: u32 = 32;

/// Experts decode's warm fill starts copying after each MoE span is launched, while the host would
/// otherwise wait for the card: staging one on the host costs about what a span takes on the card.
/// Each is used from the token after the one that started it, the compute stream waiting for its
/// copy, so where an expert runs depends on the token count alone, never on how fast a copy went.
const WARM_PER_STOP: usize = 2;

/// Warm copies each decode token starts: up to [`WARM_PER_STOP`] at each MoE stop, and the rest after
/// the token's last span is launched, before its final wait. A fixed count, so where an expert runs
/// depends on the token count alone. The copies run on [`CopyWorker`]'s thread and stream, so the
/// decode thread only queues them. `LEMUR_WARM_PER_TOKEN=N` asks for N; 0 is no warm fill. On a 3090,
/// board-1008 with 144 tokens out decoded at 69.4 tok/s with none, 73.9 at 8 and 84.7 at 16, every
/// copy landed in time; 32 landed a third of its copies late, at 82.9, and 128 most of them, at 75.9.
const WARM_PER_TOKEN: usize = 16;

/// Decode tokens between a warm copy being queued and the expert joining the residents. A fixed
/// count, so where an expert runs depends on the token count alone; a copy not landed by then is
/// waited for, and counted in [`ExpertStats::warm_stalls`].
const WARM_DELAY: u64 = 2;

/// LEMUR_DECODE_CLOCK=1 times each decode token by where it goes (ExpertStats::clock_*). Its spans
/// are launched one kernel at a time rather than replayed as graphs, so it costs launches; compare
/// its tok/s with a run without it before reading its shares.
fn decode_clock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LEMUR_DECODE_CLOCK").is_ok_and(|v| v == "1"))
}

const CLOCK_SPAN: usize = 0;
const CLOCK_ATTN: usize = 1;
const CLOCK_CARD_SPAN: usize = 2;
const CLOCK_CARD_HOST: usize = 3;

thread_local! {
    /// The clocked token's event pairs on the compute stream, by CLOCK_*; None when no token is clocked.
    static CLOCK: std::cell::RefCell<Option<Vec<(CudaEvent, CudaEvent, usize)>>> = const { std::cell::RefCell::new(None) };
}

fn clocking() -> bool {
    CLOCK.with(|c| c.borrow().is_some())
}

fn clock_pair(a: Option<CudaEvent>, b: Option<CudaEvent>, what: usize) {
    if let (Some(a), Some(b)) = (a, b) {
        CLOCK.with(|c| {
            if let Some(v) = c.borrow_mut().as_mut() {
                v.push((a, b, what));
            }
        });
    }
}

fn warm_per_token() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LEMUR_WARM_PER_TOKEN").ok().and_then(|v| v.parse().ok()).unwrap_or(WARM_PER_TOKEN))
}

/// Why decode's warm fill stopped, in [`ExpertStats::warm_end`].
pub const WARM_BUDGET_FULL: u8 = 0;
pub const WARM_CARD_FULL: u8 = 1;
pub const WARM_ALL_HELD: u8 = 2;

impl ExpertCache {
    /// The VRAM the run asked its experts to stay within (`--vram-experts`, or the placement's).
    fn ask(&mut self, bytes: u64) {
        self.asked = bytes;
        self.limit();
    }

    /// The 4-bit gear's experts take `total` bytes, every one of them.
    fn take_q4_total(&mut self, total: u64) {
        self.q4_total = total;
        self.limit();
    }

    /// The budget is what was asked, never more than the 4-bit gear's experts can fill; with no
    /// budget asked the 4-bit gear holds them all. In whichever order the two were set.
    fn limit(&mut self) {
        // A loan (BS-14) adds to a budget, and gives none to a run that keeps no experts on the card.
        let base = expert_limit(self.asked, self.q4_total);
        let kv = self.kv_loan();
        let lent = if base == 0 { 0 } else { base.saturating_add(self.lent).saturating_add(kv) };
        self.budget = if self.q4_total > 0 { lent.min(self.q4_total) } else { lent };
        self.stats.asked_bytes = self.budget;
    }

    /// O-41: the bytes of the budget that are the KV's loan, open while decode runs.
    fn kv_loan(&self) -> u64 {
        if self.kv_lends && self.kv_open { self.kv_unmapped } else { 0 }
    }

    /// O-41: whether a decode miss of `bytes` fits only in the KV's loan, not the budget fitted. That
    /// room goes to the warm fill's copier, off the decode thread; room in the fitted budget is
    /// copied in now, as without a loan.
    fn only_the_loan_fits(&self, bytes: u64) -> bool {
        let loan = self.kv_loan();
        loan > 0 && self.warms() && self.held + bytes > self.budget.saturating_sub(loan)
    }

    /// WB05: bytes of 4-bit experts the run asked for that the card does not hold; None without the
    /// 4-bit gear.
    fn unheld_q4(&self) -> Option<u64> {
        (self.q4_total > 0).then(|| expert_limit(self.asked, self.q4_total).saturating_sub(self.held))
    }

    /// BS-14: `bytes` the packed cache freed, lent to the experts while decode reads it packed.
    fn lend(&mut self, bytes: u64) {
        self.lent = bytes;
        self.limit();
    }

    /// O-41: `unmapped` bytes of the reachable context's KV are not mapped yet, and are lent to the
    /// budget; the coldest residents go until what is held fits it. A budget the card or a prompt
    /// cut ([`Self::budget_was_cut`]) is never raised by the loan. The experts freed.
    fn kv_give_back(&mut self, unmapped: u64) -> usize {
        let before = self.budget;
        self.kv_unmapped = unmapped;
        self.limit();
        if self.budget_was_cut() {
            self.budget = self.budget.min(before);
        }
        let heat = |(l, x): (usize, usize)| self.heat(l * self.per_layer + x);
        let out = give_back(self.mats.iter().map(|(&k, &(_, b))| (k, b)), heat, self.held, self.budget);
        for &k in &out {
            self.evict(k);
        }
        self.stats.kv_evicted += out.len() as u64;
        out.len()
    }

    /// BS-14: the experts to evict, newest on loan first, before the loan is taken back.
    fn reclaim_plan(&self) -> Vec<(usize, usize)> {
        let base = expert_limit(self.asked, self.q4_total);
        let mut held = self.held;
        let mut out = Vec::new();
        for &(k, bytes) in self.on_loan.iter().rev() {
            if held <= base {
                break;
            }
            held = held.saturating_sub(bytes);
            out.push(k);
        }
        out
    }

    /// BS-14: the loan taken back.
    fn unlend(&mut self) {
        self.lent = 0;
        self.on_loan.clear();
        self.limit();
    }

    /// WB05: the budget back to what was asked, which running out of room had cut to what was held;
    /// with `more`, to at most that many bytes over what is held.
    fn reopen(&mut self, more: Option<u64>) {
        let asked = expert_limit(self.asked, self.q4_total);
        self.budget = more.map_or(asked, |m| asked.min(self.held + m));
    }

    /// Take the counts earlier runs left: kept to be saved, and never consulted by this run.
    fn carry(&mut self, prior: Vec<u32>) {
        self.carried = prior;
    }

    /// What to save: this run's choices added to the ones it carried.
    fn counts_to_save(&self) -> Vec<u32> {
        if self.carried.is_empty() {
            return self.uses.clone();
        }
        self.uses.iter().zip(&self.carried).map(|(a, b)| a.saturating_add(*b)).collect()
    }
}

/// Whether warp `level` over an f16 cache (`kv16`) of this model's shape stores a long prompt's keys
/// (WB10): level 3 and up, heads of 128 grouped evenly. The card adds its kernels ([`Gpu::stored_keys_here`]).
fn stores_keys(c: &Config, level: u8, kv16: bool) -> bool {
    kv16 && level >= 3 && c.head_dim == 128 && c.n_kv > 0 && c.n_head.is_multiple_of(c.n_kv)
}

/// The card bytes WB10's stored keys take for a warp `level` prompt reaching `positions` over an f16
/// cache (`kv16`), WB11's pages included at the levels that read them; 0 where the level stores none.
/// The prompt allocates them before its experts are copied, so the fit reserves them beside the experts.
pub fn stored_keys_bytes(c: &Config, level: u8, kv16: bool, positions: usize) -> u64 {
    if !stores_keys(c, level, kv16) {
        return 0;
    }
    stored::Store::bytes(c.n_layer, positions, c.n_kv, crate::planar_prefill::gamma(level, usize::MAX).is_some())
}

/// The VRAM the experts may hold: `asked` (0 = none asked), never more than `q4_total`, every 4-bit
/// expert's bytes (0 = no 4-bit gear). The card's cache and the model's prompt plan both take it.
pub fn expert_limit(asked: u64, q4_total: u64) -> u64 {
    match (asked, q4_total) {
        (0, t) | (t, 0) => t,
        (a, t) => a.min(t),
    }
}

impl ExpertCache {
    /// Whether the 4-bit gear streams every expert to the card and runs none on the CPU: it has
    /// room for every record. Short of it (asked for less, or the card ran out), an expert the card
    /// cannot keep would be copied again for every chunk that chooses it, so the prompt's rarely
    /// chosen ones run on the CPU in Q8_0, as without the gear.
    fn streams_all(&self) -> bool {
        self.q4.is_some() && self.budget >= self.q4_total
    }

    /// Whether decode's warm fill brings this cache's misses in: Q8_0, and the 4-bit gear short of
    /// room for every record. Not the gear that streams every expert at its first choice anyway, and
    /// not rotated rows (level 10), which the copier cannot lay out.
    fn warms(&self) -> bool {
        warm_per_token() > 0 && self.q4h.is_none() && !self.streams_all()
    }

    /// Decode's warm fill, at the start of each decode token. Copies queued [`WARM_DELAY`] tokens
    /// ago join the residents (the compute stream waits for each copy first), and at the first token
    /// the queue is built from the prompt's counts, where [`ExpertCache::warms`].
    /// [`ExpertCache::warm_issue`] queues the copies.
    fn warm_land(&mut self, stream: &Arc<CudaStream>) -> Result<(), String> {
        self.warm_this_token = 0;
        self.warm_token += 1;
        while self.warming.front().is_some_and(|w| w.2 <= self.warm_token) {
            let (k, bytes, _) = self.warming.pop_front().expect("checked above");
            let (done, waited) = self.warm_take()?;
            if waited || !done.landed.is_complete() {
                self.stats.warm_stalls += 1;
            }
            stream.wait(&done.landed).map_err(e("warm wait"))?;
            self.resident_in(k, (done.dst, bytes));
            self.changed.insert(k.0);
        }
        if std::mem::take(&mut self.warm_due) && self.warms() && self.budget > 0 {
            let mut order: Vec<usize> = (0..self.uses.len()).filter(|&i| self.uses[i] > 0).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(self.uses[i]), i));
            let pl = self.per_layer;
            self.warm = order.into_iter().map(|i| (i / pl, i % pl)).filter(|k| !self.mats.contains_key(k)).collect();
            if self.warm.is_empty() {
                self.stats.warm_end = Some((self.held, WARM_ALL_HELD));
            }
        }
        if self.warm.is_empty() && self.warming.is_empty() {
            // Nothing left to copy or land: the copier, its pinned slots and its stream go.
            self.warm_retire();
        }
        Ok(())
    }

    /// The next copy the worker queued, in the order they were handed to it, and whether the decode
    /// thread had to wait for the worker to finish laying it out.
    fn warm_take(&mut self) -> Result<(WarmDone, bool), String> {
        let w = self.warm_worker.as_ref().ok_or("GPU: a warm copy in flight with no copier")?;
        match w.done.try_recv() {
            Ok(r) => r.map(|d| (d, false)),
            Err(_) => {
                let r = w.done.recv().map_err(|_| "GPU: the warm copier stopped with copies in flight".to_string())?;
                r.map(|d| (d, true))
            }
        }
    }

    /// A decode miss the CPU runs is queued for the warm fill ahead of the prompt's counts, while
    /// the budget has room for it, so a later token finds it on the card.
    fn warm_wants(&mut self, k: (usize, usize), bytes: u64) {
        if !self.warms() || self.held + bytes > self.budget {
            return;
        }
        if self.warming.iter().any(|w| w.0 == k) || self.warm.contains(&k) {
            return;
        }
        self.warm.push_front(k);
    }

    /// Queue the next `n` experts of the warm fill with the copier, while the budget and the card
    /// have room; each joins the residents [`WARM_DELAY`] tokens later, at [`ExpertCache::warm_land`].
    /// The copier stopped, its jobs done, and what it copied kept for the stats.
    fn warm_retire(&mut self) {
        if let Some(w) = self.warm_worker.take() {
            self.warm_copied += w.finish();
        }
    }

    fn warm_issue(&mut self, stream: &Arc<CudaStream>, file: &[u8], net: &Qwen3, n: usize) -> Result<(), String> {
        if self.warm.is_empty() {
            return Ok(());
        }
        let mut started = 0;
        while started < n {
            let Some((li, ex)) = self.warm.pop_front() else {
                self.stats.warm_end.get_or_insert((self.held, WARM_ALL_HELD));
                break;
            };
            let Some(crate::qwen3::Ffn::Moe(m)) = net.layers.get(li).map(|l| &l.ffn) else { continue };
            if self.mats.contains_key(&(li, ex)) || self.warming.iter().any(|w| w.0 == (li, ex)) {
                continue;
            }
            let bytes = self.expert_bytes(li, ex, m);
            if self.held + bytes > self.budget {
                self.stats.warm_end = Some((self.held, WARM_BUDGET_FULL));
                self.warm.clear();
                break;
            }
            // The 4-bit gear copies an expert's record, sized by its ranges; Q8_0 its matrices.
            let q4 = match &self.q4 {
                Some(s) => {
                    let (_, ranges) = s.expert_q4(li, ex).ok_or_else(|| format!("GPU: the 4-bit experts have no record of expert {ex} of layer {li}"))?;
                    Some((s.clone(), ranges.map(|r| r.len())))
                }
                None => None,
            };
            let mut mats = Vec::with_capacity(3);
            for (j, x) in m.expert(ex).into_iter().enumerate() {
                let d = match &q4 {
                    Some((_, lens)) => dev_alloc_q4(stream, lens[j], &x),
                    None => dev_alloc(stream, x),
                };
                match d {
                    Ok(d) => mats.push(d),
                    Err(err) if err.contains("CUDA_ERROR_OUT_OF_MEMORY") => break,
                    Err(err) => return Err(err),
                }
            }
            let Ok(dst) = <[DevMat; 3]>::try_from(mats) else {
                // The card is full short of the budget: the fill stops where it is, and the budget
                // becomes what the card holds, as any upload that finds no room leaves it. A budget
                // left above it gives every later miss "room" the card does not have: none earns an
                // eviction, and decode runs them all on the CPU.
                self.stats.warm_end = Some((self.held, WARM_CARD_FULL));
                self.warm.clear();
                self.out_of_room(stream)?;
                break;
            };
            if self.warm_worker.is_none() {
                let slot_bytes = m.expert(0).iter().map(|x| x.bytes()).max().unwrap_or(0);
                self.warm_worker = Some(CopyWorker::start(stream.context().clone(), slot_bytes, file, self.arena.clone())?);
            }
            // The copy may not write the matrices before the compute stream has allocated them.
            let after = stream.record_event(None).map_err(e("warm event"))?;
            let w = self.warm_worker.as_mut().expect("started above");
            let src = match q4 {
                Some((s, _)) => WarmSrc::Q4(s, li, ex),
                None => WarmSrc::Q8(m.expert(ex)),
            };
            let sent = w.jobs.as_ref().map(|j| j.send(WarmJob { src, dst, after }).is_ok()).unwrap_or(false);
            if !sent {
                return Err("GPU: the warm copier stopped".into());
            }
            w.sent += 1;
            self.held += bytes;
            if self.lent > 0 {
                self.on_loan.push(((li, ex), bytes));
            }
            self.stats.uploaded += 1;
            self.stats.uploaded_bytes += bytes;
            self.stats.warm += 1;
            self.stats.warm_bytes += bytes;
            self.warming.push_back(((li, ex), bytes, self.warm_token + WARM_DELAY));
            started += 1;
            self.warm_this_token += 1;
        }
        if self.warm.is_empty() && self.warming.is_empty() {
            self.warm_retire();
        }
        Ok(())
    }

    /// A prompt begins, or the model goes: the warm fill's copies in flight land now, on the host,
    /// what was still queued is dropped, and the copier stops; the next prompt's end queues its own.
    fn warm_stop(&mut self) {
        while let Some((k, bytes, _)) = self.warming.pop_front() {
            match self.warm_take() {
                Ok((done, _)) => {
                    let _ = done.landed.synchronize();
                    self.resident_in(k, (done.dst, bytes));
                    self.changed.insert(k.0);
                }
                // Its room went with the copier's result; the budget gives back its bytes.
                Err(_) => self.held = self.held.saturating_sub(bytes),
            }
        }
        self.warm.clear();
        self.warm_due = false;
        self.warm_retire();
        self.warm_token = 0;
    }
}

/// The resident a newcomer would displace: the one of least `heat`, the lowest (layer, expert) among
/// equals — never whichever the map yields first, whose order changes from run to run.
/// What a missed expert has earned ([`ExpertCache::earns`]): nothing, a copy into the budget's free
/// room, or the place of the resident named.
#[derive(Debug, PartialEq, Eq)]
enum Earned {
    No,
    Room,
    Evict((usize, usize)),
}

fn coldest(residents: impl Iterator<Item = (usize, usize)>, heat: impl Fn((usize, usize)) -> u32) -> Option<(usize, usize)> {
    residents.min_by_key(|&k| (heat(k), k))
}

/// The residents to free, coldest first in [`coldest`]'s order, until what is `held` fits `budget`.
fn give_back(residents: impl Iterator<Item = ((usize, usize), u64)>, heat: impl Fn((usize, usize)) -> u32, held: u64, budget: u64) -> Vec<(usize, usize)> {
    let mut order: Vec<((usize, usize), u64)> = residents.collect();
    order.sort_by_key(|&(k, _)| (heat(k), k));
    let mut held = held;
    order
        .into_iter()
        .take_while(|&(_, bytes)| {
            let over = held > budget;
            held = held.saturating_sub(bytes);
            over
        })
        .map(|(k, _)| k)
        .collect()
}

/// What the expert cache frees when the card runs out of room, for the buffers a prompt chunk
/// allocates as it runs. The largest on the 30B are its CPU experts' gate, up and output: 1024 rows
/// x 8 experts x (2 x 768 + 2048) f32 = 117 MiB, by arithmetic; twice that leaves room for the rest.
const ROOM_LEFT_FREE: u64 = 256 << 20;

/// At the end of a prompt, its counts weigh against decode's as if it were at most this many tokens.
const PROMPT_WEIGHT_TOKENS: usize = 256;

/// Decode tokens over which the prompt's share of every expert's heat halves, so a resident decode
/// never chooses becomes the one a decode-hot newcomer displaces, at the same COPY_PRICE.
const PROMPT_HALF_LIFE: u64 = 8;

impl ExpertCache {
    /// The format decode's routed kernels read this cache's experts in, from its gears.
    fn routed(&self) -> Routed {
        match (&self.q4h, &self.q4) {
            (Some(_), q4) => Routed::Rotated { down_q4: q4.is_some() },
            (None, Some(_)) => Routed::Q4,
            (None, None) => Routed::Q8,
        }
    }

    /// The VRAM expert `ex` of layer `li` takes: its 4-bit record's bytes with the 4-bit gear, its
    /// Q8_0 matrices' otherwise.
    fn expert_bytes(&self, li: usize, ex: usize, m: &crate::qwen3::Moe) -> u64 {
        let rotated: u64 = match &self.q4h {
            Some(_) => m.expert(ex)[..2].iter().map(|x| crate::q4::matrix_bytes(x.rows, x.cols) as u64).sum(),
            None => 0,
        };
        // With the 4-bit gear and rotated rows (level 10) gate and up are their rotated rows alone,
        // so only down's Q4_0 is added; Q4_0 and rotated rows both take 18 bytes a block of 32.
        let own: u64 = match (self.q4.as_ref().and_then(|s| s.expert_q4(li, ex)), &self.q4h) {
            (Some((_, r)), Some(_)) => r[2].len() as u64,
            (Some((_, r)), None) => r.iter().map(|r| r.len() as u64).sum(),
            (None, _) => m.expert(ex).iter().map(|x| x.bytes() as u64).sum(),
        };
        rotated + own
    }

    /// Expert `ex` of layer `li`'s gate and up as their rotated rows on the card (`q4h`), each laid
    /// out by `q4h::card_rows`; None when the card has no room for them.
    fn upload_rotated(&self, stream: &Arc<CudaStream>, li: usize, ex: usize) -> Result<Option<[CudaSlice<u8>; 2]>, String> {
        let Some(src) = &self.q4h else { return Err("GPU: no rotated experts to upload".into()) };
        let mut out = Vec::with_capacity(2);
        for j in 0..2 {
            let r = src.expert_q4h(li, ex, j).ok_or_else(|| format!("GPU: the rotated experts have no matrix {j} of expert {ex} of layer {li}"))?;
            match stream.clone_htod(&crate::q4h::card_rows(&r)) {
                Ok(w) => out.push(w),
                Err(err) if err.to_string().contains("CUDA_ERROR_OUT_OF_MEMORY") => return Ok(None),
                Err(err) => return Err(format!("GPU: upload rotated expert rows: {err}")),
            }
        }
        Ok(out.try_into().ok())
    }

    /// Start copying expert `ex` of layer `li` to the card ahead of its layer, on `st`'s copy stream,
    /// if the cache will admit it now; nothing if it is resident or already on its way, or if there
    /// is no room. The prompt's loop waits for its copy instead of making its own. The copy stream
    /// first waits for what the compute stream has queued, which allocated the expert's VRAM.
    fn prefetch(&mut self, st: &mut Stager, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<(), String> {
        // The 4-bit gear streams its own copies; the ring would fill a 4-bit expert with Q8_0.
        if self.q4.is_some() {
            return Ok(());
        }
        let k = (li, ex);
        if self.mats.contains_key(&k) {
            return Ok(());
        }
        let defer = std::mem::replace(&mut self.defer, true);
        let admitted = self.admit(stream, file, li, ex, m);
        self.defer = defer;
        if !admitted? {
            return Ok(());
        }
        self.pending.retain(|&p| p != k);
        st.ring.copy.join(stream).map_err(e("staging wait"))?;
        let (mats, _) = self.mats.get_mut(&k).expect("just admitted");
        let landed = st.ring.fill(file, m.expert(ex), mats, self.arena.as_deref())?;
        self.landed.insert(k, landed);
        self.stats.prefetched += 1;
        Ok(())
    }

    fn admit(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<bool, String> {
        let bytes = self.expert_bytes(li, ex, m);
        if self.held + bytes > self.budget {
            return Ok(false);
        }
        // A budget the card cannot hold fills it before the budget runs out: colder residents make the
        // room the chunk's own buffers need beside this copy, before it is made, so the newcomer the
        // chunk is about to read is never the one freed.
        self.keep_room(stream, bytes)?;
        let Some(mats) = self.upload(stream, file, li, ex, m)? else { return Ok(false) };
        self.resident_in((li, ex), (mats, bytes));
        self.changed.insert(li);
        self.held += bytes;
        if self.lent > 0 {
            self.on_loan.push(((li, ex), bytes));
        }
        if self.defer {
            self.pending.push((li, ex));
        }
        Ok(true)
    }

    /// Free resident `k`. A staged copy into it has always landed by now: the chunk that staged it
    /// made the compute stream wait for it before running it, and frees run on that stream. One
    /// prefetched and evicted before its layer ran is waited for here, on the host, before its VRAM
    /// can be handed to another.
    fn evict(&mut self, k: (usize, usize)) {
        if let Some(landed) = self.landed.remove(&k) {
            let _ = landed.synchronize();
        }
        let (_, bytes) = self.resident_out(k);
        self.changed.insert(k.0);
        self.held -= bytes;
        self.on_loan.retain(|&(l, _)| l != k);
        self.stats.evicted += 1;
    }

    /// Expert `ex`'s three matrices on the card; None when the card has no room for them, which
    /// caps the budget at what is held ([`Self::out_of_room`]). Any other failure is an error.
    fn upload(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<Option<[DevMat; 3]>, String> {
        let mats = self.try_upload(stream, file, li, ex, m)?;
        if mats.is_none() {
            self.out_of_room(stream)?;
        } else {
            // Every route to the card comes through here: a choice copied in, a prompt's copy ahead
            // of its layer, one copied for a chunk only.
            self.stats.uploaded += 1;
            self.stats.uploaded_bytes += self.expert_bytes(li, ex, m);
        }
        Ok(mats)
    }

    /// Expert `ex`'s three matrices on the card; None when the card has no room for them, with the
    /// budget left as it is. Any other failure is an error.
    /// With rotated experts ([`Gpu::experts_q4h`]) each copy's gate and up carry their rotated rows
    /// too: in the 4-bit stream, in place of their Q4_0 (`DevMat::only_q4h`); otherwise beside it.
    fn try_upload(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<Option<[DevMat; 3]>, String> {
        let Some(mut mats) = self.try_upload_own(stream, file, li, ex, m)? else { return Ok(None) };
        if self.q4h.is_some() && !mats[0].only_q4h {
            let Some([g, u]) = self.upload_rotated(stream, li, ex)? else { return Ok(None) };
            (mats[0].q4h, mats[1].q4h) = (Some(g), Some(u));
        }
        Ok(Some(mats))
    }

    fn try_upload_own(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<Option<[DevMat; 3]>, String> {
        if let Some(src) = self.q4.clone() {
            let (rec, ranges) = src.expert_q4(li, ex).ok_or_else(|| format!("GPU: the 4-bit experts have no record of expert {ex} of layer {li}"))?;
            let shapes = m.expert(ex);
            self.stats.mats_copied += 3;
            let mut out = Vec::with_capacity(3);
            // Level 10: gate and up are their rotated rows alone, down G05's Q4_0.
            let rotated = match self.q4h.is_some() {
                true => match self.upload_rotated(stream, li, ex)? {
                    Some(r) => Some(r),
                    None => return Ok(None),
                },
                false => None,
            };
            if let Some([g, u]) = rotated {
                for (shape, q) in shapes[..2].iter().zip([g, u]) {
                    match stream.alloc_zeros::<u8>(1) {
                        Ok(w) => out.push(DevMat { w, rows: shape.rows as i32, cols: shape.cols as i32, f32: false, q4: true, fast: None, q4h: Some(q), only_q4h: true, q4h_decode_only: false }),
                        Err(err) if err.to_string().contains("CUDA_ERROR_OUT_OF_MEMORY") => return Ok(None),
                        Err(err) => return Err(format!("GPU: a rotated expert's empty rows: {err}")),
                    }
                }
            }
            for (shape, r) in shapes.iter().zip(ranges).skip(out.len()) {
                match dev_mat_q4(stream, rec.get(r.clone()).ok_or("GPU: a 4-bit expert's range is past its record")?, shape) {
                    Ok(d) => out.push(d),
                    Err(err) if err.contains("CUDA_ERROR_OUT_OF_MEMORY") => return Ok(None),
                    Err(err) => return Err(err),
                }
            }
            return Ok(out.try_into().ok());
        }
        let defer = self.defer;
        let staging = &mut self.staging;
        let arena = self.arena.as_deref();
        let copied = &mut self.stats.mats_copied;
        let mut one = |x: Mat, staging: &mut Staging| -> Result<DevMat, String> {
            if defer {
                return dev_alloc(stream, x);
            }
            *copied += 1;
            if let Some(a) = arena.filter(|a| a.get(&x).is_some()) {
                let mut d = dev_alloc(stream, x)?;
                a.copy(stream, &x, &mut d)?;
                return Ok(d);
            }
            dev_mat_staged(stream, staging, file, x)
        };
        match m.expert(ex).map(|x| one(x, staging)) {
            [Ok(a), Ok(b), Ok(c)] => Ok(Some([a, b, c])),
            [a, b, c] => {
                let err = [a.err(), b.err(), c.err()].into_iter().flatten().next().expect("one upload failed");
                if !err.contains("CUDA_ERROR_OUT_OF_MEMORY") {
                    return Err(err);
                }
                Ok(None)
            }
        }
    }

    /// The card has no room for another expert: the coldest residents are freed until
    /// [`ROOM_LEFT_FREE`] is, and the budget becomes what is still held, so the run goes on with its
    /// misses on the CPU and the card keeps room for the buffers a chunk allocates as it runs (a
    /// card filled to its last byte failed the next chunk's upload of its CPU experts' output, and
    /// the run died). The frees are stream-ordered: every stream is waited on before this returns. The
    /// first time is recorded for the run's report.
    /// A prompt about to allocate `need` bytes beside its experts, with `free` bytes free on the card:
    /// the experts' budget is cut to what is left once the prompt and [`ROOM_LEFT_FREE`] are set
    /// aside, the coldest residents going until what is held fits it. A budget with that room
    /// already is untouched. The cut is recorded as the prompt's own (`prompt_room_cut`), never as
    /// the card running out of room, and a loan given back keeps it ([`Self::budget_was_cut`]).
    fn room_for_prompt(&mut self, free: u64, need: u64) {
        let room = (self.held + free).saturating_sub(need + ROOM_LEFT_FREE);
        if room >= self.budget {
            return;
        }
        self.stats.prompt_room_cut = self.budget - room;
        self.budget = room;
        while self.held > self.budget {
            let Some(k) = self.coldest_resident() else { break };
            self.evict(k);
            self.stats.prompt_room_evicted += 1;
        }
    }

    /// Whether the card ran out of room ([`ExpertStats::ran_out_at`]) or a prompt cut the budget for
    /// its room: either is a ceiling the KV's loan may not lift.
    fn budget_was_cut(&self) -> bool {
        self.stats.ran_out_at.is_some() || self.stats.prompt_room_cut > 0
    }

    fn out_of_room(&mut self, stream: &Arc<CudaStream>) -> Result<(), String> {
        self.stats.ran_out_at.get_or_insert(self.held);
        let floor = self.held.saturating_sub(ROOM_LEFT_FREE);
        while self.held > floor {
            let Some(k) = self.coldest_resident() else { break };
            self.evict(k);
        }
        self.budget = self.held;
        // The frees run on the compute stream, whichever stream asked: wait for every stream.
        stream.context().synchronize().map_err(e("sync after freeing expert room"))
    }

    /// `n` bytes on the card for a buffer a chunk multiplies its experts through. Where the card is
    /// full, the coldest experts are freed as a copy that finds no room frees them ([`Self::out_of_room`])
    /// and it is asked once more: a card the fit overfilled costs some experts, not the run.
    fn alloc_or_free(&mut self, stream: &Arc<CudaStream>, n: usize, what: &'static str) -> Result<CudaSlice<u8>, String> {
        if let Ok(buf) = stream.alloc_zeros::<u8>(n) {
            return Ok(buf);
        }
        self.out_of_room(stream)?;
        stream.alloc_zeros::<u8>(n).map_err(e(what))
    }

    /// Once per prompt, before its first chunk: [`Self::room_for_prompt`] against the driver's count
    /// of free memory, taken once every stream has run so memory freed but still queued is not paid
    /// twice.
    fn prompt_room(&mut self, stream: &Arc<CudaStream>, need: u64) -> Result<(), String> {
        self.stats.prompt_rooms += 1;
        stream.context().synchronize().map_err(e("sync before the prompt's room"))?;
        let free = cudarc::driver::result::mem_get_info().map(|(f, _)| f as u64).map_err(e("free memory on the card"))?;
        let budget = self.budget;
        self.room_for_prompt(free, need);
        if self.budget == budget {
            return Ok(());
        }
        stream.context().synchronize().map_err(e("sync after the prompt's room"))
    }

    /// A copy that fits can still leave the card short of what the chunk then allocates: with under
    /// half of [`ROOM_LEFT_FREE`] free beside the `copy` bytes about to land, the coldest residents are
    /// freed until all of it is, and the budget becomes what is still held plus that copy, as
    /// [`Self::out_of_room`] leaves it. The count is the driver's, taken again once every stream has
    /// run, so memory freed but still queued is not paid twice.
    fn keep_room(&mut self, stream: &Arc<CudaStream>, copy: u64) -> Result<(), String> {
        let free = || cudarc::driver::result::mem_get_info().map(|(f, _)| f as u64).map_err(e("free memory on the card"));
        if free()? >= self.keep_floor(copy) {
            return Ok(());
        }
        stream.context().synchronize().map_err(e("sync before counting free memory"))?;
        let mut short = match free()? {
            f if f >= self.keep_floor(copy) => return Ok(()),
            f => self.keep_short(f, copy),
        };
        self.stats.ran_out_at.get_or_insert(self.held);
        while short > 0 {
            let Some(k) = self.coldest_resident() else { break };
            let held = self.held;
            self.evict(k);
            short = short.saturating_sub(held - self.held);
        }
        self.budget = self.budget.min(self.held + copy);
        stream.context().synchronize().map_err(e("sync after freeing expert room"))
    }

    /// The free bytes [`Self::keep_room`] wants on the card once `copy` bytes land: under a
    /// wavefront, the other chunk's arena besides ([`Self::wave_arena`]).
    fn keep_floor(&self, copy: u64) -> u64 {
        copy + ROOM_LEFT_FREE / 2 + self.wave_arena
    }

    /// The bytes [`Self::keep_room`] frees when the card has `free` bytes free and `copy` must land.
    fn keep_short(&self, free: u64, copy: u64) -> u64 {
        (copy + ROOM_LEFT_FREE + self.wave_arena).saturating_sub(free)
    }

    /// Free the coldest resident, for a copy that must reach the card; false with none held.
    fn make_room(&mut self) -> bool {
        let Some(k) = self.coldest_resident() else { return false };
        self.evict(k);
        self.budget = self.held;
        true
    }

    /// Expert `ex` on the card for one prompt chunk, outside the cache: residents are freed, coldest
    /// first, until it fits, and then until the chunk keeps its room ([`Self::keep_room`]). Err when
    /// even an empty cache leaves no room.
    fn upload_spare(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<[DevMat; 3], String> {
        loop {
            if let Some(mats) = self.upload(stream, file, li, ex, m)? {
                self.keep_room(stream, 0)?;
                return Ok(mats);
            }
            if !self.make_room() {
                return Err(format!("GPU: no room on the card for expert {ex} of a prompt chunk, with no experts held"));
            }
        }
    }

    /// `admit`, counted as a copy made during the run.
    fn copy_in(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<bool, String> {
        let t = std::time::Instant::now();
        let admitted = self.admit(stream, file, li, ex, m)?;
        if admitted {
            // A deferred admit only took its VRAM; its copy runs later on the copy stream, untimed.
            if !self.defer {
                self.copied(t.elapsed().as_nanos() as u64);
            }
            self.stats.copied_in += 1;
            self.stats.copied_bytes += self.mats[&(li, ex)].1;
        }
        Ok(admitted)
    }

    /// Count a choice of expert `ex` of layer `li`, and bring it to VRAM if it has earned a place.
    /// `left` is the positions left in the run at a decoded token; None while the prompt is read,
    /// whose misses go to the card for the chunk anyway.
    fn chosen(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe, left: Option<usize>) -> Result<(), String> {
        self.count(li, ex);
        self.place(stream, file, li, ex, m, left)
    }

    /// Count a choice of expert `ex` of layer `li`. Every choice is counted, in the order tokens make
    /// them, however it is then placed.
    fn count(&mut self, li: usize, ex: usize) {
        let i = li * self.per_layer + ex;
        let resident = self.cold.remove(&(self.heat(i), (li, ex)));
        self.uses[i] += 1;
        if resident {
            self.cold.insert((self.heat(i), (li, ex)));
        }
        self.stats.chosen += 1;
    }

    /// Expert `k` joins the residents.
    fn resident_in(&mut self, k: (usize, usize), entry: ([DevMat; 3], u64)) {
        self.mats.insert(k, entry);
        self.cold_in(k);
    }

    /// Resident `k` leaves; its matrices and bytes.
    fn resident_out(&mut self, k: (usize, usize)) -> ([DevMat; 3], u64) {
        self.cold_out(k);
        self.mats.remove(&k).expect("a resident")
    }

    /// Resident `k` into the index, at its heat now.
    fn cold_in(&mut self, k: (usize, usize)) {
        self.cold.insert((self.heat(k.0 * self.per_layer + k.1), k));
    }

    /// Resident `k` out of the index.
    fn cold_out(&mut self, k: (usize, usize)) {
        self.cold.remove(&(self.heat(k.0 * self.per_layer + k.1), k));
    }

    /// The coldest resident in [`coldest`]'s order, from the index.
    fn coldest_resident(&self) -> Option<(usize, usize)> {
        self.cold.first().map(|&(_, k)| k)
    }

    /// Run a counted choice of expert `ex` of layer `li` where it now belongs: in VRAM if resident,
    /// copied in if the budget has room and what is `left` of the run repays the copy, or if it has
    /// been chosen COPY_PRICE more times than the coldest resident, on the CPU otherwise.
    fn place(&mut self, stream: &Arc<CudaStream>, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe, left: Option<usize>) -> Result<(), String> {
        let i = li * self.per_layer + ex;
        if self.mats.contains_key(&(li, ex)) {
            self.stats.in_vram += 1;
            return Ok(());
        }
        // Its warm copy is in flight: it joins the residents when its token comes, not before.
        if self.warming.iter().any(|w| w.0 == (li, ex)) {
            if left.is_none() {
                self.stats.for_a_chunk += 1;
            } else {
                self.stats.on_cpu += 1;
            }
            return Ok(());
        }
        // The 4-bit gear with room for every record streams each expert in at its first choice and
        // keeps it: the copy always pays, and nothing is evicted for it. Short of room, its experts
        // earn their places as Q8_0's do.
        let streams = self.streams_all();
        let fills = self.fill_pays(left) && !(left.is_some() && self.only_the_loan_fits(self.expert_bytes(li, ex, m)));
        if self.budget > 0 && (streams || fills) && self.copy_in(stream, file, li, ex, m)? {
            return Ok(());
        }
        if !streams {
            let room = self.held + self.expert_bytes(li, ex, m) <= self.budget;
            match self.earns_over(i, room, self.coldest_resident()) {
                Earned::No => {}
                // Decode with the warm fill on: the CPU runs it now and the copier brings it in.
                Earned::Room if left.is_some() && self.warms() => {}
                Earned::Room => {
                    if self.copy_in(stream, file, li, ex, m)? {
                        return Ok(());
                    }
                }
                Earned::Evict(k) => {
                    self.evict(k);
                    if self.copy_in(stream, file, li, ex, m)? {
                        return Ok(());
                    }
                }
            }
        }
        // A prompt's miss is copied to the card for its chunk; decode's runs on the CPU, and joins
        // the warm fill's queue ahead of the prompt's counts while the budget has room for it.
        if left.is_none() {
            self.stats.for_a_chunk += 1;
        } else {
            self.stats.on_cpu += 1;
            if !streams {
                let bytes = self.expert_bytes(li, ex, m);
                self.warm_wants((li, ex), bytes);
            }
        }
        Ok(())
    }

    /// Whether the expert at count index `newcomer`, missed and not copied into free room for its
    /// own sake, has earned a copy: chosen COPY_PRICE more times than the coldest of `residents`.
    fn earns(&self, newcomer: usize, room: bool, residents: impl Iterator<Item = (usize, usize)>) -> Earned {
        self.earns_over(newcomer, room, coldest(residents, |(l, x)| self.heat(l * self.per_layer + x)))
    }

    /// [`Self::earns`], given the coldest resident.
    fn earns_over(&self, newcomer: usize, room: bool, coldest: Option<(usize, usize)>) -> Earned {
        match coldest {
            Some((l, x)) if self.displaces(newcomer, l * self.per_layer + x) => {
                if room {
                    Earned::Room
                } else {
                    Earned::Evict((l, x))
                }
            }
            _ => Earned::No,
        }
    }

    /// Whether the expert at count index `newcomer` has earned the place of the resident at `resident`.
    fn displaces(&self, newcomer: usize, resident: usize) -> bool {
        self.heat(newcomer) >= self.heat(resident) + self.margin()
    }

    /// How many more choices a newcomer needs than the resident it would displace: COPY_PRICE.
    fn margin(&self) -> u32 {
        COPY_PRICE
    }

    /// Whether a miss is worth copying into free room with `left` positions of the run to go: an
    /// expert is chosen `used` positions in `per_layer`, so it will be chosen about
    /// left × used ÷ per_layer more times; the copy pays once that reaches FILL_PRICE. A prompt's
    /// misses (None) go to the card anyway, so they are kept.
    fn fill_pays(&self, left: Option<usize>) -> bool {
        let Some(left) = left else { return true };
        (left * self.used) as u64 >= u64::from(FILL_PRICE) * self.per_layer as u64
    }

    /// Record a copy to VRAM that took `ns`.
    fn copied(&mut self, ns: u64) {
        self.stats.timed_copies += 1;
        self.stats.copy_ns += ns;
        if clocking() {
            self.stats.clock_copy_ns += ns;
        }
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
        self.decode_tokens = 0;
        let (w, p) = (PROMPT_WEIGHT_TOKENS as u64, prompt_tokens.max(PROMPT_WEIGHT_TOKENS) as u64);
        self.prompt_heat = self.uses.iter().map(|&u| (u64::from(u) * w / p) as u32).collect();
        self.base = self.uses.iter().zip(&self.prompt_heat).map(|(&u, &h)| u - h).collect();
        self.reindex();
    }

    /// A decode token begins: every [`PROMPT_HALF_LIFE`] of them, the prompt's share of each heat halves.
    fn decode_token(&mut self) {
        self.decode_tokens += 1;
        if !self.decode_tokens.is_multiple_of(PROMPT_HALF_LIFE) || self.prompt_heat.is_empty() {
            return;
        }
        for (h, b) in self.prompt_heat.iter_mut().zip(self.base.iter_mut()) {
            let lost = *h - *h / 2;
            *h -= lost;
            *b += lost;
        }
        self.reindex();
    }

    /// Every resident's heat read again into the index, after the counts it is judged on moved.
    fn reindex(&mut self) {
        let pl = self.per_layer;
        let keys: Vec<(usize, usize)> = self.cold.iter().map(|&(_, k)| k).collect();
        self.cold = keys.into_iter().map(|(l, x)| (self.heat(l * pl + x), (l, x))).collect();
    }
}

/// Activations and the KV cache, in VRAM. Reallocated by `begin` for each sequence.
/// One chunk's pinned memory for its routing guess (`Gpu::guess_host`), given back to the pool when
/// dropped. Derefs to an Option that is always Some while the lease lives.
struct GuessLease<'a> {
    pool: &'a Mutex<Vec<cudarc::driver::PinnedHostSlice<f32>>>,
    h: Option<cudarc::driver::PinnedHostSlice<f32>>,
}

impl std::ops::Deref for GuessLease<'_> {
    type Target = Option<cudarc::driver::PinnedHostSlice<f32>>;
    fn deref(&self) -> &Self::Target {
        &self.h
    }
}

impl std::ops::DerefMut for GuessLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.h
    }
}

impl Drop for GuessLease<'_> {
    fn drop(&mut self) {
        if let Some(h) = self.h.take() {
            self.pool.lock().unwrap().push(h);
        }
    }
}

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
    /// One VRAM expert's output.
    ey: CudaSlice<f32>,
    /// A MoE layer's chosen experts' outputs, unweighted, a slot each in the order the router chose
    /// them, wherever each ran; and their weights, in the same order.
    slots: CudaSlice<f32>,
    slot_w: CudaSlice<f32>,
    // The decoded token's chosen experts, best first, as moe_route writes them beside slot_w.
    route_ids: CudaSlice<i32>,
    /// Each placed layer's table of the experts the card holds, three device addresses an expert
    /// (gate, up, down), 0 where it holds none or holds it as f32; one entry for a dense layer.
    /// Read by the routed kernels inside a captured span, so it is rewritten between spans, never
    /// during one; `tables_written` is false until the first write of every layer.
    tables: Vec<CudaSlice<u64>>,
    tables_written: bool,
    /// The stream the CPU's experts do their card work on, so it does not wait for the card's.
    side: Option<Arc<CudaStream>>,
    /// The CPU experts' gate and up on the card, for their swiglu.
    cg: CudaSlice<f32>,
    cu: CudaSlice<f32>,
    /// Split-K partials: per query head and run of `att_runs` of the cache, (max, sum, hd floats).
    part: CudaSlice<f32>,
    /// Each layer's K and V cache as 16-bit words: two per value for f32, one for f16 (`kv16`).
    kc: Vec<CudaSlice<u16>>,
    vc: Vec<CudaSlice<u16>>,
    kv16: bool,
    /// Warp level 3's key centre and level 9's value scales carried from one chunk of a prompt to the
    /// next (key_centre_carry, vals_scale_carry): each layer's running sums and maxima over positions
    /// 0..carry_top, made on first use. carry_top is Some only while a prompt is open
    /// (`prompt_open`) and its last chunk ended there; any other chunk walks from position 0.
    carry_sums: Vec<CudaSlice<f32>>,
    carry_maxes: Vec<CudaSlice<f32>>,
    carry_top: Option<usize>,
    /// While a prompt is open (`prompt_open`), the position its last chunk ends at.
    prompt_end: Option<usize>,
    /// The position being computed, for the kernels to read.
    pos: CudaSlice<i32>,
    /// The greedy next token, picked from the logits on the device, and the per-block bests it is
    /// picked from.
    next: CudaSlice<i32>,
    am_v: CudaSlice<f32>,
    am_i: CudaSlice<i32>,
    /// A dense forward captured once and replayed each token.
    graph: Option<Graph>,
    /// A model with experts: each host-free span of the decode step, in order, captured at the first
    /// token, with the MoE layer whose host step follows it (None for the last).
    spans: Vec<(Graph, Option<usize>)>,
    /// The planar int8 cache (`make_planar`), once the prompt's f16 cache was rewritten as it: decode
    /// stores into and attends from this, and `kc`/`vc` hold nothing.
    planar: Option<planar::Dev>,
    /// WB10: the prompt's keys as its int8 scores read them, while a long warp prompt is read.
    stored: Option<stored::Store>,
    /// WB10 did not get its keys' room for this run's prompt, and is not asked again.
    stored_refused: Option<crate::planar_prefill::StoredRefused>,
    /// Positions the caches hold: every one the run can reach, allocated once by `begin`, so the
    /// caches never move and a fitted run's VRAM is known before its first token. A cache grown
    /// as the context grew held 1.39-1.46x its arithmetic at its peak (each step allocated the
    /// larger copy beside the smaller), and a run fitted to 1x ran out of memory growing.
    cap: usize,
    /// BS-14 (`kv_pack`): each layer's K then V range, whose views are `kc` and `vc`; empty when
    /// the cache is plain allocations.
    regions: Vec<crate::kv_region::KvRegion>,
    /// O-41: `regions` are reserved for the whole reachable context and mapped a segment at a time
    /// as positions are written ([`Gpu::kv_grow`]), the rest lent to the expert budget.
    lazy: bool,
    /// BS-14: the furthest position a prompt has written (`prompt_close`).
    written: usize,
    /// BS-14: each layer's K then V slots (kv_pack::SLOT_BYTES a tile and KV head), mapped as
    /// tiles are packed, their views, and a keep byte a slot (1: the tile stayed f16).
    kv_slots: Vec<crate::kv_region::KvRegion>,
    slot_views: Vec<CudaSlice<u8>>,
    kept: Option<CudaSlice<u8>>,
    /// Tiles from position 0 with slots written.
    packed_tiles: usize,
    /// Tiles decode reads from their slots (attn_partial_hp), on the card: 0 while the f16 is whole.
    packed_dev: CudaSlice<i32>,
    /// BS-14: a prompt's end published packed tiles that the next prompt must take back to f16.
    slots_live: bool,
    kv_stats: KvPackStats,
}

/// BS-14 by default only where a layer's K range spans this many segments. A slot holds a tile in
/// 15,376 bytes against the f16's 16,384, so packing frees about one segment in sixteen, and costs
/// a whole segment of slots rounded up plus the open tail segment it cannot free: at 48 it frees
/// one or two segments a range, and below about 32 it frees nothing net or costs.
pub const KV_PACK_SEGMENTS: usize = 48;

impl Drop for State {
    fn drop(&mut self) {
        // A region's view is given back, not freed: the region frees its range after this.
        if !self.regions.is_empty() {
            for v in self.kc.drain(..).chain(self.vc.drain(..)) {
                crate::kv_region::KvRegion::forget(v);
            }
        }
        for v in self.slot_views.drain(..) {
            crate::kv_region::KvRegion::forget(v);
        }
    }
}

struct Graph(CudaGraph);
// SAFETY: the graph is only launched or dropped with the state's mutex held.
unsafe impl Send for Graph {}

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

/// Floats of the decode attention partials a card holds for a cache of `cap` positions, apart from
/// the cache itself: per query head and run, the run's max, its sum and `head_dim` values.
/// `begin_kv` reserves exactly this, so a fit can count it without restating the layout.
pub fn decode_part_floats(cfg: &Config, cap: usize) -> usize {
    cfg.n_head * att_runs(cap) * (cfg.head_dim + 2)
}

/// The warp level from which decode attends in G25's attn_stream_h. UNDECIDED: level 1 holds only
/// if warp-1's text at 65k stays byte-identical to STRICT's with it on (docs/WARP_GEARBOX.md);
/// that measurement sets this.
const STREAM_ATTN_LEVEL: u8 = 1;

/// The shortest cache whose decode attends on the tensor cores (`decode_attn`, O-40); below it, G25's
/// attn_stream_h under warp and attn_partial_h at STRICT. Every cache: decode_dh_bar measured
/// the tensor cores ahead at 300 positions (10.3 against 11.1 µs a layer) and at 1,064 (17.1 against 22.1).
const MMA_DECODE_FROM: usize = 1;

/// Which kernel a decode step (and a verify's rows) attends with over an f16 cache of 128-wide heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeAttn {
    /// attn_partial_h + attn_combine: f32 on the CUDA cores, in runs.
    Partial,
    /// G25's attn_stream_h: f32 on the CUDA cores, in splits.
    Stream,
    /// attn_stream_dh_h: Q and P as two f16 halves on the tensor cores, in splits, every product summed
    /// eight at a time from zero and added in f32: f32-class against f64. The 30B's STRICT, and warp's.
    MmaHalves,
}

/// The decode attention for a card that has the tensor-core decode kernels (`tensor_cores`), a model
/// with `experts` experts a layer, at warp `level`, over a cache of `cap` positions.
pub fn decode_attn(tensor_cores: bool, experts: usize, level: u8, cap: usize) -> DecodeAttn {
    let tc = tensor_cores && cap >= MMA_DECODE_FROM;
    match (tc, experts, level) {
        (true, 1.., 0) => DecodeAttn::MmaHalves,
        (true, _, l) if l >= STREAM_ATTN_LEVEL => DecodeAttn::MmaHalves,
        (false, _, l) if l >= STREAM_ATTN_LEVEL => DecodeAttn::Stream,
        _ => DecodeAttn::Partial,
    }
}

/// The splits attn_stream_h takes for a cache of `cap` on a card of `sms` multiprocessors: about two
/// blocks an SM, and no more than the runs `decode_part_floats` keeps room for. A function of the
/// cache, not of the position, so decode and a verify sum in the same order at every step.
fn stream_splits(sms: usize, cap: usize) -> usize {
    (2 * sms).min(att_runs(cap)).max(1)
}

/// attn_combine's launch for `nh` heads and `rows` rows of heads of `hd`: blocks of 256 threads,
/// each taking 32 of a head's dimensions, so a decode step at the 30B's shape is 128 blocks rather
/// than 32. A head whose hd is not a multiple of 32 is one block of hd threads.
fn combine_cfg(nh: usize, rows: usize, hd: usize) -> LaunchConfig {
    let (z, threads) = if hd.is_multiple_of(32) { (hd / 32, 256) } else { (1, hd) };
    LaunchConfig { grid_dim: (nh as u32, rows as u32, z as u32), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 }
}

/// Whether heads of `hd`, `nh` query heads over `nkv` KV heads, take attn_partial_h (attn_partial_h128:
/// heads of 128, at most 8 query heads a KV head) rather than attn_partial_ht.
fn partial_h_fits(hd: usize, nh: usize, nkv: usize) -> bool {
    hd == 128 && nkv > 0 && nh / nkv <= 8
}

/// Rows of a chunk attended at once by `attn_rows`: a slice's runs share one part buffer, which
/// grows with the slice times the cache.
const ATT_SLICE: usize = 128;

/// BS-04's capture. With LEMUR_DUMP_ATTN naming a directory, a prompt over an f16 cache writes
/// there, for every layer: the roped queries of `dump_tiles`' rows as attention reads them
/// (`q.L<layer>.p<first row>.f32`, f32 [row][query head][dim]); once its last chunk has stored them,
/// K and V for every prompt position as the cache holds them (`k.L<layer>.f16`, `v.L<layer>.f16`,
/// f16 bits [position][KV head][dim]); and `meta.json`. It changes nothing the prompt computes.
fn attn_dump_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("LEMUR_DUMP_ATTN").map(Into::into)
}

/// Query tiles of 64 rows a dump takes.
const DUMP_TILES: usize = 16;

/// The first rows of the query tiles dumped for a prompt ending at `end`: DUMP_TILES of 64, spread
/// evenly from row 0 to the last 64 rows; under 64 rows, one tile of all of them.
fn dump_tiles(end: usize) -> Vec<usize> {
    let Some(last) = end.checked_sub(64) else { return vec![0] };
    let mut t: Vec<usize> = (0..DUMP_TILES).map(|i| last * i / (DUMP_TILES - 1)).collect();
    t.dedup();
    t
}

/// Writes `bytes` to `path`, after what it holds when `append`, else in its place.
fn dump_write(path: &std::path::Path, bytes: &[u8], append: bool) -> Result<(), String> {
    use std::io::Write;
    let mut o = std::fs::OpenOptions::new();
    if append { o.append(true) } else { o.write(true).truncate(true) };
    let mut f = o.create(true).open(path).map_err(|err| format!("dump {}: {err}", path.display()))?;
    f.write_all(bytes).map_err(|err| format!("dump {}: {err}", path.display()))
}

/// attn_flash blocks a multiprocessor runs at once: `__launch_bounds__(256, 2)` and 48 KiB of shared
/// memory each, against sm_86's 100 KiB. `flash_bench` asserts it against what the card reports.
const FLASH_BLOCKS_PER_SM: usize = 2;

/// The card's multiprocessors, asked of the driver without a context: `None` with no driver or card.
/// Device 0, the one every context here opens.
pub fn sm_count() -> Option<usize> {
    static SMS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SMS.get_or_init(|| {
        use cudarc::driver::{result, sys::CUdevice_attribute};
        result::init().ok()?;
        let dev = result::device::get(0).ok()?;
        // SAFETY: dev came from cuDeviceGet.
        let n = unsafe { result::device::get_attribute(dev, CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) }.ok()?;
        usize::try_from(n).ok().filter(|&n| n > 0)
    })
}

/// Where warp's int8 prompt attention was measured to read a prompt sooner than f16 attention:
/// (the card's multiprocessors, query heads, KV heads, warp level, prompt tokens from which it wins).
/// Ready to first token, medians of 5, the 0.6B on prompts of 2 489, 3 645 and 5 050 tokens. On the
/// 3060 (28) level 3 ties level 1 at 2 489 and wins by 3% at 3 645 and 4% at 5 050. On the 3090 (82),
/// in two alternated rounds, level 3 ties level 1 at 3 645 (75.11 against 75.18 ms) and wins by 2.4–2.8%
/// at 5 050. Levels 6, 9 and 10 lose on both cards at every length.
const INT8_PROMPT_WINS: &[(usize, usize, usize, u8, usize)] = &[(28, 16, 8, 3, 3072), (82, 16, 8, 3, 4096)];

/// From how many prompt tokens INT8_PROMPT_WINS has warp's int8 prompt attention winning for this
/// card's multiprocessors, a model's heads and the warp `level`: None where it names no row, or where
/// the card's multiprocessors cannot be read. The table's one reader: `Gpu::int8_attn_from` (what the
/// prompt runs and the banner names) and `CardGears::three` (the level a run reports) both ask it.
fn int8_prompt_from(sms: Option<usize>, n_head: usize, n_kv: usize, level: u8) -> Option<usize> {
    let sms = sms?;
    INT8_PROMPT_WINS.iter().find(|&&(s, h, kv, l, _)| s == sms && h == n_head && kv == n_kv && l == level).map(|w| w.4)
}

/// Which kernel a prompt chunk over an f16 cache attends with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptAttn {
    /// attn_flash_h: f32 on the CUDA cores.
    Flash,
    /// attn_mma_h: f16 products on the tensor cores.
    Mma,
    /// attn_mma_hh: Q and P as two f16 halves on the tensor cores, as close to f64 as Flash.
    MmaHalves,
}

/// The prompt attention for a card that has the tensor-core kernels (`tensor_cores`), a model with
/// `experts` experts a layer, at warp `level`.
pub fn prompt_attn(tensor_cores: bool, experts: usize, level: u8) -> PromptAttn {
    match (tensor_cores, experts, level) {
        (false, _, _) => PromptAttn::Flash,
        (true, 0, _) | (true, _, 1..) => PromptAttn::Mma,
        (true, _, 0) => PromptAttn::MmaHalves,
    }
}

/// attn_mma_hh's launch (`f`) over `nkv` KV heads of `rows` query rows each (a chunk's rows times its
/// query heads a KV head): blocks of the kernel's own __launch_bounds__ threads, 16 rows a warp,
/// blockIdx.x the block of rows and blockIdx.y the KV head, so a KV head's blocks are launched together.
pub(crate) fn hh_launch(f: &CudaFunction, nkv: usize, rows: usize) -> Result<LaunchConfig, cudarc::driver::DriverError> {
    let threads = f.max_threads_per_block()? as u32;
    let groups = rows.div_ceil(16 * threads as usize / 32) as u32;
    Ok(LaunchConfig { grid_dim: (groups, nkv as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 })
}


/// The card's gears that run at a warp level: a MoE layer's prompt rerouting (`moe`, a share of
/// its tail experts' gate mass that grows at levels 6, 7 and 9, `reroute_budget`), the int8
/// attention (`int8`, where levels 6, 9 and 10 take theirs), rotated 4-bit rows on any projection
/// (`rotated`, level 8's) and on a dense layer's down (`body`, level 10's 4-bit body), and REAP's
/// masks on a MoE layer (`masked`, level 7's). Level 5 has none on the card: its 4-bit experts are
/// the model's (`Model::warp_level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CardGears {
    pub clips: bool,
    pub three: bool,
    pub moe: bool,
    pub int8: bool,
    pub rotated: bool,
    pub body: bool,
    pub masked: bool,
}

/// The level whose arithmetic the card runs when asked for `asked`: the highest level at or below it
/// whose own gear runs, walking down past each level whose gear is absent here.
pub fn card_level(asked: u8, g: CardGears) -> u8 {
    let runs = |level: u8| match level {
        10 => g.int8 || g.body,
        9 | 6 => g.int8 || g.moe,
        8 => g.rotated,
        7 => g.masked || g.moe,
        5 | 2 => false,
        4 => g.clips || g.moe,
        3 => g.three || g.int8,
        _ => true,
    };
    (0..=asked).rev().find(|&l| runs(l)).unwrap_or(0)
}

/// The prompt chunk from `floor` rows up whose attention fills whole waves of attn_flash blocks on a
/// card of `sms` multiprocessors. A chunk of b rows launches nkv * ceil(b * G / 64) blocks, and the
/// card runs sms * FLASH_BLOCKS_PER_SM at a time: a part-filled last wave costs as long as a full one.
/// The fewest whole waves at or past floor's blocks, and the most rows that launch exactly them; the
/// floor itself with no card, or none within twice it. A dense row's bits do not depend on the chunk
/// around it. A MoE row's expert outputs do: an expert that fewer than GEMM_MIN (32) of the chunk's
/// rows chose multiplies in q8_0_matmul, and one that 32 or more chose in the 64×64 GEMM, which sums
/// in another order, so a different chunk size can move a row's last bits and its text at a near-tie.
pub fn whole_wave_chunk(floor: usize, sms: Option<usize>, n_head: usize, n_kv: usize) -> usize {
    let Some(sms) = sms else { return floor };
    let slots = sms * FLASH_BLOCKS_PER_SM;
    let blocks = |b: usize| n_kv * (b * (n_head / n_kv)).div_ceil(64);
    let Some(first) = (floor..=2 * floor).find(|&b| blocks(b) % slots == 0) else { return floor };
    (first..=2 * floor).take_while(|&b| blocks(b) == blocks(first)).last().unwrap_or(first)
}

/// The prompt chunk a model with experts reads a `prompt`-token prompt in: `floor` for a prompt of
/// two chunks of it or fewer, where attention is a small share and a longer first chunk leaves a
/// slower short second one (1 768 tokens, ~3% slower on a 3090); past that, whole waves.
pub fn moe_prompt_chunk(floor: usize, prompt: usize, sms: Option<usize>, n_head: usize, n_kv: usize) -> usize {
    if prompt <= 2 * floor { floor } else { whole_wave_chunk(floor, sms, n_head, n_kv) }
}

/// The f32 buffers `prefill` allocates to read a chunk of `b` positions into a cache of `cap`, each
/// a count of floats; `prefill` allocates exactly these, so a fit that asks [`chunk_bytes`] reserves
/// what the card will hold.
pub struct ChunkFloats {
    /// The chunk's embeddings, and the hidden state.
    pub h: usize,
    /// Queries, and the attention output.
    pub q: usize,
    /// Keys, and values.
    pub kv: usize,
    /// The FFN's gate, and up.
    pub ff: usize,
    /// The attention partials: one float when the attention is flash-tiled.
    pub part: usize,
    /// The router's scores.
    pub scores: usize,
    /// Expert sums, gathered rows and expert output.
    pub moe: usize,
    /// Each row's chosen experts' outputs, a slot each, before they are summed.
    pub slots: usize,
    /// Bytes of activations rounded to int8 for the tensor-core GEMM, the widest a matmul reads;
    /// their scales are a float per 32.
    pub q8: usize,
    /// Rows attended at once, whether the attention runs in slices, and whether it is flash-tiled.
    pub slice: usize,
    pub tiled: bool,
    pub flash: bool,
}

impl ChunkFloats {
    pub fn of(c: &Config, experts: usize, used: usize, b: usize, cap: usize) -> ChunkFloats {
        Self::of_rows(c, experts, used, b, cap, true)
    }

    /// `of`, for a chunk that may (`flash_ok`) or may not attend in flash tiles. A verify may not: its
    /// rows keep decode's bits, so it attends in attn_partial's arithmetic at every head width.
    pub fn of_rows(c: &Config, experts: usize, used: usize, b: usize, cap: usize, flash_ok: bool) -> ChunkFloats {
        let (qd, kvd, hd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim, c.head_dim);
        let tiled = hd <= 128 && hd % 4 == 0;
        // A prompt is held to decode's text, not its bits: with 128-wide heads its attention runs in
        // tiles of 64 positions with a running max, written straight to att.
        let flash = flash_ok && hd == 128;
        // The tiled attention runs ATT_SLICE rows at a time, each slice's runs in one part buffer.
        let slice = if tiled { ATT_SLICE.min(b) } else { b };
        let moe_rows = if experts > 0 { b } else { 0 };
        ChunkFloats {
            h: b * c.d_model,
            q: b * qd,
            kv: b * kvd,
            ff: b * c.d_ff,
            part: if flash { 1 } else { slice * c.n_head * att_runs(cap) * (hd + 2) },
            scores: moe_rows * experts + 1,
            moe: moe_rows * c.d_model + 1,
            slots: moe_rows * used * c.d_model + 1,
            q8: b * c.d_model.max(qd).max(c.d_ff),
            slice,
            tiled,
            flash,
        }
    }

    /// Bytes of every buffer together.
    pub fn bytes(&self) -> usize {
        4 * (2 * self.h + 2 * self.q + 2 * self.kv + 2 * self.ff + self.part + self.scores + 3 * self.moe + self.slots) + self.q8 + 4 * (self.q8 / 32)
    }
}

/// Query vectors per block of `attn_rows`; must match `ROWS_QN` in the kernel source.
const ROWS_QN: usize = 16;
/// The fewest columns `matmul` runs as a tiled GEMM: below it a 64-column tile is mostly empty.
pub(crate) const GEMM_MIN: usize = 32;
/// The most copied experts one run of the joined GEMM holds at once (~5 MiB each on the 30B).
const RUN_COPIES: usize = 16;
/// The rows a dense model's last layer runs on past its K and V (`prefill`): GEMM_MIN, so every
/// kernel is the one the whole chunk takes and each row keeps its bits.
const TAIL_ROWS: usize = GEMM_MIN;
/// The most rows a verify reads: below GEMM_MIN every kernel runs decode's per-row arithmetic.
pub const VERIFY_MAX: usize = GEMM_MIN - 1;

/// The grid of an int8 GEMM launch over `row_tiles` tiles of 64 rows and `b` columns: column tiles
/// along x and row tiles along y, the order `q8_mma_gemm` and `q8_mma_gemm3` read them in.
fn mma_grid(row_tiles: u32, b: usize) -> (u32, u32, u32) {
    ((b as u32).div_ceil(64), row_tiles, 1)
}
/// Columns per warp of `q8_0_matmul`; must match `MM_COLS` in the kernel source.
const MM_COLS: u32 = 8;
/// Blocks in the first pass of the device argmax; the second pass is one block of this many threads.
const AM_BLOCKS: u32 = 128;

pub struct Gpu {
    stream: Arc<CudaStream>,
    f: Kernels,
    cfg: Config,
    layers: Vec<DevLayer>,
    /// G24's dropped layer (--warp level 10, `Qwen3::drop_layer`), as the model had it when placed:
    /// skipped in the prompt and decode, and each step into "the next layer" goes to the next that runs.
    dropped: Option<usize>,
    head: Option<DevHead>,
    /// Experts per MoE layer; 0 for a dense model.
    experts: usize,
    state: Mutex<Option<State>>,
    cache: Mutex<ExpertCache>,
    /// The staging ring a prompt's experts are copied through, made at the first MoE layer a
    /// prompt reads; Err when it could not be, and the copies are then made on the compute stream.
    stage: Mutex<Option<Result<Stager, String>>>,
    /// The pinned host memory prompt chunks' guesses at the next layer's routing come down into,
    /// one a chunk in flight: pinned while loading, kept across prompts, lent by `guess_host`, and
    /// pinned again only for a longer chunk.
    guess_host: Mutex<Vec<cudarc::driver::PinnedHostSlice<f32>>>,
    /// Weight bytes copied to VRAM (matrices and norms).
    pub placed_bytes: u64,
    /// The opt-in warp level (`warp`), 0 when off: every model's prompt, experts included, multiplies
    /// in int8, and the text can differ from the default's.
    warp: u8,
    /// A model with experts decodes its host-free spans as graphs (`moe_graph`); on unless turned off.
    moe_graph: bool,
    /// BS-14: an f16 cache is packed for decode where a layer's K range spans at least this many of
    /// the card's segments; never with None. `set_kv_pack`.
    kv_pack: Option<usize>,
    /// G19's static scales (`static_scales`), by layer: before Q/K/V, and before a dense gate/up.
    clip: Vec<[Option<f32>; 2]>,
    /// `q4h_a16`: the rotated 4-bit projections multiply every chunk one f32 column at a time.
    q4h_a16: bool,
    /// Whether `f` holds warp's kernels (`FAST_MATH`): placed so when warp was planned
    /// (`place_with`), or since `warp` took. A card without warp in force holds the strict ones.
    fast_math: bool,
    /// `set_int8_prompt_attn`: every warp prompt at level 3 and up attends in int8.
    int8_attn: bool,
    /// `set_stored_keys_from`: the prompt length from which WB10 reads; usize::MAX where none does.
    stored_from: std::sync::atomic::AtomicUsize,
    /// `set_stored_keys_cap`: the most bytes WB10's keys may take; u64::MAX for whatever is free.
    stored_cap: std::sync::atomic::AtomicU64,
    /// `set_stream_attn`: warp's decode attention is G25's where it can be (`stream_parts`); on
    /// unless turned off, to time it against attn_partial's or to see that it engaged.
    stream_attn: bool,
    /// `set_wavefront`: a prompt's chunks overlap one's CPU experts with the next's card work.
    wavefront: bool,
}

/// The rope kernel's YaRN arguments (frequency scale, ramp low, ramp high, mscale): all 0 when the
/// run has none, which the kernel reads as off and computes exactly as before YaRN existed.
fn yarn_args(y: Option<&crate::qwen3::Yarn>) -> (f32, f32, f32, f32) {
    y.map_or((0.0, 0.0, 0.0, 0.0), |y| (y.freq_scale, y.low, y.high, y.mscale))
}

impl Gpu {
    /// Whether placed layer `li` runs (it is not the dropped one, G24).
    fn runs(&self, li: usize) -> bool {
        self.dropped != Some(li)
    }

    /// The first placed layer after `li` that runs; None past the last.
    fn next_run(&self, li: usize) -> Option<usize> {
        (li + 1..self.layers.len()).find(|&j| self.runs(j))
    }

    /// The first placed layer that runs; None where none is placed.
    fn first_run(&self) -> Option<usize> {
        (0..self.layers.len()).find(|&j| self.runs(j))
    }
    /// Warp speed at `level`, 1 to `crate::WARP_BUILT`, which CHANGES THE TEXT; a level past it is
    /// refused and leaves warp off. Level 1: from now on a prompt chunk's matrices multiply as int8
    /// with one scale per weight row and one per token, summed in int32 over the whole row, instead
    /// of the exact default's per-32 blocks; each layer's Q8_0 matrices get a rounded copy on the
    /// card, about as many bytes again as their quants. Level 2 is level 1 here. Level 3 (G15): where
    /// the prompt attends on tensor cores (an f16 cache, heads of 128), its scores are int8 as
    /// attn8.rs makes them on the CPU, keys centred by their mean. At every level, prompt and decode
    /// alike, the card's norms, swiglu and attention round with its intrinsics (`FAST_MATH`, G20);
    /// decode's matrices are unchanged. Whether it took: it needs every layer on a card with mma
    /// over s8.
    pub fn warp(&mut self, level: u8) -> Result<bool, String> {
        if !crate::warp_is_built(level) {
            self.strict_kernels()?;
            return Err(crate::not_built(level));
        }
        if self.f.fast_rows.is_none() || self.f.mma.is_none() || !self.can_prefill() {
            self.strict_kernels()?;
            return Ok(false);
        }
        self.warp = level;
        // G20: every level rounds the norm, swiglu and attention with the card's intrinsics, which a
        // card placed for warp (`place_with`) compiled already.
        if !self.fast_math {
            self.f = load_kernels(self.stream.context(), true)?;
            self.fast_math = true;
        }
        let rows_f = self.f.fast_rows.as_ref().expect("checked above");
        for l in &mut self.layers {
            let mut ms = vec![&mut l.q, &mut l.k, &mut l.v, &mut l.o];
            if let DevFfn::Dense { gate, up, down } = &mut l.ffn {
                ms.extend([gate, up, down]);
            }
            for m in ms.into_iter().filter(|m| !m.f32) {
                let (rows, cols) = (m.rows as usize, m.cols as usize);
                let mut out = self.stream.alloc_zeros::<u8>(rows * cols + 4 * rows).map_err(e("alloc fast weights"))?;
                let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut lb = self.stream.launch_builder(rows_f);
                lb.arg(&m.w).arg(&mut out).arg(&m.rows).arg(&m.cols);
                // SAFETY: w holds rows*cols/32 Q8_0 blocks split (cols a multiple of 32); out holds
                // rows*cols bytes and rows f32 after them.
                unsafe { lb.launch(cfg) }.map_err(e("q8_rows"))?;
                self.placed_bytes += (rows * cols + 4 * rows) as u64;
                m.fast = Some(out);
            }
        }
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(true)
    }

    /// G19's level-4 half (docs/WARP_GEARBOX.md): from now on, where a residual add and norm feed the
    /// fast prompt's int8 tokens, the norm rounds them in the same pass at a static scale, `scale(layer,
    /// site)` (act.clip's amax / 127), instead of a second pass finding each token's maximum: a layer's
    /// Q/K/V input (`Site::Qkv`; layer 0's first norm has no add and keeps its pass) and a dense
    /// layer's gate/up input (`Site::GateUp`). A token past its clip saturates. Needs warp level 4 and
    /// warp's int8 rows. How many norms took a scale.
    pub fn static_scales(&mut self, scale: impl Fn(usize, crate::qwen3::Site) -> Option<f32>) -> usize {
        use crate::qwen3::Site;
        if self.warp < 4 || !self.fast() {
            return 0;
        }
        let ok = |s: Option<f32>| s.filter(|s| s.is_finite() && *s > 0.0);
        self.clip = self
            .layers
            .iter()
            .enumerate()
            .map(|(li, l)| {
                let qkv = if li > 0 && [&l.q, &l.k, &l.v].iter().all(|m| m.fast.is_some()) { ok(scale(li, Site::Qkv)) } else { None };
                let gate_up = match &l.ffn {
                    DevFfn::Dense { gate, up, .. } if gate.fast.is_some() && up.fast.is_some() => ok(scale(li, Site::GateUp)),
                    _ => None,
                };
                [qkv, gate_up]
            })
            .collect();
        self.clip.iter().flatten().filter(|s| s.is_some()).count()
    }

    /// The static scale before layer `li`'s Q/K/V (`site` 0) or gate/up (1), if `static_scales` set one.
    fn clip_at(&self, li: usize, site: usize) -> Option<f32> {
        self.clip.get(li).and_then(|c| c[site])
    }

    /// G23 (W4A4, docs/WARP_GEARBOX.md): from now on a prompt chunk multiplies each layer's q, k, v
    /// and o, and a dense layer's gate and up, as rotated 4-bit rows against 4-bit tokens on int4
    /// tensor cores: `get(layer, name)` gives a matrix's rows as `q4h` packs them (each row `W[r] H`,
    /// Q4_0), and each token is turned by `q4h::hadamard` and rounded to int4 on the card. A
    /// feed-forward's down stays int8: with its own rounding pass, int4 measured 1.27x int8 on a 30B
    /// expert's down, under the gear's 1.4x bar. Needs warp on. How many matrices took a copy.
    pub fn rotated<'a>(&mut self, get: impl Fn(usize, &str) -> Option<crate::q4h::RotatedQ4<'a>>) -> Result<usize, String> {
        if self.warp == 0 || self.f.quant_q4h.is_none() || self.f.q4_mma.is_none() {
            return Ok(0);
        }
        let mut took = 0;
        for (li, l) in self.layers.iter_mut().enumerate() {
            let mut ms = vec![("q", &mut l.q), ("k", &mut l.k), ("v", &mut l.v), ("o", &mut l.o)];
            if let DevFfn::Dense { gate, up, .. } = &mut l.ffn {
                ms.extend([("gate", gate), ("up", up)]);
            }
            for (name, m) in ms {
                let Some(r) = get(li, name) else { continue };
                rotated_fits(&r, m, li, name)?;
                let bytes = crate::q4h::card_rows(&r);
                self.placed_bytes += bytes.len() as u64;
                m.q4h = Some(self.stream.clone_htod(&bytes).map_err(e("upload rotated rows"))?);
                took += 1;
            }
        }
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(took)
    }

    /// Level 10's 4-bit decode body for the 0.6B (G23, docs/WARP_GEARBOX.md level 10): `rotated` with
    /// the body's q, k, v, o, gate and up (level 8, the prompt's and decode's), and then each dense
    /// layer's down as rotated 4-bit rows for decode alone (`q4h_matvec`); a prompt's GEMM keeps down's
    /// int8 copy, and a chunk under GEMM_MIN multiplies it as decode does. Needs what `rotated` needs:
    /// 0 without it. How many matrices took their rows.
    pub fn q4_body(&mut self, body: &crate::q4_body::Q4Body) -> Result<usize, String> {
        let mut took = self.rotated(|li, name| body.matrix(li, name))?;
        if took == 0 {
            return Ok(0);
        }
        for li in 0..self.layers.len() {
            let DevFfn::Dense { down, .. } = &mut self.layers[li].ffn else { continue };
            let Some(r) = body.matrix(li, "down") else { continue };
            rotated_fits(&r, down, li, "down")?;
            let bytes = crate::q4h::card_rows(&r);
            self.placed_bytes += bytes.len() as u64;
            down.q4h = Some(self.stream.clone_htod(&bytes).map_err(e("upload rotated rows"))?);
            down.q4h_decode_only = true;
            took += 1;
        }
        self.stream.synchronize().map_err(e("sync"))?;
        Ok(took)
    }

    /// `y = m · x` for `b` columns over m's rotated 4-bit rows, each column alone in f32 (`q4h_matvec`,
    /// decode's arithmetic), x turned inside the kernel.
    fn matvec_q4h(&self, w: &CudaSlice<u8>, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize) -> Result<(), String> {
        let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
        let cfg = LaunchConfig { grid_dim: ((m.rows as u32).div_ceil(8), b as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.cols as u32 * 4 };
        let mut l = self.stream.launch_builder(&self.f.q4h_matvec);
        l.arg(w).arg(x).arg(y).arg(&m.rows).arg(&m.cols).arg(&hs);
        // SAFETY: w holds card_rows' rows*cols/2 bytes then rows*cols/32 f16; x b*cols floats, y b*rows;
        // cols a multiple of HAD and cols*4 bytes within the 48 KiB of shared memory, checked by `rotated`.
        unsafe { l.launch(cfg) }.map_err(e("q4h_matvec")).map(|_| ())
    }

    /// W4A16 for the rotated projections (`--warp-a16`): from now on a prompt chunk of any size
    /// multiplies each matrix with rotated 4-bit rows one f32 column at a time (`q4h_matvec`), as decode
    /// and a chunk under GEMM_MIN do, instead of against 4-bit tokens on int4 tensor cores. Down and the
    /// experts keep their int8 GEMM. The prompt reads each matrix's rows once per token.
    pub fn q4h_a16(&mut self, on: bool) {
        self.q4h_a16 = on;
    }

    /// `rotated`, from a `.warp` sidecar's `proj.q4h` section: every matrix it holds, as packed.
    pub fn rotated_from(&mut self, p: &crate::q4h::ProjQ4H<'_>) -> Result<usize, String> {
        self.rotated(|li, name| p.get(li, name).map(|r| crate::q4h::RotatedQ4 { bytes: r.bytes, rows: r.rows, cols: r.cols }))
    }

    /// `y = m · x` for `b` columns over m's rotated 4-bit rows (`rotated`): x turned and rounded to
    /// int4 into qx (its int8 bytes and scales, which it overwrites), then the int4 GEMM.
    fn matmul_q4h(&self, w: &CudaSlice<u8>, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize, qx: &mut Q8x) -> Result<(), String> {
        let (Some(quant), Some(mma)) = (&self.f.quant_q4h, &self.f.q4_mma) else {
            return Err("GPU: no int4 GEMM on this card".into());
        };
        let cols = m.cols as usize;
        self.q8_scratch(b, cols, qx)?;
        let (hs, bi) = (1.0f32 / (crate::q4h::HAD as f32).sqrt(), b as i32);
        let warps = (b * cols / crate::q4h::HAD) as u32;
        let cfg = LaunchConfig { grid_dim: (warps.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(quant);
        l.arg(x).arg(&mut qx.q).arg(&mut qx.d).arg(&hs).arg(&m.cols).arg(&bi);
        // SAFETY: x holds b*cols floats, cols a multiple of HAD (checked by `rotated`); qx.q at least
        // b*cols bytes (b*cols/2 written) and qx.d b*cols/32 floats, checked by q8_scratch.
        unsafe { l.launch(cfg) }.map_err(e("quant_q4h"))?;
        let cfg = LaunchConfig { grid_dim: mma_grid((m.rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(mma);
        l.arg(w).arg(&qx.q).arg(&qx.d).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
        // SAFETY: w holds card_rows' rows*cols/2 bytes then rows*cols/32 f16; qx as above; y b*rows floats.
        unsafe { l.launch(cfg) }.map_err(e("q4h_mma_gemm")).map(|_| ())
    }

    /// The strict kernels back in `f`, where a card placed for warp (`place_with`) is left without it.
    fn strict_kernels(&mut self) -> Result<(), String> {
        if self.fast_math && self.warp == 0 {
            self.f = load_kernels(self.stream.context(), false)?;
            self.fast_math = false;
        }
        Ok(())
    }

    /// Whether warp's per-row copies are on (`warp`).
    fn fast(&self) -> bool {
        self.layers.first().is_some_and(|l| l.q.fast.is_some())
    }

    /// The warp level whose arithmetic the card runs, 0 when off: the level asked for, walked down past
    /// each level whose gear is absent here (`card_level`). Level 6's, 9's and 10's gears are inside
    /// the int8 attention, which runs past level 3 only where --warp-int8-attn asks for it; level 7's
    /// is REAP's masks (G24, none on a dense model or an unpruned MoE); level 8's are rotated 4-bit
    /// rows on any projection (a sidecar may keep some at int8, `warp-pack --int8`), and level 10's
    /// also a dense layer's down in 4 bits (the 4-bit body).
    pub fn warp_level(&self) -> u8 {
        card_level(self.warp, self.gears())
    }

    /// The gears the card holds for `card_level`.
    fn gears(&self) -> CardGears {
        let masked = self.layers.iter().any(|l| matches!(&l.ffn, DevFfn::Moe { drop: Some(_), .. }));
        let rotated = self.layers.iter().any(|l| {
            let ffn = match &l.ffn {
                DevFfn::Dense { gate, up, .. } => gate.q4h.is_some() || up.q4h.is_some(),
                _ => false,
            };
            ffn || [&l.q, &l.k, &l.v, &l.o].iter().any(|m| m.q4h.is_some())
        });
        let body = self.layers.iter().any(|l| matches!(&l.ffn, DevFfn::Dense { down, .. } if down.q4h.is_some()));
        let moe = self.layers.iter().any(|l| matches!(&l.ffn, DevFfn::Moe { .. }));
        let int8 = self.int8_attn && self.f.attn_q8.is_some();
        let c = &self.cfg;
        let named = int8_prompt_from(sm_count(), c.n_head, c.n_kv, self.warp).is_some();
        let three = named && self.f.attn_q8.is_some();
        let clips = self.clip.iter().flatten().any(|s| s.is_some());
        CardGears { clips, three, moe, int8, rotated, body, masked }
    }

    /// Whether a model with experts decodes as graphs: each run of kernels between two points where
    /// the host must choose (where a MoE layer's experts run) is captured at the first token and
    /// replayed after it. The same kernels in the same order, so the same bits; on by default. Takes
    /// effect at the next `begin`.
    pub fn moe_graph(&mut self, on: bool) {
        self.moe_graph = on;
    }

    /// Whether a prompt of several chunks is read as a wavefront (BS-07): while the CPU runs one
    /// chunk's experts, the card runs the next chunk's earlier layers. The same kernels on the same
    /// rows, so the same bits; on by default.
    pub fn set_wavefront(&mut self, on: bool) {
        self.wavefront = on;
    }

    /// BS-14: whether an f16 cache is packed for decode (`kv_pack`): at `prompt_done` its full tiles
    /// are packed ([`crate::kv_pack`]) and their f16 freed, decode packs each tile it fills, and the
    /// next `prompt_begins` unpacks them, so the prompt's readers see f16. The same bits either way.
    /// Takes effect at the next `begin`. On packs every f16 cache with heads of 128; by default only
    /// one of [`KV_PACK_SEGMENTS`] segments a layer or more, where packing frees more than it costs.
    pub fn set_kv_pack(&mut self, on: bool) {
        self.kv_pack = on.then_some(0);
    }

    /// Positions of an f16 cache in one segment of the card's memory: what packing gives back at a
    /// time.
    pub fn kv_segment_positions(&self) -> Result<usize, String> {
        let row = 2 * self.cfg.n_kv * self.cfg.head_dim;
        Ok(crate::kv_region::KvRegion::granularity(&self.stream)? / row)
    }

    /// The half-layers whose BS-14 slots the cache holds reserved: 0 where it never packs.
    #[cfg(test)]
    pub(crate) fn kv_slots_reserved(&self) -> usize {
        self.state.lock().unwrap().as_ref().map_or(0, |st| st.kv_slots.len())
    }

    /// What packing the cache has done since `begin`.
    pub fn kv_pack_stats(&self) -> KvPackStats {
        let mut guard = self.state.lock().unwrap();
        let Some(st) = guard.as_mut() else { return KvPackStats::default() };
        if let Err(why) = self.sync_packed(st) {
            eprintln!("lemur: the cache's packing counts are not read: {why}");
        }
        st.kv_stats
    }

    /// The tiles decode packed as it filled them (kv_pack_fill moves the card's count) counted on the
    /// host: the host's packed count follows the card's.
    fn sync_packed(&self, st: &mut State) -> Result<(), String> {
        let Some(kept) = st.kept.as_ref() else { return Ok(()) };
        let dev = self.stream.clone_dtoh(&st.packed_dev).map_err(e("read the packed count"))?[0].max(0) as usize;
        let from = st.packed_tiles;
        if dev <= from {
            return Ok(());
        }
        let (nkv, tcap, n) = (self.cfg.n_kv, st.cap.div_ceil(crate::kv_pack::TILE_ROWS), 2 * self.layers.len());
        let flags = self.stream.clone_dtoh(kept).map_err(e("read the keep bytes"))?;
        let stayed: u64 = (0..n).map(|i| flags[(i * tcap + from) * nkv..(i * tcap + dev) * nkv].iter().map(|&k| k as u64).sum::<u64>()).sum();
        st.kv_stats.kept_f16 += stayed;
        st.kv_stats.packed += (n * (dev - from) * nkv) as u64 - stayed;
        st.packed_tiles = dev;
        Ok(())
    }

    /// Tiles `from..tiles` of every half-layer packed into their slots, which are mapped first.
    fn pack_tiles(&self, st: &mut State, from: usize, tiles: usize) -> Result<(), String> {
        use crate::kv_pack::{SLOT_BYTES, TILE_ROWS};
        let (nkv, hd, nl, tcap) = (self.cfg.n_kv, self.cfg.head_dim, self.layers.len(), st.cap.div_ceil(TILE_ROWS));
        let State { kv_slots, slot_views, kept, kc, vc, .. } = st;
        let kept = kept.as_mut().expect("made with the slots");
        let (kvd, tile0) = ((nkv * hd) as i32, from as i32);
        let cfg = LaunchConfig { grid_dim: ((tiles - from) as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        for i in 0..2 * nl {
            let (lo, hi) = (from * nkv * SLOT_BYTES, tiles * nkv * SLOT_BYTES);
            kv_slots[i].map_bytes(lo, hi)?;
            let cache = if i < nl { &kc[i] } else { &vc[i - nl] };
            let mut sv = slot_views[i].slice_mut(lo..hi);
            let mut kv = kept.slice_mut((i * tcap + from) * nkv..(i * tcap + tiles) * nkv);
            let mut b = self.stream.launch_builder(&self.f.kv_pack_tiles);
            b.arg(&mut sv).arg(&mut kv).arg(cache).arg(&kvd).arg(&tile0);
            // SAFETY: the cache holds cap ≥ tiles * 64 positions of kvd halves, heads of 128;
            // the slots from..tiles are mapped above, and the keep bytes hold tcap * nkv a half-layer.
            unsafe { b.launch(cfg) }.map_err(e("kv_pack_tiles"))?;
        }
        Ok(())
    }

    /// BS-14 off for the rest of the run: every slot unmapped and given back, and decode reads the f16
    /// cache, which must be whole (no segment of it freed by a pack). A graph captured with the
    /// slots' kernels goes with them.
    fn drop_slots(&self, st: &mut State) {
        for v in st.slot_views.drain(..) {
            crate::kv_region::KvRegion::forget(v);
        }
        st.kv_slots.clear();
        st.kept = None;
        st.packed_tiles = 0;
        st.slots_live = false;
        st.graph = None;
        st.spans.clear();
    }

    /// Packs the full tiles a prompt has written that have no slot yet, every layer's K and V, and
    /// counts which packed and which stayed f16. The f16 stays mapped: decode reads it.
    fn pack_cache(&self, st: &mut State) -> Result<(), String> {
        use crate::kv_pack::{SLOT_BYTES, TILE_ROWS};
        let (nkv, hd, nl) = (self.cfg.n_kv, self.cfg.head_dim, self.layers.len());
        self.sync_packed(st)?;
        let (from, tiles, tcap) = (st.packed_tiles, st.written / TILE_ROWS, st.cap.div_ceil(TILE_ROWS));
        // Decode reads slots only through attn_partial_hp: not under warp's streamed attention, nor
        // a planar cache (WB04), which keep the f16 whole.
        if st.kv_slots.is_empty() || self.stream_parts(st).is_some() || st.planar.is_some() {
            return Ok(());
        }
        let ge = |what: &str| { let what = what.to_string(); move |err: cudarc::driver::DriverError| format!("GPU: {what}: {err:?}") };
        // Every half-layer's slots are mapped before any f16 under them goes, so packing needs their
        // bytes free beside the whole f16 cache. Where they are not free, or any step of the packing
        // fails, the run keeps its f16 cache and gives the slots back, as a run that never packs.
        let slots = |a: usize, b: usize| (a * nkv * SLOT_BYTES, b * nkv * SLOT_BYTES);
        if tiles > from {
            let (lo, hi) = slots(from, tiles);
            let need: usize = st.kv_slots.iter().map(|r| r.unmapped_bytes(lo, hi)).sum();
            let free = cudarc::driver::result::mem_get_info().map_or(usize::MAX, |(free, _)| free);
            if need > free {
                self.drop_slots(st);
                return Err(format!("its packing needs {} MiB beside it, and the card has {} MiB free", need >> 20, free >> 20));
            }
            if let Err(why) = self.pack_tiles(st, from, tiles) {
                self.drop_slots(st);
                return Err(why);
            }
        }
        let flags = self.stream.clone_dtoh(st.kept.as_ref().expect("made with the slots")).map_err(ge("read the keep bytes"))?;
        let tiles = tiles.max(from);
        // The f16 that goes: a whole segment, every tile of which is below the packed count and
        // packed.
        let tps = st.regions[0].segment_bytes() / (2 * nkv * hd * TILE_ROWS);
        let frees: Vec<(usize, usize)> = (st.regions.iter().enumerate())
            .flat_map(|(i, r)| (0..r.segments()).map(move |s| (i, s)).filter(|&(i, s)| (s + 1) * tps <= tiles && st.regions[i].is_mapped(s)))
            .filter(|&(i, s)| flags[(i * tcap + s * tps) * nkv..(i * tcap + (s + 1) * tps) * nkv].iter().all(|&k| k == 0))
            .collect();
        // Once f16 goes under packed tiles a decode cannot fall back to it, and the bytes freed are
        // lent to the experts: so then the slots of every tile decode fills to the run's end (cap)
        // are mapped now, beside the f16 still whole, and decode never maps one. Where they do not
        // fit, the run packs nothing, a lost saving rather than a decode that cannot go on.
        let to = st.cap / TILE_ROWS;
        if !frees.is_empty() && to > tiles {
            let (lo, hi) = slots(tiles, to);
            let need: usize = st.kv_slots.iter().map(|r| r.unmapped_bytes(lo, hi)).sum();
            let free = cudarc::driver::result::mem_get_info().map_or(usize::MAX, |(free, _)| free);
            let mapped = if need > free {
                Err(format!("its decode's slots to the run's end need {} MiB beside it, and the card has {} MiB free", need >> 20, free >> 20))
            } else {
                st.kv_slots.iter_mut().try_for_each(|r| r.map_bytes(lo, hi))
            };
            if let Err(why) = mapped {
                self.drop_slots(st);
                return Err(why);
            }
        }
        if tiles > st.packed_tiles {
            let from = st.packed_tiles;
            let stayed: u64 = (0..2 * nl).map(|i| flags[(i * tcap + from) * nkv..(i * tcap + tiles) * nkv].iter().map(|&k| k as u64).sum::<u64>()).sum();
            st.kv_stats.kept_f16 += stayed;
            st.kv_stats.packed += (2 * nl * (tiles - from) * nkv) as u64 - stayed;
        }
        // Decode reads the slots from here, then the f16 under them goes.
        self.stream.memcpy_htod(&[tiles as i32], &mut st.packed_dev).map_err(ge("publish the packed count"))?;
        for (i, s) in frees {
            st.regions[i].unmap(s)?;
        }
        st.packed_tiles = tiles;
        st.slots_live = true;
        self.count_bytes(st);
        // What the slots did not take back goes to the experts until the next prompt (ensure_f16).
        self.cache.lock().unwrap().lend(st.kv_stats.freed_bytes.saturating_sub(st.kv_stats.slot_bytes));
        Ok(())
    }

    fn count_bytes(&self, st: &mut State) {
        st.kv_stats.freed_bytes = st.regions.iter().map(|r| (r.segments() * r.segment_bytes() - r.mapped_bytes()) as u64).sum();
        st.kv_stats.slot_bytes = st.kv_slots.iter().map(|r| r.mapped_bytes() as u64).sum();
    }

    /// The f16 cache whole again before anything but decode reads or writes it: each segment
    /// `pack_cache` freed is mapped and its tiles unpacked from their slots, and decode reads f16
    /// until the next `prompt_done`. Slots of tiles below `pos0` stay good (a prompt writes from
    /// `pos0` on), so that one packs only the tiles past them.
    fn ensure_f16(&self, st: &mut State, pos0: usize) -> Result<(), String> {
        use crate::kv_pack::{SLOT_BYTES, TILE_ROWS};
        // A prompt's later chunks (a wavefront's among them) find nothing published since its first,
        // and pass without a sync; a write from position 0 (a loaded cache) always takes the slots back.
        if st.kv_slots.is_empty() || (!st.slots_live && pos0 > 0) {
            return Ok(());
        }
        st.slots_live = false;
        self.sync_packed(st)?;
        // The experts that came in on the freed bytes' loan go first, newest first, so the f16 has
        // its memory back before it is mapped.
        {
            let mut c = self.cache.lock().unwrap();
            if c.lent > 0 {
                for k in c.reclaim_plan() {
                    c.evict(k);
                }
                c.unlend();
                // Their frees are stream-ordered: the pool hands the memory back at a sync.
                self.stream.synchronize().map_err(e("sync after the loan's experts"))?;
            }
        }
        let ge = |what: &str| { let what = what.to_string(); move |err: cudarc::driver::DriverError| format!("GPU: {what}: {err:?}") };
        let (nkv, hd, nl) = (self.cfg.n_kv, self.cfg.head_dim, self.layers.len());
        let tps = st.regions[0].segment_bytes() / (2 * nkv * hd * TILE_ROWS);
        let kvd = (nkv * hd) as i32;
        let State { regions, slot_views, kc, vc, packed_dev, kv_stats, .. } = st;
        for (i, r) in regions.iter_mut().enumerate() {
            for s in 0..r.segments() {
                if r.is_mapped(s) {
                    continue;
                }
                r.map(s)?;
                let cache = if i < nl { &mut kc[i] } else { &mut vc[i - nl] };
                let sv = slot_views[i].slice(s * tps * nkv * SLOT_BYTES..(s + 1) * tps * nkv * SLOT_BYTES);
                let tile0 = (s * tps) as i32;
                let mut b = self.stream.launch_builder(&self.f.kv_unpack_tiles);
                b.arg(cache).arg(&sv).arg(&kvd).arg(&tile0);
                let cfg = LaunchConfig { grid_dim: (tps as u32, nkv as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: the segment is mapped above and holds tps whole tiles of kvd halves, every one
                // packed (else pack_cache kept it mapped); their slots are mapped and written.
                unsafe { b.launch(cfg) }.map_err(ge("kv_unpack_tiles"))?;
                kv_stats.unpacked += (tps * nkv) as u64;
            }
        }
        self.stream.memcpy_htod(&[0i32], packed_dev).map_err(ge("clear the packed count"))?;
        st.packed_tiles = st.packed_tiles.min(pos0 / TILE_ROWS);
        self.count_bytes(st);
        Ok(())
    }

    /// How many host-free spans of the decode step are held as graphs: a MoE layer count plus one
    /// once a token has run with `moe_graph` on, else 0.
    pub fn moe_graph_spans(&self) -> usize {
        self.state.lock().unwrap().as_ref().map_or(0, |st| st.spans.len())
    }

    /// x's `b` tokens of `cols` f32 values rounded once with one scale a token into qx.tq and qx.t,
    /// for the fast prompt's GEMM.
    fn round_tokens(&self, x: &CudaSlice<f32>, b: usize, cols: usize, qx: &mut Q8x) -> Result<(), String> {
        let f = self.f.fast_tokens.as_ref().ok_or("GPU: no fast prompt on this card")?;
        if qx.tq.len() < b * cols || qx.t.len() < b || x.len() < b * cols || cols % 4 != 0 || cols > 4096 {
            return Err(format!("GPU: the fast prompt rounds tokens of at most 4096 values, a multiple of 4, into {} bytes; a {b}-token matmul of {cols}", qx.tq.len()));
        }
        let ci = cols as i32;
        let cfg = LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(x).arg(&mut qx.tq).arg(&mut qx.t).arg(&ci);
        // SAFETY: x holds b*cols floats, cols a multiple of 4 and at most 4096; tq b*cols bytes and t
        // b floats; all checked above.
        unsafe { l.launch(cfg) }.map_err(e("q8_tokens")).map(|_| ())
    }

    /// The rope the card computes from the next token on: YaRN, or none.
    pub fn set_yarn(&mut self, y: Option<crate::qwen3::Yarn>) {
        self.cfg.yarn = y;
    }

    /// The staging ring for experts shaped as `m`'s, made on first use; Err where it could not be
    /// made, which is said once.
    fn stager(&self, m: &crate::qwen3::Moe) -> std::sync::MutexGuard<'_, Option<Result<Stager, String>>> {
        let mut g = self.stage.lock().unwrap();
        if g.is_none() {
            let made = Stager::new(&self.stream, m);
            if let Err(err) = &made {
                eprintln!("lemur: a prompt's experts are copied without overlap: {err}");
            }
            *g = Some(made);
        }
        g
    }

    /// Whether the staging ring has been made (with or without success).
    #[cfg(test)]
    pub(crate) fn staging_ring_made(&self) -> bool {
        self.stage.lock().unwrap().is_some()
    }

    /// Where the routing guess's pinned host memory lies and how many floats it holds, while the
    /// Gpu holds it between prompts.
    #[cfg(test)]
    pub(crate) fn guess_pinned(&self) -> Vec<(usize, usize)> {
        let mut at: Vec<(usize, usize)> = self.guess_host.lock().unwrap().iter().map(|h| (h.as_ptr().expect("pinned guess") as usize, h.len())).collect();
        at.sort_unstable();
        at
    }

    /// Pinned host memory for one chunk's routing guess, holding at least `floats`, lent from the
    /// pool (a larger one pinned in place of one too small, or a new one where the pool is empty)
    /// and given back when the lease drops. The pool's lock is held only to take and to give back,
    /// never while waiting on another lock: a wavefront's chunks each hold a lease across their
    /// layers while taking the expert cache layer by layer.
    fn guess_host(&self, floats: usize) -> Result<GuessLease<'_>, String> {
        let had = self.guess_host.lock().unwrap().pop();
        let h = match had {
            Some(h) if h.len() >= floats => h,
            _ => {
                // SAFETY: each download writes every float of the guess before one is read.
                unsafe { self.stream.context().alloc_pinned::<f32>(floats) }.map_err(e("pin the guess"))?
            }
        };
        Ok(GuessLease { pool: &self.guess_host, h: Some(h) })
    }

    /// Device 0's context, with cudarc's event tracking off. Every opening wraps the one primary
    /// context, and with tracking on a context object's first stream synchronises that whole context
    /// first: illegal while any other thread is capturing a graph there, and it breaks that capture.
    /// Whether there is a card to place layers on: the driver library loads and shows at least one
    /// device. False with no driver, and where `CUDA_VISIBLE_DEVICES` hides every card.
    pub fn card_visible() -> bool {
        // SAFETY: it only tries to load the driver library, and says whether it loaded.
        let driver = unsafe { cudarc::driver::sys::is_culib_present() };
        driver && CudaContext::device_count().is_ok_and(|n| n > 0)
    }

    pub(crate) fn open_card() -> Result<Arc<CudaContext>, cudarc::driver::DriverError> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: no buffer crosses streams through cudarc's events: each opening's work runs on its
        // own stream, and where a Gpu waits across its streams it records and waits explicitly. A
        // capture may not wait on an event recorded outside it either.
        unsafe { ctx.disable_event_tracking() };
        Ok(ctx)
    }

    /// Open device 0 and copy the first `n` layers to VRAM, and the output norm and head when `head`
    /// is asked for or `n` is every layer.
    pub fn place(file: &[u8], net: &Qwen3, n: usize, head: bool) -> Result<Gpu, String> {
        Self::place_with(file, net, n, head, false)
    }

    /// `place`, compiling warp's kernels (`FAST_MATH`) instead of the strict ones where `warp` is
    /// planned, so `warp` need not compile them again: each compile and its first load cost seconds
    /// on a machine with no CUDA cache. `warp` puts the strict kernels back if it does not take.
    pub fn place_with(file: &[u8], net: &Qwen3, n: usize, head: bool, warp: bool) -> Result<Gpu, String> {
        Self::place_at(file, net, n, head, warp)
    }

    fn place_at(file: &[u8], net: &Qwen3, n: usize, head: bool, fast_math: bool) -> Result<Gpu, String> {
        let cfg = net.cfg.clone();
        if cfg.head_dim > 256 || cfg.head_dim % 32 != 0 {
            return Err(format!("GPU: head_dim {} is not supported (a multiple of 32, at most 256)", cfg.head_dim));
        }
        if cfg.n_head % cfg.n_kv != 0 || cfg.n_head / cfg.n_kv > 8 {
            return Err(format!("GPU: {} query heads over {} KV heads is not supported (at most 8 per KV head)", cfg.n_head, cfg.n_kv));
        }
        let ctx = Self::open_card().map_err(e("cannot open device 0"))?;
        // A graph cannot be captured on the legacy default stream.
        let stream = ctx.new_stream().map_err(e("create stream"))?;
        let f = load_kernels(&ctx, fast_math)?;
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
                crate::qwen3::Ffn::Moe(m) => {
                    let fix = match &m.fix {
                        Some((a, b)) => Some((stream.clone_htod(a).map_err(e("copy the LDA"))?, stream.clone_htod(b).map_err(e("copy the LDA"))?)),
                        None => None,
                    };
                    let drop = match &m.dropped {
                        Some(d) => Some(stream.clone_htod(&d.iter().map(|&x| x as i32).collect::<Vec<i32>>()).map_err(e("copy the dropped experts"))?),
                        None => None,
                    };
                    DevFfn::Moe { router: mat(m.router)?, fix, drop }
                }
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
        let used = net.moe_layers().first().map_or(0, |m| m.used);
        let cache = Mutex::new(ExpertCache { uses: vec![0; layers.len() * experts], per_layer: experts, used, ..Default::default() });
        let gpu = Gpu { stored_from: std::sync::atomic::AtomicUsize::new(usize::MAX), stored_cap: std::sync::atomic::AtomicU64::new(u64::MAX), stream, f, cfg, layers, dropped: net.dropped_layer(), head, experts, state: Mutex::new(None), cache, stage: Mutex::new(None), guess_host: Mutex::new(Vec::new()), placed_bytes: placed, warp: 0, moe_graph: true, kv_pack: Some(KV_PACK_SEGMENTS), clip: Vec::new(), q4h_a16: false, fast_math, int8_attn: false, stream_attn: true, wavefront: true };
        // Pin the staging ring while loading: cuMemHostAlloc is slow, and made on the first prompt it
        // would be paid inside that prompt's time to its first token.
        let first_moe = net.layers.iter().take(gpu.layers.len()).find_map(|l| if let crate::qwen3::Ffn::Moe(m) = &l.ffn { Some(m) } else { None });
        if let Some(m) = first_moe {
            drop(gpu.stager(m));
            // The routing guess's host memory too, for chunks up to GUESS_ROWS rows: one for each
            // of a wavefront's two chunks in flight (prefill_chunks).
            let both = (gpu.guess_host(GUESS_ROWS * experts)?, gpu.guess_host(GUESS_ROWS * experts)?);
            drop(both);
        }
        Ok(gpu)
    }

    /// The 4-bit gear of warp level 5 (G05), which CHANGES THE TEXT: from now on every expert of the
    /// card's MoE layers comes from `src` as Q4_0, streamed to the card the first time it is chosen
    /// and kept there, and multiplied by the 4-bit kernels. The budget stays what the run asked
    /// ([`Gpu::cache_experts`]), capped at the records' total, which it is with none asked, so the
    /// experts of a 30B (16.3 GB) fit one 24 GB card; once it is full the copies stop and the misses
    /// after run as before. Ok(bytes of 4-bit experts), or Err
    /// before anything changes when `src` lacks an expert or holds one of the wrong size.
    pub fn experts_q4(&self, net: &Qwen3, src: Arc<dyn Q4Source>) -> Result<u64, String> {
        let mut total = 0u64;
        for (li, l) in self.layers.iter().enumerate() {
            let (DevFfn::Moe { .. }, crate::qwen3::Ffn::Moe(m)) = (&l.ffn, &net.layers[li].ffn) else { continue };
            for ex in 0..m.experts {
                let (rec, ranges) = src.expert_q4(li, ex).ok_or_else(|| format!("the 4-bit experts have no record of expert {ex} of layer {li}"))?;
                for (shape, r) in m.expert(ex).iter().zip(&ranges) {
                    let want = shape.rows * shape.cols / 32 * 18;
                    if shape.cols % 32 != 0 || r.len() != want || r.end > rec.len() {
                        return Err(format!("the 4-bit record of expert {ex} of layer {li} holds a matrix of {} bytes at {r:?} in {}; {} x {} needs {want}", r.len(), rec.len(), shape.rows, shape.cols));
                    }
                }
                total += ranges.iter().map(|r| r.len() as u64).sum::<u64>();
            }
        }
        let mut cache = self.cache.lock().unwrap();
        if !cache.mats.is_empty() {
            return Err("the 4-bit gear must be set before any expert is on the card".into());
        }
        cache.q4 = Some(src);
        cache.take_q4_total(total);
        Ok(total)
    }

    /// G23 at warp level 10: from now on each expert the card copies in takes its gate's and up's
    /// rotated 4-bit rows from `src`, and gate and up multiply as those rows: decode and a chunk
    /// below GEMM_MIN one f32 token at a time (W4A16), a chunk from GEMM_MIN on int4 tensor cores.
    /// With the 4-bit gear (G05, `experts_q4`; levels stack) the rows REPLACE gate's and up's Q4_0,
    /// so an expert is its rotated gate and up and G05's down, the bytes G05 alone held; without it
    /// they sit beside the Q8_0. Down multiplies as before. Needs warp on and set before any expert
    /// is on the card. How many matrices `src` gives.
    pub fn experts_q4h(&self, net: &Qwen3, src: Arc<dyn Q4hSource>) -> Result<usize, String> {
        if self.warp == 0 {
            return Err("the rotated 4-bit experts need warp on".into());
        }
        let mut took = 0;
        for (li, l) in self.layers.iter().enumerate() {
            let (DevFfn::Moe { .. }, crate::qwen3::Ffn::Moe(m)) = (&l.ffn, &net.layers[li].ffn) else { continue };
            for ex in 0..m.experts {
                for (j, shape) in m.expert(ex)[..2].iter().enumerate() {
                    let r = src.expert_q4h(li, ex, j).ok_or_else(|| format!("the rotated experts have no matrix {j} of expert {ex} of layer {li}"))?;
                    // The kernel holds a turned token in 48 KiB of shared memory: 12,288 columns.
                    if (r.rows, r.cols) != (shape.rows, shape.cols) || r.cols % crate::q4h::HAD != 0 || r.cols * 4 > 48 * 1024 || r.bytes.len() != crate::q4::matrix_bytes(r.rows, r.cols) {
                        return Err(format!("the rotated matrix {j} of expert {ex} of layer {li} is {} x {} in {} bytes; the expert's is {} x {}", r.rows, r.cols, r.bytes.len(), shape.rows, shape.cols));
                    }
                    took += 1;
                }
            }
        }
        let mut cache = self.cache.lock().unwrap();
        if !cache.mats.is_empty() {
            return Err("the rotated 4-bit experts must be set before any expert is on the card".into());
        }
        cache.q4h = Some(src);
        Ok(took)
    }

    /// Give MoE experts up to `bytes` of VRAM, filled as tokens choose them. `prior`, the use counts
    /// earlier runs left, is carried to be saved with this run's and steers nothing.
    pub fn cache_experts(&self, bytes: u64, prior: Option<Vec<u32>>) -> Result<(), String> {
        let mut cache = self.cache.lock().unwrap();
        cache.ask(bytes);
        let Some(prior) = prior else { return Ok(()) };
        if prior.len() != cache.uses.len() {
            return Err(format!("the expert use counts hold {} experts; this placement has {}", prior.len(), cache.uses.len()));
        }
        cache.carry(prior);
        Ok(())
    }

    /// Lay every expert of the card's MoE layers out in a pinned arena, split as the card reads
    /// them, so a prompt's copies are DMA alone ([`Arena`]). Ok(bytes pinned); Ok(0), said on
    /// stderr, where the host has not the RAM to spare or will not lock it, and copies then repack
    /// through the staging ring as before.
    pub fn pin_experts(&self, file: &[u8], net: &Qwen3) -> Result<u64, String> {
        let stacks: Vec<(Mat, usize)> = (net.layers.iter().take(self.layers.len()))
            .filter_map(|l| if let crate::qwen3::Ffn::Moe(m) = &l.ffn { Some([(m.gate, m.experts), (m.up, m.experts), (m.down, m.experts)]) } else { None })
            .flatten()
            .collect();
        let want: u64 = stacks.iter().map(|(s, _)| s.bytes() as u64).sum();
        if want == 0 {
            return Ok(0);
        }
        if let Some(free) = mem_available() {
            if free < want + ARENA_HEADROOM {
                eprintln!(
                    "lemur: experts are repacked as they are copied: pinning them split would take {} MiB of the {} MiB of RAM free, leaving under {} MiB",
                    want >> 20,
                    free >> 20,
                    ARENA_HEADROOM >> 20
                );
                return Ok(0);
            }
        }
        let t = std::time::Instant::now();
        let arena = match Arena::build(self.stream.context(), file, &stacks) {
            Ok(Some(a)) => a,
            Ok(None) => return Ok(0),
            Err(err) => {
                eprintln!("lemur: experts are repacked as they are copied: {err}");
                return Ok(0);
            }
        };
        eprintln!("lemur: experts pinned in RAM, split for the card — {} MiB in {:.2} s", want >> 20, t.elapsed().as_secs_f64());
        self.cache.lock().unwrap().arena = Some(Arc::new(arena));
        Ok(want)
    }

    /// How many times each expert of each placed layer has been chosen, earlier runs included:
    /// `experts_per_layer` counts per layer.
    pub fn expert_uses(&self) -> (usize, Vec<u32>) {
        (self.experts, self.cache.lock().unwrap().counts_to_save())
    }

    /// A prompt of `prompt_tokens` tokens is about to be read in chunks: its length bounds the share
    /// of it an expert the CPU runs may be chosen by ([`CPU_EXPERT_SHARE`]).
    pub fn prompt_begins(&self, prompt_tokens: usize) {
        let unlent = self.kv_unlent();
        let mut c = self.cache.lock().unwrap();
        c.warm_stop();
        c.prompt_rows = Some(prompt_tokens);
        c.room_due = true;
        // O-41: a prompt reads under the budget fitted; decode's loan goes back, coldest first.
        if let Some(u) = unlent {
            c.kv_open = false;
            if c.kv_give_back(u) > 0 {
                let _ = self.stream.synchronize();
            }
        }
    }

    /// O-41: the expert budget was fitted beside the f16 KV of `fitted` positions, so the KV is
    /// mapped as it is written, and while decode runs, what of those positions' KV it has not mapped
    /// is lent to the experts. None lends nothing. Before `begin`.
    pub fn lend_kv_room(&self, fitted: Option<usize>) {
        let per_position = 2 * self.layers.len() * self.cfg.n_kv * self.cfg.head_dim * 2;
        let mut c = self.cache.lock().unwrap();
        c.kv_lends = fitted.is_some();
        c.kv_fit = fitted.map_or(0, |n| (n * per_position) as u64);
        c.kv_unmapped = 0;
        c.kv_open = false;
        c.limit();
    }

    /// O-41: the KV bytes of the fitted context a lazily mapped cache has not mapped; None when the
    /// cache is not lazily mapped.
    pub(crate) fn kv_unlent(&self) -> Option<u64> {
        let guard = self.state.lock().unwrap();
        let st = guard.as_ref().filter(|st| st.lazy)?;
        let mapped: usize = st.regions.iter().map(|r| r.mapped_bytes()).sum();
        Some(self.cache.lock().unwrap().kv_fit.saturating_sub(mapped as u64))
    }

    /// The warm fill's copier stops, its copies in flight landed: before the model's mapping goes,
    /// since the copier reads it.
    pub fn warm_stop(&self) {
        self.cache.lock().unwrap().warm_stop();
    }

    /// A prompt of `prompt_tokens` tokens has been read and decode begins: from here the prompt's
    /// expert counts weigh no more than PROMPT_WEIGHT_TOKENS tokens' worth, so its routing cannot
    /// freeze the cache against decode. `planar_next`: `make_planar` rewrites the cache straight after
    /// (`planar_takes`), so BS-14 packs nothing for a decode that never reads it.
    pub fn prompt_done(&self, prompt_tokens: usize, planar_next: bool) {
        let mut c = self.cache.lock().unwrap();
        c.prompt_rows = None;
        c.wave_arena = 0;
        c.rebase(prompt_tokens);
        // The prompt's staging ring is the prompt's alone: a ring kept alive under decode (copy
        // stream, pinned slots, spare experts) slows decode's own copies through `Staging`. Its
        // count joins the cache's before it goes, so the totals and the decode share stay whole;
        // its drop waits for its copy stream. The next prompt makes another.
        if let Some(Ok(st)) = self.stage.lock().unwrap().take() {
            c.stats.mats_copied += st.ring.mats_copied;
        }
        c.at_decode = Some(c.stats);
        c.warm_due = warm_per_token() > 0;
        drop(c);
        // O-41: decode borrows the fitted context's KV not mapped yet.
        if let Some(u) = self.kv_unlent() {
            let mut c = self.cache.lock().unwrap();
            c.kv_open = true;
            c.kv_give_back(u);
        }
        // BS-14: the prompt's full tiles packed for decode. A failure leaves the cache f16, correct.
        if self.kv_pack.is_some() && !planar_next {
            if let Some(st) = self.state.lock().unwrap().as_mut() {
                if let Err(why) = self.pack_cache(st) {
                    eprintln!("lemur: the cache stays f16 for decode: {why}");
                }
            }
        }
    }

    /// Start copying expert `ex` of layer `li` to the card before the prompt reaches its layer, if
    /// the cache admits it (see `ExpertCache::prefetch`); nothing where the prompt's experts cannot be
    /// staged. Inside the prompt's MoE loop, where the cache and stager are held, call
    /// `cache.prefetch(st, ..)` instead.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn prefetch(&self, file: &[u8], li: usize, ex: usize, m: &crate::qwen3::Moe) -> Result<(), String> {
        let mut cache = self.cache.lock().unwrap();
        let mut stage_held = self.stager(m);
        match stage_held.as_mut().and_then(|r| r.as_mut().ok()) {
            Some(st) => cache.prefetch(st, &self.stream, file, li, ex, m),
            None => Ok(()),
        }
    }

    /// What the expert cache did with this run's choices so far.
    pub fn expert_stats(&self) -> ExpertStats {
        let c = self.cache.lock().unwrap();
        let (from_arena, arena_bytes) = c.arena.as_ref().map_or((0, 0), |a| (a.served.load(std::sync::atomic::Ordering::Relaxed), a.bytes as u64));
        let ring = match self.stage.lock().unwrap().as_ref() {
            Some(Ok(st)) => st.ring.mats_copied,
            _ => 0,
        };
        let warm = c.warm_copied + c.warm_worker.as_ref().map_or(0, |w| w.copied_settled());
        let mats_copied = c.stats.mats_copied + ring + warm;
        ExpertStats { held: c.mats.len() as u64, held_bytes: c.held, margin: c.margin(), from_arena, arena_bytes, mats_copied, q4: c.q4.is_some(), ..c.stats }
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

    /// Layer `li`'s K and V for positions `0..n` as the card holds them (position-major, each value
    /// one f16 or an f32 in two words, low word first): their little-endian bytes, `kv_file`'s layout.
    pub fn kv_layer_bytes(&self, li: usize, n: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let guard = self.state.lock().unwrap();
        let st = guard.as_ref().ok_or("GPU: cache read before begin")?;
        let words = n * self.cfg.n_kv * self.cfg.head_dim * if st.kv16 { 1 } else { 2 };
        let (nkv, kvd, nl) = (self.cfg.n_kv, self.cfg.n_kv * self.cfg.head_dim, self.layers.len());
        // BS-14: a segment decode freed is read from its tiles' slots, unpacked here, so a save
        // taken while decode reads the cache packed is the f16 it was packed from.
        let get = |half: usize, s: &CudaSlice<u16>| -> Result<Vec<u8>, String> {
            use crate::kv_pack::{from_slot, unpack_tile, SLOT_BYTES, TILE_ROWS};
            let mut w = vec![0u16; words];
            match st.regions.get(half * nl + li) {
                Some(r) => {
                    let sp = r.segment_bytes() / (2 * kvd);
                    for seg in 0..r.segments() {
                        let (p0, p1) = (seg * sp, ((seg + 1) * sp).min(n));
                        if p0 >= p1 {
                            break;
                        }
                        if r.is_mapped(seg) {
                            self.stream.memcpy_dtoh(&s.slice(p0 * kvd..p1 * kvd), &mut w[p0 * kvd..p1 * kvd]).map_err(e("download the cache"))?;
                            continue;
                        }
                        for t in p0 / TILE_ROWS..p1.div_ceil(TILE_ROWS) {
                            for h in 0..nkv {
                                let mut slot = vec![0u8; SLOT_BYTES];
                                let at = (t * nkv + h) * SLOT_BYTES;
                                self.stream.memcpy_dtoh(&st.slot_views[half * nl + li].slice(at..at + SLOT_BYTES), &mut slot).map_err(e("download a slot"))?;
                                self.stream.synchronize().map_err(e("sync"))?;
                                let tile = unpack_tile(&from_slot(&slot).ok_or("GPU: a freed segment holds a tile with no packed slot")?);
                                for (row, vals) in tile.chunks_exact(128).enumerate().filter(|(row, _)| t * TILE_ROWS + row < n) {
                                    w[(t * TILE_ROWS + row) * kvd + h * 128..][..128].copy_from_slice(vals);
                                }
                            }
                        }
                    }
                }
                None => self.stream.memcpy_dtoh(&s.slice(0..words), &mut w).map_err(e("download the cache"))?,
            }
            self.stream.synchronize().map_err(e("sync"))?;
            Ok(w.iter().flat_map(|x| x.to_le_bytes()).collect())
        };
        Ok((get(0, &st.kc[li])?, get(1, &st.vc[li])?))
    }

    /// Write layer `li`'s K and V for positions `0..n` from `kv_layer_bytes`' layout.
    pub fn set_kv_layer_bytes(&self, li: usize, n: usize, kb: &[u8], vb: &[u8]) -> Result<(), String> {
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: cache written before begin")?;
        let words = n * self.cfg.n_kv * self.cfg.head_dim * if st.kv16 { 1 } else { 2 };
        if kb.len() != 2 * words || vb.len() != 2 * words {
            return Err(format!("layer {li}: {} and {} bytes of cache, {n} positions are {}", kb.len(), vb.len(), 2 * words));
        }
        let to_words = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
        // BS-14: the rows written must be mapped, and no slot below them is good any longer.
        self.ensure_f16(st, 0)?;
        let State { kc, vc, .. } = st;
        self.stream.memcpy_htod(&to_words(kb), &mut kc[li].slice_mut(0..words)).map_err(e("upload the cache"))?;
        self.stream.memcpy_htod(&to_words(vb), &mut vc[li].slice_mut(0..words)).map_err(e("upload the cache"))?;
        self.stream.synchronize().map_err(e("sync"))
    }

    /// The logits the last step's argmax read, when the head is on the card; None when it is not,
    /// and the head runs on the CPU.
    pub fn logits(&self) -> Result<Option<Vec<f32>>, String> {
        if self.head.is_none() {
            return Ok(None);
        }
        let guard = self.state.lock().unwrap();
        let st = guard.as_ref().ok_or("GPU: logits before begin")?;
        let mut v = vec![0.0f32; st.logits.len()];
        self.stream.memcpy_dtoh(&st.logits, &mut v).map_err(e("download logits"))?;
        self.stream.synchronize().map_err(e("sync"))?;
        v.truncate(self.cfg.vocab);
        Ok(Some(v))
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

    /// Fresh activations and a zeroed f32 KV cache for a sequence of up to `cap` positions.
    pub fn begin(&self, cap: usize) -> Result<(), String> {
        self.begin_kv(cap, false)
    }

    /// `begin`, the KV cache f16 when `kv16`: half the bytes a token of context reads, and output
    /// that may differ from the f32 cache's.
    /// The f16 cache's decode-attention kernel for this model's heads: attn_partial_h where it fits
    /// (partial_h_fits), else attn_partial_ht. Both are launched in blocks of 256.
    fn partial_h(&self) -> &CudaFunction {
        if partial_h_fits(self.cfg.head_dim, self.cfg.n_head, self.cfg.n_kv) { &self.f.attn_partial_h } else { &self.f.attn_partial_ht }
    }

    pub fn begin_kv(&self, cap: usize, kv16: bool) -> Result<(), String> {
        let c = &self.cfg;
        let kvd = c.n_kv * c.head_dim;
        let z = |n: usize| self.stream.alloc_zeros::<f32>(n.max(1)).map_err(e("alloc activations"));
        let words = kvd * if kv16 { 1 } else { 2 };
        let zw = |n: usize| self.stream.alloc_zeros::<u16>(n.max(1)).map_err(e("alloc KV cache"));
        let used = self.cache.lock().unwrap().used;
        // BS-14: an f16 cache to be packed for decode is a range a layer, mapped a segment at a time.
        let pays = match self.kv_pack {
            Some(segments) if kv16 => 2 * cap * words >= segments * crate::kv_region::KvRegion::granularity(&self.stream)?,
            _ => false,
        };
        let lazy = kv16 && !pays && self.experts > 0 && self.cache.lock().unwrap().kv_lends;
        let regions: Vec<crate::kv_region::KvRegion> = if pays {
            (0..2 * self.layers.len()).map(|_| crate::kv_region::KvRegion::new(&self.stream, cap * words)).collect::<Result<_, _>>()?
        } else if lazy {
            (0..2 * self.layers.len()).map(|_| crate::kv_region::KvRegion::reserve(&self.stream, 2 * cap * words)).collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        if lazy {
            let mut c = self.cache.lock().unwrap();
            c.kv_open = false;
            let fit = c.kv_fit;
            if c.kv_give_back(fit) > 0 {
                self.stream.synchronize().map_err(e("sync after the KV's experts"))?;
            }
        }
        // Its slots are reserved now, nothing mapped, so decode reads through them (attn_partial_hp)
        // from its first step, the graphs it captures included. Heads of 128 only. None where decode
        // attends in splits (`splits`): warp's, and the 30B's STRICT on the tensor cores, never pack.
        let (tcap, slot_bytes) = (cap.div_ceil(crate::kv_pack::TILE_ROWS), cap.div_ceil(crate::kv_pack::TILE_ROWS) * self.cfg.n_kv * crate::kv_pack::SLOT_BYTES);
        let kv_slots: Vec<crate::kv_region::KvRegion> = if pays && self.cfg.head_dim == 128 && self.splits(cap, kv16).is_none() {
            (0..2 * self.layers.len()).map(|_| crate::kv_region::KvRegion::reserve(&self.stream, slot_bytes)).collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let slot_views: Vec<CudaSlice<u8>> = kv_slots.iter().map(|r| r.view::<u8>(slot_bytes)).collect();
        let kept = if kv_slots.is_empty() { None } else { Some(self.stream.alloc_zeros::<u8>(2 * self.layers.len() * tcap * self.cfg.n_kv).map_err(e("alloc the cache's keep bytes"))?) };
        let views = |half: usize| -> Result<Vec<CudaSlice<u16>>, String> {
            if regions.is_empty() {
                (0..self.layers.len()).map(|_| zw(cap * words)).collect()
            } else {
                Ok(regions[half * self.layers.len()..(half + 1) * self.layers.len()].iter().map(|r| r.view(cap * words)).collect())
            }
        };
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
            ey: z(if self.experts > 0 { c.d_model.max(MOE_MAX * c.d_ff) } else { c.d_model })?,
            slots: z(if self.experts > 0 { used.max(1) * c.d_model } else { 1 })?,
            slot_w: z(used.max(1))?,
            route_ids: self.stream.alloc_zeros::<i32>(used.max(1)).map_err(e("alloc activations"))?,
            tables: (0..self.layers.len())
                .map(|li| {
                    let n = if matches!(self.layers[li].ffn, DevFfn::Moe { .. }) { 3 * self.experts } else { 1 };
                    self.stream.alloc_zeros::<u64>(n.max(1)).map_err(e("alloc expert tables"))
                })
                .collect::<Result<_, _>>()?,
            tables_written: false,
            // cg takes gate and up in one upload; cu takes every CPU expert's output in one (decode_cpu_experts).
            cg: z(if self.experts > 0 { 2 * used.max(1) * c.d_ff } else { 1 })?,
            cu: z(if self.experts > 0 { used.max(1) * c.d_ff.max(c.d_model) } else { 1 })?,
            side: if self.experts > 0 { Some(self.stream.fork().map_err(e("fork the CPU experts' stream"))?) } else { None },
            part: z(decode_part_floats(c, cap))?,
            kc: views(0)?,
            vc: views(1)?,
            kv16,
            carry_sums: Vec::new(),
            carry_maxes: Vec::new(),
            carry_top: None,
            prompt_end: None,
            pos: self.stream.alloc_zeros::<i32>(1).map_err(e("alloc activations"))?,
            next: self.stream.alloc_zeros::<i32>(1).map_err(e("alloc activations"))?,
            am_v: z(AM_BLOCKS as usize)?,
            am_i: self.stream.alloc_zeros::<i32>(AM_BLOCKS as usize).map_err(e("alloc activations"))?,
            graph: None,
            spans: Vec::new(),
            planar: None,
            stored: None,
            stored_refused: None,
            cap,
            regions,
            lazy,
            written: 0,
            kv_slots,
            slot_views,
            kept,
            packed_tiles: 0,
            packed_dev: self.stream.alloc_zeros::<i32>(1).map_err(e("alloc the packed count"))?,
            slots_live: false,
            kv_stats: KvPackStats::default(),
        };
        *self.state.lock().unwrap() = Some(st);
        Ok(())
    }

    fn matvec(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>) -> Result<(), String> {
        if let Some(w) = &m.q4h {
            return self.matvec_q4h(w, m, x, y, 1);
        }
        let wpb = 4u32;
        let cfg = LaunchConfig { grid_dim: ((m.rows as u32).div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let f = match (m.f32, m.q4) {
            (true, _) => &self.f.f32_matvec,
            (false, true) => &self.f.q4.matvec,
            (false, false) => &self.f.matvec,
        };
        let mut l = self.stream.launch_builder(f);
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols);
        // SAFETY: w holds rows*cols floats, or rows*cols/32 Q8_0 (or Q4_0, with q4) blocks; x has cols
        // floats; y has rows.
        unsafe { l.launch(cfg) }.map_err(e("matvec")).map(|_| ())
    }

    /// Two or three matrices of the same input `x` in one launch, when all are Q8_0 of one width;
    /// otherwise one launch each. Every row is computed as `matvec` computes it.
    fn matvec_group(&self, x: &CudaSlice<f32>, mats: &mut [(&DevMat, &mut CudaSlice<f32>)]) -> Result<(), String> {
        let cols = mats[0].0.cols;
        if mats.len() > 3 || mats.iter().any(|(m, _)| m.f32 || m.cols != cols || m.q4h.is_some()) {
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

    /// Whether a chunk of `b` rows multiplies on the exact int8 path, so its matrix inputs are rounded
    /// per 32 by the kernel before them. The fast prompt rounds per token in the matmul instead. Never
    /// on a model with experts, whose router and expert gather read the norm's f32 output.
    fn rounds(&self, b: usize) -> bool {
        b >= GEMM_MIN && self.int8_prompt() && !self.fast() && self.experts == 0
    }

    /// `add_rmsnorm_rows` over a chunk of `rows`, which on the int8 path also rounds h into qx in the
    /// same pass: whether qx now holds h rounded, so the matmuls after it need not round it again.
    /// When it does, h is left unwritten: rounding happens only on a dense model (`int8_prompt`), whose
    /// matmuls after a norm read qx, and the head's norm is `add_rmsnorm_rows`.
    #[allow(clippy::too_many_arguments)]
    fn add_rmsnorm_rounding(&self, x: &mut CudaSlice<f32>, h: &mut CudaSlice<f32>, w: &CudaSlice<f32>, n: i32, rows: u32, qx: &mut Q8x, clip: Option<f32>) -> Result<bool, String> {
        let len = rows as usize * n as usize;
        // G23's rotated rows turn h before rounding it, so they read the f32 norm, which both rounding
        // paths below leave unwritten: any of a norm's matrices (q, k, v, gate, up) in any layer.
        let rotated = self.layers.iter().any(|l| {
            let dense = match &l.ffn {
                DevFfn::Dense { gate, up, .. } => gate.q4h.is_some() || up.q4h.is_some(),
                _ => false,
            };
            dense || [&l.q, &l.k, &l.v].iter().any(|m| m.q4h.is_some())
        });
        // G19: the fast prompt's tokens at the static scale, in this pass; h is left unwritten.
        if let (Some(s), false, true) = (clip, rotated, rows as usize >= GEMM_MIN && self.fast() && qx.tq.len() >= len && qx.t.len() >= rows as usize) {
            let cfg = LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
            let mut l = self.stream.launch_builder(&self.f.add_rmsnorm_tokens);
            l.arg(x).arg(&*h).arg(w).arg(&n).arg(&self.cfg.eps).arg(&s).arg(&mut qx.tq).arg(&mut qx.t);
            // SAFETY: x and h each hold rows*n floats, w n; tq at least rows*n bytes and t rows
            // floats, checked above.
            return unsafe { l.launch(cfg) }.map_err(e("add_rmsnorm_tokens")).map(|_| true);
        }
        if rotated || !self.rounds(rows as usize) || qx.q.len() < len || qx.d.len() < len / 32 {
            return self.add_rmsnorm_rows(x, h, w, n, rows).map(|_| false);
        }
        // Up to 1024 values a row, a quarter of the threads gives the same bits, and four rows share an SM.
        let (f, threads) = if n <= 1024 { (&self.f.add_rmsnorm_q8w, 256) } else { (&self.f.add_rmsnorm_q8, 1024) };
        let cfg = LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(x).arg(h).arg(w).arg(&n).arg(&self.cfg.eps).arg(&mut qx.q).arg(&mut qx.d);
        // SAFETY: x and h each hold rows*n floats, w n, n a multiple of 32; qx holds rows*n bytes and
        // rows*n/32 scales, checked above.
        unsafe { l.launch(cfg) }.map_err(e("add_rmsnorm_q8")).map(|_| true)
    }

    /// `g = silu(g) * u` over `b` rows of `dff`, which on the int8 path also rounds g into qx: whether
    /// qx now holds g rounded. When it does, g is left unwritten, since the down matmul reads qx. When
    /// `down` has the fast prompt's copy, g is rounded per token into qx.tq and qx.t instead.
    fn swiglu_rounding(&self, g: &mut CudaSlice<f32>, u: &CudaSlice<f32>, b: usize, dff: i32, qx: &mut Q8x, down: &DevMat) -> Result<bool, String> {
        let n = b as i32 * dff;
        if let (Some(f), true) = (&self.f.fast_swiglu, b >= GEMM_MIN && self.int8_prompt() && self.f.fast.is_some() && down.fast.is_some()) {
            let cols = dff as usize;
            if qx.tq.len() < b * cols || qx.t.len() < b || g.len() < b * cols || u.len() < b * cols || cols % 4 != 0 || cols > 4096 {
                return Err(format!("GPU: the fast swiglu rounds tokens of at most 4096 values, a multiple of 4, into {} bytes; {b} tokens of {cols}", qx.tq.len()));
            }
            let cfg = LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut l = self.stream.launch_builder(f);
            l.arg(&*g).arg(u).arg(&mut qx.tq).arg(&mut qx.t).arg(&dff);
            // SAFETY: g and u each hold b*cols floats, cols a multiple of 4 and at most 4096; tq b*cols
            // bytes and t b floats; all checked above.
            return unsafe { l.launch(cfg) }.map_err(e("swiglu_tokens")).map(|_| true);
        }
        if !self.rounds(b) || qx.q.len() < n as usize || qx.d.len() < n as usize / 32 {
            return self.elementwise(&self.f.swiglu, g, u, n).map(|_| false);
        }
        let cfg = LaunchConfig { grid_dim: ((n as u32 / 4).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.swiglu_q8);
        l.arg(g).arg(u).arg(&n).arg(&mut qx.q).arg(&mut qx.d);
        // SAFETY: g and u each hold n floats, n a multiple of 32; qx holds n bytes and n/32 scales,
        // checked above.
        unsafe { l.launch(cfg) }.map_err(e("swiglu_q8")).map(|_| true)
    }

    /// `y = m · x` for `b` columns of x, row after row in x and in y. Q8_0 only. From GEMM_MIN
    /// columns on, in tiles of 64 by 64.
    fn matmul(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize, qx: &mut Q8x) -> Result<(), String> {
        self.matmul_q(m, x, y, b, qx, true)
    }

    /// `g = silu(gate · x) * (up · x)` for `b` columns in one launch, on the exact int8 path (from
    /// GEMM_MIN columns, a dense model, no warp): x rounded into qx first unless `round` is false (qx
    /// holds it). Rounding g for the down matmul then gives swiglu_q8's bytes. Whether it ran: false
    /// leaves g untouched, for the launches it replaces.
    #[allow(clippy::too_many_arguments)]
    fn gate_up_swiglu(&self, gate: &DevMat, up: &DevMat, x: &CudaSlice<f32>, g: &mut CudaSlice<f32>, b: usize, qx: &mut Q8x, round: bool) -> Result<bool, String> {
        let (Some(k), true) = (&self.f.gate_up, self.rounds(b) && !gate.f32 && !up.f32 && gate.q4h.is_none() && up.q4h.is_none() && gate.rows == up.rows && gate.cols == up.cols) else {
            return Ok(false);
        };
        let cols = gate.cols as usize;
        self.q8_scratch(b, cols, qx)?;
        if g.len() < b * gate.rows as usize {
            return Err(format!("GPU: swiglu out holds {} floats, {b} rows of {} need more", g.len(), gate.rows));
        }
        if round {
            self.round_q8(x, b, cols, qx)?;
        }
        let bi = b as i32;
        let cfg = LaunchConfig { grid_dim: mma_grid((gate.rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(k);
        l.arg(&gate.w).arg(&up.w).arg(g).arg(&gate.rows).arg(&qx.q).arg(&qx.d).arg(&gate.cols).arg(&bi);
        // SAFETY: gate and up hold rows*cols/32 Q8_0 blocks each; qx b*cols int8 and b*cols/32 scales,
        // checked by q8_scratch; g b*rows floats, checked above.
        unsafe { l.launch(cfg) }.map_err(e("q8_mma_gate_up")).map(|_| true)
    }

    /// Whether `matmul_q` of m from GEMM_MIN columns takes the plain int8 GEMM, which reads x's bytes
    /// and scales in qx and never x itself: so a kernel that wrote only those may hand them on.
    fn reads_only_q8(&self, m: &DevMat) -> bool {
        let mma = if m.q4 { self.f.q4.mma.is_some() } else { self.f.mma.is_some() };
        mma && self.int8_prompt() && !m.f32 && m.fast.is_none() && m.q4h.is_none()
    }

    /// `gate_up_swiglu` with g rounded for down in the same launch: qg gets the bytes and scales
    /// quant_q8 would make of g, and g itself is never written. Only where down then reads nothing
    /// but qg — `matmul_q`'s plain int8 GEMM — so down follows with qg and `round` false. Whether it
    /// ran: false writes nothing, for the launches it replaces.
    #[allow(clippy::too_many_arguments)]
    fn gate_up_rounded(&self, gate: &DevMat, up: &DevMat, down: &DevMat, x: &CudaSlice<f32>, b: usize, qx: &mut Q8x, qg: &mut Q8x, round: bool) -> Result<bool, String> {
        let down_plain = self.reads_only_q8(down) && down.cols == gate.rows;
        let (Some(k), true) = (&self.f.gate_up_q8, down_plain && gate.rows % 32 == 0 && self.rounds(b) && !gate.f32 && !up.f32 && gate.q4h.is_none() && up.q4h.is_none() && gate.rows == up.rows && gate.cols == up.cols) else {
            return Ok(false);
        };
        let cols = gate.cols as usize;
        self.q8_scratch(b, cols, qx)?;
        self.q8_scratch(b, gate.rows as usize, qg)?;
        if round {
            self.round_q8(x, b, cols, qx)?;
        }
        let bi = b as i32;
        let cfg = LaunchConfig { grid_dim: mma_grid((gate.rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(k);
        l.arg(&gate.w).arg(&up.w).arg(&mut qg.q).arg(&mut qg.d).arg(&gate.rows).arg(&qx.q).arg(&qx.d).arg(&gate.cols).arg(&bi);
        // SAFETY: gate and up hold rows*cols/32 Q8_0 blocks each, rows a multiple of 32; qx b*cols
        // int8 and b*cols/32 scales, and qg b*rows and b*rows/32, both checked by q8_scratch.
        unsafe { l.launch(cfg) }.map_err(e("q8_mma_gate_up_q8")).map(|_| true)
    }

    /// `matmul` of an expert's matrix as a dense one multiplies: under warp, from GEMM_MIN columns on,
    /// `q8_rows` copies its Q8_0 blocks into `rows_buf` as int8 rows and a scale a row (grown to fit,
    /// one buffer for every matrix a layer multiplies in turn) and the fast GEMM reads that, x rounded
    /// with a scale a token. Otherwise `matmul`.
    fn matmul_expert(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize, qx: &mut Q8x, rows_buf: &mut Option<CudaSlice<u8>>) -> Result<(), String> {
        // Level 10: a matrix with rotated rows on the card multiplies those (the int4 GEMM from
        // GEMM_MIN columns, decode's matvec below), as a dense one does; its .w is never read.
        if m.q4h.is_some() {
            return self.matmul(m, x, y, b, qx);
        }
        // A 4-bit expert (G05) is widened to its int8 rows by q4_rows, q8_rows' twin.
        let rows_kernel = if m.q4 { &self.f.q4.rows } else { &self.f.fast_rows };
        let (Some(rows_k), Some(f), true) = (rows_kernel, &self.f.fast, b >= GEMM_MIN && self.fast() && !m.f32) else {
            return self.matmul(m, x, y, b, qx);
        };
        let (rows, cols) = (m.rows as usize, m.cols as usize);
        let need = rows * cols + 4 * rows;
        if rows_buf.as_ref().is_none_or(|w| w.len() < need) {
            *rows_buf = Some(self.stream.alloc_zeros::<u8>(need).map_err(e("alloc an expert's int8 rows"))?);
        }
        let w = rows_buf.as_mut().expect("allocated above");
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(rows_k);
        l.arg(&m.w).arg(&mut *w).arg(&m.rows).arg(&m.cols);
        // SAFETY: m.w holds rows*cols/32 Q8_0 (or, with q4, Q4_0) blocks (cols a multiple of 32); w at least rows*cols
        // bytes and rows f32 after them, checked above.
        unsafe { l.launch(cfg) }.map_err(e("q8_rows"))?;
        self.q8_scratch(b, cols, qx)?;
        self.round_tokens(x, b, cols, qx)?;
        let bi = b as i32;
        let cfg = LaunchConfig { grid_dim: mma_grid((m.rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(&*w).arg(&qx.tq).arg(&qx.t).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
        // SAFETY: w holds q8_rows' rows*cols int8 then rows f32 (written above); tq b*cols int8 and t
        // b floats, by round_tokens; y has b*rows floats.
        unsafe { l.launch(cfg) }.map_err(e("q8_fast_gemm")).map(|_| ())
    }

    /// `matmul` of one x by two or three matrices: on the int8 path x is rounded once (unless `round`
    /// is false: qx holds it already) and every matrix's tiles run in one launch, each tile's bits
    /// those of its own matrix's launch. Elsewhere, the matmuls one after another.
    fn matmul_group(&self, ms: &mut [(&DevMat, &mut CudaSlice<f32>)], x: &CudaSlice<f32>, b: usize, qx: &mut Q8x, round: bool) -> Result<(), String> {
        let cols = ms[0].0.cols;
        if ms.iter().any(|(m, _)| m.q4h.is_some()) {
            // The int4 rounding overwrites qx, so a matrix after it rounds x again for itself.
            for (m, y) in ms.iter_mut() {
                self.matmul_q(m, x, y, b, qx, true)?;
            }
            return Ok(());
        }
        let grouped = b >= GEMM_MIN && self.int8_prompt() && (2..=3).contains(&ms.len()) && ms.iter().all(|(m, _)| m.cols == cols);
        let (Some(mma3), true) = (&self.f.mma3, grouped) else {
            for (i, (m, y)) in ms.iter_mut().enumerate() {
                self.matmul_q(m, x, y, b, qx, round && i == 0)?;
            }
            return Ok(());
        };
        self.q8_scratch(b, cols as usize, qx)?;
        // The opt-in fast prompt: its weight copies, and x rounded once per token.
        let fast = match &self.f.fast3 {
            Some(f) if ms.iter().all(|(m, _)| m.fast.is_some()) => Some(f),
            _ => None,
        };
        // Unless qx already holds x (`round` false: a static norm rounded it in its own pass).
        if fast.is_some() {
            if round {
                self.round_tokens(x, b, cols as usize, qx)?;
            }
        } else if round {
            self.round_q8(x, b, cols as usize, qx)?;
        }
        let tiles: u32 = ms.iter().map(|(m, _)| (m.rows as u32).div_ceil(64)).sum();
        let (bi, zero) = (b as i32, 0i32);
        let cfg = LaunchConfig { grid_dim: mma_grid(tiles, b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let two = ms.len() == 2;
        let (kernel, xq, xd) = match fast {
            Some(f) => (f, &qx.tq, &qx.t),
            None => (mma3, &qx.q, &qx.d),
        };
        let mut l = self.stream.launch_builder(kernel);
        for (m, y) in ms.iter_mut() {
            l.arg(m.fast.as_ref().filter(|_| fast.is_some()).unwrap_or(&m.w)).arg(&mut **y).arg(&m.rows);
        }
        if two {
            // A third group of no rows: it has no tiles, so nothing reads or writes these.
            l.arg(xq).arg(xd).arg(&zero);
        }
        l.arg(xq).arg(xd).arg(&cols).arg(&bi);
        // SAFETY: each w holds its rows*cols/32 Q8_0 blocks (fast: q8_rows' rows*cols int8 and rows
        // f32) and each y b*rows floats; every matrix has `cols` columns; qx holds b*cols int8 and
        // b*cols/32 scales, checked above (fast: tq b*cols and t b, checked by round_tokens).
        unsafe { l.launch(cfg) }.map_err(e("q8_mma_gemm3")).map(|_| ())
    }

    /// Whether qx can hold `b` columns of `cols` values rounded to int8.
    fn q8_scratch(&self, b: usize, cols: usize, qx: &Q8x) -> Result<(), String> {
        if qx.q.len() < b * cols || qx.d.len() < b * cols / 32 {
            return Err(format!("GPU: int8 scratch holds {} values, a {b}-column matmul needs {}", qx.q.len(), b * cols));
        }
        Ok(())
    }

    /// x's `b` columns of `cols` values rounded to int8 into qx, a scale per 32.
    fn round_q8(&self, x: &CudaSlice<f32>, b: usize, cols: usize, qx: &mut Q8x) -> Result<(), String> {
        let quant = self.f.quant.as_ref().ok_or("GPU: no int8 rounding on this card")?;
        let nbi = (b * cols / 32) as i32;
        let cfg = LaunchConfig { grid_dim: ((nbi as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(quant);
        l.arg(x).arg(&mut qx.q).arg(&mut qx.d).arg(&nbi);
        // SAFETY: x holds b*cols floats, cols a multiple of 32; qx holds at least b*cols bytes and
        // b*cols/32 scales, checked by q8_scratch before every call.
        unsafe { l.launch(cfg) }.map_err(e("quant_q8")).map(|_| ())
    }

    fn matmul_q(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize, qx: &mut Q8x, round: bool) -> Result<(), String> {
        let bi = b as i32;
        // Level 10's decode-only rows (down) leave a GEMM to the matrix's own copy.
        if let (Some(w), false) = (&m.q4h, m.q4h_decode_only && b >= GEMM_MIN) {
            // Below GEMM_MIN (a small chunk, a speculation's verify) each column as decode takes it.
            if b >= GEMM_MIN && self.int8_prompt() && !self.q4h_a16 {
                return self.matmul_q4h(w, m, x, y, b, qx);
            }
            return self.matvec_q4h(w, m, x, y, b);
        }
        if b >= GEMM_MIN {
            // 8-bit activations move the 30B's text at ~4k tokens; the user keeps it exact.
            let mma = if m.q4 { &self.f.q4.mma } else { &self.f.mma };
            if let (Some(mma), true) = (mma, self.int8_prompt()) {
                self.q8_scratch(b, m.cols as usize, qx)?;
                let cfg = LaunchConfig { grid_dim: mma_grid((m.rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                // The opt-in fast prompt: its weight copy, and x rounded once per token.
                if let (Some(f), Some(w)) = (&self.f.fast, &m.fast) {
                    if round {
                        self.round_tokens(x, b, m.cols as usize, qx)?;
                    }
                    let mut l = self.stream.launch_builder(f);
                    l.arg(w).arg(&qx.tq).arg(&qx.t).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
                    // SAFETY: w holds q8_rows' rows*cols int8 and rows f32; tq b*cols int8 and t b
                    // floats, checked by whichever of round_tokens or swiglu_rounding filled them;
                    // y has b*rows floats.
                    return unsafe { l.launch(cfg) }.map_err(e("q8_fast_gemm")).map(|_| ());
                }
                if round {
                    self.round_q8(x, b, m.cols as usize, qx)?;
                }
                let mut l = self.stream.launch_builder(mma);
                l.arg(&m.w).arg(&qx.q).arg(&qx.d).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
                // SAFETY: w holds rows*cols/32 Q8_0 (or Q4_0, with q4) blocks; qx holds b*cols int8
                // and b*cols/32 scales; y has b*rows floats.
                return unsafe { l.launch(cfg) }.map_err(e("q8_mma_gemm")).map(|_| ());
            }
        }
        self.matmul_f32(m, x, y, b)
    }

    /// `y = m · x` for `b` columns of a Q8_0 m, x's f32 activations never rounded: the GEMM from
    /// GEMM_MIN on, the column-at-a-time matmul below it.
    fn matmul_f32(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize) -> Result<(), String> {
        let bi = b as i32;
        if b >= GEMM_MIN {
            let cfg = LaunchConfig {
                grid_dim: ((m.rows as u32).div_ceil(64), (b as u32).div_ceil(64), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = self.stream.launch_builder(if m.q4 { &self.f.q4.gemm } else { &self.f.gemm });
            l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
            // SAFETY: w holds rows*cols/32 Q8_0 (or Q4_0, with q4) blocks, cols a multiple of 32; x
            // has b*cols floats; y has b*rows.
            return unsafe { l.launch(cfg) }.map_err(e("gemm")).map(|_| ());
        }
        let wpb = 4u32;
        let cfg = LaunchConfig {
            grid_dim: ((m.rows as u32).div_ceil(wpb), (b as u32).div_ceil(MM_COLS), 1),
            block_dim: (32 * wpb, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = self.stream.launch_builder(if m.q4 { &self.f.q4.matmul } else { &self.f.matmul });
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols).arg(&bi);
        // SAFETY: w holds rows*cols/32 Q8_0 (or Q4_0, with q4) blocks; x has b*cols floats; y has b*rows.
        unsafe { l.launch(cfg) }.map_err(e("matmul")).map(|_| ())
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
        // A cache's words as f32: one f16 each, or an f32 in two, low word first.
        let kv16 = st.kv16;
        // Only positions 0..n are read, so on_card(0) works while decode has segments of a BS-14
        // cache unmapped; read the cache itself after a prompt, when ensure_f16 has mapped it whole.
        let cache = |s: &CudaSlice<u16>| -> Result<Vec<f32>, String> {
            let words = (n * kvd * if kv16 { 1 } else { 2 }).min(s.len());
            let mut w = vec![0u16; words];
            if words > 0 {
                self.stream.memcpy_dtoh(&s.slice(0..words), &mut w).map_err(e("download"))?;
            }
            self.stream.synchronize().map_err(e("sync"))?;
            let mut v: Vec<f32> = if kv16 {
                w.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect()
            } else {
                w.chunks_exact(2).map(|p| f32::from_bits(u32::from(p[0]) | (u32::from(p[1]) << 16))).collect()
            };
            v.truncate(n * kvd);
            Ok(v)
        };
        let kc = st.kc.iter().map(cache).collect::<Result<_, _>>()?;
        let vc = st.vc.iter().map(cache).collect::<Result<_, _>>()?;
        self.stream.synchronize().map_err(e("sync"))?;
        Ok((logits, kc, vc))
    }

    /// Whether the card has mma over s8.
    pub fn has_int8_mma(&self) -> bool {
        self.f.mma.is_some()
    }

    /// Whether a prompt chunk's matrices round their activations to int8 for the tensor cores: on a
    /// card with mma over s8, for a dense model; a model with experts keeps the f32 GEMM, so its text
    /// stays the default's, unless warp is on.
    pub fn int8_prompt(&self) -> bool {
        self.f.mma.is_some() && (self.experts == 0 || self.warp > 0)
    }

    /// Every warp prompt at level 3 and up attends in int8, not only where `int8_attn_from` has it
    /// winning: to time it against f16 on a card or a model INT8_PROMPT_WINS does not name yet.
    pub fn set_int8_prompt_attn(&mut self, on: bool) {
        self.int8_attn = on;
    }

    /// WB10: from how many tokens a warp prompt's int8 scores read keys rounded once a segment
    /// (`stored::Store`), or None for no prompt.
    pub fn set_stored_keys_from(&self, from: Option<usize>) {
        self.stored_from.store(from.unwrap_or(usize::MAX), std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether a prompt of `prompt_end` tokens over this cache reads its scores from stored int8
    /// keys: warp level 3 and up, heads of 128 on the tensor cores, and long enough.
    fn stored_keys(&self, kv16: bool, prompt_end: usize) -> bool {
        self.stored_keys_here(kv16) && prompt_end >= self.stored_from.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether this card and model read a long enough warp prompt's scores from stored int8 keys
    /// over a cache of f16 (`kv16`): the one condition, for the prompt and for the run's banner.
    pub fn stored_keys_here(&self, kv16: bool) -> bool {
        stores_keys(&self.cfg, self.warp, kv16) && self.f.attn_q8.is_some() && self.f.attn_q8s.is_some() && self.tensor_prompt_attn()
    }

    /// Whether, past the length the stored keys engage at, some layer of this level reads far blocks
    /// a page at a time (WB11): the one condition, for the prompt and for the run's banner.
    pub fn sparse_prompt_here(&self, kv16: bool) -> bool {
        self.stored_keys_here(kv16) && self.f.attn_q8f.is_some() && crate::planar_prefill::gamma(self.warp, usize::MAX).is_some()
    }

    /// The most card memory, in MiB, WB10's stored keys may take; None for whatever the card has free.
    pub fn set_stored_keys_cap(&self, mib: Option<u64>) {
        self.stored_cap.store(mib.map_or(u64::MAX, |m| m.saturating_mul(1 << 20)), std::sync::atomic::Ordering::Relaxed);
    }

    /// Where WB10 would have read the prompt just read and did not get its keys' room: what they
    /// need and what was free for them.
    pub fn stored_keys_refused(&self) -> Option<crate::planar_prefill::StoredRefused> {
        self.state.lock().unwrap().as_ref().and_then(|st| st.stored_refused)
    }

    /// What WB10 did for the prompt just read, where it ran; its keys' room is given back.
    pub fn stored_keys_ran(&self) -> Result<Option<crate::planar_prefill::StoredKeys>, String> {
        let mut guard = self.state.lock().unwrap();
        match guard.as_mut().and_then(|st| st.stored.take()) {
            Some(store) => store.ran(&self.stream).map(Some),
            None => Ok(None),
        }
    }

    /// From how many tokens a warp prompt read on this card over a cache of f16 (`kv16`) or f32
    /// attends in int8 at the level asked (level 3's keys_q8, queries_q8 and attn_mma_q8, and the
    /// levels past it) rather than in f16 as level 1 does: 0 where `set_int8_prompt_attn` asks for every
    /// prompt from level 3, INT8_PROMPT_WINS' length where it names this card, model and level, and
    /// None where no prompt does (the 30B on any card, an f32 cache, a card without the tensor-core
    /// prompt attention). The one decision: `prefill` takes it for each prompt, and the run's banner
    /// names it, so the two cannot differ.
    pub fn int8_attn_from(&self, kv16: bool) -> Option<usize> {
        if !kv16 || self.f.attn_q8.is_none() || self.warp < 3 || !self.tensor_prompt_attn() {
            return None;
        }
        if self.int8_attn {
            return Some(0);
        }
        let c = &self.cfg;
        int8_prompt_from(sm_count(), c.n_head, c.n_kv, self.warp)
    }

    /// Whether decode attends in splits where `decode_attn` has it (`stream_parts`); on by default.
    /// Off, every level decodes in attn_partial_h: to time the two, or to see it engage.
    pub fn set_stream_attn(&mut self, on: bool) {
        self.stream_attn = on;
    }

    /// `decode_attn` for `st`'s cache on this card and model.
    fn decode_attn(&self, st: &State) -> DecodeAttn {
        let tc = self.f.attn_stream_dh.is_some();
        decode_attn(tc, self.experts, self.warp, st.cap)
    }

    /// The splits decode attention takes over `st`'s cache, or None where it attends in attn_partial:
    /// `decode_attn` says so, or splits are turned off; an f32 cache; heads not 128 wide; more than 8
    /// query heads to a KV head; a card whose multiprocessors cannot be read. Decode and a verify both
    /// ask it, so a verify's rows keep decode's bits.
    fn stream_parts(&self, st: &State) -> Option<usize> {
        self.splits(st.cap, st.kv16)
    }

    /// `stream_parts` for a cache of `cap` positions, f16 or not, before it is made: `begin_kv` asks it
    /// too, and reserves no BS-14 slots where decode will attend in splits, which read the f16 alone.
    fn splits(&self, cap: usize, kv16: bool) -> Option<usize> {
        let c = &self.cfg;
        let shape = kv16 && c.head_dim == 128 && c.n_kv > 0 && c.n_head.is_multiple_of(c.n_kv) && c.n_head / c.n_kv <= 8;
        let tc = self.f.attn_stream_dh.is_some();
        let on = self.stream_attn && shape && decode_attn(tc, self.experts, self.warp, cap) != DecodeAttn::Partial;
        on.then(sm_count).flatten().map(|sms| stream_splits(sms, cap))
    }

    /// The kernel decode's splits are taken in where `stream_parts` gives some.
    fn stream_kernel(&self, st: &State) -> &CudaFunction {
        match (self.decode_attn(st), &self.f.attn_stream_dh) {
            (DecodeAttn::MmaHalves, Some(f)) => f,
            _ => &self.f.attn_stream_h,
        }
    }

    /// Whether a prompt chunk over an f16 cache attends on the tensor cores in plain f16 (`attn_mma_h`):
    /// a dense model always; a model with experts only under warp, because f16 products change the
    /// 30B's text. Its STRICT prompt takes attn_mma_hh instead (`prompt_attn`).
    pub fn tensor_prompt_attn(&self) -> bool {
        prompt_attn(self.f.attn_mma.is_some(), self.experts, self.warp) == PromptAttn::Mma
    }

    /// Whether `prefill` can read a prompt on this placement: every layer and the head in VRAM, every
    /// matrix there Q8_0 (a MoE router may be F32). A MoE layer's experts come from the expert cache,
    /// or are copied to the card for the chunk.
    pub fn can_prefill(&self) -> bool {
        let q8 = |m: &DevMat| !m.f32;
        self.layers.len() == self.cfg.n_layer
            && self.head.as_ref().is_some_and(|h| q8(&h.w))
            && self.layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.o].into_iter().all(q8)
                    && match &l.ffn {
                        DevFfn::Dense { gate, up, down } => q8(gate) && q8(up) && q8(down),
                        DevFfn::Moe { .. } => true,
                    }
            })
    }

    /// A prompt's chunks, in order, each its tokens from position `pos0`; `embeds` makes a chunk's
    /// embeddings, or is None where the card gathers them from the head (`PromptRows::Tokens`).
    /// Returns the greedy token after the last position. With `set_wavefront` on, a MoE model
    /// reads them as a wavefront (BS-07), two chunks at a time: while one waits for its CPU
    /// experts, the card runs the other's layers. Each chunk's kernels are the ones `prefill` runs,
    /// on the same rows, so the bits are the same either way.
    pub fn prefill_chunks(&self, chunks: &[(usize, &[u32])], embeds: Option<ChunkEmbeds>, net: &Qwen3, file: &[u8]) -> Result<u32, String> {
        let one = |pos0: usize, ts: &[u32], lap: Option<&Lap>| -> Result<u32, String> {
            let xs = embeds.map(|f| f(ts));
            let rows = match &xs {
                Some(xs) => PromptRows::Embeds(xs),
                None => PromptRows::Tokens(ts),
            };
            let next = self.prefill_rows(rows, pos0, ts.len(), net, file, false, lap)?;
            Ok(*next.last().expect("prefill_rows returns the last row's token"))
        };
        // The warp levels carry the key centre and value scales from each chunk to the next, and a
        // dump reads the cache as each chunk leaves it: those read a chunk at a time.
        let wave = self.wavefront && self.experts > 0 && self.warp == 0 && chunks.len() > 1 && attn_dump_dir().is_none();
        if !wave {
            let mut next = 0;
            for &(pos0, ts) in chunks {
                next = one(pos0, ts, None)?;
            }
            return Ok(next);
        }
        let w = Wave::new(chunks.len());
        std::thread::scope(|scope| {
            let mut going: std::collections::VecDeque<std::thread::ScopedJoinHandle<'_, Result<u32, String>>> = std::collections::VecDeque::new();
            let mut next = Ok(0);
            for (i, &(pos0, ts)) in chunks.iter().enumerate() {
                if next.is_err() {
                    break;
                }
                // Two chunks at a time: chunk i starts once chunk i - 2 has ended, so two chunks'
                // scratch is the most the card holds at once.
                if going.len() == 2 {
                    let done = going.pop_front().expect("two going").join().map_err(|_| "GPU: a prompt chunk's thread panicked".to_string()).and_then(|r| r);
                    if next.is_ok() {
                        next = done;
                    }
                }
                let (w, one) = (&w, &one);
                going.push_back(scope.spawn(move || {
                    let lap = Lap::start(w, i);
                    one(pos0, ts, Some(&lap))
                }));
            }
            for h in going {
                let done = h.join().map_err(|_| "GPU: a prompt chunk's thread panicked".to_string()).and_then(|r| r);
                if next.is_ok() {
                    next = done;
                }
            }
            next
        })
    }

    /// Read `b` positions from `pos0` at once, `rows` their embeddings, through every layer and the
    /// head; returns the greedy token after the last. Every position's keys and values land in the
    /// cache. A dense layer's every value is the one `forward` computes for that position alone: each
    /// kernel runs per row exactly as it runs for one. A MoE layer counts and places each row's
    /// choices in the order a token-by-token read makes them, then runs each chosen expert once for
    /// every row that chose it, on the card. Needs `can_prefill`; `PromptRows::Tokens` needs the head
    /// to be the Q8_0 embedding (`Qwen3::head_is_q8_embed`).
    pub fn prefill(&self, rows: PromptRows, pos0: usize, b: usize, net: &Qwen3, file: &[u8]) -> Result<u32, String> {
        let next = self.prefill_rows(rows, pos0, b, net, file, false, None)?;
        Ok(*next.last().expect("prefill_rows returns the last row's token"))
    }

    /// `prefill`, returning the greedy token after EVERY position, in order: a speculative draft's
    /// verify. At most `VERIFY_MAX` rows, which keeps every kernel decode's per-row arithmetic, so each
    /// token is the one decoding that position alone picks.
    pub fn verify(&self, rows: PromptRows, pos0: usize, b: usize, net: &Qwen3, file: &[u8]) -> Result<Vec<u32>, String> {
        if b > VERIFY_MAX {
            return Err(format!("GPU: a verify of {b} rows, past {VERIFY_MAX}"));
        }
        self.prefill_rows(rows, pos0, b, net, file, true, None)
    }

    /// The buffers of a chunk of `b` rows, sized by `n`, with `used` experts a row: each one's length
    /// in values and its value's size, its offset, and the bytes of the one allocation holding them.
    fn chunk_layout(&self, n: &ChunkFloats, b: usize, used: usize) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
        let c = &self.cfg;
        let fast = self.layers.iter().any(|l| l.q.fast.is_some());
        let (tq, tn) = if fast { (n.q8.max(1), b) } else { (1, 1) };
        // swiglu's output rounded for down by gate_up_rounded, while qx still holds its input.
        let gq = if self.f.gate_up_q8.is_some() && self.rounds(b) { n.q8.max(1) } else { 1 };
        let routes = (b * used).max(1);
        // Every buffer's length in values and its size in bytes, in the order they are cut; each
        // starts on a 256-byte boundary, as one allocation of its own would.
        let (f, i) = (std::mem::size_of::<f32>(), std::mem::size_of::<i32>());
        let lens = [
            (b * c.d_model, f),
            (n.h, f),
            (n.q, f),
            (n.kv, f),
            (n.kv, f),
            (n.q, f),
            (n.ff, f),
            (n.ff, f),
            (n.part, f),
            (n.q8.max(1), 1),
            ((n.q8 / 32).max(1), f),
            (tq, 1),
            (tn, f),
            (gq, 1),
            ((gq / 32).max(1), f),
            (1, 1),
            (1, f),
            (n.scores, f),
            (n.moe, f),
            (n.moe, f),
            (n.moe, f),
            (n.slots, f),
            (routes, i),
            (routes, f),
        ];
        let mut at = 0usize;
        let offs: Vec<usize> = lens
            .iter()
            .map(|&(n, size)| {
                let off = at.next_multiple_of(256);
                at = off + n.max(1) * size;
                off
            })
            .collect();
        (lens.to_vec(), offs, at)
    }

    /// The scratch of a chunk of `b` rows, sized by `n`, with `used` experts a row.
    fn chunk_scratch(&self, n: &ChunkFloats, b: usize, used: usize) -> Result<ChunkScratch, String> {
        use cudarc::driver::DevicePtr;
        let (lens, offs, at) = self.chunk_layout(n, b, used);
        let base = self.stream.alloc_zeros::<u8>(at).map_err(e("alloc chunk"))?;
        let p = base.device_ptr(&self.stream).0;
        // SAFETY: buffer k is lens[k].0 values at offs[k], 256-aligned and inside the `at` bytes of
        // `base`, with room for its type's size, which lens[k].1 names; `base` travels with them in the
        // ChunkScratch and is kept while they are in use.
        let fl = |k: usize| unsafe { Lent::<f32>::cut(&self.stream, p, offs[k], lens[k].0) };
        let by = |k: usize| unsafe { Lent::<u8>::cut(&self.stream, p, offs[k], lens[k].0) };
        let it = |k: usize| unsafe { Lent::<i32>::cut(&self.stream, p, offs[k], lens[k].0) };
        Ok(ChunkScratch {
            x: fl(0),
            h: fl(1),
            q: fl(2),
            k: fl(3),
            v: fl(4),
            att: fl(5),
            g: fl(6),
            u: fl(7),
            part: fl(8),
            qx: Q8x { q: by(9), d: fl(10), tq: by(11), t: fl(12) },
            qg: Q8x { q: by(13), d: fl(14), tq: by(15), t: fl(16) },
            sc: fl(17),
            moe: fl(18),
            hg: fl(19),
            ey: fl(20),
            // Each row's chosen experts' outputs, one slot each, copied in as they are.
            slots: fl(21),
            // Each row's chosen experts, best first, and their weights, as moe_route writes them.
            route_ids: it(22),
            route_w: fl(23),
            base,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_rows(&self, rows: PromptRows, pos0: usize, b: usize, net: &Qwen3, file: &[u8], every: bool, lap: Option<&Lap>) -> Result<Vec<u32>, String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let one_each = match rows {
            PromptRows::Embeds(xs) => xs.len() == b * c.d_model,
            PromptRows::Tokens(ts) => ts.len() == b && net.head_is_q8_embed(),
        };
        if !self.can_prefill() || b == 0 || !one_each {
            return Err("GPU: prefill needs every layer and the head in VRAM, and one embedding per position".into());
        }
        if self.state.lock().unwrap().as_ref().is_some_and(|st| st.planar.is_some()) {
            return Err("GPU: this run's cache is planar (written once after its prompt); a second prompt needs a new run".into());
        }
        let head = self.head.as_ref().expect("can_prefill");
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: prefill before begin")?;
        if pos0 + b > st.cap {
            return Err(format!("GPU: context full at {} tokens", st.cap));
        }
        // `lap` is a wavefront's chunk (`prefill_chunks`), which runs beside another.
        self.prompt_room(st, pos0, b, net.moe_layers().first().map_or(0, |m| m.used), every, lap.is_some())?;
        // BS-14: a prompt (and a verify) reads and writes f16 only.
        self.ensure_f16(st, pos0)?;
        self.kv_grow(st, pos0 + b)?;
        let runs = att_runs(st.cap) as i32;
        // A verify (`every`) attends as decode does, never in flash tiles: its tokens are decode's.
        let n = ChunkFloats::of_rows(c, self.experts, net.moe_layers().first().map_or(0, |m| m.used), b, st.cap, !every);
        let (slice, tiled, flash) = (n.slice, n.tiled, n.flash);
        let z = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(e("alloc chunk"));
        let used = net.moe_layers().first().map_or(0, |m| m.used);
        // `_arena` holds every buffer here: named, not `_`, so it is kept until the chunk is done.
        let ChunkScratch { base: _arena, mut x, mut h, mut q, mut k, mut v, mut att, mut g, mut u, mut part, mut qx, mut qg, mut sc, mut moe, mut hg, mut ey, mut slots, mut route_ids, mut route_w } =
            self.chunk_scratch(&n, b, used)?;
        match rows {
            PromptRows::Embeds(xs) => self.stream.memcpy_htod(xs, &mut *x).map_err(e("upload chunk"))?,
            PromptRows::Tokens(ts) => {
                if let Some(t) = ts.iter().find(|&&t| t as usize >= head.w.rows as usize) {
                    return Err(format!("GPU: token {t} is past the vocabulary of {}", head.w.rows));
                }
                let ids: Vec<i32> = ts.iter().map(|&t| t as i32).collect();
                let ids = self.stream.clone_htod(&ids).map_err(e("upload ids"))?;
                let cfg = LaunchConfig { grid_dim: ((d as u32).div_ceil(256), b as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut l = self.stream.launch_builder(&self.f.embed_q8);
                l.arg(&mut x).arg(&head.w.w).arg(&ids).arg(&head.w.rows).arg(&d);
                // SAFETY: the head is the Q8_0 embedding (checked above) in split_q8_0's layout, rows by
                // d; ids holds b token ids, each below rows (the tokenizer's); x holds b*d floats.
                unsafe { l.launch(cfg) }.map_err(e("embed_q8"))?;
            }
        }
        let ne = self.experts;
        // The next layer's guessed scores, and the host memory they come down into while this
        // layer's experts run: made at the first MoE layer that has a copy stream. The host memory is
        // this chunk's lease, so a chunk beside it in the wavefront never waits for it.
        let mut guess: Option<(CudaSlice<f32>, CudaSlice<f32>, GuessLease<'_>)> = None;
        self.stream.memcpy_htod(&[pos0 as i32], &mut st.pos).map_err(e("upload position"))?;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let yarn = yarn_args(c.yarn.as_ref());
        let rows = b as u32;
        let f = &self.f;
        let (store_f, flash_f, rows_f, partial_f) = if st.kv16 {
            (&f.qk_rope_store_h, &f.attn_flash_h, &f.attn_rows_h, self.partial_h())
        } else {
            (&f.qk_rope_store, &f.attn_flash, &f.attn_rows, &f.attn_partial)
        };
        let tensor_attn = st.kv16 && self.tensor_prompt_attn();
        // A verify attends as decode does: in G25's attn_stream_h with decode's splits where decode does.
        let stream = self.stream_parts(st).filter(|_| !flash).map(|p| p as i32);
        let stream_f = self.stream_kernel(st);
        // Warp level 3 (G15): the tensor-core attention scores in int8, every position of the chunk's
        // cache rounded once a layer and each query head once. Room for both, made once a chunk.
        // Only where it was measured to win: elsewhere a warp prompt attends in f16, as level 1 does.
        let prompt_end = st.prompt_end.unwrap_or(pos0 + b);
        // BS-04: a prompt's (not a verify's) queries and cache, written as attention reads them.
        let dump = attn_dump_dir().filter(|_| st.kv16 && !every);
        if let Some(dir) = dump.as_ref() {
            std::fs::create_dir_all(dir).map_err(|err| format!("dump {}: {err}", dir.display()))?;
        }
        if let Some(dir) = dump.as_ref().filter(|_| pos0 + b == prompt_end) {
            let meta = format!(
                "{{\"positions\": {prompt_end}, \"layers\": {}, \"n_head\": {}, \"n_kv\": {}, \"head_dim\": {}, \"scale\": {scale_v}, \"tiles\": {:?}, \"tile_rows\": 64, \"q\": \"f32 [row][query head][dim], roped, unscaled\", \"kv\": \"f16 bits [position][kv head][dim]\"}}\n",
                self.layers.len(), c.n_head, c.n_kv, c.head_dim, dump_tiles(prompt_end), scale_v = 1.0f32 / (c.head_dim as f32).sqrt()
            );
            dump_write(&dir.join("meta.json"), meta.as_bytes(), false)?;
        }
        // tensor_attn and level 3 are int8_attn_from's own conditions; the prompt's length is this chunk's.
        // WB10: a long prompt's int8 scores read keys rounded once a segment; where their room cannot
        // be had, the prompt attends as it would without the gear.
        let mut stored = flash && st.stored_refused.is_none() && self.stored_keys(st.kv16, prompt_end);
        if stored && st.stored.is_none() {
            let audit = std::env::var_os("LEMUR_WARP_AUDIT").is_some();
            let positions = prompt_end.max(pos0 + b);
            // WB11's pages too, where some layer of this level reads far blocks a page at a time.
            let sparse = self.sparse_prompt_here(st.kv16);
            let need = stored::Store::bytes(self.layers.len(), positions, c.n_kv, sparse);
            let free = cudarc::driver::result::mem_get_info().map_or(u64::MAX, |(free, _)| free as u64);
            let free = free.min(self.stored_cap.load(std::sync::atomic::Ordering::Relaxed));
            let made = if need <= free { stored::Store::alloc(&self.stream, self.layers.len(), positions, c.n_kv, audit, sparse).ok() } else { None };
            match made {
                Some(s) => st.stored = Some(s),
                None => {
                    st.stored_refused = Some(crate::planar_prefill::StoredRefused { need, free });
                    stored = false;
                }
            }
        }
        if !stored {
            st.stored = None;
        }
        // The chunk's room in the store, taken before its layers' expert copies can fill the card.
        if let Some(store) = st.stored.as_mut() {
            store.ready(&self.stream, b, pos0, c.n_head, stored::GROUP_ROWS)?;
        }
        let q8 = f.attn_q8.as_ref().filter(|_| !stored && tensor_attn && flash && self.int8_attn_from(st.kv16).is_some_and(|from| prompt_end >= from));
        let mut q8_room = match (q8, stored) {
            (None, true) => {
                let a = |what: &'static str| e(what);
                Some((
                    self.stream.alloc_zeros::<f32>(1).map_err(a("alloc key centre"))?,
                    self.stream.alloc_zeros::<i8>(1).map_err(a("alloc int8 keys"))?,
                    self.stream.alloc_zeros::<f32>(1).map_err(a("alloc key scales"))?,
                    self.stream.alloc_zeros::<i8>(b * c.n_head * c.head_dim).map_err(a("alloc int8 queries"))?,
                    self.stream.alloc_zeros::<f32>(b * c.n_head).map_err(a("alloc query scales"))?,
                ))
            }
            (Some(_), _) => {
                let (top, kvd) = (pos0 + b, c.n_kv * c.head_dim);
                let a = |what: &'static str| e(what);
                Some((
                    self.stream.alloc_zeros::<f32>(kvd).map_err(a("alloc key centre"))?,
                    self.stream.alloc_zeros::<i8>(top * kvd).map_err(a("alloc int8 keys"))?,
                    self.stream.alloc_zeros::<f32>(top * c.n_kv).map_err(a("alloc key scales"))?,
                    self.stream.alloc_zeros::<i8>(b * c.n_head * c.head_dim).map_err(a("alloc int8 queries"))?,
                    self.stream.alloc_zeros::<f32>(b * c.n_head).map_err(a("alloc query scales"))?,
                ))
            }
            (None, false) => None,
        };
        // Level 9 (W-L9a): room for the values' scales and bytes, a whole number of 64-position tiles.
        let mut pv_room = match q8 {
            Some(_) if self.warp >= 9 => {
                let (tiles, kvd) = ((pos0 + b).div_ceil(64), c.n_kv * c.head_dim);
                Some((
                    self.stream.alloc_zeros::<f32>(kvd).map_err(e("alloc value scales"))?,
                    self.stream.alloc_zeros::<i8>(tiles * 64 * kvd).map_err(e("alloc int8 values"))?,
                ))
            }
            _ => None,
        };
        // Inside an open prompt, the centre and value scales are carried on from the chunk before when
        // this one starts where it ended, and walked from position 0 otherwise. Until this chunk ends,
        // the carry stands for no positions.
        let carry_f = match (q8, &f.prep_carry) {
            (Some(_), Some(k)) if st.prompt_end.is_some() => Some(k),
            _ => None,
        };
        let from = if carry_f.is_some() && st.carry_top == Some(pos0) { pos0 as i32 } else { 0 };
        st.carry_top = None;
        if carry_f.is_some() && st.carry_sums.len() != self.layers.len() {
            let kvd = c.n_kv * c.head_dim;
            st.carry_sums = (0..self.layers.len()).map(|_| z(kvd)).collect::<Result<_, _>>()?;
            st.carry_maxes = (0..self.layers.len()).map(|_| z(kvd)).collect::<Result<_, _>>()?;
        }
        // The chunk's own first position: a wavefront's other chunk uploads its own to st.pos.
        let kv16 = st.kv16;
        let pbuf = self.stream.clone_htod(&[pos0 as i32]).map_err(e("upload position"))?;
        let p = &pbuf;
        // The state is locked again only where a layer reads or writes the cache, and for the head:
        // between those, a wavefront's other chunk runs.
        drop(guard);
        // The first layer that runs (G24: past a dropped first layer) norms the embeddings.
        let first = self.first_run().ok_or("GPU: no placed layer runs")?;
        self.rmsnorm_rows(&mut h, &x, &self.layers[first].attn_norm, d, rows)?;
        // Whether qx holds h rounded by the norm that wrote it, so the next matmul need not round it.
        let mut rounded = false;
        // Past its K and V, the last layer of a dense model feeds only the last row's logits, so it
        // runs on the chunk's last TAIL_ROWS rows: as many as keep every kernel the one the whole
        // chunk would take (GEMM_MIN), each row's bits its own. The rows' positions start at tail_pos.
        let last = (0..self.layers.len()).rev().find(|&j| self.runs(j)).ok_or("GPU: no placed layer runs")?;
        let tail = (flash && self.experts == 0 && b > TAIL_ROWS && c.d_ff >= c.d_model).then_some(TAIL_ROWS);
        let tail_pos = match tail {
            Some(t) => Some(self.stream.clone_htod(&[(pos0 + b - t) as i32]).map_err(e("upload tail position"))?),
            None => None,
        };
        // The rows the layer's work after attention runs on: b, or the tail in the last layer.
        let mut live = b;
        // G24: the dropped layer is skipped, and each layer hands on to the next that runs.
        for (li, l) in self.layers.iter().enumerate().filter(|(li, _)| self.runs(*li)) {
            // Whether qx holds the attention's output rounded, by attn_mma_hq, for o.
            let mut att_rounded = false;
            self.matmul_group(&mut [(&l.q, &mut q), (&l.k, &mut k), (&l.v, &mut v)], &h, b, &mut qx, !rounded)?;
            // Warp level 3 and up: the rope rounds every row's query heads for the int8 attention as it
            // writes them (queries_q8's bytes), so no launch of its own reads them back.
            let queries_rounded = hd == 128 && kv16 && flash && q8_room.is_some();
            // A wavefront's chunk attends to the chunk before it at this layer once that chunk's keys
            // and values for it are queued; the stream runs them in that order.
            if let Some(lap) = lap {
                lap.wave.before(lap.i, li);
            }
            let mut sg = self.state.lock().unwrap();
            let State { kc, vc, carry_sums, carry_maxes, stored: store, .. } = sg.as_mut().ok_or("GPU: prefill before begin")?;
            {
                // Heads 128 wide take a warp each, four to a block; any other width a block each.
                let (f, cfg) = if hd == 128 {
                    let warp_f = if queries_rounded {
                        &self.f.qk_rope_store_hwq
                    } else if kv16 {
                        &self.f.qk_rope_store_hw
                    } else {
                        &self.f.qk_rope_store_w
                    };
                    (warp_f, LaunchConfig { grid_dim: (((nh + nkv) as u32).div_ceil(4), rows, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
                } else {
                    (store_f, LaunchConfig { grid_dim: ((nh + nkv) as u32, rows, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })
                };
                let mut l2 = self.stream.launch_builder(f);
                l2.arg(&mut q).arg(&mut k).arg(&v).arg(&l.q_norm).arg(&l.k_norm).arg(&mut kc[li]).arg(&mut vc[li]);
                l2.arg(&nh).arg(&hd).arg(p).arg(&c.rope_theta).arg(&c.eps);
                l2.arg(&yarn.0).arg(&yarn.1).arg(&yarn.2).arg(&yarn.3);
                if hd == 128 {
                    l2.arg(&nkv);
                }
                let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
                if let (true, Some((_, _, _, qq, qd))) = (queries_rounded, q8_room.as_mut()) {
                    l2.arg(&mut *qq).arg(&mut *qd).arg(&hs);
                }
                // SAFETY: q holds b*nh*hd floats, k and v b*kvd, each norm hd; the caches hold cap*kvd
                // values and pos0 + b ≤ cap; hd ≤ 256 was checked at placement; qq and qd, when
                // passed, room for b*nh heads of 128.
                unsafe { l2.launch(cfg) }.map_err(e("qk_rope_store"))?;
            }
            if let Some(lap) = lap {
                lap.wave.stored(lap.i, li);
            }
            if let Some(dir) = dump.as_ref() {
                let w = c.n_head * c.head_dim;
                for t in dump_tiles(prompt_end) {
                    let (lo, hi) = (t.max(pos0), (t + 64).min(prompt_end).min(pos0 + b));
                    if lo < hi {
                        let mut rows = vec![0.0f32; (hi - lo) * w];
                        self.stream.memcpy_dtoh(&q.slice((lo - pos0) * w..(hi - pos0) * w), &mut rows).map_err(e("dump queries"))?;
                        self.stream.synchronize().map_err(e("sync"))?;
                        let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
                        dump_write(&dir.join(format!("q.L{li:02}.p{t:06}.f32")), &bytes, lo != t)?;
                    }
                }
                if pos0 + b == prompt_end {
                    let n = prompt_end * c.n_kv * c.head_dim;
                    for (name, cache) in [("k", &kc[li]), ("v", &vc[li])] {
                        let mut vals = vec![0u16; n];
                        self.stream.memcpy_dtoh(&cache.slice(0..n), &mut vals).map_err(e("dump cache"))?;
                        self.stream.synchronize().map_err(e("sync"))?;
                        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
                        dump_write(&dir.join(format!("{name}.L{li:02}.f16")), &bytes, false)?;
                    }
                    eprintln!("lemur: dumped layer {li}: K and V of {prompt_end} positions, {} query tiles, to {}", dump_tiles(prompt_end).len(), dir.display());
                }
            }
            let trim = if li == last { tail } else { None };
            if flash {
                // The tail's queries: row b - t on, at their own positions, written to att from row 0.
                let (q0, rows_q, pq) = match (trim, &tail_pos) {
                    (Some(t), Some(tp)) => ((b - t) * c.n_head * c.head_dim, t, tp),
                    _ => (0, b, p),
                };
                let qv = q.slice(q0..b * c.n_head * c.head_dim);
                let bi = rows_q as i32;
                if let (true, Some(store), Some([centre_f, keys_f, queries_f, ..]), Some([bias_f, attn3_f, attn6_f, count_f]), Some((_, _, _, qq, qd))) =
                    (stored, store.as_mut(), f.attn_q8.as_ref(), f.attn_q8s.as_ref(), q8_room.as_mut())
                {
                    let heads = rows_q * c.n_head;
                    let fns = stored::Fns { centre: centre_f, keys: keys_f, bias: bias_f, sparse: f.attn_q8f.as_ref() };
                    store.write(&self.stream, &fns, &kc[li], &vc[li], li, pos0, pos0 + b)?;
                    let ns = store.bias(&self.stream, &fns, li, &qv, heads, c.n_head, pos0 + b, scale)?;
                    let (qq_at, qd_at) = if queries_rounded { (q0, q0 / 128) } else { (0, 0) };
                    if !queries_rounded {
                        let (n, hs) = (heads as i32, 1.0f32 / (crate::q4h::HAD as f32).sqrt());
                        let mut l2 = self.stream.launch_builder(queries_f);
                        l2.arg(&qv).arg(&mut *qq).arg(&mut *qd).arg(&n).arg(&hs);
                        // SAFETY: qv holds rows_q*nh heads of 128 floats; qq and qd room for b*nh of them.
                        unsafe { l2.launch(LaunchConfig { grid_dim: ((heads as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("queries_q8"))?;
                    }
                    let (qq, qd) = (qq.slice(qq_at..), qd.slice(qd_at..));
                    let seg = crate::planar_prefill::KEY_SEGMENT as i32;
                    let cfg = LaunchConfig { grid_dim: (nkv as u32, (rows_q * c.n_head / c.n_kv).div_ceil(64) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let whole_f = if self.warp >= 6 { attn6_f } else { attn3_f };
                    // WB11: where the level names a share for this layer and some block lies far of the
                    // chunk's rows, those blocks are read a page at a time.
                    let far = match (crate::planar_prefill::gamma(self.warp, li), f.attn_q8f.as_ref()) {
                        (Some(gamma), Some(sf)) => {
                            store.select(&self.stream, sf, li, &qq, &qd, rows_q, pos0 + b - rows_q, c.n_head, scale, gamma, stored::GROUP_ROWS)?.map(|nblk| (sf, nblk))
                        }
                        _ => None,
                    };
                    let (group, band) = (stored::GROUP_ROWS as i32, crate::planar_prefill::BAND as i32);
                    {
                        let mut l2 = self.stream.launch_builder(far.map_or(whole_f, |(sf, _)| &sf.attn));
                        l2.arg(&mut att).arg(&qq).arg(&qd).arg(store.kq(li)).arg(store.ks(li)).arg(&vc[li]).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                        l2.arg(store.sb()).arg(&seg).arg(&ns);
                        if let (Some((_, nblk)), Some((pk, pks, pv, dm))) = (far.as_ref(), store.pages(li)) {
                            l2.arg(pk).arg(pks).arg(pv).arg(dm).arg(nblk).arg(&group).arg(&band);
                        }
                        // SAFETY: as attn_mma_q8's launch below, its keys the store's bytes and scales for
                        // every position below this chunk's top, with ns segment scores a query head; for
                        // WB11 the store's pages below the chunk's top and a byte a (group, KV head, block).
                        unsafe { l2.launch(cfg) }.map_err(e("attn_mma_q8s"))?;
                    }
                    if store.audit {
                        if let Some((sf, _)) = far {
                            // The same rows with every key read, and the rows far from that counted.
                            let mut whole = store.audit_rows(heads * c.head_dim)?;
                            let mut l2 = self.stream.launch_builder(whole_f);
                            l2.arg(&mut whole).arg(&qq).arg(&qd).arg(store.kq(li)).arg(store.ks(li)).arg(&vc[li]).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                            l2.arg(store.sb()).arg(&seg).arg(&ns);
                            // SAFETY: as the launch above without WB11's arguments; whole holds the rows' outputs.
                            unsafe { l2.launch(cfg) }.map_err(e("attn_mma_q8s"))?;
                            store.off(&self.stream, sf, &att, whole, heads)?;
                        }
                        let n = (heads * c.head_dim) as i32;
                        let mut l2 = self.stream.launch_builder(count_f);
                        l2.arg(&att).arg(&n).arg(store.bad());
                        // SAFETY: att holds the n values the attention just wrote; bad one count.
                        unsafe { l2.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("nonfinite_count"))?;
                    }
                } else if let (Some([centre_f, keys_f, queries_f, attn3_f, attn6_f, vscale_f, vbytes_f, attn9_f, attn10_f]), Some((centre, kq, ks, qq, qd))) = (q8, q8_room.as_mut()) {
                    // Level 6 (W-L6a) takes the softmax's exponentials in integers; level 9 and up
                    // sum u8 P x i8 V below, level 10 with the exponentials first-order.
                    let attn_f = if self.warp >= 6 { attn6_f } else { attn3_f };
                    let pv_f = if self.warp >= 10 { attn10_f } else { attn9_f };
                    let (top, kvd) = ((pos0 + b) as i32, (c.n_kv * c.head_dim) as i32);
                    let heads = (rows_q * c.n_head) as i32;
                    if let Some([centre_carry, _]) = carry_f {
                        let mut l2 = self.stream.launch_builder(centre_carry);
                        l2.arg(&kc[li]).arg(&mut *centre).arg(&mut carry_sums[li]).arg(&from).arg(&top).arg(&kvd);
                        // SAFETY: the cache holds positions 0..top of kvd halves each; centre and the
                        // layer's sums kvd floats; from <= top.
                        unsafe { l2.launch(prep_columns(kvd as usize)) }.map_err(e("key_centre_carry"))?;
                    } else {
                        let mut l2 = self.stream.launch_builder(centre_f);
                        l2.arg(&kc[li]).arg(&mut *centre).arg(&top).arg(&kvd);
                        // SAFETY: the cache holds positions 0..top of kvd halves each; centre kvd floats.
                        unsafe { l2.launch(prep_columns(kvd as usize)) }.map_err(e("key_centre"))?;
                    }
                    let mut l2 = self.stream.launch_builder(keys_f);
                    let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
                    l2.arg(&kc[li]).arg(&*centre).arg(&mut *kq).arg(&mut *ks).arg(&nkv).arg(&hs);
                    // SAFETY: one warp a (position, KV head) below top; kq holds top*kvd bytes, ks
                    // top*nkv floats; hd == 128 here.
                    unsafe { l2.launch(LaunchConfig { grid_dim: (top as u32, c.n_kv as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("keys_q8"))?;
                    // The rounded queries attention reads: the rope's, every row's from row 0, where the
                    // tail's start q0 / 128 heads on; or queries_q8's, of the rows attending only.
                    let (qq_at, qd_at) = if queries_rounded { (q0, q0 / 128) } else { (0, 0) };
                    if !queries_rounded {
                        let mut l2 = self.stream.launch_builder(queries_f);
                        l2.arg(&qv).arg(&mut *qq).arg(&mut *qd).arg(&heads).arg(&hs);
                        // SAFETY: qv holds rows_q*nh heads of 128 floats; qq and qd room for b*nh of them.
                        unsafe { l2.launch(LaunchConfig { grid_dim: ((heads as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("queries_q8"))?;
                    }
                    let (qq, qd) = (qq.slice(qq_at..), qd.slice(qd_at..));
                    let cfg = LaunchConfig { grid_dim: (nkv as u32, (rows_q * c.n_head / c.n_kv).div_ceil(64) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    if let Some((vs, vq)) = pv_room.as_mut() {
                        // Level 9 (W-L9a): the values to i8 a (KV head, dimension), summed with u8 P.
                        if let Some([_, vscale_carry]) = carry_f {
                            let mut l2 = self.stream.launch_builder(vscale_carry);
                            l2.arg(&vc[li]).arg(&mut *vs).arg(&mut carry_maxes[li]).arg(&from).arg(&top).arg(&kvd);
                            // SAFETY: the cache holds positions 0..top of kvd halves each; vs and the
                            // layer's maxima kvd floats; from <= top.
                            unsafe { l2.launch(prep_columns(kvd as usize)) }.map_err(e("vals_scale_carry"))?;
                        } else {
                            let mut l2 = self.stream.launch_builder(vscale_f);
                            l2.arg(&vc[li]).arg(&mut *vs).arg(&top).arg(&kvd);
                            // SAFETY: the cache holds positions 0..top of kvd halves each; vs kvd floats.
                            unsafe { l2.launch(prep_columns(kvd as usize)) }.map_err(e("vals_scale"))?;
                        }
                        let mut l2 = self.stream.launch_builder(vbytes_f);
                        l2.arg(&vc[li]).arg(&*vs).arg(&mut *vq).arg(&top).arg(&nkv);
                        // SAFETY: one block of 128 a (tile, KV head) below top's tiles; vq holds
                        // tiles*64*kvd bytes; hd == 128 here.
                        unsafe { l2.launch(LaunchConfig { grid_dim: ((top as u32).div_ceil(64), c.n_kv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("vals_q8"))?;
                        let mut l2 = self.stream.launch_builder(pv_f);
                        l2.arg(&mut att).arg(&qq).arg(&qd).arg(&*kq).arg(&*ks).arg(&*vq).arg(&*vs).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                        // SAFETY: as level 3's launch below, the values from the bytes and scales just
                        // made for every tile below top.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_mma_q8p"))?;
                    } else {
                        let mut l2 = self.stream.launch_builder(attn_f);
                        l2.arg(&mut att).arg(&qq).arg(&qd).arg(&*kq).arg(&*ks).arg(&vc[li]).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                        // SAFETY: as attn_mma_h's launch below, its scores from the bytes and scales just
                        // made for every position below top and every query head of qv.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_mma_q8"))?;
                    }
                } else {
                    // Over an f16 cache, the prompt attends on the tensor cores.
                    let halves = kv16 && prompt_attn(f.attn_mma.is_some(), self.experts, self.warp) == PromptAttn::MmaHalves;
                    let rows = rows_q * c.n_head / c.n_kv;
                    let groups = rows.div_ceil(64) as u32;
                    let flat = |threads: u32| LaunchConfig { grid_dim: (nkv as u32, groups, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
                    let (kernel, cfg) = match (&f.attn_mma, tensor_attn, &f.attn_mma_hh, halves) {
                        (Some(k), true, _, _) => (k, flat(128)),
                        (_, _, Some(k), true) => (k, hh_launch(k, c.n_kv, rows).map_err(e("attn_mma_hh"))?),
                        _ => (flash_f, flat(256)),
                    };
                    // On the exact int8 path o reads only att's bytes, so the attention writes those
                    // into qx (its q, k and v are done with it) and att is never written.
                    let n_att = rows_q * c.n_head * c.head_dim;
                    if let (Some(k), true) = (&f.attn_mma_q, tensor_attn && f.attn_mma.is_some() && self.rounds(rows_q) && self.reads_only_q8(&l.o) && qx.q.len() >= n_att && qx.d.len() >= n_att / 32) {
                        let mut l2 = self.stream.launch_builder(k);
                        l2.arg(&mut qx.q).arg(&mut qx.d).arg(&qv).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                        // SAFETY: as attn_mma_h's launch below, with qx's rows_q*nh*hd bytes and
                        // rows_q*nh*hd/32 scales, checked above, in att's place.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_mma_hq"))?;
                        att_rounded = true;
                    } else {
                        let mut l2 = self.stream.launch_builder(kernel);
                        l2.arg(&mut att).arg(&qv).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(pq).arg(&scale).arg(&bi);
                        // SAFETY: every position of the chunk was stored above, and attends below its own; qv
                        // holds rows_q*nh*hd floats from row b - rows_q, att b*nh*hd; hd == 128 here.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_flash"))?;
                    }
                }
            }
            for s0 in (0..b).step_by(slice).filter(|_| !flash) {
                let sb = slice.min(b - s0);
                if let Some(ps) = stream {
                    // G25, row z of the verify at position pos0 + z, as decode attends it there.
                    if s0 != 0 {
                        return Err(format!("GPU: G25 attends a verify of {b} rows in one slice, not from row {s0}"));
                    }
                    let cfg = LaunchConfig { grid_dim: (nkv as u32, ps as u32, sb as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let mut l2 = self.stream.launch_builder(stream_f);
                    l2.arg(&mut part).arg(&q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(p).arg(&scale).arg(&ps);
                    // SAFETY: every position of the chunk was stored above, and attends below its own;
                    // an f16 cache, heads of 128 and nh/nkv ≤ 8 (stream_parts); part holds
                    // slice*nh*att_runs(cap) ≥ sb*nh*ps entries of 130; q holds b*nh*128 floats.
                    unsafe { l2.launch(cfg) }.map_err(e("attn_stream_h"))?;
                    let cfg = LaunchConfig { grid_dim: (nh as u32, sb as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let mut l2 = self.stream.launch_builder(&f.attn_stream_combine);
                    l2.arg(&mut att).arg(&part).arg(&ps).arg(&0i32);
                    // SAFETY: part holds sb*nh*ps entries, each written above; att holds b*nh*128 floats.
                    unsafe { l2.launch(cfg) }.map_err(e("attn_stream_combine"))?;
                    continue;
                }
                // The run's K and V in shared memory once for a group of queries where they fit;
                // a larger head attends row by row. Both are attn_partial's arithmetic.
                if tiled {
                    // The rows whose cache is short, then the rest: one run length per launch.
                    let short = ATT_SHORT.saturating_sub(pos0 + s0).min(sb);
                    for (z0, nb, r) in [(s0, short, ATT_RUN_SHORT), (s0 + short, sb - short, ATT_RUN_LONG)] {
                        if nb == 0 {
                            continue;
                        }
                        let groups = (nb * c.n_head / c.n_kv).div_ceil(ROWS_QN) as u32;
                        let ys = (pos0 + z0 + nb).div_ceil(r) as u32;
                        let (z0i, nbi, ri, pzi) = (z0 as i32, nb as i32, r as i32, s0 as i32);
                        let cfg = LaunchConfig { grid_dim: (nkv as u32, ys, groups), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let mut l2 = self.stream.launch_builder(rows_f);
                        l2.arg(&mut part).arg(&q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(p).arg(&scale).arg(&runs);
                        l2.arg(&z0i).arg(&nbi).arg(&ri).arg(&pzi);
                        // SAFETY: every position of the chunk was stored above, and attends below its own;
                        // part holds slice*nh*runs runs of hd+2, rows counted from s0, and ys ≤ runs;
                        // hd ≤ 128 and a multiple of 4 here.
                        unsafe { l2.launch(cfg) }.map_err(e("attn_rows"))?;
                    }
                } else {
                    let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, rows), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    let mut l2 = self.stream.launch_builder(partial_f);
                    l2.arg(&mut part).arg(&q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(p).arg(&scale).arg(&runs);
                    // SAFETY: every position of the chunk was stored above, and attends below its own;
                    // part holds b*nh*runs runs of hd+2 (one slice of b rows); nh/nkv ≤ 8 and hd ≤ 256
                    // were checked at placement.
                    unsafe { l2.launch(cfg) }.map_err(e("attn_partial"))?;
                }
                let zb = s0 as i32;
                let cfg = combine_cfg(nh as usize, sb, hd as usize);
                let mut l2 = self.stream.launch_builder(&self.f.attn_combine);
                l2.arg(&mut att).arg(&part).arg(&hd).arg(&runs).arg(p).arg(&zb);
                // SAFETY: part holds the slice's sb*nh*runs runs, each position's written above; att
                // holds b*nh*hd floats and s0 + sb ≤ b.
                unsafe { l2.launch(cfg) }.map_err(e("attn_combine"))?;
            }
            // The cache is queued for this layer: the other chunk of a wavefront may lock it now.
            drop(sg);
            if let Some(t) = trim {
                // The residual's tail to its first rows, by way of u, which nothing reads until the FFN.
                let dm = c.d_model;
                self.stream.memcpy_dtod(&x.slice((b - t) * dm..b * dm), &mut u.slice_mut(0..t * dm)).map_err(e("tail residual"))?;
                self.stream.memcpy_dtod(&u.slice(0..t * dm), &mut x.slice_mut(0..t * dm)).map_err(e("tail residual"))?;
                live = t;
            }
            let lr = live as u32;
            self.matmul_q(&l.o, &att, &mut h, live, &mut qx, !att_rounded)?;
            let normed = self.add_rmsnorm_rounding(&mut x, &mut h, &l.ffn_norm, d, lr, &mut qx, self.clip_at(li, 1))?;
            match &l.ffn {
                DevFfn::Dense { gate, up, down } => {
                    if self.gate_up_rounded(gate, up, down, &h, live, &mut qx, &mut qg, !normed)? {
                        self.matmul_q(down, &g, &mut h, live, &mut qg, false)?;
                    } else if self.gate_up_swiglu(gate, up, &h, &mut g, live, &mut qx, !normed)? {
                        self.matmul_q(down, &g, &mut h, live, &mut qx, true)?;
                    } else {
                        self.matmul_group(&mut [(gate, &mut g), (up, &mut u)], &h, live, &mut qx, !normed)?;
                        let gated = self.swiglu_rounding(&mut g, &u, live, dff, &mut qx, down)?;
                        self.matmul_q(down, &g, &mut h, live, &mut qx, !gated)?;
                    }
                }
                DevFfn::Moe { router, fix, drop: dropped } => {
                    let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else {
                        return Err(format!("GPU: layer {li} was placed as MoE and the model's is dense"));
                    };
                    self.mat_rows(router, &h, &mut sc, b)?;
                    self.mask_experts(&mut sc, b, ne, dropped.as_ref())?;
                    if m.used != used || m.used > 32 {
                        return Err(format!("GPU: layer {li} chooses {} experts, the chunk's buffers {used} (at most 32)", m.used));
                    }
                    let routes: Vec<Vec<(usize, f32)>> = if let Some(budget) = reroute_budget(self.warp) {
                        // Rerouting reads every row's softmax, so the host routes from the scores.
                        let mut sv = vec![0.0f32; b * ne];
                        self.stream.memcpy_dtoh(&sc.slice(0..b * ne), &mut sv).map_err(e("download scores"))?;
                        self.stream.synchronize().map_err(e("sync"))?;
                        let mut routes: Vec<Vec<(usize, f32)>> = sv.chunks_exact_mut(ne).map(|row| crate::qwen3::route(row, m.used)).collect();
                        crate::qwen3::reroute_tail(&mut routes, &sv, ne, budget, REROUTE_KEEP_GATE);
                        routes
                    } else {
                        // The card routes every row at once, to qwen3::route's bits, and the host reads
                        // back only the choices and their weights.
                        let (ne_i, used_k) = (ne as i32, m.used as i32);
                        let mut lr = self.stream.launch_builder(&self.f.moe_route);
                        lr.arg(&sc).arg(&ne_i).arg(&used_k).arg(&mut route_ids).arg(&mut route_w);
                        let rcfg = LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: (ne * 4) as u32 };
                        // SAFETY: sc holds b rows of ne scores; route_ids and route_w b * used each, used
                        // being every MoE layer's m.used (checked above).
                        unsafe { lr.launch(rcfg) }.map_err(e("moe_route"))?;
                        let (mut ids, mut ws) = (vec![0i32; b * m.used], vec![0.0f32; b * m.used]);
                        self.stream.memcpy_dtoh(&route_ids.slice(0..b * m.used), &mut ids).map_err(e("download routes"))?;
                        self.stream.memcpy_dtoh(&route_w.slice(0..b * m.used), &mut ws).map_err(e("download routes"))?;
                        self.stream.synchronize().map_err(e("sync"))?;
                        ids.chunks_exact(m.used).zip(ws.chunks_exact(m.used)).map(|(i, w)| i.iter().map(|&x| x as usize).zip(w.iter().copied()).collect()).collect()
                    };
                    // Each row's choices, counted and placed in token order; then each expert's rows.
                    let mut cache = self.cache.lock().unwrap();
                    // Experts few rows choose and the card does not hold run on the CPU, in the card's
                    // order, instead of being copied, as many as balance the CPU against the link.
                    let mut rows_of = vec![0usize; ne];
                    for &(ex, _) in routes.iter().flatten() {
                        rows_of[ex] += 1;
                    }
                    // The CPU repeats the card's order only for columns in 128s (matmul_card_order).
                    // The 4-bit gear's copies pass no staging ring (which lays Q8_0 out): they are made
                    // as they are chosen. With room for every record it streams every expert to the
                    // card and keeps it, so none runs on the CPU (whose experts are Q8_0); short of
                    // room, the CPU takes the rarely chosen ones as without it (streams_all).
                    let q4 = cache.q4.is_some();
                    let streams = cache.streams_all();
                    let in_128s = m.expert(0).iter().all(|w| w.cols.is_multiple_of(128));
                    // Under warp the CPU's experts multiply in int8, at int8's price (G04).
                    let price: fn(usize) -> f64 = if self.warp > 0 { cpu_warp_us } else { cpu_us };
                    // A verify is decode for a few tokens at once, so, as in decode, every chosen expert
                    // the card does not hold runs on the CPU rather than being copied for the chunk.
                    // The 4-bit gear with room for every record (see above): none runs on the CPU.
                    let cpu = if !in_128s || streams {
                        vec![false; ne]
                    } else if every {
                        (0..ne).map(|ex| rows_of[ex] > 0 && !cache.mats.contains_key(&(li, ex))).collect()
                    } else {
                        cpu_runs(&rows_of, |ex| cache.mats.contains_key(&(li, ex)), cache.prompt_rows, price)
                    };
                    let mut stage_held = (!q4).then(|| self.stager(m));
                    let mut stage = stage_held.as_mut().and_then(|g| g.as_mut()).and_then(|r| r.as_mut().ok());
                    // The next layer's routing, guessed from this layer's input and queued ahead of
                    // this layer's experts, so its scores are down before the last of them is run.
                    // The next layer is the next that runs (G24), as the loop takes it.
                    let nl = self.next_run(li).unwrap_or(self.layers.len());
                    let next_moe = match (self.layers.get(nl).map(|n| &n.ffn), net.layers.get(nl).map(|n| &n.ffn)) {
                        (Some(DevFfn::Moe { router: nr, .. }), Some(crate::qwen3::Ffn::Moe(nm))) if stage.is_some() => Some((nr, nm)),
                        _ => None,
                    };
                    // The event the guess's download records: with event tracking off (place), the
                    // pinned slice records none of its own, and as_slice() would not wait for it.
                    let mut guessed: Option<CudaEvent> = None;
                    if let Some((nr, _)) = next_moe {
                        if guess.is_none() {
                            guess = Some((z(b * c.d_model)?, z(n.scores)?, self.guess_host(b * ne)?));
                        }
                        let (gh, gs, held) = guess.as_mut().expect("made above");
                        let host = held.as_mut().expect("pinned by guess_host");
                        self.rmsnorm_rows(gh, &x, &self.layers[nl].ffn_norm, d, rows)?;
                        self.mat_rows(nr, gh, gs, b)?;
                        // Into the first b*ne floats of the pinned memory, which may be longer: the
                        // stream's own copy would copy its whole length. The event below says when.
                        let dst = &mut host.as_mut_slice().map_err(e("pinned guess"))?[..b * ne];
                        let view = gs.slice(0..b * ne);
                        let (src, _read) = cudarc::driver::DevicePtr::device_ptr(&view, &self.stream);
                        // SAFETY: dst is pinned host memory of b*ne floats, src b*ne floats on the
                        // card; it is read only after the event recorded below has completed.
                        unsafe { cudarc::driver::result::memcpy_dtoh_async(dst, src, self.stream.cu_stream()) }.map_err(e("download the guess"))?;
                        guessed = Some(self.stream.record_event(None).map_err(e("guess event"))?);
                    }
                    cache.defer = stage.is_some();
                    let mut by: BTreeMap<usize, (Vec<i32>, Vec<f32>)> = BTreeMap::new();
                    for (r, row) in routes.iter().enumerate() {
                        for &(ex, w) in row {
                            if cpu[ex] {
                                // Counted, and left off the card: decode decides whether it earns a copy.
                                cache.count(li, ex);
                                cache.stats.on_cpu += 1;
                            } else {
                                cache.chosen(&self.stream, file, li, ex, m, None)?;
                            }
                            let (rs, ws) = by.entry(ex).or_default();
                            rs.push(r as i32);
                            ws.push(w);
                        }
                    }
                    cache.defer = false;
                    let pending: std::collections::HashSet<(usize, usize)> = cache.pending.drain(..).collect();
                    // Copy the next layer's guessed experts while this layer's run: their VRAM is
                    // allocated on the compute stream, so they are asked for before this layer's
                    // experts are queued, once this layer's own choices have been admitted.
                    if let (Some((_, nm)), Some((_, _, held)), Some(st), Some(ev)) = (next_moe, guess.as_mut(), stage.as_mut(), guessed.as_ref()) {
                        // The host waits for the guess (its norm, router and download) and no more.
                        ev.synchronize().map_err(e("wait for the guess"))?;
                        let mut s = held.as_ref().expect("pinned by guess_host").as_slice().map_err(e("read the guess"))?[..b * ne].to_vec();
                        // A pruned layer's dropped experts are never fetched (G24).
                        nm.mask(&mut s);
                        let held = |ex: usize| cache.mats.contains_key(&(nl, ex));
                        // The next layer's CPU rule only where its loop applies one: columns in 128s.
                        let rule = if nm.expert(0).iter().all(|w| w.cols.is_multiple_of(128)) { cache.prompt_rows } else { None };
                        // A verify's next layer runs every expert the card lacks on the CPU: nothing to fetch.
                        let fetch = if every { Vec::new() } else { prefetch_set(&mut s, ne, nm.used, held, rule, price) };
                        for ex in fetch {
                            cache.prefetch(st, &self.stream, file, nl, ex, nm)?;
                        }
                    }
                    // The CPU's experts run on a thread of their own, their card work on a stream forked
                    // here (it starts after the rows in h), while the card's experts are queued; their
                    // slots are added once the card's are queued, and the sum's order is the slots'.
                    let side = self.stream.fork().map_err(e("fork the CPU experts' stream"))?;
                    let slot_w = std::thread::scope(|scope| -> Result<_, String> {
                    let worker = scope.spawn(|| {
                        cpu_expert_pool().install(|| self.cpu_experts(&side, &by, &cpu, &h, b, m, file))
                    });
                    // Each expert's rows go to their own slots, one per (row, the expert's rank in the
                    // row's route, best first), and moe_reduce sums each row's slots in that order:
                    // decode's order, so a row read in a chunk sums its experts as one read alone
                    // does, whenever each slot is written.
                    debug_assert_eq!(m.used, used, "every MoE layer chooses as many experts");
                    // Each row chooses `used` different experts, so each of its slots is written once,
                    // by a copy: no slot is read before it is written, and none needs zeroing.
                    let slots_buf = &mut slots;
                    let order: Vec<(usize, Vec<i32>, Vec<f32>)> = by.iter().map(|(&ex, (rs, ws))| (ex, rs.clone(), ws.clone())).collect();
                    let mut slot_w = vec![0.0f32; b * used];
                    let mut si_host = Vec::with_capacity(b * used);
                    for (ex, rs, ws) in &order {
                        for (&r, &w) in rs.iter().zip(ws) {
                            let rank = routes[r as usize].iter().position(|&(e, _)| e == *ex).expect("the row chose it");
                            let s = r as usize * used + rank;
                            si_host.push(s as i32);
                            slot_w[s] = w;
                        }
                    }
                    let si_all = self.stream.clone_htod(&si_host).map_err(e("upload slots"))?;
                    let slot_w = self.stream.clone_htod(&slot_w).map_err(e("upload slot weights"))?;
                    let mut starts = Vec::with_capacity(order.len());
                    let mut sum = 0;
                    for (_, rs, _) in &order {
                        starts.push(sum);
                        sum += rs.len();
                    }
                    let ri_all = self.stream.clone_htod(&order.iter().flat_map(|o| o.1.iter().copied()).collect::<Vec<i32>>()).map_err(e("upload rows"))?;
                    // A run of consecutive experts the GEMM serves (on the card, GEMM_MIN rows on, f32
                    // activations) multiplies gate and up in one launch, into g and u, as many rows as
                    // they hold; then each one's down and its sum into moe, in order, as one at a time.
                    // A copied expert is held only while its run is open, RUN_COPIES at most, and a copy
                    // that finds the card full closes the run first: no copy frees an open run's expert.
                    let joinable = |i: usize| !self.int8_prompt() && !cpu[order[i].0] && order[i].1.len() >= GEMM_MIN;
                    let run_cap = n.ff / c.d_ff.max(1);
                    // Staged: the copy stream carries expert i + STAGE_AHEAD while the card runs expert i,
                    // into the VRAM the choices above allocated or into a spare. A run holds its spares
                    // until it is flushed, and records their events then: a spare an open run holds is
                    // never refilled, the run is flushed first.
                    let mut staged: Vec<(Option<usize>, Option<CudaEvent>)> = Vec::with_capacity(order.len());
                    let mut spares_used = 0usize;
                    if let Some(st) = stage.as_mut() {
                        st.ring.copy.join(&self.stream).map_err(e("staging wait"))?;
                    }
                    let arena = cache.arena.clone();
                    let mut run: Vec<(usize, Option<[DevMat; 3]>, Option<usize>)> = Vec::new();
                    // Under warp, the int8 rows of the expert matrix being multiplied.
                    let mut rows_buf: Option<CudaSlice<u8>> = None;
                    let mut run_rows = 0usize;
                    macro_rules! flush {
                        () => {
                            if !run.is_empty() {
                                let ms: Vec<(&[DevMat; 3], usize, usize)> = run
                                    .iter()
                                    .map(|(i, copy, spare)| {
                                        let mats = match (copy, spare) {
                                            (Some(mats), _) => mats,
                                            (None, Some(s)) => &stage.as_ref().expect("a spare is staged").spares[*s].0,
                                            (None, None) => &cache.mats[&(li, order[*i].0)].0,
                                        };
                                        (mats, starts[*i], order[*i].1.len())
                                    })
                                    .collect();
                                self.expert_run(&ms, &h, &ri_all, &si_host, &mut g, &mut u, &mut ey, slots_buf)?;
                                drop(ms);
                                if let Some(st) = stage.as_mut() {
                                    for s in run.iter().filter_map(|r| r.2) {
                                        st.spares[s].1.record(&self.stream).map_err(e("staging event"))?;
                                    }
                                }
                                run.clear();
                                run_rows = 0;
                            }
                        };
                    }
                    for (i, (ex, rs, _)) in order.iter().enumerate() {
                        let (ex, n) = (*ex, rs.len());
                        while stage.is_some() && staged.len() < order.len().min(i + 1 + STAGE_AHEAD) {
                            let x = order[staged.len()].0;
                            let s = spares_used % STAGE_SPARES;
                            if !cpu[x] && !cache.mats.contains_key(&(li, x)) && run.iter().any(|r| r.2 == Some(s)) {
                                flush!();
                            }
                            let st = stage.as_mut().expect("checked above");
                            let next = if let Some(landed) = cache.landed.remove(&(li, x)) {
                                (None, Some(landed))
                            } else if cpu[x] {
                                (None, None)
                            } else {
                                match cache.mats.get_mut(&(li, x)) {
                                    Some((mats, _)) if pending.contains(&(li, x)) => (None, Some(st.ring.fill(file, m.expert(x), mats, arena.as_deref())?)),
                                    Some(_) => (None, None),
                                    None => {
                                        spares_used += 1;
                                        (Some(s), Some(st.fill_spare(file, m.expert(x), s, arena.as_deref())?))
                                    }
                                }
                            };
                            staged.push(next);
                        }
                        if let Some(landed) = staged.get(i).and_then(|t| t.1.as_ref()) {
                            self.stream.wait(landed).map_err(e("staging wait"))?;
                        }
                        let spare_at = staged.get(i).and_then(|t| t.0);
                        if cpu[ex] {
                            continue;
                        }
                        if joinable(i) {
                            if run_rows + n > run_cap {
                                flush!();
                            }
                            let copy = if spare_at.is_some() || cache.mats.contains_key(&(li, ex)) {
                                None
                            } else {
                                if run.iter().filter(|r| r.1.is_some()).count() == RUN_COPIES {
                                    flush!();
                                }
                                match cache.try_upload(&self.stream, file, li, ex, m)? {
                                    Some(mats) => Some(mats),
                                    None => {
                                        flush!();
                                        Some(cache.upload_spare(&self.stream, file, li, ex, m)?)
                                    }
                                }
                            };
                            run.push((i, copy, spare_at));
                            run_rows += n;
                            continue;
                        }
                        flush!();
                        // The int8 rows matmul_expert multiplies through, grown here before this
                        // expert's matrices are borrowed from the cache, so a full card can free its
                        // coldest experts for them (alloc_or_free); matmul_expert then finds them big enough.
                        if n >= GEMM_MIN && self.fast() {
                            let need = m.expert(ex).iter().map(|s| s.rows * s.cols + 4 * s.rows).max().unwrap_or(0);
                            if rows_buf.as_ref().is_none_or(|w| w.len() < need) {
                                rows_buf = None;
                                rows_buf = Some(cache.alloc_or_free(&self.stream, need, "alloc an expert's int8 rows")?);
                            }
                        }
                        let ri = ri_all.slice(starts[i]..starts[i] + n);
                        let si = si_all.slice(starts[i]..starts[i] + n);
                        let grid = (c.d_model as u32).div_ceil(256);
                        let cfg = LaunchConfig { grid_dim: (grid, n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        let spare = stage.as_ref().zip(spare_at).map(|(st, s)| &st.spares[s].0);
                        let copied = if spare.is_some() || cache.mats.contains_key(&(li, ex)) { None } else { Some(cache.upload_spare(&self.stream, file, li, ex, m)?) };
                        let [gm, um, dm] = match (&copied, spare) {
                            (Some(mats), _) => mats,
                            (None, Some(mats)) => mats,
                            (None, None) => &cache.mats[&(li, ex)].0,
                        };
                        let mut l2 = self.stream.launch_builder(&self.f.gather_rows);
                        l2.arg(&mut hg).arg(&h).arg(&ri).arg(&d);
                        // SAFETY: ri holds n row indices below b; h holds b rows of d, hg at least n.
                        unsafe { l2.launch(cfg) }.map_err(e("gather_rows"))?;
                        let rotated = gm.q4h.is_some() && um.q4h.is_some();
                        self.matmul_expert(gm, &hg, &mut g, n, &mut qx, &mut rows_buf)?;
                        self.matmul_expert(um, &hg, &mut u, n, &mut qx, &mut rows_buf)?;
                        self.elementwise(&self.f.swiglu, &mut g, &u, n as i32 * dff)?;
                        self.matmul_expert(dm, &g, &mut ey, n, &mut qx, &mut rows_buf)?;
                        let mut l2 = self.stream.launch_builder(&self.f.scatter_rows);
                        l2.arg(&mut *slots_buf).arg(&ey).arg(&si).arg(&d);
                        // SAFETY: ey holds n rows of d, slots b*used rows of d; si holds n slots below b*used.
                        unsafe { l2.launch(cfg) }.map_err(e("scatter_rows"))?;
                        cache.stats.q4h_runs += rotated as u64;
                        if let (Some(st), Some((Some(s), _))) = (stage.as_mut(), staged.get(i)) {
                            st.spares[*s].1.record(&self.stream).map_err(e("staging event"))?;
                        }
                    }
                    flush!();
                    debug_assert_eq!(run_rows, 0, "the last run is flushed");
                    // While the host waits here, a wavefront's other chunk queues its attention.
                    if cpu.iter().any(|&on| on) && lap.is_some_and(|l| l.wave.others()) {
                        cache.stats.overlapped += 1;
                    }
                    let cpu_ey = worker.join().map_err(|_| "GPU: the CPU experts' thread panicked".to_string())??;
                    if let Some((ev, at)) = cpu_ey {
                        self.stream.join(&side).map_err(e("wait for the CPU experts"))?;
                        for (i, (ex, rs, _)) in order.iter().enumerate().filter(|(_, o)| cpu[o.0]) {
                            let (a, n) = (at[ex], rs.len());
                            let view = ev.slice(a * c.d_model..(a + n) * c.d_model);
                            let si = si_all.slice(starts[i]..starts[i] + n);
                            let cfg = LaunchConfig { grid_dim: ((c.d_model as u32).div_ceil(256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            let mut l2 = self.stream.launch_builder(&self.f.scatter_rows);
                            l2.arg(&mut *slots_buf).arg(&view).arg(&si).arg(&d);
                            // SAFETY: view holds n rows of d, slots b*used rows of d; si holds n slots below b*used.
                            unsafe { l2.launch(cfg) }.map_err(e("scatter_rows"))?;
                        }
                        // ev is freed on side, which the axpys above do not order: side waits for them
                        // first, or the free hands their input to the next allocation while they read.
                        side.join(&self.stream).map_err(e("free the CPU experts' out"))?;
                        drop(ev);
                    }
                    Ok(slot_w)
                    })?;
                    // A prefetched expert of this layer no row chose stays resident: decode may read it.
                    let left: Vec<(usize, usize)> = cache.landed.keys().copied().filter(|&(l, _)| l == li).collect();
                    for k in left {
                        let landed = cache.landed.remove(&k).expect("listed");
                        self.stream.wait(&landed).map_err(e("staging wait"))?;
                    }
                    drop(stage_held);
                    drop(cache);
                    let (used_i, rows_g) = (used as i32, (c.d_model as u32).div_ceil(256));
                    let mut l2 = self.stream.launch_builder(&self.f.moe_reduce);
                    l2.arg(&mut moe).arg(&slots).arg(&slot_w).arg(&d).arg(&used_i);
                    // SAFETY: slots holds b*used rows of d, slot_w b*used weights, moe b rows of d.
                    unsafe { l2.launch(LaunchConfig { grid_dim: (rows_g, b as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("moe_reduce"))?;
                    self.moe_affine(fix.as_ref(), &mut moe, d, b)?;
                    self.stream.memcpy_dtod(&moe.slice(0..b * c.d_model), &mut *h).map_err(e("experts out"))?;
                }
            }
            // The last layer's norm feeds the head, which reads f32.
            rounded = match self.next_run(li) {
                Some(n) => self.add_rmsnorm_rounding(&mut x, &mut h, &self.layers[n].attn_norm, d, lr, &mut qx, self.clip_at(n, 0))?,
                None => self.add_rmsnorm_rows(&mut x, &mut h, &head.norm, d, lr).map(|_| false)?,
            };
        }
        // The head reads the last position's normed state only, or every position's for a verify,
        // one row at a time through decode's matvec and argmax.
        let dm = c.d_model;
        let mut out = Vec::with_capacity(if every { live } else { 1 });
        // The head's buffers are the state's, and a prompt leaves its last chunk's logits there: a
        // wavefront's chunk runs its head only once the chunk before it has ended.
        if let Some(lap) = lap {
            lap.wave.ended(lap.i);
        }
        // Locked from the first row's copy to the last token read.
        let mut guard = self.state.lock().unwrap();
        let State { h: h1, logits, next, am_v, am_i, .. } = guard.as_mut().ok_or("GPU: prefill before begin")?;
        for r in if every { 0 } else { live - 1 }..live {
            self.stream.memcpy_dtod(&h.slice(r * dm..(r + 1) * dm), h1).map_err(e("a row for the head"))?;
            self.matvec(&head.w, h1, logits)?;
            self.argmax(logits, am_v, am_i, next)?;
            let mut t = [0i32; 1];
            self.stream.memcpy_dtoh(&*next, &mut t).map_err(e("download next token"))?;
            self.stream.synchronize().map_err(e("sync"))?;
            out.push(t[0] as u32);
        }
        // Every layer's carry now covers positions 0..pos0 + b, for the prompt's next chunk.
        if carry_f.is_some() {
            if let Some(s) = guard.as_mut() {
                s.carry_top = Some(pos0 + b);
            }
        }
        Ok(out)
    }

    /// Opens a prompt that ends at position `end`, read in chunks, in order, by `prefill` alone: every
    /// chunk attends in int8 or in f16 by the whole prompt (`Gpu::int8_attn_from`), and the warp levels'
    /// key centre and value scales are carried from each chunk to the next rather than walked again
    /// from position 0. `prompt_close` ends it; between the two nothing else may write the cache.
    pub fn prompt_open(&self, end: usize) {
        if let Some(st) = self.state.lock().unwrap().as_mut() {
            st.prompt_end = Some(end);
            st.carry_top = None;
        }
    }

    /// Ends what `prompt_open` began: every chunk after this is a prompt of its own, walked from 0.
    pub fn prompt_close(&self) {
        if let Some(st) = self.state.lock().unwrap().as_mut() {
            st.written = st.written.max(st.prompt_end.unwrap_or(0));
            st.prompt_end = None;
            st.carry_top = None;
        }
    }

    /// `y = m · x` for `b` columns of x, row after row: `matvec`'s arithmetic per column for an F32
    /// matrix, `matmul_f32`'s for Q8_0: a router's activations are never rounded, even under warp,
    /// since a rounded score can choose another expert.
    fn mat_rows(&self, m: &DevMat, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, b: usize) -> Result<(), String> {
        if !m.f32 {
            return self.matmul_f32(m, x, y, b);
        }
        let wpb = 4u32;
        let cfg = LaunchConfig { grid_dim: ((m.rows as u32).div_ceil(wpb), b as u32, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.f32_matvec);
        l.arg(&m.w).arg(x).arg(y).arg(&m.rows).arg(&m.cols);
        // SAFETY: w holds rows*cols floats; x has b*cols floats; y has b*rows.
        unsafe { l.launch(cfg) }.map_err(e("f32_matvec")).map(|_| ())
    }

    /// Whether decode's card runs the experts it holds from its own routing, inside the captured
    /// span (G12): with graphs, for a layer choosing at most MOE_MAX. Its span and its host step
    /// both ask this, so they agree on which choices the card ran.
    fn card_routes(&self, used: usize) -> bool {
        self.moe_graph && self.experts > 0 && used <= MOE_MAX
    }

    /// Write the expert tables of the layers whose residents changed, or of every MoE layer the first
    /// time; called between spans, never inside a capture, so no span reads an evicted expert.
    fn write_tables(&self, st: &mut State, cache: &mut ExpertCache) -> Result<(), String> {
        use cudarc::driver::DevicePtr;
        let layers: Vec<usize> = if st.tables_written {
            std::mem::take(&mut cache.changed).into_iter().collect()
        } else {
            cache.changed.clear();
            (0..self.layers.len()).collect()
        };
        for li in layers {
            if !matches!(self.layers.get(li).map(|l| &l.ffn), Some(DevFfn::Moe { .. })) {
                continue;
            }
            let mut row = vec![0u64; 3 * self.experts];
            let r = cache.routed();
            for ex in 0..self.experts {
                if let Some((ms, _)) = cache.mats.get(&(li, ex)).filter(|(ms, _)| card_routable(ms, r)) {
                    for (j, m) in ms.iter().enumerate() {
                        // Gate and up as rotated rows where that is the layer's format.
                        let w = match (&m.q4h, r) {
                            (Some(q), Routed::Rotated { .. }) if j < 2 => q,
                            _ => &m.w,
                        };
                        let (p, held) = w.device_ptr(&self.stream);
                        row[3 * ex + j] = p;
                        drop(held);
                    }
                }
            }
            self.stream.memcpy_htod(&row, &mut st.tables[li]).map_err(e("write an expert table"))?;
        }
        st.tables_written = true;
        Ok(())
    }

    /// Up to MOE_MAX of layer `li`'s resident Q8_0 experts, each with its slot, run on `x`, each
    /// one's output unweighted into its slot of `slots`: gate and up in one launch into `act`, down
    /// in one. With every one's rotated rows on the card (level 10), gate and up multiply those.
    /// How many ran so.
    fn moe_fused(&self, mats: &HashMap<(usize, usize), ([DevMat; 3], u64)>, li: usize, grp: &[(usize, usize)], x: &CudaSlice<f32>, act: &mut CudaSlice<f32>, slots: &mut CudaSlice<f32>) -> Result<u64, String> {
        use cudarc::driver::DevicePtr;
        let ms: Vec<&[DevMat; 3]> = grp.iter().map(|(ex, _)| &mats[&(li, *ex)].0).collect();
        let (dff, d, n) = (ms[0][0].rows, ms[0][0].cols, grp.len() as i32);
        // A layer's experts are all 4-bit or all Q8_0: the 4-bit gear streams every one of them.
        let q4 = ms[0][0].q4;
        if ms.iter().any(|m| m.iter().any(|x| x.q4 != q4)) {
            return Err(format!("GPU: layer {li}'s experts mix 4-bit and Q8_0 in one launch"));
        }
        // Level 10 (`experts_q4h`): every admitted expert's gate and up carry their rotated rows.
        let q4h = ms.iter().all(|m| m[0].q4h.is_some() && m[1].q4h.is_some());
        if !q4h && ms.iter().any(|m| m[0].only_q4h || m[1].only_q4h) {
            return Err(format!("GPU: layer {li}'s experts mix rotated-only and stored gate and up rows in one launch"));
        }
        let (gate_up, down) = if q4 { (&self.f.q4.moe_gate_up, &self.f.q4.moe_down) } else { (&self.f.moe_gate_up, &self.f.moe_down) };
        let (mut pairs, mut downs, mut a) = (MoePairs { g: [0; MOE_MAX], u: [0; MOE_MAX] }, MoePtrs { w: [0; MOE_MAX] }, MoeSlots { s: [0; MOE_MAX] });
        let mut held = Vec::with_capacity(3 * ms.len());
        for (k, m) in ms.iter().enumerate() {
            let (gw, uw) = match (&m[0].q4h, &m[1].q4h) {
                (Some(g), Some(u)) if q4h => (g, u),
                _ => (&m[0].w, &m[1].w),
            };
            let (pg, sg) = gw.device_ptr(&self.stream);
            let (pu, su) = uw.device_ptr(&self.stream);
            let (pd, sd) = m[2].w.device_ptr(&self.stream);
            (pairs.g[k], pairs.u[k], downs.w[k], a.s[k]) = (pg, pu, pd, grp[k].1 as i32);
            held.extend([sg, su, sd]);
        }
        let wpb = 4u32;
        if q4h {
            let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
            let cfg = LaunchConfig { grid_dim: ((dff as u32).div_ceil(wpb), n as u32, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: d as u32 * 4 };
            let mut l = self.stream.launch_builder(&self.f.moe_gate_up_q4h);
            l.arg(x).arg(&mut *act).arg(&dff).arg(&d).arg(&pairs).arg(&hs);
            // SAFETY: each gate and up is dff rows of d in card_rows' layout, d a multiple of HAD and
            // d*4 bytes within 48 KiB of shared memory (checked by experts_q4h); x has d floats; act
            // holds MOE_MAX*dff.
            unsafe { l.launch(cfg) }.map_err(e("moe_gate_up_q4h"))?;
        } else {
            let cfg = LaunchConfig { grid_dim: ((dff as u32).div_ceil(wpb), n as u32, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
            let mut l = self.stream.launch_builder(gate_up);
            l.arg(x).arg(&mut *act).arg(&dff).arg(&d).arg(&pairs);
            // SAFETY: each gate and up holds dff rows of d as Q8_0 (or Q4_0, all alike: checked
            // above); x has d floats; act holds MOE_MAX*dff.
            unsafe { l.launch(cfg) }.map_err(e("moe_gate_up"))?;
        }
        let cfg = LaunchConfig { grid_dim: ((d as u32).div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(down);
        l.arg(&*act).arg(&mut *slots).arg(&d).arg(&dff).arg(&n).arg(&downs).arg(&a);
        // SAFETY: each down holds d rows of dff as Q8_0 (or Q4_0, all alike: checked above); act holds
        // n rows of dff; slots holds a row of d for every slot index in a.
        unsafe { l.launch(cfg) }.map_err(e("moe_down"))?;
        drop(held);
        Ok(if q4h { grp.len() as u64 } else { 0 })
    }

    /// A decoded token's experts the card does not hold, each `(expert, slot)`, run on `hv` (h on the
    /// host) with their output unweighted into its slot of `slots`. `gu` holds, for each, what
    /// [`decode_gate_up`] returned, computed while the card's experts were being launched. Q8_0
    /// experts with columns in 128s run in the card's arithmetic: gate and up in q8_0's warp order,
    /// swiglu on the card (its exp is the card's own) in `cg` and `cu` on stream `side`, down in warp
    /// order; so the slot holds the bits the card would have written. Any other runs in the CPU's own
    /// arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn decode_cpu_experts(&self, side: &Arc<CudaStream>, on_cpu: &[(usize, usize)], gu: Vec<Option<(Vec<f32>, Vec<f32>)>>, hv: &[f32], m: &crate::qwen3::Moe, file: &[u8], slots: &mut CudaSlice<f32>, cg: &mut CudaSlice<f32>, cu: &mut CudaSlice<f32>) -> Result<(u64, u64), String> {
        use rayon::prelude::*;
        let d = self.cfg.d_model;
        let mut card: Vec<(usize, usize)> = Vec::new();
        let mut gv = Vec::new();
        let mut uv = Vec::new();
        let (mut waits, mut uploads) = (0u64, 0u64);
        // Every output, in the order of `outs`, goes to the card in one upload and from there to its slot.
        let mut outs: Vec<usize> = Vec::new();
        let mut ev: Vec<f32> = Vec::new();
        for (&(ex, slot), got) in on_cpu.iter().zip(gu) {
            match got {
                Some((g, u)) => {
                    card.push((ex, slot));
                    gv.extend_from_slice(&g);
                    uv.extend_from_slice(&u);
                }
                None => {
                    let mut y = vec![0.0f32; d];
                    crate::qwen3::experts_ffn(file, m, self.cfg.d_ff, hv, &[(ex, 1.0)], &mut y);
                    outs.push(slot);
                    ev.extend_from_slice(&y);
                }
            }
        }
        if !card.is_empty() {
            let on_card = &card[..];
            let (n, ff) = (on_card.len(), m.expert(on_card[0].0)[0].rows);
            let nf = n * ff;
            let mat = |w: crate::qwen3::Mat| &file[w.offset..w.offset + w.bytes()];
            // Gate then up, one upload into cg; up moves to cu on the card, so swiglu reads two buffers.
            gv.extend_from_slice(&uv);
            side.memcpy_htod(&gv, &mut cg.slice_mut(0..2 * nf)).map_err(e("upload gate and up"))?;
            side.memcpy_dtod(&cg.slice(nf..2 * nf), &mut cu.slice_mut(0..nf)).map_err(e("up to its buffer"))?;
            uploads += 1;
            let nfi = nf as i32;
            let mut l = side.launch_builder(&self.f.swiglu);
            l.arg(&mut *cg).arg(&*cu).arg(&nfi);
            // SAFETY: cg holds 2*n*ff floats and cu at least n*ff; swiglu reads and writes the first n*ff of each.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("swiglu"))?;
            gv.truncate(nf);
            side.memcpy_dtoh(&cg.slice(0..nf), &mut gv).map_err(e("download act"))?;
            side.synchronize().map_err(e("sync"))?;
            waits += 1;
            let at = ev.len();
            ev.resize(at + n * d, 0.0);
            on_card.par_iter().zip(gv.par_chunks(ff).zip(ev[at..].par_chunks_mut(d))).for_each(|(&(ex, _), (a, o))| {
                let dm = m.expert(ex)[2];
                crate::quant::matmul_card_order(mat(dm), dm.rows, dm.cols, a, 1, o);
            });
            outs.extend(on_card.iter().map(|&(_, slot)| slot));
        }
        if outs.is_empty() {
            return Ok((waits, uploads));
        }
        // cu is free: side was waited for above, and the next layer reuses it only after this
        // stream's next wait, which follows these copies.
        self.stream.memcpy_htod(&ev, &mut cu.slice_mut(0..outs.len() * d)).map_err(e("upload expert outs"))?;
        uploads += 1;
        for (i, &slot) in outs.iter().enumerate() {
            self.stream.memcpy_dtod(&cu.slice(i * d..(i + 1) * d), &mut slots.slice_mut(slot * d..(slot + 1) * d)).map_err(e("expert out to its slot"))?;
        }
        Ok((waits, uploads))
    }

    /// The experts `cpu` marks, over their rows of `h` (`b` rows), in the card's arithmetic: gate and
    /// up on the CPU in q8_0_matmul's order, swiglu on the card (its exp is the card's own), down on
    /// the CPU. Their outputs on the card, one block of rows an expert, and where each expert's
    /// block starts; None when `cpu` marks none of `by`'s experts. Its card work is on stream `s`,
    /// and only `s` is waited for. Under --warp gate, up and down take `quant::matmul_expert` at
    /// `qwen3::cpu_warp_level`: int8 blocks from level 1 at every level, NOT the card's bits.
    #[allow(clippy::too_many_arguments)]
    fn cpu_experts(&self, s: &Arc<CudaStream>, by: &BTreeMap<usize, (Vec<i32>, Vec<f32>)>, cpu: &[bool], h: &CudaSlice<f32>, b: usize, m: &crate::qwen3::Moe, file: &[u8]) -> Result<Option<CpuExpertsOut>, String> {
        let experts: Vec<usize> = by.keys().copied().filter(|&ex| cpu[ex]).collect();
        let Some(&first) = experts.first() else { return Ok(None) };
        let d = self.cfg.d_model;
        let ff = m.expert(first)[0].rows;
        let mut hv = vec![0.0f32; b * d];
        s.memcpy_dtoh(&h.slice(0..b * d), &mut hv).map_err(e("download rows"))?;
        s.synchronize().map_err(e("sync"))?;
        use rayon::prelude::*;
        /// `v` cut into consecutive blocks of the given lengths.
        fn blocks_of(mut v: &mut [f32], lens: impl Iterator<Item = usize>) -> Vec<&mut [f32]> {
            lens.map(|len| {
                let (block, rest) = std::mem::take(&mut v).split_at_mut(len);
                v = rest;
                block
            })
            .collect()
        }
        let ns: Vec<usize> = experts.iter().map(|ex| by[ex].0.len()).collect();
        let total: usize = ns.iter().sum();
        let (mut gv, mut uv) = (vec![0.0f32; total * ff], vec![0.0f32; total * ff]);
        let mut at = HashMap::new();
        let mut next = 0;
        for (&ex, &n) in experts.iter().zip(&ns) {
            at.insert(ex, next);
            next += n;
        }
        // Every expert's gate and up in one parallel region rather than two regions an expert: each
        // matmul is the same call on the same rows, so the values are the same, only their order of
        // running changes.
        // Strict: the card's order. --warp: int8 blocks from level 1 at every level, falling back
        // where the CPU lacks their instructions (`quant::matmul_expert`).
        let level = crate::qwen3::cpu_warp_level();
        let mm = |w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]| crate::quant::matmul_expert(level, w, rows, cols, x, n, y);
        let (gb, ub) = (blocks_of(&mut gv, ns.iter().map(|n| n * ff)), blocks_of(&mut uv, ns.iter().map(|n| n * ff)));
        experts.par_iter().zip(&ns).zip(gb.into_par_iter().zip(ub)).for_each(|((&ex, &n), (g, u))| {
            let x: Vec<f32> = by[&ex].0.iter().flat_map(|&r| hv[r as usize * d..(r as usize + 1) * d].iter().copied()).collect();
            let [gm, um, _] = m.expert(ex);
            rayon::join(|| mm(&file[gm.offset..gm.offset + gm.bytes()], gm.rows, gm.cols, &x, n, g), || mm(&file[um.offset..um.offset + um.bytes()], um.rows, um.cols, &x, n, u));
        });
        let mut gd = s.clone_htod(&gv).map_err(e("upload gate"))?;
        let ud = s.clone_htod(&uv).map_err(e("upload up"))?;
        let nf = (total * ff) as i32;
        let mut l = s.launch_builder(&self.f.swiglu);
        l.arg(&mut gd).arg(&ud).arg(&nf);
        // SAFETY: gd and ud each hold total*ff floats.
        unsafe { l.launch(LaunchConfig { grid_dim: ((nf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("swiglu"))?;
        s.memcpy_dtoh(&gd, &mut gv).map_err(e("download act"))?;
        s.synchronize().map_err(e("sync"))?;
        let mut ev = vec![0.0f32; total * d];
        // Every expert's down in one parallel region, as gate and up above.
        let eb = blocks_of(&mut ev, ns.iter().map(|n| n * d));
        experts.par_iter().zip(&ns).zip(eb).for_each(|((&ex, &n), o)| {
            let s = at[&ex];
            let dm = m.expert(ex)[2];
            mm(&file[dm.offset..dm.offset + dm.bytes()], dm.rows, dm.cols, &gv[s * ff..(s + n) * ff], n, o);
        });
        Ok(Some((s.clone_htod(&ev).map_err(e("upload expert out"))?, at)))
    }

    /// A run of experts, each `(mats, start, n)`: its n rows of x are `ri_all[start..start + n]`.
    /// Gate and up for the whole run in one launch into g and u, swiglu over them, every expert's down
    /// from its slice of g in a second launch into ey, then one scatter of ey to out's rows
    /// `si_host[start..start + n]`, expert by expert (its slots); each expert's arithmetic is the
    /// one-at-a-time path's. Four launches a run, whatever its length.
    #[allow(clippy::too_many_arguments)]
    fn expert_run(
        &self,
        run: &[(&[DevMat; 3], usize, usize)],
        x: &CudaSlice<f32>,
        ri_all: &CudaSlice<i32>,
        si_host: &[i32],
        g: &mut CudaSlice<f32>,
        u: &mut CudaSlice<f32>,
        ey: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), String> {
        use cudarc::driver::DevicePtr;
        // Rotated experts come only with warp, whose prompt multiplies each expert alone
        // (matmul_expert); a fused run reads .w, which such an expert's gate and up do not hold.
        if run.iter().any(|r| r.0[0].only_q4h || r.0[1].only_q4h) {
            return Err("GPU: a fused run of experts would read rotated-only gate and up rows as Q4_0".into());
        }
        let (fr, dm) = (run[0].0[0].rows as usize, self.cfg.d_model);
        let d = dm as i32;
        let total: usize = run.iter().map(|r| r.2).sum();
        let mut jobs: Vec<i64> = Vec::with_capacity(8 * run.len());
        let (mut off, mut tiles) = (0usize, 0usize);
        {
            let mut held = Vec::with_capacity(2 * run.len() + 3);
            let (pr, sr) = ri_all.device_ptr(&self.stream);
            let (pg, sg) = g.device_ptr(&self.stream);
            let (pu, su) = u.device_ptr(&self.stream);
            held.extend([sr, sg, su]);
            for (mats, start, n) in run {
                let (pw, s1) = mats[0].w.device_ptr(&self.stream);
                let (pv, s2) = mats[1].w.device_ptr(&self.stream);
                held.extend([s1, s2]);
                let byte = |base: u64, floats: usize| (base + 4 * floats as u64) as i64;
                jobs.extend([pw as i64, pv as i64, byte(pr, *start), byte(pg, off * fr), byte(pu, off * fr), *n as i64, tiles as i64, 0]);
                off += n;
                tiles += 2 * fr.div_ceil(64) * n.div_ceil(64);
            }
            let jd = self.stream.clone_htod(&jobs).map_err(e("upload expert jobs"))?;
            let (fr32, nj) = (fr as i32, run.len() as i32);
            // A run's experts are all 4-bit or all Q8_0, as a layer's are (moe_fused).
            let q4 = run[0].0[0].q4;
            if run.iter().any(|r| r.0[0].q4 != q4 || r.0[1].q4 != q4) {
                return Err("GPU: a run of experts mixes 4-bit and Q8_0".into());
            }
            let mut l = self.stream.launch_builder(if q4 { &self.f.q4.gemm_experts } else { &self.f.gemm_experts });
            l.arg(x).arg(&d).arg(&fr32).arg(&jd).arg(&nj);
            // SAFETY: every job's gate and up hold fr rows of d as Q8_0, its row indices n entries
            // below b; the run's total*fr floats fit g and u (the caller's run_cap); x holds b rows
            // of d; the grid is the jobs' tiles.
            unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("q8_0_gemm_experts"))?;
            drop(held);
        }
        self.elementwise(&self.f.swiglu, g, u, (total * fr) as i32)?;
        // Every expert's down in one launch, from its rows of g into its rows of ey, each tile
        // q8_0_gemm's over those rows: the bits of each expert's own down.
        let dr = run[0].0[2].rows as usize;
        {
            let mut jobs: Vec<i64> = Vec::with_capacity(6 * run.len());
            let (mut off, mut tiles) = (0usize, 0usize);
            let mut held = Vec::with_capacity(run.len() + 2);
            let (pg, sg) = g.device_ptr(&self.stream);
            let (py, sy) = ey.device_ptr(&self.stream);
            held.extend([sg, sy]);
            for (mats, _, n) in run {
                let (pw, s1) = mats[2].w.device_ptr(&self.stream);
                held.push(s1);
                let byte = |base: u64, floats: usize| (base + 4 * floats as u64) as i64;
                jobs.extend([pw as i64, byte(pg, off * fr), byte(py, off * dr), *n as i64, tiles as i64, 0]);
                off += n;
                tiles += dr.div_ceil(64) * n.div_ceil(64);
            }
            let jd = self.stream.clone_htod(&jobs).map_err(e("upload expert jobs"))?;
            let (fr32, dr32, nj) = (fr as i32, dr as i32, run.len() as i32);
            // A run's experts are all 4-bit or all Q8_0, checked with gate and up above.
            let q4 = run[0].0[2].q4;
            let mut l = self.stream.launch_builder(if q4 { &self.f.q4.gemm_experts_down } else { &self.f.gemm_experts_down });
            l.arg(&fr32).arg(&dr32).arg(&jd).arg(&nj);
            // SAFETY: every job's down holds dr rows of fr as Q8_0; its x is n*fr floats of g (total*fr,
            // written above) and its y n*dr floats of ey, which holds the caller's run_cap ≥ total rows
            // of d = dr; the grid is the jobs' tiles.
            unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("q8_0_gemm_experts_down"))?;
            drop(held);
        }
        // One scatter for the run: its rows of ey, in run order, to their slots.
        let si: Vec<i32> = run.iter().flat_map(|(_, start, n)| si_host[*start..*start + *n].iter().copied()).collect();
        let si = self.stream.clone_htod(&si).map_err(e("upload run slots"))?;
        let cfg = LaunchConfig { grid_dim: ((dm as u32).div_ceil(256), total as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.scatter_rows);
        l.arg(&mut *out).arg(&*ey).arg(&si).arg(&d);
        // SAFETY: ey holds total rows of d, out b*used rows of d; si holds total slots below b*used.
        unsafe { l.launch(cfg) }.map_err(e("scatter_rows"))?;
        Ok(())
    }

    /// G09's LDA on `rows` rows of `n` in `y`, where the layer has one: `y = a ⊙ y + b`.
    fn moe_affine(&self, fix: Option<&(CudaSlice<f32>, CudaSlice<f32>)>, y: &mut CudaSlice<f32>, n: i32, rows: usize) -> Result<(), String> {
        let Some((a, b)) = fix else { return Ok(()) };
        let mut l = self.stream.launch_builder(&self.f.moe_affine);
        l.arg(y).arg(a).arg(b).arg(&n);
        // SAFETY: y holds at least rows rows of n; a and b hold n each, the layer's d_model.
        unsafe { l.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), rows as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("moe_affine"))?;
        Ok(())
    }

    /// G24: set `drop`'s experts to -inf in each of `rows` rows of `scores` (`ne` each); nothing
    /// without a `drop`.
    fn mask_experts(&self, scores: &mut CudaSlice<f32>, rows: usize, ne: usize, drop: Option<&CudaSlice<i32>>) -> Result<(), String> {
        let Some(d) = drop else { return Ok(()) };
        let (ne_i, nd) = (ne as i32, d.len() as i32);
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(&self.f.mask_experts);
        l.arg(scores).arg(&ne_i).arg(d).arg(&nd);
        // SAFETY: scores holds rows * ne floats, and every index in d is below ne (Qwen3::prune).
        unsafe { l.launch(cfg) }.map_err(e("mask_experts")).map(|_| ())
    }

    fn elementwise(&self, f: &CudaFunction, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>, n: i32) -> Result<(), String> {
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = self.stream.launch_builder(f);
        l.arg(a).arg(b).arg(&n);
        // SAFETY: a and b each hold n floats.
        unsafe { l.launch(cfg) }.map_err(e("elementwise")).map(|_| ())
    }

    /// Once a prompt, at its first chunk of `b` rows at `pos0`: the KV its whole length maps and a
    /// chunk's scratch (two, with `wave`: a wavefront's chunks run two at once) are counted against
    /// what the card has free, and the experts' budget is cut to the rest, the coldest going if they
    /// hold more. A card with room for both changes nothing. Under a wavefront the other chunk's
    /// arena is also what a spare copy leaves free ([`ExpertCache::keep_floor`]).
    fn prompt_room(&self, st: &State, pos0: usize, b: usize, used: usize, every: bool, wave: bool) -> Result<(), String> {
        let mut c = self.cache.lock().unwrap();
        let Some(rows) = c.prompt_rows.filter(|_| c.room_due) else { return Ok(()) };
        c.room_due = false;
        let kv: usize = if st.lazy {
            let bytes = 2 * (pos0 + rows).min(st.cap) * self.cfg.n_kv * self.cfg.head_dim;
            st.regions.iter().map(|r| r.unmapped_bytes(0, bytes)).sum()
        } else {
            0
        };
        let n = ChunkFloats::of_rows(&self.cfg, self.experts, used, b, st.cap, !every);
        let (_, _, arena) = self.chunk_layout(&n, b, used);
        // WB10: the stored keys the prompt's first chunk allocates for its whole length, as its
        // attention will ask for them.
        let end = st.prompt_end.unwrap_or(pos0 + rows).max(pos0 + b);
        let keys = if n.flash && st.stored.is_none() && st.stored_refused.is_none() && self.stored_keys(st.kv16, end) {
            stored::Store::bytes(self.layers.len(), end, self.cfg.n_kv, self.sparse_prompt_here(st.kv16))
        } else {
            0
        };
        c.wave_arena = if wave { arena as u64 } else { 0 };
        c.prompt_room(&self.stream, prompt_need(kv as u64, arena as u64, keys, wave))
    }

    /// O-41: a lazily mapped cache holds positions `0..end`: the segments under them not mapped yet
    /// are, after the coldest experts have given back their share of the budget's loan.
    fn kv_grow(&self, st: &mut State, end: usize) -> Result<(), String> {
        // A planar cache (WB04) is where decode stores and reads: the f16 it replaced stays unmapped.
        if !st.lazy || st.planar.is_some() {
            return Ok(());
        }
        let bytes = 2 * end.min(st.cap) * self.cfg.n_kv * self.cfg.head_dim;
        let need: usize = st.regions.iter().map(|r| r.unmapped_bytes(0, bytes)).sum();
        if need == 0 {
            return Ok(());
        }
        let mapped: usize = st.regions.iter().map(|r| r.mapped_bytes()).sum();
        {
            let mut c = self.cache.lock().unwrap();
            c.stats.kv_maps += 1;
            let left = c.kv_fit.saturating_sub((mapped + need) as u64);
            if c.kv_give_back(left) > 0 {
                // The frees are stream-ordered: the memory is the driver's again after a sync.
                self.stream.synchronize().map_err(e("sync after the KV's experts"))?;
            }
        }
        st.regions.iter_mut().try_for_each(|r| r.map_bytes(0, bytes))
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
        self.kv_grow(st, pos + 1)?;
        let t_token = std::time::Instant::now();
        let mut clock = false;
        self.stream.memcpy_htod(x, &mut st.x).map_err(e("upload x"))?;
        self.stream.memcpy_htod(&[pos as i32], &mut st.pos).map_err(e("upload position"))?;
        // BS-14: the slot of a tile this position completes is mapped before decode packs it there.
        // A pack that freed f16 mapped every slot to the run's end; one that freed none left the f16
        // whole, so a slot the card has no room for ends the packing and decode reads the f16.
        if !st.kv_slots.is_empty() && (pos + 1) % crate::kv_pack::TILE_ROWS == 0 {
            let t = (pos + 1) / crate::kv_pack::TILE_ROWS - 1;
            let at = |t: usize| t * c.n_kv * crate::kv_pack::SLOT_BYTES;
            if let Err(why) = st.kv_slots.iter_mut().try_for_each(|r| r.map_bytes(at(t), at(t + 1))) {
                if st.kv_stats.freed_bytes > 0 {
                    return Err(why);
                }
                self.drop_slots(st);
            }
        }
        let head = self.head.as_ref().filter(|_| self.layers.len() == c.n_layer);
        if self.experts == 0 {
            // A dense forward has no host step inside it: capture it once, then replay it each token,
            // one launch for every kernel of every layer. Any per-token host decision in the captured
            // decode loop freezes at its first value: per-token state lives on the card.
            if st.graph.is_none() {
                may_capture()?;
                let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
                self.stream.begin_capture(mode).map_err(e("begin capture"))?;
                let body = self.layers_on(st, net, file);
                let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).map_err(e("end capture"));
                body?;
                st.graph = Some(Graph(graph?.ok_or("GPU: the captured forward was empty")?));
            }
            st.graph.as_ref().expect("captured above").0.launch().map_err(e("launch forward"))?;
        } else {
            {
                let mut cache = self.cache.lock().unwrap();
                cache.left = st.cap - pos;
                if cache.prompt_rows.is_none() && cache.at_decode.is_some() {
                    cache.decode_token();
                    cache.warm_land(&self.stream)?;
                    clock = decode_clock();
                }
            }
            if clock {
                CLOCK.with(|c| *c.borrow_mut() = Some(Vec::new()));
            }
            let body = self.layers_on(st, net, file);
            if body.is_err() {
                CLOCK.with(|c| c.borrow_mut().take());
            }
            body?;
        }
        let next = if head.is_some() {
            Some(self.download_next(st)?)
        } else {
            self.stream.memcpy_dtoh(&st.x, x).map_err(e("download x"))?;
            self.stream.synchronize().map_err(e("sync"))?;
            None
        };
        if clock {
            self.clock_close(t_token)?;
        }
        Ok(next)
    }

    /// Close a clocked decode token begun at `t`: its card events, read now that the token's work is
    /// done, and its wall, into the stats.
    fn clock_close(&self, t: std::time::Instant) -> Result<(), String> {
        let wall = t.elapsed().as_nanos() as u64;
        let marks = CLOCK.with(|c| c.borrow_mut().take()).unwrap_or_default();
        let mut ns = [0u64; 4];
        for (a, b, what) in &marks {
            ns[*what] += (f64::from(a.elapsed_ms(b).map_err(e("clock elapsed"))?) * 1e6) as u64;
        }
        let mut c = self.cache.lock().unwrap();
        c.stats.clock_tokens += 1;
        c.stats.clock_wall_ns += wall;
        c.stats.clock_span_ns += ns[CLOCK_SPAN];
        c.stats.clock_attn_ns += ns[CLOCK_ATTN];
        c.stats.clock_card_span_ns += ns[CLOCK_CARD_SPAN];
        c.stats.clock_card_host_ns += ns[CLOCK_CARD_HOST];
        Ok(())
    }

    /// A timing event on the compute stream while a decode token is clocked; None otherwise.
    fn clock_mark(&self) -> Result<Option<CudaEvent>, String> {
        if !clocking() {
            return Ok(None);
        }
        self.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map(Some).map_err(e("clock event"))
    }

    /// Queue every placed layer, and the head when it is placed with every layer, on the stream. The
    /// position is read from `st.pos` on the device; nothing here depends on it.
    fn layers_on(&self, st: &mut State, net: &Qwen3, file: &[u8]) -> Result<(), String> {
        // A token is cut where the host chooses where a MoE layer's experts run; the spans between
        // the cuts are the card's alone, so with moe_graph each is captured once and replayed. Any
        // per-token host decision inside a captured span freezes at its first value.
        let graphs = self.moe_graph && self.experts > 0;
        let capture = graphs && !clocking();
        let mut after = None;
        if graphs {
            self.write_tables(st, &mut self.cache.lock().unwrap())?;
        }
        for s in 0.. {
            let stop = if capture {
                if st.spans.len() == s {
                    may_capture()?;
                    let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
                    self.stream.begin_capture(mode).map_err(e("begin capture"))?;
                    let body = self.span_on(st, net, after);
                    let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0)).map_err(e("end capture"));
                    let stop = body?;
                    st.spans.push((Graph(graph?.ok_or("GPU: a captured decode span was empty")?), stop));
                }
                let (graph, stop) = &st.spans[s];
                graph.0.launch().map_err(e("launch decode span"))?;
                *stop
            } else {
                self.span_on(st, net, after)?
            };
            match stop {
                Some(li) => {
                    {
                        // The span is on the card: stage the next warm copies while it runs.
                        let mut c = self.cache.lock().unwrap();
                        if c.prompt_rows.is_none() && c.at_decode.is_some() {
                            let n = WARM_PER_STOP.min(warm_per_token().saturating_sub(c.warm_this_token));
                            c.warm_issue(&self.stream, file, net, n)?;
                        }
                    }
                    self.moe_host_on(st, net, file, li)?;
                    if graphs {
                        self.write_tables(st, &mut self.cache.lock().unwrap())?;
                    }
                    after = Some(li);
                }
                None => {
                    // The token's last span is on the card: the rest of this token's warm copies.
                    let mut c = self.cache.lock().unwrap();
                    if c.prompt_rows.is_none() && c.at_decode.is_some() {
                        let n = warm_per_token().saturating_sub(c.warm_this_token);
                        c.warm_issue(&self.stream, file, net, n)?;
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    /// Queue the kernels from just after the host's step at MoE layer `after` (from the first layer
    /// when None) up to and including the next MoE layer's routing, whose index it returns; or to
    /// the end, the head included, returning None. Nothing here reads the host, so it can be captured.
    fn span_on(&self, st: &mut State, net: &Qwen3, after: Option<usize>) -> Result<Option<usize>, String> {
        let c = &self.cfg;
        let (d, dff, hd, nh, nkv) = (c.d_model as i32, c.d_ff as i32, c.head_dim as i32, c.n_head as i32, c.n_kv as i32);
        let runs = att_runs(st.cap) as i32;
        let (store_f, partial_f) = if st.kv16 { (&self.f.qk_rope_store_h, self.partial_h()) } else { (&self.f.qk_rope_store, &self.f.attn_partial) };
        let stream = self.stream_parts(st).map(|p| p as i32);
        let stream_f = self.stream_kernel(st);
        let tcap = st.cap.div_ceil(crate::kv_pack::TILE_ROWS);
        let State { x: dx, h, q, k, v, att, g, u, logits, scores, ey, slots, slot_w, route_ids, tables, part, kc, vc, pos: p, next, am_v, am_i, planar, slot_views, packed_dev, kept, .. } = st;
        // BS-14: decode reads packed tiles from their slots wherever there are slots to read, and
        // packs each tile it fills (kv_pack_fill).
        let hp = !slot_views.is_empty();
        let nl = self.layers.len();
        let first = self.first_run();
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let yarn = yarn_args(c.yarn.as_ref());
        let head = self.head.as_ref().filter(|_| self.layers.len() == c.n_layer);
        let span0 = self.clock_mark()?;
        let start = match after {
            // The MoE layer's slots, filled by the host's step, summed in rank order; then its residual.
            Some(li) => {
                let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else {
                    return Err(format!("GPU: layer {li} was placed as MoE and the model's is dense"));
                };
                let used_i = m.used as i32;
                let mut l2 = self.stream.launch_builder(&self.f.moe_reduce);
                l2.arg(&mut *h).arg(&*slots).arg(&*slot_w).arg(&d).arg(&used_i);
                // SAFETY: slots holds used rows of d, slot_w used weights, h one row of d.
                unsafe { l2.launch(LaunchConfig { grid_dim: ((d as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("moe_reduce"))?;
                let fix = match &self.layers[li].ffn {
                    DevFfn::Moe { fix, .. } => fix.as_ref(),
                    DevFfn::Dense { .. } => None,
                };
                self.moe_affine(fix, h, d, 1)?;
                self.after_layer(dx, h, li, head)?;
                li + 1
            }
            // Each residual add is folded into the norm after it; the first layer's norm has none before it.
            // The first layer that runs (G24: past a dropped first layer).
            None => {
                if let Some(l0) = self.first_run().map(|f| &self.layers[f]) {
                    self.rmsnorm(h, dx, &l0.attn_norm, d)?;
                }
                0
            }
        };
        // G24: the dropped layer is skipped, and after_layer hands on to the next that runs.
        for (li, l) in self.layers.iter().enumerate().skip(start).filter(|(li, _)| self.runs(*li)) {
            self.matvec_group(h, &mut [(&l.q, &mut *q), (&l.k, &mut *k), (&l.v, &mut *v)])?;
            let attn0 = self.clock_mark()?;
            if let Some(pl) = planar.as_mut() {
                // WB04: the position goes into the planes, and attention reads them.
                pl.step(self, li, l, q, k, v, att, part, p)?;
            } else {
                let cfg = LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
                let (kcl, vcl) = (&mut kc[li], &mut vc[li]);
                let mut b = self.stream.launch_builder(store_f);
                b.arg(&mut *q).arg(&mut *k).arg(&*v).arg(&l.q_norm).arg(&l.k_norm).arg(kcl).arg(vcl);
                b.arg(&nh).arg(&hd).arg(&*p).arg(&c.rope_theta).arg(&c.eps);
                b.arg(&yarn.0).arg(&yarn.1).arg(&yarn.2).arg(&yarn.3);
                // SAFETY: q holds nh*hd floats, k and v nkv*hd = kvd, each norm hd; the caches hold
                // cap*kvd values and the position is below cap; hd ≤ 256 was checked at placement.
                unsafe { b.launch(cfg) }.map_err(e("qk_rope_store"))?;
            }
            if planar.is_some() {
            } else if let Some(ps) = stream {
                // G25: P splits a KV head, each one streaming block; then one combine in split order.
                let cfg = LaunchConfig { grid_dim: (nkv as u32, ps as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(stream_f);
                b.arg(&mut *part).arg(&*q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&*p).arg(&scale).arg(&ps);
                // SAFETY: an f16 cache of cap*kvd halves and the position below cap; heads of 128 and
                // nh/nkv ≤ 8 (stream_parts); part holds nh*att_runs(cap) ≥ nh*ps entries of 130.
                unsafe { b.launch(cfg) }.map_err(e("attn_stream_h"))?;
                let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(&self.f.attn_stream_combine);
                b.arg(&mut *att).arg(&*part).arg(&ps).arg(&0i32);
                // SAFETY: part holds nh*ps entries, every one written above; att holds nh*128 floats.
                unsafe { b.launch(cfg) }.map_err(e("attn_stream_combine"))?;
            } else {
                if hp {
                    let kept = kept.as_mut().expect("made with the slots");
                    let kvd = nkv * hd;
                    for half in 0..2 {
                        let i = half * nl + li;
                        let bump = i32::from(half == 0 && Some(li) == first);
                        let cache = if half == 0 { &kc[li] } else { &vc[li] };
                        let mut kv = kept.slice_mut(i * tcap * nkv as usize..(i + 1) * tcap * nkv as usize);
                        let mut b = self.stream.launch_builder(&self.f.kv_pack_fill);
                        b.arg(&mut slot_views[i]).arg(&mut kv).arg(cache).arg(&kvd).arg(&*p).arg(&mut *packed_dev).arg(&bump);
                        // SAFETY: the cache holds cap * kvd halves, heads of 128; the slot of the tile the
                        // position completes is mapped (forward maps it first); keep bytes hold tcap * nkv.
                        unsafe { b.launch(LaunchConfig { grid_dim: (1, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e("kv_pack_fill"))?;
                    }
                }
                let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.stream.launch_builder(if hp { &self.f.attn_partial_hp } else { partial_f });
                b.arg(&mut *part).arg(&*q).arg(&kc[li]).arg(&vc[li]).arg(&nh).arg(&nkv).arg(&hd).arg(&*p).arg(&scale).arg(&runs);
                if hp {
                    b.arg(&slot_views[li]).arg(&slot_views[nl + li]).arg(&*packed_dev);
                }
                // SAFETY: the caches hold cap*kvd values and the position is below cap; part holds
                // nh*att_runs(cap) ≥ nh*runs runs of hd+2; nh/nkv ≤ 8 and hd ≤ 256 were checked at placement.
                // With slots (heads of 128, 256 threads): every tile below *packed_dev has its slot
                // mapped and written, and the f16 of any other tile is mapped (pack_cache).
                unsafe { b.launch(cfg) }.map_err(e("attn_partial"))?;
                let cfg = combine_cfg(nh as usize, 1, hd as usize);
                let mut b = self.stream.launch_builder(&self.f.attn_combine);
                b.arg(&mut *att).arg(&*part).arg(&hd).arg(&runs).arg(&*p).arg(&0i32);
                // SAFETY: part holds nh*runs runs, those up to the position written above; att holds nh*hd floats.
                unsafe { b.launch(cfg) }.map_err(e("attn_combine"))?;
            }
            clock_pair(attn0, self.clock_mark()?, CLOCK_ATTN);
            self.matvec(&l.o, att, h)?;
            self.add_rmsnorm(dx, h, &l.ffn_norm, d)?;
            match &l.ffn {
                DevFfn::Dense { gate, up, down } => {
                    self.matvec_group(h, &mut [(gate, &mut *g), (up, &mut *u)])?;
                    self.elementwise(&self.f.swiglu, g, u, dff)?;
                    self.matvec(down, g, h)?;
                    self.after_layer(dx, h, li, head)?;
                }
                DevFfn::Moe { router, drop: dropped, .. } => {
                    let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else {
                        return Err(format!("GPU: layer {li} was placed as MoE and the model's is dense"));
                    };
                    self.matvec(router, h, scores)?;
                    self.mask_experts(scores, 1, self.experts, dropped.as_ref())?;
                    // The card routes, to qwen3::route's bits, and writes the weights straight into
                    // slot_w: the host reads back only which experts were chosen, best first.
                    let (ne_i, used_k) = (self.experts as i32, m.used as i32);
                    let mut lr = self.stream.launch_builder(&self.f.moe_route);
                    lr.arg(&*scores).arg(&ne_i).arg(&used_k).arg(&mut *route_ids).arg(&mut *slot_w);
                    let rcfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: (self.experts * 4) as u32 };
                    // SAFETY: scores holds the experts' scores; route_ids and slot_w hold used each.
                    unsafe { lr.launch(rcfg) }.map_err(e("moe_route"))?;
                    let card0 = self.clock_mark()?;
                    if self.card_routes(m.used) {
                        // The experts the card holds run here from its own routing, each into its
                        // rank's slot; the host step runs the rest.
                        let ge = &m.expert(0)[0];
                        let (dffe, de, used_n) = (ge.rows as i32, ge.cols as i32, m.used as i32);
                        let wpb = 4u32;
                        let tab = &tables[li];
                        // The cache's gears are set before any expert is on the card, so every
                        // capture of this span reads the format write_tables wrote.
                        let r = self.cache.lock().unwrap().routed();
                        let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
                        let (gate_up, shared) = match r {
                            Routed::Q8 => (&self.f.moe_gate_up_routed, 0),
                            Routed::Q4 => (&self.f.moe_gate_up_routed_q4, 0),
                            Routed::Rotated { .. } => (&self.f.moe_gate_up_routed_q4h, de as u32 * 4),
                        };
                        let cfg = LaunchConfig { grid_dim: ((dffe as u32).div_ceil(wpb), m.used as u32, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: shared };
                        let mut l = self.stream.launch_builder(gate_up);
                        l.arg(&*h).arg(&mut *ey).arg(&dffe).arg(&de).arg(&*route_ids).arg(tab);
                        if shared > 0 {
                            l.arg(&hs);
                        }
                        // SAFETY: tab holds 3 addresses for each of the layer's experts, each 0 or a
                        // resident matrix in the format r (gate and up dffe rows of de; rotated rows
                        // with de a multiple of HAD and de*4 bytes of shared memory, checked by
                        // experts_q4h); route_ids holds used experts below self.experts; ey holds
                        // MOE_MAX*dffe ≥ used*dffe.
                        unsafe { l.launch(cfg) }.map_err(e("moe_gate_up_routed"))?;
                        let cfg = LaunchConfig { grid_dim: ((de as u32).div_ceil(wpb), 1, 1), block_dim: (32 * wpb, 1, 1), shared_mem_bytes: 0 };
                        let down = if r.down_q4() { &self.f.moe_down_routed_q4 } else { &self.f.moe_down_routed };
                        let mut l = self.stream.launch_builder(down);
                        l.arg(&*ey).arg(&mut *slots).arg(&de).arg(&dffe).arg(&used_n).arg(&*route_ids).arg(tab);
                        // SAFETY: as above, down de rows of dffe; slots holds used rows of de.
                        unsafe { l.launch(cfg) }.map_err(e("moe_down_routed"))?;
                    }
                    clock_pair(card0, self.clock_mark()?, CLOCK_CARD_SPAN);
                    clock_pair(span0, self.clock_mark()?, CLOCK_SPAN);
                    return Ok(Some(li));
                }
            }
        }
        if let Some(hd_) = head {
            self.matvec(&hd_.w, h, logits)?;
            self.argmax(logits, am_v, am_i, next)?;
        }
        clock_pair(span0, self.clock_mark()?, CLOCK_SPAN);
        Ok(None)
    }

    /// The residual add after layer `li`, folded into the norm of whatever reads it next.
    fn after_layer(&self, dx: &mut CudaSlice<f32>, h: &mut CudaSlice<f32>, li: usize, head: Option<&DevHead>) -> Result<(), String> {
        let d = self.cfg.d_model as i32;
        match (self.next_run(li).map(|n| &self.layers[n]), head) {
            (Some(next), _) => self.add_rmsnorm(dx, h, &next.attn_norm, d),
            (None, Some(hd_)) => self.add_rmsnorm(dx, h, &hd_.norm, d),
            (None, None) => self.elementwise(&self.f.add, dx, h, d),
        }
    }

    /// The host's step at MoE layer `li`, after the card has routed it: read back which experts were
    /// chosen and the normed row, then run each where it is (the card, a copy in, or the CPU) into its
    /// rank's slot. The slots' sum is the next span's.
    fn moe_host_on(&self, st: &mut State, net: &Qwen3, file: &[u8], li: usize) -> Result<(), String> {
        let c = &self.cfg;
        let dff = c.d_ff as i32;
        let crate::qwen3::Ffn::Moe(m) = &net.layers[li].ffn else {
            return Err(format!("GPU: layer {li} was placed as MoE and the model's is dense"));
        };
        let State { h, g, u, ey, slots, route_ids, side, cg, cu, .. } = st;
        let mut cache = self.cache.lock().unwrap();
        let mut hv = vec![0.0f32; c.d_model];
        let mut ids = vec![0i32; m.used];
        // The choices and h come back under one wait: h is read on the host only by an expert the CPU
        // may run, and which those are is known only from the choices, so waiting for the choices
        // first and then for h would idle the card twice a layer.
        self.stream.memcpy_dtoh(&route_ids.slice(0..m.used), &mut ids).map_err(e("download chosen experts"))?;
        self.stream.memcpy_dtoh(&*h, &mut hv).map_err(e("download h"))?;
        let t_wait = std::time::Instant::now();
        self.stream.synchronize().map_err(e("sync"))?;
        if clocking() {
            cache.stats.clock_wait_ns += t_wait.elapsed().as_nanos() as u64;
        }
        cache.stats.host_waits += 1;
        // The choices the span's routed kernels already ran: those of experts the card held in the
        // layer's routed format when its table was last written, which is cache.mats as it stands now (`write_tables`).
        let card = self.card_routes(m.used);
        let r = cache.routed();
        let ran: Vec<bool> = ids.iter().map(|&x| card && cache.mats.get(&(li, x as usize)).is_some_and(|(ms, _)| card_routable(ms, r))).collect();
        // Every chosen expert's output goes, unweighted, to the slot of its rank in the
        // router's order, whether the card or the CPU ran it, and moe_reduce sums the slots
        // in that order: which experts sit where does not reach the sum's bits.
        let side = side.as_ref().ok_or("GPU: a MoE layer with no stream for the CPU's experts")?;
        // The card's experts run in groups of up to MOE_MAX, two launches a group. A choice
        // of an expert the card does not hold may copy one in and evict another, so the
        // group so far is launched first: each expert runs where a choice made alone puts it.
        // An expert the CPU runs starts its gate and up on the pool the moment it is
        // known, while this thread goes on launching the card's groups and copying in.
        let mut on_cpu: Vec<(usize, usize)> = Vec::new();
        let mut grp: Vec<(usize, usize)> = Vec::new();
        let routed: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        let hvr = &hv;
        let t_launch = std::time::Instant::now();
        let host0 = self.clock_mark()?;
        rayon::in_place_scope(|sc| -> Result<(), String> {
            for (rank, &ex) in routed.iter().enumerate() {
                if ran[rank] {
                    // Counted as a resident's choice is; it ran, whatever a later copy-in evicts.
                    cache.count(li, ex);
                    cache.stats.in_vram += 1;
                    cache.stats.card_routed += 1;
                    if matches!(r, Routed::Rotated { .. }) {
                        cache.stats.q4h_runs += 1;
                    }
                    continue;
                }
                if !cache.mats.contains_key(&(li, ex)) && !grp.is_empty() {
                    cache.stats.q4h_runs += self.moe_fused(&cache.mats, li, &grp, h, ey, slots)?;
                    grp.clear();
                }
                // A prompt read a token at a time copies its misses in as a chunked prompt does.
                let left = if cache.prompt_rows.is_some() { None } else { Some(cache.left) };
                cache.chosen(&self.stream, file, li, ex, m, left)?;
                match cache.mats.get(&(li, ex)) {
                    Some(([gm, um, dm], _)) if gm.f32 || um.f32 || dm.f32 => {
                        self.matvec(gm, h, g)?;
                        self.matvec(um, h, u)?;
                        self.elementwise(&self.f.swiglu, g, u, dff)?;
                        self.matvec(dm, g, ey)?;
                        let mut slot = slots.slice_mut(rank * c.d_model..(rank + 1) * c.d_model);
                        self.stream.memcpy_dtod(&ey.slice(0..c.d_model), &mut slot).map_err(e("expert out"))?;
                    }
                    Some(_) => {
                        grp.push((ex, rank));
                        if grp.len() == MOE_MAX {
                            cache.stats.q4h_runs += self.moe_fused(&cache.mats, li, &grp, h, ey, slots)?;
                            grp.clear();
                        }
                    }
                    None => {
                        let (i, tx) = (on_cpu.len(), tx.clone());
                        sc.spawn(move |_| {
                            let _ = tx.send((i, decode_gate_up(m, file, hvr, ex)));
                        });
                        on_cpu.push((ex, rank));
                    }
                }
            }
            if !grp.is_empty() {
                cache.stats.q4h_runs += self.moe_fused(&cache.mats, li, &grp, h, ey, slots)?;
            }
            Ok(())
        })?;
        clock_pair(host0, self.clock_mark()?, CLOCK_CARD_HOST);
        if clocking() {
            cache.stats.clock_launch_ns += t_launch.elapsed().as_nanos() as u64;
        }
        drop(tx);
        if !on_cpu.is_empty() {
            // The swiglu round trip and down; gate and up ran beside the card's launches.
            let t = std::time::Instant::now();
            let mut gu: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; on_cpu.len()];
            for (i, r) in rx.try_iter() {
                gu[i] = r;
            }
            let (waits, uploads) = self.decode_cpu_experts(side, &on_cpu, gu, &hv, m, file, slots, cg, cu)?;
            cache.stats.host_waits += waits;
            cache.stats.host_uploads += uploads;
            cache.ran_on_cpu(on_cpu.len() as u64, t.elapsed().as_nanos() as u64);
            if clocking() {
                cache.stats.clock_cpu_ns += t.elapsed().as_nanos() as u64;
            }
        }
        Ok(())
    }
}

/// The card, as a test holds it. A test that captures a graph holds it alone; every other test that
/// makes a context shares it. In one process, the first stream of each new CudaContext synchronizes
/// the whole context, which a capture under way on another thread refuses
/// (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED), and the refusal invalidates that capture.
#[cfg(test)]
static CARD: std::sync::RwLock<()> = std::sync::RwLock::new(());
#[cfg(test)]
pub(crate) fn card_shared() -> std::sync::RwLockReadGuard<'static, ()> {
    CARD.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}
#[cfg(test)]
pub(crate) fn card_alone() -> CardAlone {
    let guard = CARD.write().unwrap_or_else(|poisoned| poisoned.into_inner());
    ALONE.with(|a| a.set(true));
    CardAlone { _guard: guard }
}
/// A test's placement: None where no card is visible, so the test skips; the placed card otherwise.
/// On a visible card, `place`'s Err fails the test with its reason rather than reading as a skip.
#[cfg(test)]
pub(crate) fn place_or_skip(file: &[u8], net: &Qwen3, n: usize, head: bool) -> Option<Gpu> {
    if !Gpu::card_visible() {
        return None;
    }
    Some(Gpu::place(file, net, n, head).unwrap_or_else(|why| panic!("Gpu::place on a visible card: {why}")))
}
/// The card held alone by this thread, until dropped.
#[cfg(test)]
pub(crate) struct CardAlone {
    _guard: std::sync::RwLockWriteGuard<'static, ()>,
}
#[cfg(test)]
impl Drop for CardAlone {
    fn drop(&mut self) {
        ALONE.with(|a| a.set(false));
    }
}
#[cfg(test)]
thread_local! {
    static ALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread may begin a graph capture. In a test, only one that holds the card alone
/// (`card_alone`) may: a test sharing it races every other test's context-wide sync, which fails one
/// test or the other only when the two overlap. Refused here, the race fails every run instead.
fn may_capture() -> Result<(), String> {
    #[cfg(test)]
    if !ALONE.with(std::cell::Cell::get) {
        return Err("GPU: a test captured a graph without holding the card alone (gpu::card_alone)".into());
    }
    Ok(())
}

#[path = "gpu_planar.rs"]
mod planar;
#[path = "gpu_stored.rs"]
mod stored;
/// The highest warp level whose decode read gears the card runs over a planar cache.
pub const PLANAR_READ_TO: u8 = planar::READ_TO;

#[cfg(test)]
mod tests {
    use super::{cpu_runs, cpu_us, cpu_warp_us, decode_part_floats, reroute_budget, split_q8_0, ExpertCache, COPY_PRICE, PROMPT_WEIGHT_TOKENS};

    /// BS-05: a model with experts reads its STRICT prompt on the tensor cores in two f16 halves
    /// (attn_mma_hh, as close to f64 as attn_flash_h); under warp it keeps plain f16; a dense model
    /// keeps plain f16 at every level; a card without the tensor-core kernels falls back to flash.
    #[test]
    fn a_strict_prompt_with_experts_attends_on_the_tensor_cores_in_two_halves() {
        use super::{prompt_attn, PromptAttn};
        assert_eq!(prompt_attn(true, 128, 0), PromptAttn::MmaHalves, "the 30B, STRICT");
        assert_eq!(prompt_attn(true, 128, 1), PromptAttn::Mma, "the 30B under warp");
        assert_eq!(prompt_attn(true, 0, 0), PromptAttn::Mma, "a dense model, STRICT");
        assert_eq!(prompt_attn(true, 0, 3), PromptAttn::Mma, "a dense model under warp");
        assert_eq!(prompt_attn(false, 128, 0), PromptAttn::Flash, "no tensor-core kernels");
        assert_eq!(prompt_attn(false, 0, 1), PromptAttn::Flash, "no tensor-core kernels, dense");
    }

    /// The 30B's STRICT decode attends on the tensor cores in two f16 halves (attn_stream_dh_h, its
    /// error against f64 within 2x attn_partial_h's), and so does warp, one kernel for both; a
    /// dense model's STRICT keeps attn_partial_h; a card without the tensor-core decode kernels keeps
    /// attn_partial_h at STRICT and G25's splits under warp.
    #[test]
    fn a_strict_decode_with_experts_attends_on_the_tensor_cores_in_two_halves() {
        use super::{decode_attn, DecodeAttn};
        assert_eq!(decode_attn(true, 128, 0, 121_808), DecodeAttn::MmaHalves, "the 30B, STRICT, long");
        assert_eq!(decode_attn(true, 128, 0, 300), DecodeAttn::MmaHalves, "the 30B, STRICT, short");
        assert_eq!(decode_attn(true, 128, 1, 121_808), DecodeAttn::MmaHalves, "the 30B under warp");
        assert_eq!(decode_attn(true, 0, 0, 121_808), DecodeAttn::Partial, "a dense model, STRICT");
        assert_eq!(decode_attn(true, 0, 3, 4_096), DecodeAttn::MmaHalves, "a dense model under warp");
        assert_eq!(decode_attn(false, 128, 0, 121_808), DecodeAttn::Partial, "no tensor-core kernels, STRICT");
        assert_eq!(decode_attn(false, 128, 1, 121_808), DecodeAttn::Stream, "no tensor-core kernels, warp");
    }

    /// A level whose card gear is absent runs the level below's arithmetic and says so. Level 5 has
    /// none on the card (its 4-bit experts are the model's, `Model::warp_level`); levels 6, 9 and 10
    /// take theirs in the int8 attention (--warp-int8-attn), and a MoE model's prompt reroutes more
    /// of its tail experts at 6, 7 and 9 (`reroute_budget`); 7 masks a pruned MoE's experts, 8 reads
    /// rotated rows, 10 a dense down's rows (the 4-bit body). 4 runs a sidecar's static clips or a
    /// MoE's 1% rerouting; 3 the int8 attention, where it is asked for or INT8_PROMPT_WINS names the
    /// card and model (a long prompt's gear counts as there); 2 is the CPU's and never the card's, so
    /// a card asked for 2 says 1.
    #[test]
    fn a_level_whose_card_gear_is_absent_says_the_level_whose_arithmetic_ran() {
        use super::{card_level, CardGears};
        let moe = CardGears { moe: true, ..CardGears::default() };
        let pruned = CardGears { masked: true, ..moe };
        let bare = CardGears::default();
        let named = CardGears { three: true, ..bare };
        let clipped = CardGears { clips: true, ..named };
        let int8 = |g: CardGears| CardGears { int8: true, ..g };
        let rows = |g: CardGears| CardGears { rotated: true, ..g };
        let levels = |g: CardGears| (0..=10u8).map(|l| card_level(l, g)).collect::<Vec<_>>();
        assert_eq!(levels(pruned), [0, 1, 1, 1, 4, 4, 6, 7, 7, 9, 9], "the pruned 30B, no int8 attention, no rows");
        assert_eq!(levels(moe), [0, 1, 1, 1, 4, 4, 6, 7, 7, 9, 9], "an unpruned MoE reroutes at 7 too");
        assert_eq!(levels(named), [0, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3], "the 0.6B on a card INT8_PROMPT_WINS names, no clips");
        assert_eq!(levels(bare), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], "a dense model on a card it does not name");
        assert_eq!(levels(clipped), [0, 1, 1, 3, 4, 4, 4, 4, 4, 4, 4], "with the sidecar's clips");
        assert_eq!(levels(int8(pruned)), [0, 1, 1, 3, 4, 4, 6, 7, 7, 9, 10], "the 30B with int8 attention");
        assert_eq!(levels(int8(bare)), [0, 1, 1, 3, 3, 3, 6, 6, 6, 9, 10], "a dense model with int8 attention");
        assert_eq!(levels(rows(named)), [0, 1, 1, 3, 3, 3, 3, 3, 8, 8, 8], "the 0.6B's rows, no down");
        assert_eq!(card_level(10, CardGears { body: true, ..rows(named) }), 10, "the 4-bit body is level 10's");
        assert_eq!(levels(rows(pruned)), [0, 1, 1, 1, 4, 4, 6, 7, 8, 9, 9], "the 30B's rows");
    }

    /// The prompt-length int8 gate engages only at the level its row names: the 0.6B (16 heads on 8)
    /// on the 3060 (28 multiprocessors) and the 3090 (82) at level 3, and at no other level, so a run
    /// asked for 6, 9 or 10 never attends in int8 there and its level-3 gear is absent.
    #[test]
    fn the_prompt_length_int8_gate_counts_only_at_the_level_it_names() {
        use super::int8_prompt_from;
        assert_eq!(int8_prompt_from(Some(28), 16, 8, 3), Some(3072), "the 3060, level 3");
        assert_eq!(int8_prompt_from(Some(82), 16, 8, 3), Some(4096), "the 3090, level 3");
        for sms in [28, 82] {
            for level in [1, 2, 4, 6, 9, 10] {
                assert_eq!(int8_prompt_from(Some(sms), 16, 8, level), None, "{sms} SMs, level {level}");
            }
        }
        assert_eq!(int8_prompt_from(Some(28), 32, 4, 3), None, "the 30B's heads are not named");
        assert_eq!(int8_prompt_from(None, 16, 8, 3), None, "a card whose multiprocessors cannot be read");
    }

    /// WARP_GEARBOX's rerouting arms: none to level 3, 1% at 4 and 5, 3% at 6, 6% at 7 and 8, and
    /// 10% from level 9, which level 10 stacks.
    #[test]
    fn each_warp_level_reroutes_the_share_of_its_gearbox_row() {
        let want = [None, None, None, None, Some(0.01), Some(0.01), Some(0.03), Some(0.06), Some(0.06), Some(0.10), Some(0.10)];
        let got: Vec<Option<f32>> = (0..=10u8).map(reroute_budget).collect();
        assert_eq!(got, want, "rerouting budget by warp level 0..=10");
    }

    /// Everything on the card shares device 0's one primary context, and the tests run in parallel:
    /// a card opened while another thread captures a decode graph opens its streams without touching
    /// that capture. Both sides must succeed: the new stream, and the capture it ran beside.
    #[test]
    fn a_card_opened_while_another_thread_captures_a_graph_leaves_the_capture_whole() {
        use std::sync::{Arc, Barrier};
        let _card = super::card_alone();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let (started, opened) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let (s, o) = (started.clone(), opened.clone());
        let other = std::thread::spawn(move || {
            s.wait();
            let got = super::Gpu::open_card().and_then(|c| c.new_stream().map(|_| ()));
            o.wait();
            got
        });
        stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        started.wait();
        opened.wait();
        let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0)).map(|_| ());
        let opened_beside = other.join().unwrap();
        assert!(opened_beside.is_ok(), "a card opened beside a capture could not make a stream: {opened_beside:?}");
        assert!(captured.is_ok(), "the capture beside it was broken: {captured:?}");
    }

    /// A prompt runs on the CPU only the experts few of its rows choose, and few means a small share
    /// as well as a small count: in a six-token prompt every expert is chosen by a large share of it,
    /// and decode would copy them all.
    #[test]
    fn a_prompt_runs_on_the_cpu_only_experts_a_small_share_of_its_rows_choose() {
        let on = |rows_of: &[usize], prompt: Option<usize>| -> Vec<usize> {
            cpu_runs(rows_of, |ex| ex == 3, prompt, cpu_us).iter().enumerate().filter(|(_, &c)| c).map(|(i, _)| i).collect()
        };
        // Experts 0..6 chosen by 0, 1, 2, 4 (resident), 4, 5 and 1 rows.
        let rows = [0, 1, 2, 4, 4, 5, 1];
        assert_eq!(on(&rows, Some(6)), Vec::<usize>::new(), "a six-token prompt keeps main's path");
        assert_eq!(on(&rows, Some(236)), vec![1, 2, 4, 6], "a 236-token prompt: 1 to 4 rows, not resident");
        assert_eq!(on(&rows, Some(513)), vec![1, 2, 4, 6], "a longer prompt water-fills the same chunk alike");
        assert_eq!(on(&rows, None), Vec::<usize>::new(), "no prompt length said, none");
        // The share's edge: one row in 32 is few, one in 31 is not; four in 128, not four in 127.
        assert_eq!(on(&[1], Some(32)), vec![0]);
        assert_eq!(on(&[1], Some(31)), Vec::<usize>::new());
        assert_eq!(on(&[4], Some(128)), vec![0]);
        assert_eq!(on(&[4], Some(127)), Vec::<usize>::new());
    }

    /// A chunk's experts go to the CPU from the fewest rows up, for as long as that shortens the
    /// longer of the two queues: the CPU running them, the link copying the rest. Never past
    /// GEMM_MIN - 1 rows, where the card's arithmetic stops being the CPU's.
    #[test]
    fn a_chunk_water_fills_the_cpu_against_the_link() {
        let on = |rows_of: &[usize], prompt: usize| -> Vec<usize> {
            cpu_runs(rows_of, |_| false, Some(prompt), cpu_us).iter().enumerate().filter(|(_, &c)| c).map(|(i, _)| i).collect()
        };
        // 40 experts at 12 rows, 0.744 ms each on the CPU against a 0.422 ms copy: the CPU takes 14
        // (10.4 ms) and the link copies 26 (11.0 ms); a 15th would make the CPU the long queue.
        assert_eq!(on(&[12; 40], 949), (0..14).collect::<Vec<_>>(), "fourteen of forty twelve-row experts");
        // Under warp the CPU's int8 run of 12 rows costs about 0.313 ms: it takes 23 (7.2 ms) and the
        // link copies 17 (7.17 ms); a 24th would make the CPU the long queue.
        let warp: Vec<usize> = cpu_runs(&[12; 40], |_| false, Some(949), cpu_warp_us).iter().enumerate().filter(|(_, &c)| c).map(|(i, _)| i).collect();
        assert_eq!(warp, (0..23).collect::<Vec<_>>(), "int8's price water-fills twenty-three of forty");
        // Put 60 one-row experts beside them and the one-row experts go first, all of them.
        let mut rows = vec![12; 40];
        rows.extend([1; 60]);
        let cpu = on(&rows, 949);
        assert!((40..100).all(|ex| cpu.contains(&ex)), "every one-row expert runs on the CPU");
        assert!(cpu.iter().filter(|&&ex| ex < 40).count() < 14, "and fewer twelves than without them");
        // Past the cap, never: 32 rows is the card's other kernel, however long the link is.
        assert_eq!(on(&[32; 400], 3840), Vec::<usize>::new(), "32 rows is past the cap");
        // No fixed prompt length any more: a 949-token chunk water-fills like a 236-token one.
        assert_eq!(on(&[1, 1, 1], 949), vec![0, 1, 2]);
    }
    use crate::qwen3::Config;

    /// The tests of these files that open the card but hold neither of its locks. One that captures a
    /// graph unlocked has its capture broken, at random, by another test's first stream; one that
    /// makes a context unlocked breaks a capture. Either fails a gate one run in a few.
    fn tests_opening_the_card_unlocked() -> Vec<String> {
        let opens = [["Gpu::", "place("].concat(), ["CudaContext::", "new("].concat(), ["Gpu::", "new("].concat()];
        let locks = [["card_", "alone()"].concat(), ["card_", "shared()"].concat()];
        let mut found = Vec::new();
        for (file, src) in [("gpu.rs", include_str!("gpu.rs")), ("qwen3.rs", include_str!("qwen3.rs")), ("lib.rs", include_str!("lib.rs"))] {
            for test in src.split("#[test]").skip(1) {
                let name = test.split("fn ").nth(1).and_then(|s| s.split('(').next()).unwrap_or("?");
                if opens.iter().any(|o| test.contains(o.as_str())) && !locks.iter().any(|l| test.contains(l.as_str())) {
                    found.push(format!("{file}: {name}"));
                }
            }
        }
        found
    }

    #[test]
    fn every_test_that_opens_the_card_holds_one_of_its_locks() {
        let unlocked = tests_opening_the_card_unlocked();
        assert!(unlocked.is_empty(), "these open the card without card_alone() or card_shared(): {unlocked:#?}");
    }

    /// The int8 GEMM's arithmetic, done on the CPU: x rounded per 32 to amax / 127 and nearest
    /// even, each block's products summed exactly as integers, then `sum * (d_w * d_x)` fused into
    /// the running f32 total, block after block.
    fn q8_q8_reference(q: &[i8], dw: &[f32], x: &[f32], rows: usize, cols: usize, b: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
        let nblk = cols / 32;
        let (mut xq, mut xd) = (vec![0i8; b * cols], vec![0f32; b * nblk]);
        for blk in 0..b * nblk {
            let v = &x[blk * 32..blk * 32 + 32];
            let s = v.iter().fold(0f32, |m, a| m.max(a.abs())) / 127.0;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for i in 0..32 {
                xq[blk * 32 + i] = (v[i] * inv).round_ties_even() as i8;
            }
            xd[blk] = s;
        }
        let mut y = vec![0f32; b * rows];
        for c in 0..b {
            for r in 0..rows {
                let mut acc = 0f32;
                for k in 0..nblk {
                    let sum: i32 = (0..32).map(|i| q[r * cols + k * 32 + i] as i32 * xq[c * cols + k * 32 + i] as i32).sum();
                    acc = (sum as f32).mul_add(dw[r * nblk + k] * xd[c * nblk + k], acc);
                }
                y[c * rows + r] = acc;
            }
        }
        (xq, xd, y)
    }

    /// Warp's fast arithmetic (`FAST_MATH`) is the card's intrinsics in swiglu and the norm: a
    /// different rounding of the same function, so some values move by a few ulp and none by more.
    #[test]
    fn warp_kernels_round_swiglu_and_the_norm_with_the_cards_intrinsics_and_stay_within_a_few_ulp() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let strict = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let fast = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}{}", super::FAST_MATH, super::KERNELS)).unwrap()).unwrap();
        let mut seed = 0x5a1e_f00d_0f1e_e7a5u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2_000_001) as f32 / 1e6 - 1.0
        };
        let (rows, n) = (64usize, 2048usize);
        let g: Vec<f32> = (0..rows * n).map(|_| rnd() * 8.0).collect();
        let u: Vec<f32> = (0..rows * n).map(|_| rnd() * 2.0).collect();
        let w: Vec<f32> = (0..n).map(|_| 1.0 + rnd() * 0.5).collect();
        let run = |m: &std::sync::Arc<cudarc::driver::CudaModule>| -> (Vec<f32>, Vec<f32>) {
            let (mut gd, ud, wd) = (stream.clone_htod(&g).unwrap(), stream.clone_htod(&u).unwrap(), stream.clone_htod(&w).unwrap());
            let mut out = stream.alloc_zeros::<f32>(rows * n).unwrap();
            let total = (rows * n) as i32;
            let f = m.load_function("swiglu").unwrap();
            let mut l = stream.launch_builder(&f);
            l.arg(&mut gd).arg(&ud).arg(&total);
            // SAFETY: g and u hold total floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((total as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let x = stream.clone_htod(&u).unwrap();
            let (ni, eps) = (n as i32, 1e-6f32);
            let f = m.load_function("rmsnorm").unwrap();
            let mut l = stream.launch_builder(&f);
            l.arg(&mut out).arg(&x).arg(&wd).arg(&ni).arg(&eps);
            // SAFETY: x and out hold rows rows of n, w n.
            unsafe { l.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            (stream.clone_dtoh(&gd).unwrap(), stream.clone_dtoh(&out).unwrap())
        };
        let (sg, sn) = run(&strict);
        let (fg, fnm) = run(&fast);
        for (what, s, f) in [("swiglu", &sg, &fg), ("rmsnorm", &sn, &fnm)] {
            let moved = s.iter().zip(f.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let worst = s.iter().zip(f.iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1e-3)).fold(0.0f32, f32::max);
            println!("{what}: {moved} of {} values moved, worst relative {worst:.2e}", s.len());
            assert!(moved > 0, "{what}: warp's kernels gave the strict kernels' bits for all {} values: no intrinsic is in", s.len());
            assert!(worst < 2e-6, "{what}: warp's kernels are {worst:.2e} from strict, more than a few ulp");
        }
    }

    /// G12's deciding number: one decoded token's expert (the 30B's shapes: gate and up 768 x 2048,
    /// down 2048 x 768) through moe_gate_up and moe_down, its weights in VRAM against in page-locked
    /// host memory read by the kernel over the link, as an arena miss would be. 16 experts each way,
    /// taken in turn, so the card's L2 holds none of them. Also that the host-read bits are the VRAM
    /// bits. Timing: run alone on a quiet card (`--ignored`).
    #[test]
    #[ignore = "a timing for a design decision; run on a quiet card"]
    fn an_expert_read_from_page_locked_host_memory_costs_this_against_vram() {
        use super::{MoePairs, MoePtrs, MoeSlots, MOE_MAX};
        use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (gate_up, down) = (module.load_function("moe_gate_up").unwrap(), module.load_function("moe_down").unwrap());
        let mut seed = 0x6e12_a7e4_0b5e_d00du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (dff, d, n) = (768usize, 2048usize, 16usize);
        let mut mat = |rows: usize, cols: usize| {
            let mut raw = Vec::with_capacity(rows * cols / 32 * 34);
            for _ in 0..rows * cols / 32 {
                raw.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw.extend((0..32).map(|_| (rnd() % 255) as u8));
            }
            split_q8_0(&raw, cols)
        };
        // Each expert: gate, up (dff rows of d), down (d rows of dff).
        let experts: Vec<[Vec<u8>; 3]> = (0..n).map(|_| [mat(dff, d), mat(dff, d), mat(d, dff)]).collect();
        let vram: Vec<[cudarc::driver::CudaSlice<u8>; 3]> = experts.iter().map(|e| [stream.clone_htod(&e[0]).unwrap(), stream.clone_htod(&e[1]).unwrap(), stream.clone_htod(&e[2]).unwrap()]).collect();
        let mut host = Vec::new();
        for e in &experts {
            let mut three = Vec::new();
            for m in e {
                // SAFETY: every byte is written below before any kernel reads it.
                let mut p = unsafe { ctx.alloc_pinned_with_flags::<u8>(m.len(), 0) }.unwrap();
                let at = p.as_mut_ptr().unwrap();
                // SAFETY: the allocation holds m.len() bytes and nothing else refers to it.
                unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), at, m.len()) };
                three.push(p);
            }
            host.push(three);
        }
        let x: Vec<f32> = (0..d).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
        let x = stream.clone_htod(&x).unwrap();
        let mut act = stream.alloc_zeros::<f32>(MOE_MAX * dff).unwrap();
        let mut slots = stream.alloc_zeros::<f32>(d).unwrap();
        let (dffi, di, one) = (dff as i32, d as i32, 1i32);
        let mut held = Vec::new();
        let mut ptrs = |vram_side: bool| -> Vec<[u64; 3]> {
            (0..n)
                .map(|i| {
                    if vram_side {
                        let mut a = [0u64; 3];
                        for (k, m) in vram[i].iter().enumerate() {
                            let (p, s) = m.device_ptr(&stream);
                            held.push(s);
                            a[k] = p;
                        }
                        a
                    } else {
                        // Unified addressing: page-locked memory is read by the card at its host address.
                        [0, 1, 2].map(|k| host[i][k].as_ptr().unwrap() as u64)
                    }
                })
                .collect()
        };
        let (pv, ph) = (ptrs(true), ptrs(false));
        let run = |p: &[u64; 3], act: &mut cudarc::driver::CudaSlice<f32>, slots: &mut cudarc::driver::CudaSlice<f32>| {
            let mut pairs = MoePairs { g: [0; MOE_MAX], u: [0; MOE_MAX] };
            let (mut downs, sl) = (MoePtrs { w: [0; MOE_MAX] }, MoeSlots { s: [0; MOE_MAX] });
            (pairs.g[0], pairs.u[0], downs.w[0]) = (p[0], p[1], p[2]);
            let mut l = stream.launch_builder(&gate_up);
            l.arg(&x).arg(&mut *act).arg(&dffi).arg(&di).arg(&pairs);
            // SAFETY: gate and up hold dff rows of d as Q8_0; x has d floats; act MOE_MAX*dff.
            unsafe { l.launch(LaunchConfig { grid_dim: ((dff as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let mut l = stream.launch_builder(&down);
            l.arg(&*act).arg(&mut *slots).arg(&di).arg(&dffi).arg(&one).arg(&downs).arg(&sl);
            // SAFETY: down holds d rows of dff as Q8_0; act one row of dff; slots one row of d.
            unsafe { l.launch(LaunchConfig { grid_dim: ((d as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        };
        // The same expert's bits either way.
        run(&pv[0], &mut act, &mut slots);
        let a = stream.clone_dtoh(&slots).unwrap();
        run(&ph[0], &mut act, &mut slots);
        let b = stream.clone_dtoh(&slots).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "an expert read from host memory gave other bits");
        let mut time = |ps: &[[u64; 3]]| {
            for p in ps {
                run(p, &mut act, &mut slots);
            }
            stream.synchronize().unwrap();
            let reps = 20;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for p in ps {
                    run(p, &mut act, &mut slots);
                }
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() * 1e3 / (reps * ps.len()) as f64
        };
        let (tv, th) = (time(&pv), time(&ph));
        let mib = experts[0].iter().map(Vec::len).sum::<usize>() as f64 / 1048576.0;
        println!("G12 — one 30B expert ({mib:.2} MiB) per decoded token: VRAM {tv:.4} ms, page-locked host memory {th:.4} ms ({:.1} GB/s over the link)", mib * 1.048576 / th);
        drop(held);
    }

    /// An expert run on the CPU must give the card's bits, or the 30B's text can move at a near-tie:
    /// the card's q8_0_matmul against `quant::matmul_card_order`, for both of an expert's shapes,
    /// at 1, 8 and 31 columns (31 is the last below the GEMM).
    #[test]
    fn a_runs_experts_down_in_one_launch_is_each_experts_own_gemm_to_the_bit() {
        use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (gemm, grouped) = (module.load_function("q8_0_gemm").unwrap(), module.load_function("q8_0_gemm_experts_down").unwrap());
        let mut seed = 0x0d0e_47f1_11c0_ffeeu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The 30B's down: 2048 rows of 768. Three experts' swiglu outputs, 40, 70 and 131 rows, one
        // after another in g: a part-filled tile and an expert past two.
        let (rows, cols) = (2048usize, 768usize);
        let ns = [40usize, 70, 131];
        let total: usize = ns.iter().sum();
        let mut mat = || {
            let mut raw = Vec::with_capacity(rows * cols / 32 * 34);
            for _ in 0..rows * cols / 32 {
                raw.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw.extend((0..32).map(|_| (rnd() % 255) as u8));
            }
            stream.clone_htod(&split_q8_0(&raw, cols)).unwrap()
        };
        let ws: Vec<_> = (0..ns.len()).map(|_| mat()).collect();
        let gv: Vec<f32> = (0..total * cols).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
        let g = stream.clone_htod(&gv).unwrap();
        let y = stream.alloc_zeros::<f32>(total * rows).unwrap();
        let mut jobs: Vec<i64> = Vec::new();
        let (mut off, mut tiles) = (0usize, 0usize);
        {
            let mut held = Vec::new();
            let (px, sx) = g.device_ptr(&stream);
            let (py, sy) = y.device_ptr(&stream);
            held.extend([sx, sy]);
            for (e, &n) in ns.iter().enumerate() {
                let (pw, s1) = ws[e].device_ptr(&stream);
                held.push(s1);
                let at = |base: u64, floats: usize| (base + 4 * floats as u64) as i64;
                jobs.extend([pw as i64, at(px, off * cols), at(py, off * rows), n as i64, tiles as i64, 0]);
                off += n;
                tiles += rows.div_ceil(64) * n.div_ceil(64);
            }
        }
        let jd = stream.clone_htod(&jobs).unwrap();
        let (ci, ri32, nj) = (cols as i32, rows as i32, ns.len() as i32);
        let mut l = stream.launch_builder(&grouped);
        l.arg(&ci).arg(&ri32).arg(&jd).arg(&nj);
        // SAFETY: each job's down holds rows*cols/32 Q8_0 blocks, its x n*cols floats and its y
        // n*rows, inside g and y; the grid is the jobs' tiles.
        unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got = stream.clone_dtoh(&y).unwrap();
        let mut off = 0;
        for (e, &n) in ns.iter().enumerate() {
            let x = stream.clone_htod(&gv[off * cols..(off + n) * cols]).unwrap();
            let mut want = stream.alloc_zeros::<f32>(n * rows).unwrap();
            let bi = n as i32;
            let mut l = stream.launch_builder(&gemm);
            l.arg(&ws[e]).arg(&x).arg(&mut want).arg(&ri32).arg(&ci).arg(&bi);
            // SAFETY: w holds rows*cols/32 Q8_0 blocks; x n*cols floats; want n*rows.
            unsafe { l.launch(LaunchConfig { grid_dim: ((rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let want = stream.clone_dtoh(&want).unwrap();
            let mine = &got[off * rows..(off + n) * rows];
            let bad = mine.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad, 0, "expert {e} ({n} rows): {bad} of {} values differ from its own down", n * rows);
            off += n;
        }
    }

    #[test]
    fn a_layers_experts_gate_and_up_in_one_launch_are_each_experts_own_gemm_to_the_bit() {
        use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (gemm, gather, grouped) = (module.load_function("q8_0_gemm").unwrap(), module.load_function("gather_rows").unwrap(), module.load_function("q8_0_gemm_experts").unwrap());
        let mut seed = 0x0e9e_47f1_11c0_ffeeu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The 30B's gate and up: 768 rows of 2048. A chunk of 300 rows of h; three experts that chose
        // 40, 70 and 131 of them, so a part-filled row of tiles and an expert past two.
        let (rows, cols, b) = (768usize, 2048usize, 300usize);
        let mut mat = || {
            let mut raw = Vec::with_capacity(rows * cols / 32 * 34);
            for _ in 0..rows * cols / 32 {
                raw.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw.extend((0..32).map(|_| (rnd() % 255) as u8));
            }
            stream.clone_htod(&split_q8_0(&raw, cols)).unwrap()
        };
        let ws: Vec<_> = (0..6).map(|_| mat()).collect();
        let h: Vec<f32> = (0..b * cols).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
        let h = stream.clone_htod(&h).unwrap();
        let picks: Vec<Vec<i32>> = [40usize, 70, 131].iter().map(|&n| (0..n).map(|_| (rnd() % b as u64) as i32).collect()).collect();
        let total: usize = picks.iter().map(|p| p.len()).sum();
        let ri: Vec<i32> = picks.concat();
        let ri = stream.clone_htod(&ri).unwrap();
        let (g, u) = (stream.alloc_zeros::<f32>(total * rows).unwrap(), stream.alloc_zeros::<f32>(total * rows).unwrap());
        let mut jobs: Vec<i64> = Vec::new();
        let mut held = Vec::new();
        let (mut off, mut tiles) = (0usize, 0usize);
        {
            let (pr, sr) = ri.device_ptr(&stream);
            let (pg, sg) = g.device_ptr(&stream);
            let (pu, su) = u.device_ptr(&stream);
            held.extend([sr, sg, su]);
            for (e, p) in picks.iter().enumerate() {
                let (pw, s1) = ws[2 * e].device_ptr(&stream);
                let (pv, s2) = ws[2 * e + 1].device_ptr(&stream);
                held.extend([s1, s2]);
                let at = |base: u64, floats: usize| (base + 4 * floats as u64) as i64;
                jobs.extend([pw as i64, pv as i64, at(pr, off), at(pg, off * rows), at(pu, off * rows), p.len() as i64, tiles as i64, 0]);
                off += p.len();
                tiles += 2 * rows.div_ceil(64) * p.len().div_ceil(64);
            }
        }
        drop(held);
        let jd = stream.clone_htod(&jobs).unwrap();
        let (ci, ri32, nj) = (cols as i32, rows as i32, picks.len() as i32);
        let mut l = stream.launch_builder(&grouped);
        l.arg(&h).arg(&ci).arg(&ri32).arg(&jd).arg(&nj);
        // SAFETY: each job's weights hold rows*cols/32 Q8_0 blocks, its row indices n entries below b,
        // its g and u n*rows floats; h holds b*cols; the grid is the jobs' tiles.
        unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let (gg, uu) = (stream.clone_dtoh(&g).unwrap(), stream.clone_dtoh(&u).unwrap());
        let mut off = 0;
        for (e, p) in picks.iter().enumerate() {
            let n = p.len();
            let pi = stream.clone_htod(p).unwrap();
            let mut hg = stream.alloc_zeros::<f32>(n * cols).unwrap();
            let mut l = stream.launch_builder(&gather);
            l.arg(&mut hg).arg(&h).arg(&pi).arg(&ci);
            // SAFETY: pi holds n row indices below b; h holds b rows of cols, hg n.
            unsafe { l.launch(LaunchConfig { grid_dim: ((cols as u32).div_ceil(256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            for (which, got) in [(0, &gg), (1, &uu)] {
                let mut y = stream.alloc_zeros::<f32>(n * rows).unwrap();
                let bi = n as i32;
                let mut l = stream.launch_builder(&gemm);
                l.arg(&ws[2 * e + which]).arg(&hg).arg(&mut y).arg(&ri32).arg(&ci).arg(&bi);
                // SAFETY: w holds rows*cols/32 Q8_0 blocks; hg n*cols floats; y n*rows.
                unsafe { l.launch(LaunchConfig { grid_dim: ((rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                let want = stream.clone_dtoh(&y).unwrap();
                let mine = &got[off * rows..(off + n) * rows];
                let bad = mine.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(bad, 0, "expert {e} ({n} rows), {}: {bad} of {} values differ from its own launch", ["gate", "up"][which], n * rows);
            }
            off += n;
        }
    }

    #[test]
    fn the_cpu_multiplies_a_q8_0_matrix_by_a_few_columns_to_the_cards_exact_bits() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let matmul = module.load_function("q8_0_matmul").unwrap();
        let mut seed = 0x5eed_c0de_1234_9876u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The 30B's expert shapes: gate and up are 768 x 2048, down 2048 x 768.
        for (rows, cols) in [(768usize, 2048usize), (2048, 768)] {
            let nblk = cols / 32;
            let mut raw = Vec::with_capacity(rows * nblk * 34);
            for _ in 0..rows * nblk {
                raw.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw.extend((0..32).map(|_| (rnd() % 255) as u8));
            }
            let w = stream.clone_htod(&split_q8_0(&raw, cols)).unwrap();
            for n in [1usize, 8, 31] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
                let xs = stream.clone_htod(&x).unwrap();
                let mut y = stream.alloc_zeros::<f32>(n * rows).unwrap();
                let (ri, ci, bi) = (rows as i32, cols as i32, n as i32);
                let cfg = LaunchConfig { grid_dim: ((rows as u32).div_ceil(4), (n as u32).div_ceil(super::MM_COLS), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let mut l = stream.launch_builder(&matmul);
                l.arg(&w).arg(&xs).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                // SAFETY: w holds rows*cols/32 Q8_0 blocks; xs n*cols floats; y n*rows floats.
                unsafe { l.launch(cfg) }.unwrap();
                let card = stream.clone_dtoh(&y).unwrap();
                let mut cpu = vec![f32::NAN; n * rows];
                crate::quant::matmul_card_order(&raw, rows, cols, &x, n, &mut cpu);
                let bad = card.iter().zip(&cpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let first = card.iter().zip(&cpu).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap_or(0);
                assert_eq!(bad, 0, "{rows}x{cols}, {n} columns: {bad} of {} differ; y[{first}] card {} cpu {}", n * rows, card[first], cpu[first]);
            }
        }
    }

    #[test]
    fn the_card_routes_a_row_to_the_experts_and_weight_bits_the_cpus_route_gives() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let route = module.load_function("moe_route").unwrap();
        let mut seed = 0x5eed_7007_e000_0012u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The 30B's router: 128 experts, 8 chosen. Rows at three spreads, the widest putting most
        // scores 88 or more below the best (expf's special range) and some past its underflow, plus
        // rows with ties, which the lower index must win as route's sort has it.
        let (ne, k) = (128usize, 8usize);
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for spread in [2.0f32, 12.0, 150.0] {
            for _ in 0..2000 {
                rows.push((0..ne).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * spread).collect());
            }
        }
        for _ in 0..500 {
            let levels: Vec<f32> = (0..5).map(|_| (rnd() % 2001) as f32 / 100.0 - 10.0).collect();
            rows.push((0..ne).map(|_| levels[(rnd() % 5) as usize]).collect());
        }
        rows.push(vec![0.0; ne]);
        let n = rows.len();
        let flat: Vec<f32> = rows.concat();
        let xs = stream.clone_htod(&flat).unwrap();
        let mut ids = stream.alloc_zeros::<i32>(n * k).unwrap();
        let mut ws = stream.alloc_zeros::<f32>(n * k).unwrap();
        let (nei, ki) = (ne as i32, k as i32);
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: (ne * 4) as u32 };
        let mut l = stream.launch_builder(&route);
        l.arg(&xs).arg(&nei).arg(&ki).arg(&mut ids).arg(&mut ws);
        // SAFETY: xs holds n rows of ne floats; ids and ws n*k each; shared memory is ne floats.
        unsafe { l.launch(cfg) }.unwrap();
        let (cid, cw) = (stream.clone_dtoh(&ids).unwrap(), stream.clone_dtoh(&ws).unwrap());
        let mut bad = 0;
        let mut first = None;
        for (r, row) in rows.iter().enumerate() {
            let want = crate::qwen3::route(&mut row.clone(), k);
            for (j, &(e, wt)) in want.iter().enumerate() {
                let (ge, gw) = (cid[r * k + j], cw[r * k + j]);
                if ge != e as i32 || gw.to_bits() != wt.to_bits() {
                    bad += 1;
                    first.get_or_insert((r, j, e, wt, ge, gw));
                }
            }
        }
        assert_eq!(bad, 0, "{bad} of {} choices differ; first (row, rank, cpu expert, cpu weight, card expert, card weight): {first:?}", n * k);
    }

    /// BS-06 on the card: slice8_quant slices f32 tokens into `slice8::slice`'s digits and scales to the
    /// bit, q8_mma_gemm takes each digit plane as a token, and slice8_sum adds the planes, so every
    /// output is `slice8::gemm`'s to the bit. A ragged 96 x 256 over 70 tokens with massive
    /// activations, and a 30B expert's gate, 768 x 2048 over 64.
    #[test]
    fn the_card_multiplies_q8_0_rows_by_sliced_f32_tokens_to_the_bit_of_the_cpu_reference() {
        use crate::slice8::{gemm, slice, SLICES};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |n: &str| module.load_function(n).unwrap();
        let (quant, mma, sum) = (f("slice8_quant"), f("q8_mma_gemm"), f("slice8_sum"));
        let mut seed = 0x0b50_6ca2_d51c_e800u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (rows, cols, b) in [(96usize, 256usize, 70usize), (768, 2048, 64)] {
            let nblk = cols / 32;
            let q: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 255) as i8).collect();
            let dh: Vec<half::f16> = (0..rows * nblk).map(|_| half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5)).collect();
            let mut x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
            for blk in (0..b * nblk).step_by(5) {
                // One massive activation beside small ones, and one block of zeros.
                for v in &mut x[blk * 32..blk * 32 + 32] {
                    *v *= 1.0e-3;
                }
                x[blk * 32 + blk % 32] = 1.0e4;
            }
            x[32..64].fill(0.0);
            let mut raw = Vec::new();
            for r in 0..rows {
                for k in 0..nblk {
                    raw.extend(dh[r * nblk + k].to_le_bytes());
                    raw.extend(q[r * cols + k * 32..r * cols + k * 32 + 32].iter().map(|&v| v as u8));
                }
            }
            let dw: Vec<f32> = dh.iter().map(|h| h.to_f32()).collect();
            let want = gemm(&q, &dw, &x, rows, cols, b);

            let w = stream.clone_htod(&split_q8_0(&raw, cols)).unwrap();
            let xs = stream.clone_htod(&x).unwrap();
            let mut xq = stream.alloc_zeros::<u8>(SLICES * b * cols).unwrap();
            let mut xd = stream.alloc_zeros::<f32>(SLICES * b * nblk).unwrap();
            let mut y4 = stream.alloc_zeros::<f32>(SLICES * b * rows).unwrap();
            let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let (bi, ci, ri) = (b as i32, cols as i32, rows as i32);
            let cfg = LaunchConfig { grid_dim: (((b * nblk) as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&quant);
            l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&bi).arg(&ci);
            // SAFETY: xs holds b*cols floats; xq SLICES*b*cols bytes; xd SLICES*b*cols/32 floats.
            unsafe { l.launch(cfg) }.unwrap();
            let b4 = (SLICES * b) as i32;
            let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), SLICES * b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&mma);
            l.arg(&w).arg(&xq).arg(&xd).arg(&mut y4).arg(&ri).arg(&ci).arg(&b4);
            // SAFETY: w holds rows*cols/32 Q8_0 blocks; xq, xd SLICES*b tokens; y4 SLICES*b*rows floats.
            unsafe { l.launch(cfg) }.unwrap();
            let n = (b * rows) as i32;
            let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&sum);
            l.arg(&y4).arg(&mut y).arg(&n);
            // SAFETY: y4 holds SLICES*n floats; y n floats.
            unsafe { l.launch(cfg) }.unwrap();
            let (got_q, got_d, got_y) = (stream.clone_dtoh(&xq).unwrap(), stream.clone_dtoh(&xd).unwrap(), stream.clone_dtoh(&y).unwrap());
            for blk in 0..b * nblk {
                let (c, k) = (blk / nblk, blk % nblk);
                let s = slice(x[blk * 32..blk * 32 + 32].try_into().unwrap());
                for d in 0..SLICES {
                    let t = d * b + c;
                    let digits: Vec<i8> = got_q[t * cols + k * 32..][..32].iter().map(|&v| v as i8).collect();
                    assert_eq!(digits, s.digits[d], "{rows}x{cols}: token {c} block {k} digit {d}");
                    let sd = s.scale * crate::slice8::place(d);
                    assert!(got_d[t * nblk + k].to_bits() == sd.to_bits(), "{rows}x{cols}: token {c} block {k} digit {d}'s scale {} on the card, {sd} by slice", got_d[t * nblk + k]);
                }
            }
            let bad = got_y.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(bad.is_none(), "{rows}x{cols}: y[{}] = {} on the card, {} by slice8::gemm", bad.unwrap_or(0), got_y[bad.unwrap_or(0)], want[bad.unwrap_or(0)]);
            assert!(want.iter().any(|&v| v != 0.0), "{rows}x{cols}: the reference wrote nothing");
        }
    }

    #[test]
    fn the_int8_gemm_sums_each_q8_0_block_exactly_and_scales_it_as_the_cpu_reference_does() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // Two row tiles, three blocks a row, and 70 columns: one full column tile and a ragged one.
        let (rows, cols, b) = (128usize, 96usize, 70usize);
        let nblk = cols / 32;
        let mut seed = 0x1a2b_3c4d_5e6f_7081u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let q: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 255) as i8).collect();
        let dh: Vec<half::f16> = (0..rows * nblk).map(|_| half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5)).collect();
        let x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
        let mut raw = Vec::new();
        for r in 0..rows {
            for k in 0..nblk {
                raw.extend(dh[r * nblk + k].to_le_bytes());
                raw.extend(q[r * cols + k * 32..r * cols + k * 32 + 32].iter().map(|&v| v as u8));
            }
        }
        let dw: Vec<f32> = dh.iter().map(|h| h.to_f32()).collect();
        let (want_q, want_d, want_y) = q8_q8_reference(&q, &dw, &x, rows, cols, b);

        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (quant, mma) = (module.load_function("quant_q8").unwrap(), module.load_function("q8_mma_gemm").unwrap());
        let w = stream.clone_htod(&split_q8_0(&raw, cols)).unwrap();
        let xs = stream.clone_htod(&x).unwrap();
        let mut xq = stream.alloc_zeros::<u8>(b * cols).unwrap();
        let mut xd = stream.alloc_zeros::<f32>(b * nblk).unwrap();
        let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
        let nb = (b * nblk) as i32;
        let cfg = LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = stream.launch_builder(&quant);
        l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&nb);
        // SAFETY: xs holds b*cols floats; xq b*cols bytes; xd b*cols/32 floats.
        unsafe { l.launch(cfg) }.unwrap();
        let (ri, ci, bi) = (rows as i32, cols as i32, b as i32);
        let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut l = stream.launch_builder(&mma);
        l.arg(&w).arg(&xq).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
        // SAFETY: w holds rows*cols/32 Q8_0 blocks; xq, xd as above; y b*rows floats.
        unsafe { l.launch(cfg) }.unwrap();
        let (got_q, got_d, got_y) = (stream.clone_dtoh(&xq).unwrap(), stream.clone_dtoh(&xd).unwrap(), stream.clone_dtoh(&y).unwrap());
        let got_q: Vec<i8> = got_q.iter().map(|&v| v as i8).collect();
        assert_eq!(got_q, want_q, "the activations rounded to int8");
        assert!(got_d.iter().zip(&want_d).all(|(a, b)| a.to_bits() == b.to_bits()), "the activations' scales");
        let bad = got_y.iter().zip(&want_y).position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(bad.is_none(), "y[{}] = {} on the card, {} by the reference", bad.unwrap_or(0), got_y[bad.unwrap_or(0)], want_y[bad.unwrap_or(0)]);
    }

    /// G23's W4A4 on the card: quant_q4h turns each token and rounds it to int4 to the CPU's bits
    /// (`q4h::round_act` of `q4h::hadamard`), and q4h_mma_gemm sums rotated 4-bit rows against them as
    /// the blocks' exact integer sums, scaled and added in f64, say: within 1e-5 of the largest
    /// output. A ragged 96 x 256 over 70 columns, and a 30B expert's gate, 768 x 2048 over 64.
    #[test]
    fn the_card_multiplies_rotated_4_bit_rows_by_one_f32_token_as_their_dequantised_rows_say() {
        // Level 8's decode: the rows warp-pack writes (each turned, then Q4_0), on the card as
        // card_rows lays them, against one f32 token the kernel turns itself. Each output within 2e-6
        // of the sum of |terms| from the f64 product of the dequantised rows and hadamard(x): a 30B
        // projection's shape, 4096 x 2048, and o's, 2048 x 4096, plus a ragged 70 x 256.
        use crate::q4h::{card_rows, hadamard, RotatedQ4, HAD};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let mv = module.load_function("q4h_matvec").unwrap();
        let mut seed = 0x0023_4ada_dec0_0008u64;
        let mut uni = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for (rows, cols) in [(70usize, 256usize), (4096, 2048), (2048, 4096)] {
            let raw: Vec<u8> = (0..rows)
                .flat_map(|_| {
                    let mut r: Vec<f32> = (0..cols).map(|_| uni()).collect();
                    hadamard(&mut r);
                    r.chunks_exact(32).flat_map(|blk| crate::q4::quantize_block(blk.try_into().unwrap())).collect::<Vec<u8>>()
                })
                .collect();
            let x: Vec<f32> = (0..cols).map(|_| uni() * 3.0).collect();
            let mut hx = x.clone();
            hadamard(&mut hx);
            let rq = RotatedQ4 { bytes: &raw, rows, cols };
            let (wd, xd) = (stream.clone_htod(&card_rows(&rq)).unwrap(), stream.clone_htod(&x).unwrap());
            let mut yd = stream.alloc_zeros::<f32>(rows).unwrap();
            let (ri, ci, hs) = (rows as i32, cols as i32, 1.0f32 / (HAD as f32).sqrt());
            let mut l = stream.launch_builder(&mv);
            l.arg(&wd).arg(&xd).arg(&mut yd).arg(&ri).arg(&ci).arg(&hs);
            // SAFETY: wd holds rows*cols/2 bytes then rows*cols/32 f16; x cols floats; y rows; cols*4
            // bytes of shared memory.
            unsafe { l.launch(LaunchConfig { grid_dim: ((rows as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (cols * 4) as u32 }) }.unwrap();
            let got = stream.clone_dtoh(&yd).unwrap();
            let bpr = cols / 32 * crate::q4::BLOCK_BYTES;
            for r in 0..rows {
                let (mut want, mut mag) = (0f64, 0f64);
                for (c, blk) in raw[r * bpr..(r + 1) * bpr].chunks_exact(crate::q4::BLOCK_BYTES).enumerate() {
                    for (j, wv) in crate::q4::dequant_block(blk).iter().enumerate() {
                        let t = *wv as f64 * hx[c * 32 + j] as f64;
                        want += t;
                        mag += t.abs();
                    }
                }
                let err = (got[r] as f64 - want).abs();
                assert!(err <= 2e-6 * mag, "{rows} x {cols}, row {r}: the card gives {}, the host {want} (sum of |terms| {mag})", got[r]);
            }
        }
    }

    /// A prompt chunk's scratch is one allocation, as the driver reports it: 25 allocations and 24
    /// clears a chunk held the card idle 228 us at the start of a 528-token prompt on a 3060.
    #[test]
    fn a_prompt_chunks_scratch_is_one_allocation_on_the_card() {
        use cudarc::driver::DevicePtr;
        let _card = super::card_alone();
        let mut seed = 0x0023_4ada_5c4a_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 1, 256, 384);
        let Ok(gpu) = super::Gpu::place(&file, &net, net.cfg.n_layer, true) else { return println!("SKIPPED — no GPU to place the model on") };
        let b = 37;
        let n = super::ChunkFloats::of_rows(&gpu.cfg, gpu.experts, 0, b, 512, true);
        let s = gpu.chunk_scratch(&n, b, 0).unwrap();
        let st = &gpu.stream;
        let base = |p: u64, what: &str| -> (u64, usize) {
            let (mut base, mut size) = (0u64, 0usize);
            // SAFETY: writes the base and size of the allocation holding p.
            unsafe { super::sys::cuMemGetAddressRange_v2(&mut base, &mut size, p) }.result().unwrap_or_else(|e| panic!("{what}: {e:?}"));
            (base, size)
        };
        macro_rules! at {
            ($($f:expr),*) => { vec![$( (stringify!($f), $f.device_ptr(st).0) ),*] };
        }
        let ptrs = at!(s.x, s.h, s.q, s.k, s.v, s.att, s.g, s.u, s.part, s.qx.q, s.qx.d, s.qx.tq, s.qx.t, s.qg.q, s.qg.d, s.qg.tq, s.qg.t, s.sc, s.moe, s.hg, s.ey, s.slots, s.route_ids, s.route_w);
        let first = base(ptrs[0].1, ptrs[0].0);
        let apart: Vec<&str> = ptrs.iter().filter(|(w, p)| base(*p, w) != first).map(|(w, _)| *w).collect();
        assert!(apart.is_empty(), "{} of {} buffers are outside the chunk's first allocation: {apart:?}", apart.len(), ptrs.len());
    }

    /// A card placed for warp compiles warp's kernels once, at placement; a warp that is refused puts
    /// the strict ones back, so a run without warp never rounds with warp's intrinsics.
    #[test]
    fn a_card_placed_for_warp_holds_its_kernels_and_a_refused_warp_puts_the_strict_ones_back() {
        let _card = super::card_alone();
        let mut seed = 0x0023_4ada_0f45_7001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 1, 256, 384);
        let place = |warp: bool| super::Gpu::place_with(&file, &net, net.cfg.n_layer, true, warp);
        let Ok(strict) = place(false) else { return println!("SKIPPED — no GPU to place the model on") };
        if !strict.has_int8_mma() {
            return println!("SKIPPED — the card has no mma over s8");
        }
        assert!(!strict.fast_math, "a card placed without warp holds the strict kernels");
        let mut planned = place(true).unwrap();
        assert!(planned.fast_math, "a card placed for warp holds warp's kernels from the start");
        assert!(planned.warp(1).unwrap(), "warp takes");
        assert!(planned.fast_math && planned.warp_level() == 1, "and keeps them");
        let mut refused = place(true).unwrap();
        assert!(refused.warp(crate::WARP_BUILT + 1).is_err(), "a level past the built ones is refused");
        assert!(!refused.fast_math, "a refused warp puts the strict kernels back");
    }

    /// A dense card with no rows, no clips and no int8 attention runs none of the gears of levels 2
    /// to 10: asked for 8 or 10 it runs level 1's arithmetic and says 1 (its heads are not ones
    /// INT8_PROMPT_WINS names). With --warp-int8-attn, level 10's first-order exponentials run, and it
    /// says 10.
    #[test]
    fn a_dense_card_without_its_level_8_and_10_gears_says_the_level_whose_arithmetic_ran() {
        let _card = super::card_alone();
        let mut seed = 0x0023_4ada_1010_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 1, 256, 384);
        let said = |level: u8, int8: bool| -> Option<u8> {
            let mut gpu = crate::gpu::place_or_skip(&file, &net, net.cfg.n_layer, true)?;
            if !gpu.has_int8_mma() || !gpu.warp(level).unwrap() {
                return None;
            }
            gpu.set_int8_prompt_attn(int8);
            Some(gpu.warp_level())
        };
        let Some(eight) = said(8, false) else { return println!("SKIPPED — no GPU with int8 tensor cores") };
        assert_eq!(eight, 1, "the dense model's level 8 without its rows runs level 1's gears");
        assert_eq!(said(10, false), Some(1), "and so does its level 10 without int8 attention");
        assert_eq!(said(10, true), Some(10), "with int8 attention, level 10's exponentials run");
    }

    /// `q4h_a16` (`--warp-a16`): a prompt chunk of 48 columns multiplies each rotated projection as
    /// three chunks of 16 do, decode's one f32 column at a time, to the bit. Without it the same 48
    /// columns take W4A4 on int4 tensor cores and the bits move.
    #[test]
    fn with_q4h_a16_a_chunk_past_gemm_min_multiplies_the_rotated_projections_as_chunks_of_16_do() {
        use crate::warp_pack::{Fingerprint, Sidecar, Writer};
        let _card = super::card_alone();
        let mut seed = 0x0023_4ada_a160_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[false], 1, 256, 384);
        let dir = std::env::temp_dir().join(format!("lemur-a16-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.warp");
        let fp = Fingerprint { bytes: file.len() as u64, hash: 16 };
        let mut w = Writer::create(&path, fp).unwrap();
        w.section(crate::q4h::SECTION, |s| crate::q4h::fill(&net, &file, s)).unwrap();
        w.finish().unwrap();
        let side = Sidecar::open(&path, fp).unwrap();
        let p = crate::q4h::ProjQ4H::read(&side).unwrap().expect("the section is there");
        let place = |a16: bool| -> Option<super::Gpu> {
            let mut gpu = crate::gpu::place_or_skip(&file, &net, net.cfg.n_layer, true)?;
            if !gpu.has_int8_mma() || !gpu.warp(1).unwrap() || gpu.rotated_from(&p).unwrap() == 0 {
                return None;
            }
            gpu.q4h_a16(a16);
            Some(gpu)
        };
        let Some(on) = place(true) else {
            std::fs::remove_dir_all(&dir).ok();
            return println!("SKIPPED — no GPU with the rotated rows' int4 and int8 tensor cores");
        };
        let off = place(false).expect("the same card");
        std::fs::remove_dir_all(&dir).ok();
        let (b, small) = (48usize, 16usize);
        assert!(b >= super::GEMM_MIN && small < super::GEMM_MIN, "48 takes the GEMM's branch, 16 decode's");
        // y = m x for `cols` columns of x in one call.
        let mul = |gpu: &super::Gpu, m: &super::DevMat, x: &[f32], cols: usize| -> Vec<f32> {
            let (n, s) = (m.cols as usize, &gpu.stream);
            let xd = s.clone_htod(x).unwrap();
            let mut yd = s.alloc_zeros::<f32>(cols * m.rows as usize).unwrap();
            // Each its own allocation, never freed: the test's context frees them as it ends.
            fn own<T>(s: cudarc::driver::CudaSlice<T>) -> super::Lent<T> {
                super::Lent(std::mem::ManuallyDrop::new(s))
            }
            let mut qx = super::Q8x {
                q: own(s.alloc_zeros::<u8>(cols * n).unwrap()),
                d: own(s.alloc_zeros::<f32>(cols * n / 32).unwrap()),
                tq: own(s.alloc_zeros::<u8>(cols * n).unwrap()),
                t: own(s.alloc_zeros::<f32>(cols).unwrap()),
            };
            gpu.matmul(m, &xd, &mut yd, cols, &mut qx).unwrap();
            s.clone_dtoh(&yd).unwrap()
        };
        fn mat<'a>(gpu: &'a super::Gpu, name: &str) -> &'a super::DevMat {
            let l = &gpu.layers[0];
            match (name, &l.ffn) {
                ("q", _) => &l.q,
                ("o", _) => &l.o,
                ("up", super::DevFfn::Dense { up, .. }) => up,
                _ => unreachable!("a dense layer"),
            }
        }
        for name in ["q", "o", "up"] {
            let (m_on, m_off) = (mat(&on, name), mat(&off, name));
            assert!(m_on.q4h.is_some(), "{name} took its rotated rows");
            let cols = m_on.cols as usize;
            let x: Vec<f32> = (0..b * cols).map(|_| (rnd() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
            let sixteens: Vec<f32> = x.chunks(small * cols).flat_map(|c| mul(&on, m_on, c, small)).collect();
            let a16 = mul(&on, m_on, &x, b);
            let bad = a16.iter().zip(&sixteens).position(|(a, s)| a.to_bits() != s.to_bits());
            assert!(bad.is_none(), "{name}: with q4h_a16 a chunk of {b} gives y[{0}] = {1}, chunks of {small} {2}", bad.unwrap_or(0), a16[bad.unwrap_or(0)], sixteens[bad.unwrap_or(0)]);
            let w4a4 = mul(&off, m_off, &x, b);
            assert!(w4a4.iter().zip(&sixteens).any(|(a, s)| a.to_bits() != s.to_bits()), "{name}: without q4h_a16 a chunk of {b} must take W4A4, whose bits differ");
        }
    }

    #[test]
    fn the_card_multiplies_rotated_4_bit_rows_by_4_bit_tokens_as_their_integer_sums_say() {
        use crate::q4h::{card_rows, hadamard, pack_s4, round_act, RotatedQ4, HAD};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map(|(m, _)| m < 8).unwrap_or(true) {
            return println!("SKIPPED — int4 mma needs compute capability 8.0");
        }
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (quant, mma) = (module.load_function("quant_q4h").unwrap(), module.load_function("q4h_mma_gemm").unwrap());
        let mut seed = 0x0023_4ada_9e33_0001u64;
        let mut uni = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for (rows, cols, b) in [(96usize, 256usize, 70usize), (768, 2048, 64)] {
            let nblk = cols / 32;
            let w: Vec<f32> = (0..rows * cols).map(|_| uni()).collect();
            let x: Vec<f32> = (0..b * cols).map(|_| uni() * 3.0).collect();
            // The weights as warp-pack writes them: each row turned, then Q4_0.
            let raw: Vec<u8> = w
                .chunks_exact(cols)
                .flat_map(|r| {
                    let mut r = r.to_vec();
                    hadamard(&mut r);
                    r.chunks_exact(32).flat_map(|blk| crate::q4::quantize_block(blk.try_into().unwrap())).collect::<Vec<u8>>()
                })
                .collect();
            let m = RotatedQ4 { bytes: &raw, rows, cols };
            // The CPU: each token turned and rounded, then every block's integer sum, scaled, in f64.
            let (mut want_q, mut want_d) = (Vec::new(), Vec::new());
            for t in x.chunks_exact(cols) {
                let mut t = t.to_vec();
                hadamard(&mut t);
                let (q, d) = round_act(&t);
                want_q.extend(q);
                want_d.extend(d);
            }
            let mut want_y = vec![0.0f64; b * rows];
            for r in 0..rows {
                for blk in 0..nblk {
                    let bytes = &raw[(r * nblk + blk) * 18..(r * nblk + blk + 1) * 18];
                    let dw = half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32() as f64;
                    let wq: Vec<i32> = (0..32).map(|j| if j < 16 { (bytes[2 + j] & 15) as i32 - 8 } else { (bytes[2 + j - 16] >> 4) as i32 - 8 }).collect();
                    for c in 0..b {
                        let dot: i32 = (0..32).map(|j| wq[j] * want_q[c * cols + blk * 32 + j] as i32).sum();
                        want_y[c * rows + r] += dw * want_d[c * nblk + blk] as f64 * dot as f64;
                    }
                }
            }
            let ws = stream.clone_htod(&card_rows(&m)).unwrap();
            let xs = stream.clone_htod(&x).unwrap();
            let mut xq = stream.alloc_zeros::<u8>(b * cols / 2).unwrap();
            let mut xd = stream.alloc_zeros::<f32>(b * nblk).unwrap();
            let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let (hs, ci, bi, ri) = (1.0f32 / (HAD as f32).sqrt(), cols as i32, b as i32, rows as i32);
            let warps = (b * cols / HAD) as u32;
            let cfg = LaunchConfig { grid_dim: (warps.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&quant);
            l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&hs).arg(&ci).arg(&bi);
            // SAFETY: xs holds b*cols floats; xq b*cols/2 bytes; xd b*cols/32 floats; cols a multiple of 128.
            unsafe { l.launch(cfg) }.unwrap();
            let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&mma);
            l.arg(&ws).arg(&xq).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
            // SAFETY: ws holds card_rows' rows*cols/2 bytes then rows*cols/32 f16; xq, xd as above; y b*rows floats.
            unsafe { l.launch(cfg) }.unwrap();
            let (got_q, got_d, got_y) = (stream.clone_dtoh(&xq).unwrap(), stream.clone_dtoh(&xd).unwrap(), stream.clone_dtoh(&y).unwrap());
            assert!(got_q == pack_s4(&want_q), "{rows} x {cols}: the tokens rounded to int4 differ from the CPU's");
            assert!(got_d.iter().zip(&want_d).all(|(a, b)| a.to_bits() == b.to_bits()), "{rows} x {cols}: the tokens' scales differ from the CPU's");
            let top = want_y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let worst = got_y.iter().zip(&want_y).fold(0.0f64, |m, (g, w)| m.max((*g as f64 - w).abs())) / top;
            // How near the 4-bit product comes to the f32 one: the gear's loss, printed, not judged here.
            let mut exact = vec![0.0f64; b * rows];
            for c in 0..b {
                for r in 0..rows {
                    exact[c * rows + r] = (0..cols).map(|k| w[r * cols + k] as f64 * x[c * cols + k] as f64).sum();
                }
            }
            let etop = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let loss = got_y.iter().zip(&exact).fold(0.0f64, |m, (g, e)| m.max((*g as f64 - e).abs())) / etop;
            println!("{rows} x {cols} over {b}: {worst:.2e} from the integer sums, {loss:.3} from f32 W x (of the largest)");
            assert!(worst <= 1e-5, "{rows} x {cols} over {b}: the card is {worst:.2e} of the largest output from the integer sums");
        }
    }

    /// G23's kill bar (docs/WARP_GEARBOX.md: the int4 mma under 1.4x the int8 kernel on a 64-row
    /// expert kills the W4A4 gear): q4h_mma_gemm against q8_mma_gemm over a 30B expert's gate (768 x
    /// 2048) and down (2048 x 768), 64 tokens, the GEMM alone and with its activations' rounding
    /// (quant_q4h, which also turns them, against quant_q8).  just remote quiet gpu-test w4a4_bench
    #[test]
    #[ignore]
    fn w4a4_bench() {
        use crate::q4h::{card_rows, RotatedQ4, HAD};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_alone();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |n: &str| module.load_function(n).unwrap();
        let (q8, mma8, q4, mma4) = (f("quant_q8"), f("q8_mma_gemm"), f("quant_q4h"), f("q4h_mma_gemm"));
        let mut seed = 0x0023_4ada_be4c_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let b = 64usize;
        let reps = 200;
        let time = |run: &mut dyn FnMut()| {
            run();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                run();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64 * 1e6
        };
        for (name, rows, cols) in [("gate", 768usize, 2048usize), ("down", 2048, 768)] {
            let nblk = cols / 32;
            let mut raw8 = Vec::with_capacity(rows * nblk * 34);
            let mut raw4 = Vec::with_capacity(rows * nblk * 18);
            for _ in 0..rows * nblk {
                raw8.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw8.extend((0..32).map(|_| (rnd() % 255) as u8));
                raw4.extend(half::f16::from_f32(0.0005 + (rnd() % 1000) as f32 * 2e-5).to_le_bytes());
                raw4.extend((0..16).map(|_| rnd() as u8));
            }
            let w8 = stream.clone_htod(&split_q8_0(&raw8, cols)).unwrap();
            let w4 = stream.clone_htod(&card_rows(&RotatedQ4 { bytes: &raw4, rows, cols })).unwrap();
            let x: Vec<f32> = (0..b * cols).map(|_| ((rnd() % 2_000_001) as f32 / 1e6 - 1.0) * 3.0).collect();
            let xs = stream.clone_htod(&x).unwrap();
            let (mut xq8, mut xq4) = (stream.alloc_zeros::<u8>(b * cols).unwrap(), stream.alloc_zeros::<u8>(b * cols / 2).unwrap());
            let mut xd = stream.alloc_zeros::<f32>(b * nblk).unwrap();
            let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let (ri, ci, bi, nb, hs) = (rows as i32, cols as i32, b as i32, (b * nblk) as i32, 1.0f32 / (HAD as f32).sqrt());
            let gemm = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let qc8 = LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let qc4 = LaunchConfig { grid_dim: (((b * cols / HAD) as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY, every launch below: xs b*cols floats; xq8 b*cols bytes, xq4 b*cols/2; xd b*cols/32
            // floats; w8 rows*cols/32 Q8_0 blocks split, w4 card_rows' rows*cols/2 bytes and the scales;
            // y b*rows floats.
            let mut round8 = || {
                let mut l = stream.launch_builder(&q8);
                l.arg(&xs).arg(&mut xq8).arg(&mut xd).arg(&nb);
                unsafe { l.launch(qc8) }.unwrap();
            };
            round8();
            let mut only8 = || {
                let mut l = stream.launch_builder(&mma8);
                l.arg(&w8).arg(&xq8).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                unsafe { l.launch(gemm) }.unwrap();
            };
            let g8 = time(&mut only8);
            let mut both8 = || {
                let mut l = stream.launch_builder(&q8);
                l.arg(&xs).arg(&mut xq8).arg(&mut xd).arg(&nb);
                unsafe { l.launch(qc8) }.unwrap();
                let mut l = stream.launch_builder(&mma8);
                l.arg(&w8).arg(&xq8).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                unsafe { l.launch(gemm) }.unwrap();
            };
            let t8 = time(&mut both8);
            let mut round4 = || {
                let mut l = stream.launch_builder(&q4);
                l.arg(&xs).arg(&mut xq4).arg(&mut xd).arg(&hs).arg(&ci).arg(&bi);
                unsafe { l.launch(qc4) }.unwrap();
            };
            round4();
            let mut only4 = || {
                let mut l = stream.launch_builder(&mma4);
                l.arg(&w4).arg(&xq4).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                unsafe { l.launch(gemm) }.unwrap();
            };
            let g4 = time(&mut only4);
            let mut both4 = || {
                let mut l = stream.launch_builder(&q4);
                l.arg(&xs).arg(&mut xq4).arg(&mut xd).arg(&hs).arg(&ci).arg(&bi);
                unsafe { l.launch(qc4) }.unwrap();
                let mut l = stream.launch_builder(&mma4);
                l.arg(&w4).arg(&xq4).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                unsafe { l.launch(gemm) }.unwrap();
            };
            let t4 = time(&mut both4);
            println!("w4a4_bench {name} {rows} x {cols}, {b} tokens: GEMM int8 {g8:.1} us, int4 {g4:.1} us ({:.2}x); with rounding int8 {t8:.1} us, int4 {t4:.1} us ({:.2}x)", g8 / g4, t8 / t4);
        }
    }

    /// `v` rounded again to int8 with one scale for all of it, amax / 127, nearest even.
    fn round_whole(v: &[f32]) -> (Vec<i8>, f32) {
        let s = v.iter().fold(0f32, |m, a| m.max(a.abs())) / 127.0;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        (v.iter().map(|a| (a * inv).round_ties_even() as i8).collect(), s)
    }

    /// The fast prompt's GEMM on the CPU: every weight row (each value its own Q8_0 block's int8 times
    /// that block's scale) rounded again with one scale for the whole row, every token's f32 values
    /// rounded once with one scale for the token, the products summed exactly as integers over all of
    /// cols, then `sum * s_row * s_token`.
    fn fast_reference(q: &[i8], dw: &[f32], x: &[f32], rows: usize, cols: usize, b: usize) -> (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>, Vec<f32>) {
        let nblk = cols / 32;
        let whole = |n: usize, v: &dyn Fn(usize, usize) -> f32| -> (Vec<i8>, Vec<f32>) {
            let (mut out, mut s) = (Vec::new(), Vec::new());
            for r in 0..n {
                let (rq, rs) = round_whole(&(0..cols).map(|i| v(r, i)).collect::<Vec<f32>>());
                out.extend(rq);
                s.push(rs);
            }
            (out, s)
        };
        let (wq, ws) = whole(rows, &|r, i| q[r * cols + i] as f32 * dw[r * nblk + i / 32]);
        let (tq, ts) = whole(b, &|r, i| x[r * cols + i]);
        let mut y = vec![0f32; b * rows];
        for c in 0..b {
            for r in 0..rows {
                let sum: i32 = (0..cols).map(|i| wq[r * cols + i] as i32 * tq[c * cols + i] as i32).sum();
                y[c * rows + r] = sum as f32 * ws[r] * ts[c];
            }
        }
        (wq, ws, tq, ts, y)
    }

    #[test]
    fn the_fast_gemm_rounds_each_weight_row_and_each_token_once_and_sums_them_as_the_cpu_reference_does() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // Two row tiles, three blocks a row, 70 tokens: one full column tile and a ragged one. Row 5's
        // scales and token 3's values are all zero: a zero scale rounds to zeros, not to NaN.
        let (rows, cols, b) = (128usize, 96usize, 70usize);
        let nblk = cols / 32;
        let mut seed = 0x5eed_fa57_0bad_cafeu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let q: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 255) as i8).collect();
        let mut dh: Vec<half::f16> = (0..rows * nblk).map(|_| half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5)).collect();
        dh[5 * nblk..6 * nblk].fill(half::f16::ZERO);
        let mut x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
        x[3 * cols..4 * cols].fill(0.0);
        let mut raw = Vec::new();
        for r in 0..rows {
            for k in 0..nblk {
                raw.extend(dh[r * nblk + k].to_le_bytes());
                raw.extend(q[r * cols + k * 32..r * cols + k * 32 + 32].iter().map(|&v| v as u8));
            }
        }
        let dw: Vec<f32> = dh.iter().map(|h| h.to_f32()).collect();
        let (want_wq, want_ws, want_tq, want_ts, want_y) = fast_reference(&q, &dw, &x, rows, cols, b);

        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (rows_f, tokens_f, fast) = (
            module.load_function("q8_rows").unwrap(),
            module.load_function("q8_tokens").unwrap(),
            module.load_function("q8_fast_gemm").unwrap(),
        );
        let w = stream.clone_htod(&split_q8_0(&raw, cols)).unwrap();
        let mut wf = stream.alloc_zeros::<u8>(rows * cols + 4 * rows).unwrap();
        let xs = stream.clone_htod(&x).unwrap();
        let mut tq = stream.alloc_zeros::<u8>(b * cols).unwrap();
        let mut ts = stream.alloc_zeros::<f32>(b).unwrap();
        let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
        let (ri, ci, bi) = (rows as i32, cols as i32, b as i32);
        let mut l = stream.launch_builder(&rows_f);
        l.arg(&w).arg(&mut wf).arg(&ri).arg(&ci);
        // SAFETY: w holds rows*cols/32 Q8_0 blocks split; wf rows*cols bytes and rows f32.
        unsafe { l.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut l = stream.launch_builder(&tokens_f);
        l.arg(&xs).arg(&mut tq).arg(&mut ts).arg(&ci);
        // SAFETY: xs holds b*cols floats, cols a multiple of 4 and at most 4096; tq b*cols bytes; ts b floats.
        unsafe { l.launch(LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut l = stream.launch_builder(&fast);
        l.arg(&wf).arg(&tq).arg(&ts).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
        // SAFETY: wf as above; tq, ts as above; y b*rows floats.
        unsafe { l.launch(LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let wf = stream.clone_dtoh(&wf).unwrap();
        let got_wq: Vec<i8> = wf[..rows * cols].iter().map(|&v| v as i8).collect();
        let got_ws: Vec<f32> = wf[rows * cols..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let got_tq: Vec<i8> = stream.clone_dtoh(&tq).unwrap().iter().map(|&v| v as i8).collect();
        let (got_ts, got_y) = (stream.clone_dtoh(&ts).unwrap(), stream.clone_dtoh(&y).unwrap());
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert_eq!(got_wq, want_wq, "the weights rounded again per row");
        assert!(same(&got_ws, &want_ws), "the weight rows' scales");
        assert_eq!(got_tq, want_tq, "the tokens rounded once per token, from f32");
        assert!(same(&got_ts, &want_ts), "the tokens' scales");
        let bad = got_y.iter().zip(&want_y).position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(bad.is_none(), "y[{}] = {} on the card, {} by the reference", bad.unwrap_or(0), got_y[bad.unwrap_or(0)], want_y[bad.unwrap_or(0)]);
    }

    #[test]
    fn one_launch_over_three_matrices_leaves_the_bits_of_three_launches() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        let mut seed = 0x77aa_1234_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (quant, mma, mma3) = (
            module.load_function("quant_q8").unwrap(),
            module.load_function("q8_mma_gemm").unwrap(),
            module.load_function("q8_mma_gemm3").unwrap(),
        );
        // The 0.6B's q, k, v (then gate, up, and nothing) over 70 columns: a full tile and a ragged one.
        // A ragged row count proves a group's last tile stops at its own rows.
        let (cols, b) = (1024usize, 70usize);
        for rows in [[2048usize, 1024, 1024], [3072, 3072, 0], [2048, 96, 40]] {
            let nblk = cols / 32;
            let x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
            let xs = stream.clone_htod(&x).unwrap();
            let mut xq = stream.alloc_zeros::<u8>(b * cols).unwrap();
            let mut xd = stream.alloc_zeros::<f32>(b * nblk).unwrap();
            let nb = (b * nblk) as i32;
            let mut l = stream.launch_builder(&quant);
            l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&nb);
            // SAFETY: xs holds b*cols floats; xq b*cols bytes; xd b*cols/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let ws: Vec<_> = rows
                .iter()
                .map(|&r| {
                    let raw: Vec<u8> = (0..r * nblk)
                        .flat_map(|_| {
                            let d = half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5).to_le_bytes();
                            d.into_iter().chain((0..32).map(|_| (rnd() % 255) as u8)).collect::<Vec<u8>>()
                        })
                        .collect();
                    stream.clone_htod(&split_q8_0(&raw, cols).iter().copied().chain([0u8]).collect::<Vec<u8>>()).unwrap()
                })
                .collect();
            let (ci, bi) = (cols as i32, b as i32);
            let mut want = Vec::new();
            for (w, &r) in ws.iter().zip(&rows) {
                let mut y = stream.alloc_zeros::<f32>((b * r).max(1)).unwrap();
                if r > 0 {
                    let ri = r as i32;
                    let mut l = stream.launch_builder(&mma);
                    l.arg(w).arg(&xq).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                    let cfg = LaunchConfig { grid_dim: super::mma_grid((r as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    // SAFETY: w holds r*cols/32 Q8_0 blocks; xq, xd as above; y b*r floats.
                    unsafe { l.launch(cfg) }.unwrap();
                }
                want.push(stream.clone_dtoh(&y).unwrap());
            }
            let mut ys: Vec<_> = rows.iter().map(|&r| stream.alloc_zeros::<f32>((b * r).max(1)).unwrap()).collect();
            let r = rows.map(|r| r as i32);
            let tiles: u32 = rows.iter().map(|&r| (r as u32).div_ceil(64)).sum();
            let [y0, y1, y2] = &mut ys[..] else { unreachable!() };
            let mut l = stream.launch_builder(&mma3);
            l.arg(&ws[0]).arg(y0).arg(&r[0]).arg(&ws[1]).arg(y1).arg(&r[1]).arg(&ws[2]).arg(y2).arg(&r[2]);
            l.arg(&xq).arg(&xd).arg(&ci).arg(&bi);
            let cfg = LaunchConfig { grid_dim: super::mma_grid(tiles, b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: each w holds its rows*cols/32 Q8_0 blocks and each y b*rows floats; xq, xd as above.
            unsafe { l.launch(cfg) }.unwrap();
            for (i, y) in ys.iter().enumerate() {
                let got = stream.clone_dtoh(y).unwrap();
                let bad = got.iter().zip(&want[i]).position(|(a, b)| a.to_bits() != b.to_bits());
                assert!(bad.is_none(), "rows {rows:?}, matrix {i}: y[{bad:?}] differs from its own launch");
            }
        }
    }

    /// The softmax's exponentials are the CPU's bits: level 6's `sm_exp<1>` is `attn8::exp_q` and
    /// level 10's `sm_exp<2>` is `attn8::exp_s`, each of `attn8::exp_q_in(d)`, for 2^22 differences d
    /// from 0 down to -48 and the edges: a masked score, a tiny one, and past the exponent's floor.
    #[test]
    fn the_cards_softmax_exponentials_are_the_cpus_bit_for_bit() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        let n = 1usize << 22;
        let mut d: Vec<f32> = (0..n).map(|i| -(i as f32) * (48.0 / n as f32)).collect();
        d.extend([-3.0e38f32, -1e-30, -0.0, -88.0, -90.0, -150.0, -1e4]);
        let probe = r#"
extern "C" __global__ void sm_exp_probe(float* q, float* s, const float* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { q[i] = sm_exp<1>(d[i]); s[i] = sm_exp<2>(d[i]); }
}
"#;
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(format!("{}{probe}", super::KERNELS_MMA), opts).unwrap()).unwrap();
        let k = m.load_function("sm_exp_probe").unwrap();
        let stream = ctx.new_stream().unwrap();
        let ni = d.len() as i32;
        let dd = stream.clone_htod(&d).unwrap();
        let (mut q, mut s) = (stream.alloc_zeros::<f32>(d.len()).unwrap(), stream.alloc_zeros::<f32>(d.len()).unwrap());
        let mut l = stream.launch_builder(&k);
        l.arg(&mut q).arg(&mut s).arg(&dd).arg(&ni);
        // SAFETY: q, s and d hold n floats; each thread reads and writes its own one.
        unsafe { l.launch(LaunchConfig { grid_dim: ((ni as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let (q, s) = (stream.clone_dtoh(&q).unwrap(), stream.clone_dtoh(&s).unwrap());
        for (name, got, cpu) in [("exp_q", &q, crate::attn8::exp_q as fn(i32) -> f32), ("exp_s", &s, crate::attn8::exp_s)] {
            let bad = d.iter().zip(got.iter()).find(|&(&x, g)| g.to_bits() != cpu(crate::attn8::exp_q_in(x)).to_bits());
            assert!(bad.is_none(), "the card's {name} of {bad:?} is not the CPU's {:?}", bad.map(|(&x, _)| cpu(crate::attn8::exp_q_in(x))));
        }
    }

    #[test]
    fn every_sum_an_int8_mma_block_can_make_turns_to_the_float_a_cast_gives() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // Every c with |c| < 2^22: both signs, zero, and the extremes a block of 32 int8 products
        // reaches (±32 * 128 * 127 = ±520 192) with room to spare.
        const LIM: i32 = (1 << 22) - 1;
        let n = (2 * LIM + 1) as usize;
        let probe = r#"
extern "C" __global__ void i2f_exact_probe(float* out, int lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i2f_exact(lo + i);
}
"#;
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(format!("{}{probe}", super::KERNELS_MMA), opts).unwrap()).unwrap();
        let k = m.load_function("i2f_exact_probe").unwrap();
        let stream = ctx.new_stream().unwrap();
        let mut out = stream.alloc_zeros::<f32>(n).unwrap();
        let (lo, ni) = (-LIM, n as i32);
        let mut l = stream.launch_builder(&k);
        l.arg(&mut out).arg(&lo).arg(&ni);
        // SAFETY: out holds n floats; each thread writes its own one.
        unsafe { l.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got = stream.clone_dtoh(&out).unwrap();
        let bad = got.iter().enumerate().find(|&(i, v)| v.to_bits() != ((i as i32 - LIM) as f32).to_bits());
        assert!(bad.is_none(), "i2f_exact({}) = {:?}, not the cast", bad.map_or(0, |(i, _)| i as i32 - LIM), bad.map(|(_, v)| *v));
    }

    #[test]
    fn a_centre_and_value_scales_carried_across_chunks_are_the_bits_of_a_walk_from_position_0() {
        use cudarc::driver::PushKernelArg;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // The 0.6B's 1024 dimensions over 1300 positions, read as three chunks ending off the walk's
        // 256-position tiles. Keys carry a per-dimension offset, as real keys do.
        let (kvd, ends) = (1024usize, [300usize, 812, 1300]);
        let top = *ends.last().unwrap();
        let mut seed = 0x0c4a_77ed_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let kh: Vec<u16> = (0..top * kvd).map(|i| half::f16::from_f32(((i % kvd * 37) % 11) as f32 - 5.0 + (rnd() % 2001) as f32 * 1e-3 - 1.0).to_bits()).collect();
        let vh: Vec<u16> = (0..top * kvd).map(|_| half::f16::from_f32((rnd() % 4001) as f32 * 1e-3 - 2.0).to_bits()).collect();
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |name: &str| m.load_function(name).unwrap();
        let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
        let (whole_c, whole_v, carry_c, carry_v) = (f("key_centre"), f("vals_scale"), f("key_centre_carry"), f("vals_scale_carry"));
        let (mut sums, mut maxes) = (stream.alloc_zeros::<f32>(kvd).unwrap(), stream.alloc_zeros::<f32>(kvd).unwrap());
        let kvdi = kvd as i32;
        let mut from = 0i32;
        for end in ends {
            let endi = end as i32;
            let out = |func: &cudarc::driver::CudaFunction, cache: &cudarc::driver::CudaSlice<u16>, carry: Option<&mut cudarc::driver::CudaSlice<f32>>| {
                let mut o = stream.alloc_zeros::<f32>(kvd).unwrap();
                let mut l = stream.launch_builder(func);
                l.arg(cache).arg(&mut o);
                if let Some(c) = carry {
                    l.arg(c).arg(&from);
                }
                l.arg(&endi).arg(&kvdi);
                // SAFETY: the cache holds top*kvd halves and end <= top; o and the carry kvd floats.
                unsafe { l.launch(super::prep_columns(kvd)) }.unwrap();
                stream.clone_dtoh(&o).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
            };
            let (want_c, want_v) = (out(&whole_c, &kc, None), out(&whole_v, &vc, None));
            let (got_c, got_v) = (out(&carry_c, &kc, Some(&mut sums)), out(&carry_v, &vc, Some(&mut maxes)));
            let bad = got_c.iter().zip(&want_c).position(|(a, b)| a != b);
            assert!(bad.is_none(), "positions {from}..{end}: centre {bad:?} carried differs from key_centre's walk from 0");
            let bad = got_v.iter().zip(&want_v).position(|(a, b)| a != b);
            assert!(bad.is_none(), "positions {from}..{end}: value scale {bad:?} carried differs from vals_scale's walk from 0");
            from = endi;
        }
    }

    #[test]
    fn level_threes_card_scores_are_the_cpus_and_its_attention_weighs_by_them() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        if !crate::quant::Packed8::available() {
            return println!("SKIPPED — no AVX-VNNI for the CPU's level-3 scores to compare with");
        }
        // 40 query rows at positions 100..139 over a 140-position f16 cache, 4 heads on 2 KV heads of
        // 128. Each key dimension carries a large offset, as real keys do, which centring takes off.
        let (hd, nh, nkv, b, p0) = (128usize, 4usize, 2usize, 40usize, 100usize);
        let (kvd, top, g) = (hd * nkv, p0 + b, nh / nkv);
        let mut seed = 0x6015_c4d0_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let kh: Vec<half::f16> = (0..top * kvd).map(|i| half::f16::from_f32(((i % kvd * 37) % 11) as f32 - 5.0 + (rnd() % 2001) as f32 * 1e-3 - 1.0)).collect();
        let vh: Vec<half::f16> = (0..top * kvd).map(|_| half::f16::from_f32((rnd() % 2001) as f32 * 1e-3 - 1.0)).collect();
        let q: Vec<f32> = (0..b * nh * hd).map(|_| (rnd() % 2001) as f32 * 1e-3 - 1.0).collect();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |name: &str| m.load_function(name).unwrap();
        let bits = |v: &[half::f16]| v.iter().map(|x| x.to_bits()).collect::<Vec<u16>>();
        let (kc, vc, qg) = (stream.clone_htod(&bits(&kh)).unwrap(), stream.clone_htod(&bits(&vh)).unwrap(), stream.clone_htod(&q).unwrap());
        let (mut centre, mut kq, mut ks) = (stream.alloc_zeros::<f32>(kvd).unwrap(), stream.alloc_zeros::<i8>(top * kvd).unwrap(), stream.alloc_zeros::<f32>(top * nkv).unwrap());
        let (mut qq, mut qd) = (stream.alloc_zeros::<i8>(b * nh * hd).unwrap(), stream.alloc_zeros::<f32>(b * nh).unwrap());
        let (topi, kvdi, nkvi, nhi, bi, nq) = (top as i32, kvd as i32, nkv as i32, nh as i32, b as i32, (b * nh) as i32);
        let (kc_f, keys_f, q_f) = (f("key_centre"), f("keys_q8"), f("queries_q8"));
        let mut l = stream.launch_builder(&kc_f);
        l.arg(&kc).arg(&mut centre).arg(&topi).arg(&kvdi);
        // SAFETY: kc holds top*kvd halves; centre kvd floats.
        unsafe { l.launch(super::prep_columns(kvd)) }.unwrap();
        let mut l = stream.launch_builder(&keys_f);
        let hs = 1.0f32 / (crate::q4h::HAD as f32).sqrt();
        l.arg(&kc).arg(&centre).arg(&mut kq).arg(&mut ks).arg(&nkvi).arg(&hs);
        // SAFETY: kc holds top*kvd halves, kq top*kvd bytes, ks top*nkv floats; one warp a (t, kvh).
        unsafe { l.launch(LaunchConfig { grid_dim: (top as u32, nkv as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut l = stream.launch_builder(&q_f);
        l.arg(&qg).arg(&mut qq).arg(&mut qd).arg(&nq).arg(&hs);
        // SAFETY: q holds b*nh heads of 128 floats, qq as many bytes, qd one float each.
        unsafe { l.launch(LaunchConfig { grid_dim: (((b * nh) as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let (kq_h, ks_h, qq_h, qd_h) = (stream.clone_dtoh(&kq).unwrap(), stream.clone_dtoh(&ks).unwrap(), stream.clone_dtoh(&qq).unwrap(), stream.clone_dtoh(&qd).unwrap());
        // The CPU's level 3 over the same keys, widened into qwen3's blocks of 8 positions.
        const L: usize = crate::attn8::LANES;
        let mut kf = vec![0f32; top.div_ceil(L) * kvd * L];
        for p in 0..top {
            for e in 0..kvd {
                kf[p / L * kvd * L + e * L + p % L] = kh[p * kvd + e].to_f32();
            }
        }
        let keys = crate::attn8::KeysQ8::of(&kf, top, hd, nkv);
        let toks = crate::attn8::queries(&q, hd, None);
        let card_score = |i: usize, t: usize| -> f32 {
            let kvh = (i % nh) / g;
            let dot: i32 = (0..hd).map(|d| qq_h[i * hd + d] as i32 * kq_h[t * kvd + kvh * hd + d] as i32).sum();
            dot as f32 * ((qd_h[i] * scale) * ks_h[t * nkv + kvh])
        };
        for i in 0..b * nh {
            let kvh = (i % nh) / g;
            for t in 0..top {
                let (got, want) = (card_score(i, t), keys.scores(t / L, kvh, &toks, i, scale)[t % L]);
                assert_eq!(got.to_bits(), want.to_bits(), "query head {i}, position {t}: the card scores {got}, the CPU {want}");
            }
        }
        // The attention: weighed by those scores (a host softmax over them, its values the cache's), to
        // within the f16 rounding of the probabilities, and not the f16 scores' attention.
        let posp = stream.clone_htod(&[p0 as i32]).unwrap();
        let cfg = LaunchConfig { grid_dim: (nkv as u32, ((b * g) as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (mut a8, mut a16) = (stream.alloc_zeros::<f32>(b * nh * hd).unwrap(), stream.alloc_zeros::<f32>(b * nh * hd).unwrap());
        let (q8_f, h_f) = (f("attn_mma_q8"), f("attn_mma_h"));
        let mut l = stream.launch_builder(&q8_f);
        l.arg(&mut a8).arg(&qq).arg(&qd).arg(&kq).arg(&ks).arg(&vc).arg(&nhi).arg(&nkvi).arg(&posp).arg(&scale).arg(&bi);
        // SAFETY: as attn_mma_h, with the bytes and scales made above for every position below top.
        unsafe { l.launch(cfg) }.unwrap();
        let mut l = stream.launch_builder(&h_f);
        l.arg(&mut a16).arg(&qg).arg(&kc).arg(&vc).arg(&nhi).arg(&nkvi).arg(&posp).arg(&scale).arg(&bi);
        // SAFETY: q holds b*nh*128 floats, the caches top*kvd halves, att b*nh*128 floats.
        unsafe { l.launch(cfg) }.unwrap();
        let (got, other) = (stream.clone_dtoh(&a8).unwrap(), stream.clone_dtoh(&a16).unwrap());
        let mut worst = 0f32;
        for i in 0..b * nh {
            let (kvh, pos) = ((i % nh) / g, p0 + i / nh);
            let s: Vec<f64> = (0..=pos).map(|t| card_score(i, t) as f64).collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let sum: f64 = w.iter().sum();
            for d in 0..hd {
                let want = (0..=pos).map(|t| w[t] * vh[t * kvd + kvh * hd + d].to_f32() as f64).sum::<f64>() / sum;
                worst = worst.max((got[i * hd + d] as f64 - want).abs() as f32);
            }
        }
        assert!(worst < 2e-3, "level 3's attention is {worst} from the one its scores give");
        assert!(got.iter().zip(&other).any(|(a, b)| a.to_bits() != b.to_bits()), "level 3 attends as the f16 scores do");

        // Level 6 (W-L6a): the same scores weighed by attn8::exp_q, as the kernel walks them — 64
        // positions a tile, each tile's weights against the running maximum and the sums so far
        // rescaled by exp_q of the old maximum's drop. Nearer that than the exact softmax, by far.
        let mut a6 = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
        let x_f = f("attn_mma_q8x");
        let mut l = stream.launch_builder(&x_f);
        l.arg(&mut a6).arg(&qq).arg(&qd).arg(&kq).arg(&ks).arg(&vc).arg(&nhi).arg(&nkvi).arg(&posp).arg(&scale).arg(&bi);
        // SAFETY: as attn_mma_q8's launch above.
        unsafe { l.launch(cfg) }.unwrap();
        let got6 = stream.clone_dtoh(&a6).unwrap();
        let ex = |x: f32| crate::attn8::exp_q(crate::attn8::exp_q_in(x)) as f64;
        let (mut by_q, mut by_e, mut worst6) = (0f64, 0f64, 0f64);
        for i in 0..b * nh {
            let (kvh, pos) = ((i % nh) / g, p0 + i / nh);
            let s: Vec<f32> = (0..=pos).map(|t| card_score(i, t)).collect();
            let v = |t: usize, d: usize| vh[t * kvd + kvh * hd + d].to_f32() as f64;
            let (mut m, mut sum, mut acc) = (-3.0e38f32, 0f64, vec![0f64; hd]);
            for t0 in (0..=pos).step_by(64) {
                let t1 = (t0 + 64).min(pos + 1);
                let x = s[t0..t1].iter().fold(m, |a, &b| a.max(b));
                let a = ex(m - x);
                sum *= a;
                acc.iter_mut().for_each(|o| *o *= a);
                for (t, &st) in (t0..t1).zip(&s[t0..t1]) {
                    let w = ex(st - x);
                    sum += w;
                    acc.iter_mut().enumerate().for_each(|(d, o)| *o += w * v(t, d));
                }
                m = x;
            }
            let mx = s.iter().fold(f32::MIN, |a, &b| a.max(b));
            let we: Vec<f64> = s.iter().map(|&x| ((x - mx) as f64).exp()).collect();
            let se: f64 = we.iter().sum();
            for d in 0..hd {
                let (want_q, want_e) = (acc[d] / sum, (0..=pos).map(|t| we[t] * v(t, d)).sum::<f64>() / se);
                let g6 = got6[i * hd + d] as f64;
                by_q += (g6 - want_q).powi(2);
                by_e += (g6 - want_e).powi(2);
                worst6 = worst6.max((g6 - want_q).abs());
            }
        }
        println!("level 6: worst {worst6:e} from exp_q's weights; squared distance {by_q:e} to them, {by_e:e} to the exact softmax's");
        assert!(worst6 < 2e-3, "level 6's attention is {worst6} from the one exp_q's weights give");
        assert!(by_q < 0.25 * by_e, "level 6 is no nearer exp_q's weights ({by_q:e}) than the exact softmax's ({by_e:e})");
        assert!(got6.iter().zip(&got).any(|(a, b)| a.to_bits() != b.to_bits()), "level 6 attends as level 3 does");

        // Level 9 (W-L9a): the values to i8 at one scale a (KV head, dimension), byte for byte the
        // CPU's attn8::ValsQ8; then level 6's walk with each tile's weights rounded to u8 against the
        // running maximum (steps of 1/255, down after attn8::dither of the position) and summed with
        // those bytes in i32. Within f32's summing of that walk, and far nearer it than level 6.
        let tiles = top.div_ceil(64);
        let (mut vs, mut vq) = (stream.alloc_zeros::<f32>(kvd).unwrap(), stream.alloc_zeros::<i8>(tiles * nkv * hd * 64).unwrap());
        let (vs_f, vq_f) = (f("vals_scale"), f("vals_q8"));
        let mut l = stream.launch_builder(&vs_f);
        l.arg(&vc).arg(&mut vs).arg(&topi).arg(&kvdi);
        // SAFETY: vc holds top*kvd halves; vs kvd floats.
        unsafe { l.launch(super::prep_columns(kvd)) }.unwrap();
        let mut l = stream.launch_builder(&vq_f);
        l.arg(&vc).arg(&vs).arg(&mut vq).arg(&topi).arg(&nkvi);
        // SAFETY: vc holds top*kvd halves, vq tiles*nkv*128*64 bytes; one block of 128 a (tile, kvh).
        unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let (vs_h, vq_h) = (stream.clone_dtoh(&vs).unwrap(), stream.clone_dtoh(&vq).unwrap());
        let vf: Vec<Vec<f32>> = (0..nkv).map(|kvh| (0..top * hd).map(|i| vh[i / hd * kvd + kvh * hd + i % hd].to_f32()).collect()).collect();
        let parts: Vec<&[f32]> = vf.iter().map(|v| v.as_slice()).collect();
        let vals = crate::attn8::ValsQ8::of(&parts, top, hd);
        // A tile's 64 positions in the order the kernel's u8 P fragments take them.
        let perm = |j: usize| {
            let (nt, w) = (j / 8, j % 8);
            nt / 4 * 32 + nt % 4 / 2 * 16 + w / 2 * 4 + nt % 2 * 2 + w % 2
        };
        let card_v = |kvh: usize, t: usize, d: usize| vq_h[((t / 64 * nkv + kvh) * hd + d) * 64 + perm(t % 64)];
        for kvh in 0..nkv {
            for d in 0..hd {
                assert_eq!(vs_h[kvh * hd + d].to_bits(), vals.scale_of(kvh, d).to_bits(), "KV head {kvh}, dimension {d}: the value scale");
                for t in 0..tiles * 64 {
                    let want = if t < top { vals.byte(kvh, t, d) } else { 0 };
                    assert_eq!(card_v(kvh, t, d), want, "KV head {kvh}, position {t}, dimension {d}: the value byte");
                }
            }
        }
        let mut a9 = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
        let p_f = f("attn_mma_q8p");
        let mut l = stream.launch_builder(&p_f);
        l.arg(&mut a9).arg(&qq).arg(&qd).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&nhi).arg(&nkvi).arg(&posp).arg(&scale).arg(&bi);
        // SAFETY: as attn_mma_q8x's launch, the values from the bytes and scales just made.
        unsafe { l.launch(cfg) }.unwrap();
        let got9 = stream.clone_dtoh(&a9).unwrap();
        let (mut by_9, mut by_6, mut worst9) = (0f64, 0f64, 0f64);
        for i in 0..b * nh {
            let (kvh, pos) = ((i % nh) / g, p0 + i / nh);
            let s: Vec<f32> = (0..=pos).map(|t| card_score(i, t)).collect();
            let (mut m, mut sum, mut acc) = (-3.0e38f32, 0f64, vec![0f64; hd]);
            for t0 in (0..=pos).step_by(64) {
                let t1 = (t0 + 64).min(pos + 1);
                let x = s[t0..t1].iter().fold(m, |a, &b| a.max(b));
                let a = ex(m - x);
                sum *= a;
                acc.iter_mut().for_each(|o| *o *= a);
                for (t, &st) in (t0..t1).zip(&s[t0..t1]) {
                    let w = crate::attn8::exp_q(crate::attn8::exp_q_in(st - x));
                    sum += w as f64;
                    let u = ((w * 255.0 + crate::attn8::dither(t)).floor() as i32).clamp(0, 255) as f64;
                    acc.iter_mut().enumerate().for_each(|(d, o)| *o += u * card_v(kvh, t, d) as f64 / 255.0);
                }
                m = x;
            }
            for d in 0..hd {
                let want = acc[d] * vs_h[kvh * hd + d] as f64 / sum;
                let g9 = got9[i * hd + d] as f64;
                by_9 += (g9 - want).powi(2);
                by_6 += (g9 - got6[i * hd + d] as f64).powi(2);
                worst9 = worst9.max((g9 - want).abs());
            }
        }
        println!("level 9: worst {worst9:e} from its u8 walk; squared distance {by_9:e} to it, {by_6:e} to level 6's attention");
        assert!(worst9 < 1e-4, "level 9's attention is {worst9} from the one its u8 weights and i8 values give");
        assert!(by_9 < 0.01 * by_6, "level 9 is no nearer its u8 walk ({by_9:e}) than level 6's attention ({by_6:e})");

        // Level 10 (every gear): q8ps, the same u8 walk weighed by attn8::exp_s. Within f32's summing
        // of that walk, and nearer it than level 9's exp_q walk.
        let mut a10 = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
        let ps_f = f("attn_mma_q8ps");
        let mut l = stream.launch_builder(&ps_f);
        l.arg(&mut a10).arg(&qq).arg(&qd).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&nhi).arg(&nkvi).arg(&posp).arg(&scale).arg(&bi);
        // SAFETY: as attn_mma_q8p's launch above, on the same bytes and scales.
        unsafe { l.launch(cfg) }.unwrap();
        let got10 = stream.clone_dtoh(&a10).unwrap();
        let (mut by_10, mut by_9q, mut worst10) = (0f64, 0f64, 0f64);
        for i in 0..b * nh {
            let (kvh, pos) = ((i % nh) / g, p0 + i / nh);
            let s: Vec<f32> = (0..=pos).map(|t| card_score(i, t)).collect();
            let (mut m, mut sum, mut acc) = (-3.0e38f32, 0f64, vec![0f64; hd]);
            let es = |x: f32| crate::attn8::exp_s(crate::attn8::exp_q_in(x));
            for t0 in (0..=pos).step_by(64) {
                let t1 = (t0 + 64).min(pos + 1);
                let x = s[t0..t1].iter().fold(m, |a, &b| a.max(b));
                let a = es(m - x) as f64;
                sum *= a;
                acc.iter_mut().for_each(|o| *o *= a);
                for (t, &st) in (t0..t1).zip(&s[t0..t1]) {
                    let w = es(st - x);
                    sum += w as f64;
                    let u = ((w * 255.0 + crate::attn8::dither(t)).floor() as i32).clamp(0, 255) as f64;
                    acc.iter_mut().enumerate().for_each(|(d, o)| *o += u * card_v(kvh, t, d) as f64 / 255.0);
                }
                m = x;
            }
            for d in 0..hd {
                let want = acc[d] * vs_h[kvh * hd + d] as f64 / sum;
                let g10 = got10[i * hd + d] as f64;
                by_10 += (g10 - want).powi(2);
                by_9q += (g10 - got9[i * hd + d] as f64).powi(2);
                worst10 = worst10.max((g10 - want).abs());
            }
        }
        println!("level 10: worst {worst10:e} from its exp_s u8 walk; squared distance {by_10:e} to it, {by_9q:e} to level 9's attention");
        assert!(worst10 < 1e-4, "level 10's attention is {worst10} from the one its exp_s u8 weights and i8 values give");
        assert!(by_10 < 0.01 * by_9q, "level 10 is no nearer its exp_s u8 walk ({by_10:e}) than level 9's attention ({by_9q:e})");
    }

    #[test]
    fn the_int8_mma_gemm_gives_the_bits_of_its_arithmetic_done_on_the_host() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // Exact: each block of 32 summed in int32, then acc = fma(sum, d_w * d_x, acc), block after
        // block. Fast: the whole row's int32 sum times the row's scale times the token's. Ragged rows,
        // columns and a block count that is not a whole number of stages.
        let mut seed = 0x625a_0025_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (gemm, fast) = (mma.load_function("q8_mma_gemm").unwrap(), mma.load_function("q8_fast_gemm").unwrap());
        for (rows, cols, b) in [(200usize, 320usize, 70usize), (64, 128, 64), (1024, 1024, 33)] {
            let nblk = cols / 32;
            let q: Vec<i8> = (0..rows * cols).map(|_| (rnd() % 255) as i8).collect();
            let xq: Vec<i8> = (0..b * cols).map(|_| (rnd() % 255) as i8).collect();
            let dw: Vec<half::f16> = (0..rows * nblk).map(|_| half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5)).collect();
            let xd: Vec<f32> = (0..b * nblk).map(|_| 0.01 + (rnd() % 1000) as f32 * 1e-4).collect();
            let (ws, xt): (Vec<f32>, Vec<f32>) = ((0..rows).map(|_| 0.001 + (rnd() % 997) as f32 * 1e-5).collect(), (0..b).map(|_| 0.01 + (rnd() % 991) as f32 * 1e-4).collect());
            let bytes = |v: &[i8]| v.iter().map(|&x| x as u8).collect::<Vec<u8>>();
            let mut w = bytes(&q);
            w.extend(dw.iter().flat_map(|d| d.to_le_bytes()));
            let mut wf = bytes(&q);
            wf.extend(ws.iter().flat_map(|s| s.to_le_bytes()));
            let sum = |r: usize, c: usize, kb: std::ops::Range<usize>| -> i32 {
                kb.flat_map(|k| k * 32..k * 32 + 32).map(|i| q[r * cols + i] as i32 * xq[c * cols + i] as i32).sum()
            };
            let (dxq, dw_, dwf) = (stream.clone_htod(&bytes(&xq)).unwrap(), stream.clone_htod(&w).unwrap(), stream.clone_htod(&wf).unwrap());
            let (dxd, dxt) = (stream.clone_htod(&xd).unwrap(), stream.clone_htod(&xt).unwrap());
            let (ri, ci, bi) = (rows as i32, cols as i32, b as i32);
            let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            for is_fast in [false, true] {
                let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
                let mut l = stream.launch_builder(if is_fast { &fast } else { &gemm });
                l.arg(if is_fast { &dwf } else { &dw_ }).arg(&dxq).arg(if is_fast { &dxt } else { &dxd }).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                // SAFETY: w holds rows*cols int8 and their scales; xq b*cols int8, xd its scales; y b*rows floats.
                unsafe { l.launch(cfg) }.unwrap();
                let got = stream.clone_dtoh(&y).unwrap();
                for c in 0..b {
                    for r in 0..rows {
                        let want = if is_fast {
                            sum(r, c, 0..nblk) as f32 * ws[r] * xt[c]
                        } else {
                            (0..nblk).fold(0.0f32, |acc, k| (sum(r, c, k..k + 1) as f32).mul_add(dw[r * nblk + k].to_f32() * xd[c * nblk + k], acc))
                        };
                        let g = got[c * rows + r];
                        assert_eq!(g.to_bits(), want.to_bits(), "{rows}x{cols} by {b}, fast {is_fast}: y[{c}][{r}] = {g}, the host's {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn gate_and_up_with_swiglu_in_one_launch_round_to_the_bytes_of_the_three_launches() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        let mut seed = 0x5e19_0019_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |m: &std::sync::Arc<cudarc::driver::CudaModule>, name: &str| m.load_function(name).unwrap();
        let (quant, mma3, swiglu_q, gate_up) = (f(&mma, "quant_q8"), f(&mma, "q8_mma_gemm3"), f(&base, "swiglu_q8"), f(&mma, "q8_mma_gate_up"));
        let gate_up_q8 = f(&mma, "q8_mma_gate_up_q8");
        let q8 = |x: &cudarc::driver::CudaSlice<f32>, n: usize| {
            let (mut q, mut d) = (stream.alloc_zeros::<u8>(n).unwrap(), stream.alloc_zeros::<f32>(n / 32).unwrap());
            let nb = (n / 32) as i32;
            let mut l = stream.launch_builder(&quant);
            l.arg(x).arg(&mut q).arg(&mut d).arg(&nb);
            // SAFETY: x holds n floats, n a multiple of 32; q n bytes; d n/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            (q, d)
        };
        // The 0.6B's gate and up (3072 of 1024) and a ragged 96, over 70 columns: a full tile and a
        // ragged one.
        for (rows, cols, b) in [(3072usize, 1024usize, 70usize), (96, 256, 70)] {
            let nblk = cols / 32;
            let x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
            let (xq, xd) = q8(&stream.clone_htod(&x).unwrap(), b * cols);
            let mut mat = || {
                let raw: Vec<u8> = (0..rows * nblk)
                    .flat_map(|_| {
                        let d = half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5).to_le_bytes();
                        d.into_iter().chain((0..32).map(|_| (rnd() % 255) as u8)).collect::<Vec<u8>>()
                    })
                    .collect();
                stream.clone_htod(&split_q8_0(&raw, cols)).unwrap()
            };
            let (wg, wu) = (mat(), mat());
            let (ri, ci, bi, n) = (rows as i32, cols as i32, b as i32, (b * rows) as i32);
            let tiles = (rows as u32).div_ceil(64);
            // Today: gate and up in one launch, then swiglu_q8 rounds silu(gate) * up.
            let (mut g, mut u) = (stream.alloc_zeros::<f32>(b * rows).unwrap(), stream.alloc_zeros::<f32>(b * rows).unwrap());
            let mut none = stream.alloc_zeros::<f32>(1).unwrap();
            let zero = 0i32;
            let mut l = stream.launch_builder(&mma3);
            l.arg(&wg).arg(&mut g).arg(&ri).arg(&wu).arg(&mut u).arg(&ri).arg(&wg).arg(&mut none).arg(&zero);
            l.arg(&xq).arg(&xd).arg(&ci).arg(&bi);
            // SAFETY: wg and wu hold rows*cols/32 Q8_0 blocks; g and u b*rows floats; a third group of
            // no rows has no tiles; xq b*cols bytes and xd b*cols/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: super::mma_grid(2 * tiles, b), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let (mut wq, mut wd) = (stream.alloc_zeros::<u8>(b * rows).unwrap(), stream.alloc_zeros::<f32>(b * rows / 32).unwrap());
            let mut l = stream.launch_builder(&swiglu_q);
            l.arg(&g).arg(&u).arg(&n).arg(&mut wq).arg(&mut wd);
            // SAFETY: g and u hold n floats, n a multiple of 32; wq n bytes and wd n/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((n as u32 / 4).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            // Fused: one launch writes silu(gate) * up, and quant_q8 rounds it.
            let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let mut l = stream.launch_builder(&gate_up);
            l.arg(&wg).arg(&wu).arg(&mut y).arg(&ri).arg(&xq).arg(&xd).arg(&ci).arg(&bi);
            // SAFETY: wg and wu hold rows*cols/32 Q8_0 blocks; y b*rows floats; xq, xd as above.
            unsafe { l.launch(LaunchConfig { grid_dim: super::mma_grid(tiles, b), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let (gq, gd) = q8(&y, b * rows);
            let (want_q, got_q) = (stream.clone_dtoh(&wq).unwrap(), stream.clone_dtoh(&gq).unwrap());
            let (want_d, got_d) = (stream.clone_dtoh(&wd).unwrap(), stream.clone_dtoh(&gd).unwrap());
            let bad = got_q.iter().zip(&want_q).position(|(a, b)| a != b);
            assert!(bad.is_none(), "{rows} rows: byte {bad:?} of the fused swiglu differs from swiglu_q8's");
            let bad = got_d.iter().zip(&want_d).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(bad.is_none(), "{rows} rows: scale {bad:?} of the fused swiglu differs from swiglu_q8's");
            // Rounded in the epilogue: one launch writes the bytes and scales themselves.
            let (mut fq, mut fd) = (stream.alloc_zeros::<u8>(b * rows).unwrap(), stream.alloc_zeros::<f32>(b * rows / 32).unwrap());
            let mut l = stream.launch_builder(&gate_up_q8);
            l.arg(&wg).arg(&wu).arg(&mut fq).arg(&mut fd).arg(&ri).arg(&xq).arg(&xd).arg(&ci).arg(&bi);
            // SAFETY: wg and wu hold rows*cols/32 Q8_0 blocks; fq b*rows bytes and fd b*rows/32 floats;
            // xq, xd as above.
            unsafe { l.launch(LaunchConfig { grid_dim: super::mma_grid(tiles, b), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let (got_q, got_d) = (stream.clone_dtoh(&fq).unwrap(), stream.clone_dtoh(&fd).unwrap());
            let bad = got_q.iter().zip(&want_q).position(|(a, b)| a != b);
            assert!(bad.is_none(), "{rows} rows: byte {bad:?} rounded in the epilogue differs from swiglu_q8's");
            let bad = got_d.iter().zip(&want_d).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(bad.is_none(), "{rows} rows: scale {bad:?} rounded in the epilogue differs from swiglu_q8's");
        }
    }

    /// Attention in f64 of `b` rows at positions `p0..` over an f16 cache: row r's head h attends
    /// positions 0..=p0 + r of KV head h / (nh / nkv).
    #[test]
    fn a_quarter_block_adds_norms_and_rounds_to_the_bytes_of_a_whole_one() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let mut seed = 0x7f4a_7c15_9e37_79b9u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 40001) as f32 / 10000.0 - 2.0
        };
        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (whole, quarter) = (base.load_function("add_rmsnorm_q8").unwrap(), base.load_function("add_rmsnorm_q8w").unwrap());
        // The 0.6B's 1024 wide, a ragged 96 and 992 (a last quarter only partly full), over 70 rows.
        for n in [1024usize, 96, 992] {
            let b = 70usize;
            let x: Vec<f32> = (0..b * n).map(|_| rnd()).collect();
            let h: Vec<f32> = (0..b * n).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let (h, w) = (stream.clone_htod(&h).unwrap(), stream.clone_htod(&w).unwrap());
            let (ni, eps) = (n as i32, 1e-6f32);
            let run = |f: &cudarc::driver::CudaFunction, threads: u32| {
                let mut xd = stream.clone_htod(&x).unwrap();
                let (mut q, mut d) = (stream.alloc_zeros::<u8>(b * n).unwrap(), stream.alloc_zeros::<f32>(b * n / 32).unwrap());
                let mut l = stream.launch_builder(f);
                l.arg(&mut xd).arg(&h).arg(&w).arg(&ni).arg(&eps).arg(&mut q).arg(&mut d);
                // SAFETY: x and h hold b*n floats, w n, n a multiple of 32 and at most 1024; q b*n
                // bytes and d b*n/32 floats.
                unsafe { l.launch(LaunchConfig { grid_dim: (b as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
                (bits(stream.clone_dtoh(&xd).unwrap()), stream.clone_dtoh(&q).unwrap(), bits(stream.clone_dtoh(&d).unwrap()))
            };
            let (want, got) = (run(&whole, 1024), run(&quarter, 256));
            let bad = got.0.iter().zip(&want.0).position(|(a, b)| a != b);
            assert!(bad.is_none(), "n {n}: the sum x + h at {bad:?} differs from add_rmsnorm_q8's");
            let bad = got.1.iter().zip(&want.1).position(|(a, b)| a != b);
            assert!(bad.is_none(), "n {n}: byte {bad:?} differs from add_rmsnorm_q8's");
            let bad = got.2.iter().zip(&want.2).position(|(a, b)| a != b);
            assert!(bad.is_none(), "n {n}: scale {bad:?} differs from add_rmsnorm_q8's");
        }
    }

    #[test]
    fn a_warp_a_head_norms_rotates_and_stores_the_bytes_of_a_block_a_head() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 40001) as f32 / 10000.0 - 2.0
        };
        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        // The 0.6B's heads (16 query, 8 KV, 128 wide), 70 rows from position 37.
        let (nh, nkv, hd, b, pos0) = (16usize, 8usize, 128usize, 70usize, 37usize);
        let kvd = nkv * hd;
        let q: Vec<f32> = (0..b * nh * hd).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..b * kvd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..b * kvd).map(|_| rnd()).collect();
        let qw: Vec<f32> = (0..hd).map(|_| rnd()).collect();
        let kw: Vec<f32> = (0..hd).map(|_| rnd()).collect();
        let (qw, kw, v) = (stream.clone_htod(&qw).unwrap(), stream.clone_htod(&kw).unwrap(), stream.clone_htod(&v).unwrap());
        let posp = stream.clone_htod(&[pos0 as i32]).unwrap();
        let (nhi, hdi, nkvi) = (nh as i32, hd as i32, nkv as i32);
        let (theta, eps) = (1_000_000.0f32, 1e-6f32);
        for (name, warp_name, elem) in [("qk_rope_store_h", "qk_rope_store_hw", 2usize), ("qk_rope_store", "qk_rope_store_w", 4)] {
            for yarn in [(0.0f32, 0.0f32, 0.0f32, 0.0f32), (0.25, 4.0, 40.0, 1.1)] {
                let run = |warp: bool| {
                    let (mut qd, mut kd) = (stream.clone_htod(&q).unwrap(), stream.clone_htod(&k).unwrap());
                    let cache = (pos0 + b) * kvd * elem;
                    let (mut kc, mut vc) = (stream.alloc_zeros::<u8>(cache).unwrap(), stream.alloc_zeros::<u8>(cache).unwrap());
                    let f = base.load_function(if warp { warp_name } else { name }).unwrap();
                    let mut l = stream.launch_builder(&f);
                    l.arg(&mut qd).arg(&mut kd).arg(&v).arg(&qw).arg(&kw).arg(&mut kc).arg(&mut vc);
                    l.arg(&nhi).arg(&hdi).arg(&posp).arg(&theta).arg(&eps).arg(&yarn.0).arg(&yarn.1).arg(&yarn.2).arg(&yarn.3);
                    let cfg = if warp {
                        l.arg(&nkvi);
                        LaunchConfig { grid_dim: (((nh + nkv) as u32).div_ceil(4), b as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }
                    } else {
                        LaunchConfig { grid_dim: ((nh + nkv) as u32, b as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 }
                    };
                    // SAFETY: q holds b*nh*hd floats, k and v b*kvd, each norm hd; the caches
                    // (pos0 + b)*kvd values of elem bytes.
                    unsafe { l.launch(cfg) }.unwrap();
                    let bits = |x: &cudarc::driver::CudaSlice<f32>| stream.clone_dtoh(x).unwrap().iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
                    (bits(&qd), bits(&kd), stream.clone_dtoh(&kc).unwrap(), stream.clone_dtoh(&vc).unwrap())
                };
                let (want, got) = (run(false), run(true));
                for (what, a, b) in [("q", &got.0, &want.0), ("k", &got.1, &want.1)] {
                    let bad = a.iter().zip(b).position(|(x, y)| x != y);
                    assert!(bad.is_none(), "{warp_name} yarn {yarn:?}: {what} value {bad:?} differs from {name}'s");
                }
                for (what, a, b) in [("the key cache", &got.2, &want.2), ("the value cache", &got.3, &want.3)] {
                    let bad = a.iter().zip(b).position(|(x, y)| x != y);
                    assert!(bad.is_none(), "{warp_name} yarn {yarn:?}: byte {bad:?} of {what} differs from {name}'s");
                }
            }
        }
    }

    #[test]
    fn a_rope_that_rounds_its_query_heads_writes_the_bytes_of_rope_then_queries_q8() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        let mut seed = 0x5eed_0f_a11_c0ffeeu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 40001) as f32 / 10000.0 - 2.0
        };
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        // The 0.6B's heads (16 query, 8 KV, 128 wide), 70 rows from position 37, under both
        // compiles: strict's, and warp's with the card's intrinsics.
        let (nh, nkv, hd, b, pos0) = (16usize, 8usize, 128usize, 70usize, 37usize);
        let kvd = nkv * hd;
        let q: Vec<f32> = (0..b * nh * hd).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..b * kvd).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..b * kvd).map(|_| rnd()).collect();
        let qw: Vec<f32> = (0..hd).map(|_| rnd()).collect();
        let kw: Vec<f32> = (0..hd).map(|_| rnd()).collect();
        let (qw, kw, v) = (stream.clone_htod(&qw).unwrap(), stream.clone_htod(&kw).unwrap(), stream.clone_htod(&v).unwrap());
        let posp = stream.clone_htod(&[pos0 as i32]).unwrap();
        let (nhi, hdi, nkvi, heads) = (nh as i32, hd as i32, nkv as i32, (b * nh) as i32);
        let (theta, eps, hs) = (1_000_000.0f32, 1e-6f32, 1.0f32 / (crate::q4h::HAD as f32).sqrt());
        let yarn = (0.25f32, 4.0f32, 40.0f32, 1.1f32);
        for fast in [false, true] {
            let src = if fast { format!("{}{}", super::FAST_MATH, super::KERNELS) } else { super::KERNELS.to_string() };
            let base = ctx.load_module(cudarc::nvrtc::compile_ptx(src).unwrap()).unwrap();
            let run = |fused: bool| {
                let (mut qg, mut kg) = (stream.clone_htod(&q).unwrap(), stream.clone_htod(&k).unwrap());
                let cache = (pos0 + b) * kvd;
                let (mut kc, mut vc) = (stream.alloc_zeros::<u16>(cache).unwrap(), stream.alloc_zeros::<u16>(cache).unwrap());
                let (mut qq, mut qd) = (stream.alloc_zeros::<i8>(b * nh * hd).unwrap(), stream.alloc_zeros::<f32>(b * nh).unwrap());
                let f = base.load_function(if fused { "qk_rope_store_hwq" } else { "qk_rope_store_hw" }).unwrap();
                let mut l = stream.launch_builder(&f);
                l.arg(&mut qg).arg(&mut kg).arg(&v).arg(&qw).arg(&kw).arg(&mut kc).arg(&mut vc);
                l.arg(&nhi).arg(&hdi).arg(&posp).arg(&theta).arg(&eps).arg(&yarn.0).arg(&yarn.1).arg(&yarn.2).arg(&yarn.3).arg(&nkvi);
                if fused {
                    l.arg(&mut qq).arg(&mut qd).arg(&hs);
                }
                let cfg = LaunchConfig { grid_dim: (((nh + nkv) as u32).div_ceil(4), b as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: q holds b*nh*hd floats, k and v b*kvd, each norm hd; the caches
                // (pos0 + b)*kvd halves; qq b*nh*hd bytes and qd b*nh floats.
                unsafe { l.launch(cfg) }.unwrap();
                if !fused {
                    let qf = mma.load_function("queries_q8").unwrap();
                    let mut l = stream.launch_builder(&qf);
                    l.arg(&qg).arg(&mut qq).arg(&mut qd).arg(&heads).arg(&hs);
                    // SAFETY: qg holds b*nh heads of 128 floats; qq and qd room for them.
                    unsafe { l.launch(LaunchConfig { grid_dim: ((heads as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                }
                let bits = |x: &cudarc::driver::CudaSlice<f32>| stream.clone_dtoh(x).unwrap().iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
                let as_u8 = |x: Vec<i8>| x.into_iter().map(|c| c as u8).collect::<Vec<u8>>();
                let words = |x: Vec<u16>| x.into_iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
                (
                    [bits(&qg), bits(&kg), bits(&qd)],
                    [words(stream.clone_dtoh(&kc).unwrap()), words(stream.clone_dtoh(&vc).unwrap()), as_u8(stream.clone_dtoh(&qq).unwrap())],
                )
            };
            let (want, got) = (run(false), run(true));
            for (what, a, b) in [("q", 0), ("k", 1), ("the query scales", 2)].map(|(w, i)| (w, &got.0[i], &want.0[i])) {
                let bad = a.iter().zip(b).position(|(x, y)| x != y);
                assert!(bad.is_none(), "fast {fast}: {what} value {bad:?} differs from rope then queries_q8");
            }
            for (what, a, b) in [("the key cache", 0), ("the value cache", 1), ("the int8 queries", 2)].map(|(w, i)| (w, &got.1[i], &want.1[i])) {
                let bad = a.iter().zip(b).position(|(x, y)| x != y);
                assert!(bad.is_none(), "fast {fast}: byte {bad:?} of {what} differs from rope then queries_q8");
            }
        }
    }

    fn attention_reference(q: &[f32], kc: &[half::f16], vc: &[half::f16], nh: usize, nkv: usize, p0: usize, b: usize, scale: f32) -> Vec<f32> {
        let (hd, g) = (128, nh / nkv);
        let kvd = nkv * hd;
        let mut out = vec![0f32; b * nh * hd];
        for r in 0..b {
            for h in 0..nh {
                let (qr, kvh, n) = (&q[(r * nh + h) * hd..][..hd], h / g, p0 + r + 1);
                let s: Vec<f64> = (0..n)
                    .map(|t| (0..hd).map(|d| qr[d] as f64 * kc[t * kvd + kvh * hd + d].to_f64()).sum::<f64>() * scale as f64)
                    .collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let l: f64 = p.iter().sum();
                for d in 0..hd {
                    let v: f64 = (0..n).map(|t| p[t] * vc[t * kvd + kvh * hd + d].to_f64()).sum();
                    out[(r * nh + h) * hd + d] = (v / l) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn a_prompt_attends_on_tensor_cores_within_f16_rounding_of_exact_attention() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over f16");
        }
        let stream = ctx.new_stream().unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let attn = module.load_function("attn_mma_h").unwrap();
        let (attn_q, quant) = (module.load_function("attn_mma_hq").unwrap(), module.load_function("quant_q8").unwrap());
        // A chunk of 300 rows after 37 cached positions, over the 0.6B's heads (600 query vectors a KV
        // head) and the 30B's (32 on 4: 2,400): the last block of 64 is ragged in both.
        for (nh, nkv) in [(16usize, 8usize), (32, 4)] {
            let (hd, p0, b) = (128usize, 37usize, 300usize);
            let (kvd, cap) = (nkv * hd, p0 + b);
            let mut seed = 0x5eed_f1a5_4a77_0001u64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let q: Vec<f32> = (0..b * nh * hd).map(|_| (rnd() % 8001) as f32 / 1000.0 - 4.0).collect();
            let mut cache = || -> Vec<half::f16> { (0..cap * kvd).map(|_| half::f16::from_f32((rnd() % 2001) as f32 / 1000.0 - 1.0)).collect() };
            let (kc, vc) = (cache(), cache());
            let scale = 1.0f32 / (hd as f32).sqrt();
            let want = attention_reference(&q, &kc, &vc, nh, nkv, p0, b, scale);
            let bits = |c: &[half::f16]| -> Vec<u16> { c.iter().map(|h| h.to_bits()).collect() };
            let (qs, kd, vd) = (stream.clone_htod(&q).unwrap(), stream.clone_htod(&bits(&kc)).unwrap(), stream.clone_htod(&bits(&vc)).unwrap());
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let mut att = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
            let (nhi, nkvi, bi) = (nh as i32, nkv as i32, b as i32);
            let cfg = LaunchConfig { grid_dim: (nkv as u32, (b * nh / nkv).div_ceil(64) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut l = stream.launch_builder(&attn);
            l.arg(&mut att).arg(&qs).arg(&kd).arg(&vd).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
            // SAFETY: q and att hold b*nh*hd floats; the caches cap*kvd halves, and p0 + b == cap.
            unsafe { l.launch(cfg) }.unwrap();
            let got = stream.clone_dtoh(&att).unwrap();
            let (worst, at) = got.iter().zip(&want).enumerate().map(|(i, (a, w))| ((a - w).abs(), i)).fold((0f32, 0), |m, x| if x.0 > m.0 { x } else { m });
            println!("tensor-core attention, {nh} heads on {nkv}: worst {worst:e} from exact, at att[{at}]");
            // Q and the probabilities rounded to f16 move an output by a few parts in 10 000 of the
            // values it averages, which lie in [-1, 1]: 2.0e-4 at most on a 3060, so 4e-4.
            assert!(worst <= 4e-4, "{nh} heads on {nkv}: att[{at}] = {} on the card, {} exactly: {worst:e} apart", got[at], want[at]);
            // Rounded in the epilogue: the bytes and scales quant_q8 makes of att, with att unwritten.
            let n = b * nh * hd;
            let (mut wq, mut wd) = (stream.alloc_zeros::<u8>(n).unwrap(), stream.alloc_zeros::<f32>(n / 32).unwrap());
            let nb = (n / 32) as i32;
            let mut l = stream.launch_builder(&quant);
            l.arg(&att).arg(&mut wq).arg(&mut wd).arg(&nb);
            // SAFETY: att holds n floats, n a multiple of 32; wq n bytes; wd n/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let (mut gq, mut gd) = (stream.alloc_zeros::<u8>(n).unwrap(), stream.alloc_zeros::<f32>(n / 32).unwrap());
            let mut l = stream.launch_builder(&attn_q);
            l.arg(&mut gq).arg(&mut gd).arg(&qs).arg(&kd).arg(&vd).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
            // SAFETY: as above, with gq n bytes and gd n/32 floats in att's place.
            unsafe { l.launch(cfg) }.unwrap();
            let (want_q, got_q) = (stream.clone_dtoh(&wq).unwrap(), stream.clone_dtoh(&gq).unwrap());
            let (want_d, got_d) = (stream.clone_dtoh(&wd).unwrap(), stream.clone_dtoh(&gd).unwrap());
            let bad = got_q.iter().zip(&want_q).position(|(a, b)| a != b);
            assert!(bad.is_none(), "{nh} heads on {nkv}: byte {bad:?} rounded in the epilogue differs from quant_q8's");
            let bad = got_d.iter().zip(&want_d).position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(bad.is_none(), "{nh} heads on {nkv}: scale {bad:?} rounded in the epilogue differs from quant_q8's");
        }
    }

    /// G19's static rounding: add_rmsnorm_tokens leaves x as add_rmsnorm does, and each token's bytes
    /// are add_rmsnorm's h at the static scale s, rounded to nearest even and clamped to [-127, 127],
    /// with t = s. A scale small enough that a fifth of the values saturate either way.
    #[test]
    fn the_static_norm_rounds_each_token_at_its_clip_to_the_bits_of_add_rmsnorm() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let (rows, n) = (70usize, 1024usize);
        let mut seed = 0x0019_c11b_5eed_0004u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 20001) as f32 / 10000.0 - 1.0
        };
        let (x0, h0): (Vec<f32>, Vec<f32>) = ((0..rows * n).map(|_| rnd()).collect(), (0..rows * n).map(|_| rnd()).collect());
        let w0: Vec<f32> = (0..n).map(|_| 1.0 + rnd()).collect();
        let (eps, s) = (1e-6f32, 1.25f32 / 127.0);
        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (plain, fused) = (base.load_function("add_rmsnorm").unwrap(), base.load_function("add_rmsnorm_tokens").unwrap());
        let ni = n as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let w = stream.clone_htod(&w0).unwrap();
        let (mut xa, mut ha) = (stream.clone_htod(&x0).unwrap(), stream.clone_htod(&h0).unwrap());
        let mut l = stream.launch_builder(&plain);
        l.arg(&mut xa).arg(&mut ha).arg(&w).arg(&ni).arg(&eps);
        // SAFETY: x and h hold rows*n floats, w n.
        unsafe { l.launch(cfg) }.unwrap();
        let (mut xb, hb) = (stream.clone_htod(&x0).unwrap(), stream.clone_htod(&h0).unwrap());
        let (mut tq, mut t) = (stream.alloc_zeros::<u8>(rows * n).unwrap(), stream.alloc_zeros::<f32>(rows).unwrap());
        let mut l = stream.launch_builder(&fused);
        l.arg(&mut xb).arg(&hb).arg(&w).arg(&ni).arg(&eps).arg(&s).arg(&mut tq).arg(&mut t);
        // SAFETY: x and h hold rows*n floats, w n; tq rows*n bytes, t rows floats.
        unsafe { l.launch(cfg) }.unwrap();
        let bits = |v: &[f32]| v.iter().map(|a| a.to_bits()).collect::<Vec<u32>>();
        let (xa, ha, xb) = (stream.clone_dtoh(&xa).unwrap(), stream.clone_dtoh(&ha).unwrap(), stream.clone_dtoh(&xb).unwrap());
        let (tq, t) = (stream.clone_dtoh(&tq).unwrap(), stream.clone_dtoh(&t).unwrap());
        assert!(bits(&xa) == bits(&xb), "the residual differs from add_rmsnorm's");
        assert!(t.iter().all(|&v| v.to_bits() == s.to_bits()), "every token's scale is the static one");
        let inv = 1.0 / s;
        let want: Vec<u8> = ha.iter().map(|&v| ((v * inv).round_ties_even() as i32).clamp(-127, 127) as i8 as u8).collect();
        let sat = want.iter().filter(|&&q| q as i8 == 127 || q as i8 == -127).count();
        assert!(sat * 5 > rows * n && sat * 2 < rows * n, "the scale saturates {sat} of {} values, not a fifth to a half", rows * n);
        let bad = tq.iter().zip(&want).position(|(a, b)| a != b);
        assert!(bad.is_none(), "value {} is {} on the card, {} from add_rmsnorm's h", bad.unwrap_or(0), tq[bad.unwrap_or(0)] as i8, want[bad.unwrap_or(0)] as i8);
    }

    #[test]
    fn the_fast_swiglu_rounds_each_token_to_the_bits_of_swiglu_then_q8_tokens() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // The 0.6B's feed-forward width over 70 tokens; token 4's gate is all zero, so its scale is 0.
        let (rows, dff) = (70usize, 3072usize);
        let mut seed = 0x5a1e_5eed_0bad_c0deu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 20001) as f32 / 1000.0 - 10.0
        };
        let (mut g0, u0): (Vec<f32>, Vec<f32>) = ((0..rows * dff).map(|_| rnd()).collect(), (0..rows * dff).map(|_| rnd()).collect());
        g0[4 * dff..5 * dff].fill(0.0);

        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (swiglu, tokens, fused) =
            (base.load_function("swiglu").unwrap(), mma.load_function("q8_tokens").unwrap(), mma.load_function("swiglu_tokens").unwrap());
        let (n, ci) = ((rows * dff) as i32, dff as i32);
        let one = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        // Separately: swiglu in f32, then q8_tokens over its output.
        let mut g = stream.clone_htod(&g0).unwrap();
        let u = stream.clone_htod(&u0).unwrap();
        let (mut tq, mut t) = (stream.alloc_zeros::<u8>(rows * dff).unwrap(), stream.alloc_zeros::<f32>(rows).unwrap());
        let mut l = stream.launch_builder(&swiglu);
        l.arg(&mut g).arg(&u).arg(&n);
        // SAFETY: g and u each hold n floats.
        unsafe { l.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut l = stream.launch_builder(&tokens);
        l.arg(&g).arg(&mut tq).arg(&mut t).arg(&ci);
        // SAFETY: g holds rows*dff floats, dff a multiple of 4 and at most 4096; tq rows*dff bytes; t rows floats.
        unsafe { l.launch(one) }.unwrap();

        // Fused: one kernel from the gate and up straight to the rounded tokens.
        let g2 = stream.clone_htod(&g0).unwrap();
        let (mut tq2, mut t2) = (stream.alloc_zeros::<u8>(rows * dff).unwrap(), stream.alloc_zeros::<f32>(rows).unwrap());
        let mut l = stream.launch_builder(&fused);
        l.arg(&g2).arg(&u).arg(&mut tq2).arg(&mut t2).arg(&ci);
        // SAFETY: g2 and u each hold rows*dff floats, dff a multiple of 4 and at most 4096; tq2 rows*dff bytes; t2 rows floats.
        unsafe { l.launch(one) }.unwrap();

        let (want_q, got_q) = (stream.clone_dtoh(&tq).unwrap(), stream.clone_dtoh(&tq2).unwrap());
        let (want_t, got_t) = (stream.clone_dtoh(&t).unwrap(), stream.clone_dtoh(&t2).unwrap());
        assert!(want_t[4] == 0.0 && want_t[0] > 0.0, "the reference: a zero token's scale is 0, another's is not");
        assert_eq!(got_q, want_q, "the fused swiglu's int8 tokens");
        assert!(got_t.iter().zip(&want_t).all(|(a, b)| a.to_bits() == b.to_bits()), "the fused swiglu's token scales");
    }

    #[test]
    fn a_norm_and_swiglu_that_round_their_output_leave_the_bits_of_rounding_it_after() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over s8");
        }
        // The 0.6B's widths over 70 rows: a norm row of 1024, a feed-forward row of 3072.
        let (rows, n, dff) = (70usize, 1024usize, 3072usize);
        let mut seed = 0x0dd5_eed5_7a11_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 20001) as f32 / 1000.0 - 10.0
        };
        let (x0, h0, w): (Vec<f32>, Vec<f32>, Vec<f32>) =
            ((0..rows * n).map(|_| rnd()).collect(), (0..rows * n).map(|_| rnd()).collect(), (0..n).map(|_| rnd() / 10.0).collect());
        let (g0, u0): (Vec<f32>, Vec<f32>) = ((0..rows * dff).map(|_| rnd()).collect(), (0..rows * dff).map(|_| rnd()).collect());

        let stream = ctx.new_stream().unwrap();
        let base = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f = |m: &std::sync::Arc<cudarc::driver::CudaModule>, name: &str| m.load_function(name).unwrap();
        let (norm, norm_q, swiglu, swiglu_q, quant) =
            (f(&base, "add_rmsnorm"), f(&base, "add_rmsnorm_q8"), f(&base, "swiglu"), f(&base, "swiglu_q8"), f(&mma, "quant_q8"));
        let eps = 1e-6f32;
        let (ni, ri) = (n as i32, rows as u32);

        // Separately: the norm, then quant_q8 of its output; swiglu, then quant_q8 of its output.
        let quantize = |x: &cudarc::driver::CudaSlice<f32>, len: usize| -> (Vec<i8>, Vec<f32>) {
            let mut q = stream.alloc_zeros::<u8>(len).unwrap();
            let mut d = stream.alloc_zeros::<f32>(len / 32).unwrap();
            let nb = (len / 32) as i32;
            let mut l = stream.launch_builder(&quant);
            l.arg(x).arg(&mut q).arg(&mut d).arg(&nb);
            // SAFETY: x holds len floats, len a multiple of 32; q len bytes, d len/32 floats.
            unsafe { l.launch(LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            (stream.clone_dtoh(&q).unwrap().iter().map(|&v| v as i8).collect(), stream.clone_dtoh(&d).unwrap())
        };
        let (mut xa, mut ha) = (stream.clone_htod(&x0).unwrap(), stream.clone_htod(&h0).unwrap());
        let wd = stream.clone_htod(&w).unwrap();
        let ncfg = LaunchConfig { grid_dim: (ri, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut l = stream.launch_builder(&norm);
        l.arg(&mut xa).arg(&mut ha).arg(&wd).arg(&ni).arg(&eps);
        // SAFETY: x and h hold rows*n floats, w n.
        unsafe { l.launch(ncfg) }.unwrap();
        let (want_nq, want_nd) = quantize(&ha, rows * n);
        let want_x = stream.clone_dtoh(&xa).unwrap();
        let (mut ga, ua) = (stream.clone_htod(&g0).unwrap(), stream.clone_htod(&u0).unwrap());
        let gn = (rows * dff) as i32;
        let gcfg = LaunchConfig { grid_dim: ((gn as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut l = stream.launch_builder(&swiglu);
        l.arg(&mut ga).arg(&ua).arg(&gn);
        // SAFETY: g and u hold rows*dff floats.
        unsafe { l.launch(gcfg) }.unwrap();
        let (want_sq, want_sd) = quantize(&ga, rows * dff);

        // Fused: each kernel writes only its output's rounding, and leaves its f32 input as it was.
        let (mut xb, mut hb) = (stream.clone_htod(&x0).unwrap(), stream.clone_htod(&h0).unwrap());
        let (mut nq, mut nd) = (stream.alloc_zeros::<u8>(rows * n).unwrap(), stream.alloc_zeros::<f32>(rows * n / 32).unwrap());
        let mut l = stream.launch_builder(&norm_q);
        l.arg(&mut xb).arg(&mut hb).arg(&wd).arg(&ni).arg(&eps).arg(&mut nq).arg(&mut nd);
        // SAFETY: x and h hold rows*n floats, w n; q rows*n bytes, d rows*n/32 floats.
        unsafe { l.launch(ncfg) }.unwrap();
        let (mut gb, ub) = (stream.clone_htod(&g0).unwrap(), stream.clone_htod(&u0).unwrap());
        let (mut sq, mut sd) = (stream.alloc_zeros::<u8>(rows * dff).unwrap(), stream.alloc_zeros::<f32>(rows * dff / 32).unwrap());
        let mut l = stream.launch_builder(&swiglu_q);
        l.arg(&mut gb).arg(&ub).arg(&gn).arg(&mut sq).arg(&mut sd);
        let qcfg = LaunchConfig { grid_dim: ((gn as u32 / 4).div_ceil(256), 1, 1), ..gcfg };
        // SAFETY: g and u hold rows*dff floats; q rows*dff bytes, d rows*dff/32 floats.
        unsafe { l.launch(qcfg) }.unwrap();

        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let i8s = |v: Vec<u8>| -> Vec<i8> { v.iter().map(|&b| b as i8).collect() };
        assert!(bits(&stream.clone_dtoh(&xb).unwrap(), &want_x), "the residual sum");
        assert!(bits(&stream.clone_dtoh(&hb).unwrap(), &h0), "h left holding the addend");
        assert_eq!(i8s(stream.clone_dtoh(&nq).unwrap()), want_nq, "the normed rows rounded to int8");
        assert!(bits(&stream.clone_dtoh(&nd).unwrap(), &want_nd), "the normed rows' scales");
        assert!(bits(&stream.clone_dtoh(&gb).unwrap(), &g0), "g left holding the gate");
        assert_eq!(i8s(stream.clone_dtoh(&sq).unwrap()), want_sq, "silu(gate) * up rounded to int8");
        assert!(bits(&stream.clone_dtoh(&sd).unwrap(), &want_sd), "silu(gate) * up's scales");
    }

    #[test]
    fn a_tile_packed_on_the_card_has_the_bytes_of_the_cpus_slot() {
        // Three tiles of two 128-wide KV heads. Each column sits in a few exponents, with some values
        // far outside them and some raw bit patterns (NaN, infinities, subnormals); the third tile of
        // head 1 carries 400 far values, more than a slot's room, and keeps its packed flag 0.
        use crate::kv_pack::{pack_tile, to_slot, SLOT_BYTES, SLOT_COUNT_AT, TILE_ROWS};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let (nkv, tiles, skip) = (2usize, 3usize, 1usize);
        let kvd = nkv * 128;
        let mut seed = 0x0b51_4000_0000_0c0du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let rows = (skip + tiles) * TILE_ROWS;
        let mut cache: Vec<u16> = (0..rows * kvd)
            .map(|i| {
                let centre = 8 + (i % kvd) as u64 % 13;
                let r = rnd();
                match r % 200 {
                    0 => r as u16 >> 3,
                    1..=4 => ((r >> 8) % 2) as u16 * 0x8000 | ((centre + 9) as u16) << 10 | (r >> 20) as u16 & 0x3ff,
                    _ => ((r >> 8) % 2) as u16 * 0x8000 | ((centre + (r >> 12) % 5) as u16) << 10 | (r >> 20) as u16 & 0x3ff,
                }
            })
            .collect();
        let at = |t: usize, h: usize, r: usize, c: usize| ((skip + t) * TILE_ROWS + r) * kvd + h * 128 + c;
        for i in 0..400 {
            let k = i * 21 % (TILE_ROWS * 128);
            let j = at(2, 1, k / 128, k % 128);
            cache[j] = 30 << 10 | i as u16;
        }
        let tile = |t: usize, h: usize| -> Vec<u16> { (0..TILE_ROWS * 128).map(|i| cache[at(t, h, i / 128, i % 128)]).collect() };

        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let pack = module.load_function("kv_pack_tiles").unwrap();
        let dc = stream.clone_htod(&cache).unwrap();
        let mut slots = stream.alloc_zeros::<u8>(tiles * nkv * SLOT_BYTES).unwrap();
        // Each (tile, head)'s keep byte starts at 7, so a kernel that writes none is seen.
        let mut kept = stream.clone_htod(&vec![7u8; tiles * nkv]).unwrap();
        let (kvd_i, tile0) = (kvd as i32, skip as i32);
        let mut l = stream.launch_builder(&pack);
        l.arg(&mut slots).arg(&mut kept).arg(&dc).arg(&kvd_i).arg(&tile0);
        let cfg = LaunchConfig { grid_dim: (tiles as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the cache holds (skip + tiles) * 64 positions of kvd halves; slots holds tiles * nkv slots.
        unsafe { l.launch(cfg) }.unwrap();
        let got = stream.clone_dtoh(&slots).unwrap();
        let mut packed = 0;
        for t in 0..tiles {
            for h in 0..nkv {
                let slot = &got[(t * nkv + h) * SLOT_BYTES..][..SLOT_BYTES];
                match to_slot(&pack_tile(&tile(t, h), TILE_ROWS, 128)) {
                    Some(want) => {
                        let at = slot.iter().zip(&want).position(|(g, w)| g != w);
                        assert!(at.is_none(), "tile {t} head {h}: byte {} is {} on the card, {} in to_slot", at.unwrap(), slot[at.unwrap()], want[at.unwrap()]);
                        packed += 1;
                    }
                    None => assert_eq!(&slot[SLOT_COUNT_AT + 2..][..2], &[0, 0], "tile {t} head {h} overflows and stays f16"),
                }
            }
        }
        assert_eq!(packed, tiles * nkv - 1, "every tile but the overflowing one packs");
        let want: Vec<u8> = (0..tiles * nkv).map(|i| u8::from(i == 2 * nkv + 1)).collect();
        assert_eq!(stream.clone_dtoh(&kept).unwrap(), want, "each tile's keep byte: 1 where it stays f16");
    }

    #[test]
    fn a_cache_unpacked_on_the_card_has_the_bits_it_was_packed_from() {
        // Four tiles of two heads packed, the packed rows wiped, then unpacked: every value is its
        // old bits again. Tile 3 of head 0 overflows its slot, so it stays f16 and is never wiped.
        use crate::kv_pack::{SLOT_BYTES, TILE_ROWS};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let (nkv, tiles) = (2usize, 4usize);
        let kvd = nkv * 128;
        let mut seed = 0x0b51_4000_0000_0a9bu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cache: Vec<u16> = (0..tiles * TILE_ROWS * kvd).map(|_| { let r = rnd(); if r % 97 == 0 { r as u16 >> 2 } else { ((r >> 8) % 2) as u16 * 0x8000 | (10 + (r >> 12) % 6) as u16 * 1024 | (r >> 20) as u16 & 0x3ff } }).collect();
        for i in 0..400usize {
            let k = i * 21 % (TILE_ROWS * 128);
            cache[(3 * TILE_ROWS + k / 128) * kvd + k % 128] = 30 << 10 | i as u16;
        }
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (pack, unpack) = (module.load_function("kv_pack_tiles").unwrap(), module.load_function("kv_unpack_tiles").unwrap());
        let mut dc = stream.clone_htod(&cache).unwrap();
        let mut slots = stream.alloc_zeros::<u8>(tiles * nkv * SLOT_BYTES).unwrap();
        let mut kept = stream.alloc_zeros::<u8>(tiles * nkv).unwrap();
        let (kvd_i, zero) = (kvd as i32, 0i32);
        let cfg = |threads: u32| LaunchConfig { grid_dim: (tiles as u32, nkv as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut l = stream.launch_builder(&pack);
        l.arg(&mut slots).arg(&mut kept).arg(&dc).arg(&kvd_i).arg(&zero);
        // SAFETY: the cache holds tiles * 64 positions of kvd halves; slots and keep bytes tiles * nkv.
        unsafe { l.launch(cfg(128)) }.unwrap();
        let kept = stream.clone_dtoh(&kept).unwrap();
        assert_eq!(kept, [0, 0, 0, 0, 0, 0, 1, 0], "tile 3 of head 0 alone stays f16");
        let mut wiped = cache.clone();
        for (j, _) in kept.iter().enumerate().filter(|(_, &k)| k == 0) {
            let (t, h) = (j / nkv, j % nkv);
            for r in 0..TILE_ROWS {
                wiped[(t * TILE_ROWS + r) * kvd + h * 128..][..128].fill(0);
            }
        }
        stream.memcpy_htod(&wiped, &mut dc).unwrap();
        let mut l = stream.launch_builder(&unpack);
        l.arg(&mut dc).arg(&slots).arg(&kvd_i).arg(&zero);
        // SAFETY: as above; the slots were written by kv_pack_tiles.
        unsafe { l.launch(cfg(256)) }.unwrap();
        let got = stream.clone_dtoh(&dc).unwrap();
        let at = got.iter().zip(&cache).position(|(g, w)| g != w);
        assert!(at.is_none(), "value {} is {:#06x} after unpacking, {:#06x} before packing", at.unwrap(), got[at.unwrap()], cache[at.unwrap()]);
    }

    #[test]
    fn decode_attention_over_packed_tiles_has_the_bits_of_the_f16_cache() {
        // attn_partial_hp over a cache whose full tiles are packed and whose f16 rows there are
        // poisoned with NaN, against attn_partial_h over the clean cache: the same partials, bit for
        // bit, with short runs (400 positions) and long ones (1,100), and the open tile read as f16.
        use crate::kv_pack::{SLOT_BYTES, TILE_ROWS};
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let (nh, nkv, hd, cap) = (8usize, 2usize, 128usize, 1152usize);
        let kvd = nkv * hd;
        let mut seed = 0x0b51_4000_0000_dec0u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut half = || -> u16 {
            let r = rnd();
            let e = if r % 50 == 0 { 3 + (r >> 8) % 5 } else { 11 + (r >> 8) % 5 };
            ((r >> 16) % 2) as u16 * 0x8000 | (e as u16) << 10 | ((r >> 20) as u16 & 0x3ff)
        };
        let (kh, vh): (Vec<u16>, Vec<u16>) = ((0..cap * kvd).map(|_| half()).collect(), (0..cap * kvd).map(|_| half()).collect());
        let q: Vec<f32> = (0..nh * hd).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();

        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (plain, packed, pack) = (module.load_function("attn_partial_h").unwrap(), module.load_function("attn_partial_hp").unwrap(), module.load_function("kv_pack_tiles").unwrap());
        let dq = stream.clone_htod(&q).unwrap();
        let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
        let tcap = cap / TILE_ROWS;
        let (mut ks, mut vs) = (stream.alloc_zeros::<u8>(tcap * nkv * SLOT_BYTES).unwrap(), stream.alloc_zeros::<u8>(tcap * nkv * SLOT_BYTES).unwrap());
        let mut kept = stream.alloc_zeros::<u8>(tcap * nkv).unwrap();
        let (kvd_i, zero) = (kvd as i32, 0i32);
        for (slots, cache) in [(&mut ks, &kc), (&mut vs, &vc)] {
            let mut l = stream.launch_builder(&pack);
            l.arg(&mut *slots).arg(&mut kept).arg(cache).arg(&kvd_i).arg(&zero);
            // SAFETY: the cache holds tcap tiles of kvd halves, slots and keep bytes tcap * nkv each.
            unsafe { l.launch(LaunchConfig { grid_dim: (tcap as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
        assert!(stream.clone_dtoh(&kept).unwrap().iter().all(|&k| k == 0), "every tile of this cache packs");
        let (nh_i, nkv_i, hd_i, scale) = (nh as i32, nkv as i32, hd as i32, 1.0f32 / (hd as f32).sqrt());
        for n in [400usize, 1100] {
            let tiles = n / TILE_ROWS;
            let runs = super::att_runs(cap);
            let pos = stream.clone_htod(&[n as i32 - 1]).unwrap();
            let runs_i = runs as i32;
            let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut want = stream.alloc_zeros::<f32>(nh * runs * (hd + 2)).unwrap();
            let mut l = stream.launch_builder(&plain);
            l.arg(&mut want).arg(&dq).arg(&kc).arg(&vc).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&pos).arg(&scale).arg(&runs_i);
            // SAFETY: caches of cap * kvd halves, the position below cap, part nh * runs runs of hd + 2.
            unsafe { l.launch(cfg) }.unwrap();
            // The packed tiles' f16 rows poisoned: a reader that takes them gives NaN.
            let poisoned = |c: &[u16]| { let mut c = c.to_vec(); c[..tiles * TILE_ROWS * kvd].fill(0x7e00); stream.clone_htod(&c).unwrap() };
            let (pk, pv) = (poisoned(&kh), poisoned(&vh));
            let packedp = stream.clone_htod(&[tiles as i32]).unwrap();
            let mut got = stream.alloc_zeros::<f32>(nh * runs * (hd + 2)).unwrap();
            let mut l = stream.launch_builder(&packed);
            l.arg(&mut got).arg(&dq).arg(&pk).arg(&pv).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&pos).arg(&scale).arg(&runs_i).arg(&ks).arg(&vs).arg(&packedp);
            // SAFETY: as above; the slots hold every tile below tiles, packed.
            unsafe { l.launch(cfg) }.unwrap();
            let (want, got) = (stream.clone_dtoh(&want).unwrap(), stream.clone_dtoh(&got).unwrap());
            let at = want.iter().zip(&got).position(|(w, g)| w.to_bits() != g.to_bits());
            assert!(at.is_none(), "n {n}: partial {} is {} over the packed cache, {} over f16", at.unwrap(), got[at.unwrap()], want[at.unwrap()]);
        }
    }

    #[test]
    fn a_prompt_embedded_on_the_card_has_the_bits_of_the_cpus_dequant() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        // 0.6B's width; a vocabulary big enough that ids reach past 2^16 bytes of quants per row block.
        let (vocab, d, b) = (3001usize, 1024usize, 70usize);
        let nblk = d / 32;
        let mut seed = 0x0e3b_edd1_9000_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Scales over every f16 class a GGUF holds: normal, subnormal, zero and negative.
        let mut raw = Vec::new();
        for r in 0..vocab {
            for k in 0..nblk {
                let s = match (r + k) % 7 {
                    0 => half::f16::from_bits(1 + (rnd() % 1023) as u16),
                    1 => half::f16::from_f32(0.0),
                    2 => half::f16::from_f32(-0.002 - (rnd() % 1000) as f32 * 1e-5),
                    _ => half::f16::from_f32(0.001 + (rnd() % 1000) as f32 * 1e-5),
                };
                raw.extend(s.to_le_bytes());
                raw.extend((0..32).map(|_| (rnd() % 256) as u8));
            }
        }
        let ids: Vec<i32> = (0..b).map(|i| if i == 0 { (vocab - 1) as i32 } else { (rnd() % vocab as u64) as i32 }).collect();
        let row = d / 32 * 34;
        let mut want = vec![0f32; b * d];
        for (&t, out) in ids.iter().zip(want.chunks_exact_mut(d)) {
            crate::quant::dequant(crate::gguf::DType::Q8_0, &raw[t as usize * row..(t as usize + 1) * row], out);
        }

        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let embed = module.load_function("embed_q8").unwrap();
        let w = stream.clone_htod(&split_q8_0(&raw, d)).unwrap();
        let idd = stream.clone_htod(&ids).unwrap();
        let mut x = stream.alloc_zeros::<f32>(b * d).unwrap();
        let (vi, di) = (vocab as i32, d as i32);
        let mut l = stream.launch_builder(&embed);
        l.arg(&mut x).arg(&w).arg(&idd).arg(&vi).arg(&di);
        let cfg = LaunchConfig { grid_dim: ((d as u32).div_ceil(256), b as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: w is a vocab-by-d Q8_0 matrix in split_q8_0's layout, ids b of its rows, x b*d floats.
        unsafe { l.launch(cfg) }.unwrap();
        let got = stream.clone_dtoh(&x).unwrap();
        let at = got.iter().zip(&want).position(|(g, w)| g.to_bits() != w.to_bits());
        assert!(at.is_none(), "x[{0}] = {1} on the card, {2} from dequant", at.unwrap_or(0), got[at.unwrap_or(0)], want[at.unwrap_or(0)]);
    }

    /// attn_flash_t as main 5c49cfd has it, renamed: the bits every faster attn_flash must keep.
    const ATTN_FLASH_MAIN: &str = r#"
template <typename C>
__device__ __forceinline__ void attn_flash_main_t(float* att, const float* q, const C* kc, const C* vc,
                                             int nh, int nkv, const int* posp, float scale, int B) {
    __shared__ __align__(16) float sh[4256 + 64 * 65];
    float *Qs = sh, *Ks = sh + 32 * 68, *Vs = sh, *Ps = sh + 4256;
    const int hd = 128;
    int kvh = blockIdx.x, G = nh / nkv, kvd = nkv * hd, p0 = *posp;
    int g0 = blockIdx.y * 64, ng = B * G;
    int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    int top = p0 + (min(g0 + 64, ng) - 1) / G + 1;
    int qpos[4];
    float m[4], l[4], o[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int g = g0 + 4 * ty + i;
        qpos[i] = g < ng ? p0 + g / G : -1;
        m[i] = -3.0e38f;
        l[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) o[i][j] = 0.0f;
    }
    for (int t0 = 0; t0 < top; t0 += 64) {
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.0f;
        for (int d0 = 0; d0 < hd; d0 += 32) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int i = tid + 256 * u, r = i >> 5, dd = i & 31, g = g0 + r, t = t0 + r;
                Qs[dd * 68 + r] = g < ng ? q[((size_t)(g / G) * nh + kvh * G + g % G) * hd + d0 + dd] : 0.0f;
                Ks[dd * 65 + r] = t < top ? kv_ld(kc, (size_t)t * kvd + kvh * hd + d0 + dd) : 0.0f;
            }
            __syncthreads();
#pragma unroll 8
            for (int dd = 0; dd < 32; dd++) {
                float4 qv = *(const float4*)&Qs[dd * 68 + 4 * ty];
                float qa[4] = {qv.x, qv.y, qv.z, qv.w}, kv[4];
#pragma unroll
                for (int j = 0; j < 4; j++) kv[j] = Ks[dd * 65 + tx + 16 * j];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) s[i][j] = fmaf(qa[i], kv[j], s[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float mx = m[i];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int t = t0 + tx + 16 * j;
                s[i][j] = t <= qpos[i] ? s[i][j] * scale : -3.0e38f;
                mx = fmaxf(mx, s[i][j]);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            float alpha = expf(m[i] - mx), sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = expf(s[i][j] - mx);
                Ps[(4 * ty + i) * 65 + tx + 16 * j] = p;
                sum += p;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            l[i] = l[i] * alpha + sum;
            m[i] = mx;
#pragma unroll
            for (int j = 0; j < 8; j++) o[i][j] *= alpha;
        }
        for (int h = 0; h < 2; h++) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = tid + 256 * u, r = i >> 5, d4 = (i & 31) * 4, t = t0 + 32 * h + r;
                *(float4*)&Vs[r * 128 + d4] = t < top ? kv_ld4(vc, (size_t)t * kvd + kvh * hd + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();
#pragma unroll 4
            for (int r = 0; r < 32; r++) {
                float p[4], v[8];
#pragma unroll
                for (int i = 0; i < 4; i++) p[i] = Ps[(4 * ty + i) * 65 + 32 * h + r];
#pragma unroll
                for (int j = 0; j < 8; j++) v[j] = Vs[r * 128 + tx + 16 * j];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 8; j++) o[i][j] = fmaf(p[i], v[j], o[i][j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int g = g0 + 4 * ty + i;
        if (g < ng) {
            float* out = att + ((size_t)(g / G) * nh + kvh * G + g % G) * hd;
#pragma unroll
            for (int j = 0; j < 8; j++) out[tx + 16 * j] = o[i][j] / l[i];
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) attn_flash_main(float* att, const float* q, const float* kc, const float* vc,
                                                             int nh, int nkv, const int* posp, float scale, int B) {
    attn_flash_main_t(att, q, kc, vc, nh, nkv, posp, scale, B);
}
extern "C" __global__ void __launch_bounds__(256) attn_flash_main_h(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                               int nh, int nkv, const int* posp, float scale, int B) {
    attn_flash_main_t(att, q, kc, vc, nh, nkv, posp, scale, B);
}
"#;

    /// attn_flash and the main copy, compiled in one module as the app compiles attn_flash.
    fn flash_module(ctx: &std::sync::Arc<cudarc::driver::CudaContext>) -> std::sync::Arc<cudarc::driver::CudaModule> {
        ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}\n{ATTN_FLASH_MAIN}", super::KERNELS)).unwrap()).unwrap()
    }

    /// One launch of a chunk-attention kernel as Gpu::prefill launches attn_flash: (nh, nkv, p0, b)
    /// over caches of p0 + b positions, f16 (`half`) or f32. Returns att and the launch's seconds.
    #[allow(clippy::too_many_arguments)]
    fn flash_run(ctx: &std::sync::Arc<cudarc::driver::CudaContext>, f: &cudarc::driver::CudaFunction, half: bool,
                 q: &[f32], kc: &[f32], vc: &[f32], nh: usize, nkv: usize, p0: usize, b: usize, reps: usize) -> (Vec<f32>, f64) {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let hd = 128usize;
        let stream = ctx.new_stream().unwrap();
        let h = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
        let qs = stream.clone_htod(q).unwrap();
        let pos = stream.clone_htod(&[p0 as i32]).unwrap();
        let mut att = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
        let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
        let cfg = LaunchConfig { grid_dim: (nkv as u32, (b * nh / nkv).div_ceil(64) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (k16, v16, k32, v32) = if half {
            (Some(stream.clone_htod(&h(kc)).unwrap()), Some(stream.clone_htod(&h(vc)).unwrap()), None, None)
        } else {
            (None, None, Some(stream.clone_htod(kc).unwrap()), Some(stream.clone_htod(vc).unwrap()))
        };
        let launch = |att: &mut cudarc::driver::CudaSlice<f32>| {
            let mut l = stream.launch_builder(f);
            l.arg(att).arg(&qs);
            if half {
                l.arg(k16.as_ref().unwrap()).arg(v16.as_ref().unwrap());
            } else {
                l.arg(k32.as_ref().unwrap()).arg(v32.as_ref().unwrap());
            }
            l.arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
            // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd values; hd == 128.
            unsafe { l.launch(cfg) }.unwrap();
        };
        launch(&mut att);
        stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            launch(&mut att);
        }
        stream.synchronize().unwrap();
        let secs = t.elapsed().as_secs_f64() / reps.max(1) as f64;
        (stream.clone_dtoh(&att).unwrap(), secs)
    }

    fn flash_inputs(seed: u64, nh: usize, nkv: usize, p0: usize, b: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut s = seed;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (hd, cap) = (128usize, p0 + b);
        let q: Vec<f32> = (0..b * nh * hd).map(|_| (rnd() % 8001) as f32 / 1000.0 - 4.0).collect();
        // Mostly in [-1, 1], with every 97th value large, so some rows' scores span far and their
        // probabilities underflow, as a real head's do.
        let mut cache = || -> Vec<f32> {
            (0..cap * nkv * hd).map(|i| (rnd() % 2001) as f32 / 1000.0 - 1.0 + if i % 97 == 0 { 6.0 } else { 0.0 }).collect()
        };
        let (kc, vc) = (cache(), cache());
        (q, kc, vc)
    }

    #[test]
    fn a_faster_flash_attention_keeps_every_bit_of_mains() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let module = flash_module(&ctx);
        // The 30B's heads and the 0.6B's; chunks from one row to a full 1024 after short and long
        // caches, ragged where B*G is not a multiple of 64 and where p0 + b is not of 64. The 30B's
        // at ~16k and ~65k cached positions too: the lengths its long documents run at.
        let shapes = [(32, 4, 0, 1), (32, 4, 0, 300), (32, 4, 1000, 1024), (32, 4, 4097, 77), (16, 8, 37, 300), (16, 8, 0, 64), (16, 8, 130, 5),
                      (32, 4, 16_383, 300), (32, 4, 65_000, 77)];
        for (n, &(nh, nkv, p0, b)) in shapes.iter().enumerate() {
            let (q, kc, vc) = flash_inputs(0x5eed_f1a5_0000_0001 + n as u64, nh, nkv, p0, b);
            for (half, new, old) in [(true, "attn_flash_h", "attn_flash_main_h"), (false, "attn_flash", "attn_flash_main")] {
                let (got, _) = flash_run(&ctx, &module.load_function(new).unwrap(), half, &q, &kc, &vc, nh, nkv, p0, b, 0);
                let (want, _) = flash_run(&ctx, &module.load_function(old).unwrap(), half, &q, &kc, &vc, nh, nkv, p0, b, 0);
                let moved = got.iter().zip(&want).position(|(a, w)| a.to_bits() != w.to_bits());
                assert!(moved.is_none(), "{new} at nh {nh} nkv {nkv} p0 {p0} b {b}: att[{0}] = {1:e}, main {2:e}",
                        moved.unwrap(), got[moved.unwrap()], want[moved.unwrap()]);
            }
        }
    }

    /// hh_old: STRICT's prompt attention before cp.async, 4 warps on attn_mma_body with plain loads.
    /// The shapes are timed against it, and attn_mma_hh may err no more than it does against f64.
    const HH_OLD: &str = r#"
extern "C" __global__ void __launch_bounds__(128) hh_old(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                         int nh, int nkv, const int* posp, float scale, int B) {
    attn_mma_body<false, 0, false, false, true, false, true>(att, q, nullptr, nullptr, kc, nullptr, nullptr, vc, nullptr, nullptr, nh, nkv, posp, scale, B);
}
"#;

    /// BS-05: STRICT's prefill attention on the tensor cores (attn_mma_hh, Q and P as two f16 halves,
    /// `dhalf::split`) is f32-faithful. Against an f64 attention over the same f16 K and V, its worst
    /// output error, as a share of the output's sum of |p v| terms, is at most DH_MARGIN times
    /// attn_flash_h's, the f32 kernel STRICT runs today. DH_MARGIN is 4: two halves carry 22 bits
    /// against f32's 24. The 30B's heads, a short prompt, a chunk after 4k cached positions, and one
    /// after 16k, where the tile-to-tile chain is longest.
    #[test]
    fn strict_tensor_core_attention_errs_no_more_than_four_times_the_f32_kernel_against_f64() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        const DH_MARGIN: f64 = 4.0;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over f16 to f32 here");
        }
        let flash = flash_module(&ctx).load_function("attn_flash_h").unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let dh = mma_m.load_function("attn_mma_hh").unwrap();
        let stream = ctx.new_stream().unwrap();
        let hd = 128usize;
        for (n, &(nh, nkv, p0, b)) in [(32usize, 4usize, 0usize, 300usize), (32, 4, 4097, 77), (32, 4, 16_383, 32)].iter().enumerate() {
            let (q, kc, vc) = flash_inputs(0xb505_0000_0000_0001 + n as u64, nh, nkv, p0, b);
            let kh: Vec<half::f16> = kc.iter().map(|&v| half::f16::from_f32(v)).collect();
            let vh: Vec<half::f16> = vc.iter().map(|&v| half::f16::from_f32(v)).collect();
            let groups = (b * nh / nkv).div_ceil(64);
            let run = |f: &cudarc::driver::CudaFunction, cfg: LaunchConfig| -> Vec<f32> {
                let qs = stream.clone_htod(&q).unwrap();
                let k16 = stream.clone_htod(&kh.iter().map(|h| h.to_bits()).collect::<Vec<u16>>()).unwrap();
                let v16 = stream.clone_htod(&vh.iter().map(|h| h.to_bits()).collect::<Vec<u16>>()).unwrap();
                let pos = stream.clone_htod(&[p0 as i32]).unwrap();
                let mut att = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
                let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
                let mut l = stream.launch_builder(f);
                l.arg(&mut att).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                unsafe { l.launch(cfg) }.unwrap();
                stream.clone_dtoh(&att).unwrap()
            };
            let flat = LaunchConfig { grid_dim: (nkv as u32, groups as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let (f32_att, dh_att) = (run(&flash, flat), run(&dh, super::hh_launch(&dh, nkv, b * nh / nkv).unwrap()));
            // The f64 attention over the same halves: each row at position p0 + row sees 0..=p0 + row.
            let (g, kvd, scale) = (nh / nkv, nkv * hd, 1.0 / (hd as f64).sqrt());
            let (mut worst_f32, mut worst_dh, mut at) = (0f64, 0f64, (0, 0));
            for row in 0..b {
                for h in 0..nh {
                    let kvh = h / g;
                    let qv = &q[(row * nh + h) * hd..][..hd];
                    let n_pos = p0 + row + 1;
                    let s: Vec<f64> = (0..n_pos).map(|t| (0..hd).map(|d| qv[d] as f64 * kh[t * kvd + kvh * hd + d].to_f64()).sum::<f64>() * scale).collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let p: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
                    let l: f64 = p.iter().sum();
                    for d in 0..hd {
                        let (mut o, mut mag) = (0f64, 0f64);
                        for t in 0..n_pos {
                            let v = vh[t * kvd + kvh * hd + d].to_f64();
                            o += p[t] * v;
                            mag += (p[t] * v).abs();
                        }
                        let (o, mag) = (o / l, mag / l);
                        let i = (row * nh + h) * hd + d;
                        worst_f32 = worst_f32.max((f32_att[i] as f64 - o).abs() / mag);
                        let e = (dh_att[i] as f64 - o).abs() / mag;
                        if e > worst_dh {
                            worst_dh = e;
                            at = (row, h);
                        }
                    }
                }
            }
            println!("p0 {p0} b {b}: worst error as a share of sum |p v|: attn_flash_h {worst_f32:.3e}, attn_mma_hh {worst_dh:.3e} ({:.2}x)", worst_dh / worst_f32);
            assert!(worst_f32 > 0.0 && worst_dh <= DH_MARGIN * worst_f32,
                    "p0 {p0} b {b}: attn_mma_hh errs {worst_dh:.3e} (row {} head {}), past {DH_MARGIN} x attn_flash_h's {worst_f32:.3e}", at.0, at.1);
        }
    }

    /// The 30B's prompt attention may change STRICT's text only if it errs no more than hh_old, the
    /// kernel it replaces: against an f64 attention over the same f16 K and V, its largest and its
    /// mean absolute output error are each at or below hh_old's, on the 30B's heads, a short prompt,
    /// chunks after 4k and 16k cached positions, and a chunk at the last p0 of a 121,700-token prompt.
    /// just remote quiet gpu-test strict_prompt_attention_errs_no_more_than_the_kernel_it_replaces
    #[test]
    fn strict_prompt_attention_errs_no_more_than_the_kernel_it_replaces() {
        use cudarc::driver::PushKernelArg;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over f16 to f32 here");
        }
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(format!("{}{HH_OLD}", super::KERNELS_MMA), opts).unwrap()).unwrap();
        let (old, new) = (m.load_function("hh_old").unwrap(), m.load_function("attn_mma_hh").unwrap());
        let stream = ctx.new_stream().unwrap();
        let (nh, nkv, hd) = (32usize, 4usize, 128usize);
        let mut worse = Vec::new();
        for (n, &(p0, b)) in [(0usize, 300usize), (4097, 77), (16_383, 32), (120_388, 32)].iter().enumerate() {
            let (q, kc, vc) = flash_inputs(0xb505_0000_0000_0101 + n as u64, nh, nkv, p0, b);
            let kh: Vec<half::f16> = kc.iter().map(|&v| half::f16::from_f32(v)).collect();
            let vh: Vec<half::f16> = vc.iter().map(|&v| half::f16::from_f32(v)).collect();
            drop((kc, vc));
            let qs = stream.clone_htod(&q).unwrap();
            let k16 = stream.clone_htod(&kh.iter().map(|h| h.to_bits()).collect::<Vec<u16>>()).unwrap();
            let v16 = stream.clone_htod(&vh.iter().map(|h| h.to_bits()).collect::<Vec<u16>>()).unwrap();
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
            let run = |f: &cudarc::driver::CudaFunction| -> Vec<f32> {
                let mut att = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
                let cfg = super::hh_launch(f, nkv, b * nh / nkv).unwrap();
                let mut l = stream.launch_builder(f);
                l.arg(&mut att).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                unsafe { l.launch(cfg) }.unwrap();
                stream.clone_dtoh(&att).unwrap()
            };
            let (old_att, new_att) = (run(&old), run(&new));
            // The f64 attention over the same halves, one row a thread: row r at p0 + r sees 0..=p0 + r.
            let (g, kvd, scale) = (nh / nkv, nkv * hd, 1.0 / (hd as f64).sqrt());
            let want: Vec<f64> = std::thread::scope(|s| {
                let rows: Vec<_> = (0..b).map(|row| {
                    let (q, kh, vh) = (&q, &kh, &vh);
                    s.spawn(move || {
                        let mut out = vec![0f64; nh * hd];
                        for h in 0..nh {
                            let kvh = h / g;
                            let qv = &q[(row * nh + h) * hd..][..hd];
                            let n_pos = p0 + row + 1;
                            let sc: Vec<f64> = (0..n_pos).map(|t| {
                                let k = &kh[t * kvd + kvh * hd..][..hd];
                                (0..hd).map(|d| qv[d] as f64 * k[d].to_f64()).sum::<f64>() * scale
                            }).collect();
                            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                            let mut l = 0f64;
                            let o = &mut out[h * hd..][..hd];
                            for (t, &x) in sc.iter().enumerate() {
                                let p = (x - mx).exp();
                                l += p;
                                for (d, od) in o.iter_mut().enumerate() {
                                    *od += p * vh[t * kvd + kvh * hd + d].to_f64();
                                }
                            }
                            o.iter_mut().for_each(|od| *od /= l);
                        }
                        out
                    })
                }).collect();
                rows.into_iter().flat_map(|r| r.join().unwrap()).collect()
            });
            let errs = |got: &[f32]| -> (f64, f64) {
                let e = got.iter().zip(&want).map(|(&x, &w)| (x as f64 - w).abs());
                let (max, sum) = e.fold((0f64, 0f64), |(m, s), x| (m.max(x), s + x));
                (max, sum / want.len() as f64)
            };
            let ((old_max, old_mean), (new_max, new_mean)) = (errs(&old_att), errs(&new_att));
            let differ = old_att.iter().zip(&new_att).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            println!("p0 {p0} b {b}: abs error against f64, max then mean: hh_old {old_max:.6e} {old_mean:.6e} · attn_mma_hh {new_max:.6e} {new_mean:.6e} · {differ} of {} outputs differ",
                     new_att.len());
            if new_max > old_max || new_mean > old_mean {
                worse.push(format!("p0 {p0} b {b}: max {new_max:.6e} against {old_max:.6e}, mean {new_mean:.6e} against {old_mean:.6e}"));
            }
        }
        assert!(worse.is_empty(), "attn_mma_hh errs more than hh_old against f64 at {}", worse.join("; "));
    }

    /// BS-05's falsifier: one 1024-row chunk of the 30B's prompt attending after 16k, 65k and 121,700
    /// cached positions, on attn_flash_h (STRICT today), attn_mma_hh (BS-05) and attn_mma_h (plain
    /// f16, the tensor cores' ceiling), in ms and TFLOP/s (4 * 128 flops a head a key).
    /// just remote quiet gpu-test dhalf_attention_bench
    #[test]
    #[ignore]
    fn dhalf_attention_bench() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let flash = flash_module(&ctx).load_function("attn_flash_h").unwrap();
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let (hh, h) = (mma_m.load_function("attn_mma_hh").unwrap(), mma_m.load_function("attn_mma_h").unwrap());
        for (name, f) in [("attn_mma_hh", &hh), ("attn_mma_h", &h)] {
            println!("dhalf_bench {name}: {} registers, {} B spilled a thread", f.num_regs().unwrap(), f.local_size_bytes().unwrap());
        }
        let stream = ctx.new_stream().unwrap();
        let (nh, nkv, hd, b) = (32usize, 4usize, 128usize, 1024usize);
        for p0 in [16_384usize, 64_512, 120_676] {
            let (q, kc, vc) = flash_inputs(11, nh, nkv, p0, b);
            let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
            let qs = stream.clone_htod(&q).unwrap();
            let k16 = stream.clone_htod(&bits(&kc)).unwrap();
            let v16 = stream.clone_htod(&bits(&vc)).unwrap();
            drop((kc, vc));
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let mut att = stream.alloc_zeros::<f32>(b * nh * hd).unwrap();
            let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
            let flops = 4.0 * hd as f64 * nh as f64 * (0..b).map(|i| (p0 + i + 1) as f64).sum::<f64>();
            let mut line = format!("dhalf_bench p0 {p0} b {b}:");
            let mut first = 0f64;
            let groups = (b * nh / nkv).div_ceil(64);
            for (name, f, threads) in [("attn_flash_h", &flash, 256u32), ("attn_mma_hh", &hh, 128), ("attn_mma_h", &h, 128)] {
                let cfg = if name == "attn_mma_hh" { super::hh_launch(f, nkv, b * nh / nkv).unwrap() } else {
                    LaunchConfig { grid_dim: (nkv as u32, groups as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
                };
                let go = |att: &mut cudarc::driver::CudaSlice<f32>| {
                    let mut l = stream.launch_builder(f);
                    l.arg(att).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                    // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                    unsafe { l.launch(cfg) }.unwrap();
                };
                go(&mut att);
                stream.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..3 {
                    go(&mut att);
                }
                stream.synchronize().unwrap();
                let secs = t.elapsed().as_secs_f64() / 3.0;
                if first == 0.0 {
                    first = secs;
                }
                line += &format!(" {name} {:.1} ms {:.1} TFLOP/s ({:.2}x)", secs * 1e3, flops / secs / 1e12, first / secs);
            }
            println!("{line}");
        }
    }

    /// The card's own tensor-core rate: mma.sync from registers, eight independent sums a warp.
    const MMA_PEAK: &str = r#"
#define MMA16(d, a0, a1, a2, a3, b0, b1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
#define MMA8(d, a0, a1, b0) asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0))
#define MMAH(d, a0, a1, a2, a3, b0, b1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
// Each sum has operands of its own, so no two mma can be folded into one.
extern "C" __global__ void mma_peak(float* out, int iters, int k8) {
    unsigned a[8], b[8];
    for (int c = 0; c < 8; c++) { a[c] = 0x1c001c00u ^ (threadIdx.x + 37u * c); b[c] = 0x1c001c00u ^ ((threadIdx.x + 11u * c) << 16); }
    float d[8][4];
    unsigned e[8][2];
    for (int c = 0; c < 8; c++) { d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.0f; e[c][0] = e[c][1] = 0u; }
    if (k8 == 1) {
        for (int i = 0; i < iters; i++)
#pragma unroll
            for (int c = 0; c < 8; c++) MMA8(d[c], a[c], b[c], a[c]);
    } else if (k8 == 2) {
        for (int i = 0; i < iters; i++)
#pragma unroll
            for (int c = 0; c < 8; c++) MMAH(e[c], a[c], b[c], a[c], b[c], b[c], a[c]);
    } else {
        for (int i = 0; i < iters; i++)
#pragma unroll
            for (int c = 0; c < 8; c++) MMA16(d[c], a[c], b[c], a[c], b[c], b[c], a[c]);
    }
    float s = 0.0f;
    for (int c = 0; c < 8; c++) s += d[c][0] + d[c][1] + d[c][2] + d[c][3] + __uint_as_float(e[c][0] ^ e[c][1]);
    if (s == 1.2345f) out[0] = s;
}
"#;

    /// Seconds a call of `f` takes on `stream`, the mean of `reps` after one warm call.
    fn time_on(stream: &std::sync::Arc<cudarc::driver::CudaStream>, reps: usize, f: &dyn Fn()) -> f64 {
        f();
        stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            f();
        }
        stream.synchronize().unwrap();
        t.elapsed().as_secs_f64() / reps as f64
    }

    /// TFLOP/s of mma m16n8k16 with f32 sums, m16n8k8 with f32 sums, and m16n8k16 with f16 sums.
    fn mma_bar(ctx: &std::sync::Arc<cudarc::driver::CudaContext>, stream: &std::sync::Arc<cudarc::driver::CudaStream>) -> [f64; 3] {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let peak = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(MMA_PEAK, opts).unwrap()).unwrap().load_function("mma_peak").unwrap();
        // 8 warps a block, 8 blocks an SM, 8 independent sums a warp.
        let sms = super::sm_count().unwrap_or(82);
        let sink = stream.alloc_zeros::<f32>(1).unwrap();
        let iters = 4096i32;
        let mut bar = [0f64; 3];
        for (i, k8) in [0i32, 1, 2].into_iter().enumerate() {
            let go = || {
                let mut l = stream.launch_builder(&peak);
                l.arg(&sink).arg(&iters).arg(&k8);
                // SAFETY: out holds one float, written only on a sum no run reaches.
                unsafe { l.launch(LaunchConfig { grid_dim: (sms as u32 * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            };
            let secs = time_on(stream, 5, &go);
            let per = if k8 == 1 { 2.0 * 16.0 * 8.0 * 8.0 } else { 2.0 * 16.0 * 8.0 * 16.0 };
            bar[i] = (sms * 8 * 8) as f64 * iters as f64 * 8.0 * per / secs / 1e12;
        }
        println!("mma bar: m16n8k16 {:.1} TFLOP/s · m16n8k8 {:.1} TFLOP/s (f16 in, f32 sums) · m16n8k16 f16 sums {:.1} TFLOP/s ({sms} SMs)",
                 bar[0], bar[1], bar[2]);
        bar
    }

    /// Useful prompt-attention flops for `rows` queries after `p0` cached positions: QK and PV, a
    /// multiply and an add each, for every query head and every key it sees.
    fn prompt_attn_flops(nh: usize, hd: usize, p0: usize, rows: usize) -> f64 {
        4.0 * hd as f64 * nh as f64 * (0..rows).map(|i| (p0 + i + 1) as f64).sum::<f64>()
    }

    /// The first token at long context, ceiling first: the card's own tensor-core rate beside
    /// attn_mma_hh (the 30B's STRICT prompt) and attn_mma_h, one chunk of the 30B's own size after
    /// 16k, 65k and 121,700 cached positions, then a whole prompt's attention over 48 layers, summed
    /// chunk by chunk from a line through the three.  just remote quiet gpu-test prefill_attn_ceiling
    #[test]
    #[ignore]
    fn prefill_attn_ceiling() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let opts = || cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts()).unwrap()).unwrap();
        let (hh, h) = (mma_m.load_function("attn_mma_hh").unwrap(), mma_m.load_function("attn_mma_h").unwrap());
        for (name, f) in [("attn_mma_hh", &hh), ("attn_mma_h", &h)] {
            let threads = f.max_threads_per_block().unwrap() as u32;
            println!("prefill_ceiling {name}: {} registers, {} B spilled a thread, {} blocks of {threads} an SM", f.num_regs().unwrap(),
                     f.local_size_bytes().unwrap(), f.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None).unwrap());
        }
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| time_on(&stream, reps, f);
        let bar = mma_bar(&ctx, &stream);
        let (nh, nkv, hd, prompt) = (32usize, 4usize, 128usize, 121_700usize);
        let b = super::moe_prompt_chunk(crate::MOE_PROMPT_CHUNK, prompt, super::sm_count(), nh, nkv);
        let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
        let groups = (b * nh / nkv).div_ceil(64);
        let cfg = |name: &str| if name == "attn_mma_hh" { super::hh_launch(&hh, nkv, b * nh / nkv).unwrap() } else {
            LaunchConfig { grid_dim: (nkv as u32, groups as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }
        };
        let flops = |p0: usize, rows: usize| prompt_attn_flops(nh, hd, p0, rows);
        let mut fit = Vec::new();
        for p0 in [16_384usize, 64_512, prompt - b] {
            let (q, kc, vc) = flash_inputs(11, nh, nkv, p0, b);
            let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
            let qs = stream.clone_htod(&q).unwrap();
            let k16 = stream.clone_htod(&bits(&kc)).unwrap();
            let v16 = stream.clone_htod(&bits(&vc)).unwrap();
            drop((kc, vc));
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let att = std::cell::RefCell::new(stream.alloc_zeros::<f32>(b * nh * hd).unwrap());
            let mut line = format!("prefill_ceiling p0 {p0} b {b}:");
            for (name, f) in [("attn_mma_hh", &hh), ("attn_mma_h", &h)] {
                let go = || {
                    let mut a = att.borrow_mut();
                    let mut l = stream.launch_builder(f);
                    l.arg(&mut *a).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                    // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                    unsafe { l.launch(cfg(name)) }.unwrap();
                };
                let secs = time(3, &go);
                let tf = flops(p0, b) / secs / 1e12;
                line += &format!(" {name} {:.2} ms {:.1} TFLOP/s ({:.0}% of m16n8k16)", secs * 1e3, tf, 100.0 * tf / bar[0]);
                if name == "attn_mma_hh" {
                    fit.push((p0 as f64, secs));
                }
            }
            println!("{line}");
        }
        // attn_mma_hh's chunk time as a line in p0, least squares through the three.
        let n = fit.len() as f64;
        let (sx, sy) = (fit.iter().map(|f| f.0).sum::<f64>(), fit.iter().map(|f| f.1).sum::<f64>());
        let sxx = fit.iter().map(|f| f.0 * f.0).sum::<f64>();
        let sxy = fit.iter().map(|f| f.0 * f.1).sum::<f64>();
        let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        let icpt = (sy - slope * sx) / n;
        for &(x, y) in &fit {
            println!("prefill_ceiling line at p0 {x}: {:.2} ms against {:.2} measured", (icpt + slope * x) * 1e3, y * 1e3);
        }
        for whole in [16_384usize, 65_502, prompt] {
            let mut secs = 0.0;
            let mut useful = 0.0;
            for p0 in (0..whole).step_by(b) {
                let rows = b.min(whole - p0);
                secs += (icpt + slope * p0 as f64).max(0.0) * rows as f64 / b as f64;
                useful += flops(p0, rows);
            }
            println!("prefill_ceiling prompt {whole}: attn_mma_hh 48 layers {:.1} s · {:.2} PFLOP useful · at m16n8k16's rate {:.1} s, twice that for two halves {:.1} s",
                     secs * 48.0, useful * 48.0 / 1e15, useful * 48.0 / (bar[0] * 1e12), 2.0 * useful * 48.0 / (bar[0] * 1e12));
        }
    }

    /// The 30B's STRICT prompt attention keeps its tensor cores 62% busy at long context: the last
    /// chunk of a 121,700-token prompt through attn_mma_hh, whose two halves issue two mma for every
    /// useful one, takes no longer than 2 * useful / (0.62 * the card's own m16n8k16 rate, measured
    /// in the same run), about 61 ms on a 3090.  just remote quiet gpu-test prefill_attn_bar
    #[test]
    #[ignore]
    fn prefill_attn_bar() {
        prefill_attn_busy(0.62);
    }

    /// The next step past prefill_attn_bar, not yet met: 70% busy, about 54 ms on a 3090.
    /// just remote quiet gpu-test prefill_attn_target
    #[test]
    #[ignore]
    fn prefill_attn_target() {
        prefill_attn_busy(0.70);
    }

    /// The last chunk of a 121,700-token prompt through attn_mma_hh keeps the tensor cores at least
    /// `share` busy.
    fn prefill_attn_busy(share: f64) {
        use cudarc::driver::PushKernelArg;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let hh = mma_m.load_function("attn_mma_hh").unwrap();
        let stream = ctx.new_stream().unwrap();
        let bar = mma_bar(&ctx, &stream);
        let (nh, nkv, hd, prompt) = (32usize, 4usize, 128usize, 121_700usize);
        let b = super::moe_prompt_chunk(crate::MOE_PROMPT_CHUNK, prompt, super::sm_count(), nh, nkv);
        let p0 = prompt - b;
        let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
        let cfg = super::hh_launch(&hh, nkv, b * nh / nkv).unwrap();
        let (q, kc, vc) = flash_inputs(11, nh, nkv, p0, b);
        let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
        let qs = stream.clone_htod(&q).unwrap();
        let k16 = stream.clone_htod(&bits(&kc)).unwrap();
        let v16 = stream.clone_htod(&bits(&vc)).unwrap();
        drop((kc, vc));
        let pos = stream.clone_htod(&[p0 as i32]).unwrap();
        let att = std::cell::RefCell::new(stream.alloc_zeros::<f32>(b * nh * hd).unwrap());
        let go = || {
            let mut a = att.borrow_mut();
            let mut l = stream.launch_builder(&hh);
            l.arg(&mut *a).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
            // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
            unsafe { l.launch(cfg) }.unwrap();
        };
        let secs = time_on(&stream, 5, &go);
        let useful = prompt_attn_flops(nh, hd, p0, b);
        let limit = 2.0 * useful / (share * bar[0] * 1e12);
        let busy = 2.0 * useful / secs / (bar[0] * 1e12);
        println!("prefill_attn_busy {:.0}% p0 {p0} b {b}: attn_mma_hh {:.2} ms, limit {:.2} ms, tensor cores {:.0}% busy (bar {:.1} TFLOP/s)",
                 100.0 * share, secs * 1e3, limit * 1e3, 100.0 * busy, bar[0]);
        assert!(secs <= limit, "attn_mma_hh takes {:.2} ms at p0 {p0}, over the {:.2} ms that {:.0}% of the card's mma rate allows",
                secs * 1e3, limit * 1e3, 100.0 * share);
    }

    /// attn_hh_body's floors, each a kernel of 8 warps as attn_mma_hh is.
    const HH_LIMITS: &str = r#"
#define HH_K(NAME, ...) extern "C" __global__ void __launch_bounds__(256) NAME(float* att, const float* q, const unsigned short* kc, \
        const unsigned short* vc, int nh, int nkv, const int* posp, float scale, int B) { \
    attn_hh_body<8, true, true, true, __VA_ARGS__>(att, q, kc, vc, nh, nkv, posp, scale, B); }
HH_K(hh_load, 1)
HH_K(hh_mma, 2)
"#;

    /// What holds attn_mma_hh under the tensor cores' rate on the last chunk of a 121,700-token prompt:
    /// beside it, its memory floor (hh_load: K and V streamed as it streams them, nothing computed, a
    /// checksum written), the floor with no global loads (hh_mma: one tile of K and V read, every tile
    /// computed, softmax and barriers kept), each with its busy share by prefill_attn_busy's arithmetic,
    /// twice round.  just remote quiet gpu-test prefill_attn_limits
    #[test]
    #[ignore]
    fn prefill_attn_limits() {
        use cudarc::driver::PushKernelArg;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(format!("{}{HH_LIMITS}", super::KERNELS_MMA), opts).unwrap()).unwrap();
        let names = ["attn_mma_hh", "hh_load", "hh_mma"];
        for name in names {
            let f = m.load_function(name).unwrap();
            println!("prefill_limits {name}: {} registers, {} B spilled a thread", f.num_regs().unwrap(), f.local_size_bytes().unwrap());
        }
        let stream = ctx.new_stream().unwrap();
        let bar = mma_bar(&ctx, &stream);
        let (nh, nkv, hd, prompt) = (32usize, 4usize, 128usize, 121_700usize);
        let b = super::moe_prompt_chunk(crate::MOE_PROMPT_CHUNK, prompt, super::sm_count(), nh, nkv);
        let (nhi, nkvi, scale, bi) = (nh as i32, nkv as i32, 1.0f32 / (hd as f32).sqrt(), b as i32);
        let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
        let p0 = prompt - b;
        let (q, kc, vc) = flash_inputs(11, nh, nkv, p0, b);
        let qs = stream.clone_htod(&q).unwrap();
        let k16 = stream.clone_htod(&bits(&kc)).unwrap();
        let v16 = stream.clone_htod(&bits(&vc)).unwrap();
        drop((q, kc, vc));
        let pos = stream.clone_htod(&[p0 as i32]).unwrap();
        let useful = prompt_attn_flops(nh, hd, p0, b);
        let att = std::cell::RefCell::new(stream.alloc_zeros::<f32>(b * nh * hd).unwrap());
        // Twice round, so a time that moves between runs of one kernel shows.
        for name in names.into_iter().chain(names) {
            let f = m.load_function(name).unwrap();
            let cfg = super::hh_launch(&f, nkv, b * nh / nkv).unwrap();
            let go = || {
                let mut a = att.borrow_mut();
                let mut l = stream.launch_builder(&f);
                l.arg(&mut *a).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                unsafe { l.launch(cfg) }.unwrap();
            };
            // Zeroed first, so a probe that writes nothing sums to zero.
            stream.memset_zeros(&mut *att.borrow_mut()).unwrap();
            let secs = time_on(&stream, 5, &go);
            let got = stream.clone_dtoh(&*att.borrow()).unwrap();
            let sum: f64 = got.iter().map(|&x| x as f64).sum();
            assert!(sum != 0.0, "{name} wrote nothing: its work may have been optimised away");
            println!("prefill_limits p0 {p0} b {b} {name}: {:.2} ms, tensor cores {:.0}% busy, output sum {sum:.6e}",
                     secs * 1e3, 100.0 * 2.0 * useful / secs / (bar[0] * 1e12));
        }
    }

    /// Shapes of attn_mma_hh's arithmetic, each timed at 16k and on the last chunk of a 121,700-token
    /// prompt and compared bit for bit with hh_old (4 warps, plain loads): attn_mma_hh (8 warps,
    /// cp.async) and hh_w4_kmlmcp (4 warps, cp.async).  just remote quiet gpu-test prefill_attn_shapes
    #[test]
    #[ignore]
    fn prefill_attn_shapes() {
        use cudarc::driver::PushKernelArg;
        const SHAPES: &str = r#"
extern "C" __global__ void __launch_bounds__(128) hh_w4_kmlmcp(float* att, const float* q, const unsigned short* kc, const unsigned short* vc,
                                                               int nh, int nkv, const int* posp, float scale, int B) {
    attn_hh_body<4, true, true, true>(att, q, kc, vc, nh, nkv, posp, scale, B);
}
"#;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(format!("{}{HH_OLD}{SHAPES}", super::KERNELS_MMA), opts).unwrap()).unwrap();
        let stream = ctx.new_stream().unwrap();
        let bar = mma_bar(&ctx, &stream);
        let (nh, nkv, hd, prompt) = (32usize, 4usize, 128usize, 121_700usize);
        let b = super::moe_prompt_chunk(crate::MOE_PROMPT_CHUNK, prompt, super::sm_count(), nh, nkv);
        let (nhi, nkvi, bi, scale) = (nh as i32, nkv as i32, b as i32, 1.0f32 / (hd as f32).sqrt());
        for p0 in [16_384usize, prompt - b] {
            let (q, kc, vc) = flash_inputs(11, nh, nkv, p0, b);
            let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
            let qs = stream.clone_htod(&q).unwrap();
            let k16 = stream.clone_htod(&bits(&kc)).unwrap();
            let v16 = stream.clone_htod(&bits(&vc)).unwrap();
            drop((kc, vc));
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let useful = prompt_attn_flops(nh, hd, p0, b);
            let mut want: Option<Vec<f32>> = None;
            let shapes = ["hh_old", "attn_mma_hh", "hh_w4_kmlmcp"];
            // Twice round, so a time that moves between runs of one kernel shows.
            for name in shapes.into_iter().chain(shapes) {
                let f = m.load_function(name).unwrap();
                let att = std::cell::RefCell::new(stream.alloc_zeros::<f32>(b * nh * hd).unwrap());
                let cfg = super::hh_launch(&f, nkv, b * nh / nkv).unwrap();
                let warps = cfg.block_dim.0 / 32;
                let go = || {
                    let mut a = att.borrow_mut();
                    let mut l = stream.launch_builder(&f);
                    l.arg(&mut *a).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&bi);
                    // SAFETY: q and att hold b*nh*hd floats; the caches (p0 + b)*nkv*hd halves; hd == 128.
                    unsafe { l.launch(cfg) }.unwrap();
                };
                let secs = time_on(&stream, 5, &go);
                let got = stream.clone_dtoh(&*att.borrow()).unwrap();
                let differ = want.as_ref().map_or(0, |w| w.iter().zip(&got).filter(|(x, y)| x.to_bits() != y.to_bits()).count());
                // The largest move from hh_old's output, as a share of that output's largest magnitude.
                let moved = want.as_ref().map_or(0.0, |w| {
                    let top = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    w.iter().zip(&got).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / top
                });
                println!("prefill_shapes p0 {p0} {name}: {warps} warps, {} regs, {} B spilled, {} blocks an SM · {:.2} ms · tensor cores {:.0}% busy · {differ} of {} outputs differ from hh_old, by {moved:.2e} at most",
                         f.num_regs().unwrap(), f.local_size_bytes().unwrap(), f.occupancy_max_active_blocks_per_multiprocessor(32 * warps, 0, None).unwrap(),
                         secs * 1e3, 100.0 * 2.0 * useful / secs / (bar[0] * 1e12), got.len());
                if want.is_none() {
                    want = Some(got);
                }
            }
        }
    }

    /// How long one 1024-row chunk of the 30B attends after 15k and 64k cached positions, main's
    /// kernel against this one.  just remote quiet gpu-test flash_bench
    #[test]
    #[ignore]
    fn flash_bench() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let module = flash_module(&ctx);
        for name in ["attn_flash_main_h", "attn_flash_h"] {
            let f = module.load_function(name).unwrap();
            println!("flash_bench {name}: {} registers, {} B spilled a thread, {} B shared, {} blocks an SM", f.num_regs().unwrap(),
                     f.local_size_bytes().unwrap(), f.shared_size_bytes().unwrap(),
                     f.occupancy_max_active_blocks_per_multiprocessor(256, 0, None).unwrap());
        }
        // whole_wave_chunk sizes the 30B's prompt chunk by this count: a card that runs another
        // number of blocks an SM needs it changed.
        let blocks = module.load_function("attn_flash_h").unwrap().occupancy_max_active_blocks_per_multiprocessor(256, 0, None).unwrap();
        assert_eq!(blocks as usize, super::FLASH_BLOCKS_PER_SM, "attn_flash_h blocks an SM on this card");
        println!("flash_bench whole-wave chunk on this card: {} rows ({:?} SMs)", super::whole_wave_chunk(1024, super::sm_count(), 32, 4), super::sm_count());
        for p0 in [15_360usize, 64_512] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, p0, 1024);
            let (_, old) = flash_run(&ctx, &module.load_function("attn_flash_main_h").unwrap(), true, &q, &kc, &vc, 32, 4, p0, 1024, 3);
            let (_, new) = flash_run(&ctx, &module.load_function("attn_flash_h").unwrap(), true, &q, &kc, &vc, 32, 4, p0, 1024, 3);
            println!("flash_bench p0 {p0} b 1024: main {:.2} ms · this {:.2} ms · {:.2}x", old * 1e3, new * 1e3, old / new);
        }
        // Rows per chunk against whole waves: b / 2 blocks, 164 at a time on the 3090.
        let f = module.load_function("attn_flash_h").unwrap();
        for b in [656usize, 984, 1024, 1312] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, 64_512, b);
            let (_, t) = flash_run(&ctx, &f, true, &q, &kc, &vc, 32, 4, 64_512, b, 3);
            println!("flash_bench waves p0 64512 b {b}: {} blocks · {:.2} ms · {:.2} ms per 1000 rows", b / 2, t * 1e3, t * 1e6 / b as f64);
        }
        // The chunks a short prompt runs, where a block walks few tiles: 1 768 tokens as 1024 + 744,
        // 2 672 as 1312 + 1312 + 48. A layer's attention for the whole prompt is their sum.
        for (prompt, chunks) in [(1768usize, &[(0usize, 1024usize), (1024, 744)][..]), (2672, &[(0, 1312), (1312, 1312), (2624, 48)][..])] {
            let mut sum = 0.0;
            for &(p0, b) in chunks {
                let (q, kc, vc) = flash_inputs(7, 32, 4, p0, b);
                let (_, t) = flash_run(&ctx, &f, true, &q, &kc, &vc, 32, 4, p0, b, 20);
                println!("flash_bench short p0 {p0} b {b}: {:.3} ms", t * 1e3);
                sum += t;
            }
            println!("flash_bench short prompt {prompt}: {:.3} ms a layer, {:.1} ms over 48 layers", sum * 1e3, sum * 48e3);
        }
    }

    /// attn_partial_t and attn_combine as main 17da01a has them, renamed: the bits every faster decode
    /// attention must keep.
    const ATTN_DECODE_MAIN: &str = r#"
template <typename C>
__device__ __forceinline__ void attn_partial_main_t(float* part, const float* q, const C* kc, const C* vc,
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
        const C* k = kc + (size_t)(t0 + t) * kvd + kvh * hd;
        float kr[8];
        for (int i = 0; i < 8; i++) kr[i] = (lane + 32 * i < hd) ? kv_ld(k, lane + 32 * i) : 0.0f;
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
        for (int t = 0; t < L; t++) { float e = LX_EXP(sc[j][t] - m); sc[j][t] = e; l = l + e; }
        ml[j][0] = m;
        ml[j][1] = l;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < G * hd; o += blockDim.x) {
        int j = o / hd, d = o % hd;
        float a = 0.0f;
        for (int t = 0; t < L; t++) a = fmaf(sc[j][t], kv_ld(vc, (size_t)(t0 + t) * kvd + kvh * hd + d), a);
        float* p = part + ((size_t)(kvh * G + j) * S + s) * (hd + 2);
        p[2 + d] = a;
        if (d == 0) { p[0] = ml[j][0]; p[1] = ml[j][1]; }
    }
}
extern "C" __global__ void attn_partial_main(float* part, const float* q, const float* kc, const float* vc,
                                        int nh, int nkv, int hd, const int* posp, float scale, int S) {
    attn_partial_main_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S);
}
extern "C" __global__ void attn_partial_main_h(float* part, const float* q, const unsigned short* kc, const unsigned short* vc,
                                          int nh, int nkv, int hd, const int* posp, float scale, int S) {
    attn_partial_main_t(part, q, kc, vc, nh, nkv, hd, posp, scale, S);
}
extern "C" __global__ void attn_combine_main(float* out, const float* part, int hd, int S, const int* posp, int zb) {
    int h = blockIdx.x, d = threadIdx.x, nh = gridDim.x;
    part += (size_t)blockIdx.y * nh * S * (hd + 2);
    out += (size_t)(zb + blockIdx.y) * nh * hd;
    const float* p = part + (size_t)h * S * (hd + 2);
    int n = *posp + zb + blockIdx.y + 1, R = att_run(n);
    int used = (n + R - 1) / R;
    float M = -3.0e38f;
    for (int s = 0; s < used; s++) M = fmaxf(M, p[s * (hd + 2)]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < used; s++) {
        const float* ps = p + s * (hd + 2);
        float c = LX_EXP(ps[0] - M);
        num += c * ps[2 + d];
        den += c * ps[1];
    }
    out[h * hd + d] = num / den;
}
// main 9376774's attn_combine, for combine_bench's before: a block a head, a thread a dimension,
// each run's c staged in shared a tile at a time, the runs' V read straight from part.
#define ATT_COMBINE_TILE 1024
extern "C" __global__ void attn_combine_tile(float* out, const float* part, int hd, int S, const int* posp, int zb) {
    int h = blockIdx.x, d = threadIdx.x, nh = gridDim.x;
    part += (size_t)blockIdx.y * nh * S * (hd + 2);
    out += (size_t)(zb + blockIdx.y) * nh * hd;
    const float* p = part + (size_t)h * S * (hd + 2);
    int n = *posp + zb + blockIdx.y + 1, R = att_run(n);
    int used = (n + R - 1) / R;
    __shared__ float red[256];
    __shared__ float cs[ATT_COMBINE_TILE];
    float M = -3.0e38f;
    for (int s = d; s < used; s += blockDim.x) M = fmaxf(M, p[s * (hd + 2)]);
    red[d] = M;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (d < o && d + o < blockDim.x) red[d] = fmaxf(red[d], red[d + o]);
        __syncthreads();
    }
    M = red[0];
    float num = 0.0f, den = 0.0f;
    for (int s0 = 0; s0 < used; s0 += ATT_COMBINE_TILE) {
        int T = min(used - s0, ATT_COMBINE_TILE);
        __syncthreads();
        for (int i = d; i < T; i += blockDim.x) cs[i] = LX_EXP(p[(s0 + i) * (hd + 2)] - M);
        __syncthreads();
#pragma unroll 8
        for (int i = 0; i < T; i++) {
            const float* ps = p + (s0 + i) * (hd + 2);
            float c = cs[i];
            num += c * ps[2 + d];
            den += c * ps[1];
        }
    }
    out[h * hd + d] = num / den;
}
"#;

    /// One decode step's inputs on the card, as Gpu::decode holds them: q, the caches (f16 when
    /// `half`, else f32) of n positions, the position n - 1. The 30B's shape: 32 heads, 4 KV heads, hd 128.
    struct DecodeIn {
        q: cudarc::driver::CudaSlice<f32>,
        k16: Option<cudarc::driver::CudaSlice<u16>>,
        v16: Option<cudarc::driver::CudaSlice<u16>>,
        k32: Option<cudarc::driver::CudaSlice<f32>>,
        v32: Option<cudarc::driver::CudaSlice<f32>>,
        pos: cudarc::driver::CudaSlice<i32>,
        n: usize,
    }

    fn decode_in(stream: &std::sync::Arc<cudarc::driver::CudaStream>, q: &[f32], kc: &[f32], vc: &[f32], n: usize, half: bool) -> DecodeIn {
        let h = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
        let (k16, v16, k32, v32) = if half {
            (Some(stream.clone_htod(&h(kc)).unwrap()), Some(stream.clone_htod(&h(vc)).unwrap()), None, None)
        } else {
            (None, None, Some(stream.clone_htod(kc).unwrap()), Some(stream.clone_htod(vc).unwrap()))
        };
        DecodeIn { q: stream.clone_htod(q).unwrap(), k16, v16, k32, v32, pos: stream.clone_htod(&[(n - 1) as i32]).unwrap(), n }
    }

    /// One launch of a decode partial kernel, as Gpu::decode launches attn_partial, into `part`.
    fn decode_partial(stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &cudarc::driver::CudaFunction, d: &DecodeIn,
                      part: &cudarc::driver::CudaSlice<f32>) {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let (nh, nkv, hd, runs) = (32i32, 4i32, 128i32, super::att_runs(d.n) as i32);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut b = stream.launch_builder(f);
        b.arg(part).arg(&d.q);
        if let (Some(k), Some(v)) = (&d.k16, &d.v16) {
            b.arg(k).arg(v);
        } else {
            b.arg(d.k32.as_ref().unwrap()).arg(d.v32.as_ref().unwrap());
        }
        b.arg(&nh).arg(&nkv).arg(&hd).arg(&d.pos).arg(&scale).arg(&runs);
        let cfg = LaunchConfig { grid_dim: (nkv as u32, runs as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the caches hold n*nkv*hd values, position n - 1; part holds nh*runs runs of hd + 2.
        unsafe { b.launch(cfg) }.unwrap();
    }

    /// One launch of attn_combine over `part`, as Gpu::decode launches it (combine_cfg), into `att`.
    fn decode_combine(stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &cudarc::driver::CudaFunction, d: &DecodeIn,
                      part: &cudarc::driver::CudaSlice<f32>, att: &cudarc::driver::CudaSlice<f32>) {
        combine_launch(stream, f, d, part, att, super::combine_cfg(32, 1, 128));
    }

    /// One launch of a combine kernel of main's shape (attn_combine_main, attn_combine_tile): a
    /// block a head, a thread a dimension.
    fn decode_combine_main(stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &cudarc::driver::CudaFunction, d: &DecodeIn,
                           part: &cudarc::driver::CudaSlice<f32>, att: &cudarc::driver::CudaSlice<f32>) {
        let cfg = cudarc::driver::LaunchConfig { grid_dim: (32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        combine_launch(stream, f, d, part, att, cfg);
    }

    fn combine_launch(stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &cudarc::driver::CudaFunction, d: &DecodeIn,
                      part: &cudarc::driver::CudaSlice<f32>, att: &cudarc::driver::CudaSlice<f32>, cfg: cudarc::driver::LaunchConfig) {
        use cudarc::driver::PushKernelArg;
        let (hd, runs) = (128i32, super::att_runs(d.n) as i32);
        let mut b = stream.launch_builder(f);
        b.arg(att).arg(part).arg(&hd).arg(&runs).arg(&d.pos).arg(&0i32);
        // SAFETY: part holds 32*runs runs of hd + 2, those up to the position written; att 32*hd floats.
        unsafe { b.launch(cfg) }.unwrap();
    }

    fn same_bits(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        let at = got.iter().zip(want).position(|(g, w)| g.to_bits() != w.to_bits());
        if let Some(i) = at {
            panic!("{what}: [{i}] = {} ({:#010x}), main's {} ({:#010x})", got[i], got[i].to_bits(), want[i], want[i].to_bits());
        }
    }

    /// KV head 0's query heads (0-7) all positive, and in its cache: run 0 (positions 0-63) negative
    /// keys but for two equal positive rows, 5 and 9, so every head's scores tie at the max; run 1
    /// (64-127) negative but for row 70 of +0 and row 80 of -0, so every head's max is a zero score.
    fn plant_ties(q: &mut [f32], kc: &mut [f32]) {
        let (hd, kvd) = (128usize, 512usize);
        for x in &mut q[..8 * hd] {
            *x = x.abs() + 0.01;
        }
        for t in 0..128 {
            let row = &mut kc[t * kvd..t * kvd + hd];
            for (i, x) in row.iter_mut().enumerate() {
                *x = match t {
                    5 | 9 => 0.5 + (i % 7) as f32 * 0.125,
                    70 => 0.0,
                    80 => -0.0,
                    _ => -(x.abs()) - 0.01,
                };
            }
        }
    }

    /// O-40: decode attention over an f16 cache at the 30B's shape fits at least 3 blocks of 256 an
    /// SM, so more of a run's loads are in flight. Its static shared memory held it to 2 (45,184 B:
    /// K and V each a buffer, and attn_partial_t's arrays beside them in the same kernel).
    #[test]
    fn decode_attention_fits_three_blocks_an_sm() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let k = m.load_function("attn_partial_h").unwrap();
        let blocks = k.occupancy_max_active_blocks_per_multiprocessor(256, 0, None).unwrap();
        println!("attn_partial_h: {} registers, {} B spilled, {} B static shared, {blocks} blocks of 256 an SM",
                 k.num_regs().unwrap(), k.local_size_bytes().unwrap(), k.shared_size_bytes().unwrap());
        assert!(super::partial_h_fits(128, 32, 4), "the 30B's heads take attn_partial_h");
        assert!(blocks >= 3, "attn_partial_h fits {blocks} blocks of 256 an SM, under 3");
    }

    /// Decode attention keeps main's bits: attn_partial against main's copy, partial for partial,
    /// and attn_combine against main's copy over the same (main's) partials, at short runs (ATT_SHORT
    /// and either side of it), 16k, 65.5k and 121.7k positions, f16 and f32 caches, STRICT and warp
    /// arithmetic; and where a run's scores tie at the max, and where the max is a zero score.
    #[test]
    fn a_faster_decode_attention_keeps_every_bit_of_mains() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut checked = 0;
        for prefix in ["", super::FAST_MATH] {
            let m = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{prefix}{}\n{ATTN_DECODE_MAIN}", super::KERNELS)).unwrap()).unwrap();
            let f = |s: &str| m.load_function(s).unwrap();
            let (comb_main, comb) = (f("attn_combine_main"), f("attn_combine"));
            for (n, half, ties) in [(1000usize, true, false), (1024, true, false), (1025, true, false), (4096, true, true), (16_384, true, false),
                                    (16_384, false, false), (65_502, true, false), (121_716, true, false)] {
                let what = format!("{} n {n} {}{}", if prefix.is_empty() { "STRICT" } else { "warp" }, if half { "f16" } else { "f32" },
                                   if ties { " ties" } else { "" });
                let (mut q, mut kc, vc) = flash_inputs(11 + n as u64, 32, 4, n - 1, 1);
                if ties {
                    plant_ties(&mut q, &mut kc);
                }
                let d = decode_in(&stream, &q, &kc, &vc, n, half);
                let (pf_main, pf) = if half { (f("attn_partial_main_h"), f("attn_partial_h")) } else { (f("attn_partial_main"), f("attn_partial")) };
                let len = 32 * super::att_runs(n) * 130;
                let (pm, pn) = (stream.alloc_zeros::<f32>(len).unwrap(), stream.alloc_zeros::<f32>(len).unwrap());
                decode_partial(&stream, &pf_main, &d, &pm);
                decode_partial(&stream, &pf, &d, &pn);
                let (am, an) = (stream.alloc_zeros::<f32>(32 * 128).unwrap(), stream.alloc_zeros::<f32>(32 * 128).unwrap());
                decode_combine_main(&stream, &comb_main, &d, &pm, &am);
                decode_combine(&stream, &comb, &d, &pm, &an);
                let (pm, pn) = (stream.clone_dtoh(&pm).unwrap(), stream.clone_dtoh(&pn).unwrap());
                same_bits(&format!("{what} partials"), &pn, &pm);
                let (am, an) = (stream.clone_dtoh(&am).unwrap(), stream.clone_dtoh(&an).unwrap());
                assert!(am.iter().all(|x| x.is_finite()), "{what}: main's output is not finite");
                same_bits(&format!("{what} combine"), &an, &am);
                if ties {
                    let runs = super::att_runs(n);
                    for j in 0..8 {
                        let (m0, m1) = (pm[(j * runs) * 130], pm[(j * runs + 1) * 130]);
                        assert!(m0 > 0.0, "{what}: head {j}'s run 0 max {m0} is not the planted positive tie");
                        assert_eq!(m1.to_bits(), 0, "{what}: head {j}'s run 1 max {m1} is not +0");
                    }
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 16, "cases checked");
    }

    /// How long one token's combine takes on one layer of the 30B (32 heads, hd 128) at 65.5k and
    /// 121.7k cached positions, over the same partials: main 17da01a's (attn_combine_main), main
    /// 9376774's (attn_combine_tile) and attn_combine at combine_cfg, in turn twice; with its output
    /// held to the tile's bits.  just remote quiet gpu-test combine_bench
    #[test]
    #[ignore]
    fn combine_bench() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}\n{ATTN_DECODE_MAIN}", super::KERNELS)).unwrap()).unwrap();
        let f = |s: &str| module.load_function(s).unwrap();
        let (pm, seq, tile, comb) = (f("attn_partial_main_h"), f("attn_combine_main"), f("attn_combine_tile"), f("attn_combine"));
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        for n in [65_502usize, 121_716] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, n - 1, 1);
            let d = decode_in(&stream, &q, &kc, &vc, n, true);
            let runs = super::att_runs(n);
            let part = stream.alloc_zeros::<f32>(32 * runs * 130).unwrap();
            decode_partial(&stream, &pm, &d, &part);
            let (at, an) = (stream.alloc_zeros::<f32>(32 * 128).unwrap(), stream.alloc_zeros::<f32>(32 * 128).unwrap());
            decode_combine_main(&stream, &tile, &d, &part, &at);
            decode_combine(&stream, &comb, &d, &part, &an);
            same_bits(&format!("combine_bench n {n}"), &stream.clone_dtoh(&an).unwrap(), &stream.clone_dtoh(&at).unwrap());
            let bytes = (32 * runs * 130 * 4) as f64;
            for round in 0..2 {
                let ts = time(50, &|| decode_combine_main(&stream, &seq, &d, &part, &at));
                let tt = time(50, &|| decode_combine_main(&stream, &tile, &d, &part, &at));
                let tn = time(50, &|| decode_combine(&stream, &comb, &d, &part, &an));
                println!("combine_bench n {n} round {round}: {runs} runs, part {:.1} MB · 17da01a {:.1} µs · 9376774 {:.1} µs ({:.0} GB/s) · this {:.1} µs ({:.0} GB/s, {:.2}x) · 48 layers {:.2} ms against {:.2} ms",
                         bytes / 1e6, ts * 1e6, tt * 1e6, bytes / tt / 1e9, tn * 1e6, bytes / tn / 1e9, tt / tn, tn * 48e3, tt * 48e3);
            }
        }
    }

    /// How long one token's decode attention takes on one layer of the 30B (32 heads, 4 KV heads,
    /// f16 cache) at 65.5k and 121.7k cached positions: attn_partial_h and attn_combine against main's
    /// copies, each timed alone, and a plain 16-byte read of the same K and V bytes (the card's read
    /// ceiling for this many bytes).  just remote quiet gpu-test decode_attn_bench
    #[test]
    #[ignore]
    fn decode_attn_bench() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        const READ: &str = r#"
extern "C" __global__ void read16(float* out, const uint4* a, const uint4* b, long n) {
    unsigned x = 0;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        uint4 u = a[i], v = b[i];
        x ^= u.x ^ u.y ^ u.z ^ u.w ^ v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x9e3779b9u) out[0] = 1.0f;
}
"#;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}\n{ATTN_DECODE_MAIN}", super::KERNELS)).unwrap()).unwrap();
        let rm = ctx.load_module(cudarc::nvrtc::compile_ptx(READ).unwrap()).unwrap();
        let f = |s: &str| module.load_function(s).unwrap();
        let (pm, pn, cm, cn, read) = (f("attn_partial_main_h"), f("attn_partial_h"), f("attn_combine_main"), f("attn_combine"), rm.load_function("read16").unwrap());
        for (name, k) in [("attn_partial_main_h", &pm), ("attn_partial_h", &pn)] {
            println!("decode_attn_bench {name}: {} registers, {} B spilled, {} B static shared, {} blocks of 256 an SM; {:?} SMs",
                     k.num_regs().unwrap(), k.local_size_bytes().unwrap(), k.shared_size_bytes().unwrap(),
                     k.occupancy_max_active_blocks_per_multiprocessor(256, 0, None).unwrap(), super::sm_count());
        }
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        for n in [65_502usize, 121_716] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, n - 1, 1);
            let d = decode_in(&stream, &q, &kc, &vc, n, true);
            let runs = super::att_runs(n);
            let part = stream.alloc_zeros::<f32>(32 * runs * 130).unwrap();
            let att = stream.alloc_zeros::<f32>(32 * 128).unwrap();
            let sink = stream.alloc_zeros::<f32>(1).unwrap();
            let words = (n * 4 * 128 * 2 / 16) as i64;
            let run_read = || {
                let mut b = stream.launch_builder(&read);
                b.arg(&sink).arg(d.k16.as_ref().unwrap()).arg(d.v16.as_ref().unwrap()).arg(&words);
                // SAFETY: the f16 caches hold words 16-byte words each; sink one float.
                unsafe { b.launch(LaunchConfig { grid_dim: (82 * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            };
            let bytes = (2 * n * 4 * 128 * 2) as f64;
            let tr = time(20, &run_read);
            println!("decode_attn_bench n {n}: {runs} runs, grid (4, {runs}) x 256 = {} blocks; part {:.1} MB; plain read {:.3} ms ({:.0} GB/s)",
                     4 * runs, (32 * runs * 130 * 4) as f64 / 1e6, tr * 1e3, bytes / tr / 1e9);
            // BS-09's ceiling from the card itself (INV-1): the same K and V copied device to device,
            // which reads every byte once and writes it once.
            let scratch = std::cell::RefCell::new((stream.alloc_zeros::<u16>(n * 4 * 128).unwrap(), stream.alloc_zeros::<u16>(n * 4 * 128).unwrap()));
            let run_copy = || {
                let mut s = scratch.borrow_mut();
                let (sk, sv) = &mut *s;
                stream.memcpy_dtod(d.k16.as_ref().unwrap(), sk).unwrap();
                stream.memcpy_dtod(d.v16.as_ref().unwrap(), sv).unwrap();
            };
            let tcopy = time(20, &run_copy);
            println!("decode_attn_bench n {n}: device copy {:.3} ms, {:.0} GB/s read ({:.0} GB/s read and written) · 48 layers' read alone {:.2} ms · plain read 48 layers {:.2} ms",
                     tcopy * 1e3, bytes / tcopy / 1e9, 2.0 * bytes / tcopy / 1e9, tcopy * 48e3 / 2.0, tr * 48e3);
            // main, this, main, this: a slot that is slower whichever kernel fills it is the bench's.
            for (who, p, c) in [("main", &pm, &cm), ("this", &pn, &cn), ("main", &pm, &cm), ("this", &pn, &cn)] {
                let dc = if who == "main" { decode_combine_main } else { decode_combine };
                let tp = time(20, &|| decode_partial(&stream, p, &d, &part));
                let tc = time(20, &|| dc(&stream, c, &d, &part, &att));
                let both = time(20, &|| { decode_partial(&stream, p, &d, &part); dc(&stream, c, &d, &part, &att); });
                println!("decode_attn_bench n {n} {who}: partial {:.3} ms ({:.0} GB/s) · combine {:.3} ms · both {:.3} ms · 48 layers {:.1} ms",
                         tp * 1e3, bytes / tp / 1e9, tc * 1e3, both * 1e3, both * 48e3);
            }
        }
    }

    /// BS-09's bar: STRICT's decode partial (attn_partial_h) at 121,716 cached positions of the 30B
    /// at least 1.30x as fast as main's copy, the two timed alternating (a first discarded pair, then
    /// main, this, main, this) and compared slot for slot: 41 ms a token over 48 layers, from 53. Its
    /// bits are a_faster_decode_attention_keeps_every_bit_of_mains'.  just remote quiet gpu-test decode_partial_bar
    #[test]
    #[ignore]
    fn decode_partial_bar() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}\n{ATTN_DECODE_MAIN}", super::KERNELS)).unwrap()).unwrap();
        let f = |s: &str| m.load_function(s).unwrap();
        let (pm, pn) = (f("attn_partial_main_h"), f("attn_partial_h"));
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let n = 121_716usize;
        let (q, kc, vc) = flash_inputs(7, 32, 4, n - 1, 1);
        let d = decode_in(&stream, &q, &kc, &vc, n, true);
        let part = stream.alloc_zeros::<f32>(32 * super::att_runs(n) * 130).unwrap();
        let main = || decode_partial(&stream, &pm, &d, &part);
        let this = || decode_partial(&stream, &pn, &d, &part);
        let (_, _) = (time(20, &main), time(20, &this));
        let (m1, t1, m2, t2) = (time(20, &main), time(20, &this), time(20, &main), time(20, &this));
        let r = (m1 + m2) / (t1 + t2);
        let bytes = (2 * n * 4 * 128 * 2) as f64;
        println!("decode_partial_bar n {n}: main {:.3} / {:.3} ms · this {:.3} / {:.3} ms ({:.0} GB/s) · {r:.2}x · 48 layers {:.1} -> {:.1} ms",
                 m1 * 1e3, m2 * 1e3, t1 * 1e3, t2 * 1e3, bytes * 2.0 / (t1 + t2) / 1e9, (m1 + m2) * 24e3, (t1 + t2) * 24e3);
        assert!(r >= 1.30, "at 121,716 attn_partial_h is {r:.2}x main's, under BS-09's 1.30x");
    }

    /// BS-12's first step (INV-25): what a STRICT verify of k rows costs in attention on one layer of
    /// the 30B at 121,716 positions, against one decode step. A verify attends in attn_rows_h, one
    /// block per (KV head, run of 64, group of ROWS_QN = 16 query vectors); the 30B's 8 heads a KV
    /// head make a group 2 rows, so the cache is read ceil(k / 2) times. Prints ms and the bytes
    /// each launch would read at once a group. Falsifier: k = 4 over 1.6x the decode step.
    /// just remote quiet gpu-test verify_attn_bench
    #[test]
    #[ignore]
    fn verify_attn_bench() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let f = |s: &str| module.load_function(s).unwrap();
        let (partial, rows, combine) = (f("attn_partial_h"), f("attn_rows_h"), f("attn_combine"));
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let (nh, nkv, hd, n) = (32usize, 4usize, 128usize, 121_716usize);
        let kv_bytes = (2 * n * nkv * hd * 2) as f64;
        // One decode step at position n - 1, as STRICT decodes.
        let (q, kc, vc) = flash_inputs(7, nh, nkv, n - 1, 1);
        let d = decode_in(&stream, &q, &kc, &vc, n, true);
        let dpart = stream.alloc_zeros::<f32>(nh * super::att_runs(n) * 130).unwrap();
        let datt = stream.alloc_zeros::<f32>(nh * hd).unwrap();
        let step = time(10, &|| { decode_partial(&stream, &partial, &d, &dpart); decode_combine(&stream, &combine, &d, &dpart, &datt); });
        println!("verify_attn_bench n {n}: decode step {:.3} ms ({:.0} GB/s of the {:.0} MB cache)", step * 1e3, kv_bytes / step / 1e9, kv_bytes / 1e6);
        drop(d);
        for k in [1usize, 2, 4, 8] {
            // A verify of k rows ending at position n - 1: rows at p0 .. p0 + k, p0 = n - k.
            let p0 = n - k;
            let (q, kc, vc) = flash_inputs(7, nh, nkv, p0, k);
            let bits = |c: &[f32]| -> Vec<u16> { c.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect() };
            let qs = stream.clone_htod(&q).unwrap();
            let k16 = stream.clone_htod(&bits(&kc)).unwrap();
            let v16 = stream.clone_htod(&bits(&vc)).unwrap();
            drop((kc, vc));
            let pos = stream.clone_htod(&[p0 as i32]).unwrap();
            let runs = super::att_runs(n);
            let part = stream.alloc_zeros::<f32>(k * nh * runs * 130).unwrap();
            let att = stream.alloc_zeros::<f32>(k * nh * hd).unwrap();
            let (nhi, nkvi, hdi, runsi, scale) = (nh as i32, nkv as i32, hd as i32, runs as i32, 1.0f32 / (hd as f32).sqrt());
            let (z0, nb, r, pz) = (0i32, k as i32, super::ATT_RUN_LONG as i32, 0i32);
            let groups = (k * nh / nkv).div_ceil(super::ROWS_QN) as u32;
            let ys = n.div_ceil(super::ATT_RUN_LONG) as u32;
            let go = || {
                let mut l = stream.launch_builder(&rows);
                l.arg(&part).arg(&qs).arg(&k16).arg(&v16).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&pos).arg(&scale).arg(&runsi);
                l.arg(&z0).arg(&nb).arg(&r).arg(&pz);
                // SAFETY: the caches hold n positions; part k*nh*runs runs of hd + 2 and ys <= runs;
                // q k*nh*hd floats; hd == 128.
                unsafe { l.launch(LaunchConfig { grid_dim: (nkv as u32, ys, groups), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                let mut l = stream.launch_builder(&combine);
                l.arg(&att).arg(&part).arg(&hdi).arg(&runsi).arg(&pos).arg(&0i32);
                // SAFETY: part holds k*nh*runs runs, each up to its row's position written; att k*nh*hd.
                unsafe { l.launch(super::combine_cfg(nh, k, hd)) }.unwrap();
            };
            let t = time(10, &go);
            println!("verify_attn_bench n {n} k {k}: {:.3} ms = {:.2}x the decode step, {:.3} ms a row; {groups} groups, the cache read {groups} times",
                     t * 1e3, t / step, t * 1e3 / k as f64);
        }
    }

    use super::stream_splits;

    /// The modules O-40's tensor-core decode attention is timed and checked in: the kernels (STRICT's
    /// intrinsics) and the mma kernels (compute_80), and the prompt's attn_mma_h out of the latter.
    struct DecodeMods {
        main: std::sync::Arc<cudarc::driver::CudaModule>,
        mma: std::sync::Arc<cudarc::driver::CudaModule>,
    }

    impl DecodeMods {
        fn new(ctx: &std::sync::Arc<cudarc::driver::CudaContext>) -> Self {
            let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
            DecodeMods {
                main: ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap(),
                mma: ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap(),
            }
        }
    }

    /// One decode step of O-40's f32-faithful tensor-core attention (Q and P as two f16 halves, as
    /// attn_mma_hh takes them) over `p` splits, into `att`, then attn_stream_combine.
    fn decode_dh(stream: &std::sync::Arc<cudarc::driver::CudaStream>, m: &DecodeMods, d: &DecodeIn, part: &cudarc::driver::CudaSlice<f32>,
                 att: &cudarc::driver::CudaSlice<f32>, p: usize) {
        let (f, c) = (m.mma.load_function("attn_stream_dh_h").unwrap(), m.main.load_function("attn_stream_combine").unwrap());
        decode_stream(stream, &f, &c, d, part, att, p);
    }

    /// O-40 (b): the decode attention STRICT could take on the tensor cores (decode_dh) errs against an
    /// f64 attention over the same f16 K and V no more than DH_DECODE_MARGIN times what STRICT's own f32
    /// attn_partial_h + attn_combine errs on the same row, as a share of each output's sum of |p v|:
    /// f32-class attention, since lemur's attn_flash_h and a plain f32 loop err 2.4 to 11.9 times
    /// attn_partial_h. Plain f16 Q and P err about 1,000 times. From one
    /// position through tile and split edges to 16k, three inputs a length, with 82 SMs' splits.
    #[test]
    fn dh_tensor_core_decode_errs_no_more_than_strict_f32_decode_against_f64() {
        const DH_DECODE_MARGIN: f64 = 2.0;
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("SKIPPED — the card has no mma over f16 to f32 here");
        }
        let m = DecodeMods::new(&ctx);
        let (pm, cm) = (m.main.load_function("attn_partial_h").unwrap(), m.main.load_function("attn_combine").unwrap());
        let stream = ctx.new_stream().unwrap();
        let (nh, nkv, hd) = (32usize, 4usize, 128usize);
        let mut checked = 0;
        for (n, seed) in [1usize, 63, 64, 65, 300, 4_097, 16_384].into_iter().flat_map(|n| (0..3u64).map(move |k| (n, k))) {
            let (q, kc, vc) = flash_inputs(0x0400_0000_0000_0002 + n as u64 + (seed << 40), nh, nkv, n - 1, 1);
            let d = decode_in(&stream, &q, &kc, &vc, n, true);
            let p = stream_splits(82, n);
            let part = stream.alloc_zeros::<f32>(nh * super::att_runs(n) * 130).unwrap();
            let att = stream.alloc_zeros::<f32>(nh * hd).unwrap();
            decode_dh(&stream, &m, &d, &part, &att, p);
            let got = stream.clone_dtoh(&att).unwrap();
            decode_partial(&stream, &pm, &d, &part);
            decode_combine(&stream, &cm, &d, &part, &att);
            let f32s = stream.clone_dtoh(&att).unwrap();
            let (g, kvd, sc) = (nh / nkv, nkv * hd, 1.0 / (hd as f64).sqrt());
            let kh: Vec<f64> = kc.iter().map(|&v| half::f16::from_f32(v).to_f64()).collect();
            let vh: Vec<f64> = vc.iter().map(|&v| half::f16::from_f32(v).to_f64()).collect();
            let (mut worst_dh, mut worst_f32, mut at) = (0f64, 0f64, (0, 0));
            for h in 0..nh {
                let kvh = h / g;
                let qv = &q[h * hd..][..hd];
                let s: Vec<f64> = (0..n).map(|t| (0..hd).map(|x| qv[x] as f64 * kh[t * kvd + kvh * hd + x]).sum::<f64>() * sc).collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let pw: Vec<f64> = s.iter().map(|&x| (x - mx).exp()).collect();
                let l: f64 = pw.iter().sum();
                for x in 0..hd {
                    let (mut o, mut mag) = (0f64, 0f64);
                    for t in 0..n {
                        let v = vh[t * kvd + kvh * hd + x];
                        o += pw[t] * v;
                        mag += (pw[t] * v).abs();
                    }
                    if mag == 0.0 {
                        continue;
                    }
                    let (o, mag) = (o / l, mag / l);
                    let i = h * hd + x;
                    worst_f32 = worst_f32.max((f32s[i] as f64 - o).abs() / mag);
                    let e = (got[i] as f64 - o).abs() / mag;
                    if e.is_nan() || e > worst_dh {
                        worst_dh = e;
                        at = (h, x);
                    }
                }
            }
            println!("dh decode n {n} seed {seed} ({p} splits): worst error as a share of sum |p v|: dh {worst_dh:.3e}, f32 attn_partial_h {worst_f32:.3e} ({:.2}x)",
                     worst_dh / worst_f32);
            assert!(got.iter().all(|x| x.is_finite()), "n {n} seed {seed}: dh decode output not finite");
            // One position is exact for both (its output is that position's V), so 0 against 0 passes.
            assert!(worst_dh <= DH_DECODE_MARGIN * worst_f32,
                    "n {n} seed {seed}: dh decode errs {worst_dh:.3e} (head {} dim {}), past {DH_DECODE_MARGIN} x attn_partial_h's {worst_f32:.3e}", at.0, at.1);
            checked += 1;
        }
        assert_eq!(checked, 21, "lengths and inputs checked");
    }

    /// O-40 (b)'s bar: decode_dh at least 1.5x as fast as STRICT's attn_partial_h + attn_combine at
    /// 121,716 cached positions, timed alternating (a first discarded pair, then main, this, main, this),
    /// slot for slot. Prints the short caches (300, 1,064) and 65,502 too, for MMA_DECODE_FROM.
    /// just remote quiet gpu-test decode_dh_bar
    #[test]
    #[ignore]
    fn decode_dh_bar() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let m = DecodeMods::new(&ctx);
        let (pm, cm) = (m.main.load_function("attn_partial_h").unwrap(), m.main.load_function("attn_combine").unwrap());
        let sms = super::sm_count().unwrap_or(82);
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let mut ratio = 0.0;
        for n in [300usize, 1_064, 65_502, 121_716] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, n - 1, 1);
            let d = decode_in(&stream, &q, &kc, &vc, n, true);
            let p = stream_splits(sms, n);
            let part = stream.alloc_zeros::<f32>(32 * super::att_runs(n) * 130).unwrap();
            let att = stream.alloc_zeros::<f32>(32 * 128).unwrap();
            let main = || { decode_partial(&stream, &pm, &d, &part); decode_combine(&stream, &cm, &d, &part, &att); };
            let dh = || decode_dh(&stream, &m, &d, &part, &att, p);
            let reps = if n < 10_000 { 200 } else { 20 };
            let (_, _) = (time(reps, &main), time(reps, &dh));
            let (m1, d1, m2, d2) = (time(reps, &main), time(reps, &dh), time(reps, &main), time(reps, &dh));
            let r = (m1 + m2) / (d1 + d2);
            println!("decode_dh_bar n {n}: {p} splits · main {:.1} / {:.1} µs · dh {:.1} / {:.1} µs ({:.0} GB/s) · {r:.2}x · 48 layers {:.2} -> {:.2} ms",
                     m1 * 1e6, m2 * 1e6, d1 * 1e6, d2 * 1e6, (2 * n * 4 * 128 * 2) as f64 * 2.0 / (d1 + d2) / 1e9, (m1 + m2) * 24e3, (d1 + d2) * 24e3);
            ratio = r;
        }
        assert!(ratio >= 1.5, "at 121,716 the f32-faithful tensor-core decode attention is {ratio:.2}x STRICT's, under O-40's 1.5x");
    }

    /// attn_stream_h then attn_stream_combine over one decode step, into `att`.
    fn decode_stream(stream: &std::sync::Arc<cudarc::driver::CudaStream>, f: &cudarc::driver::CudaFunction, c: &cudarc::driver::CudaFunction,
                     d: &DecodeIn, part: &cudarc::driver::CudaSlice<f32>, att: &cudarc::driver::CudaSlice<f32>, p: usize) {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let (nh, nkv, pi, scale) = (32i32, 4i32, p as i32, 1.0f32 / 128f32.sqrt());
        let mut b = stream.launch_builder(f);
        b.arg(part).arg(&d.q).arg(d.k16.as_ref().unwrap()).arg(d.v16.as_ref().unwrap()).arg(&nh).arg(&nkv).arg(&d.pos).arg(&scale).arg(&pi);
        // SAFETY: the f16 caches hold n*nkv*128 halves, position n - 1; part holds nh*p splits of 130.
        unsafe { b.launch(LaunchConfig { grid_dim: (nkv as u32, p as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut b = stream.launch_builder(c);
        b.arg(att).arg(part).arg(&pi).arg(&0i32);
        // SAFETY: part holds nh*p splits, every one written above; att nh*128 floats.
        unsafe { b.launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
    }

    /// The warp decode attention (G25) against STRICT's (main's attn_partial and attn_combine), each
    /// under its own arithmetic (STRICT's and warp's intrinsics): every output within 2e-5 of the
    /// largest, from 1 position (one split holds it all, the rest are empty) through a split's edge
    /// to 121.7k, with 82 SMs' 164 splits.
    #[test]
    fn the_warp_decode_attention_stays_within_its_bound_of_strict() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut checked = 0;
        for prefix in ["", super::FAST_MATH] {
            let m = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{prefix}{}\n{ATTN_DECODE_MAIN}", super::KERNELS)).unwrap()).unwrap();
            let f = |s: &str| m.load_function(s).unwrap();
            let (pm, cm, sf, sc) = (f("attn_partial_main_h"), f("attn_combine_main"), f("attn_stream_h"), f("attn_stream_combine"));
            for n in [1usize, 31, 33, 1000, 4096, 5249, 16_384, 121_716] {
                let (q, kc, vc) = flash_inputs(23 + n as u64, 32, 4, n - 1, 1);
                let d = decode_in(&stream, &q, &kc, &vc, n, true);
                let runs = super::att_runs(n);
                let p = stream_splits(82, n);
                let part = stream.alloc_zeros::<f32>(32 * runs * 130).unwrap();
                let (want, got) = (stream.alloc_zeros::<f32>(32 * 128).unwrap(), stream.alloc_zeros::<f32>(32 * 128).unwrap());
                decode_partial(&stream, &pm, &d, &part);
                decode_combine_main(&stream, &cm, &d, &part, &want);
                decode_stream(&stream, &sf, &sc, &d, &part, &got, p);
                let (want, got) = (stream.clone_dtoh(&want).unwrap(), stream.clone_dtoh(&got).unwrap());
                let big = want.iter().fold(0f32, |a, x| a.max(x.abs()));
                let worst = want.iter().zip(&got).fold(0f32, |a, (w, g)| a.max((w - g).abs()));
                let what = format!("{} n {n} ({p} splits)", if prefix.is_empty() { "STRICT" } else { "warp" });
                assert!(got.iter().all(|x| x.is_finite()), "{what}: not finite");
                println!("stream bound {what}: worst {worst:.3e} of largest {big:.3e} ({:.2e})", worst / big);
                assert!(worst <= 2e-5 * big, "{what}: worst {worst:e} past 2e-5 of the largest {big:e}");
                checked += 1;
            }
        }
        assert_eq!(checked, 16, "cases checked");
    }

    /// G25's bar: the warp decode attention (attn_stream_h + attn_stream_combine) at least 1.5x as fast
    /// as main's attn_partial_h + attn_combine at 121.7k cached positions, both under warp's
    /// arithmetic, timed alternating (a first discarded pair, then main, stream, main, stream) and
    /// compared slot for slot.  just remote quiet gpu-test decode_stream_bench
    #[test]
    #[ignore]
    fn decode_stream_bench() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let m = ctx.load_module(cudarc::nvrtc::compile_ptx(format!("{}{}\n{ATTN_DECODE_MAIN}", super::FAST_MATH, super::KERNELS)).unwrap()).unwrap();
        let f = |s: &str| m.load_function(s).unwrap();
        let (pm, cm, sf, sc) = (f("attn_partial_main_h"), f("attn_combine_main"), f("attn_stream_h"), f("attn_stream_combine"));
        println!("decode_stream_bench attn_stream_h: {} registers, {} B spilled, {} B static shared, {} blocks of 128 an SM",
                 sf.num_regs().unwrap(), sf.local_size_bytes().unwrap(), sf.shared_size_bytes().unwrap(),
                 sf.occupancy_max_active_blocks_per_multiprocessor(128, 0, None).unwrap());
        let sms = super::sm_count().unwrap_or(82);
        let stream = ctx.new_stream().unwrap();
        let time = |reps: usize, f: &dyn Fn()| -> f64 {
            f();
            stream.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            stream.synchronize().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let mut ratio = 0.0;
        for n in [65_502usize, 121_716] {
            let (q, kc, vc) = flash_inputs(7, 32, 4, n - 1, 1);
            let d = decode_in(&stream, &q, &kc, &vc, n, true);
            let runs = super::att_runs(n);
            let p = stream_splits(sms, n);
            let part = stream.alloc_zeros::<f32>(32 * runs * 130).unwrap();
            let att = stream.alloc_zeros::<f32>(32 * 128).unwrap();
            let main = || { decode_partial(&stream, &pm, &d, &part); decode_combine_main(&stream, &cm, &d, &part, &att); };
            let warp = || decode_stream(&stream, &sf, &sc, &d, &part, &att, p);
            let (_, _) = (time(20, &main), time(20, &warp));
            let (m1, w1, m2, w2) = (time(20, &main), time(20, &warp), time(20, &main), time(20, &warp));
            let r = (m1 + m2) / (w1 + w2);
            println!("decode_stream_bench n {n}: {p} splits · main both {:.3} / {:.3} ms · stream both {:.3} / {:.3} ms ({:.0} GB/s) · {r:.2}x · 48 layers {:.1} -> {:.1} ms",
                     m1 * 1e3, m2 * 1e3, w1 * 1e3, w2 * 1e3, (2 * n * 4 * 128 * 2) as f64 / w2 / 1e9, (m1 + m2) * 24e3, (w1 + w2) * 24e3);
            ratio = r;
        }
        assert!(ratio >= 1.5, "at 121.7k the stream attention is {ratio:.2}x main's, under G25's 1.5x");
    }

    /// G23's kill bar starts here: how many integer ops a second each mma shape gives on this card,
    /// with nothing but the mma in the loop. Q4_0's scale a 32 columns can feed s4 m16n8k32 (one
    /// block an instruction) but not s4 m16n8k64 (two blocks, two scales); int4 gains on int8 only
    /// where the shape it can use outruns s8 m16n8k32.  just remote quiet gpu-test mma_shape_bench
    #[test]
    #[ignore]
    fn mma_shape_bench() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_alone();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        const SRC: &str = r#"
#define LOOP(BODY) for (int i = 0; i < n; i++) { BODY }
extern "C" __global__ void s8k32(int* out, int n, int seed) {
    unsigned a0 = seed, a1 = seed * 3, a2 = seed * 5, a3 = seed * 7, b0 = seed * 11, b1 = seed * 13;
    int c[4][4] = {};
    LOOP(
        #pragma unroll
        for (int j = 0; j < 4; j++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    )
    int t = 0;
    for (int j = 0; j < 4; j++) t += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}
extern "C" __global__ void s4k32(int* out, int n, int seed) {
    unsigned a0 = seed, a1 = seed * 3, b0 = seed * 11;
    int c[4][4] = {};
    LOOP(
        #pragma unroll
        for (int j = 0; j < 4; j++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3]) : "r"(a0), "r"(a1), "r"(b0));
    )
    int t = 0;
    for (int j = 0; j < 4; j++) t += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}
extern "C" __global__ void s4k64(int* out, int n, int seed) {
    unsigned a0 = seed, a1 = seed * 3, a2 = seed * 5, a3 = seed * 7, b0 = seed * 11, b1 = seed * 13;
    int c[4][4] = {};
    LOOP(
        #pragma unroll
        for (int j = 0; j < 4; j++)
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c[j][0]), "+r"(c[j][1]), "+r"(c[j][2]), "+r"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    )
    int t = 0;
    for (int j = 0; j < 4; j++) t += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}
"#;
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(SRC, opts).unwrap()).unwrap();
        let stream = ctx.default_stream();
        let sms = super::sm_count().unwrap_or(1) as u32;
        let (blocks, threads, n) = (sms * 8, 256u32, 4096i32);
        let mut out = stream.alloc_zeros::<i32>((blocks * threads) as usize).unwrap();
        let mut rates = Vec::new();
        // ops an instruction: 2 m n k.
        for (name, ops) in [("s8k32", 2 * 16 * 8 * 32), ("s4k32", 2 * 16 * 8 * 32), ("s4k64", 2 * 16 * 8 * 64)] {
            let f = module.load_function(name).unwrap();
            let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            let run = |out: &mut cudarc::driver::CudaSlice<i32>| {
                let seed = 0x1234_5677i32;
                let mut l = stream.launch_builder(&f);
                l.arg(out).arg(&n).arg(&seed);
                // SAFETY: out holds a value for every thread launched.
                unsafe { l.launch(cfg) }.unwrap();
            };
            run(&mut out);
            stream.synchronize().unwrap();
            let reps = 5;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                run(&mut out);
            }
            stream.synchronize().unwrap();
            let secs = t.elapsed().as_secs_f64() / reps as f64;
            let instr = (blocks * threads / 32) as f64 * n as f64 * 4.0;
            let tops = instr * ops as f64 / secs / 1e12;
            println!("mma_shape_bench {name}: {:.3} ms, {tops:.1} TOPS ({sms} SMs)", secs * 1e3);
            rates.push(tops);
        }
        println!("mma_shape_bench s4k32 / s8k32 {:.2}x · s4k64 / s8k32 {:.2}x", rates[1] / rates[0], rates[2] / rates[0]);
    }

    #[test]
    fn a_warp_prompt_attends_in_int8_only_where_int8_was_measured_to_win() {
        // A prompt of `prompt` tokens attends in int8 from the length the table names.
        let int8 = |sms: Option<usize>, h: usize, kv: usize, level: u8, prompt: usize| super::int8_prompt_from(sms, h, kv, level).is_some_and(|from| prompt >= from);
        // The 0.6B (16 query heads on 8) on a 3060 (28 multiprocessors): level 3 from ~3k tokens.
        assert!(int8(Some(28), 16, 8, 3, 3072), "the 3060, level 3, ~3k tokens");
        assert!(int8(Some(28), 16, 8, 3, 16_000), "the 3060, level 3, a long prompt");
        assert!(!int8(Some(28), 16, 8, 3, 2489), "the 3060, level 3, ~2.5k tokens: a tie, f16");
        assert!(!int8(Some(28), 16, 8, 3, 64), "the 3060, level 3, a short prompt");
        for level in [6u8, 9, 10] {
            assert!(!int8(Some(28), 16, 8, level, 4096), "the 3060, level {level}: never wins");
        }
        // The 3090 (82): level 3 from ~4k tokens; at ~3.6k it ties level 1, so f16.
        assert!(int8(Some(82), 16, 8, 3, 4096), "the 3090, level 3, ~4k tokens");
        assert!(int8(Some(82), 16, 8, 3, 5050), "the 3090, level 3, ~5k tokens");
        assert!(!int8(Some(82), 16, 8, 3, 3645), "the 3090, level 3, ~3.6k tokens: a tie, f16");
        for level in [6u8, 9, 10] {
            assert!(!int8(Some(82), 16, 8, level, 5050), "the 3090, level {level}: never wins");
        }
        // Unmeasured: another model's heads, another card, a card whose multiprocessors are unread.
        assert!(!int8(Some(28), 32, 4, 3, 4096), "the 3060, the 30B's heads");
        assert!(!int8(Some(46), 16, 8, 3, 4096), "a card of 46");
        assert!(!int8(None, 16, 8, 3, 4096), "a card whose multiprocessors cannot be read");
    }

    #[test]
    fn a_second_launch_loads_every_kernel_from_the_cache_and_compiles_nothing() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let dir = std::env::temp_dir().join(format!("lemur-kernels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for fast in [false, true] {
            let (_, first) = super::load_kernels_in(&ctx, fast, Some(&dir)).unwrap();
            assert!(first.cached == 0 && first.compiled > 0, "fast {fast}: an empty cache gave {first:?}");
            let (_, second) = super::load_kernels_in(&ctx, fast, Some(&dir)).unwrap();
            assert_eq!((second.compiled, second.cached), (0, first.compiled), "fast {fast}: the second launch compiled: {second:?}");
            assert!(second.notes.is_empty(), "fast {fast}: {second:?}");
        }
        let (_, none) = super::load_kernels_in(&ctx, false, None).unwrap();
        assert_eq!(none.cached, 0, "no cache asked for, yet {none:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_30b_prompt_chunk_fills_whole_waves_of_attention_blocks_on_the_card() {
        // 1024 rows of the 30B launch 4 x 128 = 512 attn_flash blocks: 3.12 waves of a 3090's 164,
        // its last wave 12% full. 1312 rows launch 656, four whole waves; a 3060's 56 take 1120.
        assert_eq!(super::whole_wave_chunk(1024, Some(82), 32, 4), 1312, "a 3090");
        assert_eq!(super::whole_wave_chunk(1024, Some(28), 32, 4), 1120, "a 3060");
        // A card whose waves 1024 rows already fill keeps 1024: 512 blocks are 4 waves of 128.
        assert_eq!(super::whole_wave_chunk(1024, Some(64), 32, 4), 1024, "a 64-SM card");
        // No card to ask: the floor as it was.
        assert_eq!(super::whole_wave_chunk(1024, None, 32, 4), 1024, "no card");
    }

    #[test]
    fn a_30b_prompt_of_two_chunks_or_fewer_keeps_chunks_of_1024() {
        // On a 3090, 1 768 tokens read ~3% slower as 1312+456 than as 1024+744, and 2 672 no slower
        // as 1312+1312+48 (2026-12-10): whole waves only past two chunks of the floor.
        assert_eq!(super::moe_prompt_chunk(1024, 1768, Some(82), 32, 4), 1024, "1 768 tokens");
        assert_eq!(super::moe_prompt_chunk(1024, 2048, Some(82), 32, 4), 1024, "exactly two chunks");
        assert_eq!(super::moe_prompt_chunk(1024, 2049, Some(82), 32, 4), 1312, "past two chunks");
        assert_eq!(super::moe_prompt_chunk(1024, 65_486, Some(82), 32, 4), 1312, "65k");
    }

    #[test]
    fn a_30b_cache_of_32k_holds_8_mib_of_decode_attention_partials() {
        // 32 query heads, 32 768 / 64 = 512 runs each, 128 values + max + sum a run.
        let c = Config { n_layer: 48, d_model: 2048, d_ff: 768, n_head: 32, n_kv: 4, head_dim: 128,
                         rope_theta: 1e6, eps: 1e-6, vocab: 151_936, ctx_max: 40_960, yarn: None };
        assert_eq!(decode_part_floats(&c, 32_768), 32 * 512 * 130);
        // Below ATT_SHORT the runs are 16 long: 1 000 positions take 63 of them.
        assert_eq!(decode_part_floats(&c, 1_000), 32 * 63 * 130);
    }

    #[test]
    fn a_prefetch_copies_what_the_next_layer_would_copy_and_nothing_else() {
        // Four experts, two chosen a row, over 64 rows: expert 0 by every row, so it is copied;
        // expert 1 by one row, so the CPU rule runs it; 2 is resident; 3 nobody chooses.
        let (ne, rows) = (4, 64);
        let mut s = Vec::with_capacity(ne * rows);
        for r in 0..rows {
            s.extend_from_slice(&[9.0, if r == 0 { 8.0 } else { 0.0 }, if r == 0 { 0.0 } else { 8.0 }, -9.0]);
        }
        let held = |ex: usize| ex == 2;
        assert_eq!(super::prefetch_set(&mut s.clone(), ne, 2, held, Some(rows), super::cpu_us), vec![0]);
        // Out of the prompt's rule (decode), every guessed expert the card lacks is copied.
        assert_eq!(super::prefetch_set(&mut s, ne, 2, held, None, super::cpu_us), vec![0, 1]);
    }

    #[test]
    fn the_4_bit_experts_stay_within_the_vram_the_run_asked_for_whichever_is_set_first() {
        const GIB: u64 = 1 << 30;
        let q4 = 15 * GIB + GIB / 5;
        // (asked, 4-bit total) -> the budget the card fills to. 0 asked: no limit, the 4-bit gear
        // holds every expert (the 30B's 15.2 GiB on one 24 GB card).
        for (asked, want) in [(6 * GIB, 6 * GIB), (21 * GIB, q4), (0, q4)] {
            let mut first = ExpertCache::default();
            first.ask(asked);
            first.take_q4_total(q4);
            let mut later = ExpertCache::default();
            later.take_q4_total(q4);
            later.ask(asked);
            for (c, order) in [(&first, "asked, then the 4-bit gear"), (&later, "the 4-bit gear, then asked")] {
                assert_eq!(c.budget, want, "{order}: asked {asked}, 4-bit experts {q4}");
                assert_eq!(c.stats.asked_bytes, want, "{order}: the stats name another budget");
            }
        }
    }

    #[test]
    fn a_budget_cut_by_a_full_card_reopens_to_what_was_asked_or_to_what_now_fits() {
        // 100 bytes of 4-bit experts, none asked: the card ran out at 60 held.
        let full = || ExpertCache { q4_total: 100, held: 60, budget: 60, ..Default::default() };
        let mut c = full();
        assert_eq!(c.unheld_q4(), Some(40));
        c.reopen(None);
        assert_eq!(c.budget, 100);
        let mut c = full();
        c.reopen(Some(10));
        assert_eq!(c.budget, 70, "ten more bytes fit");
        let mut c = ExpertCache { asked: 80, ..full() };
        assert_eq!(c.unheld_q4(), Some(20));
        c.reopen(Some(1000));
        assert_eq!(c.budget, 80, "never past what the run asked");
        assert_eq!(ExpertCache { held: 60, budget: 60, ..Default::default() }.unheld_q4(), None, "no 4-bit gear");
    }

    #[test]
    fn a_long_run_whose_experts_are_copied_is_told_what_pinning_them_would_lock_and_buy() {
        let (gib, long, chat) = (1u64 << 30, 122_880, 33_792);
        let all = 29 * gib + gib / 2;
        let hint = super::pin_hint(false, long, 20 * gib, all, Some(116 * gib));
        let line = hint.expect("a long run copying experts, with the RAM to pin them, was told nothing");
        assert!(line.contains("--pin-experts") && line.contains("~30 GiB") && line.contains("1.4%"), "{line}");
        assert!(super::pin_hint(false, 65_536, 20 * gib, all, Some(116 * gib)).is_some(), "the long-row band starts at 65,536");
        assert_eq!(super::pin_hint(false, chat, 20 * gib, all, Some(116 * gib)), None, "a chat-length fit: no gain measured there, no hint");
        assert_eq!(super::pin_hint(false, long, all, all, Some(116 * gib)), None, "every expert on the card: no copies, no hint");
        assert_eq!(super::pin_hint(false, long, 0, all, Some(116 * gib)), None, "no expert cache: no hint");
        assert_eq!(super::pin_hint(false, long, 20 * gib, all, Some(all + 4 * gib)), None, "RAM short of the headroom: no hint");
        assert_eq!(super::pin_hint(false, long, 20 * gib, all, None), None, "RAM unknown: no hint");
        assert_eq!(super::pin_hint(true, long, 20 * gib, all, Some(116 * gib)), None, "already asked for: no hint");
    }

    #[test]
    fn a_cache_packed_for_decode_lends_its_freed_bytes_to_the_experts_and_takes_them_back() {
        // BS-14: asked 100, the cache lends 50 while decode reads it packed; three experts land on
        // the loan. Before the next prompt maps the f16 back, the newest go until 100 is held again.
        let mut c = ExpertCache { asked: 100, held: 90, ..Default::default() };
        c.limit();
        c.lend(50);
        assert_eq!((c.budget, c.stats.asked_bytes), (150, 150), "the loan raises the budget");
        c.on_loan = vec![((0, 1), 20), ((1, 2), 25), ((2, 3), 15)];
        c.held = 150;
        assert_eq!(c.reclaim_plan(), vec![(2, 3), (1, 2), (0, 1)], "from the newest until 100 is held");
        c.held = 120;
        c.on_loan.truncate(2);
        assert_eq!(c.reclaim_plan(), vec![(1, 2)], "one is enough");
        c.unlend();
        assert_eq!((c.budget, c.lent, c.on_loan.len()), (100, 0, 0), "the budget is what was asked again");
        let mut c = ExpertCache { q4_total: 120, ..Default::default() };
        c.limit();
        c.lend(50);
        assert_eq!(c.budget, 120, "never past every 4-bit expert");
    }

    #[test]
    fn the_budget_borrows_the_kv_not_yet_mapped_and_gives_it_back_coldest_first_as_the_kv_grows() {
        // A budget fitted beside the whole reachable context: 100. 60 of that context's KV is not
        // mapped yet, so the experts may hold 160; as 40 of it maps, the budget falls to 120 and the
        // coldest residents go until what is held fits. With every segment mapped it is 100 again.
        let mut c = ExpertCache { asked: 100, kv_lends: true, per_layer: 4, uses: vec![9, 1, 5, 0], ..Default::default() };
        c.limit();
        c.kv_unmapped = 60;
        c.limit();
        assert_eq!(c.budget, 100, "a prompt reads under the budget fitted: the loan opens for decode");
        c.kv_open = true;
        c.limit();
        assert_eq!(c.budget, 160, "the KV not yet mapped is lent to decode's experts");
        let residents = [((0, 0), 50), ((0, 1), 50), ((0, 2), 50)];
        let heat = |(l, x): (usize, usize)| c.heat(l * c.per_layer + x);
        use super::give_back;
        assert_eq!(give_back(residents.into_iter(), heat, 150, 120), vec![(0, 1)], "the coldest goes until 120 holds what is left");
        assert_eq!(give_back(residents.into_iter(), heat, 150, 100), vec![(0, 1)], "100 holds the two left exactly");
        assert_eq!(give_back(residents.into_iter(), heat, 150, 90), vec![(0, 1), (0, 2)], "then the next coldest");
        assert!(give_back(residents.into_iter(), heat, 150, 160).is_empty(), "nothing goes while it fits");
        let mut off = ExpertCache { asked: 100, kv_open: true, ..Default::default() };
        off.kv_unmapped = 60;
        off.limit();
        assert_eq!(off.budget, 100, "a budget the run asked for by name borrows nothing");
        let mut none = ExpertCache { kv_lends: true, kv_open: true, ..Default::default() };
        none.kv_unmapped = 60;
        none.limit();
        assert_eq!(none.budget, 0, "a run that keeps no experts on the card is lent none");
    }

    #[test]
    fn decode_copies_a_miss_into_the_budget_fitted_now_and_leaves_the_kv_loan_to_the_copier() {
        let mut c = ExpertCache { budget: 160, held: 40, kv_lends: true, kv_unmapped: 60, ..Default::default() };
        assert!(!c.only_the_loan_fits(50), "a miss with room in the 100 fitted waited for the copier");
        c.kv_open = true;
        assert!(!c.only_the_loan_fits(60), "a miss filling the fitted budget exactly waited for the copier");
        assert!(c.only_the_loan_fits(61), "a miss in the loan's room was copied on the decode thread");
        c.kv_open = false;
        assert!(!c.only_the_loan_fits(61), "a closed loan sent a miss to the copier");
    }

    #[test]
    fn a_wavefront_keeps_room_on_the_card_for_the_other_chunks_arena() {
        const M: u64 = 1 << 20;
        // A wavefront runs two chunks at once: chunk i+1 allocates its arena (204 MiB at b 1312 on the
        // 30B) while chunk i copies spare experts in. Unless the prompt's room counts both arenas and a
        // copy keeps the other chunk's arena free beside it, whichever thread reaches the card first
        // decides whether the arena fits: STRICT LONG on a 3090 at --vram-experts 15 then dies on
        // "alloc chunk: out of memory" on some runs and passes on others.
        let (arena, copy, kv, keys) = (204 * M, 5 * M, 3_000 * M, 400 * M);
        assert_eq!(super::prompt_need(kv, arena, keys, true), kv + 2 * arena + keys, "a wavefront's prompt room counts one chunk's arena, not both in flight");
        let mut c = ExpertCache { wave_arena: arena, ..Default::default() };
        let free = copy + 150 * M;
        assert!(free < c.keep_floor(copy), "a copy left {} MiB free while the other chunk's {} MiB arena is still to come", (free - copy) / M, arena / M);
        assert!(c.keep_short(free, copy) >= arena, "keep_room frees {} MiB, under the other chunk's {} MiB arena", c.keep_short(free, copy) / M, arena / M);

        // Control: outside a wavefront one chunk's arena, and the floor a copy kept before.
        assert_eq!(super::prompt_need(kv, arena, keys, false), kv + arena + keys);
        c.wave_arena = 0;
        assert!(free >= c.keep_floor(copy), "outside a wavefront 150 MiB beside a copy is room enough");
    }

    #[test]
    fn a_prompt_that_does_not_fit_beside_the_experts_cuts_their_budget_by_the_shortfall_and_keeps_the_cut_without_calling_it_running_out() {
        const M: u64 = 1 << 20;
        // 6,000 MiB held + 4,000 free, and the prompt's KV, arena and stored keys need 1,000: the
        // experts may hold 10,000 - 1,000 - ROOM_LEFT_FREE, so a 10,000 MiB budget is cut by the rest.
        let room = 10_000 * M - 1_000 * M - super::ROOM_LEFT_FREE;
        let mut c = ExpertCache { asked: 10_000 * M, budget: 10_000 * M, held: 6_000 * M, kv_lends: true, kv_open: true, ..Default::default() };
        c.room_for_prompt(4_000 * M, 1_000 * M);
        assert_eq!(c.budget, room, "a prompt short of room left the experts' budget where it was");
        assert_eq!(c.stats.prompt_room_cut, 10_000 * M - room, "the prompt's cut was not recorded as its own");
        // The cut is planned room for the prompt, not the card running out: "the card ran out of
        // room" is said only where a copy or a buffer found the card full.
        assert!(c.stats.ran_out_at.is_none(), "a cut for the prompt was reported as the card running out of room at {:?}", c.stats.ran_out_at);
        c.kv_give_back(2_000 * M);
        assert_eq!(c.budget, room, "the KV's loan raised a budget the prompt had cut");

        // The 3090 at 121,808 tokens and --vram-experts 21: the cut came before any expert was held,
        // and was reported as "the card ran out of room at 0 MiB of the 21504".
        let mut empty = ExpertCache { asked: 21_504 * M, budget: 21_504 * M, kv_lends: true, kv_open: true, ..Default::default() };
        empty.room_for_prompt(12_000 * M, 1_000 * M);
        assert!(empty.budget < 21_504 * M && empty.stats.prompt_room_cut > 0, "the empty cache's budget was not cut for the prompt");
        assert!(empty.stats.ran_out_at.is_none(), "a cut with nothing held was reported as running out of room at {:?}", empty.stats.ran_out_at);
        let cut = empty.budget;
        empty.kv_give_back(2_000 * M);
        assert_eq!(empty.budget, cut, "the KV's loan raised a budget the prompt had cut, with nothing held");

        // STRICT's case: the same card with an 8,000 MiB budget already has the prompt's room.
        let mut fits = ExpertCache { asked: 8_000 * M, budget: 8_000 * M, held: 6_000 * M, ..Default::default() };
        fits.room_for_prompt(4_000 * M, 1_000 * M);
        assert_eq!(fits.budget, 8_000 * M, "a prompt that fits cut the experts' budget");
        assert!(fits.stats.ran_out_at.is_none(), "a prompt that fits was recorded as running out of room");
    }

    #[test]
    fn a_short_prompt_leaves_the_counts_decode_swaps_on_as_they_were() {
        // A prompt no longer than the window chose expert 0 a hundred times: decode is judged as before.
        let mut c = ExpertCache { uses: vec![100, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.rebase(PROMPT_WEIGHT_TOKENS);
        c.uses[1] += 100 + COPY_PRICE - 1;
        assert!(!c.displaces(1, 0), "a short prompt's counts were discounted: {:?}", c.uses);
        c.uses[1] += 1;
        assert!(c.displaces(1, 0), "a newcomer past the margin did not displace: {:?}", c.uses);
    }

    #[test]
    fn a_long_prompt_weighs_no_more_than_a_window_of_tokens_against_decode() {
        // A prompt sixteen windows long chose expert 0 1600 times: decode meets it as 100.
        let mut c = ExpertCache { uses: vec![1600, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.rebase(16 * PROMPT_WEIGHT_TOKENS);
        c.uses[1] += 100 + COPY_PRICE - 1;
        assert!(!c.displaces(1, 0), "the long prompt's counts were thrown away, not scaled: {:?}", c.uses);
        c.uses[1] += 1;
        assert!(c.displaces(1, 0), "the long prompt's counts still hold the cache: {:?}", c.uses);
        assert_eq!(c.uses, vec![1600, 100 + COPY_PRICE, 0, 0], "the lifetime counts changed");
    }

    #[test]
    fn the_index_names_the_coldest_resident_the_scan_would_through_choices_arrivals_evictions_and_a_prompt_end() {
        // A small generator, so the walk is the same every run.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (layers, pl) = (6, 16);
        let mut c = ExpertCache { uses: vec![0; layers * pl], per_layer: pl, ..Default::default() };
        let mut held: Vec<(usize, usize)> = Vec::new();
        for step in 0..4000 {
            let k = (next(layers), next(pl));
            match next(10) {
                0..=5 => c.count(k.0, k.1),
                6 | 7 if !held.contains(&k) => {
                    c.cold_in(k);
                    held.push(k);
                }
                8 if !held.is_empty() => {
                    let out = held.swap_remove(next(held.len()));
                    c.cold_out(out);
                }
                9 if step % 500 == 9 => c.rebase(PROMPT_WEIGHT_TOKENS * 4),
                _ => c.count(k.0, k.1),
            }
            let scan = super::coldest(held.iter().copied(), |(l, x)| c.heat(l * pl + x));
            assert_eq!(c.coldest_resident(), scan, "step {step}: the index and the scan disagree on the coldest of {} residents", held.len());
        }
        assert!(held.len() > 10, "the walk never held enough residents to tell them apart");
    }

    #[test]
    fn a_resident_decode_never_chooses_loses_its_place_to_a_decode_hot_newcomer_within_twenty_tokens() {
        // The prompt chose expert 0 often: a quarter of its 80 choices survive the prompt's weighting,
        // heat 20. Decode never chooses it, and chooses expert 1 once a token.
        let mut c = ExpertCache { uses: vec![80, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.rebase(PROMPT_WEIGHT_TOKENS * 4);
        assert_eq!(c.heat(0), 20, "the prompt's weighting moved");
        let mut displaced = None;
        for t in 1..=64 {
            c.decode_token();
            c.count(0, 1);
            if displaced.is_none() && c.displaces(1, 0) {
                displaced = Some(t);
            }
        }
        let t = displaced.expect("the decode-hot newcomer never displaced the resident decode never chose");
        assert!(t <= 20, "the newcomer needed {t} tokens to displace a resident decode never chose");
        assert_eq!(c.uses, vec![80, 64, 0, 0], "aging changed the lifetime counts");
    }

    #[test]
    fn the_resident_a_newcomer_displaces_does_not_depend_on_the_order_residents_are_held_in() {
        // Four residents, two of them equally cold: the victim is the same whichever order the
        // cache's map yields them in, so two runs of the same tokens hold the same experts.
        let heat = |(l, x): (usize, usize)| [5, 1, 7, 1][l * 2 + x];
        let keys = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let forward = super::coldest(keys.into_iter(), heat);
        let backward = super::coldest(keys.into_iter().rev(), heat);
        assert_eq!(forward, backward, "the victim among equals followed the map's order");
        assert_eq!(forward, Some((0, 1)));
    }

    #[test]
    fn a_run_carries_the_earlier_counts_to_save_them_and_chooses_by_its_own() {
        let mut c = ExpertCache { uses: vec![0; 8], per_layer: 4, used: 2, ..Default::default() };
        c.carry(vec![8, 4, 4, 0, 0, 8, 4, 4]);
        assert_eq!(c.uses, vec![0; 8], "the earlier counts became this run's");
        c.uses[3] += 2;
        assert_eq!(c.counts_to_save(), vec![8, 4, 4, 2, 0, 8, 4, 4], "the saved counts lost a run");
    }

    /// BS-04's queries: 16 tiles of 64 rows from the first to the last 64 of the prompt, the last
    /// one ending at its end (the rows a decode token's query is like), each inside the prompt; a
    /// prompt under 64 rows is one tile of all of them.
    #[test]
    fn a_dump_takes_sixteen_query_tiles_across_the_prompt_ending_with_its_last_rows() {
        for end in [64usize, 65, 1000, 65_502, 121_700] {
            let t = super::dump_tiles(end);
            assert_eq!(t.len(), super::DUMP_TILES.min(end - 63), "{end}: tiles {t:?}");
            assert_eq!(t[0], 0, "{end}: the first tile");
            assert_eq!(*t.last().unwrap(), end - 64, "{end}: the last tile ends at the prompt's end");
            assert!(t.windows(2).all(|w| w[0] < w[1]), "{end}: tiles in order, none twice: {t:?}");
        }
        assert!(super::dump_tiles(121_700).windows(2).all(|w| w[1] - w[0] >= 7_000), "spread over the prompt");
        assert_eq!(super::dump_tiles(40), vec![0], "a short prompt");
    }

    #[test]
    fn decode_stats_count_only_what_happened_after_the_prompt() {
        let at = super::ExpertStats { chosen: 100, in_vram: 60, copied_in: 10, copied_bytes: 1000, on_cpu: 30, evicted: 4, held: 9, held_bytes: 900, ..Default::default() };
        let now = super::ExpertStats { chosen: 150, in_vram: 95, copied_in: 13, copied_bytes: 1300, on_cpu: 42, evicted: 6, held: 10, held_bytes: 1000, ..Default::default() };
        let d = now.since(&at);
        assert_eq!((d.chosen, d.in_vram, d.copied_in, d.copied_bytes, d.on_cpu, d.evicted), (50, 35, 3, 300, 12, 2), "{d:?}");
        assert_eq!((d.held, d.held_bytes), (10, 1000), "what is held is as now: {d:?}");
    }

    #[test]
    fn a_swap_must_win_back_its_copy_at_a_price_no_timing_in_the_run_moves() {
        // A newcomer must be chosen COPY_PRICE more times than the resident, however fast this run's
        // copies and CPU runs happened to be: the same tokens make the same swaps every run.
        let mut c = ExpertCache { uses: vec![0, 0, 0, 0], per_layer: 4, ..Default::default() };
        c.copied(2_000_000);
        c.ran_on_cpu(5, 1_000_000);
        assert_eq!(c.margin(), super::COPY_PRICE, "a timing taken in the run moved the price");
        c.copied(90_000_000);
        assert_eq!(c.margin(), super::COPY_PRICE, "a slow copy moved the price");
        c.uses[1] = super::COPY_PRICE - 1;
        assert!(!c.displaces(1, 0), "a newcomer short of what its copy costs displaced: {:?}", c.uses);
        c.uses[1] = super::COPY_PRICE;
        assert!(c.displaces(1, 0), "a newcomer that pays for its copy did not displace: {:?}", c.uses);
    }

    #[test]
    fn a_newcomer_that_earns_a_copy_takes_free_room_and_evicts_nobody() {
        // The 3090's board-1008 decode held 3,486 experts of a 4,497-expert budget and still evicted
        // 190: a newcomer that earned its copy displaced a resident while the budget had room for both.
        let c = ExpertCache { uses: vec![5, COPY_PRICE + 5, 0, 0], per_layer: 4, ..Default::default() };
        let residents = || [(0, 0)].into_iter();
        assert_eq!(c.earns(1, true, residents()), super::Earned::Room, "a resident was evicted while the budget had room");
        assert_eq!(c.earns(1, false, residents()), super::Earned::Evict((0, 0)), "a full budget no longer makes way for a newcomer that pays");
        assert_eq!(c.earns(2, true, residents()), super::Earned::No, "a newcomer short of the price was copied");
    }

    #[test]
    fn an_expert_decode_ran_on_the_cpu_is_copied_ahead_of_the_prompts_counts_while_the_budget_has_room() {
        let mut c = ExpertCache { budget: 100, held: 60, ..Default::default() };
        c.warm = [(0, 1), (0, 2)].into_iter().collect();
        c.warm_wants((3, 4), 30);
        assert_eq!(c.warm.front(), Some(&(3, 4)), "a CPU-run expert was not queued first: {:?}", c.warm);
        c.warm_wants((3, 4), 30);
        assert_eq!(c.warm.len(), 3, "a queued expert was queued twice: {:?}", c.warm);
        c.warm_wants((5, 6), 50);
        assert!(!c.warm.contains(&(5, 6)), "an expert the budget has no room for was queued: {:?}", c.warm);
    }

    #[test]
    fn a_copy_into_free_room_waits_until_what_is_left_of_the_run_can_pay_it_back() {
        // 128 experts a layer, 8 chosen a token: an expert is chosen 1 position in 16, so FILL_PRICE's
        // 32 uses are 512 positions of run left. On a 3090 a fill with 256 left decoded 39.1 tok/s
        // against 52.6 without; with 1024 left, 60.4 against 57.1. No timing in the run moves it.
        let mut c = ExpertCache { per_layer: 128, used: 8, ..Default::default() };
        assert!(!c.fill_pays(Some(256)), "a copy was made with 256 positions left");
        assert!(!c.fill_pays(Some(511)), "a copy was made one position short of paying");
        assert!(c.fill_pays(Some(512)), "a copy that pays was refused");
        c.ran_on_cpu(1, 120_000);
        c.copied(90_000_000);
        assert!(c.fill_pays(Some(512)), "a timing taken in the run moved the fill price");
        assert!(c.fill_pays(None), "the prompt's copies, which it makes anyway, were refused");
    }

    #[test]
    fn a_spare_copied_onto_a_nearly_full_card_leaves_the_room_a_chunk_allocates_in() {
        // 20 experts of three 8 MiB f32 matrices: 16 held (384 MiB), then the card is filled to one
        // spare and 64 MiB. The spare fits, so nothing runs out; the chunk's own buffers then must too.
        let _card = super::card_alone();
        let Ok(ctx) = cudarc::driver::CudaContext::new(0) else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let (experts, rows, cols) = (20usize, 1024usize, 2048usize);
        let whole = experts * rows * cols * 4;
        let stack = |at: usize| crate::qwen3::Mat { offset: at, rows: experts * rows, cols, dtype: crate::gguf::DType::F32, row_bytes: cols * 4 };
        let m = crate::qwen3::Moe { router: stack(0), gate: stack(0), up: stack(whole), down: stack(2 * whole), experts, used: 8, fix: None, dropped: None };
        let file = vec![0u8; 3 * whole];
        let mut c = ExpertCache { uses: vec![0; experts], per_layer: experts, budget: u64::MAX, ..Default::default() };
        for ex in 0..16 {
            assert!(c.admit(&stream, &file, 0, ex, &m).unwrap(), "expert {ex} is held");
        }
        let held = c.held;
        ctx.synchronize().unwrap();
        // Every byte the card hands out, given back in its smallest pieces until a spare and 64 MiB
        // are, and the excess taken back.
        let room = c.expert_bytes(0, 16, &m) as usize + (64 << 20);
        let (mut ballast, mut piece) = (Vec::new(), 1usize << 34);
        while piece >= 1 << 20 {
            // SAFETY: freed below, before the context is.
            match unsafe { cudarc::driver::result::malloc_sync(piece) } {
                Ok(p) => ballast.push((p, piece)),
                Err(_) => piece /= 2,
            }
        }
        let mut given = 0;
        while given < room {
            let (p, n) = ballast.pop().expect("the ballast holds a spare's room");
            // SAFETY: allocated above, and nothing reads it.
            unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
            given += n;
        }
        if given > room {
            // SAFETY: freed below, before the context is.
            ballast.push((unsafe { cudarc::driver::result::malloc_sync(given - room) }.unwrap(), given - room));
        }
        let copy = c.upload_spare(&stream, &file, 0, 16, &m);
        // SAFETY: never read; the allocation is the measurement.
        let after = unsafe { stream.alloc::<u8>((super::ROOM_LEFT_FREE / 2) as usize) };
        ctx.synchronize().unwrap();
        for (p, _) in ballast {
            // SAFETY: allocated above, and nothing queued reads it.
            unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
        }
        assert!(copy.is_ok(), "the spare did not fit: {:?}", copy.err());
        assert!(after.is_ok(), "the spare left the card without the {} MiB a chunk allocates in: {:?}", super::ROOM_LEFT_FREE >> 21, after.err());
        assert!(c.held < held, "no resident was freed for the room");
    }

    #[test]
    fn after_the_warm_fill_finds_the_card_full_a_decode_miss_that_earned_its_place_still_evicts_and_is_copied_in() {
        // The 3090's 1,064 row at warp 1: the fill stopped "the card is full" 5 MiB short of the
        // budget, and the rest of decode copied in 0 and evicted 0, so 7.5% of its choices ran on the
        // CPU against STRICT's 3.4%, and it decoded 82.6 tok/s against STRICT's 98.6. 60 experts of
        // the 30B's shape held, the card filled short of one more, then the fill is asked for two.
        let _card = super::card_alone();
        let Ok(ctx) = cudarc::driver::CudaContext::new(0) else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x0c4d_f011_ca2d_f011u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let experts = 64usize;
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[true], experts, 2048, 768);
        let Some(crate::qwen3::Ffn::Moe(m)) = net.layers.first().map(|l| &l.ffn) else { panic!("the layer is a MoE layer") };
        let mut c = ExpertCache { uses: vec![0; experts], per_layer: experts, used: 2, budget: u64::MAX, ..Default::default() };
        for ex in 0..60 {
            assert!(c.admit(&stream, &file, 0, ex, m).unwrap(), "expert {ex} is held");
        }
        ctx.synchronize().unwrap();
        // Every byte the card hands out, down to pieces of 1 MiB: less than one 1.6 MiB matrix is left.
        let (mut ballast, mut piece) = (Vec::new(), 1usize << 34);
        while piece >= 1 << 20 {
            // SAFETY: freed below, before the context is.
            match unsafe { cudarc::driver::result::malloc_sync(piece) } {
                Ok(p) => ballast.push(p),
                Err(_) => piece /= 2,
            }
        }
        c.warm = [(0, 60), (0, 61)].into_iter().collect();
        let issued = c.warm_issue(&stream, &file, &net, 2);
        let warm_end = c.stats.warm_end;
        // Expert 62, chosen far more than any resident: it has earned a place at a decode token.
        c.uses[62] = super::COPY_PRICE + 10;
        let (copied, evicted) = (c.stats.copied_in, c.stats.evicted);
        let placed = c.chosen(&stream, &file, 0, 62, m, Some(1));
        ctx.synchronize().unwrap();
        for p in ballast {
            // SAFETY: allocated above, and nothing queued reads it.
            unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
        }
        issued.unwrap();
        placed.unwrap();
        assert_eq!(warm_end.map(|w| w.1), Some(super::WARM_CARD_FULL), "the fill did not stop at a full card: {warm_end:?}");
        assert!(c.held < u64::MAX && c.budget <= c.held, "the budget stayed above what the full card holds: budget {} held {}", c.budget, c.held);
        assert!(c.stats.evicted > evicted, "the earned newcomer evicted no resident: evicted {} → {}", evicted, c.stats.evicted);
        assert_eq!(c.stats.copied_in, copied + 1, "the earned newcomer was not copied in: copied in {} → {}", copied, c.stats.copied_in);
        assert!(c.mats.contains_key(&(0, 62)), "the earned newcomer is not held");
    }

    #[test]
    fn a_4_bit_cache_a_little_short_of_room_for_every_record_copies_a_decode_miss_into_its_free_room() {
        // L6 on the 3090 at 65k: the fit asked 15,360 MiB, the prompt cut 332, and the 4-bit records
        // are 15.2 GiB, so the gear is "short of room" by 2%. Decode then copied in 0 and evicted 0
        // with 8 GiB of the budget free, and ran 5,467 of 73,440 choices on the CPU: the warm fill
        // skips the 4-bit gear, and Earned::Room defers to it. A decode miss with room in the budget
        // must reach the card, as its 4-bit record, within the tokens the warm fill takes to land it.
        // Control: with room for every record the gear streams it at once, as before.
        let _card = super::card_alone();
        let Ok(ctx) = cudarc::driver::CudaContext::new(0) else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut rnd = {
            let mut seed = 0x0a4b_17f1_11ed_0007u64;
            move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            }
        };
        let experts = 64usize;
        let (net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[true], experts, 128, 128);
        let (src, _) = crate::qwen3::tests::q4_records(&net, &file, &mut rnd);
        let Some(crate::qwen3::Ffn::Moe(m)) = net.layers.first().map(|l| &l.ffn) else { panic!("the layer is a MoE layer") };
        let one = src.expert_q4(0, 0).map(|(b, _)| b.len() as u64).expect("a record");
        let total = one * experts as u64;
        for (budget, streams) in [(total - one / 2, false), (total, true)] {
            let mut c = ExpertCache { uses: vec![0; experts], per_layer: experts, used: 2, budget, q4_total: total, q4: Some(src.clone()), ..Default::default() };
            assert_eq!(c.streams_all(), streams, "budget {budget} of {total}");
            // The prompt kept 20 experts; decode then misses expert 40, chosen COPY_PRICE more often
            // than the coldest resident (a place earned, with room), 256 positions left (no fill
            // paid as Q8_0 prices it).
            for ex in 0..20 {
                c.uses[ex] = 30;
                assert!(c.admit(&stream, &file, 0, ex, m).unwrap(), "expert {ex} is held");
            }
            c.uses[40] = 30 + super::COPY_PRICE;
            let held = c.held;
            // Decode's turn, as the token loop takes it: the choice, the warm copies the token starts,
            // and the tokens after it, each landing what is due.
            c.chosen(&stream, &file, 0, 40, m, Some(256)).unwrap();
            for _ in 0..=super::WARM_DELAY {
                c.warm_issue(&stream, &file, &net, super::warm_per_token()).unwrap();
                c.warm_land(&stream).unwrap();
            }
            ctx.synchronize().unwrap();
            c.warm_stop();
            assert!(c.mats.contains_key(&(0, 40)), "budget {budget} of {total}: the miss never reached the card (on the CPU {}, warm {})", c.stats.on_cpu, c.stats.warm);
            assert_eq!(c.held, held + one, "budget {budget} of {total}: held {held} → {}", c.held);
            let (rec, ranges) = src.expert_q4(0, 40).expect("a record");
            for (j, (d, r)) in c.mats[&(0, 40)].0.iter().zip(ranges).enumerate() {
                assert!(d.q4, "budget {budget} of {total}: matrix {j} of the miss reached the card as Q8_0, not its 4-bit record");
                assert_eq!(stream.clone_dtoh(&d.w).unwrap(), super::split_q4_0(&rec[r]), "budget {budget} of {total}: matrix {j} of the miss is not its 4-bit record as the kernels read it");
            }
            assert_eq!(c.stats.evicted, 0, "budget {budget} of {total}: a copy into free room evicted a resident");
        }
    }

    #[test]
    fn an_expert_buffer_that_finds_the_card_full_frees_the_coldest_experts_and_is_allocated() {
        // The 3090 at 121,700 tokens and warp 5: the fit's experts filled the card to its last 5 MiB,
        // and the next expert's int8 rows (1.5 MiB) ended the run "out of memory". 60 experts of the
        // 30B's shape held, the card filled to under 1 MiB, then the rows of one matrix are asked for.
        let _card = super::card_alone();
        let Ok(ctx) = cudarc::driver::CudaContext::new(0) else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x0c4d_f011_ca2d_0123u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let experts = 64usize;
        let (_net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[true], experts, 2048, 768);
        let Some(crate::qwen3::Ffn::Moe(m)) = _net.layers.first().map(|l| &l.ffn) else { panic!("the layer is a MoE layer") };
        let mut c = ExpertCache { uses: vec![0; experts], per_layer: experts, used: 2, budget: u64::MAX, ..Default::default() };
        for ex in 0..60 {
            assert!(c.admit(&stream, &file, 0, ex, m).unwrap(), "expert {ex} is held");
        }
        ctx.synchronize().unwrap();
        let (mut ballast, mut piece) = (Vec::new(), 1usize << 34);
        while piece >= 1 << 20 {
            // SAFETY: freed below, before the context is.
            match unsafe { cudarc::driver::result::malloc_sync(piece) } {
                Ok(p) => ballast.push(p),
                Err(_) => piece /= 2,
            }
        }
        let need = 2048 * 768 + 4 * 2048;
        let (held, evicted) = (c.held, c.stats.evicted);
        let got = c.alloc_or_free(&stream, need, "alloc an expert's int8 rows").map(|b| b.len());
        ctx.synchronize().unwrap();
        for p in ballast {
            // SAFETY: allocated above, and nothing queued reads it.
            unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
        }
        assert_eq!(got, Ok(need), "the buffer was not allocated on the full card");
        assert!(c.stats.evicted > evicted && c.held < held, "no expert was freed for it: evicted {evicted} → {}, held {held} → {}", c.stats.evicted, c.held);
        assert!(c.budget <= c.held, "the budget stayed above what the full card holds: budget {} held {}", c.budget, c.held);
    }

    #[test]
    fn an_expert_copied_in_keeps_the_room_a_chunk_allocates_after_it() {
        // The 3090 at 121,700 tokens and warp 7: 4-bit experts copied in under a budget the card could
        // not hold left it a few MiB, and the next chunk's int8 queries ended the run "out of memory".
        // 40 hot experts held, the card filled to 30 MiB over half of ROOM_LEFT_FREE, then 24 cold ones
        // (~120 MiB) admitted: each newcomer is the coldest on the card, and the chunk that admitted it reads it.
        let _card = super::card_alone();
        let Ok(ctx) = cudarc::driver::CudaContext::new(0) else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x0c4d_f011_ca2d_0457u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let experts = 64usize;
        let (_net, file) = crate::qwen3::tests::tiny_qwen3_shaped(&mut rnd, &[true], experts, 2048, 768);
        let Some(crate::qwen3::Ffn::Moe(m)) = _net.layers.first().map(|l| &l.ffn) else { panic!("the layer is a MoE layer") };
        let uses = (0..experts).map(|ex| if ex < 40 { 50 } else { 0 }).collect();
        let mut c = ExpertCache { uses, per_layer: experts, used: 2, budget: u64::MAX, ..Default::default() };
        for ex in 0..40 {
            assert!(c.admit(&stream, &file, 0, ex, m).unwrap(), "expert {ex} is held");
        }
        ctx.synchronize().unwrap();
        let spare = (super::ROOM_LEFT_FREE / 2 + (30 << 20)) as usize;
        // SAFETY: freed below, before the context is.
        let kept = unsafe { cudarc::driver::result::malloc_sync(spare) }.unwrap();
        let (mut ballast, mut piece) = (Vec::new(), 1usize << 34);
        while piece >= 1 << 20 {
            // SAFETY: freed below, before the context is.
            match unsafe { cudarc::driver::result::malloc_sync(piece) } {
                Ok(p) => ballast.push(p),
                Err(_) => piece /= 2,
            }
        }
        // SAFETY: allocated above, and nothing queued reads it.
        unsafe { cudarc::driver::result::free_sync(kept) }.unwrap();
        let evicted = c.stats.evicted;
        let (mut least, mut lost) = (u64::MAX, Vec::new());
        for ex in 40..experts {
            if c.admit(&stream, &file, 0, ex, m).unwrap() && !c.mats.contains_key(&(0, ex)) {
                lost.push(ex);
            }
            ctx.synchronize().unwrap();
            least = least.min(cudarc::driver::result::mem_get_info().unwrap().0 as u64);
        }
        for p in ballast {
            // SAFETY: allocated above, and nothing queued reads it.
            unsafe { cudarc::driver::result::free_sync(p) }.unwrap();
        }
        assert!(lost.is_empty(), "experts {lost:?} were admitted and then freed to keep the room, before their chunk read them");
        assert!(least >= super::ROOM_LEFT_FREE / 2, "an admitted expert left the card {} MiB free, under the {} MiB a chunk keeps", least >> 20, super::ROOM_LEFT_FREE >> 21);
        assert!(c.stats.evicted > evicted, "no resident was freed to keep the room: evicted {evicted} → {}", c.stats.evicted);
        assert!(c.budget <= c.held, "the budget stayed above what the card holds: budget {} held {}", c.budget, c.held);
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

    /// `blocks` Q4_0 blocks: a small positive or negative f16 scale, then 16 bytes of nibbles that
    /// take every value 0..15 in both halves.
    fn q4_0_blocks(blocks: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        (0..blocks)
            .flat_map(|_| {
                let r = rnd();
                let d = (0.002 + (r % 1000) as f32 * 1e-5) * if r & 1 << 40 == 0 { 1.0 } else { -1.0 };
                half::f16::from_f32(d).to_le_bytes().into_iter().chain((0..16).map(|_| rnd() as u8)).collect::<Vec<u8>>()
            })
            .collect()
    }

    /// Q4_0 blocks widened to the Q8_0 blocks of the same weights: each nibble's q - 8 as an int8,
    /// the same scale. ggml's order: byte j's low nibble is weight j, its high nibble weight j + 16.
    fn widen_q4_0(raw: &[u8]) -> Vec<u8> {
        raw.chunks_exact(18)
            .flat_map(|blk| {
                let q = &blk[2..];
                let w = (0..32).map(|i| ((if i < 16 { q[i] & 15 } else { q[i - 16] >> 4 }) as i8 - 8) as u8);
                blk[..2].iter().copied().chain(w).collect::<Vec<u8>>()
            })
            .collect()
    }

    #[test]
    fn a_q4_0_matrix_splits_into_its_nibbles_then_its_scales_in_the_same_order() {
        let raw: Vec<u8> = (0..3 * 18).map(|i| i as u8).collect();
        let s = super::split_q4_0(&raw);
        for b in 0..3 {
            assert_eq!(&s[16 * b..16 * b + 16], &raw[18 * b + 2..18 * b + 18], "nibbles of block {b}");
            assert_eq!(&s[48 + 2 * b..48 + 2 * b + 2], &raw[18 * b..18 * b + 2], "scale of block {b}");
        }
    }

    #[test]
    fn a_q4_0_block_widens_low_nibbles_to_its_first_16_weights_and_high_to_its_last() {
        let mut blk = vec![0x00, 0x3c]; // f16 1.0
        blk.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let w = widen_q4_0(&blk);
        assert_eq!(&w[..2], &blk[..2]);
        for i in 0..16 {
            assert_eq!(w[2 + i] as i8, i as i8 - 8, "weight {i}");
            assert_eq!(w[18 + i] as i8, (15 - i as i8) - 8, "weight {}", i + 16);
        }
    }

    /// Every 4-bit kernel against its Q8_0 twin on the same weights widened (`widen_q4_0`): the
    /// kernels unpack a nibble to the int8 the twin reads, then run its arithmetic, so the outputs
    /// must agree to the bit — a 4-bit expert is its Q8_0 widening on the card.
    #[test]
    fn every_4_bit_kernel_leaves_the_bits_of_its_q8_0_twin_on_the_widened_weights() {
        use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let stream = ctx.new_stream().unwrap();
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let f = |n: &str| module.load_function(n).unwrap();
        // A 30B expert's shape is 768 x 2048 and 2048 x 768; 224 rows leave a ragged 64-row tile and
        // are whole blocks, so the same count serves as down's columns.
        let (rows, cols) = (224usize, 768usize);
        let raw4 = q4_0_blocks(rows * cols / 32, 0x9e37_79b9_7f4a_7c15);
        let w4 = stream.clone_htod(&super::split_q4_0(&raw4)).unwrap();
        let w8 = stream.clone_htod(&super::split_q8_0(&widen_q4_0(&raw4), cols)).unwrap();
        let mut s = 0x1234_5678u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 20001) as f32 / 1000.0 - 10.0
        };
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let (ri, ci) = (rows as i32, cols as i32);
        let warps = |n: usize| ((n as u32).div_ceil(4), 1, 1);
        // One column: the decode matvec.
        let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let xs = stream.clone_htod(&x).unwrap();
        let mut got = Vec::new();
        for (name, w) in [("q8_0_matvec", &w8), ("q4_0_matvec", &w4)] {
            let mut y = stream.alloc_zeros::<f32>(rows).unwrap();
            let kf = f(name);
            let mut l = stream.launch_builder(&kf);
            l.arg(w).arg(&xs).arg(&mut y).arg(&ri).arg(&ci);
            // SAFETY: w holds rows*cols weights in its split layout; xs cols floats; y rows.
            unsafe { l.launch(LaunchConfig { grid_dim: warps(rows), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            got.push(bits(stream.clone_dtoh(&y).unwrap()));
        }
        // Each twin's output is checked to be written (not all zero bits), so two kernels that wrote
        // nothing cannot pass as equal.
        let nz = |v: &[u32]| v.iter().any(|&b| b != 0);
        assert!(nz(&got[0]), "matvec wrote nothing");
        assert_eq!(got[0], got[1], "matvec");
        // A few columns (q8_0_matmul) and a prompt chunk's (q8_0_gemm), ragged in both.
        for (b, names) in [(5usize, ["q8_0_matmul", "q4_0_matmul"]), (70, ["q8_0_gemm", "q4_0_gemm"])] {
            let x: Vec<f32> = (0..b * cols).map(|_| rnd()).collect();
            let xs = stream.clone_htod(&x).unwrap();
            let bi = b as i32;
            let mut got = Vec::new();
            for (name, w) in names.iter().zip([&w8, &w4]) {
                let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
                let cfg = if b < 64 {
                    LaunchConfig { grid_dim: ((rows as u32).div_ceil(4), (b as u32).div_ceil(8), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }
                } else {
                    LaunchConfig { grid_dim: ((rows as u32).div_ceil(64), (b as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }
                };
                let kf = f(name);
                let mut l = stream.launch_builder(&kf);
                l.arg(w).arg(&xs).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                // SAFETY: w as above; xs b*cols floats; y b*rows.
                unsafe { l.launch(cfg) }.unwrap();
                got.push(bits(stream.clone_dtoh(&y).unwrap()));
            }
            assert!(nz(&got[0]), "{} wrote nothing", names[0]);
            assert_eq!(got[0], got[1], "{} over {b} columns", names[1]);
        }
        // A prompt's experts' gate and up in one launch: one expert of 70 gathered rows, the 4-bit
        // matrix as both gate and up.
        let (b, n) = (90usize, 70usize);
        let x: Vec<f32> = (0..b * cols).map(|_| rnd()).collect();
        let xs = stream.clone_htod(&x).unwrap();
        let idx: Vec<i32> = (0..n as i32).map(|i| (i * 7) % b as i32).collect();
        let ids = stream.clone_htod(&idx).unwrap();
        let mut got = Vec::new();
        for (name, w) in [("q8_0_gemm_experts", &w8), ("q4_0_gemm_experts", &w4)] {
            let (g, u) = (stream.alloc_zeros::<f32>(n * rows).unwrap(), stream.alloc_zeros::<f32>(n * rows).unwrap());
            let tiles = 2 * rows.div_ceil(64) * n.div_ceil(64);
            {
                let (pw, sw) = w.device_ptr(&stream);
                let (pi, si) = ids.device_ptr(&stream);
                let (pg, sg) = g.device_ptr(&stream);
                let (pu, su) = u.device_ptr(&stream);
                let jobs = stream.clone_htod(&[pw as i64, pw as i64, pi as i64, pg as i64, pu as i64, n as i64, 0, 0]).unwrap();
                let one = 1i32;
                let kf = f(name);
                let mut l = stream.launch_builder(&kf);
                l.arg(&xs).arg(&ci).arg(&ri).arg(&jobs).arg(&one);
                // SAFETY: the job's gate and up are w; its n row indices are below b; g and u hold
                // n*rows floats.
                unsafe { l.launch(LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
                drop((sw, si, sg, su));
            }
            got.push([bits(stream.clone_dtoh(&g).unwrap()), bits(stream.clone_dtoh(&u).unwrap())]);
        }
        assert!(nz(&got[0][0]) && nz(&got[0][1]), "q8_0_gemm_experts wrote nothing");
        assert_eq!(got[0], got[1], "experts' gate and up");
        // Decode's fused experts: two experts, each the matrix as gate and up (rows x cols) and a
        // second matrix as down (cols x rows).
        let raw4d = q4_0_blocks(cols * rows / 32, 0x5151_aaaa_0303_c0c0);
        let rows_d = rows;
        let w4d = stream.clone_htod(&super::split_q4_0(&raw4d)).unwrap();
        let w8d = stream.clone_htod(&super::split_q8_0(&widen_q4_0(&raw4d), rows_d)).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let xs = stream.clone_htod(&x).unwrap();
        let mut got = Vec::new();
        for (sfx, w, wd) in [("", &w8, &w8d), ("_q4", &w4, &w4d)] {
            let mut act = stream.alloc_zeros::<f32>(super::MOE_MAX * rows_d).unwrap();
            // moe_down writes expert k's rows into slot s[k]: here slots 1 and 0, so the order shows.
            let mut out = stream.alloc_zeros::<f32>(2 * cols).unwrap();
            let (pw, _s1) = w.device_ptr(&stream);
            let (pd, _s2) = wd.device_ptr(&stream);
            let mut pairs = super::MoePairs { g: [0; super::MOE_MAX], u: [0; super::MOE_MAX] };
            let mut downs = super::MoePtrs { w: [0; super::MOE_MAX] };
            let mut a = super::MoeSlots { s: [0; super::MOE_MAX] };
            for k in 0..2 {
                (pairs.g[k], pairs.u[k], downs.w[k], a.s[k]) = (pw, pw, pd, 1 - k as i32);
            }
            let k2 = 2i32;
            let kf = f(&format!("moe_gate_up{sfx}"));
            let mut l = stream.launch_builder(&kf);
            l.arg(&xs).arg(&mut act).arg(&ri).arg(&ci).arg(&pairs);
            // SAFETY: gate and up hold rows x cols; xs cols floats; act MOE_MAX*rows_d.
            unsafe { l.launch(LaunchConfig { grid_dim: ((rows as u32).div_ceil(4), 2, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let rd = rows_d as i32;
            let kf = f(&format!("moe_down{sfx}"));
            let mut l = stream.launch_builder(&kf);
            l.arg(&act).arg(&mut out).arg(&ci).arg(&rd).arg(&k2).arg(&downs).arg(&a);
            // SAFETY: down holds cols x rows_d; act two rows of rows_d; out two slots of cols.
            unsafe { l.launch(LaunchConfig { grid_dim: ((cols as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            got.push([bits(stream.clone_dtoh(&act).unwrap()), bits(stream.clone_dtoh(&out).unwrap())]);
        }
        assert!(nz(&got[0][0]) && nz(&got[0][1]), "moe_gate_up / moe_down wrote nothing");
        assert_eq!(got[0], got[1], "decode's fused experts");
        // The int8 tensor-core GEMM, on a card that has it.
        if ctx.compute_capability().map_or(true, |(major, _)| major < 8) {
            return println!("q4_mma_gemm SKIPPED — the card has no mma over s8");
        }
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mm = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let b = 70usize;
        let nblk = cols / 32;
        let x: Vec<f32> = (0..b * cols).map(|_| rnd()).collect();
        let xs = stream.clone_htod(&x).unwrap();
        let mut xq = stream.alloc_zeros::<u8>(b * cols).unwrap();
        let mut xd = stream.alloc_zeros::<f32>(b * nblk).unwrap();
        let nb = (b * nblk) as i32;
        let kf = mm.load_function("quant_q8").unwrap();
        let mut l = stream.launch_builder(&kf);
        l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&nb);
        // SAFETY: xs holds b*cols floats; xq b*cols bytes; xd b*cols/32 floats.
        unsafe { l.launch(LaunchConfig { grid_dim: ((nb as u32).div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let bi = b as i32;
        let mut got = Vec::new();
        for (name, w) in [("q8_mma_gemm", &w8), ("q4_mma_gemm", &w4)] {
            let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let kf = mm.load_function(name).unwrap();
            let mut l = stream.launch_builder(&kf);
            l.arg(w).arg(&xq).arg(&xd).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
            let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: w as above; xq and xd b columns of cols; y b*rows floats.
            unsafe { l.launch(cfg) }.unwrap();
            got.push(bits(stream.clone_dtoh(&y).unwrap()));
        }
        assert!(nz(&got[0]), "q8_mma_gemm wrote nothing");
        assert_eq!(got[0], got[1], "int8 tensor-core GEMM");
    }

    /// A Q8_0 matrix of `blocks` GGUF blocks whose bytes all differ from their neighbours'.
    fn q8_0_blocks(blocks: usize, seed: u32) -> Vec<u8> {
        (0..blocks * 34).map(|i| (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed).rotate_right(13) as u8).collect()
    }

    /// The one-block-at-a-time split the parallel one must equal.
    fn split_one_by_one(raw: &[u8]) -> Vec<u8> {
        let blocks = raw.len() / 34;
        let mut out = vec![0u8; raw.len()];
        for (b, blk) in raw.chunks_exact(34).enumerate() {
            out[32 * blocks + 2 * b..32 * blocks + 2 * b + 2].copy_from_slice(&blk[..2]);
            out[32 * b..32 * b + 32].copy_from_slice(&blk[2..]);
        }
        out
    }

    #[test]
    fn a_split_on_every_core_writes_the_same_bytes_as_one_block_at_a_time() {
        // The 30B's gate (768 x 2048: 49,152 blocks, 12 tasks), a part task, and less than one task.
        for blocks in [768 * 2048 / 32, 2 * super::SPLIT_BLOCKS + 7, 3] {
            let raw = q8_0_blocks(blocks, blocks as u32);
            let mut out = vec![0xA5u8; raw.len()];
            super::split_q8_0_into(&raw, 32, &mut out);
            assert!(out == split_one_by_one(&raw), "{blocks} blocks split differently");
        }
    }

    #[test]
    fn an_expert_copied_through_the_page_locked_ring_reaches_the_card_byte_for_byte() {
        let _card = super::card_shared();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        // As Gpu::place sets it: with tracking off, cudarc records no event of its own for a copy.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();
        let mut staging = super::Staging::default();
        // Hold the stream with work queued ahead of the copies, so every copy is still waiting
        // when its slot comes round again: a slot rewritten without waiting sends the newer bytes.
        let mut busy = stream.alloc_zeros::<u8>(256 << 20).unwrap();
        for _ in 0..64 {
            stream.memset_zeros(&mut busy).unwrap();
        }
        // More copies than slots, so every slot is reused while its earlier copy is queued, and a
        // size change part way, so a slot is replaced.
        let mut sent = Vec::new();
        for k in 0..6 * super::STAGING_SLOTS as u32 {
            let blocks = if k < 4 * super::STAGING_SLOTS as u32 { 4 * 768 * 2048 / 32 } else { 5000 };
            let raw = q8_0_blocks(blocks, k);
            let i = staging.fill(&ctx, &raw, 2048).unwrap();
            let w = stream.clone_htod(&staging.slots[i].0).unwrap();
            staging.copied(i, &stream).unwrap();
            sent.push((w, split_one_by_one(&raw)));
        }
        for (k, (w, want)) in sent.iter().enumerate() {
            assert!(stream.clone_dtoh(w).unwrap() == *want, "copy {k} reached the card changed");
        }
    }

    /// BS-06's falsifier, timed: STRICT's f32 GEMM (q8_0_gemm) against the sliced product
    /// (slice8_quant, q8_mma_gemm over four planes a token, slice8_sum) at the 30B's prompt matrices,
    /// over $SLICE_B tokens (default 64,512,1008).  cargo test -p lemur --release --lib sliced_gemm_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn sliced_gemm_bench() {
        use crate::slice8::SLICES;
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_alone();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        let opts = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let mma_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts).unwrap()).unwrap();
        let f32_m = ctx.load_module(cudarc::nvrtc::compile_ptx(super::KERNELS).unwrap()).unwrap();
        let (gemm, quant, mma, sum) = (f32_m.load_function("q8_0_gemm").unwrap(), mma_m.load_function("slice8_quant").unwrap(), mma_m.load_function("q8_mma_gemm").unwrap(), mma_m.load_function("slice8_sum").unwrap());
        let stream = ctx.new_stream().unwrap();
        let bs: Vec<usize> = std::env::var("SLICE_B").unwrap_or("64,512,1008".into()).split(',').map(|v| v.parse().unwrap()).collect();
        let mut seed = 0x0b50_6be7_c400_0001u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // q, k (and v), o; an expert's gate (and up), down.
        let shapes = [("q", 4096usize, 2048usize), ("k", 512, 2048), ("o", 2048, 4096), ("gate", 768, 2048), ("down", 2048, 768)];
        for &b in &bs {
            let (mut tf, mut ts) = (0.0f64, 0.0f64);
            for &(name, rows, cols) in &shapes {
                let nblk = cols / 32;
                let mut raw = Vec::with_capacity(rows * nblk * 34);
                for _ in 0..rows * nblk {
                    raw.extend(half::f16::from_f32(((rnd() % 1000) as f32 + 1.0) * 1e-5).to_le_bytes());
                    raw.extend((0..32).map(|_| (rnd() % 255) as u8));
                }
                let x: Vec<f32> = (0..b * cols).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect();
                let (w, xs) = (stream.clone_htod(&split_q8_0(&raw, cols)).unwrap(), stream.clone_htod(&x).unwrap());
                let mut y = stream.alloc_zeros::<f32>(b * rows).unwrap();
                let mut xq = stream.alloc_zeros::<u8>(SLICES * b * cols).unwrap();
                let mut xd = stream.alloc_zeros::<f32>(SLICES * b * nblk).unwrap();
                let mut y4 = stream.alloc_zeros::<f32>(SLICES * b * rows).unwrap();
                let (ri, ci, bi, b4, n) = (rows as i32, cols as i32, b as i32, (SLICES * b) as i32, (b * rows) as i32);
                let time = |go: &mut dyn FnMut()| -> f64 {
                    go();
                    stream.synchronize().unwrap();
                    let t = std::time::Instant::now();
                    for _ in 0..30 {
                        go();
                    }
                    stream.synchronize().unwrap();
                    t.elapsed().as_secs_f64() / 30.0
                };
                let f = time(&mut || {
                    let cfg = LaunchConfig { grid_dim: ((rows as u32).div_ceil(64), (b as u32).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let mut l = stream.launch_builder(&gemm);
                    l.arg(&w).arg(&xs).arg(&mut y).arg(&ri).arg(&ci).arg(&bi);
                    // SAFETY: w holds rows*cols/32 Q8_0 blocks; xs b*cols floats; y b*rows.
                    unsafe { l.launch(cfg) }.unwrap();
                });
                let s = time(&mut || {
                    let cfg = LaunchConfig { grid_dim: (((b * nblk) as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let mut l = stream.launch_builder(&quant);
                    l.arg(&xs).arg(&mut xq).arg(&mut xd).arg(&bi).arg(&ci);
                    // SAFETY: xs b*cols floats; xq SLICES*b*cols bytes; xd SLICES*b*nblk floats.
                    unsafe { l.launch(cfg) }.unwrap();
                    let cfg = LaunchConfig { grid_dim: super::mma_grid((rows as u32).div_ceil(64), SLICES * b), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let mut l = stream.launch_builder(&mma);
                    l.arg(&w).arg(&xq).arg(&xd).arg(&mut y4).arg(&ri).arg(&ci).arg(&b4);
                    // SAFETY: w as above; xq, xd SLICES*b tokens; y4 SLICES*b*rows floats.
                    unsafe { l.launch(cfg) }.unwrap();
                    let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    let mut l = stream.launch_builder(&sum);
                    l.arg(&y4).arg(&mut y).arg(&n);
                    // SAFETY: y4 SLICES*n floats; y n floats.
                    unsafe { l.launch(cfg) }.unwrap();
                });
                tf += f;
                ts += s;
                println!("b {b} {name} {rows}x{cols}: f32 {:.1} us, sliced {:.1} us, {:.2}x", f * 1e6, s * 1e6, f / s);
            }
            println!("b {b} all five: f32 {:.1} us, sliced {:.1} us, {:.2}x", tf * 1e6, ts * 1e6, tf / ts);
        }
    }

    /// Main's strict q8_mma_gemm against a variant source ($MMA_VARIANT), bit for bit and timed, at
    /// the 0.6B's prompt matrices.  MMA_VARIANT=f.cu cargo test -p lemur --lib strict_mma_variant_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn strict_mma_variant_bench() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let _card = super::card_alone();
        let Ok(ctx) = super::Gpu::open_card() else { return println!("SKIPPED — no GPU") };
        if let Ok(path) = std::env::var("MMA_DUMP") {
            std::fs::write(path, super::KERNELS_MMA).unwrap();
        }
        let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (tr, tc, th, b) = (env("MMA_TR", 64), env("MMA_TC", 64), env("MMA_THREADS", 128), env("MMA_B", 527) as usize);
        let opts = || cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
        let main_m = ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(super::KERNELS_MMA, opts()).unwrap()).unwrap();
        let var_src = std::env::var("MMA_VARIANT").ok().map(|p| std::fs::read_to_string(p).unwrap());
        let var_m = var_src.map(|s| ctx.load_module(cudarc::nvrtc::compile_ptx_with_opts(s, opts()).unwrap()).unwrap());
        let stream = ctx.new_stream().unwrap();
        let mut seed = 0x51c7_0a1b_2c3d_4e5fu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut t_main, mut t_var) = (0.0f64, 0.0f64);
        for (rows, cols, times) in [(3072usize, 1024usize, 2usize), (1024, 3072, 1), (2048, 1024, 1), (1024, 1024, 2), (1024, 2048, 1)] {
            let nblk = cols / 32;
            let mut w: Vec<u8> = (0..rows * cols).map(|_| (rnd() % 255) as u8).collect();
            for _ in 0..rows * nblk {
                w.extend(half::f16::from_f32(((rnd() % 1000) as f32 + 1.0) * 1e-5).to_bits().to_le_bytes());
            }
            let xq: Vec<i8> = (0..b * cols).map(|_| (rnd() % 255) as i8).collect();
            let xd: Vec<f32> = (0..b * nblk).map(|_| ((rnd() % 1000) as f32 + 1.0) * 1e-4).collect();
            let (wd, xqd, xdd) = (stream.clone_htod(&w).unwrap(), stream.clone_htod(&xq).unwrap(), stream.clone_htod(&xd).unwrap());
            let (ri, ci, bi) = (rows as i32, cols as i32, b as i32);
            let run = |m: &std::sync::Arc<cudarc::driver::CudaModule>, cfg: LaunchConfig, y: &mut cudarc::driver::CudaSlice<f32>, reps: usize| -> f64 {
                let f = m.load_function("q8_mma_gemm").unwrap();
                let go = |y: &mut cudarc::driver::CudaSlice<f32>| {
                    let mut l = stream.launch_builder(&f);
                    l.arg(&wd).arg(&xqd).arg(&xdd).arg(y).arg(&ri).arg(&ci).arg(&bi);
                    // SAFETY: w holds rows*cols bytes and rows*nblk scales, xq b*cols, xd b*nblk, y b*rows.
                    unsafe { l.launch(cfg) }.unwrap();
                };
                go(y);
                stream.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    go(y);
                }
                stream.synchronize().unwrap();
                t.elapsed().as_secs_f64() / reps as f64
            };
            let main_cfg = LaunchConfig { grid_dim: (b.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut ym = stream.alloc_zeros::<f32>(b * rows).unwrap();
            let tm = run(&main_m, main_cfg, &mut ym, 50);
            t_main += tm * times as f64;
            let line = format!("{rows}x{cols} b {b}: main {:.1} us", tm * 1e6);
            match &var_m {
                Some(vm) => {
                    let cfg = LaunchConfig { grid_dim: (b.div_ceil(tc as usize) as u32, rows.div_ceil(tr as usize) as u32, 1), block_dim: (th, 1, 1), shared_mem_bytes: 0 };
                    let mut yv = stream.alloc_zeros::<f32>(b * rows).unwrap();
                    let tv = run(vm, cfg, &mut yv, 50);
                    t_var += tv * times as f64;
                    let (a, c) = (stream.clone_dtoh(&ym).unwrap(), stream.clone_dtoh(&yv).unwrap());
                    let diff = a.iter().zip(&c).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    println!("{line}, variant {:.1} us ({:.3}x), {diff} of {} outputs differ", tv * 1e6, tm / tv, a.len());
                    assert_eq!(diff, 0, "the variant's bits differ from main's");
                }
                None => println!("{line}"),
            }
        }
        println!("a layer's strict matmuls (gate, up, down, q, k, v, o): main {:.1} us, variant {:.1} us", t_main * 1e6, t_var * 1e6);
    }
}
