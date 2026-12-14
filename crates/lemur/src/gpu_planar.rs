//! The planar int8 cache on the card (WB04, docs/part-b/design-warp.md §4a): the kernels that write
//! it from a prompt's f16 cache, add a decoded position to it, and attend from it, each held to
//! `crate::planar`'s CPU reference. A child of `gpu`, so it reads the card's state as `gpu` does.

use super::{e, load_module_cached, sm_count, stream_splits, yarn_args, DevLayer, Gpu, FAST_MATH, KERNELS};
use crate::planar::{Gears, Made, PAGE};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// Appended to `KERNELS`, whose norm, rope and exp these share. Heads of 128 throughout. A plane is
/// `[kvh][pos][64]`: byte j holds channel 2j in its low nibble and 2j + 1 in its high.
pub(super) const SRC: &str = r#"
__device__ __forceinline__ float pl_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
// planar::dither, bit for bit.
__device__ __forceinline__ float pl_dither(int layer, int head, int pos, int ch, unsigned long long salt) {
    unsigned long long z = ((unsigned long long)layer << 56) ^ ((unsigned long long)head << 48) ^ ((unsigned long long)ch << 32)
                         ^ (unsigned long long)pos ^ (salt << 63);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return __fsub_rn(__fdiv_rn((float)(z >> 40), 16777216.0f), 0.5f);
}
// planar::round_code: x plus its dither to the nearest code, saturating at 127 and saying so.
__device__ __forceinline__ int pl_code(float x, float d, int* clip) {
    float r = roundf(__fadd_rn(x, d));
    if (fabsf(r) > 127.0f) *clip = 1;
    return (int)fminf(127.0f, fmaxf(-127.0f, r));
}
__device__ __forceinline__ int pl_join(unsigned int hi, unsigned int lo, int e) {
    return (int)(signed char)((((hi >> (4 * e)) & 15u) << 4) | ((lo >> (4 * e)) & 15u));
}
// One (KV head, position), 128 threads, thread c holding channel c's key k and value v: both rounded
// as planar::Planes::put rounds them and packed into the four planes, V's scale beside them.
__device__ void pl_store(unsigned char* k_hi, unsigned char* k_lo, unsigned char* v_hi, unsigned char* v_lo, float* v_scale,
                         unsigned int* clipped, float k, float v, const float* centre, const float* scale, int kvh, int t,
                         int cap, int layer, int dither) {
    __shared__ float pl_red[128];
    __shared__ signed char pl_ck[128], pl_cv[128];
    int c = threadIdx.x;
    pl_red[c] = fabsf(v);
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if (c < o) pl_red[c] = fmaxf(pl_red[c], pl_red[c + o]);
        __syncthreads();
    }
    float peak = pl_red[0], vs = peak > 0.0f ? __fdiv_rn(peak, 127.0f) : 1.0f;
    int clip = 0, none = 0;
    float dk = dither ? pl_dither(layer, kvh, t, c, 0ull) : 0.0f, dv = dither ? pl_dither(layer, kvh, t, c, 1ull) : 0.0f;
    pl_ck[c] = (signed char)pl_code(__fdiv_rn(__fsub_rn(k, centre[kvh * 128 + c]), scale[kvh * 128 + c]), dk, &clip);
    pl_cv[c] = (signed char)pl_code(__fdiv_rn(v, vs), dv, &none);
    if (clip) atomicAdd(clipped, 1u);
    __syncthreads();
    if (c < 64) {
        size_t at = ((size_t)kvh * cap + t) * 64 + c;
        unsigned char a = (unsigned char)pl_ck[2 * c], b = (unsigned char)pl_ck[2 * c + 1];
        k_hi[at] = (unsigned char)((a >> 4) | (b & 0xf0));
#ifndef PL_HI_ONLY
        k_lo[at] = (unsigned char)((a & 15) | ((b & 15) << 4));
#endif
        a = (unsigned char)pl_cv[2 * c];
        b = (unsigned char)pl_cv[2 * c + 1];
        v_hi[at] = (unsigned char)((a >> 4) | (b & 0xf0));
#ifndef PL_HI_ONLY
        v_lo[at] = (unsigned char)((a & 15) | ((b & 15) << 4));
#endif
    }
    if (c == 0) v_scale[(size_t)kvh * cap + t] = vs;
}

// kvd blocks of 256 threads, one a (KV head, channel) of an f16 cache [pos][kvd]: mode 0, its mean
// over positions 0..n; mode 1, its largest distance from centre.
extern "C" __global__ void planar_fit(float* out, const unsigned short* kc, const float* centre, int n, int kvd, int mode) {
    __shared__ double fs[256];
    __shared__ float fm[256];
    int b = blockIdx.x, i = threadIdx.x;
    double s = 0.0;
    float m = 0.0f, c = mode ? centre[b] : 0.0f;
    for (int t = i; t < n; t += 256) {
        float x = pl_h2f(kc[(size_t)t * kvd + b]);
        s += (double)x;
        m = fmaxf(m, fabsf(__fsub_rn(x, c)));
    }
    fs[i] = s;
    fm[i] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (i < o) { fs[i] += fs[i + o]; fm[i] = fmaxf(fm[i], fm[i + o]); }
        __syncthreads();
    }
    if (i == 0) out[b] = mode ? fm[0] : (float)(fs[0] / (double)n);
}

// Grid (positions, nkv), 128 threads: position t0 + blockIdx.x of an f16 cache into the planes.
extern "C" __global__ void __launch_bounds__(128) planar_write(unsigned char* k_hi, unsigned char* k_lo, unsigned char* v_hi,
        unsigned char* v_lo, float* v_scale, unsigned int* clipped, const unsigned short* kc, const unsigned short* vc,
        const float* centre, const float* scale, int nkv, int cap, int layer, int dither, int t0) {
    int t = t0 + blockIdx.x, kvh = blockIdx.y, c = threadIdx.x;
    size_t at = (size_t)t * nkv * 128 + kvh * 128 + c;
    pl_store(k_hi, k_lo, v_hi, v_lo, v_scale, clipped, pl_h2f(kc[at]), pl_h2f(vc[at]), centre, scale, kvh, t, cap, layer, dither);
}

// Decode's store, nh + nkv blocks of 128 threads: the query heads normed and rotated in place as
// qk_rope_store does; each KV head's k normed and rotated, then it and its v into the planes at *posp.
extern "C" __global__ void __launch_bounds__(128) planar_qk_put(float* q, float* k, const float* v, const float* qw, const float* kw,
        unsigned char* k_hi, unsigned char* k_lo, unsigned char* v_hi, unsigned char* v_lo, float* v_scale, unsigned int* clipped,
        const float* centre, const float* scale, int nh, int cap, int layer, int dither, const int* posp, float theta, float eps,
        float yfs, float ylo, float yhi, float yms) {
    int pos = *posp, b = blockIdx.x;
    if (b < nh) { head_norm_rope(q + b * 128, (unsigned short*)0, qw, 128, pos, theta, eps, yfs, ylo, yhi, yms); return; }
    int kh = b - nh;
    head_norm_rope(k + kh * 128, (unsigned short*)0, kw, 128, pos, theta, eps, yfs, ylo, yhi, yms);
    __syncthreads();
    pl_store(k_hi, k_lo, v_hi, v_lo, v_scale, clipped, k[kh * 128 + threadIdx.x], v[kh * 128 + threadIdx.x], centre, scale, kh, pos,
             cap, layer, dither);
}

// One (page, KV head), 128 threads: the page table's row, as planar::Planes::page makes it, from the
// positions of the page below len.
__device__ void pl_page(unsigned char* page_k, unsigned char* page_v, float* page_v_scale, const unsigned char* k_hi,
                        const unsigned char* k_lo, const unsigned char* v_hi, const unsigned char* v_lo, const float* v_scale,
                        int cap, int len, int pg, int kvh) {
    __shared__ float pg_red[128];
    int c = threadIdx.x, t0 = pg * 16, t1 = min(t0 + 16, len), pages = (cap + 15) / 16, e = c & 1;
    float ks = 0.0f, vs = 0.0f;
    for (int t = t0; t < t1; t++) {
        size_t at = ((size_t)kvh * cap + t) * 64 + c / 2;
        ks = __fadd_rn(ks, (float)PL_JOIN(k_hi[at], k_lo[at], e));
        vs = __fadd_rn(vs, __fmul_rn((float)PL_JOIN(v_hi[at], v_lo[at], e), v_scale[(size_t)kvh * cap + t]));
    }
    float cnt = (float)(t1 - t0), vm = __fdiv_rn(vs, cnt);
    pg_red[c] = fabsf(vm);
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if (c < o) pg_red[c] = fmaxf(pg_red[c], pg_red[c + o]);
        __syncthreads();
    }
    float peak = pg_red[0], sc = peak > 0.0f ? __fdiv_rn(peak, 127.0f) : 1.0f;
    size_t row = ((size_t)kvh * pages + pg) * 128 + c;
    int none = 0;
    page_k[row] = (unsigned char)(signed char)pl_code(__fdiv_rn(ks, cnt), 0.0f, &none);
    page_v[row] = (unsigned char)(signed char)pl_code(__fdiv_rn(vm, sc), 0.0f, &none);
    if (c == 0) page_v_scale[(size_t)kvh * pages + pg] = sc;
}
// Grid (pages, nkv): pages p0.. of a cache holding len positions.
extern "C" __global__ void __launch_bounds__(128) planar_pages(unsigned char* page_k, unsigned char* page_v, float* page_v_scale,
        const unsigned char* k_hi, const unsigned char* k_lo, const unsigned char* v_hi, const unsigned char* v_lo,
        const float* v_scale, int cap, int len, int p0) {
    pl_page(page_k, page_v, page_v_scale, k_hi, k_lo, v_hi, v_lo, v_scale, cap, len, p0 + blockIdx.x, blockIdx.y);
}
// Grid (1, nkv): the page of the position just decoded, *posp.
extern "C" __global__ void __launch_bounds__(128) planar_page_at(unsigned char* page_k, unsigned char* page_v, float* page_v_scale,
        const unsigned char* k_hi, const unsigned char* k_lo, const unsigned char* v_hi, const unsigned char* v_lo,
        const float* v_scale, int cap, const int* posp) {
    pl_page(page_k, page_v, page_v_scale, k_hi, k_lo, v_hi, v_lo, v_scale, cap, *posp + 1, *posp / 16, blockIdx.y);
}

// attn_stream_h over the planes, both read: one streaming block per (KV head, split), a warp taking
// tiles of 32 positions, a lane a position. A key's 128 codes are 64 bytes of each plane, read 16 at a
// time and joined; the queries in shared are already times K's channel scales, so a score is their dot
// with the codes (less q.centre, which every key shares). A value's codes are scaled by the weight
// times that position's V scale. Partials as attn_stream_h writes them, for attn_stream_combine.
extern "C" __global__ void __launch_bounds__(128) attn_planar(float* part, const float* q, const unsigned char* k_hi,
        const unsigned char* k_lo, const unsigned char* v_hi, const unsigned char* v_lo, const float* v_scale,
        const float* kscale, int nh, int nkv, const int* posp, float scale, int P, int cap) {
    __shared__ __align__(16) float qs[8][128];
    __shared__ __align__(16) float ps[4][ATS_TILE][8];
    __shared__ float wm[4][8], wl[4][8];
    __shared__ float wo[4][8][128];
    int kvh = blockIdx.x, sp = blockIdx.y, G = nh / nkv, n = *posp + blockIdx.z + 1;
    q += (size_t)blockIdx.z * nh * 128;
    part += (size_t)blockIdx.z * nh * P * 130;
    int per = ((n + P - 1) / P + ATS_TILE - 1) / ATS_TILE * ATS_TILE;
    int a = sp * per, b = min(n, a + per);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 8 * 128; i += blockDim.x) {
        int j = i >> 7;
        qs[j][i & 127] = j < G ? q[(size_t)(kvh * G + j) * 128 + (i & 127)] * kscale[kvh * 128 + (i & 127)] : 0.0f;
    }
    __syncthreads();
    float m[8], l[8], o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        m[j] = -3.0e38f;
        l[j] = 0.0f;
#pragma unroll
        for (int x = 0; x < 4; x++) o[j][x] = 0.0f;
    }
    const size_t head = (size_t)kvh * cap;
    for (int t0 = a + w * ATS_TILE; t0 < b; t0 += 4 * ATS_TILE) {
        int t = t0 + lane;
        float s[8];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = 0.0f;
        if (t < b) {
            const uint4* kh = (const uint4*)(k_hi + (head + t) * 64);
            const uint4* kl = (const uint4*)(k_lo + (head + t) * 64);
#pragma unroll 2
            for (int c = 0; c < 4; c++) {
                uint4 uh = kh[c], ul = PL_LOW(kl[c], uh);
                unsigned int wh[4] = {uh.x, uh.y, uh.z, uh.w}, wlo[4] = {ul.x, ul.y, ul.z, ul.w};
#pragma unroll
                for (int x = 0; x < 4; x++) {
                    float k8[8];
#pragma unroll
                    for (int y = 0; y < 8; y++) k8[y] = (float)PL_JOIN(wh[x], wlo[x], y);
                    int base = c * 32 + x * 8;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        float4 qa = *(const float4*)&qs[j][base], qb = *(const float4*)&qs[j][base + 4];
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
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = t < b ? s[j] * scale : -3.0e38f, mt = x;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            float mn = fmaxf(m[j], mt), alpha = LX_EXP(m[j] - mn), p = t < b ? LX_EXP(x - mn) : 0.0f, ls = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            ps[w][lane][j] = t < b ? p * v_scale[head + t] : 0.0f;
            l[j] = fmaf(l[j], alpha, ls);
#pragma unroll
            for (int x2 = 0; x2 < 4; x2++) o[j][x2] *= alpha;
            m[j] = mn;
        }
        __syncwarp();
        int tn = min(ATS_TILE, b - t0);
        for (int r = 0; r < tn; r++) {
            size_t at = (head + t0 + r) * 64 + lane * 2;
            unsigned int h2 = *(const unsigned short*)(v_hi + at), l2 = PL_LOW(*(const unsigned short*)(v_lo + at), h2);
            float v4[4] = {(float)PL_JOIN(h2, l2, 0), (float)PL_JOIN(h2, l2, 1), (float)PL_JOIN(h2, l2, 2), (float)PL_JOIN(h2, l2, 3)};
            float4 pa = *(const float4*)&ps[w][r][0], pb = *(const float4*)&ps[w][r][4];
            float pr[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int x = 0; x < 4; x++) o[j][x] = fmaf(pr[j], v4[x], o[j][x]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (lane == 0) { wm[w][j] = m[j]; wl[w][j] = l[j]; }
#pragma unroll
        for (int x = 0; x < 4; x++) wo[w][j][lane * 4 + x] = o[j][x];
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
// ---- The decode read, coarsely first (WB06; planar_read.rs is the reference) ----
#define NF_TREE(arr, op) \
    __syncthreads(); \
    for (int o_ = blockDim.x / 2; o_ > 0; o_ >>= 1) { if (i < o_) arr[i] = op(arr[i], arr[i + o_]); __syncthreads(); }
__device__ __forceinline__ float nf_add(float a, float b) { return a + b; }
__device__ __forceinline__ int nf_addi(int a, int b) { return a + b; }

// The coarse pass, in attn_planar's blocks: every key's score from K's high plane for the group's
// query heads, kept a page at a time as (the page's best score, its keys' exp below that best).
extern "C" __global__ void __launch_bounds__(128) nf_coarse(float* pg_max, float* pg_sum, const float* q, const unsigned char* k_hi,
        const float* kscale, int nh, int nkv, const int* posp, float scale, int P, int cap, int pages_cap) {
    __shared__ __align__(16) float qs[8][128];
    int kvh = blockIdx.x, sp = blockIdx.y, G = nh / nkv, n = *posp + 1;
    int per = ((n + P - 1) / P + ATS_TILE - 1) / ATS_TILE * ATS_TILE;
    int a = sp * per, b = min(n, a + per);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 8 * 128; i += blockDim.x) {
        int j = i >> 7;
        qs[j][i & 127] = j < G ? q[(size_t)(kvh * G + j) * 128 + (i & 127)] * kscale[kvh * 128 + (i & 127)] : 0.0f;
    }
    __syncthreads();
    const size_t head = (size_t)kvh * cap;
    for (int t0 = a + w * ATS_TILE; t0 < b; t0 += 4 * ATS_TILE) {
        int t = t0 + lane;
        float s[8];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = 0.0f;
        if (t < b) {
            const uint4* kh = (const uint4*)(k_hi + (head + t) * 64);
#pragma unroll 2
            for (int c = 0; c < 4; c++) {
                uint4 uh = kh[c];
                unsigned int wh[4] = {uh.x, uh.y, uh.z, uh.w};
#pragma unroll
                for (int x = 0; x < 4; x++) {
                    float k8[8];
#pragma unroll
                    for (int y = 0; y < 8; y++) k8[y] = (float)pl_join(wh[x], 0x88888888u, y);
                    int base = c * 32 + x * 8;
#pragma unroll
                    for (int j = 0; j < 8; j++)
#pragma unroll
                        for (int y = 0; y < 8; y++) s[j] = fmaf(qs[j][base + y], k8[y], s[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = t < b ? s[j] * scale : -3.0e38f, m = x;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            float es = t < b ? LX_EXP(x - m) : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) es += __shfl_xor_sync(0xffffffffu, es, off);
            if ((lane & 15) == 0 && t < b && j < G) {
                size_t at = (size_t)(kvh * G + j) * pages_cap + (t >> 4);
                pg_max[at] = m;
                pg_sum[at] = es;
            }
        }
    }
}

// One block a query head, 256 threads: each page's mass under the head's best score, then the near
// set as planar_read::near_pages picks it (the fewest pages holding 1 - eps, found as the largest
// mass at which the pages at or above it hold that much; then every page within the guard band of
// it), with the first page and the window. cnt takes heads, pages, near pages, keys, near keys;
// best the head's best coarse score, which mass is taken under.
extern "C" __global__ void __launch_bounds__(256) nf_select(unsigned char* near, float* mass, const float* pg_max, const float* pg_sum,
        const float* q, const float* kscale, unsigned long long* cnt, float* best_out, int nh, int nkv, const int* posp, float scale,
        float eps, int window, int pages_cap) {
    __shared__ float red[256];
    __shared__ int redi[256], redj[256];
    int h = blockIdx.x, i = threadIdx.x, kvh = h / (nh / nkv), n = *posp + 1, pages = (n + 15) >> 4;
    const float* pm = pg_max + (size_t)h * pages_cap;
    const float* ps = pg_sum + (size_t)h * pages_cap;
    float* ms = mass + (size_t)h * pages_cap;
    unsigned char* nr = near + (size_t)h * pages_cap;
    float v = -3.0e38f;
    for (int pg = i; pg < pages; pg += 256) v = fmaxf(v, pm[pg]);
    red[i] = v;
    NF_TREE(red, fmaxf)
    float best = red[0];
    __syncthreads();
    v = 0.0f;
    for (int pg = i; pg < pages; pg += 256) {
        float x = ps[pg] * LX_EXP(pm[pg] - best);
        ms[pg] = x;
        v += x;
    }
    red[i] = v;
    NF_TREE(red, nf_add)
    float total = red[0];
    __syncthreads();
    v = 0.0f;
    for (int c = i; c < 128; c += 256) {
        float x = q[(size_t)h * 128 + c] * kscale[kvh * 128 + c] * scale;
        v = x * x;
    }
    red[i] = v;
    NF_TREE(red, nf_add)
    float guard = expf(3.0f * sqrtf(21.25f * red[0])), target = (1.0f - eps) * total;
    __syncthreads();
    unsigned int lo = 0u, hi = 0x7f800000u;
    while (hi - lo > 1u) {
        unsigned int mid = lo + (hi - lo) / 2u;
        float tau = __uint_as_float(mid);
        v = 0.0f;
        for (int pg = i; pg < pages; pg += 256) if (ms[pg] >= tau) v += ms[pg];
        red[i] = v;
        NF_TREE(red, nf_add)
        bool holds = red[0] >= target;
        __syncthreads();
        if (holds) lo = mid; else hi = mid;
    }
    float tau = __uint_as_float(lo);
    int c1 = 0, c2 = 0, from = max(n - window, 0);
    for (int pg = i; pg < pages; pg += 256) {
        bool f = (ms[pg] > 0.0f && ms[pg] * guard >= tau) || pg == 0 || (pg + 1) * 16 > from;
        nr[pg] = f ? 1 : 0;
        if (f) { c1 += 1; c2 += min((pg + 1) * 16, n) - pg * 16; }
    }
    redi[i] = c1;
    redj[i] = c2;
    NF_TREE(redi, nf_addi)
    NF_TREE(redj, nf_addi)
    if (i == 0) {
        best_out[h] = best;
        atomicAdd(cnt + 0, 1ull);
        atomicAdd(cnt + 1, (unsigned long long)pages);
        atomicAdd(cnt + 2, (unsigned long long)redi[0]);
        atomicAdd(cnt + 3, (unsigned long long)n);
        atomicAdd(cnt + 4, (unsigned long long)redj[0]);
    }
}

// attn_planar with the near set: a key of a head's near page is scored and read from both planes,
// any other from the high planes alone (mode 0). Mode 2 leaves a far key out, for nf_far to add its
// page as one term (WB07). Modes 1 and 3 are the audit's: 1 scores every key from both planes and
// takes a key's value to be its near flag, so a head's output is the true weight its near set holds;
// 3 is mode 0 with every key's value from both planes. A head's entries sit S apart in part.
extern "C" __global__ void __launch_bounds__(128) attn_planar_nf(float* part, const float* q, const unsigned char* k_hi,
        const unsigned char* k_lo, const unsigned char* v_hi, const unsigned char* v_lo, const float* v_scale,
        const float* kscale, const unsigned char* near, int nh, int nkv, const int* posp, float scale, int P, int cap,
        int pages_cap, int mode, int S) {
    __shared__ __align__(16) float qs[8][128];
    __shared__ __align__(16) float ps[4][ATS_TILE][8];
    __shared__ float wm[4][8], wl[4][8];
    __shared__ float wo[4][8][128];
    __shared__ unsigned char fl[4][ATS_TILE];
    int kvh = blockIdx.x, sp = blockIdx.y, G = nh / nkv, n = *posp + 1;
    int per = ((n + P - 1) / P + ATS_TILE - 1) / ATS_TILE * ATS_TILE;
    int a = sp * per, b = min(n, a + per);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 8 * 128; i += blockDim.x) {
        int j = i >> 7;
        qs[j][i & 127] = j < G ? q[(size_t)(kvh * G + j) * 128 + (i & 127)] * kscale[kvh * 128 + (i & 127)] : 0.0f;
    }
    __syncthreads();
    float m[8], l[8], o[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        m[j] = -3.0e38f;
        l[j] = 0.0f;
#pragma unroll
        for (int x = 0; x < 4; x++) o[j][x] = 0.0f;
    }
    const size_t head = (size_t)kvh * cap;
    for (int t0 = a + w * ATS_TILE; t0 < b; t0 += 4 * ATS_TILE) {
        int t = t0 + lane;
        unsigned int nb = 0u;
        if (t < b)
            for (int j = 0; j < G; j++) nb |= near[(size_t)(kvh * G + j) * pages_cap + (t >> 4)] ? (1u << j) : 0u;
        unsigned int kb = mode == 1 ? 0xffu : nb, ib = mode == 2 ? nb : 0xffu, vb = mode == 3 ? 0xffu : nb;
        fl[w][lane] = (unsigned char)vb;
        float s[8];
#pragma unroll
        for (int j = 0; j < 8; j++) s[j] = 0.0f;
        if (t < b && ib) {
            const uint4* kh = (const uint4*)(k_hi + (head + t) * 64);
            const uint4* kl = (const uint4*)(k_lo + (head + t) * 64);
            for (int c = 0; c < 4; c++) {
                uint4 uh = kh[c], ul = uh;
                if (kb) ul = PL_LOW(kl[c], uh);
                unsigned int wh[4] = {uh.x, uh.y, uh.z, uh.w}, wlo[4] = {ul.x, ul.y, ul.z, ul.w};
#pragma unroll
                for (int x = 0; x < 4; x++) {
                    float kf[8], kc[8];
#pragma unroll
                    for (int y = 0; y < 8; y++) {
                        kf[y] = (float)PL_JOIN(wh[x], wlo[x], y);
                        kc[y] = (float)pl_join(wh[x], 0x88888888u, y);
                    }
                    int base = c * 32 + x * 8;
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        bool f = (kb >> j) & 1u;
#pragma unroll
                        for (int y = 0; y < 8; y++) s[j] = fmaf(qs[j][base + y], f ? kf[y] : kc[y], s[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            bool in = t < b && ((ib >> j) & 1u);
            float x = in ? s[j] * scale : -3.0e38f, mt = x;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            float mn = fmaxf(m[j], mt), alpha = LX_EXP(m[j] - mn), p = in ? LX_EXP(x - mn) : 0.0f, ls = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            ps[w][lane][j] = in ? (mode == 1 ? p : p * v_scale[head + t]) : 0.0f;
            l[j] = fmaf(l[j], alpha, ls);
#pragma unroll
            for (int x2 = 0; x2 < 4; x2++) o[j][x2] *= alpha;
            m[j] = mn;
        }
        __syncwarp();
        int tn = min(ATS_TILE, b - t0);
        for (int r = 0; r < tn; r++) {
            unsigned int rb = fl[w][r];
            float vf[4], vc[4];
            if (mode == 1) {
#pragma unroll
                for (int x = 0; x < 4; x++) { vf[x] = 1.0f; vc[x] = 0.0f; }
            } else {
                size_t at = (head + t0 + r) * 64 + lane * 2;
                unsigned int h2 = *(const unsigned short*)(v_hi + at), l2 = h2;
                if (rb) l2 = PL_LOW(*(const unsigned short*)(v_lo + at), h2);
#pragma unroll
                for (int x = 0; x < 4; x++) {
                    vf[x] = (float)PL_JOIN(h2, l2, x);
                    vc[x] = (float)pl_join(h2, 0x88888888u, x);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float pr = ps[w][r][j];
                bool f = (rb >> j) & 1u;
#pragma unroll
                for (int x = 0; x < 4; x++) o[j][x] = fmaf(pr, f ? vf[x] : vc[x], o[j][x]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (lane == 0) { wm[w][j] = m[j]; wl[w][j] = l[j]; }
#pragma unroll
        for (int x = 0; x < 4; x++) wo[w][j][lane * 4 + x] = o[j][x];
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
        float* p = part + ((size_t)(kvh * G + j) * S + sp) * 130;
        p[2 + d] = num;
        if (d == 0) { p[0] = M; p[1] = den; }
    }
}

// Each far page of a query head as one term (WB07): its mass from the coarse pass times its mean
// value from the page table. A block takes a KV head's group of query heads (at most 8) over one of
// gridDim.y runs of the pages, into each head's last gridDim.y entries of part for
// attn_stream_combine; a run past the last page weighs 0. A thread a page weighs up to 128 of the
// run's pages for every head of the group at once (a near page weighs 0), so each value row is read
// once for the group and its loads depend on nothing but the shared weights.
extern "C" __global__ void __launch_bounds__(128) nf_far(float* part, const unsigned char* near, const float* mass, const float* best,
        const unsigned char* page_v, const float* page_v_scale, int nh, int nkv, const int* posp, int pages_cap, int S) {
    __shared__ float w[8][128], red[128];
    int kvh = blockIdx.x, G = nh / nkv, d = threadIdx.x, i = d, pages = (*posp + 16) >> 4;
    int run = (pages + gridDim.y - 1) / gridDim.y, p0 = blockIdx.y * run, p1 = min(pages, p0 + run);
    const float* sc = page_v_scale + (size_t)kvh * pages_cap;
    const unsigned char* pv = page_v + (size_t)kvh * pages_cap * 128 + d;
    float num[8], den[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) { num[g] = 0.0f; den[g] = 0.0f; }
    for (int c = p0; c < p1; c += 128) {
        int n = min(128, p1 - c), pg = c + i;
        float s = i < n ? sc[pg] : 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            size_t at = (size_t)(kvh * G + g) * pages_cap + pg;
            float m = g < G && i < n && !near[at] ? mass[at] : 0.0f;
            den[g] += m;
            w[g][i] = m * s;
        }
        __syncthreads();
        #pragma unroll 4
        for (int j = 0; j < n; j++) {
            float v = (float)(signed char)pv[(size_t)(c + j) * 128];
            #pragma unroll
            for (int g = 0; g < 8; g++) num[g] = fmaf(w[g][j], v, num[g]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        if (g >= G) break;
        int h = kvh * G + g;
        red[i] = den[g];
        NF_TREE(red, nf_add)
        float* p = part + ((size_t)h * S + S - gridDim.y + blockIdx.y) * 130;
        p[2 + d] = num[g];
        if (d == 0) { p[0] = best[h]; p[1] = red[0]; }
    }
}
// The audit of one read, a block a query head: its output `a` against the full int8 read's `b`, and
// the true weight of its near set (`mass`, mode 1's output). cnt 5.. takes reads audited, near sets
// under 1 - eps and outputs over 2e-2 of b's largest; stat the least near mass and largest error.
// With far pages, `far` is mode 3's output, the same read with each far key's own value: the
// difference over a's norm is the page terms' error, one sample a read, counted in cnt[8].
extern "C" __global__ void __launch_bounds__(128) nf_audit(unsigned long long* cnt, unsigned int* stat, const float* a, const float* b,
        const float* mass, const float* far, float* samples, int sample_cap, int with_far, int nh, float eps) {
    __shared__ float red[128], top[128];
    int h = blockIdx.x, i = threadIdx.x;
    red[i] = fabsf(a[h * 128 + i] - b[h * 128 + i]);
    top[i] = fabsf(b[h * 128 + i]);
    NF_TREE(red, fmaxf)
    NF_TREE(top, fmaxf)
    float rel = red[0] / fmaxf(top[0], 1.0e-37f);
    __syncthreads();
    float df = with_far ? a[h * 128 + i] - far[h * 128 + i] : 0.0f;
    red[i] = df * df;
    top[i] = a[h * 128 + i] * a[h * 128 + i];
    NF_TREE(red, nf_add)
    NF_TREE(top, nf_add)
    if (i == 0) {
        float nm = fmaxf(mass[h * 128], 0.0f);
        atomicAdd(cnt + 5, 1ull);
        if (nm < 1.0f - eps) atomicAdd(cnt + 6, 1ull);
        if (rel > 2.0e-2f) atomicAdd(cnt + 7, 1ull);
        atomicMin(stat + 0, __float_as_uint(nm));
        atomicMax(stat + 1, __float_as_uint(rel));
        if (with_far) {
            unsigned long long k = atomicAdd(cnt + 8, 1ull);
            if (k < (unsigned long long)sample_cap) samples[k] = sqrtf(red[0]) / fmaxf(sqrtf(top[0]), 1.0e-37f);
        }
    }
}
"#;

/// Both planes read: a code is its high and low nibbles joined.
const JOIN: &str = "#define PL_JOIN(hi, lo, e) pl_join(hi, lo, e)\n#define PL_LOW(lo, hi) (lo)\n";
/// The low planes freed (WB05's fallback): a code is its high nibble over a middle low one, as
/// `planar::coarse` reads it, and no kernel reads or writes a low plane.
const JOIN_HI: &str = "#define PL_HI_ONLY 1\n#define PL_JOIN(hi, lo, e) pl_join(hi, 0x88888888u, e)\n#define PL_LOW(lo, hi) (hi)\n";

/// The planar kernels, loaded once a run's cache goes planar.
pub(super) struct Kern {
    fit: CudaFunction,
    write: CudaFunction,
    qk_put: CudaFunction,
    pages: CudaFunction,
    page_at: CudaFunction,
    attn: CudaFunction,
    combine: CudaFunction,
    nf_coarse: CudaFunction,
    nf_select: CudaFunction,
    attn_nf: CudaFunction,
    nf_far: CudaFunction,
    nf_audit: CudaFunction,
}

impl Kern {
    /// Compiled with `KERNELS`, strict or with warp's arithmetic (`fast`), through the kernel cache;
    /// with `low`, reading both planes, else the high planes alone.
    pub(super) fn load(ctx: &Arc<CudaContext>, fast: bool, low: bool) -> Result<Kern, String> {
        let dir = crate::kernel_cache::dir(|k| std::env::var(k).ok());
        let mut tally = super::KernelTally::default();
        let src = format!("{}{}{KERNELS}{SRC}", if fast { FAST_MATH } else { "" }, if low { JOIN } else { JOIN_HI });
        let name = match (fast, low) {
            (true, true) => "planar.fast",
            (false, true) => "planar.strict",
            (true, false) => "planar.hi.fast",
            (false, false) => "planar.hi.strict",
        };
        let m = load_module_cached(ctx, dir.as_deref(), name, "planar kernel", &src, None, &mut tally)?;
        let k = |name: &str| m.load_function(name).map_err(|err| format!("GPU: kernel {name}: {err}"));
        Ok(Kern { fit: k("planar_fit")?, write: k("planar_write")?, qk_put: k("planar_qk_put")?, pages: k("planar_pages")?, page_at: k("planar_page_at")?, attn: k("attn_planar")?, combine: k("attn_stream_combine")?, nf_coarse: k("nf_coarse")?, nf_select: k("nf_select")?, attn_nf: k("attn_planar_nf")?, nf_far: k("nf_far")?, nf_audit: k("nf_audit")? })
    }
}

/// One layer's planar cache on the card, for `cap` positions.
pub(super) struct Layer {
    k_hi: CudaSlice<u8>,
    k_lo: CudaSlice<u8>,
    v_hi: CudaSlice<u8>,
    v_lo: CudaSlice<u8>,
    v_scale: CudaSlice<f32>,
    centre: CudaSlice<f32>,
    scale: CudaSlice<f32>,
    page_k: CudaSlice<u8>,
    page_v: CudaSlice<u8>,
    page_v_scale: CudaSlice<f32>,
    clipped: CudaSlice<u32>,
}

impl Layer {
    fn alloc(stream: &Arc<CudaStream>, cap: usize, nkv: usize) -> Result<Layer, String> {
        let b = |n: usize| stream.alloc_zeros::<u8>(n.max(1)).map_err(e("alloc planar cache"));
        let f = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(e("alloc planar cache"));
        let (plane, pages) = (nkv * cap * 64, cap.div_ceil(PAGE));
        Ok(Layer {
            k_hi: b(plane)?, k_lo: b(plane)?, v_hi: b(plane)?, v_lo: b(plane)?,
            v_scale: f(nkv * cap)?, centre: f(nkv * 128)?, scale: f(nkv * 128)?,
            page_k: b(nkv * pages * 128)?, page_v: b(nkv * pages * 128)?, page_v_scale: f(nkv * pages)?,
            clipped: stream.alloc_zeros::<u32>(1).map_err(e("alloc planar cache"))?,
        })
    }

    /// Free the low planes; the kernels that read this layer from here on are the high-plane ones.
    fn drop_low(&mut self, stream: &Arc<CudaStream>) -> Result<u64, String> {
        let freed = (self.k_lo.len() + self.v_lo.len()) as u64;
        self.k_lo = stream.alloc_zeros::<u8>(1).map_err(e("alloc planar cache"))?;
        self.v_lo = stream.alloc_zeros::<u8>(1).map_err(e("alloc planar cache"))?;
        Ok(freed)
    }

    fn bytes(&self) -> u64 {
        (2 * self.k_hi.len() + self.k_lo.len() + self.v_lo.len() + 4 * self.v_scale.len() + self.page_k.len() + self.page_v.len() + 4 * self.page_v_scale.len()) as u64
    }

    /// Fit K's centre and scales to positions `0..n` of the f16 cache `kc`, then write those positions
    /// of `kc` and `vc` into the planes and their pages into the page table.
    #[allow(clippy::too_many_arguments)]
    fn write(&mut self, stream: &Arc<CudaStream>, kern: &Kern, kc: &CudaSlice<u16>, vc: &CudaSlice<u16>, n: usize, cap: usize, nkv: usize, li: usize, dither: bool) -> Result<(), String> {
        let (kvd, ni, capi, nkvi) = ((nkv * 128) as i32, n as i32, cap as i32, nkv as i32);
        let fit = LaunchConfig { grid_dim: (kvd as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut peaks = stream.alloc_zeros::<f32>(kvd as usize).map_err(e("alloc planar fit"))?;
        let mut b = stream.launch_builder(&kern.fit);
        b.arg(&mut self.centre).arg(kc).arg(&peaks).arg(&ni).arg(&kvd).arg(&0i32);
        // SAFETY: kc holds at least n positions of kvd halves; centre holds kvd floats.
        unsafe { b.launch(fit) }.map_err(e("planar_fit"))?;
        let mut b = stream.launch_builder(&kern.fit);
        b.arg(&mut peaks).arg(kc).arg(&self.centre).arg(&ni).arg(&kvd).arg(&1i32);
        // SAFETY: as above; peaks and centre hold kvd floats each.
        unsafe { b.launch(fit) }.map_err(e("planar_fit"))?;
        let mut host = vec![0.0f32; kvd as usize];
        stream.memcpy_dtoh(&peaks, &mut host).map_err(e("download planar fit"))?;
        stream.synchronize().map_err(e("sync"))?;
        host.iter_mut().for_each(|p| *p = if *p > 0.0 { *p / crate::planar::CODE_MAX } else { 1.0 });
        stream.memcpy_htod(&host, &mut self.scale).map_err(e("upload planar scales"))?;
        let (layer, dith) = (li as i32, dither as i32);
        let cfg = LaunchConfig { grid_dim: (n as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.write);
        b.arg(&mut self.k_hi).arg(&mut self.k_lo).arg(&mut self.v_hi).arg(&mut self.v_lo).arg(&mut self.v_scale).arg(&mut self.clipped);
        b.arg(kc).arg(vc).arg(&self.centre).arg(&self.scale).arg(&nkvi).arg(&capi).arg(&layer).arg(&dith).arg(&0i32);
        // SAFETY: the planes hold nkv*cap*64 bytes and n <= cap; kc and vc hold n positions of kvd.
        unsafe { b.launch(cfg) }.map_err(e("planar_write"))?;
        let cfg = LaunchConfig { grid_dim: (n.div_ceil(PAGE) as u32, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.pages);
        b.arg(&mut self.page_k).arg(&mut self.page_v).arg(&mut self.page_v_scale);
        b.arg(&self.k_hi).arg(&self.k_lo).arg(&self.v_hi).arg(&self.v_lo).arg(&self.v_scale).arg(&capi).arg(&ni).arg(&0i32);
        // SAFETY: the page table holds ceil(cap/16) rows of 128 a head; the planes as above.
        unsafe { b.launch(cfg) }.map_err(e("planar_pages"))?;
        Ok(())
    }
}

/// The decode read's scratch and counters on the card (WB06, WB07), shared by every layer.
pub(super) struct ReadDev {
    level: u8,
    audit: bool,
    pages_cap: usize,
    /// Splits of one attention pass; a head's partials are FAR_RUNS more, its far pages' terms.
    ps: usize,
    part: CudaSlice<f32>,
    pg_max: CudaSlice<f32>,
    pg_sum: CudaSlice<f32>,
    mass: CudaSlice<f32>,
    best: CudaSlice<f32>,
    near: CudaSlice<u8>,
    /// heads, pages, near pages, keys, near keys, reads audited, near sets low, outputs over, far samples.
    cnt: CudaSlice<u64>,
    /// The least near mass and the largest output error audited, as f32 bits.
    stat: CudaSlice<u32>,
    att_full: CudaSlice<f32>,
    att_mass: CudaSlice<f32>,
    att_far: CudaSlice<f32>,
    /// Each audited read's far term error (WB07), the first FAR_SAMPLES of them.
    samples: CudaSlice<f32>,
}

/// The highest warp level whose decode read gears the card runs.
pub(super) const READ_TO: u8 = 6;
const FAR_SAMPLES: usize = 1 << 20;
/// The runs nf_far splits a query head's pages into, a block each.
const FAR_RUNS: usize = 32;

impl ReadDev {
    fn alloc(stream: &Arc<CudaStream>, level: u8, audit: bool, cap: usize, nh: usize, ps: usize) -> Result<ReadDev, String> {
        let pages_cap = cap.div_ceil(PAGE);
        let f = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(e("alloc decode read"));
        let far = crate::planar_read::Read::at(level, usize::MAX).is_some_and(|r| r.far_pages);
        Ok(ReadDev {
            level,
            audit,
            pages_cap,
            ps,
            part: f(nh * (ps + FAR_RUNS) * 130)?,
            pg_max: f(nh * pages_cap)?,
            pg_sum: f(nh * pages_cap)?,
            mass: f(nh * pages_cap)?,
            best: f(nh)?,
            near: stream.alloc_zeros::<u8>(nh * pages_cap).map_err(e("alloc decode read"))?,
            cnt: stream.alloc_zeros::<u64>(9).map_err(e("alloc decode read"))?,
            stat: stream.clone_htod(&[f32::INFINITY.to_bits(), 0u32]).map_err(e("alloc decode read"))?,
            att_full: f(nh * 128)?,
            att_mass: f(nh * 128)?,
            att_far: f(nh * 128)?,
            samples: f(if audit && far { FAR_SAMPLES } else { 1 })?,
        })
    }

    /// What the reads so far did, as `planar_read::Tally` counts them.
    fn tally(&self, stream: &Arc<CudaStream>) -> Result<crate::planar_read::Tally, String> {
        let (mut c, mut s) = ([0u64; 9], [0u32; 2]);
        stream.memcpy_dtoh(&self.cnt, &mut c).map_err(e("download decode read"))?;
        stream.memcpy_dtoh(&self.stat, &mut s).map_err(e("download decode read"))?;
        let mut far_err = vec![0.0f32; (c[8] as usize).min(self.samples.len())];
        if !far_err.is_empty() {
            stream.memcpy_dtoh(&self.samples.slice(..far_err.len()), &mut far_err).map_err(e("download decode read"))?;
        }
        stream.synchronize().map_err(e("sync"))?;
        let far = crate::planar_read::Read::at(self.level, usize::MAX).is_some_and(|r| r.far_pages);
        Ok(crate::planar_read::Tally {
            heads: c[0],
            pages: c[1],
            opened: c[1],
            near: c[2],
            // The high plane of K for every key; K's low plane and both of V for a near key; then a
            // far page's row of the page table, or V's high plane for each far key.
            bytes: c[3] * 64 + c[4] * 192 + if far { (c[1] - c[2]) * 128 } else { (c[3] - c[4]) * 64 },
            audited: c[5],
            near_mass_low: c[6],
            near_mass_min: if c[5] > 0 { f32::from_bits(s[0]) } else { 0.0 },
            out_err_over: c[7],
            out_err_max: f32::from_bits(s[1]),
            far_err,
            ..Default::default()
        })
    }
}

/// The launch shapes and sizes one read's kernels share.
struct ReadShape {
    nh: i32,
    nkv: i32,
    capi: i32,
    pc: i32,
    ps: i32,
    scale: f32,
}

/// Queue nf_far: each query head's far pages in FAR_RUNS runs, from their masses and the head's best
/// score, into the last FAR_RUNS of the head's `s` entries of `part`.
#[allow(clippy::too_many_arguments)]
fn far_terms(stream: &Arc<CudaStream>, kern: &Kern, part: &mut CudaSlice<f32>, near: &CudaSlice<u8>, (mass, best): (&CudaSlice<f32>, &CudaSlice<f32>), page: (&CudaSlice<u8>, &CudaSlice<f32>), sh: &ReadShape, p: &CudaSlice<i32>, s: i32) -> Result<(), String> {
    let runs = LaunchConfig { grid_dim: (sh.nkv as u32, FAR_RUNS as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let mut b = stream.launch_builder(&kern.nf_far);
    b.arg(&mut *part).arg(near).arg(mass).arg(best).arg(page.0).arg(page.1).arg(&sh.nh).arg(&sh.nkv).arg(p).arg(&sh.pc).arg(&s);
    // SAFETY: part holds nh*s entries of 130 and s >= FAR_RUNS; near and mass hold nh rows of pc, best
    // nh, the page table nkv rows of pc pages; the position is below pc*16; nh/nkv <= 8 was checked.
    unsafe { b.launch(runs) }.map_err(e("nf_far"))?;
    Ok(())
}

/// Queue attn_planar_nf in `mode` over `pl` and the combine of its partials into `out`; `far` adds
/// each far page's one term before the combine.
#[allow(clippy::too_many_arguments)]
fn attend_nf(stream: &Arc<CudaStream>, kern: &Kern, pl: &Layer, sh: &ReadShape, part: &mut CudaSlice<f32>, near: &CudaSlice<u8>, far: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>, q: &CudaSlice<f32>, p: &CudaSlice<i32>, mode: i32, out: &mut CudaSlice<f32>) -> Result<(), String> {
    let s = sh.ps + if far.is_some() { FAR_RUNS as i32 } else { 0 };
    let blocks = LaunchConfig { grid_dim: (sh.nkv as u32, sh.ps as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let heads = LaunchConfig { grid_dim: (sh.nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let mut b = stream.launch_builder(&kern.attn_nf);
    b.arg(&mut *part).arg(q).arg(&pl.k_hi).arg(&pl.k_lo).arg(&pl.v_hi).arg(&pl.v_lo).arg(&pl.v_scale).arg(&pl.scale).arg(near);
    b.arg(&sh.nh).arg(&sh.nkv).arg(p).arg(&sh.scale).arg(&sh.ps).arg(&sh.capi).arg(&sh.pc).arg(&mode).arg(&s);
    // SAFETY: part holds nh*(ps+FAR_RUNS) entries of 130; the planes hold cap positions and the
    // position is below cap; near holds nh rows of ceil(cap/16) flags.
    unsafe { b.launch(blocks) }.map_err(e("attn_planar_nf"))?;
    if let Some((mass, best)) = far {
        far_terms(stream, kern, part, near, (mass, best), (&pl.page_v, &pl.page_v_scale), sh, p, s)?;
    }
    let mut b = stream.launch_builder(&kern.combine);
    b.arg(&mut *out).arg(&*part).arg(&s).arg(&0i32);
    // SAFETY: part holds nh*s entries, every one written above; out holds nh*128 floats.
    unsafe { b.launch(heads) }.map_err(e("attn_stream_combine"))?;
    Ok(())
}

/// Queue one decode read of layer `pl` with `r`'s gears into `att`, as `planar_read::Planes::read`
/// makes it: the coarse pass, the near set, then attention with the near set at full int8 and each
/// far page as one term where `r` asks. Audited, the full int8 read, the near set's true mass and
/// the far keys' own values are queued after it and compared.
#[allow(clippy::too_many_arguments)]
fn read_on(stream: &Arc<CudaStream>, kern: &Kern, pl: &Layer, rd: &mut ReadDev, r: &crate::planar_read::Read, q: &CudaSlice<f32>, att: &mut CudaSlice<f32>, p: &CudaSlice<i32>, shape: (i32, i32, i32)) -> Result<(), String> {
    let (nh, nkv, capi) = shape;
    let sh = ReadShape { nh, nkv, capi, pc: rd.pages_cap as i32, ps: rd.ps as i32, scale: 1.0f32 / 128f32.sqrt() };
    let window = r.window as i32;
    let blocks = LaunchConfig { grid_dim: (nkv as u32, sh.ps as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let heads = |threads: u32| LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
    let mut b = stream.launch_builder(&kern.nf_coarse);
    b.arg(&mut rd.pg_max).arg(&mut rd.pg_sum).arg(q).arg(&pl.k_hi).arg(&pl.scale).arg(&nh).arg(&nkv).arg(p).arg(&sh.scale).arg(&sh.ps).arg(&capi).arg(&sh.pc);
    // SAFETY: the page buffers hold nh rows of ceil(cap/16); the planes hold cap positions and the position is below cap.
    unsafe { b.launch(blocks) }.map_err(e("nf_coarse"))?;
    let mut b = stream.launch_builder(&kern.nf_select);
    b.arg(&mut rd.near).arg(&mut rd.mass).arg(&rd.pg_max).arg(&rd.pg_sum).arg(q).arg(&pl.scale).arg(&mut rd.cnt).arg(&mut rd.best);
    b.arg(&nh).arg(&nkv).arg(p).arg(&sh.scale).arg(&r.eps).arg(&window).arg(&sh.pc);
    // SAFETY: as above; cnt holds 9 counters, best nh floats.
    unsafe { b.launch(heads(256)) }.map_err(e("nf_select"))?;
    let far = r.far_pages.then_some((&rd.mass, &rd.best));
    attend_nf(stream, kern, pl, &sh, &mut rd.part, &rd.near, far, q, p, if r.far_pages { 2 } else { 0 }, att)?;
    if rd.audit {
        attend_nf(stream, kern, pl, &sh, &mut rd.part, &rd.near, None, q, p, 1, &mut rd.att_mass)?;
        if r.far_pages {
            attend_nf(stream, kern, pl, &sh, &mut rd.part, &rd.near, None, q, p, 3, &mut rd.att_far)?;
        }
        let mut b = stream.launch_builder(&kern.attn);
        b.arg(&mut rd.part).arg(q).arg(&pl.k_hi).arg(&pl.k_lo).arg(&pl.v_hi).arg(&pl.v_lo).arg(&pl.v_scale).arg(&pl.scale);
        b.arg(&nh).arg(&nkv).arg(p).arg(&sh.scale).arg(&sh.ps).arg(&capi);
        // SAFETY: part holds nh*ps entries of 130 and more; the planes as above.
        unsafe { b.launch(blocks) }.map_err(e("attn_planar"))?;
        let mut b = stream.launch_builder(&kern.combine);
        b.arg(&mut rd.att_full).arg(&rd.part).arg(&sh.ps).arg(&0i32);
        // SAFETY: part holds nh*ps entries; att_full nh*128 floats.
        unsafe { b.launch(heads(128)) }.map_err(e("attn_stream_combine"))?;
        let (cap_s, with_far) = (rd.samples.len() as i32, r.far_pages as i32);
        let mut b = stream.launch_builder(&kern.nf_audit);
        b.arg(&mut rd.cnt).arg(&mut rd.stat).arg(&*att).arg(&rd.att_full).arg(&rd.att_mass).arg(&rd.att_far).arg(&mut rd.samples).arg(&cap_s).arg(&with_far).arg(&nh).arg(&r.eps);
        // SAFETY: each output holds nh*128 floats; cnt 9 counters, stat 2 words, samples cap_s floats.
        unsafe { b.launch(heads(128)) }.map_err(e("nf_audit"))?;
    }
    Ok(())
}

/// A run's planar cache on the card: every placed layer's planes, and the kernels that read them.
pub(super) struct Dev {
    kern: Kern,
    layers: Vec<Layer>,
    dither: bool,
    cap: usize,
    /// The decode read's gears, where the run's level asks for any.
    read: Option<ReadDev>,
}

impl Dev {
    /// Queue one decode step's store and attention for layer `li` at the position `p` holds: q and k
    /// normed and rotated in place, the position into the planes and its page, then attention over
    /// both planes into `att`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(&mut self, gpu: &Gpu, li: usize, l: &DevLayer, q: &mut CudaSlice<f32>, k: &mut CudaSlice<f32>, v: &CudaSlice<f32>, att: &mut CudaSlice<f32>, part: &mut CudaSlice<f32>, p: &CudaSlice<i32>) -> Result<(), String> {
        let c = &gpu.cfg;
        let (nh, nkv, capi, layer, dith) = (c.n_head as i32, c.n_kv as i32, self.cap as i32, li as i32, self.dither as i32);
        let yarn = yarn_args(c.yarn.as_ref());
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let ps = sm_count().map_or(1, |sms| stream_splits(sms, self.cap)) as i32;
        let (pl, kern, stream) = (&mut self.layers[li], &self.kern, &gpu.stream);
        let cfg = LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.qk_put);
        b.arg(&mut *q).arg(&mut *k).arg(v).arg(&l.q_norm).arg(&l.k_norm);
        b.arg(&mut pl.k_hi).arg(&mut pl.k_lo).arg(&mut pl.v_hi).arg(&mut pl.v_lo).arg(&mut pl.v_scale).arg(&mut pl.clipped);
        b.arg(&pl.centre).arg(&pl.scale).arg(&nh).arg(&capi).arg(&layer).arg(&dith).arg(p).arg(&c.rope_theta).arg(&c.eps);
        b.arg(&yarn.0).arg(&yarn.1).arg(&yarn.2).arg(&yarn.3);
        // SAFETY: q holds nh*128 floats, k and v nkv*128, each norm 128; the planes hold cap positions
        // and the position is below cap; heads of 128 were checked when the cache went planar.
        unsafe { b.launch(cfg) }.map_err(e("planar_qk_put"))?;
        let cfg = LaunchConfig { grid_dim: (1, nkv as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.page_at);
        b.arg(&mut pl.page_k).arg(&mut pl.page_v).arg(&mut pl.page_v_scale);
        b.arg(&pl.k_hi).arg(&pl.k_lo).arg(&pl.v_hi).arg(&pl.v_lo).arg(&pl.v_scale).arg(&capi).arg(p);
        // SAFETY: the page table holds the position's page; the planes as above.
        unsafe { b.launch(cfg) }.map_err(e("planar_page_at"))?;
        if let Some((rd, gears)) = self.read.as_mut().and_then(|rd| crate::planar_read::Read::at(rd.level, li).map(|g| (rd, g))) {
            return read_on(stream, kern, pl, rd, &gears, q, att, p, (nh, nkv, capi));
        }
        let cfg = LaunchConfig { grid_dim: (nkv as u32, ps as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.attn);
        b.arg(&mut *part).arg(&*q).arg(&pl.k_hi).arg(&pl.k_lo).arg(&pl.v_hi).arg(&pl.v_lo).arg(&pl.v_scale).arg(&pl.scale);
        b.arg(&nh).arg(&nkv).arg(p).arg(&scale).arg(&ps).arg(&capi);
        // SAFETY: part holds nh*att_runs(cap) >= nh*ps entries of 130; nh/nkv <= 8 was checked.
        unsafe { b.launch(cfg) }.map_err(e("attn_planar"))?;
        let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&kern.combine);
        b.arg(&mut *att).arg(&*part).arg(&ps).arg(&0i32);
        // SAFETY: part holds nh*ps entries, every one written above; att holds nh*128 floats.
        unsafe { b.launch(cfg) }.map_err(e("attn_stream_combine"))?;
        Ok(())
    }
}

impl Gpu {
    /// Whether `make_planar` writes planes on this card for a cache that is f16 (`kv16`) under
    /// `gears`: heads of 128, at most 8 query heads to a KV head, layers placed, no rotation.
    fn planar_shape(&self, kv16: bool, gears: Gears) -> bool {
        let c = &self.cfg;
        kv16 && c.head_dim == 128 && c.n_kv > 0 && c.n_head.is_multiple_of(c.n_kv) && c.n_head / c.n_kv <= 8 && !gears.rotate && !self.layers.is_empty()
    }

    /// Whether a prompt's cache, once read, would be rewritten planar by `make_planar` under `gears`:
    /// what `prompt_done` is told, so it leaves alone a cache the planes are about to replace.
    pub fn planar_takes(&self, gears: Gears) -> bool {
        self.state.lock().unwrap().as_ref().is_some_and(|st| self.planar_shape(st.kv16, gears))
    }

    /// WB04 on the card: rewrite positions `0..n` of every placed layer's f16 cache as the planar
    /// int8 cache, layer by layer, freeing each layer's f16 cache as its planes are written; decode
    /// then stores into and attends from the planes. None where the gear is absent: an f32 cache,
    /// heads other than 128, more than 8 query heads to a KV head, or `gears.rotate`, which the card
    /// has no kernel for. With `hash`, `Made::hash` covers every byte written (it is downloaded).
    pub fn make_planar(&self, n: usize, gears: Gears, hash: bool) -> Result<Option<Made>, String> {
        let c = &self.cfg;
        let mut guard = self.state.lock().unwrap();
        let st = guard.as_mut().ok_or("GPU: planar cache before begin")?;
        if !self.planar_shape(st.kv16, gears) || n == 0 {
            return Ok(None);
        }
        // BS-14: the planes are written from the whole f16 cache, so what the prompt's end packed
        // and freed is mapped and unpacked first.
        self.ensure_f16(st, 0)?;
        let kern = Kern::load(self.stream.context(), self.fast_math, true)?;
        let (cap, nkv) = (st.cap, c.n_kv);
        let mut made = Made { positions: n, ..Default::default() };
        let mut layers = Vec::with_capacity(self.layers.len());
        for li in 0..self.layers.len() {
            let mut l = Layer::alloc(&self.stream, cap, nkv)?;
            l.write(&self.stream, &kern, &st.kc[li], &st.vc[li], n, cap, nkv, li, gears.dither)?;
            let mut clipped = [0u32];
            self.stream.memcpy_dtoh(&l.clipped, &mut clipped).map_err(e("download planar clips"))?;
            self.stream.synchronize().map_err(e("sync"))?;
            made.layers += 1;
            made.bytes += l.bytes();
            made.replaced += 2 * (st.kc[li].len() + st.vc[li].len()) as u64;
            made.clipped += clipped[0] as u64;
            made.values += (n * nkv * 128) as u64;
            if hash {
                made.hash = made.hash.rotate_left(7) ^ l.hash(&self.stream, n, cap, nkv)?;
            }
            // The layer's float cache goes as soon as its planes hold it: the card never holds both whole.
            if st.regions.is_empty() {
                st.kc[li] = self.stream.alloc_zeros::<u16>(1).map_err(e("alloc KV cache"))?;
                st.vc[li] = self.stream.alloc_zeros::<u16>(1).map_err(e("alloc KV cache"))?;
            } else {
                // BS-14: a view of the layer's range is given back, never freed as a slice, and the
                // range's memory unmapped; the view left in its place is given back when the state drops.
                let nl = self.layers.len();
                for (half, r) in [li, nl + li].into_iter().enumerate() {
                    let fresh = st.regions[r].view::<u16>(1);
                    let old = std::mem::replace(if half == 0 { &mut st.kc[li] } else { &mut st.vc[li] }, fresh);
                    crate::kv_region::KvRegion::forget(old);
                    for s in 0..st.regions[r].segments() {
                        st.regions[r].unmap(s)?;
                    }
                }
            }
            layers.push(l);
        }
        // Decode stores into and reads the planes from here: the slots are not read again.
        if !st.kv_slots.is_empty() {
            self.drop_slots(st);
        }
        // A graph captured while the prompt was read launches the float cache's kernels.
        st.graph = None;
        st.spans.clear();
        let level = self.warp.min(READ_TO);
        let read = match crate::planar_read::Read::at(level, usize::MAX) {
            Some(_) => Some(ReadDev::alloc(&self.stream, level, hash, cap, c.n_head, sm_count().map_or(1, |sms| stream_splits(sms, cap)))?),
            None => None,
        };
        let mut dev = Dev { kern, layers, dither: gears.dither, cap, read };
        // WB05: with the 4-bit experts of level 5 and up, the room the float cache left is the experts'.
        let mut cache = self.cache.lock().unwrap();
        if let Some(to_admit) = cache.unheld_q4().filter(|_| self.warp >= 5) {
            self.stream.synchronize().map_err(e("sync"))?;
            let (free, _) = cudarc::driver::result::mem_get_info().map_err(e("card memory"))?;
            let low: u64 = dev.layers.iter().map(|l| (l.k_lo.len() + l.v_lo.len()) as u64).sum();
            let mode = crate::planar::resident(self.warp, free as u64, to_admit, low);
            match mode {
                crate::planar::Resident::All { .. } => cache.reopen(None),
                crate::planar::Resident::HighPlane { .. } => {
                    dev.kern = Kern::load(self.stream.context(), self.fast_math, false)?;
                    for l in &mut dev.layers {
                        made.bytes -= l.drop_low(&self.stream)?;
                    }
                    self.stream.synchronize().map_err(e("sync"))?;
                    cache.reopen(None);
                }
                crate::planar::Resident::Short { experts } => cache.reopen(Some(experts)),
            }
            made.resident = Some(mode);
        }
        drop(cache);
        st.planar = Some(dev);
        Ok(Some(made))
    }
}

impl Gpu {
    /// What the card's decode reads over the planar cache did so far, where the level asked for a gear.
    pub fn planar_read(&self) -> Result<Option<crate::planar_read::Ran>, String> {
        let guard = self.state.lock().unwrap();
        let Some((dev, rd)) = guard.as_ref().and_then(|st| st.planar.as_ref()).and_then(|d| d.read.as_ref().map(|r| (d, r))) else { return Ok(None) };
        let tally = rd.tally(&self.stream)?;
        Ok((tally.heads > 0).then_some(crate::planar_read::Ran { level: rd.level, layers: dev.layers.len(), card: dev.layers.len(), tally }))
    }
}

impl Layer {
    /// Every plane byte, V scale and page row of positions `0..n`, downloaded.
    fn download(&self, stream: &Arc<CudaStream>) -> Result<Raw, String> {
        let b = |s: &CudaSlice<u8>| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; s.len()];
            stream.memcpy_dtoh(s, &mut v).map_err(e("download planar cache"))?;
            Ok(v)
        };
        let f = |s: &CudaSlice<f32>| -> Result<Vec<f32>, String> {
            let mut v = vec![0.0f32; s.len()];
            stream.memcpy_dtoh(s, &mut v).map_err(e("download planar cache"))?;
            Ok(v)
        };
        let raw = Raw {
            k_hi: b(&self.k_hi)?, k_lo: b(&self.k_lo)?, v_hi: b(&self.v_hi)?, v_lo: b(&self.v_lo)?, v_scale: f(&self.v_scale)?,
            centre: f(&self.centre)?, scale: f(&self.scale)?, page_k: b(&self.page_k)?, page_v: b(&self.page_v)?, page_v_scale: f(&self.page_v_scale)?,
        };
        stream.synchronize().map_err(e("sync"))?;
        Ok(raw)
    }

    fn hash(&self, stream: &Arc<CudaStream>, n: usize, cap: usize, nkv: usize) -> Result<u64, String> {
        let r = self.download(stream)?;
        let mut h = crate::warp_pack::Hash64::new();
        for kvh in 0..nkv {
            let (a, b) = (kvh * cap * 64, (kvh * cap + n) * 64);
            for p in [&r.k_hi, &r.k_lo, &r.v_hi, &r.v_lo] {
                h.update(&p[a..b]);
            }
            for s in &r.v_scale[kvh * cap..kvh * cap + n] {
                h.update(&s.to_le_bytes());
            }
        }
        h.update(&r.page_k);
        h.update(&r.page_v);
        Ok(h.finish())
    }
}

/// A layer's planar cache as the host sees it.
#[cfg_attr(not(test), allow(dead_code))]
struct Raw {
    k_hi: Vec<u8>,
    k_lo: Vec<u8>,
    v_hi: Vec<u8>,
    v_lo: Vec<u8>,
    v_scale: Vec<f32>,
    centre: Vec<f32>,
    scale: Vec<f32>,
    page_k: Vec<u8>,
    page_v: Vec<u8>,
    page_v_scale: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planar::{KScales, Planes};

    fn card() -> Option<(Arc<CudaContext>, Arc<CudaStream>, Kern)> {
        let ctx = Gpu::open_card().ok()?;
        let stream = ctx.new_stream().ok()?;
        let kern = Kern::load(&ctx, false, true).expect("the planar kernels compile");
        Some((ctx, stream, kern))
    }

    /// A document's keys and values as the f16 cache holds them, and as the f32 the CPU reads back.
    fn f16_document(n: usize, nkv: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<f32>, Vec<f32>) {
        let (k, v) = crate::planar::tests::document(n, nkv, 128, seed);
        let h = |x: &[f32]| x.iter().map(|&f| half::f16::from_f32(f).to_bits()).collect::<Vec<u16>>();
        let back = |x: &[u16]| x.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect::<Vec<f32>>();
        let (kh, vh) = (h(&k), h(&v));
        let (kf, vf) = (back(&kh), back(&vh));
        (kh, vh, kf, vf)
    }

    /// The CPU reference's planes of the same document at the card's own centre and scales.
    #[allow(clippy::too_many_arguments)]
    fn reference(raw: &Raw, kf: &[f32], vf: &[f32], n: usize, nkv: usize, cap: usize, li: usize, dither: bool) -> Planes {
        let mut p = Planes::new(li, 128, nkv, cap, Gears { rotate: false, dither }, KScales { centre: raw.centre.clone(), scale: raw.scale.clone() });
        for t in 0..n {
            p.put(t, &kf[t * nkv * 128..(t + 1) * nkv * 128], &vf[t * nkv * 128..(t + 1) * nkv * 128]);
        }
        p
    }

    #[test]
    fn the_card_writes_the_planes_and_page_table_the_cpu_reference_writes_bit_for_bit() {
        let _card = super::super::card_shared();
        let Some((_ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        let (n, nkv, cap, li) = (70usize, 2usize, 96usize, 3usize);
        let (kh, vh, kf, vf) = f16_document(n, nkv, 31);
        let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
        for dither in [false, true] {
            let mut l = Layer::alloc(&stream, cap, nkv).unwrap();
            l.write(&stream, &kern, &kc, &vc, n, cap, nkv, li, dither).unwrap();
            let raw = l.download(&stream).unwrap();
            // The card's centre is the keys' mean, to f32's last place.
            for b in 0..nkv * 128 {
                let mean = (0..n).map(|t| kf[t * nkv * 128 + b] as f64).sum::<f64>() / n as f64;
                assert!((raw.centre[b] as f64 - mean).abs() <= 1e-6 * mean.abs().max(1.0), "centre {b}: {} against {mean}", raw.centre[b]);
            }
            let want = reference(&raw, &kf, &vf, n, nkv, cap, li, dither);
            assert_eq!(want.clipped().0, 0);
            let w = want.raw();
            for (name, got, exp) in [("k_hi", &raw.k_hi, w.0), ("k_lo", &raw.k_lo, w.1), ("v_hi", &raw.v_hi, w.2), ("v_lo", &raw.v_lo, w.3)] {
                let at = got.iter().zip(exp).position(|(a, b)| a != b);
                assert_eq!(at, None, "dither {dither}: plane {name} differs from the reference at byte {at:?}");
            }
            assert_eq!(raw.v_scale, w.4, "dither {dither}: V's scales");
            let signed = |x: &[u8]| x.iter().map(|&b| b as i8).collect::<Vec<i8>>();
            assert_eq!(signed(&raw.page_k), w.5, "dither {dither}: the page table's keys");
            assert_eq!(signed(&raw.page_v), w.6, "dither {dither}: the page table's values");
            assert_eq!(raw.page_v_scale, w.7, "dither {dither}: the page table's value scales");
        }
    }

    /// attn_planar then attn_stream_combine over positions `0..n` of `l`, with `kern`'s kernels.
    fn attend_on(stream: &Arc<CudaStream>, kern: &Kern, l: &Layer, q: &[f32], n: usize, shape: (usize, usize, usize), splits: i32) -> Vec<f32> {
        let (nh, nkv, cap) = shape;
        let scale = 1.0f32 / 128f32.sqrt();
        let qd = stream.clone_htod(q).unwrap();
        let pos = stream.clone_htod(&[n as i32 - 1]).unwrap();
        let mut part = stream.alloc_zeros::<f32>(nh * splits as usize * 130).unwrap();
        let mut att = stream.alloc_zeros::<f32>(nh * 128).unwrap();
        let (nhi, nkvi, capi) = (nh as i32, nkv as i32, cap as i32);
        let mut b = stream.launch_builder(&kern.attn);
        b.arg(&mut part).arg(&qd).arg(&l.k_hi).arg(&l.k_lo).arg(&l.v_hi).arg(&l.v_lo).arg(&l.v_scale).arg(&l.scale);
        b.arg(&nhi).arg(&nkvi).arg(&pos).arg(&scale).arg(&splits).arg(&capi);
        // SAFETY: the planes hold cap positions and n <= cap; part holds nh*splits entries of 130.
        unsafe { b.launch(LaunchConfig { grid_dim: (nkv as u32, splits as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut b = stream.launch_builder(&kern.combine);
        b.arg(&mut att).arg(&part).arg(&splits).arg(&0i32);
        // SAFETY: part holds nh*splits entries; att nh*128 floats.
        unsafe { b.launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let mut got = vec![0.0f32; nh * 128];
        stream.memcpy_dtoh(&att, &mut got).unwrap();
        stream.synchronize().unwrap();
        got
    }

    #[test]
    fn the_card_reads_near_and_far_as_the_cpu_reference_does() {
        use crate::planar_read::{Kept, Read, Tally};
        let _card = super::super::card_shared();
        let Some((_ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        let (n, nkv, nh, cap, li) = (4000usize, 2usize, 8usize, 4016usize, 0usize);
        // A sharp document (each head's query six times one key) and a softer one (four times),
        // read near/far (WB06) and then with far pages as one term each (WB07).
        for (c, seed, far) in [(6.0f32, 61u64, false), (4.0, 62, false), (6.0, 63, true), (4.0, 64, true)] {
            let r = Read { eps: if far { 1e-2 } else { 1e-3 }, far_pages: far, open: None, reuse: 1, window: 64 };
            let mut f = crate::planar::tests::rnd(seed);
            let k: Vec<f32> = (0..n * nkv * 128).map(|_| f()).collect();
            let v: Vec<f32> = (0..n * nkv * 128).map(|_| f() * 2.0).collect();
            let h16 = |x: &[f32]| x.iter().map(|&f| half::f16::from_f32(f).to_bits()).collect::<Vec<u16>>();
            let back = |x: &[u16]| x.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect::<Vec<f32>>();
            let (kh, vh) = (h16(&k), h16(&v));
            let (kf, vf) = (back(&kh), back(&vh));
            let q: Vec<f32> = (0..nh).flat_map(|h| kf[((300 + 450 * h) * nkv + h / 4) * 128..][..128].iter().map(|x| x * c).collect::<Vec<f32>>()).collect();
            let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
            let mut l = Layer::alloc(&stream, cap, nkv).unwrap();
            l.write(&stream, &kern, &kc, &vc, n, cap, nkv, li, false).unwrap();
            let planes = reference(&l.download(&stream).unwrap(), &kf, &vf, n, nkv, cap, li, false);
            let (mut want, mut tally) = (vec![0.0f32; nh * 128], Tally::default());
            planes.read(&q, n, nh, 1.0 / 128f32.sqrt(), &r, &mut Kept::default(), true, &mut tally, &mut want);

            let mut rd = ReadDev::alloc(&stream, if far { 6 } else { 4 }, true, cap, nh, 3).unwrap();
            let (qd, pos) = (stream.clone_htod(&q).unwrap(), stream.clone_htod(&[n as i32 - 1]).unwrap());
            let mut att = stream.alloc_zeros::<f32>(nh * 128).unwrap();
            read_on(&stream, &kern, &l, &mut rd, &r, &qd, &mut att, &pos, (nh as i32, nkv as i32, cap as i32)).unwrap();
            let mut got = vec![0.0f32; nh * 128];
            stream.memcpy_dtoh(&att, &mut got).unwrap();
            let card = rd.tally(&stream).unwrap();
            let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(top > 0.0 && err <= 1e-4 * top, "query x{c}, far pages {far}: off by {err} of a largest output {top}");
            assert!(card.near < card.pages, "query x{c}: no far page to read: {card:?}");
            assert_eq!((card.heads, card.pages, card.audited), (tally.heads, tally.pages, tally.audited), "query x{c}");
            assert_eq!((card.near_mass_low, card.out_err_over), (tally.near_mass_low, tally.out_err_over), "query x{c}: {card:?} against {tally:?}");
            assert_eq!(card.near_mass_low, 0, "query x{c}: {card:?}");
            assert!(!(far && c == 4.0) || card.near_mass_min < 1.0 - 3e-3, "the softer document's near set sits between the two bars: {card:?}");
            assert!((card.near_mass_min - tally.near_mass_min).abs() <= 1e-4 && (card.out_err_max - tally.out_err_max).abs() <= 1e-4, "query x{c}: {card:?} against {tally:?}");
            let sorted = |x: &[f32]| {
                let mut x = x.to_vec();
                x.sort_by(f32::total_cmp);
                x
            };
            let (a, b) = (sorted(&card.far_err), sorted(&tally.far_err));
            assert_eq!(a.len(), if far { nh } else { 0 }, "one far sample a read with far pages");
            assert!(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-4), "query x{c}: far term errors {a:?} against {b:?}");
            if c == 6.0 {
                assert_eq!((card.near, card.bytes), (tally.near, tally.bytes), "the sharp document's near set, page for page");
            } else {
                assert!(card.near.abs_diff(tally.near) <= 2, "the softer document's near set: {} pages against {}", card.near, tally.near);
            }
        }
    }

    #[test]
    fn with_the_low_planes_freed_the_card_attends_as_the_reference_s_high_plane_read_does() {
        let _card = super::super::card_shared();
        let Some((ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        let hi = Kern::load(&ctx, false, false).expect("the high-plane kernels compile");
        let (n, nkv, nh, cap, li) = (300usize, 2usize, 8usize, 320usize, 0usize);
        let (kh, vh, kf, vf) = f16_document(n, nkv, 51);
        let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
        let mut l = Layer::alloc(&stream, cap, nkv).unwrap();
        l.write(&stream, &kern, &kc, &vc, n, cap, nkv, li, false).unwrap();
        let mut want_planes = reference(&l.download(&stream).unwrap(), &kf, &vf, n, nkv, cap, li, false);
        want_planes.drop_low();
        let freed = l.drop_low(&stream).unwrap();
        assert_eq!(freed as usize, 2 * nkv * cap * 64);
        let mut f = crate::planar::tests::rnd(78);
        let q: Vec<f32> = (0..nh * 128).map(|_| f() * 0.6).collect();
        let mut want = vec![0.0f32; nh * 128];
        want_planes.attend(&q, n, nh, 1.0f32 / 128f32.sqrt(), &mut want);
        let got = attend_on(&stream, &hi, &l, &q, n, (nh, nkv, cap), 3);
        let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(top > 0.0 && err <= 1e-4 * top, "off by {err} of a largest output {top}");
    }

    #[test]
    fn the_card_attends_from_the_planes_as_the_cpu_reference_does() {
        let _card = super::super::card_shared();
        let Some((_ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        let (nkv, nh, cap, li) = (2usize, 8usize, 1400usize, 0usize);
        for (n, splits) in [(1usize, 1i32), (37, 3), (1300, 8)] {
            let (kh, vh, kf, vf) = f16_document(n, nkv, 41 + n as u64);
            let (kc, vc) = (stream.clone_htod(&kh).unwrap(), stream.clone_htod(&vh).unwrap());
            let mut l = Layer::alloc(&stream, cap, nkv).unwrap();
            l.write(&stream, &kern, &kc, &vc, n, cap, nkv, li, false).unwrap();
            let want_planes = reference(&l.download(&stream).unwrap(), &kf, &vf, n, nkv, cap, li, false);
            let mut f = crate::planar::tests::rnd(77);
            let q: Vec<f32> = (0..nh * 128).map(|_| f() * 0.6).collect();
            let scale = 1.0f32 / 128f32.sqrt();
            let mut want = vec![0.0f32; nh * 128];
            want_planes.attend(&q, n, nh, scale, &mut want);

            let got = attend_on(&stream, &kern, &l, &q, n, (nh, nkv, cap), splits);
            let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(top > 0.0 && err <= 1e-4 * top, "{n} positions in {splits} splits: off by {err} of a largest output {top}");
        }
    }

    /// nf_far then attn_stream_combine for 32 query heads over 4 KV heads and `n` positions: random far
    /// masses, every ninth page near, a page table of random values. The card's far read, the CPU's
    /// one walk over the same pages, and nf_far's time a launch in ms over `reps` queued back to back.
    fn far_on(stream: &Arc<CudaStream>, kern: &Kern, n: usize, reps: usize) -> (Vec<f32>, Vec<f32>, f64) {
        let (nh, nkv) = (32usize, 4usize);
        let pages = n.div_ceil(PAGE);
        let pc = pages + 3;
        let mut f = crate::planar::tests::rnd(n as u64);
        let near: Vec<u8> = (0..nh * pc).map(|i| (i % pc).is_multiple_of(9) as u8).collect();
        let mass: Vec<f32> = (0..nh * pc).map(|_| f().abs()).collect();
        let page_v: Vec<u8> = (0..nkv * pc * 128).map(|_| (f() * 127.0) as i8 as u8).collect();
        let page_v_scale: Vec<f32> = (0..nkv * pc).map(|_| f().abs() * 0.01).collect();
        let best = vec![0.5f32; nh];
        let mut want = vec![0.0f32; nh * 128];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            for (d, w) in want[h * 128..][..128].iter_mut().enumerate() {
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for pg in (0..pages).filter(|&pg| near[h * pc + pg] == 0) {
                    let (m, at) = (mass[h * pc + pg] as f64, kvh * pc + pg);
                    den += m;
                    num += m * page_v_scale[at] as f64 * page_v[at * 128 + d] as i8 as f64;
                }
                *w = (num / den) as f32;
            }
        }
        let sh = ReadShape { nh: nh as i32, nkv: nkv as i32, capi: (pc * PAGE) as i32, pc: pc as i32, ps: 0, scale: 1.0 };
        let s = FAR_RUNS as i32;
        let (near, mass, best) = (stream.clone_htod(&near).unwrap(), stream.clone_htod(&mass).unwrap(), stream.clone_htod(&best).unwrap());
        let (page_v, page_v_scale) = (stream.clone_htod(&page_v).unwrap(), stream.clone_htod(&page_v_scale).unwrap());
        let pos = stream.clone_htod(&[n as i32 - 1]).unwrap();
        let mut part = stream.alloc_zeros::<f32>(nh * FAR_RUNS * 130).unwrap();
        let mut att = stream.alloc_zeros::<f32>(nh * 128).unwrap();
        let read = |part: &mut CudaSlice<f32>, att: &mut CudaSlice<f32>| {
            far_terms(stream, kern, part, &near, (&mass, &best), (&page_v, &page_v_scale), &sh, &pos, s).unwrap();
            let mut b = stream.launch_builder(&kern.combine);
            b.arg(att).arg(&*part).arg(&s).arg(&0i32);
            // SAFETY: part holds nh*s entries, every one written by nf_far; att nh*128 floats.
            unsafe { b.launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        };
        read(&mut part, &mut att);
        stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            read(&mut part, &mut att);
        }
        stream.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64;
        let mut got = vec![0.0f32; nh * 128];
        stream.memcpy_dtoh(&att, &mut got).unwrap();
        stream.synchronize().unwrap();
        (got, want, ms)
    }

    #[test]
    fn the_far_pages_read_in_runs_sum_as_one_walk_over_them_does() {
        let _card = super::super::card_shared();
        let Some((_ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        // Fewer pages than runs (runs with no page in them), a run's worth, and a 65k document.
        for n in [100usize, 4000, 65_502] {
            let (got, want, _) = far_on(&stream, &kern, n, 0);
            let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(top > 0.0 && err <= 1e-5 * top, "{n} positions: the far read is off by {err} of a largest output {top}");
        }
    }

    /// The far term and its combine at 65.5k positions (4,094 pages, 32 query heads) inside 0.04 ms
    /// a layer, a tenth of the 0.41 ms one block a head walking every page took on the 3090.
    ///   cargo test -p lemur --release -- --ignored nf_far_bench --nocapture
    #[test]
    #[ignore]
    fn nf_far_bench() {
        let _card = super::super::card_shared();
        let Some((_ctx, stream, kern)) = card() else { return println!("SKIPPED — no GPU") };
        let (got, want, ms) = far_on(&stream, &kern, 65_502, 200);
        let top = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let err = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("nf_far_bench 65,502 positions: {FAR_RUNS} runs a head, {ms:.4} ms a layer, off by {err:.2e} of {top:.2e}");
        assert!(err <= 1e-5 * top, "the far read is off by {err} of a largest output {top}");
        assert!(ms < 0.04, "nf_far and its combine take {ms:.4} ms a layer at 65.5k positions, over the 0.04 ms bar");
    }
}
