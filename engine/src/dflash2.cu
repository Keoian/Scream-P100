// dflash2.cu - the DFlash 2 drafter for Qwen4-35B-A3B (see dflash2.hpp): its kernels, its loader, and the Engine's side of it
// (the context from a window's rows, the block pass, the selector's walk).
#include "dflash2.hpp"

#if FNX_Q35

#include "engine_parts.hpp"
#include "env.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fnx {

namespace {

inline cudaStream_t S(void* st) { return (cudaStream_t) st; }
inline unsigned grid(size_t n, int per = 256) { return (unsigned) ((n + per - 1) / per); }

__device__ __forceinline__ float d2_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float d2_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// a tap: the mean of the HC residual streams of T rows as the layer's hc read sees them (R, and the block before's output bo still to
// be added with its scatter weights 2 sigmoid(inj / HC): hc.cuh rprime)
__device__ __forceinline__ float d2_tap(const float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int t, int c) {
    float a = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float r = R[(size_t) t * D + s * N + c];
        if (bo) r = fmaf(bo[(size_t) t * N + c], 2.0f / (1.0f + expf(-inj[t * HC + s] / (float) HC)), r);
        a += r;
    }
    return a * (1.0f / (float) HC);
}
__global__ void k_d2_tap(const float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int T, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * N) out[i] = d2_tap(R, bo, inj, i / N, i % N);
}
__global__ void k_d2_acc(float* __restrict__ y, const float* __restrict__ x, size_t n, int add) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = add ? y[i] + x[i] : x[i];
}

// y[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w (N values a row, a block a row)
__global__ void __launch_bounds__(256) k_d2_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) t * N;
    float v[N / 256], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < N / 256; ++k) {
        v[k] = xr[tid + 256 * k];
        ss += v[k] * v[k];
    }
    ss = d2_wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float kk = 1.0f / sqrtf(tot / (float) N + eps);
#pragma unroll
    for (int k = 0; k < N / 256; ++k) y[(size_t) t * N + tid + 256 * k] = v[k] * kk * w[tid + 256 * k];
}

// the block's input rows: the anchor's embedding row, then the mask token's
__global__ void k_d2_block_in(const float* __restrict__ emb, float* __restrict__ x, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R * N) x[i] = emb[(i < N ? 0 : N) + i % N];
}

// the two-tap grouped dynamic convolution of R rows: out[t][e] = (b[0][e] + d[t][side][0][e / 16]) y[t][e] + (t >= 1: (b[1][e] +
// d[t][side][1][e / 16]) y[t - 1][e]); d = the rows' projections [R][2 sides][2 taps][N / 16], b = the base kernels [2 sides][2 taps][N]
// (llama.cpp build_dflash2_conv). acc: out += it (the residual stream) instead of out = it
__global__ void k_d2_conv(const float* __restrict__ y, const float* __restrict__ d, const float* __restrict__ b, int side, float* __restrict__ out,
                          int acc) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    const float* dt = d + (size_t) t * D2DYN + side * 2 * D2NG;
    const float* bs = b + (size_t) side * 2 * N;
    float o = (bs[e] + dt[e / D2G]) * y[(size_t) t * N + e];
    if (t > 0) o += (bs[N + e] + dt[D2NG + e / D2G]) * y[(size_t) (t - 1) * N + e];
    out[(size_t) t * N + e] = acc ? out[(size_t) t * N + e] + o : o;
}

// per head (D2HD values) of row t at x + t * ldx: rms * w, then NeoX RoPE at *pos0 + t (pairs i, i + 64), in place
__global__ void __launch_bounds__(D2HD) k_d2_headrope(float* x, int ldx, const float* __restrict__ w, float eps, const int* __restrict__ pos0,
                                                      float base) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    float* xr = x + (size_t) t * ldx + h * D2HD;
    float a = xr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * w[i];
    hv[i] = a;
    __syncthreads();
    const float p = (float) (pos0[0] + t);
    const int j = i & 63;
    const float th = p * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    xr[i] = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
}
// k | v rows of nl layers ([T] rows at kv + t * ldkv, layer il's k at il * 2 * D2KVD, its v D2KVD after) into the rings at
// (*pos0 + t) % D2RING: K = rope(rms_head(k) * k_norm), V as it is. A block per (layer, KV head, row)
__global__ void __launch_bounds__(D2HD) k_d2_kvstore(const float* __restrict__ kv, int ldkv, const float* __restrict__ kn, float eps,
                                                     const int* __restrict__ pos0, float base, __half* __restrict__ kc, __half* __restrict__ vc) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int il = blockIdx.x / D2KVH, h = blockIdx.x % D2KVH, t = blockIdx.y, i = threadIdx.x;
    const float* kr = kv + (size_t) t * ldkv + il * 2 * D2KVD + h * D2HD;
    float a = kr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * kn[il * D2HD + i];
    hv[i] = a;
    __syncthreads();
    const int pos = pos0[0] + t;
    const int j = i & 63;
    const float th = (float) pos * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    const float o = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
    const size_t at = ((size_t) il * D2RING + pos % D2RING) * D2KVD + h * D2HD + i;
    kc[at] = __float2half(o);
    vc[at] = __float2half(kr[D2KVD + i]);
}

// the block's attention, a part of D2KC keys of one KV head for R rows x 4 of its 8 query heads (blockIdx.y = KV head * 2 + half):
// keys j in [j0, j0 + D2KC) of the ring; row t sees max(P - (D2WIN - 1) + t, vlo) <= j <= P + t (causal; P = ctl[0], vlo = ctl[1]: the
// oldest position the ring holds). q: row t's head h at q + t * ldq + h * D2HD. Out (m, l, acc[D2HD]) per (t, head, part)
__global__ void __launch_bounds__(256) k_d2_attn(const float* __restrict__ q, int ldq, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 const int* __restrict__ ctl, int R, float* __restrict__ part) {
    __shared__ __align__(16) float qs[D2BLK * 4][D2HD];   // 16 KB
    __shared__ __align__(16) __half ks[D2KC][D2HD + 2];
    __shared__ __align__(16) __half vs[D2KC][D2HD];
    __shared__ float ps[D2BLK * 4][D2KC];
    const int p = blockIdx.x, g = blockIdx.y >> 1, hb = g * D2QPK + (blockIdx.y & 1) * 4, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int P = ctl[0], vlo = ctl[1], lo = P - (D2WIN - 1);
    const int jb = max(max(0, lo), vlo), j0 = jb + p * D2KC, hi = P + R, j1 = min(hi, j0 + D2KC), nq = R * 4;
    for (int i = tid; i < nq * D2HD; i += 256) {   // query qi = t * 4 + k: row t, head hb + k
        const int qi = i / D2HD, dd = i % D2HD;
        qs[qi][dd] = q[(size_t) (qi >> 2) * ldq + (hb + (qi & 3)) * D2HD + dd];
    }
    for (int i = tid; i < D2KC * D2HD / 2; i += 256) {
        const int jj = i / (D2HD / 2), dd = (i % (D2HD / 2)) * 2, j = j0 + jj;
        __half2 kv = __float2half2_rn(0.0f), vv = kv;
        if (j < j1) {
            const size_t r = (size_t) (j % D2RING) * D2KVD + g * D2HD + dd;
            kv = *(const __half2*) (kc + r);
            vv = *(const __half2*) (vc + r);
        }
        *(__half2*) &ks[jj][dd] = kv;
        *(__half2*) &vs[jj][dd] = vv;
    }
    __syncthreads();
    const float sc = 1.0f / sqrtf((float) D2HD);
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int j = j0 + l, t = qi >> 2;
        float s = -INFINITY;
        if (j < j1 && j >= lo + t && j <= P + t) {
            float a = 0.0f;
#pragma unroll 8
            for (int dd = 0; dd < D2HD; dd += 2) {
                const float2 kf = __half22float2(*(const __half2*) &ks[l][dd]);
                a += qs[qi][dd] * kf.x + qs[qi][dd + 1] * kf.y;
            }
            s = a * sc;
        }
        const float m = d2_wmax(s);
        const float e = m == -INFINITY ? 0.0f : expf(s - m);
        const float sum = d2_wsum(e);
        ps[qi][l] = e;
        float* o = part + (((size_t) t * D2H + hb + (qi & 3)) * D2NP + p) * (D2HD + 2);
        if (l == 0) { o[0] = m; o[1] = sum; }
    }
    __syncthreads();
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int t = qi >> 2;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int jj = 0; jj < D2KC; ++jj) {
            const float pj = ps[qi][jj];
            const uint2 vw = *(const uint2*) &vs[jj][l * 4];
            const float2 v01 = __half22float2(*(const __half2*) &vw.x), v23 = __half22float2(*(const __half2*) &vw.y);
            a0 += pj * v01.x; a1 += pj * v01.y; a2 += pj * v23.x; a3 += pj * v23.y;
        }
        float* o = part + (((size_t) t * D2H + hb + (qi & 3)) * D2NP + p) * (D2HD + 2) + 2 + l * 4;
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
    }
}
__global__ void __launch_bounds__(D2HD) k_d2_comb(const float* __restrict__ part, float* __restrict__ out) {   // out [R][D2H][D2HD]
    const int t = blockIdx.y, h = blockIdx.x;
    const float* p = part + ((size_t) t * D2H + h) * D2NP * (D2HD + 2);
    float M = -INFINITY;
    for (int i = 0; i < D2NP; ++i) M = fmaxf(M, p[(size_t) i * (D2HD + 2)]);
    float L = 0.0f, acc = 0.0f;
    for (int i = 0; i < D2NP; ++i) {
        const float* pi = p + (size_t) i * (D2HD + 2);
        if (pi[1] == 0.0f) continue;
        const float f = expf(pi[0] - M);
        L += pi[1] * f;
        acc += pi[2 + threadIdx.x] * f;
    }
    out[((size_t) t * D2H + h) * D2HD + threadIdx.x] = L > 0.0f ? acc / L : 0.0f;
}
// h = silu(gate) * up, gu: [R][gate | up]
__global__ void k_d2_swiglu(const float* __restrict__ gu, float* __restrict__ h, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * D2FF) return;
    const int t = i / D2FF, e = i % D2FF;
    const float g = gu[(size_t) t * 2 * D2FF + e];
    h[i] = g / (1.0f + expf(-g)) * gu[(size_t) t * 2 * D2FF + D2FF + e];
}

// the drafter's GEMV for T <= TT rows of float x: y[t][r] = sum_c q[r][c] d[r][c / 32] x[t][c] (the split Q8_0 layout). After Megla's
// k_d2_gemv3 (engine-inkling2): 128 threads a block, a lane takes 4 rows (r, r + 128, r + 256, r + 384 of the block's 512), x's
// 512-column piece staged in shared memory as [column][8]; the weight is scaled once and used for the TT rows. A block is 512 rows x
// the columns [ch * cch, (ch + 1) * cch); with one column chunk it writes y, else part[ch][t][rows], which k_d2_sum adds in order
constexpr int D2PC = 512;
template <int TT>
__global__ void __launch_bounds__(128) k_d2_gemv(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols,
                                                 const float* __restrict__ x, int ldx, int T, int cch, float* __restrict__ y, int ldy,
                                                 float* __restrict__ part) {
    __shared__ float4 xs[D2PC * 2];   // 16 KB
    const int ch = blockIdx.y, cb = ch * cch, ce = min(cols, cb + cch);
    int rr[4];
    bool lv[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        rr[a] = blockIdx.x * 512 + a * 128 + threadIdx.x;
        lv[a] = rr[a] < rows;
    }
    float acc[4][TT];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = 0.0f;
    for (int p0 = cb; p0 < ce; p0 += D2PC) {
        const int nc = min(D2PC, ce - p0);
        __syncthreads();
        for (int i = threadIdx.x; i < nc * 8; i += 128) {
            const int c = i >> 3, t = i & 7;
            ((float*) xs)[i] = t < T ? x[(size_t) t * ldx + p0 + c] : 0.0f;
        }
        __syncthreads();
        for (int b = 0; b < nc / 32; ++b) {
            const int c = p0 + b * 32;
            int4 w[4][2];
            float sc[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int8_t* qr = q + (size_t) (lv[a] ? rr[a] : 0) * cols + c;
                w[a][0] = lv[a] ? __ldg((const int4*) qr) : make_int4(0, 0, 0, 0);
                w[a][1] = lv[a] ? __ldg((const int4*) (qr + 16)) : make_int4(0, 0, 0, 0);
                sc[a] = lv[a] ? __half2float(__ushort_as_half(d[(size_t) rr[a] * (cols / 32) + c / 32])) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float4 xa = xs[(b * 32 + j) * 2], xb = xs[(b * 32 + j) * 2 + 1];
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const float wf = sc[a] * (float) ((const int8_t*) &w[a][j >> 4])[j & 15];
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[a][t] += wf * xv[t];
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (!lv[a]) continue;
        if (gridDim.y == 1) {
#pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < T) y[(size_t) t * ldy + rr[a]] = acc[a][t];
        } else {
#pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < T) part[((size_t) ch * 8 + t) * rows + rr[a]] = acc[a][t];
        }
    }
}
__global__ void k_d2_sum(const float* __restrict__ part, int nch, int rows, int T, float* __restrict__ y, int ldy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * T) return;
    const int t = i / rows, r = i % rows;
    float s = 0.0f;
    for (int ch = 0; ch < nch; ++ch) s += part[((size_t) ch * 8 + t) * rows + r];
    y[(size_t) t * ldy + r] = s;
}

// a top-D2K (values descending, ties: the smaller index first) of the entries [p * span, min(n, (p + 1) * span)) of row r (r =
// blockIdx.x, p = blockIdx.y; row r's entries at v + r * ldv); the ids are the entry's index, or ids_in[] at the same place.
// Out [rows][gridDim.y][D2K]. Two passes make a row's top D2K (D2TS parts, then the D2TS x D2K kept). After Megla's k_d2_top16
__device__ __forceinline__ bool d2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__global__ void __launch_bounds__(128) k_d2_top16(const float* __restrict__ v, const int* __restrict__ ids_in, int ldv, int n, int span,
                                                  float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float sv[128 * D2K];
    __shared__ int si[128 * D2K];
    __shared__ float rv[4];
    __shared__ int ri[4], rp[4];
    const int tid = threadIdx.x, row = blockIdx.x, p = blockIdx.y;
    const float* x = v + (size_t) row * ldv;
    const int* xi = ids_in ? ids_in + (size_t) row * ldv : nullptr;
    const int e0 = p * span, e1 = min(n, e0 + span);
    float tv[D2K];
    int ti[D2K];
#pragma unroll
    for (int k = 0; k < D2K; ++k) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = e0 + tid; i < e1; i += 128) {
        const float a = x[i];
        const int id = xi ? xi[i] : i;
        if (id >= 0 && d2_better(a, id, tv[D2K - 1], ti[D2K - 1])) {
            float ca = a;
            int ci = id;
#pragma unroll
            for (int k = 0; k < D2K; ++k)
                if (d2_better(ca, ci, tv[k], ti[k])) {
                    const float sa = tv[k];
                    const int sj = ti[k];
                    tv[k] = ca;
                    ti[k] = ci;
                    ca = sa;
                    ci = sj;
                }
        }
    }
#pragma unroll
    for (int k = 0; k < D2K; ++k) { sv[tid * D2K + k] = tv[k]; si[tid * D2K + k] = ti[k]; }
    __syncthreads();
    int head = 0;
    float* o = ov + ((size_t) row * gridDim.y + p) * D2K;
    int* oid = oi + ((size_t) row * gridDim.y + p) * D2K;
    for (int r = 0; r < D2K; ++r) {
        float bv = head < D2K ? sv[tid * D2K + head] : -INFINITY;
        int bi = head < D2K ? si[tid * D2K + head] : 0x7fffffff, bp = tid;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, s), p2 = __shfl_xor_sync(0xffffffffu, bp, s);
            if (d2_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bp = p2; }
        }
        if ((tid & 31) == 0) { rv[tid >> 5] = bv; ri[tid >> 5] = bi; rp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 4; ++k)
                if (d2_better(rv[k], ri[k], rv[0], ri[0])) { rv[0] = rv[k]; ri[0] = ri[k]; rp[0] = rp[k]; }
            o[r] = rv[0];
            oid[r] = ri[0] == 0x7fffffff ? -1 : ri[0];
        }
        __syncthreads();
        if (tid == rp[0]) ++head;
        __syncthreads();
    }
}

// y[t][.] = m . x[t][.] for T rows, 8 at a time: blocks of 512 rows x column chunks, about 4 blocks an SM in all; part: the card's
// buffer for the chunks' sums ([chunks][8][rows], D2Card::gpart)
size_t gemv_part_floats(int rows, int cols, int* nch_out = nullptr, int* cch_out = nullptr) {
    const int rb = (rows + 511) / 512;
    int nch = std::max(1, std::min((224 + rb - 1) / rb, cols / 128));
    const int cch = ((cols + nch - 1) / nch + 31) / 32 * 32;
    nch = (cols + cch - 1) / cch;
    if (nch_out) *nch_out = nch;
    if (cch_out) *cch_out = cch;
    return nch > 1 ? (size_t) nch * 8 * rows : 0;
}
void gemv(const D2Mat& m, const float* x, int ldx, float* y, int ldy, int T, float* part, cudaStream_t st) {
    int nch = 1, cch = m.cols;
    gemv_part_floats(m.rows, m.cols, &nch, &cch);
    const dim3 g((unsigned) ((m.rows + 511) / 512), (unsigned) nch);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n = std::min(8, T - t0);
        const float* xt = x + (size_t) t0 * ldx;
        float* yt = y + (size_t) t0 * ldy;
        if (n <= 2) k_d2_gemv<2><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        else if (n <= 4) k_d2_gemv<4><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        else k_d2_gemv<8><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        if (nch > 1) k_d2_sum<<<grid((size_t) m.rows * n), 256, 0, st>>>(part, nch, m.rows, n, yt, ldy);
    }
}

void* dmalloc(D2Card& d, size_t bytes, bool zero = false) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        cudaGetLastError();
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        throw std::runtime_error("dflash2: cudaMalloc of " + std::to_string(bytes >> 20) + " MiB on card " + std::to_string(d.dev) + ": " +
                                 cudaGetErrorString(e) + " (" + std::to_string(fr >> 20) + " MiB free)");
    }
    if (zero) ck(cudaMemset(p, 0, bytes), "dflash2: memset");
    d.allocs.push_back(p);
    return p;
}
template <typename T> T* dnew(D2Card& d, size_t n) { return (T*) dmalloc(d, n * sizeof(T), true); }

// Q8_0 tensors (rows of 34-byte blocks: f16 scale, 32 int8) stacked into one split matrix on the card; col0, ncols: a column block
D2Mat upload(D2Card& d, const std::vector<const Tensor*>& ts, int col0 = 0, int ncols = -1) {
    D2Mat m;
    const int cols_all = (int) ts[0]->ne[0];
    m.cols = ncols < 0 ? cols_all : ncols;
    if (cols_all % 32 || m.cols % 32 || col0 % 32 || col0 + m.cols > cols_all) throw std::runtime_error("dflash2: " + ts[0]->name + ": columns not whole blocks");
    for (const Tensor* t : ts) {
        if (t->type != T_Q8_0) throw std::runtime_error("dflash2: " + t->name + " is not Q8_0 (the Q8_0 file of the drafter is the one supported)");
        if ((int) t->ne[0] != cols_all) throw std::runtime_error("dflash2: " + t->name + ": stacked matrices of different widths");
        m.rows += (int) t->nrows();
    }
    std::vector<int8_t> q((size_t) m.rows * m.cols);
    std::vector<uint16_t> sc((size_t) m.rows * (m.cols / 32));
    size_t r = 0;
    for (const Tensor* t : ts)
        for (int64_t i = 0; i < t->nrows(); ++i, ++r) {
            const uint8_t* row = t->data + (size_t) i * t->row_bytes();
            for (int b = 0; b < m.cols / 32; ++b) {
                const uint8_t* blk = row + (size_t) (col0 / 32 + b) * 34;
                std::memcpy(&sc[r * (m.cols / 32) + b], blk, 2);
                std::memcpy(&q[r * m.cols + (size_t) b * 32], blk + 2, 32);
            }
        }
    m.s.q = (int8_t*) dmalloc(d, q.size());
    m.s.d = (uint16_t*) dmalloc(d, sc.size() * 2);
    ck(cudaMemcpy(m.s.q, q.data(), q.size(), cudaMemcpyHostToDevice), "dflash2: weights");
    ck(cudaMemcpy(m.s.d, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice), "dflash2: scales");
    return m;
}
float* upload_f32(D2Card& d, const std::vector<const Tensor*>& ts, size_t each) {
    std::vector<float> v;
    for (const Tensor* t : ts) {
        if (t->type != T_F32 || t->nbytes != each * 4) throw std::runtime_error("dflash2: " + t->name + ": not " + std::to_string(each) + " f32 values");
        const float* f = (const float*) t->data;
        v.insert(v.end(), f, f + each);
    }
    float* p = (float*) dmalloc(d, v.size() * 4);
    ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "dflash2: norms");
    return p;
}

}  // namespace

// ---- the kernels' host wrappers
void d2_tap_rows(const float* R, const float* bo, const float* inj, int T, float* out, void* st) {
    k_d2_tap<<<grid((size_t) T * N), 256, 0, S(st)>>>(R, bo, inj, T, out);
}
void d2_fc(const D2Card& d, const D2Mat& fck, const float* taps, int T, bool add, void* st) {
    gemv(fck, taps, N, d.kvb, N, T, d.gpart, S(st));
    k_d2_acc<<<grid((size_t) T * N), 256, 0, S(st)>>>(d.cx, d.kvb, (size_t) T * N, add ? 1 : 0);
}
void d2_acc(float* y, const float* x, size_t n, bool add, void* st) {
    k_d2_acc<<<std::min<unsigned>(grid(n), 4096u), 256, 0, S(st)>>>(y, x, n, add ? 1 : 0);
}
void d2_ingest(const Dflash2& d2, const D2Card& d, const float* cx, int T, const int* pos0, void* st) {
    k_d2_rms<<<T, 256, 0, S(st)>>>(cx, d.hnorm, d.xin, d2.eps);
    gemv(d.kv_all, d.xin, N, d.kvb, D2L * 2 * D2KVD, T, d.gpart, S(st));
    k_d2_kvstore<<<dim3(D2L * D2KVH, T), D2HD, 0, S(st)>>>(d.kvb, D2L * 2 * D2KVD, d.kn_all, d2.eps, pos0, d2.rope_base, (__half*) d.kc,
                                                          (__half*) d.vc);
}

// ---- the loader
Dflash2::Dflash2(const Model& m, const std::string& gguf) : g(gguf) {
    if (m.cards.size() != (size_t) NCARD) throw std::runtime_error("dflash2: a model on " + std::to_string(NCARD) + " cards");
    const auto num = [&](const char* key, long long want) {
        if (!g.has(key)) throw std::runtime_error(std::string("dflash2: the file has no ") + key);
        const long long v = (long long) g.i(key);
        if (want >= 0 && v != want) throw std::runtime_error(std::string("dflash2: ") + key + " = " + std::to_string(v) + ", this build is for " + std::to_string(want));
        return v;
    };
    num("dflash.block_count", D2L);
    num("dflash.embedding_length", N);
    num("dflash.feed_forward_length", D2FF);
    num("dflash.attention.head_count", D2H);
    num("dflash.attention.head_count_kv", D2KVH);
    num("dflash.block_size", D2BLK);
    num("dflash.conv_kernel_size", 2);
    num("dflash.conv_group_size", D2G);
    num("dflash.selector_rank", D2RANK);
    num("dflash.selector_top_k", D2K);
    num("dflash.attention.sliding_window", D2WIN);
    mask_token = (int) num("tokenizer.ggml.mask_token_id", -1);
    if (mask_token < 0 || mask_token >= m.vocab) throw std::runtime_error("dflash2: the mask token is outside the model's vocabulary");
    if (g.has("dflash.rope.freq_base")) rope_base = (float) g.num("dflash.rope.freq_base");
    if (g.has("dflash.attention.layer_norm_rms_epsilon")) eps = (float) g.num("dflash.attention.layer_norm_rms_epsilon");
    const std::vector<int64_t> tl = g.ia("dflash.target_layers");
    if ((int) tl.size() != D2TAPS) throw std::runtime_error("dflash2: " + std::to_string(tl.size()) + " target layers, this build is for " + std::to_string(D2TAPS));
    std::fill(tap_of, tap_of + NL, -1);
    for (int k = 0; k < D2TAPS; ++k) {
        taps[k] = (int) tl[(size_t) k];
        if (taps[k] <= PLE_LAYER || taps[k] >= NL || (k > 0 && taps[k] <= taps[k - 1]))
            throw std::runtime_error("dflash2: the target layers must ascend inside the model's layers after its n-gram layer");
        tap_of[taps[k]] = k;
    }
    sel_prev = &g.t("selector_predecessor.weight");
    sel_next = &g.t("selector_successor.weight");
    for (const Tensor* t : {sel_prev, sel_next})
        if (t->type != T_Q8_0 || t->ne[0] != D2RANK || t->nrows() != m.vocab) throw std::runtime_error("dflash2: " + t->name + ": not [vocabulary][256] Q8_0");
    const auto bt = [&](int il, const char* name) { return &g.t("blk." + std::to_string(il) + "." + name); };
    cards.resize((size_t) NCARD);
    size_t part_max = 0;
    const auto part_of = [&](const D2Mat& mt) { part_max = std::max(part_max, gemv_part_floats(mt.rows, mt.cols)); };
    for (int c = 0; c < NCARD; ++c) {
        D2Card& d = cards[(size_t) c];
        d.dev = m.cards[(size_t) c].dev;
        ck(cudaSetDevice(d.dev), "dflash2: set");
        const Tensor* fc = &g.t("fc.weight");
        if (fc->ne[0] != (int64_t) D2TAPS * N || fc->nrows() != N) throw std::runtime_error("dflash2: fc.weight is not [N][5 N]");
        for (int k = 0; k < D2TAPS; ++k) d.fck[k] = upload(d, {fc}, k * N, N), part_of(d.fck[k]);
        std::vector<const Tensor*> kv, kn;
        for (int il = 0; il < D2L; ++il) {
            kv.push_back(bt(il, "attn_k.weight")), kv.push_back(bt(il, "attn_v.weight"));
            kn.push_back(bt(il, "attn_k_norm.weight"));
            d.qkv[il] = upload(d, {bt(il, "attn_q.weight"), bt(il, "attn_k.weight"), bt(il, "attn_v.weight")});
            d.wo[il] = upload(d, {bt(il, "attn_output.weight")});
            d.gu[il] = upload(d, {bt(il, "ffn_gate.weight"), bt(il, "ffn_up.weight")});
            d.down[il] = upload(d, {bt(il, "ffn_down.weight")});
            d.aproj[il] = upload(d, {bt(il, "attn_conv_proj.weight")});
            d.mproj[il] = upload(d, {bt(il, "ffn_conv_proj.weight")});
            if (d.qkv[il].rows != D2QKV || d.qkv[il].cols != N || d.wo[il].rows != N || d.wo[il].cols != D2Q || d.gu[il].rows != 2 * D2FF ||
                d.gu[il].cols != N || d.down[il].rows != N || d.down[il].cols != D2FF || d.aproj[il].rows != D2DYN || d.mproj[il].rows != D2DYN)
                throw std::runtime_error("dflash2: layer " + std::to_string(il) + ": shapes this build does not know");
            for (const D2Mat* mt : {&d.qkv[il], &d.wo[il], &d.gu[il], &d.down[il], &d.aproj[il], &d.mproj[il]}) part_of(*mt);
            d.anorm[il] = upload_f32(d, {bt(il, "attn_norm.weight")}, N);
            d.fnorm[il] = upload_f32(d, {bt(il, "ffn_norm.weight")}, N);
            d.qn[il] = upload_f32(d, {bt(il, "attn_q_norm.weight")}, D2HD);
            d.abase[il] = upload_f32(d, {bt(il, "attn_conv_base")}, (size_t) 4 * N);
            d.mbase[il] = upload_f32(d, {bt(il, "ffn_conv_base")}, (size_t) 4 * N);
        }
        d.kv_all = upload(d, kv);
        part_of(d.kv_all);
        d.kn_all = upload_f32(d, kn, D2HD);
        d.selh = upload(d, {&g.t("selector_hidden.weight")});
        part_of(d.selh);
        if (d.selh.rows != D2RANK || d.selh.cols != N) throw std::runtime_error("dflash2: selector_hidden.weight is not [256][N]");
        d.hnorm = upload_f32(d, {&g.t("enc.output_norm.weight")}, N);
        d.onorm = upload_f32(d, {&g.t("output_norm.weight")}, N);
        d.kc = dnew<uint16_t>(d, (size_t) D2L * D2RING * D2KVD);
        d.vc = dnew<uint16_t>(d, (size_t) D2L * D2RING * D2KVD);
        d.cx = dnew<float>(d, (size_t) MAXT * N);
        d.xin = dnew<float>(d, (size_t) MAXT * N);
        d.kvb = dnew<float>(d, (size_t) MAXT * D2L * 2 * D2KVD);
        d.emb = dnew<float>(d, (size_t) 2 * N);
        d.x = dnew<float>(d, (size_t) D2BLK * N);
        d.xn = dnew<float>(d, (size_t) D2BLK * N);
        d.c = dnew<float>(d, (size_t) D2BLK * N);
        d.dyn = dnew<float>(d, (size_t) D2BLK * D2DYN);
        d.qkvb = dnew<float>(d, (size_t) D2BLK * D2QKV);
        d.ao = dnew<float>(d, (size_t) D2BLK * D2Q);
        d.o = dnew<float>(d, (size_t) D2BLK * N);
        d.gub = dnew<float>(d, (size_t) D2BLK * 2 * D2FF);
        d.h = dnew<float>(d, (size_t) D2BLK * D2FF);
        d.part = dnew<float>(d, (size_t) D2BLK * D2H * D2NP * (D2HD + 2));
        d.hid = dnew<float>(d, (size_t) D2BLK * N);
        d.hq = dmalloc(d, (size_t) D2BLK * q8_1_bytes(N), true);
        d.xq = dmalloc(d, (size_t) D2BLK * q8_1_bytes(D2FF), true);
        d.gout = dnew<float>(d, (size_t) D2BLK * D2RANK);
        d.tv1 = dnew<float>(d, (size_t) D2BLK * D2TS * D2K);
        d.ti1 = dnew<int>(d, (size_t) D2BLK * D2TS * D2K);
        d.tv = dnew<float>(d, (size_t) D2BLK * D2K);
        d.ti = dnew<int>(d, (size_t) D2BLK * D2K);
        d.ctl = dnew<int>(d, 4);
        d.pcx = dnew<float>(d, (size_t) D2RING * N);
        d.ptmp = dnew<float>(d, (size_t) D2WIN * N);
        d.ph16 = dnew<uint16_t>(d, (size_t) D2WIN * N);
        d.ppos = dnew<int>(d, (size_t) D2RING / MAXT + 1);
        d.taps = dnew<float>(d, (size_t) D2TAPS * MAXT * N);
        cudaStream_t ss;
        cudaEvent_t e1, e2;
        ck(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking), "dflash2: stream");
        ck(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming), "dflash2: event");
        ck(cudaEventCreateWithFlags(&e2, cudaEventDisableTiming), "dflash2: event");
        d.side_st = ss, d.ev_fork = e1, d.ev_join = e2;
        ck(cudaEventCreate(&e1), "dflash2: event");
        ck(cudaEventCreate(&e2), "dflash2: event");
        d.ev_b0 = e1, d.ev_b1 = e2;
    }
    for (D2Card& d : cards) {
        ck(cudaSetDevice(d.dev), "dflash2: set");
        d.gpart = dnew<float>(d, std::max<size_t>(part_max, 1));
    }
    const auto hnew = [&](size_t bytes) {
        void* p = nullptr;
        ck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable), "dflash2: page-locked host memory");
        std::memset(p, 0, bytes);
        pinned.push_back(p);
        return p;
    };
    h_tv = (float*) hnew((size_t) NCARD * D2BLK * D2K * 4);
    h_ti = (int*) hnew((size_t) NCARD * D2BLK * D2K * 4);
    h_gate = (float*) hnew((size_t) D2BLK * D2RANK * 4);
    h_emb = (float*) hnew((size_t) 2 * N * 4);
    h_ctl = (int*) hnew(4 * sizeof(int));
    h_pos = (int*) hnew(((size_t) D2RING / MAXT + 1) * sizeof(int));
    h_pcx = (float*) hnew((size_t) D2RING * N * 4);
    std::fprintf(stderr, "dflash2: %s: %d layers, block %d, taps at layers %d %d %d %d %d, mask token %d, on %d card(s)\n", gguf.c_str(), D2L, D2BLK,
                 taps[0], taps[1], taps[2], taps[3], taps[4], mask_token, NCARD);
}

Dflash2::~Dflash2() {
    for (D2Card& d : cards) {
        cudaSetDevice(d.dev);
        if (d.graph) cudaGraphExecDestroy((cudaGraphExec_t) d.graph);
        if (d.side_st) cudaStreamDestroy((cudaStream_t) d.side_st);
        if (d.ev_fork) cudaEventDestroy((cudaEvent_t) d.ev_fork);
        if (d.ev_join) cudaEventDestroy((cudaEvent_t) d.ev_join);
        if (d.ev_b0) cudaEventDestroy((cudaEvent_t) d.ev_b0);
        if (d.ev_b1) cudaEventDestroy((cudaEvent_t) d.ev_b1);
        for (void* p : d.allocs) cudaFree(p);
    }
    for (void* p : pinned) cudaFreeHost(p);
}

void Dflash2::sel_row(const Tensor* t, int id, float* out) const {
    const uint8_t* row = t->data + (size_t) id * t->row_bytes();
    for (int b = 0; b < D2RANK / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        const float d = h2f(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[b * 34 + 2 + j];
    }
}

// the ring's bookkeeping: rows [a, b_write) are about to be written, [a, b_real) of them the model's own
void Dflash2::note_write(int a, int b_real, int b_write) {
    if (a < lo || a > hi) lo = a;   // nothing older joins up with them
    hi = b_real;
    lo = std::max(lo, b_write - D2RING);
    lo = std::min(lo, hi);
}

// ---- the Engine's side
void Engine::d2_attach(Dflash2& d2) {
    if (!mtp_) throw std::runtime_error("d2_attach: the draft layer first (the drafter reads the model's head through its draft vocabulary)");
    d2_ = &d2;
    // the mask token's embedding row, once; the anchor's each block
    embed_token(d2.mask_token, 0, d2.h_emb + N);
    d2.lane = -1, d2.lo = d2.hi = 0, d2.win_pos = -1;
    for (CardBuf* b : cb_)   // a window graph captured without the taps is captured again
        for (CardBuf::GraphSlot& s : b->win_graphs) s.key.clear();
    for (int c = 0; c < NCARD; ++c) {
        D2Card& d = d2.cards[(size_t) c];
        ck(cudaSetDevice(d.dev), "set");
        if (!d.logits) d.logits = dnew<float>(d, (size_t) D2BLK * std::max(1, mtp_->cards[(size_t) c].dv1 - mtp_->cards[(size_t) c].dv0));
    }
    d2_pf_warm();
}

// in a window's layers, around layer l's hc read on card c (phase 0 before it, 1 after): the layer's input rows through fc's block for
// the layer, summed over the layers; after the last of them the rows' k | v go into the rings at the window's positions (b.ctl[0] + t).
// Rows of drafts that fall are overwritten before anything reads them: the next block writes its own rows there, the next window
// the model's.
// Only the rows are copied on the window's stream; the products and the rings' rows run on a stream of their own from the last tap
// on, beside the layers that follow, and the window's end waits for them (d2_window_join). FNX_DFLASH2_SIDE=0: all of it on the
// window's stream.
// FNX_DFLASH2_TAP=0 (an experiment; windows only, the prompt path keeps the mixed rows): the mean of the residual streams, as
// llama.cpp's hc_stream_mean, instead of the layer's mixed input
void Engine::d2_window_tap(int l, int c, CardBuf& b, bool apply, int T, int phase) {
    const int k = d2_->tap_of[l];
    if (k < 0) return;
    D2Card& d = d2_->cards[(size_t) c];
    static const int tap_mode = (int) env_int("FNX_DFLASH2_TAP", 1);
    static const bool side = env_int("FNX_DFLASH2_SIDE", 1) != 0;
    if (phase != (tap_mode == 0 ? 0 : 1)) return;
    float* rows = d.taps + (size_t) k * MAXT * N;
    if (tap_mode == 0) d2_tap_rows(b.R, apply ? b.bo_f : nullptr, b.inj_f, T, rows, b.st);
    else if (side) ck(cudaMemcpyAsync(rows, b.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, b.st), "dflash2: rows");
    else rows = b.mixed;
    if (!side) {
        d2_fc(d, d.fck[k], rows, T, k > 0, b.st);
        if (k == D2TAPS - 1) d2_ingest(*d2_, d, d.cx, T, b.ctl, b.st);
        return;
    }
    if (k < D2TAPS - 1) return;
    ck(cudaEventRecord((cudaEvent_t) d.ev_fork, b.st), "dflash2: fork");
    ck(cudaStreamWaitEvent((cudaStream_t) d.side_st, (cudaEvent_t) d.ev_fork, 0), "dflash2: fork wait");
    for (int j = 0; j < D2TAPS; ++j) d2_fc(d, d.fck[j], d.taps + (size_t) j * MAXT * N, T, j > 0, d.side_st);
    d2_ingest(*d2_, d, d.cx, T, b.ctl, d.side_st);
    ck(cudaEventRecord((cudaEvent_t) d.ev_join, (cudaStream_t) d.side_st), "dflash2: join");
    d.forked = true;
}
void Engine::d2_window_join(int c, CardBuf& b) {
    D2Card& d = d2_->cards[(size_t) c];
    if (!d.forked) return;
    d.forked = false;
    ck(cudaStreamWaitEvent(b.st, (cudaEvent_t) d.ev_join, 0), "dflash2: join wait");
}

// a window of T rows at pos0 is about to run on the current lane (verify): its rows go into the ring
void Engine::d2_note_window(int pos0, int T) {
    Dflash2& d2 = *d2_;
    if (d2.lane != cur_) d2.lane = cur_, d2.lo = d2.hi = pos0;
    d2.note_write(pos0, pos0, pos0 + T);
    d2.win_pos = pos0, d2.win_T = T;
    d2.last_pos = pos0, d2.last_T = T;
}
void Engine::d2_note_commit(int n) {
    Dflash2& d2 = *d2_;
    if (d2.win_pos < 0) return;
    d2.hi = d2.win_pos + n;
    d2.win_pos = -1;
}
void Engine::d2_invalidate() {
    if (!d2_) return;
    d2_->lane = -1, d2_->lo = d2_->hi = 0, d2_->win_pos = -1;
}
void Engine::d2_rewind(int pos) {
    Dflash2& d2 = *d2_;
    if (pos < 0 || d2.lane != cur_) return d2_invalidate();
    d2.win_pos = -1;
    if (pos < d2.lo) d2.lo = d2.hi = pos;
    else d2.hi = std::min(d2.hi, pos);
}

// the block pass of one card (captured as a graph): the block's rows from emb, the layers, the output norm, this card's part of the
// head and its top D2K a row, card 0 also the selector's gate
void Engine::d2_enqueue(int c, void* stream, const std::function<void(const char*, int, const float*, size_t)>* dbg) {
    Dflash2& d2 = *d2_;
    const D2Card& d = d2.cards[(size_t) c];
    const MtpCard& mc = mtp_->cards[(size_t) c];
    cudaStream_t st = (cudaStream_t) stream;
    const int R = D2BLK;
    const float eps = d2.eps, base = d2.rope_base;
    const dim3 cg(grid(N), R);
    const auto see = [&](const char* name, int il, const float* p, size_t n) {   // FNX_DFLASH2_DUMP: a stage's values (an eager pass)
        if (dbg) (*dbg)(name, il, p, n);
    };
    // The block's products run on the engine's own Q8_0 kernels, the input rows as q8_1 (q8s_gemv: tuned for windows of rows on these
    // cards; the drafter's float kernel is bound by its 8 multiply-adds a weight): the block is 2.96 ms instead of 3.69, and as
    // many of its drafts stand (w65). FNX_DFLASH2_Q8=1: only the large ones (q | k | v, the output projection, gate | up, down),
    // 0: every product by the float kernel
    static const int q8 = (int) env_int("FNX_DFLASH2_Q8", 2);
    const auto mm = [&](const D2Mat& m, const float* x, float* y, int ldy, bool big) {   // x: [R][m.cols]
        if (q8 >= 2 || (q8 == 1 && big)) {
            quantize_q8_1(x, d.xq, m.cols, R, st);
            q8s_gemv(m.s, m.rows, m.cols, d.xq, y, ldy, R, st);
        } else {
            gemv(m, x, m.cols, y, ldy, R, d.gpart, st);
        }
    };
    k_d2_block_in<<<grid((size_t) R * N), 256, 0, st>>>(d.emb, d.x, R);
    for (int il = 0; il < D2L; ++il) {
        k_d2_rms<<<R, 256, 0, st>>>(d.x, d.anorm[il], d.xn, eps);
        see("xn", il, d.xn, (size_t) R * N);
        mm(d.aproj[il], d.xn, d.dyn, D2DYN, false);
        see("dyn", il, d.dyn, (size_t) R * D2DYN);
        k_d2_conv<<<cg, 256, 0, st>>>(d.xn, d.dyn, d.abase[il], 0, d.c, 0);
        see("c", il, d.c, (size_t) R * N);
        mm(d.qkv[il], d.c, d.qkvb, D2QKV, true);
        see("qkv", il, d.qkvb, (size_t) R * D2QKV);
        k_d2_headrope<<<dim3(D2H, R), D2HD, 0, st>>>(d.qkvb, D2QKV, d.qn[il], eps, d.ctl, base);
        see("qrope", il, d.qkvb, (size_t) R * D2QKV);
        k_d2_kvstore<<<dim3(D2KVH, R), D2HD, 0, st>>>(d.qkvb + D2Q, D2QKV, d.kn_all + (size_t) il * D2HD, eps, d.ctl, base,
                                                    (__half*) d.kc + (size_t) il * D2RING * D2KVD, (__half*) d.vc + (size_t) il * D2RING * D2KVD);
        k_d2_attn<<<dim3(D2NP, D2KVH * 2), 256, 0, st>>>(d.qkvb, D2QKV, (const __half*) d.kc + (size_t) il * D2RING * D2KVD,
                                                        (const __half*) d.vc + (size_t) il * D2RING * D2KVD, d.ctl, R, d.part);
        k_d2_comb<<<dim3(D2H, R), D2HD, 0, st>>>(d.part, d.ao);
        see("ao", il, d.ao, (size_t) R * D2Q);
        mm(d.wo[il], d.ao, d.o, N, true);
        see("o", il, d.o, (size_t) R * N);
        k_d2_conv<<<cg, 256, 0, st>>>(d.o, d.dyn, d.abase[il], 1, d.x, 1);
        see("xa", il, d.x, (size_t) R * N);
        k_d2_rms<<<R, 256, 0, st>>>(d.x, d.fnorm[il], d.xn, eps);
        mm(d.mproj[il], d.xn, d.dyn, D2DYN, false);
        k_d2_conv<<<cg, 256, 0, st>>>(d.xn, d.dyn, d.mbase[il], 0, d.c, 0);
        see("c2", il, d.c, (size_t) R * N);
        mm(d.gu[il], d.c, d.gub, 2 * D2FF, true);
        see("gu", il, d.gub, (size_t) R * 2 * D2FF);
        k_d2_swiglu<<<grid((size_t) R * D2FF), 256, 0, st>>>(d.gub, d.h, R);
        see("h", il, d.h, (size_t) R * D2FF);
        mm(d.down[il], d.h, d.o, N, true);
        see("o2", il, d.o, (size_t) R * N);
        k_d2_conv<<<cg, 256, 0, st>>>(d.o, d.dyn, d.mbase[il], 1, d.x, 1);
        see("x", il, d.x, (size_t) R * N);
    }
    // rows 1 .. R - 1: the output norm, the head over this card's part of the draft vocabulary, the top D2K a row
    k_d2_rms<<<R - 1, 256, 0, st>>>(d.x + N, d.onorm, d.hid, eps);
    const int nv = mc.dv1 - mc.dv0;
    if (nv > 0) {
        quantize_q8_1(d.hid, d.hq, N, R - 1, st);
        const DW& W = mc.head;   // as Engine::dense, on this stream and into the drafter's own rows
        if (W.s.q && W.type == T_Q6_K) q16_gemv(W.s.q, reinterpret_cast<const float*>(W.s.d), W.n_out, W.n_in, d.hq, d.logits, W.n_out, R - 1, st);
        else if (W.s.q) q8s_gemv(W.s, W.n_out, W.n_in, d.hq, d.logits, W.n_out, R - 1, st);
        else throw std::runtime_error("dflash2: the draft head is not in the split layout");
        const int span = (nv + D2TS - 1) / D2TS;
        k_d2_top16<<<dim3(R - 1, D2TS), 128, 0, st>>>(d.logits, nullptr, nv, nv, span, d.tv1, d.ti1);
        k_d2_top16<<<dim3(R - 1, 1), 128, 0, st>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, d.tv, d.ti);
    }
    if (c == 0) gemv(d.selh, d.hid, N, d.gout, D2RANK, R - 1, d.gpart, st);
}

// the block for the anchor (the token the next window starts with, at position P = pos()) on every card: afterwards d2_row() gives
// each row's candidates. False when the drafter's context does not reach P (nothing ran). The block runs on the cards' drafter
// streams: d2_block_start() only queues it there (the block's graph, captured at its first use), d2_block_wait() fetches it
bool Engine::d2_block_start(int anchor) {
    if (!d2_ready()) return false;
    Dflash2& d2 = *d2_;
    const int P = pos_;
    if (P + D2BLK > max_ctx_ || !lanes_[(size_t) cur_].images.empty() || anchor < 0 || anchor >= m_.vocab) return false;
    d2.t_start = std::chrono::steady_clock::now();
    d2.anchor = anchor;
    embed_token(anchor, P, d2.h_emb);
    d2.h_ctl[0] = P, d2.h_ctl[1] = d2.lo;
    d2.note_write(P, P, P + D2BLK);   // the block's own rows
    for (int c = 0; c < NCARD; ++c) {
        D2Card& d = d2.cards[(size_t) c];
        ck(cudaSetDevice(cb_[c]->dev), "set");
        cudaStream_t st = (cudaStream_t) d.side_st;
        if (!d.graph) {
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "dflash2: begin capture");
            d2_enqueue(c, st);
            cudaGraph_t g;
            ck(cudaStreamEndCapture(st, &g), "dflash2: end capture");
            cudaGraphExec_t ex;
            ck(cudaGraphInstantiate(&ex, g, 0), "dflash2: graph");
            ck(cudaGraphDestroy(g), "dflash2: graph");
            d.graph = ex;
        }
        ck(cudaMemcpyAsync(d.emb, d2.h_emb, (size_t) 2 * N * 4, cudaMemcpyHostToDevice, st), "dflash2: embeddings");
        ck(cudaMemcpyAsync(d.ctl, d2.h_ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, st), "dflash2: ctl");
        ck(cudaEventRecord((cudaEvent_t) d.ev_b0, st), "event");
        ck(cudaGraphLaunch((cudaGraphExec_t) d.graph, st), "dflash2: graph launch");
        ck(cudaEventRecord((cudaEvent_t) d.ev_b1, st), "event");
        ck(cudaMemcpyAsync(d2.h_tv + (size_t) c * D2BLK * D2K, d.tv, (size_t) (D2BLK - 1) * D2K * 4, cudaMemcpyDeviceToHost, st), "dflash2: top v");
        ck(cudaMemcpyAsync(d2.h_ti + (size_t) c * D2BLK * D2K, d.ti, (size_t) (D2BLK - 1) * D2K * 4, cudaMemcpyDeviceToHost, st), "dflash2: top i");
        if (c == 0) ck(cudaMemcpyAsync(d2.h_gate, d.gout, (size_t) (D2BLK - 1) * D2RANK * 4, cudaMemcpyDeviceToHost, st), "dflash2: gate");
    }
    d2.pending = true;
    ++d2.n_started;
    return true;
}

bool Engine::d2_block_wait() {
    Dflash2& d2 = *d2_;
    if (!d2.pending) return false;
    d2.pending = false;
    const int P = d2.h_ctl[0], anchor = d2.anchor;
    const auto t0 = std::chrono::steady_clock::now();
    float gpu_ms = 0.f;
    for (int c = 0; c < NCARD; ++c) {
        const D2Card& d = d2.cards[(size_t) c];
        ck(cudaSetDevice(cb_[c]->dev), "set");
        ck(cudaStreamSynchronize((cudaStream_t) d.side_st), "dflash2: sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, (cudaEvent_t) d.ev_b0, (cudaEvent_t) d.ev_b1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
    }
    const auto t1 = std::chrono::steady_clock::now();
    last_draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_draft_gpu_ms = gpu_ms;
    ++d2.n_blocks, d2.block_ms += std::chrono::duration<double, std::milli>(t1 - d2.t_start).count(), d2.gpu_ms += gpu_ms;
    // FNX_DFLASH2_DUMP=<dir> (checking, engine-q35/d2_ref.py): the process's FNX_DFLASH2_DUMP_AT-th block (default 3) as card 0 has it: its
    // inputs (the embedding rows, the rings), its residual and hidden rows, the selector's gate, the last window's fc sums
    static const char* dump = std::getenv("FNX_DFLASH2_DUMP");
    static const long dump_at = (long) env_int("FNX_DFLASH2_DUMP_AT", 3);
    if (dump && dump[0] && d2.n_blocks == dump_at) {
        const D2Card& d = d2.cards[0];
        ck(cudaSetDevice(d.dev), "set");
        const auto put = [&](const char* name, const void* dev, const void* host, size_t bytes) {
            std::vector<char> buf(bytes);
            if (dev) ck(cudaMemcpy(buf.data(), dev, bytes, cudaMemcpyDeviceToHost), "dflash2: dump");
            else std::memcpy(buf.data(), host, bytes);
            std::FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "wb");
            if (!f || std::fwrite(buf.data(), 1, bytes, f) != bytes) std::fprintf(stderr, "dflash2: cannot write %s/%s\n", dump, name);
            if (f) std::fclose(f);
        };
        {   // the block again, eagerly, each stage's values to L<layer>.<stage>.bin
            const std::function<void(const char*, int, const float*, size_t)> dbg = [&](const char* name, int il, const float* p, size_t n) {
                ck(cudaStreamSynchronize((cudaStream_t) d.side_st), "dflash2: dump sync");
                put(("L" + std::to_string(il) + "." + name + ".bin").c_str(), p, nullptr, n * 4);
            };
            d2_enqueue(0, d.side_st, &dbg);
            ck(cudaStreamSynchronize((cudaStream_t) d.side_st), "dflash2: dump sync");
        }
        put("emb.bin", nullptr, d2.h_emb, (size_t) 2 * N * 4);
        put("kc.bin", d.kc, nullptr, (size_t) D2L * D2RING * D2KVD * 2);
        put("vc.bin", d.vc, nullptr, (size_t) D2L * D2RING * D2KVD * 2);
        put("x.bin", d.x, nullptr, (size_t) D2BLK * N * 4);
        put("hid.bin", d.hid, nullptr, (size_t) (D2BLK - 1) * N * 4);
        put("gate.bin", nullptr, d2.h_gate, (size_t) (D2BLK - 1) * D2RANK * 4);
        put("cx.bin", d.cx, nullptr, (size_t) MAXT * N * 4);
        put("tv.bin", nullptr, d2.h_tv, (size_t) NCARD * D2BLK * D2K * 4);
        put("ti.bin", nullptr, d2.h_ti, (size_t) NCARD * D2BLK * D2K * 4);
        std::FILE* f = std::fopen((std::string(dump) + "/meta.txt").c_str(), "w");
        if (f) {
            std::fprintf(f, "P %d\nlo %d\nanchor %d\nmask %d\nwin_pos %d\nwin_T %d\ndv0 %d\ndv1 %d\nncard %d\n", P, d2.h_ctl[1], anchor, d2.mask_token,
                         d2.last_pos, d2.last_T, mtp_->cards[0].dv0, mtp_->cards[0].dv1, NCARD);
            std::fclose(f);
        }
        std::fprintf(stderr, "dflash2: block %ld (position %d) dumped to %s\n", d2.n_blocks, P, dump);
    }
    // FNX_DFLASH2_PROF=1 (measuring): the process's 60th block again on card 0, eagerly with a sync after every stage: where a
    // block's time goes (each stage's launches and its wait included; the graph's own run is the "cards" time of d2_stats)
    static const bool prof = env_int("FNX_DFLASH2_PROF", 0) != 0;
    if (prof && d2.n_blocks == 60) {
        const D2Card& d = d2.cards[0];
        ck(cudaSetDevice(d.dev), "set");
        std::vector<std::pair<std::string, double>> acc;
        auto tp = std::chrono::steady_clock::now();
        const auto mark = [&](const char* name) {
            ck(cudaStreamSynchronize((cudaStream_t) d.side_st), "dflash2: prof sync");
            const auto t = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t - tp).count();
            tp = t;
            for (auto& a : acc)
                if (a.first == name) { a.second += ms; return; }
            acc.emplace_back(name, ms);
        };
        const std::function<void(const char*, int, const float*, size_t)> dbg = [&](const char* name, int, const float*, size_t) { mark(name); };
        d2_enqueue(0, d.side_st, &dbg);
        mark("head");
        double tot = 0.0;
        for (const auto& a : acc) tot += a.second;
        std::fprintf(stderr, "dflash2 prof (eager, a sync a stage), %.2f ms:", tot);
        for (const auto& a : acc) std::fprintf(stderr, " %s %.3f", a.first.c_str(), a.second);
        std::fprintf(stderr, "\n");
    }
    return true;
}

bool Engine::d2_block(int anchor) {
    if (!d2_block_start(anchor)) return false;
    d2_block_wait();
    last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d2_->t_start).count();
    return true;
}

// after d2_block(): draft e's candidates (e = 0: the token after the anchor) given the token before it (the anchor, then the drafts
// chosen so far), as (score, token), the best first: the cards' top D2K of the block's row e + 1 merged, score = logit + <A[prev] *
// gate, B[candidate]> (the selector). Their softmax is the drafter's distribution over them
std::vector<std::pair<float, int>> Engine::d2_row(int e, int prev) const {
    std::vector<std::pair<float, int>> out;
    const Dflash2& d2 = *d2_;
    if (e < 0 || e >= D2BLK - 1 || prev < 0 || prev >= m_.vocab) return out;
    float A[D2RANK], B[D2RANK];
    d2.sel_row(d2.sel_prev, prev, A);
    const float* gv = d2.h_gate + (size_t) e * D2RANK;
    for (int r = 0; r < D2RANK; ++r) A[r] *= gv[r];
    int at[NCARD] = {};
    while ((int) out.size() < D2K) {   // the cards' lists merged (each sorted: values down)
        int best = -1;
        float bv = 0.f;
        for (int c = 0; c < NCARD; ++c) {
            if (at[c] >= D2K || mtp_->cards[(size_t) c].dv1 <= mtp_->cards[(size_t) c].dv0) continue;
            if (d2.h_ti[((size_t) c * D2BLK + e) * D2K + at[c]] < 0) { at[c] = D2K; continue; }
            const float v = d2.h_tv[((size_t) c * D2BLK + e) * D2K + at[c]];
            if (best < 0 || v > bv) best = c, bv = v;
        }
        if (best < 0) break;
        const int i = d2.h_ti[((size_t) best * D2BLK + e) * D2K + at[best]++];
        const int di = mtp_->cards[(size_t) best].dv0 + i;
        if (di < 0 || di >= (int) mtp_->vocab.size()) continue;
        const int tok = mtp_->vocab[(size_t) di];
        d2.sel_row(d2.sel_next, tok, B);
        float a = 0.0f;
        for (int r = 0; r < D2RANK; ++r) a += A[r] * B[r];
        const float sc = bv + a;
        if (std::isfinite(sc)) out.emplace_back(sc, tok);
    }
    std::sort(out.begin(), out.end(), [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
    });
    return out;
}

bool Engine::d2_ready() const { return d2_ && d2_->lane == cur_ && d2_->hi == pos_; }

std::string Engine::d2_stats() const {
    if (!d2_ || d2_->n_blocks == 0) return "";
    char buf[200];
    std::snprintf(buf, sizeof buf, "dflash2: %ld blocks used of %ld started, %.2f ms from start to fetched (cards %.2f ms)", d2_->n_blocks, d2_->n_started,
                  d2_->block_ms / (double) d2_->n_blocks, d2_->gpu_ms / (double) d2_->n_blocks);
    return buf;
}

}  // namespace fnx

#endif   // FNX_Q35
