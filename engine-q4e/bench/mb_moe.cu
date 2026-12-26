// mb_moe.cu: q4e's microbenchmark of the window's MoE kernels (4 Dec 2026): k_w_moe_gu3 / k_w_moe_down3 (q4e_win.cuh) with
// random K-quant experts laid out as the engine loads them (256 experts, gate|up 256 rows x 2048, down 2048 rows x 256 with Q6_K
// padded to 224 bytes), 8 random experts a token, T = 1..5, on card 0, 200 launches in a CUDA graph. Prints us a launch and GB/s
// of distinct expert bytes; checks every variant against RPW 2. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_moe mb_moe.cu
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

#include "q4e_win.cuh"

using namespace q4e;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)


// variants of k_w_moe_gu3 (the same per-row sums): WPB warps a block; EARLY: the rows' weights loaded before x is staged;
// k_gu_p: each warp walks rows with a stride, the next row's weights loaded while this one is computed
template <int TY, int RPW, int WPB, bool EARLY>
__global__ void __launch_bounds__(WPB * 32) k_gu_v(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                    const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[N / 32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    KQ<TY> g[RPW], u[RPW];
    auto load = [&] {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int w = min((blockIdx.y * RPW + i) * WPB + warp, 8 * rows - 1);
            const int k = w / rows, r = w % rows;
            const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
            kq_load<TY>(G + off, qq, g[i]);
            kq_load<TY>(U + off, qq, u[i]);
        }
    };
    if (EARLY) load();
    stage68<false>(x + t * N, xs, sx, N);
    __syncthreads();
    if (!EARLY) load();
    const float* xq = xs + 68 * pc;
    const float s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int w = (blockIdx.y * RPW + i) * WPB + warp;
        float a = kq_dot<TY>(g[i], qq, xq, s0, s1), b = kq_dot<TY>(u[i], qq, xq, s0, s1);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0 && w < 8 * rows) h[t * 8 * rows + w] = silu(a) * b;
    }
}
template <int TY, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_gu_p(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                    const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[N / 32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    const int W = 8 * rows, stride = gridDim.y * WPB, w0 = blockIdx.y * WPB + warp;
    KQ<TY> ga, ua, gb, ub;
    auto load = [&](int w, KQ<TY>& g, KQ<TY>& u) {
        const int k = w / rows, r = w % rows;
        const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        kq_load<TY>(G + off, qq, g);
        kq_load<TY>(U + off, qq, u);
    };
    auto comp = [&](int w, const KQ<TY>& g, const KQ<TY>& u, const float* xq, float s0, float s1) {
        float a = kq_dot<TY>(g, qq, xq, s0, s1), b = kq_dot<TY>(u, qq, xq, s0, s1);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) h[t * 8 * rows + w] = silu(a) * b;
    };
    if (w0 < W) load(w0, ga, ua);
    stage68<false>(x + t * N, xs, sx, N);
    __syncthreads();
    const float* xq = xs + 68 * pc;
    const float s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    for (int w = w0; w < W; w += 2 * stride) {
        if (w + stride < W) load(w + stride, gb, ub);
        comp(w, ga, ua, xq, s0, s1);
        if (w + stride < W) {
            if (w + 2 * stride < W) load(w + 2 * stride, ga, ua);
            comp(w + stride, gb, ub, xq, s0, s1);
        }
    }
}


// x in registers (4 Dec 2026, 22:20): a lane's 64 values of x (its piece) copied once from shared memory into 16 float4 and used for
// all its rows, instead of 4 shared reads per 16 weights a row; kq_dot's sums in kq_dot's order (the same bits)
template <int TY>
__device__ __forceinline__ float kq_dot_r(const KQ<TY>& r, int q, const float4 (&x4)[16], float s0, float s1) {
    if constexpr (TY == T_Q6_K) {
        const int n = q >> 1, o = q & 1;
        const int sh0 = 2 * o, sh1 = 2 * o + 4;
        float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const float4 f0 = u8x4((r.wl[wi] & 0x0F0F0F0Fu) | (((r.wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
            const float4 f1 = u8x4(((r.wl[wi] >> 4) & 0x0F0F0F0Fu) | (((r.wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
            const float4 xa = x4[wi], xb = x4[8 + wi];
            if (wi < 4) {
                a00 += f0.x * xa.x, a10 += f1.x * xb.x;
                a00 += f0.y * xa.y, a10 += f1.y * xb.y;
                a00 += f0.z * xa.z, a10 += f1.z * xb.z;
                a00 += f0.w * xa.w, a10 += f1.w * xb.w;
            } else {
                a01 += f0.x * xa.x, a11 += f1.x * xb.x;
                a01 += f0.y * xa.y, a11 += f1.y * xb.y;
                a01 += f0.z * xa.z, a11 += f1.z * xb.z;
                a01 += f0.w * xa.w, a11 += f1.w * xb.w;
            }
        }
        const int r0 = 8 * n + 2 * o, r1 = 8 * n + 2 * (o + 2);
        const int c0 = (int8_t) byte_u4(r.sv, r0), c1 = (int8_t) byte_u4(r.sv, r0 + 1), c2 = (int8_t) byte_u4(r.sv, r1),
                  c3 = (int8_t) byte_u4(r.sv, r1 + 1);
        return r.d * (c0 * a00 + c1 * a01 + c2 * a10 + c3 * a11);
    } else {
        int sc0, m0, sc1, m1;
        kq_scale_min(2 * q, r.hd, sc0, m0);
        kq_scale_min(2 * q + 1, r.hd, sc1, m1);
        __half_raw h0, h1;
        h0.x = (unsigned short) (r.hd.x & 0xFFFF);
        h1.x = (unsigned short) (r.hd.x >> 16);
        const float d = __half2float(__half(h0)), dm = __half2float(__half(h1));
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t lo = r.w[wi] & 0x0F0F0F0Fu, hi = (r.w[wi] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                lo |= ((r.hh[wi] >> (2 * q)) & 0x01010101u) << 4;
                hi |= ((r.hh[wi] >> (2 * q + 1)) & 0x01010101u) << 4;
            }
            const float4 fl = u8x4(lo, 0.f), fh = u8x4(hi, 0.f);
            const float4 xa = x4[wi], xb = x4[8 + wi];
            a0 += fl.x * xa.x, a1 += fh.x * xb.x;
            a0 += fl.y * xa.y, a1 += fh.y * xb.y;
            a0 += fl.z * xa.z, a1 += fh.z * xb.z;
            a0 += fl.w * xa.w, a1 += fh.w * xb.w;
        }
        return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
    }
}
template <int TY, int RPW>
__global__ void __launch_bounds__(256) k_gu_xr(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[N / 32];
    stage68<false>(x + t * N, xs, sx, N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    float4 x4[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) x4[c] = *(const float4*) (xs + 68 * pc + 4 * c);
    const float s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    KQ<TY> g[RPW], u[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int w = min((blockIdx.y * RPW + i) * 8 + warp, 8 * rows - 1);
        const int k = w / rows, r = w % rows;
        const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        kq_load<TY>(G + off, qq, g[i]);
        kq_load<TY>(U + off, qq, u[i]);
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int w = (blockIdx.y * RPW + i) * 8 + warp;
        float a = kq_dot_r<TY>(g[i], qq, x4, s0, s1), b = kq_dot_r<TY>(u[i], qq, x4, s0, s1);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0 && w < 8 * rows) h[t * 8 * rows + w] = silu(a) * b;
    }
}
template <int TY, int RPW>
__global__ void __launch_bounds__(256) k_down_xr(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel,
                                                  const float* __restrict__ wsel, const float* __restrict__ h, float* __restrict__ y) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float hs[32 * 68];
    __shared__ float sx[64];
    stage68<TY == T_Q6_K>(h + t * 8 * 256, hs, TY == T_Q6_K ? nullptr : sx, 8 * 256);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = lane >> 2, qq = lane & 3, pc = 4 * k + qq;
    float4 x4[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) x4[c] = *(const float4*) (hs + 68 * pc + 4 * c);
    const float s0 = TY == T_Q6_K ? 0.f : sx[2 * pc], s1 = TY == T_Q6_K ? 0.f : sx[2 * pc + 1];
    const float wk = wsel[t * 8 + k];
    const size_t eoff = (size_t) sel[t * 8 + k] * ebytes;
    KQ<TY> dq[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) kq_load<TY>(Dw + eoff + (size_t) ((blockIdx.y * RPW + i) * 8 + warp) * rb, qq, dq[i]);
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = (blockIdx.y * RPW + i) * 8 + warp;
        float v = wk * kq_dot_r<TY>(dq[i], qq, x4, s0, s1);
        v = warp_sum(v);
        if (lane == 0) y[t * N + r] = 0.f + v;
    }
}

// the parts of k_w_moe_gu3 apart: MODE 1 loads only (the words xor'ed), MODE 2 computes only (quarters made from the lane, no loads)
template <int TY, int MODE>
__global__ void __launch_bounds__(256) k_gu_part(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                 const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[N / 32];
    stage68<false>(x + t * N, xs, sx, N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    const float* xq = xs + 68 * pc;
    const float s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    const int w = min(blockIdx.y * 8 + warp, 8 * rows - 1);
    const int k = w / rows, r = w % rows;
    KQ<TY> g, u;
    if (MODE == 1) {
        const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        kq_load<TY>(G + off, qq, g);
        kq_load<TY>(U + off, qq, u);
        unsigned v = g.hd.x ^ u.hd.y;
#pragma unroll
        for (int i = 0; i < 8; ++i) v ^= g.w[i] ^ u.w[i];
        if (v == 0x9e3779b9u) h[t * 8 * rows + w] = 1.f;
    } else {
        g.hd = make_uint4(0x1c003c00u ^ (lane << 3), 0x12345678u + w, 0x9abcdef0u ^ lane, 0x0f0f0f0fu);
        u.hd = make_uint4(0x1c003c00u ^ (lane << 5), 0x87654321u + w, 0x0fedcba9u ^ lane, 0xf0f0f0f0u);
#pragma unroll
        for (int i = 0; i < 8; ++i) g.w[i] = 0x01234567u * (i + 1) + w, u.w[i] = 0x76543210u * (i + 3) + lane;
        if constexpr (TY == T_Q5_K) {
#pragma unroll
            for (int i = 0; i < 8; ++i) g.hh[i] = 0x55aa55aau + i + w, u.hh[i] = 0xaa55aa55u + i + lane;
        }
        float a = kq_dot<TY>(g, qq, xq, s0, s1), b = kq_dot<TY>(u, qq, xq, s0, s1);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) h[t * 8 * rows + w] = silu(a) * b;
    }
}


// gate|up Q4_K with the nibbles turned to floats in place (LOP3 with the 2^23 magic, no PRMT): nibble k of a word at bits 4k
// (k = 0..4) or, from w >> 16, at bits 4..12; x staged times 2^-(the nibble's bit place), so every product and sum is the same
// as k_w_moe_gu3's (mb_isa.cu: PRMT runs at half rate on sm_60)
__device__ __forceinline__ float nib(uint32_t w, uint32_t mask) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(mask), "r"(0x4B000000u));
    return __uint_as_float(r) - 8388608.f;
}
// a 64-value piece's place scales: lo (first 32) by byte j of a word: 1, 2^-8, 2^-16, 2^-8; hi (last 32): 2^-4, 2^-12, 2^-4, 2^-12
__device__ __forceinline__ float nscale(int i) {
    const int j = i & 3;
    if (i < 32) return j == 0 ? 1.f : j == 2 ? 1.52587890625e-05f : 0.00390625f;
    return (j & 1) ? 0.000244140625f : 0.0625f;
}
template <int RPW>
__global__ void __launch_bounds__(256) k_gu_nib(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[N / 32];
    for (int j = threadIdx.x; j < N / 4; j += blockDim.x) {
        const float4 v = *(const float4*) (x + t * N + 4 * j);
        const int i = 4 * j, o = i & 63;
        *(float4*) (xs + 68 * (i >> 6) + o) = make_float4(v.x * nscale(o), v.y * nscale(o + 1), v.z * nscale(o + 2), v.w * nscale(o + 3));
    }
    __syncthreads();
    for (int c = threadIdx.x; c < N / 32; c += blockDim.x) {   // the sums of x as it is (each value times its scale's inverse: exact)
        const float* p = xs + 68 * (c >> 1) + 32 * (c & 1);
        float a = 0.f;
        for (int l = 0; l < 32; ++l) a += p[l] * (1.f / nscale(32 * (c & 1) + l));
        sx[c] = a;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    const float* xq = xs + 68 * pc;
    const float s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    KQ<T_Q4_K> g[RPW], u[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int w = min((int) (blockIdx.y * RPW + i) * 8 + warp, 8 * rows - 1);
        const int k = w / rows, r = w % rows;
        const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<T_Q4_K>::B;
        kq_load<T_Q4_K>(G + off, qq, g[i]);
        kq_load<T_Q4_K>(U + off, qq, u[i]);
    }
    auto dot = [&](const KQ<T_Q4_K>& r) {
        int sc0, m0, sc1, m1;
        kq_scale_min(2 * qq, r.hd, sc0, m0);
        kq_scale_min(2 * qq + 1, r.hd, sc1, m1);
        __half_raw h0, h1;
        h0.x = (unsigned short) (r.hd.x & 0xFFFF);
        h1.x = (unsigned short) (r.hd.x >> 16);
        const float d = __half2float(__half(h0)), dm = __half2float(__half(h1));
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint32_t w0 = r.w[wi], w1 = w0 >> 16;
            const float4 xa = *(const float4*) (xq + 4 * wi), xb = *(const float4*) (xq + 32 + 4 * wi);
            a0 += nib(w0, 0xFu) * xa.x, a1 += nib(w0, 0xF0u) * xb.x;
            a0 += nib(w0, 0xF00u) * xa.y, a1 += nib(w0, 0xF000u) * xb.y;
            a0 += nib(w0, 0xF0000u) * xa.z, a1 += nib(w1, 0xF0u) * xb.z;
            a0 += nib(w1, 0xF00u) * xa.w, a1 += nib(w1, 0xF000u) * xb.w;
        }
        return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
    };
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int w = (blockIdx.y * RPW + i) * 8 + warp;
        float a = dot(g[i]), b = dot(u[i]);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0 && w < 8 * rows) h[t * 8 * rows + w] = silu(a) * b;
    }
}

template <class F>
static float time_graph(cudaStream_t st, F launch, int reps = 200) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < reps; ++i) launch();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    return 1e3f * ms / reps;
}

// random superblocks with sane d / dmin halves (so sums stay finite)
static void fill_kq(std::vector<uint8_t>& v, size_t sb_bytes, int type, std::mt19937& rng) {
    for (auto& b : v) b = (uint8_t) rng();
    for (size_t o = 0; o + sb_bytes <= v.size(); o += sb_bytes) {
        const __half d = __float2half(1e-3f), dm = __float2half(5e-4f);
        if (type == T_Q6_K) {
            std::memcpy(&v[o + 208], &d, 2);
        } else {
            std::memcpy(&v[o], &d, 2);
            std::memcpy(&v[o + 2], &dm, 2);
        }
    }
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(5);
    constexpr int NE = 256, ROWS = 256;
    struct Ty {
        int gu, dn;
    };
    for (Ty ty : {Ty{T_Q4_K, T_Q6_K}, Ty{T_Q5_K, T_Q5_K}}) {
        const size_t gsb = ty.gu == T_Q4_K ? 144 : 176, grb = gsb * (N / 256), geb = grb * ROWS;
        const size_t dsb = ty.dn == T_Q6_K ? Q6K_SB : 176, drb = dsb, deb = drb * N;
        std::vector<uint8_t> hg(geb * NE), hu(geb * NE), hd(deb * NE);
        fill_kq(hg, gsb, ty.gu, rng);
        fill_kq(hu, gsb, ty.gu, rng);
        fill_kq(hd, dsb, ty.dn, rng);
        uint8_t *G, *U, *Dw;
        CK(cudaMalloc(&G, hg.size()));
        CK(cudaMalloc(&U, hu.size()));
        CK(cudaMalloc(&Dw, hd.size()));
        CK(cudaMemcpy(G, hg.data(), hg.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(U, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(Dw, hd.data(), hd.size(), cudaMemcpyHostToDevice));
        std::vector<float> hx(TMAX * N), hw(TMAX * 8);
        for (auto& v : hx) v = ((int) (rng() % 2001) - 1000) * 1e-3f;
        for (auto& v : hw) v = 0.125f;
        std::vector<int> hs(TMAX * 8);
        for (int t = 0; t < TMAX; ++t) {
            std::set<int> used;
            for (int k = 0; k < 8; ++k) {
                int e;
                do e = (int) (rng() % NE); while (used.count(e));
                used.insert(e);
                hs[t * 8 + k] = e;
            }
        }
        float *x, *wsel, *h, *y0, *y1;
        int* sel;
        CK(cudaMalloc(&x, hx.size() * 4));
        CK(cudaMalloc(&wsel, hw.size() * 4));
        CK(cudaMalloc(&sel, hs.size() * 4));
        CK(cudaMalloc(&h, (size_t) TMAX * 8 * ROWS * 4));
        CK(cudaMalloc(&y0, (size_t) TMAX * N * 4));
        CK(cudaMalloc(&y1, (size_t) TMAX * N * 4));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(wsel, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(sel, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        auto run = [&](auto gt, auto dt) {
            constexpr int TG_ = decltype(gt)::value, TD = decltype(dt)::value;
            for (int T = 1; T <= 5; T += 2) {
                std::set<int> uniq(hs.begin(), hs.begin() + 8 * T);
                const double gbytes = (double) uniq.size() * 2 * geb, dbytes = (double) uniq.size() * deb;
                std::vector<float> ref((size_t) T * 8 * ROWS), got(ref.size());
                CK(cudaMemset(h, 0, (size_t) TMAX * 8 * ROWS * 4));
                const float t0 = time_graph(st, [&] {
                    k_w_moe_gu3<TG_, 1><<<dim3(T, (8 * ROWS + 7) / 8), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS);
                });
                CK(cudaMemcpy(ref.data(), h, ref.size() * 4, cudaMemcpyDeviceToHost));
                std::printf("gu %d T %d (%2zu experts): gu3 r1 %5.1f us (%3.0f GB/s)", TG_, T, uniq.size(), t0, gbytes / t0 / 1e3);
                auto cand = [&](const char* nm, auto launch) {
                    CK(cudaMemset(h, 0, (size_t) TMAX * 8 * ROWS * 4));
                    const float t1 = time_graph(st, launch);
                    CK(cudaMemcpy(got.data(), h, got.size() * 4, cudaMemcpyDeviceToHost));
                    std::printf(" | %s %5.1f (%3.0f)%s", nm, t1, gbytes / t1 / 1e3, std::memcmp(ref.data(), got.data(), ref.size() * 4) ? " DIFF" : "");
                };
                if constexpr (TG_ == T_Q4_K) {
                    cand("nib r1", [&] { k_gu_nib<1><<<dim3(T, (8 * ROWS + 7) / 8), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                    cand("nib r2", [&] { k_gu_nib<2><<<dim3(T, (8 * ROWS + 15) / 16), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                    cand("gu3 r2", [&] { k_w_moe_gu3<TG_, 2><<<dim3(T, (8 * ROWS + 15) / 16), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                }
                cand("xr r1", [&] { k_gu_xr<TG_, 1><<<dim3(T, (8 * ROWS + 7) / 8), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                cand("xr r2", [&] { k_gu_xr<TG_, 2><<<dim3(T, (8 * ROWS + 15) / 16), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                cand("xr r4", [&] { k_gu_xr<TG_, 4><<<dim3(T, (8 * ROWS + 31) / 32), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS); });
                // the gate|up kernels above leave h as gu3 makes it (all the same bits), down reads it
                CK(cudaMemset(h, 0, (size_t) TMAX * 8 * ROWS * 4));
                k_w_moe_gu3<TG_, 1><<<dim3(T, (8 * ROWS + 7) / 8), 256, 0, st>>>(G, U, grb, geb, sel, x, h, ROWS);
                // down: the reference is down3 rpw 2 on the same h
                std::vector<float> dref((size_t) T * N), dgot(dref.size());
                const float d0 = time_graph(st, [&] {
                    k_w_moe_down3<TD, 2, false><<<dim3(T, N / 16), 256, 0, st>>>(Dw, drb, deb, sel, wsel, h, y0, nullptr, nullptr, nullptr, nullptr, 0);
                });
                CK(cudaMemcpy(dref.data(), y0, dref.size() * 4, cudaMemcpyDeviceToHost));
                std::printf(" || down3 r2 %5.1f (%3.0f)", d0, dbytes / d0 / 1e3);
                auto dcand = [&](const char* nm, auto launch) {
                    CK(cudaMemset(y1, 0, (size_t) TMAX * N * 4));
                    const float t1 = time_graph(st, launch);
                    CK(cudaMemcpy(dgot.data(), y1, dgot.size() * 4, cudaMemcpyDeviceToHost));
                    std::printf(" | %s %5.1f (%3.0f)%s", nm, t1, dbytes / t1 / 1e3, std::memcmp(dref.data(), dgot.data(), dref.size() * 4) ? " DIFF" : "");
                };
                dcand("dxr r2", [&] { k_down_xr<TD, 2><<<dim3(T, N / 16), 256, 0, st>>>(Dw, drb, deb, sel, wsel, h, y1); });
                dcand("dxr r4", [&] { k_down_xr<TD, 4><<<dim3(T, N / 32), 256, 0, st>>>(Dw, drb, deb, sel, wsel, h, y1); });
                std::printf("\n");
            }
        };
        if (ty.gu == T_Q4_K) run(std::integral_constant<int, T_Q4_K>{}, std::integral_constant<int, T_Q6_K>{});
        else run(std::integral_constant<int, T_Q5_K>{}, std::integral_constant<int, T_Q5_K>{});
        CK(cudaFree(G));
        CK(cudaFree(U));
        CK(cudaFree(Dw));
    }
    return 0;
}
