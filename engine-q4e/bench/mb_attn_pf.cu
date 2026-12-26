// mb_attn_pf.cu (5 Dec 2026): the chunked read's QSA attention (k_w_attn3 over each token's 2,051 selected positions, blocks
// (G, T) + k_pf_attn3c) on card 0 at a depth of ~36k: us a token and the K / V bytes' rate, for G = 4 / 8 / 16 / 32 blocks a token,
// k_attn3_ilp (the score's 256 products in 4 partial sums) and q4e_pf.cuh's k_pf_qsa (K into registers): other bits, compared by
// the largest relative difference.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_attn_pf mb_attn_pf.cu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "q4e_pf.cuh"

using namespace q4e;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

// k_w_attn3 with the score's dot product in 4 partial sums (the 256-long chain of dependent FMAs cut to 4 of 64)
__global__ void __launch_bounds__(256) k_attn3_ilp(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                                                   const int* __restrict__ ppos, const int* __restrict__ pl, const int* __restrict__ pln, int plstride,
                                                   float scale, float* __restrict__ part, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool sparse = pl && pln[t] > 0;
    const int n = sparse ? pln[t] : ppos[0] + t + 1;
    const int* plist = sparse ? pl + (size_t) t * plstride : nullptr;
    const int ntile = (n + 31) / 32;
    if ((int) blockIdx.x >= ntile) return;
    __shared__ __align__(16) float qs[8][256];
    __shared__ float kv[32][257];
    __shared__ float es[8][32];
    const float* qt = qkv + (size_t) t * 4608;
    for (int e = threadIdx.x; e < 8 * 64; e += 256) ((float4*) qs)[e] = *(const float4*) (qt + (e >> 6) * 512 + 4 * (e & 63));
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
        const int j0 = tile * 32, jn = min(32, n - j0);
        float4 kr[8], vr[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            const size_t row = (size_t) (j < jn ? (plist ? plist[j0 + j] : j0 + j) : 0) * 256 + 4 * d4;
            kr[u] = j < jn ? __ldg((const float4*) (K + row)) : make_float4(0.f, 0.f, 0.f, 0.f);
            vr[u] = j < jn ? __ldg((const float4*) (V + row)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            kv[j][d] = kr[u].x, kv[j][d + 1] = kr[u].y, kv[j][d + 2] = kr[u].z, kv[j][d + 3] = kr[u].w;
        }
        __syncthreads();
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll 8
        for (int d = 0; d < 256; d += 4) {
            const float4 q4 = *(const float4*) &qs[h][d];
            s0 += q4.x * kv[lane][d];
            s1 += q4.y * kv[lane][d + 1];
            s2 += q4.z * kv[lane][d + 2];
            s3 += q4.w * kv[lane][d + 3];
        }
        float sv = (s0 + s1) + (s2 + s3);
        sv = lane < jn ? sv * scale : -INFINITY;
        float mt = sv;
#pragma unroll
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float ev = lane < jn ? __expf(sv - mt) : 0.f;
        float lt = ev;
#pragma unroll
        for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
        const float nm = fmaxf(m, mt), fo = __expf(m - nm), fc = __expf(mt - nm);
        l = l * fo + lt * fc;
        m = nm;
        es[h][lane] = ev * fc;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            kv[j][d] = vr[u].x, kv[j][d + 1] = vr[u].y, kv[j][d + 2] = vr[u].z, kv[j][d + 3] = vr[u].w;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= fo;
        for (int j = 0; j < jn; ++j) {
            const float e = es[h][j];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += e * kv[j][lane + 32 * i];
        }
    }
    float* pp = part + ((size_t) t * gridDim.x + blockIdx.x) * 8 * 258;
#pragma unroll
    for (int i = 0; i < 8; ++i) pp[h * 258 + 2 + lane + 32 * i] = acc[i];
    if (lane == 0) pp[h * 258] = m, pp[h * 258 + 1] = l;
}


int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, NPOS = 40000, R0 = 36000;
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hk((size_t) NPOS * 256), hv(hk.size()), hq((size_t) T * 4608);
    for (auto& x : hk) x = nd(rng);
    for (auto& x : hv) x = nd(rng);
    for (auto& x : hq) x = 0.3f * nd(rng);
    // each token: 512 random blocks of 4 below R0 + t (sorted, as k_idx_sel lists them) and its last 3 positions
    std::vector<int> hpl((size_t) T * QSA_PL, 0), hpln(T);
    for (int t = 0; t < T; ++t) {
        const int r = R0 + t, nb = r / 4;
        std::vector<int> b(nb);
        for (int i = 0; i < nb; ++i) b[i] = i;
        std::shuffle(b.begin(), b.end(), rng);
        b.resize(QSA_TOP);
        std::sort(b.begin(), b.end());
        int* o = hpl.data() + (size_t) t * QSA_PL;
        int c = 0;
        for (int x : b)
            for (int m = 0; m < 4; ++m) o[c++] = 4 * x + m;
        for (int m = 0; m < 3; ++m) o[c++] = r - 2 + m;
        hpln[t] = c;
    }
    float *K, *V, *q, *part, *o1, *o2;
    int *pl, *pln, *pT, *ppos;
    const int GMAX = 32;
    CK(cudaMalloc(&K, hk.size() * 4));
    CK(cudaMalloc(&V, hv.size() * 4));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&part, (size_t) T * GMAX * 8 * 258 * 4));
    CK(cudaMalloc(&o1, (size_t) T * 2048 * 2));
    CK(cudaMalloc(&o2, (size_t) T * 2048 * 2));
    CK(cudaMalloc(&pl, hpl.size() * 4));
    CK(cudaMalloc(&pln, T * 4));
    CK(cudaMalloc(&pT, 4));
    CK(cudaMalloc(&ppos, 4));
    CK(cudaMemcpy(K, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(pl, hpl.data(), hpl.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(pln, hpln.data(), T * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ppos, &R0, 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto timeit = [&](auto run) {
        run();
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(a, st));
        for (int r = 0; r < 5; ++r) run();
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        return 1e3f * ms / 5 / T;   // us a token
    };
    const double bytes = (double) hpln[0] * 2 * 1024;   // a token's K and V rows
    std::vector<__half> r1((size_t) T * 2048), r2(r1.size());
    // what limits it: the same selection laid out in order (positions 0, 1, ..: whole 32-row tiles from DRAM), and every token on
    // token 0's rows (L2 hits: the kernel's own work)
    {
        std::vector<int> seq((size_t) T * QSA_PL), same((size_t) T * QSA_PL);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < hpln[t]; ++i) {
                seq[(size_t) t * QSA_PL + i] = (int) (((size_t) t * 2051 + i) % (R0 - 1));
                same[(size_t) t * QSA_PL + i] = hpl[i];
            }
        int* pl2;
        CK(cudaMalloc(&pl2, seq.size() * 4));
        for (int v = 0; v < 2; ++v) {
            CK(cudaMemcpy(pl2, v ? same.data() : seq.data(), seq.size() * 4, cudaMemcpyHostToDevice));
            const float tt = timeit([&] {
                k_w_attn3<false><<<dim3(8, T), 256, 0, st>>>(q, K, V, ppos, pl2, pln, QSA_PL, 1.f / 16.f, part, pT);
                pf::k_pf_attn3c<<<dim3(8, T), 256, 0, st>>>(part, 8, pln, q, (__half*) o1);
            });
            std::printf("G  8, %s: %6.2f us a token a layer (%4.0f GB/s)\n", v ? "every token on the same rows (L2)" : "the positions in order", tt,
                        bytes / tt / 1e3);
        }
        CK(cudaFree(pl2));
    }
    for (int G : {2, 4, 8, 16}) {   // K into registers (k_pf_qsa) against k_w_attn3
        const float t3 = timeit([&] {
            k_w_attn3<false><<<dim3(G, T), 256, 0, st>>>(q, K, V, ppos, pl, pln, QSA_PL, 1.f / 16.f, part, pT);
            pf::k_pf_attn3c<<<dim3(8, T), 256, 0, st>>>(part, G, pln, q, (__half*) o1);
        });
        CK(cudaMemcpy(r1.data(), o1, r1.size() * 2, cudaMemcpyDeviceToHost));
        const float tq = timeit([&] {
            pf::k_pf_qsa<true><<<dim3(G, T), 256, 0, st>>>(q, K, V, pl, pln, QSA_PL, 1.f / 16.f, part);
            pf::k_pf_attn3c<<<dim3(8, T), 256, 0, st>>>(part, G, pln, q, (__half*) o2);
        });
        CK(cudaMemcpy(r2.data(), o2, r2.size() * 2, cudaMemcpyDeviceToHost));
        double md = 0;
        for (size_t i = 0; i < r1.size(); ++i) {
            const double x = __half2float(r1[i]), y = __half2float(r2[i]);
            md = std::max(md, std::fabs(x - y) / (std::fabs(x) + 1e-3));
        }
        std::printf("G %2d: k_w_attn3 %6.2f us a token a layer, k_pf_qsa (K in registers) %6.2f us (%4.0f GB/s), largest rel diff %.2e\n", G, t3, tq,
                    bytes / tq / 1e3, md);
    }
    for (int G : {4, 8, 16, 32}) {
        const float t3 = timeit([&] {
            k_w_attn3<false><<<dim3(G, T), 256, 0, st>>>(q, K, V, ppos, pl, pln, QSA_PL, 1.f / 16.f, part, pT);
            pf::k_pf_attn3c<<<dim3(8, T), 256, 0, st>>>(part, G, pln, q, (__half*) o1);
        });
        CK(cudaMemcpy(r1.data(), o1, r1.size() * 2, cudaMemcpyDeviceToHost));
        const float ti = timeit([&] {
            k_attn3_ilp<<<dim3(G, T), 256, 0, st>>>(q, K, V, ppos, pl, pln, QSA_PL, 1.f / 16.f, part, pT);
            pf::k_pf_attn3c<<<dim3(8, T), 256, 0, st>>>(part, G, pln, q, (__half*) o2);
        });
        CK(cudaMemcpy(r2.data(), o2, r2.size() * 2, cudaMemcpyDeviceToHost));
        double md = 0;
        for (size_t i = 0; i < r1.size(); ++i) {
            const double x = __half2float(r1[i]), y = __half2float(r2[i]);
            md = std::max(md, std::fabs(x - y) / (std::fabs(x) + 1e-3));
        }
        std::printf("G %2d: k_w_attn3 %6.2f us a token a layer (%4.0f GB/s), 4 partial sums %6.2f us (%4.0f GB/s), largest rel diff %.2e\n", G, t3,
                    bytes / t3 / 1e3, ti, bytes / ti / 1e3, md);
    }
    return 0;
}
