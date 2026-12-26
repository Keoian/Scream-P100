// mb_gemm_abl.cu (5 Dec 2026): what limits the chunked read's k_gemm (Dense8, cfg 2: 128 threads, 64 rows x 64 tokens a tile) on card 0:
// a copy of its k-loop with one piece left out at a time (timing only, wrong answers): the fold to f32, the weights' decode, the next
// k-step's global loads, the products (their shared loads kept), the barriers. A qkvzba-like problem: 6176 x 2048 Q8_0, 2048 tokens.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -ccbin g++-13 -I../src -o mb_gemm_abl mb_gemm_abl.cu
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

#include "q4e_pf.cuh"

using namespace q4e;
using namespace q4e::pf;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

enum { NO_FOLD = 1, NO_DEC = 2, NO_FETCH = 4, NO_MAC = 8, NO_BAR = 16 };

template <class P, int NT, int RG, int RL, int TL, int ABL>
__global__ void __launch_bounds__(NT) k_gemm_abl(const P p, unsigned* sink) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    const uint4* xp[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) xp[j] = p.xrow(c, (tid + j * NT) >> 3);
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            p.wload(c, u >> 1, u & 1, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[j] = xp[j] ? __ldg(xp[j] + (k0 >> 3) + ((tid + j * NT) & 7)) : make_uint4(0u, 0u, 0u, 0u);
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    unsigned xs = 0;
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        if (!(ABL & NO_BAR)) __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            uint4 o[4];
            if (ABL & NO_DEC) {
                o[0] = raw[j].a, o[1] = raw[j].b, o[2] = raw[j].a, o[3] = raw[j].b;
            } else {
                p.wdec(c, raw[j], k0, h, o);
            }
            sw[swz(lr, 2 * h)] = o[0];
            sw[swz(lr, 2 * h + 1)] = o[1];
            sw[swz(lr, 4 + 2 * h)] = o[2];
            sw[swz(lr, 5 + 2 * h)] = o[3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[swz(v >> 3, v & 7)] = make_uint4(xv[j].y, xv[j].z, xv[j].w, xv[j].x);
        }
        if (!(ABL & NO_BAR)) __syncthreads();
        if (!(ABL & NO_FETCH) && k0 + KS < p.K) fetch(k0 + KS);
        int cc = tid & 7;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[swz(ni * RL + r, cc)];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = sx[swz(ti * TL + i, cc)];
            cc = (cc + 1) & 7;
            if (ABL & NO_MAC) {
#pragma unroll
                for (int r = 0; r < RL; ++r) xs ^= wr[r].x ^ wr[r].w;
#pragma unroll
                for (int i = 0; i < TL; ++i) xs ^= xr[i].y ^ xr[i].z;
            } else {
#define MB_MAC(F, G) \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
                MB_MAC(x, w) MB_MAC(y, x) MB_MAC(z, y) MB_MAC(w, z)
#undef MB_MAC
            }
        }
        if (!(ABL & NO_FOLD)) fold<TL, RL, 0>(a, s);
    }
    if (ABL & NO_FOLD) fold<TL, RL, 0>(a, s);
    p.epi(c, ti * TL, ni * RL, s);
    if (xs == 0x12345678u) sink[0] = xs;
}

// k_gemm with the next k-step's loads earlier: EARLY 1: issued right after this step's decode, before the barrier; 2: two k-steps
// ahead (two sets of raw registers). The same products and sums as k_gemm
template <class P, int NT, int RG, int RL, int TL, int EARLY>
__global__ void __launch_bounds__(NT) k_gemm_e(const P p) {
    constexpr int BM = RG * RL, BT = (NT / RG) * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    __shared__ uint4 sw[BM * 8];
    __shared__ uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, ni = tid % RG, ti = tid / RG;
    const uint4* xp[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) xp[j] = p.xrow(c, (tid + j * NT) >> 3);
    Raw raw[2][UPT];
    uint4 xv[2][XPT];
    auto fetch = [&](int k0, int b) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            p.wload(c, u >> 1, u & 1, k0, raw[b][j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) xv[b][j] = xp[j] ? __ldg(xp[j] + (k0 >> 3) + ((tid + j * NT) & 7)) : make_uint4(0u, 0u, 0u, 0u);
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    fetch(0, 0);
    if (EARLY == 2 && KS < p.K) fetch(KS, 1);
    // a k-step with its raw registers' set B known at compile time (two sets alternate for EARLY 2)
    auto kstep = [&](int k0, auto Bc) {
        constexpr int b = decltype(Bc)::value;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            uint4 o[4];
            p.wdec(c, raw[b][j], k0, h, o);
            sw[swz(lr, 2 * h)] = o[0];
            sw[swz(lr, 2 * h + 1)] = o[1];
            sw[swz(lr, 4 + 2 * h)] = o[2];
            sw[swz(lr, 5 + 2 * h)] = o[3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[swz(v >> 3, v & 7)] = make_uint4(xv[b][j].y, xv[b][j].z, xv[b][j].w, xv[b][j].x);
        }
        if (EARLY == 1 && k0 + KS < p.K) fetch(k0 + KS, b);   // this step's raw registers are free now
        if (EARLY == 2 && k0 + 2 * KS < p.K) fetch(k0 + 2 * KS, b);
        __syncthreads();
        if (EARLY == 0 && k0 + KS < p.K) fetch(k0 + KS, b);
        int cc = tid & 7;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[swz(ni * RL + r, cc)];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = sx[swz(ti * TL + i, cc)];
            cc = (cc + 1) & 7;
#define MB_MAC(F, G) \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i][r]);
            MB_MAC(x, w) MB_MAC(y, x) MB_MAC(z, y) MB_MAC(w, z)
#undef MB_MAC
        }
        fold<TL, RL, 0>(a, s);
    };
    for (int k0 = 0; k0 < p.K; k0 += (EARLY == 2 ? 2 : 1) * KS) {
        kstep(k0, std::integral_constant<int, 0>{});
        if (EARLY == 2 && k0 + KS < p.K) kstep(k0 + KS, std::integral_constant<int, 1>{});
    }
    p.epi(c, ti * TL, ni * RL, s);
}

int main() {
    const int M = 6176, K = 2048, T = 2048;
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(3);
    std::vector<int8_t> hq((size_t) M * K);
    for (auto& v : hq) v = (int8_t) (rng() & 0xFF);
    std::vector<__half> hd((size_t) M * K / 32), hx((size_t) T * K);
    for (auto& v : hd) v = __float2half(0.001f * (1 + rng() % 100));
    for (auto& v : hx) v = __float2half(((int) (rng() % 2001) - 1000) * 1e-3f);
    int8_t* q;
    __half *d, *x;
    float* y;
    unsigned* sink;
    CK(cudaMalloc(&q, hq.size()));
    CK(cudaMalloc(&d, hd.size() * 2));
    CK(cudaMalloc(&x, hx.size() * 2));
    CK(cudaMalloc(&y, (size_t) T * M * 4));
    CK(cudaMalloc(&sink, 4));
    CK(cudaMemcpy(q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    const Dense8 p{q, d, M, K, K, x, K, T, y, M, 0, 1.f, 0, nullptr, 0};
    const dim3 g((M + 63) / 64, (T + 63) / 64, 1);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto run = [&](const char* name, auto kern) {
        kern<<<g, 128, 0, st>>>(p, sink);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < 10; ++r) kern<<<g, 128, 0, st>>>(p, sink);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= 10;
        std::printf("%-34s %7.3f ms  %5.0f GMAC/s\n", name, ms, (double) M * K * T / ms / 1e6);
    };
    // the engine's own kernel first (the same tile)
    {
        k_gemm<Dense8, 128, 8, 8, 4, 0><<<g, 128, 0, st>>>(p);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < 10; ++r) k_gemm<Dense8, 128, 8, 8, 4, 0><<<g, 128, 0, st>>>(p);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= 10;
        std::printf("%-34s %7.3f ms  %5.0f GMAC/s\n", "k_gemm (engine)", ms, (double) M * K * T / ms / 1e6);
    }
    auto run2 = [&](const char* name, auto kern, const dim3 gg, int nt) {
        kern<<<gg, nt, 0, st>>>(p);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < 10; ++r) kern<<<gg, nt, 0, st>>>(p);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= 10;
        std::printf("%-34s %7.3f ms  %5.0f GMAC/s\n", name, ms, (double) M * K * T / ms / 1e6);
    };
    run2("k_gemm_e<0> (= k_gemm)", k_gemm_e<Dense8, 128, 8, 8, 4, 0>, g, 128);
    run2("k_gemm_e<1>: loads before the barrier", k_gemm_e<Dense8, 128, 8, 8, 4, 1>, g, 128);
    run2("k_gemm_e<2>: loads two steps ahead", k_gemm_e<Dense8, 128, 8, 8, 4, 2>, g, 128);
    const dim3 g0((M + 127) / 128, (T + 63) / 64, 1);
    run2("cfg 0 k_gemm_e<0>", k_gemm_e<Dense8, 256, 16, 8, 4, 0>, g0, 256);
    run2("cfg 0 k_gemm_e<1>", k_gemm_e<Dense8, 256, 16, 8, 4, 1>, g0, 256);
    run2("cfg 0 k_gemm_e<2>", k_gemm_e<Dense8, 256, 16, 8, 4, 2>, g0, 256);
    run("copy (all pieces)", k_gemm_abl<Dense8, 128, 8, 8, 4, 0>);
    run("no fold (once at the end)", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_FOLD>);
    run("no weight decode", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_DEC>);
    run("no next k-step loads", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_FETCH>);
    run("no products (shared loads kept)", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_MAC>);
    run("no barriers", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_BAR>);
    run("no fold, decode, loads", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_FOLD | NO_DEC | NO_FETCH>);
    run("only the products", k_gemm_abl<Dense8, 128, 8, 8, 4, NO_FOLD | NO_DEC | NO_FETCH | NO_BAR>);
    return 0;
}
