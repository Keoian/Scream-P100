// mb_attn.cu: the window's attention (4 Dec 2026): k_w_attn (a block a q head, every head reads K / V) against k_w_attn2 +
// k_w_attn2c (the 8 heads together, positions over the blocks), random roped q, K, V, at a depth and T, on card 0; the new sums run
// in another order, so the outputs are compared by the largest relative difference. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_attn mb_attn.cu
#include <cmath>
#include <cstdio>
#include <random>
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

template <class F>
static float time_graph(cudaStream_t st, F launch, int reps = 50) {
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

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int MAXP = 32768;
    std::mt19937 rng(3);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    std::vector<float> hk((size_t) MAXP * 256), hv((size_t) MAXP * 256), hq((size_t) TMAX * 4608);
    for (auto& v : hk) v = rf(1.f);
    for (auto& v : hv) v = rf(1.f);
    for (auto& v : hq) v = rf(1.f);
    float *K, *V, *q, *sc, *o0, *o1, *part;
    int *pos, *pT;
    CK(cudaMalloc(&K, hk.size() * 4));
    CK(cudaMalloc(&V, hv.size() * 4));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&sc, (size_t) TMAX * 8 * MAXP * 4));
    CK(cudaMalloc(&o0, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&o1, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&part, (size_t) TMAX * ATT_G * 8 * 8 * 258 * 4));
    CK(cudaMalloc(&pos, 4));
    CK(cudaMalloc(&pT, 4));
    CK(cudaMemcpy(K, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    for (int depth : {40, 1000, 2100, 3000, 8000, 16000, 30000}) {
        for (int T : {1, 5}) {
            CK(cudaMemcpy(pos, &depth, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
            const float t0 = time_graph(st, [&] {
                k_w_attn<<<dim3(8, TMAX), 256, 0, st>>>(q, K, V, pos, MAXP, 1.f / 16.f, sc, o0, pT);
            });
            const float t1 = time_graph(st, [&] {
                k_w_attn2<<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, nullptr, nullptr, 0, 1.f / 16.f, part, pT);
                k_w_attn2c<<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, nullptr, nullptr, q, o1, pT);
            });
            std::vector<float> a((size_t) T * 2048), b(a.size()), c3(a.size());
            CK(cudaMemcpy(a.data(), o0, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o1, b.size() * 4, cudaMemcpyDeviceToHost));
            const float t3 = time_graph(st, [&] {
                k_w_attn3<false><<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, nullptr, nullptr, 0, 1.f / 16.f, part, pT);
                k_w_attn3c<<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, nullptr, nullptr, q, o1, pT);
            });
            CK(cudaMemcpy(c3.data(), o1, c3.size() * 4, cudaMemcpyDeviceToHost));
            double md3 = 0;
            for (size_t i = 0; i < a.size(); ++i) md3 = std::max(md3, (double) std::fabs(a[i] - c3[i]));
            std::printf("depth %5d T %d: k_w_attn3 %7.1f us (%5.1fx), difference %.2e  ||  ", depth, T, t3, t0 / t3, md3);
            double md = 0, mx = 0;
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double) std::fabs(a[i] - b[i])), mx = std::max(mx, (double) std::fabs(a[i]));
            std::printf("depth %5d T %d: k_w_attn %8.1f us | k_w_attn2 %7.1f us (%5.1fx) | largest difference %.2e of %.2e\n", depth, T, t0, t1,
                        t0 / t1, md, mx);
        }
    }
    return 0;
}
