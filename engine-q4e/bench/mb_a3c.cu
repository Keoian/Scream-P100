// mb_a3c.cu: q4e's microbenchmark of k_w_attn3c (7 Dec 2026): the loop of 6 Dec (ST false) against the parts' m, l staged first
// (ST true), over random parts of ATT_G blocks (QSA's 2048 + tail positions: every block's slot), T = 1..8, on card 0, 200 launches in a
// CUDA graph; checks the same bits. Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_a3c mb_a3c.cu
#include <cstdio>
#include <cstring>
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

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(7);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    std::vector<float> hp((size_t) TMAX * ATT_G * 8 * 258), hq((size_t) TMAX * 4608);
    for (size_t i = 0; i < hp.size(); ++i) {
        const int k = (int) (i % 258);
        hp[i] = k == 0 ? rf(8.f) : k == 1 ? 1.f + std::fabs(rf(30.f)) : rf(20.f);
    }
    for (auto& v : hq) v = rf(4.f);
    float *part, *q, *o0, *o1;
    int *pos, *pT;
    CK(cudaMalloc(&part, hp.size() * 4));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&o0, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&o1, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&pos, 4));
    CK(cudaMalloc(&pT, 4));
    CK(cudaMemcpy(part, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    int bad = 0;
    for (int depth : {300, 1000, 36406}) {
        for (int T : {1, 2, 3, 4, 8}) {
            CK(cudaMemcpy(pos, &depth, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
            std::vector<float> e0((size_t) T * 2048), e1(e0.size());
            const float t0 = time_graph(st, [&] { k_w_attn3c<false, false><<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, nullptr, nullptr, q, o0, pT); });
            CK(cudaMemcpy(e0.data(), o0, e0.size() * 4, cudaMemcpyDeviceToHost));
            const float t1 = time_graph(st, [&] { k_w_attn3c<false, true><<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, nullptr, nullptr, q, o1, pT); });
            CK(cudaMemcpy(e1.data(), o1, e1.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = !std::memcmp(e0.data(), e1.data(), e0.size() * 4);
            bad += !same;
            std::printf("pos %5d T %d: k_w_attn3c %5.1f us, staged %5.1f us%s\n", depth, T, t0, t1, same ? "" : " (NOT THE SAME)");
        }
    }
    std::printf("%s\n", bad ? "mb_a3c: NOT THE SAME" : "mb_a3c: the same bits everywhere");
    return bad ? 1 : 0;
}
