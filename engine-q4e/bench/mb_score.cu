// mb_score.cu: q4e's microbenchmark of QSA's block scores in a window (7 Dec 2026): k_idx_score_w against k_idx_score_p
// (Q4E_ON=scorep) at 36k, 137k and 529k positions, T = 1, 2, 4, 8, on card 0, 200 launches in a CUDA graph; checks the same bits
// (every score and every group maximum, and nothing else written). MAXPOS 768k as in the release profile.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_score mb_score.cu
// Run:   ./mb_score            (Q4E_SCOREP_GRID=n: the new kernel's grid)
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
    constexpr int MAXP = 786432, NB = MAXP / 4, SCS = MAXP / 4, GMS = SCS / SEL_G;
    std::mt19937 rng(7);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    std::vector<__half> hk((size_t) NB * IDX_D);
    for (auto& v : hk) v = __float2half(rf(1.f));
    std::vector<float> hq((size_t) TMAX * IDX_H * IDX_D);
    for (auto& v : hq) v = rf(0.5f);
    __half* kp;
    float *iq, *sc[2], *gm[2];
    int *ppos, *pT;
    CK(cudaMalloc(&kp, hk.size() * 2));
    CK(cudaMemcpy(kp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&iq, hq.size() * 4));
    CK(cudaMemcpy(iq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc(&sc[i], (size_t) 8 * SCS * 4));
        CK(cudaMalloc(&gm[i], (size_t) 8 * GMS * 4));
    }
    CK(cudaMalloc(&ppos, 4));
    CK(cudaMalloc(&pT, 4));
    const int smem_max = 8 * IDX_H * IDX_D * 4;
    CK(cudaFuncSetAttribute(k_idx_score_w<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max + 1024));
    std::vector<float> a((size_t) 8 * SCS), b(a.size()), ga((size_t) 8 * GMS), gb(ga.size());
    int bad = 0;
    for (int r0 : {36406, 137000, 529000})
        for (int T : {1, 2, 4, 8}) {
            CK(cudaMemcpy(ppos, &r0, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
            auto old_k = [&](int i) {
                k_idx_score_w<<<MAXP / 256, 256, (size_t) T * IDX_H * IDX_D * 4, st>>>(iq, kp, ppos, sc[i], SCS, pT, gm[i]);
            };
            auto new_k = [&](int i) { idx_score_p(T, iq, kp, ppos, sc[i], SCS, gm[i], MAXP / 256, st); };
            for (int i = 0; i < 2; ++i) {   // every word a sentinel: what a kernel leaves alone must stay so in both
                CK(cudaMemsetAsync(sc[i], 0x7f, (size_t) 8 * SCS * 4, st));
                CK(cudaMemsetAsync(gm[i], 0x7f, (size_t) 8 * GMS * 4, st));
            }
            old_k(0);
            new_k(1);
            CK(cudaStreamSynchronize(st));
            CK(cudaGetLastError());
            CK(cudaMemcpy(a.data(), sc[0], a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), sc[1], b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ga.data(), gm[0], ga.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gb.data(), gm[1], gb.size() * 4, cudaMemcpyDeviceToHost));
            const int ds = (int) std::memcmp(a.data(), b.data(), a.size() * 4) != 0, dg = (int) std::memcmp(ga.data(), gb.data(), ga.size() * 4) != 0;
            size_t nd = 0;
            for (size_t i = 0; i < a.size(); ++i) nd += std::memcmp(&a[i], &b[i], 4) != 0;
            bad += ds + dg;
            const float to = time_graph(st, [&] { old_k(0); }), tn = time_graph(st, [&] { new_k(1); });
            const double mb = (double) ((r0 + T) >> 2) * IDX_D * 2 / 1e6;
            std::printf("pos %7d T %d: k_idx_score_w %7.1f us (%5.0f GB/s), k_idx_score_p %7.1f us (%5.0f GB/s), x%.2f; scores %s (%zu words differ), maxima %s\n",
                        r0, T, to, mb / to * 1e3, tn, mb / tn * 1e3, to / tn, ds ? "DIFFER" : "same", nd, dg ? "DIFFER" : "same");
        }
    std::printf("%s\n", bad ? "mb_score: NOT THE SAME BITS" : "mb_score: the same bits everywhere");
    return bad ? 1 : 0;
}
