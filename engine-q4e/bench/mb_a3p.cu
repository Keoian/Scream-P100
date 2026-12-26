// mb_a3p.cu: q4e's microbenchmark of the window's attention over QSA's lists (8 Dec 2026): k_w_attn3<true> against k_w_attn3p
// (Q4E_ON=a3p: the next tile's rows loaded while the current one is summed) at 36k and 137k positions (the card's rows: the
// identity), T = 1, 2, 4, 8, random K / V / q and lists of 512 random blocks plus the tail, on card 0, 200 launches in a CUDA graph;
// checks the same bits (every part, and nothing else written). Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_a3p mb_a3p.cu
#include <algorithm>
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
    std::mt19937 rng(11);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    const int NPOS = 140000;
    std::vector<__half> hk((size_t) NPOS * 256), hv(hk.size());
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = __float2half(rf(2.f)), hv[i] = __float2half(rf(2.f));
    std::vector<float> hq((size_t) TMAX * 4608);
    for (auto& v : hq) v = rf(1.f);
    __half *K, *V;
    float *q, *part, *o;
    int *pos, *pT, *pl, *pln;
    const size_t np = (size_t) TMAX * ATT_G * 8 * 258;
    CK(cudaMalloc(&K, hk.size() * 2));
    CK(cudaMalloc(&V, hv.size() * 2));
    CK(cudaMalloc(&q, hq.size() * 4));
    CK(cudaMalloc(&part, np * 4));
    CK(cudaMalloc(&o, (size_t) TMAX * 2048 * 4));
    CK(cudaMalloc(&pos, 4));
    CK(cudaMalloc(&pT, 4));
    CK(cudaMalloc(&pl, (size_t) TMAX * QSA_PL * 4));
    CK(cudaMalloc(&pln, TMAX * 4));
    CK(cudaMemcpy(K, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    int bad = 0;
    for (int depth : {36406, 137446}) {
        for (int T : {1, 2, 4, 8}) {
            // each row's list: 512 random blocks of its visible ones, ascending, their 4 positions each, then the tail
            std::vector<int> hl((size_t) TMAX * QSA_PL, 0), hn(TMAX, 0);
            for (int t = 0; t < T; ++t) {
                const int r = depth + t, nv = (r + 1) >> 2;
                std::vector<int> b(nv);
                for (int i = 0; i < nv; ++i) b[i] = i;
                std::shuffle(b.begin(), b.end(), rng);
                b.resize(QSA_TOP);
                std::sort(b.begin(), b.end());
                int c = 0;
                for (int x : b)
                    for (int k = 0; k < 4; ++k) hl[(size_t) t * QSA_PL + c++] = 4 * x + k;
                for (int p = 4 * nv; p <= r; ++p) hl[(size_t) t * QSA_PL + c++] = p;
                hn[t] = c;
            }
            CK(cudaMemcpy(pl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pln, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pos, &depth, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
            std::vector<float> e0(np), e1(np);
            auto a3 = [&] { k_w_attn3<true><<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, pl, pln, QSA_PL, 1.f / 16.f, part, pT); };
            auto a3f = [&] { k_w_attn3<false><<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, pl, pln, QSA_PL, 1.f / 16.f, part, pT); };
            auto a3p = [&] { k_w_attn3p<false><<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, pl, pln, QSA_PL, 1.f / 16.f, part, pT); };
            auto a3pf = [&] { k_w_attn3p<true><<<dim3(ATT_G, T), 256, 0, st>>>(q, K, V, pos, pl, pln, QSA_PL, 1.f / 16.f, part, pT); };
            auto c = [&] { k_w_attn3c<<<dim3(8, T), 256, 0, st>>>(part, ATT_G, pos, pl, pln, q, o, pT); };
            auto run = [&](auto f, std::vector<float>& e) {
                CK(cudaMemsetAsync(part, 0x7f, np * 4, st));
                f();
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(e.data(), part, np * 4, cudaMemcpyDeviceToHost));
            };
            std::vector<float> e2(np), e3(np);
            run(a3, e0), run(a3f, e1), run(a3p, e2), run(a3pf, e3);
            const bool same = !std::memcmp(e0.data(), e1.data(), np * 4) && !std::memcmp(e0.data(), e2.data(), np * 4) &&
                              !std::memcmp(e0.data(), e3.data(), np * 4);
            bad += !same;
            const float t0 = time_graph(st, a3), t1 = time_graph(st, a3f), t2 = time_graph(st, a3p), t3 = time_graph(st, a3pf), tc = time_graph(st, c);
            std::printf("pos %6d T %d: k_w_attn3 f16 %5.1f us, float %5.1f | k_w_attn3p f16 %5.1f, float %5.1f; k_w_attn3c %4.1f us%s\n", depth, T, t0,
                        t1, t2, t3, tc, same ? "" : " (NOT THE SAME)");
        }
    }
    std::printf("%s\n", bad ? "mb_a3p: NOT THE SAME" : "mb_a3p: the same bits everywhere");
    return bad ? 1 : 0;
}
