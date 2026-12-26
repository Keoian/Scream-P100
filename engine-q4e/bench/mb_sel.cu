// mb_sel.cu: q4e's microbenchmark of QSA's selection in a window (7 Dec 2026), on card 0, 200 launches in a CUDA graph: the
// one-block k_idx_sel (the reference), k_idx_selr and k_idx_selq (16, 32, 48 blocks a thread), and the deep paths k_sel_bound + k_sel_fin and k_sel_hist + k_sel_cand +
// k_sel_fin, each with k_sel_fin's sort (as by default) and its bitmap (BM, Q4E_ON=selfast). At 36k, 137k and 529k positions,
// T = 1, 2, 4, over the scores of random keys (k_idx_score_p, which also writes the group maxima) and of keys in {-1, 0, 1}
// (many equal scores: the ties' rule). Checks that every path writes the reference's lists.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_sel mb_sel.cu
#include <cstdio>
#include <cstring>
#include <functional>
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
    constexpr int MAXP = 786432, NB = MAXP / 4, SCS = MAXP / 4, GMS = SCS / SEL_G, TM = 4;
    std::mt19937 rng(5);
    std::vector<__half> hk((size_t) NB * IDX_D), hk3(hk.size());
    for (size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __float2half(((int) (rng() % 2001) - 1000) / 1000.f);
        hk3[i] = __float2half((float) ((int) (rng() % 3) - 1));
    }
    std::vector<float> hq((size_t) TMAX * IDX_H * IDX_D), hq3(hq.size());
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = ((int) (rng() % 2001) - 1000) / 2000.f, hq3[i] = (float) (rng() % 2) * 0.5f;
    __half *kp, *kp3;
    float *iq, *iq3, *sc;
    int *ppos, *pT, *pl[2], *pln[2];
    CK(cudaMalloc(&kp, hk.size() * 2));
    CK(cudaMalloc(&kp3, hk3.size() * 2));
    CK(cudaMemcpy(kp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(kp3, hk3.data(), hk3.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&iq, hq.size() * 4));
    CK(cudaMalloc(&iq3, hq3.size() * 4));
    CK(cudaMemcpy(iq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(iq3, hq3.data(), hq3.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sc, (size_t) TM * SCS * 4));
    CK(cudaMalloc(&ppos, 4));
    CK(cudaMalloc(&pT, 4));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc(&pl[i], (size_t) TM * QSA_PL * 4));
        CK(cudaMalloc(&pln[i], TM * 4));
    }
    SelBuf sb;
    CK(cudaMalloc(&sb.h, (size_t) TM * SEL_BINS * 4));
    CK(cudaMalloc(&sb.cnt, TM * 4 * 4));
    CK(cudaMalloc(&sb.gt, (size_t) TM * QSA_TOP * 4));
    CK(cudaMalloc(&sb.cand, (size_t) TM * SEL_CAP * 8));
    CK(cudaMalloc(&sb.gm, (size_t) TM * GMS * 4));
    CK(cudaMemset(sb.h, 0, (size_t) TM * SEL_BINS * 4));
    CK(cudaMemset(sb.cnt, 0, TM * 4 * 4));
    sb.deep = 4 * QSA_TOP;   // every token of these depths on the deep paths
    std::vector<int> a((size_t) TM * QSA_PL), b(a.size()), na(TM), nb(TM);
    int bad = 0;
    for (int dist = 0; dist < 2; ++dist)
        for (int r0 : {36406, 137000, 529000})
            for (int T : {1, 2, 4}) {
                CK(cudaMemcpy(ppos, &r0, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(pT, &T, 4, cudaMemcpyHostToDevice));
                idx_score_p(T, dist ? iq3 : iq, dist ? kp3 : kp, ppos, sc, SCS, sb.gm, MAXP / 256, st);
                auto ref = [&](int i) { k_idx_sel<<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, 0, 0); };
                auto selr = [&](int i) { k_idx_selr<32><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, 0, 0); };
                auto selq16 = [&](int i) { k_idx_selq<16><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, 0, 0); };
                auto selq32 = [&](int i) { k_idx_selq<32><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, 0, 0); };
                auto selq48 = [&](int i) { k_idx_selq<48><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, 0, 0); };
                auto bnd = [&](int i, bool bmo) {
                    k_sel_bound<<<T, 1024, 0, st>>>(sc, SCS, sb.gm, GMS, ppos, pT, sb);
                    if (bmo) k_sel_fin<true><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, sb);
                    else k_sel_fin<<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, sb);
                };
                auto hst = [&](int i, bool bmo) {
                    k_sel_hist<<<dim3(SEL_NB, T), 256, 0, st>>>(sc, SCS, ppos, pT, sb);
                    k_sel_cand<<<dim3(SEL_NB, T), 256, 0, st>>>(sc, SCS, ppos, pT, sb);
                    if (bmo) k_sel_fin<true><<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, sb);
                    else k_sel_fin<<<T, 1024, 0, st>>>(sc, SCS, ppos, pl[i], pln[i], pT, sb);
                };
                CK(cudaMemsetAsync(pl[0], 0xff, (size_t) TM * QSA_PL * 4, st));
                ref(0);
                CK(cudaStreamSynchronize(st));
                CK(cudaGetLastError());
                CK(cudaMemcpy(a.data(), pl[0], a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(na.data(), pln[0], TM * 4, cudaMemcpyDeviceToHost));
                const bool sr = (r0 + T) / 4 <= SELR_MAX;
                struct P {
                    const char* name;
                    std::function<void(int)> f;
                };
                std::vector<P> ps = {{"k_idx_sel", ref},
                                     {"bound + fin", [&](int i) { bnd(i, false); }},
                                     {"bound + fin BM", [&](int i) { bnd(i, true); }},
                                     {"hist + cand + fin", [&](int i) { hst(i, false); }},
                                     {"hist + cand + fin BM", [&](int i) { hst(i, true); }}};
                const int nvx = (r0 + T) / 4;
                if (nvx <= 1024 * 48) ps.insert(ps.begin() + 1, P{"k_idx_selq<48>", selq48});
                if (sr) ps.insert(ps.begin() + 1, P{"k_idx_selq<32>", selq32});
                if (nvx <= 1024 * 16) ps.insert(ps.begin() + 1, P{"k_idx_selq<16>", selq16});
                if (sr) ps.insert(ps.begin() + 1, P{"k_idx_selr<32>", selr});
                std::printf("%s pos %6d T %d:", dist ? "ties" : "rand", r0, T);
                for (auto& p : ps) {
                    CK(cudaMemsetAsync(pl[1], 0xff, (size_t) TM * QSA_PL * 4, st));
                    p.f(1);
                    CK(cudaStreamSynchronize(st));
                    CK(cudaGetLastError());
                    CK(cudaMemcpy(b.data(), pl[1], b.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(nb.data(), pln[1], TM * 4, cudaMemcpyDeviceToHost));
                    bool same = true;
                    for (int t = 0; t < T; ++t)
                        same = same && na[t] == nb[t] && !std::memcmp(&a[(size_t) t * QSA_PL], &b[(size_t) t * QSA_PL], (size_t) na[t] * 4);
                    bad += !same;
                    std::printf("  %s %.1f us%s", p.name, time_graph(st, [&] { p.f(1); }), same ? "" : " (NOT THE SAME LISTS)");
                }
                std::printf("\n");
            }
    std::printf("%s\n", bad ? "mb_sel: NOT THE SAME LISTS" : "mb_sel: the same lists everywhere");
    return bad ? 1 : 0;
}
