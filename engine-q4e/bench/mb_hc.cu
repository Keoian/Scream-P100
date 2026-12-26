// mb_hc.cu: q4e's microbenchmark of the window's HC mixer (4 Dec 2026): k_w_xn + k_bq8 (di) + k_w_lisum + k_w_hc2c against
// k_hcA + k_hcB, T = 1..5, on card 0, 200 mixers in a CUDA graph; checks the same bits (li's inject and mixed).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -I../src -o mb_hc mb_hc.cu
#include <cstdio>
#include <cstring>
#include <random>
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

template <class T>
static T* up(const std::vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int MD = LR + HC;   // di rows
    std::mt19937 rng(11);
    auto rf = [&](float a) { return ((int) (rng() % 2001) - 1000) * a / 1000.f; };
    std::vector<int8_t> hdq((size_t) MD * D), huq((size_t) D * LR);
    std::vector<__half> hdd((size_t) MD * D / 32), hud((size_t) D * LR / 32);
    std::vector<float> hres((size_t) TMAX * D), hw(D), hsqp(TMAX * 32);
    for (auto& v : hdq) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : huq) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : hdd) v = __float2half(rf(2e-3f));
    for (auto& v : hud) v = __float2half(rf(4e-3f));
    for (auto& v : hres) v = rf(3.f);
    for (auto& v : hw) v = rf(1.5f);
    for (int t = 0; t < TMAX; ++t)
        for (int b = 0; b < 32; ++b) {
            float s = 0.f;
            for (int i = 0; i < 256; ++i) s += hres[(size_t) t * D + b * 256 + i] * hres[(size_t) t * D + b * 256 + i];
            hsqp[t * 32 + b] = s;
        }
    int8_t *dq = up(hdq), *uq = up(huq);
    __half *dd = up(hdd), *ud = up(hud);
    float *res = up(hres), *w = up(hw), *sqp = up(hsqp);
    float *xn, *rs, *lip, *li0, *li1, *mx0, *mx1;
    int* pT;
    CK(cudaMalloc(&xn, (size_t) TMAX * D * 4));
    CK(cudaMalloc(&rs, TMAX * HC * 4));
    CK(cudaMalloc(&lip, (size_t) HC * TMAX * MD * 4));
    CK(cudaMalloc(&li0, (size_t) TMAX * MD * 4));
    CK(cudaMalloc(&li1, (size_t) TMAX * MD * 4));
    CK(cudaMalloc(&mx0, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&mx1, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&pT, 4));
    const float eps = 1e-6f;
    int nsm;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    auto run = [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        int Tv = T;
        CK(cudaMemcpy(pT, &Tv, 4, cudaMemcpyHostToDevice));
        auto old = [&] {
            k_w_xn<<<dim3(D / 256, TMAX), 256, 0, st>>>(res, w, sqp, xn, rs, eps, pT);
            k_bq8<1, 16, TS><<<dim3((MD + 7) / 8, HC), 256, 0, st>>>(dq, dd, N, xn, D, lip, MD, MD, pT, 1.f / HC, 0, nullptr, 0, D,
                                                                     (size_t) TMAX * MD);
            k_w_lisum<<<8, 256, 0, st>>>(lip, li0, MD, pT);
            k_w_hc2c<TS><<<N / 32, 256, 0, st>>>(res, w, rs, li0, uq, ud, mx0, pT);
        };
        const float t0 = time_graph(st, old);
        std::vector<float> m0((size_t) T * N), m1((size_t) T * N), l0((size_t) T * MD), l1((size_t) T * MD);
        CK(cudaMemcpy(m0.data(), mx0, m0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(l0.data(), li0, l0.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("T %d: old %6.1f us", T, t0);
        const size_t sm = (size_t) T * (N + N / 8) * 4;
        auto cand = [&](const char* nm, auto ka, int rpw, auto kb, int cpb, bool persist) {
            CK(cudaFuncSetAttribute(ka, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
            int bps = 0;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, ka, 256, sm));
            const int full = (MD + 8 * rpw - 1) / (8 * rpw);
            const int gx = persist ? std::min(full, std::max(1, nsm * bps / HC)) : full;
            CK(cudaMemset(li1, 0, (size_t) TMAX * MD * 4));
            CK(cudaMemset(mx1, 0, (size_t) TMAX * N * 4));
            const float t1 = time_graph(st, [&] {
                ka<<<dim3(gx, HC), 256, sm, st>>>(res, w, sqp, eps, dq, dd, MD, lip, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                kb<<<N / cpb, cpb * 8, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1, nullptr, nullptr, nullptr);
            });
            CK(cudaMemcpy(m1.data(), mx1, m1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(l1.data(), li1, l1.size() * 4, cudaMemcpyDeviceToHost));
            bool same = std::memcmp(m0.data(), m1.data(), m0.size() * 4) == 0;
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < HC; ++s) same = same && std::memcmp(&l0[t * MD + LR + s], &l1[t * MD + LR + s], 4) == 0;
            std::printf(" | %s %5.1f%s", nm, t1, same ? "" : " DIFF");
        };
        {   // the two kernels apart
            const size_t smA = (size_t) T * (N + N / 8) * 4;
            const int RA = T == 3 ? 2 : 1;
            const float ta = time_graph(st, [&] {
                if (RA == 2) k_hcA<2, T><<<dim3((MD + 15) / 16, HC), 256, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                else k_hcA<1, T><<<dim3((MD + 7) / 8, HC), 256, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
            });
            const float tb = time_graph(st, [&] { k_hcB<T, 16><<<N / 16, 128, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1); });
            CK(cudaFuncSetAttribute(k_hcA<1, T, false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smA));
            const float ta32 = time_graph(st, [&] { k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip); });
            const float ta16 = time_graph(st, [&] { k_hcA<1, T, false, 16><<<dim3(17, HC), 512, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip); });
            std::printf(" | hcA 1024 thr %5.1f, 512 thr %5.1f", ta32, ta16);
            std::printf(" | hcA %5.1f (%3.0f GB/s) hcB %5.1f (%3.0f GB/s)", ta, MD * D * 1.0625 / ta / 1e3, tb, D * LR * 1.0625 / tb / 1e3);
        }
        cand("a1b32", k_hcA<1, T>, 1, k_hcB<T, 32>, 32, false);
        cand("a1b16", k_hcA<1, T>, 1, k_hcB<T, 16>, 16, false);
        cand("a2b16", k_hcA<2, T>, 2, k_hcB<T, 16>, 16, false);
        cand("a2b8", k_hcA<2, T>, 2, k_hcB<T, 8>, 8, false);
        cand("a1b16p", k_hcA<1, T>, 1, k_hcB<T, 16>, 16, true);
        {   // PW (7 Dec): the windows' pair (T 1: k_hcA<1, 1>, 256 threads; T >= 2: k_hcA<1, T, false, 32>) + k_hcB<T, 16>, the weights'
            // loads before the staging or after it
            const size_t smA = (size_t) T * (N + N / 8) * 4;
            auto pair = [&](auto pw) {
                constexpr bool P = decltype(pw)::value;
                if constexpr (T == 1) k_hcA<1, T, false, 8, false, P><<<dim3((MD + 7) / 8, HC), 256, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                else k_hcA<1, T, false, 32, false, P><<<dim3(14, HC), 1024, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                k_hcB<T, 16, false, false, P><<<N / 16, 128, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1);
            };
            CK(cudaFuncSetAttribute(k_hcA<1, T, false, 32, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smA));
            CK(cudaFuncSetAttribute(k_hcA<1, T, false, 32, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smA));
            for (int pw = 0; pw < 2; ++pw) {
                CK(cudaMemset(li1, 0, (size_t) TMAX * MD * 4));
                CK(cudaMemset(mx1, 0, (size_t) TMAX * N * 4));
                const float tp = pw ? time_graph(st, [&] { pair(std::true_type{}); }) : time_graph(st, [&] { pair(std::false_type{}); });
                CK(cudaMemcpy(m1.data(), mx1, m1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(l1.data(), li1, l1.size() * 4, cudaMemcpyDeviceToHost));
                bool same = std::memcmp(m0.data(), m1.data(), m0.size() * 4) == 0;
                for (int t = 0; t < T; ++t)
                    for (int s = 0; s < HC; ++s) same = same && std::memcmp(&l0[t * MD + LR + s], &l1[t * MD + LR + s], 4) == 0;
                std::printf(" | pair%s %5.1f%s", pw ? " PW" : "", tp, same ? "" : " DIFF");
            }
            const float pa = time_graph(st, [&] {
                if constexpr (T == 1) k_hcA<1, T, false, 8, false, true><<<dim3((MD + 7) / 8, HC), 256, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                else k_hcA<1, T, false, 32, false, true><<<dim3(14, HC), 1024, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
            });
            const float pb = time_graph(st, [&] { k_hcB<T, 16, false, false, true><<<N / 16, 128, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1); });
            std::printf(" (PW hcA %5.1f hcB %5.1f)", pa, pb);
            // hcB4 (7 Dec): a lane a (column, part, stream), CPB columns a block, after the windows' k_hcA
            auto b4 = [&](auto cpb) {
                constexpr int C = decltype(cpb)::value;
                CK(cudaMemset(li1, 0, (size_t) TMAX * MD * 4));
                CK(cudaMemset(mx1, 0, (size_t) TMAX * N * 4));
                const float tp = time_graph(st, [&] {
                    if constexpr (T == 1) k_hcA<1, T><<<dim3((MD + 7) / 8, HC), 256, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                    else k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, smA, st>>>(res, w, sqp, eps, dq, dd, MD, lip);
                    k_hcB4<T, C><<<N / C, C * 32, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1);
                });
                const float tb4 = time_graph(st, [&] { k_hcB4<T, C><<<N / C, C * 32, 0, st>>>(res, w, sqp, eps, lip, li1, uq, ud, mx1); });
                CK(cudaMemcpy(m1.data(), mx1, m1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(l1.data(), li1, l1.size() * 4, cudaMemcpyDeviceToHost));
                bool same = std::memcmp(m0.data(), m1.data(), m0.size() * 4) == 0;
                for (int t = 0; t < T; ++t)
                    for (int s = 0; s < HC; ++s) same = same && std::memcmp(&l0[t * MD + LR + s], &l1[t * MD + LR + s], 4) == 0;
                std::printf(" | pair B4/%d %5.1f (hcB4 %5.1f)%s", C, tp, tb4, same ? "" : " DIFF");
            };
            b4(std::integral_constant<int, 4>{});
            b4(std::integral_constant<int, 8>{});
            b4(std::integral_constant<int, 16>{});
        }
        std::printf("\n");
    };
    run(std::integral_constant<int, 1>{});
    run(std::integral_constant<int, 2>{});
    run(std::integral_constant<int, 3>{});
    run(std::integral_constant<int, 4>{});
    run(std::integral_constant<int, 5>{});
    return 0;
}
