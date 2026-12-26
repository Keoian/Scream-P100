// mb_mega.cu (5 Dec 2026): can one persistent kernel a card beat a graph of dependent kernels on the P100? A chain of S steps,
// each an int8 matrix of R x 2048 times the last step's output (so step s + 1 waits for all of step s, as q4e's layers do):
//   graph:     S kernels in one CUDA graph, a warp a row, x staged first (A) or the row's weights loaded first (A2);
//   mega:      one cooperative kernel, a grid barrier between steps, weights loaded after the barrier;
//   mega+pf:   the same, but step s + 1's weights are loaded into registers while step s computes and waits at the barrier
//              (weights never depend on the last step: only x does).
// The same sums in each (a lane's 4 x 16 bytes in order, then the warp's xor sum), so every variant must give the same bits.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -o mb_mega mb_mega.cu
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr int K = 2048, LPR = K / 16 / 32;   // int4 a lane a row

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float dot16(int4 w, const float* x) {
    const uint32_t u[4] = {(uint32_t) w.x, (uint32_t) w.y, (uint32_t) w.z, (uint32_t) w.w};
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int b = 0; b < 4; ++b) a += (float) (int8_t) (u[k] >> (8 * b)) * x[4 * k + b];
    return a;
}
// x of step s: x0 for s = 0, else y[s - 1][k % R] + 0.5
__device__ __forceinline__ void stage(float* xs, const float* x0, const float* yprev, int R) {
    for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = yprev ? __ldcg(yprev + k % R) * (1.f / 4096.f) + 0.5f : x0[k];
}
__device__ __forceinline__ float row_dot(const int4 (&w)[LPR], const float* xs, int lane) {
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < LPR; ++j) a += dot16(w[j], xs + 16 * (32 * j + lane));
    return warp_sum(a);
}
__device__ __forceinline__ void load_row(int4 (&w)[LPR], const int8_t* W, int r, int lane) {
#pragma unroll
    for (int j = 0; j < LPR; ++j) w[j] = __ldg((const int4*) (W + (size_t) r * K) + 32 * j + lane);
}

template <bool WFIRST>
__global__ void __launch_bounds__(256) k_step(const int8_t* W, const float* x0, const float* yprev, float* y, int R) {
    __shared__ float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    int4 w[LPR];
    if (WFIRST) load_row(w, W, r, lane);
    stage(xs, x0, yprev, R);
    __syncthreads();
    if (!WFIRST) load_row(w, W, r, lane);
    const float v = row_dot(w, xs, lane);
    if (lane == 0) y[r] = v;
}

__device__ __forceinline__ void gbar(unsigned* count, volatile unsigned* gen, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(count, 1u) == nb - 1) {
            atomicExch(count, 0u);
            __threadfence();
            atomicAdd((unsigned*) gen, 1u);
        } else {
            while (*gen == g) {
            }
        }
        __threadfence();
    }
    __syncthreads();
}

// RPW rows a warp: rows gw, gw + nw, ...
template <int RPW, bool PF>
__global__ void __launch_bounds__(256) k_mega(const int8_t* W, const float* x0, float* y, int R, int S, unsigned* bar) {
    __shared__ float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = gridDim.x * 8, gw = blockIdx.x * 8 + warp;
    int4 wa[RPW][LPR], wb[RPW][LPR];
    if (PF)
#pragma unroll
        for (int i = 0; i < RPW; ++i) load_row(wa[i], W, gw + i * nw, lane);
    for (int s = 0; s < S; ++s) {
        const int8_t* Ws = W + (size_t) s * R * K;
        if (PF && s + 1 < S)
#pragma unroll
            for (int i = 0; i < RPW; ++i) load_row(wb[i], Ws + (size_t) R * K, gw + i * nw, lane);
        stage(xs, x0, s ? y + (size_t) (s - 1) * R : nullptr, R);
        __syncthreads();
        if (!PF)
#pragma unroll
            for (int i = 0; i < RPW; ++i) load_row(wa[i], Ws, gw + i * nw, lane);
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float v = row_dot(wa[i], xs, lane);
            if (lane == 0) y[(size_t) s * R + gw + i * nw] = v;
        }
        if (s + 1 < S) gbar(bar, bar + 32, gridDim.x);
        if (PF)
#pragma unroll
            for (int i = 0; i < RPW; ++i)
#pragma unroll
                for (int j = 0; j < LPR; ++j) wa[i][j] = wb[i][j];
    }
}
// where a step's time goes (clock64 in each block, step SM of S): [0] barrier left -> x staged, [1] -> the rows' weights loaded
// (forced by a use), [2] -> dots and writes, [3] -> the next barrier left; x staged with float4 loads of a y copy (no modulo)
template <int RPW>
__global__ void __launch_bounds__(256) k_mega_t(const int8_t* W, const float* x0, float* y, int R, int S, unsigned* bar, long long* tm) {
    __shared__ float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = gridDim.x * 8, gw = blockIdx.x * 8 + warp;
    int4 wa[RPW][LPR];
    long long t0 = clock64();
    for (int s = 0; s < S; ++s) {
        const int8_t* Ws = W + (size_t) s * R * K;
        const float* src = s ? y + (size_t) (s - 1) * R : x0;
        const int n = s ? R : K;
        for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
            const float4 v = __ldcg((const float4*) (src + k % n));
            *(float4*) (xs + k) = v;
        }
        __syncthreads();
        const long long t1 = clock64();
#pragma unroll
        for (int i = 0; i < RPW; ++i) load_row(wa[i], Ws, gw + i * nw, lane);
        int z = 0;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int j = 0; j < LPR; ++j) z ^= wa[i][j].x ^ wa[i][j].w;
        if (z == 0x7fffffff) xs[0] = 1.f;   // a use: the loads are in
        const long long t2 = clock64();
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float v = row_dot(wa[i], xs, lane);
            if (lane == 0) y[(size_t) s * R + gw + i * nw] = v;
        }
        const long long t3 = clock64();
        if (s + 1 < S) gbar(bar, bar + 32, gridDim.x);
        const long long t4 = clock64();
        if (threadIdx.x == 0 && s >= 8) {
            long long* o = tm + (size_t) blockIdx.x * 4;
            atomicAdd((unsigned long long*) o, (unsigned long long) (t1 - t0));
            atomicAdd((unsigned long long*) o + 1, (unsigned long long) (t2 - t1));
            atomicAdd((unsigned long long*) o + 2, (unsigned long long) (t3 - t2));
            atomicAdd((unsigned long long*) o + 3, (unsigned long long) (t4 - t3));
        }
        t0 = t4;
    }
}
__global__ void k_spin(long long n) {
    const long long t = clock64();
    while (clock64() - t < n) {
    }
}
// the ceiling: every matrix read once by a big grid, no dependence
__global__ void __launch_bounds__(256) k_read(const int8_t* W, size_t n16, float* out) {
    float a = 0.f;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n16; i += (size_t) gridDim.x * 256) {
        const int4 v = __ldg((const int4*) W + i);
        a += (float) (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (a == 12345.f) out[0] = a;
}

int main(int argc, char** argv) {
    const int S = argc > 1 ? std::atoi(argv[1]) : 80;
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    int nsm;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int R : {512, 1024, 2048}) {
        const size_t wb = (size_t) S * R * K;
        std::vector<int8_t> hw(wb);
        uint32_t z = 12345;
        for (auto& v : hw) z = z * 1664525u + 1013904223u, v = (int8_t) (z >> 24);
        std::vector<float> hx(K);
        for (auto& v : hx) z = z * 1664525u + 1013904223u, v = (float) (z >> 8) / (1u << 24) - 0.5f;
        int8_t* W;
        float *x0, *y, *y2;
        unsigned* bar;
        CK(cudaMalloc(&W, wb));
        CK(cudaMalloc(&x0, K * 4));
        CK(cudaMalloc(&y, (size_t) S * R * 4));
        CK(cudaMalloc(&y2, (size_t) S * R * 4));
        CK(cudaMalloc(&bar, 64 * 4));
        CK(cudaMemcpy(W, hw.data(), wb, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x0, hx.data(), K * 4, cudaMemcpyHostToDevice));
        const int reps = 20;
        auto timeit = [&](auto run) {
            run();
            run();
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(e0, st));
            for (int r = 0; r < reps; ++r) run();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return 1e3f * ms / reps / S;   // us a step
        };
        // the ceiling
        const float tr = timeit([&] { k_read<<<nsm * 8, 256, 0, st>>>(W, wb / 16, y2); });
        // graphs
        auto graph = [&](bool wfirst) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int s = 0; s < S; ++s) {
                const int8_t* Ws = W + (size_t) s * R * K;
                const float* yp = s ? y + (size_t) (s - 1) * R : nullptr;
                if (wfirst) k_step<true><<<R / 8, 256, 0, st>>>(Ws, x0, yp, y + (size_t) s * R, R);
                else k_step<false><<<R / 8, 256, 0, st>>>(Ws, x0, yp, y + (size_t) s * R, R);
            }
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            const float t = timeit([&] { CK(cudaGraphLaunch(ge, st)); });
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
            return t;
        };
        const float ta = graph(false), ta2 = graph(true);
        std::vector<float> ref((size_t) S * R), got((size_t) S * R);
        CK(cudaMemcpy(ref.data(), y, ref.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("R %4d (%.1f MB a step): read-all %.2f us a step (%.0f GB/s), graph %.2f, graph w-first %.2f\n", R, R * K / 1e6, tr,
                    R * K / tr / 1e3, ta, ta2);
        // persistent: RPW rows a warp, grid R / 8 / RPW blocks
        auto mega = [&](auto kern, int rpw, const char* name) {
            const int grid = R / 8 / rpw;
            int bps;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, 256, 0));
            if (grid > bps * nsm) {
                std::printf("  %-10s RPW %d: %d blocks > %d resident, skipped\n", name, rpw, grid, bps * nsm);
                return;
            }
            int s_ = S, r_ = R;
            void* args[] = {(void*) &W, (void*) &x0, (void*) &y, (void*) &r_, (void*) &s_, (void*) &bar};
            CK(cudaMemset(bar, 0, 64 * 4));
            CK(cudaMemset(y, 0, (size_t) S * R * 4));
            const float t = timeit([&] { CK(cudaLaunchCooperativeKernel((const void*) kern, grid, 256, args, 0, st)); });
            CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
            std::printf("  %-10s RPW %d (%3d blocks, %d an SM fit): %.2f us a step (%.0f GB/s), same bits: %s\n", name, rpw, grid, bps, t,
                        R * K / t / 1e3, same ? "yes" : "NO");
        };
        mega(k_mega<1, false>, 1, "mega");
        mega(k_mega<2, false>, 2, "mega");
        mega(k_mega<4, false>, 4, "mega");
        mega(k_mega<1, true>, 1, "mega+pf");
        mega(k_mega<2, true>, 2, "mega+pf");
        mega(k_mega<4, true>, 4, "mega+pf");
        {   // the phases (cycles), and the cycles a microsecond from a spin of known length
            const int grid = R / 8;
            int bpt;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpt, k_mega_t<1>, 256, 0));
            if (grid > bpt * nsm) std::printf("  phases: %d blocks > %d resident, skipped\n", grid, bpt * nsm);
            long long* tm;
            if (grid <= bpt * nsm) {
            CK(cudaMalloc(&tm, (size_t) grid * 4 * 8));
            CK(cudaMemset(tm, 0, (size_t) grid * 4 * 8));
            CK(cudaMemset(bar, 0, 64 * 4));
            int s_ = S, r_ = R;
            void* args[] = {(void*) &W, (void*) &x0, (void*) &y, (void*) &r_, (void*) &s_, (void*) &bar, (void*) &tm};
            CK(cudaEventRecord(e0, st));
            CK(cudaLaunchCooperativeKernel((const void*) k_mega_t<1>, grid, 256, args, 0, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            std::vector<long long> h((size_t) grid * 4);
            CK(cudaMemcpy(h.data(), tm, h.size() * 8, cudaMemcpyDeviceToHost));
            CK(cudaEventRecord(e0, st));
            k_spin<<<1, 1, 0, st>>>(100000000LL);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float msp;
            CK(cudaEventElapsedTime(&msp, e0, e1));
            const double cpu = 1e8 / (1e3 * msp);   // cycles a us
            double a[4] = {0, 0, 0, 0}, mx[4] = {0, 0, 0, 0};
            for (int b = 0; b < grid; ++b)
                for (int i = 0; i < 4; ++i) {
                    const double v = (double) h[(size_t) b * 4 + i] / (S - 8) / cpu;
                    a[i] += v / grid;
                    mx[i] = std::max(mx[i], v);
                }
            std::printf("  phases (RPW 1, %.0f MHz, %.2f us a step): x staged %.2f (max %.2f), weights in %.2f (%.2f), dots %.2f (%.2f), "
                        "barrier %.2f (%.2f) us\n", cpu, 1e3 * ms / S, a[0], mx[0], a[1], mx[1], a[2], mx[2], a[3], mx[3]);
            CK(cudaFree(tm));
            }
        }
        CK(cudaFree(W));
        CK(cudaFree(x0));
        CK(cudaFree(y));
        CK(cudaFree(y2));
        CK(cudaFree(bar));
    }
    return 0;
}
