// mb_launch.cu: what a kernel node costs in a CUDA graph on the P100 (4 Dec 2026): chains of N kernels that do nothing (or touch
// one float a thread), at grids of 1 / 56 / 112 / 448 blocks of 256 threads, one graph launch each, on card 0. The window graph of
// q4e has a few hundred such nodes a token: their sum is the floor of a window, whatever the kernels do.
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -o mb_launch mb_launch.cu
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

__global__ void k_empty() {}
__global__ void k_touch(float* p) { p[blockIdx.x * blockDim.x + threadIdx.x] += 1.f; }

template <class F>
static float time_graph(cudaStream_t st, int n, F launch) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < n; ++i) launch();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    const int R = 20;
    CK(cudaEventRecord(a, st));
    for (int r = 0; r < R; ++r) CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    return 1e3f * ms / R / n;   // us a node
}

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    float* p;
    CK(cudaMalloc(&p, 448 * 256 * 4));
    CK(cudaMemset(p, 0, 448 * 256 * 4));
    for (int n : {100, 600}) {
        for (int grid : {1, 56, 112, 448}) {
            const float e = time_graph(st, n, [&] { k_empty<<<grid, 256, 0, st>>>(); });
            const float t = time_graph(st, n, [&] { k_touch<<<grid, 256, 0, st>>>(p); });
            std::printf("%3d nodes, grid %3d: empty %.2f us a node, touching %.2f us a node\n", n, grid, e, t);
        }
    }
    return 0;
}
