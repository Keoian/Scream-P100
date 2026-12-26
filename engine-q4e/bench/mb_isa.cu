// mb_isa.cu: throughput of single instructions on card 0 (4 Dec 2026): PRMT, LOP3, SHR, FADD, FFMA, XMAD (32-bit IMUL), I2F, per
// clock and SM, from long dependent-free streams (8 independent chains a thread, 16 warps a block, a block an SM x 4).
// Build: nvcc -O3 -std=c++17 -arch=sm_60 -o mb_isa mb_isa.cu
#include <cstdio>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));    \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

constexpr int IT = 4096;

template <int OP>
__global__ void k_op(unsigned* out, unsigned seed) {
    unsigned a[8];
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = seed * (threadIdx.x + 1) + j * 0x9e3779b9u, f[j] = (float) a[j] * 1e-9f;
    for (int i = 0; i < IT; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (OP == 0) a[j] = __byte_perm(a[j], 0x4B000000u, 0x7650 + j);                  // PRMT
            if constexpr (OP == 1) {
                unsigned r;
                asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a[j]), "r"(0xF0Fu + j), "r"(0x4B000000u));   // (a & b) | c
                a[j] = r;
            }
            if constexpr (OP == 2) a[j] = (a[j] >> (j + 1)) + 0x1234567u;                         // SHR (+ IADD)
            if constexpr (OP == 3) f[j] = f[j] + 1.000001f;                                         // FADD
            if constexpr (OP == 4) f[j] = f[j] * 0.999999f + 1e-7f;                                 // FFMA
            if constexpr (OP == 5) a[j] = a[j] * (0x9e3779b1u + j);                                 // IMUL (XMADs)
            if constexpr (OP == 6) f[j] += (float) (a[j] >> 24), a[j] += 0x01000193u;               // I2F (+ SHR, FADD, IADD)
            if constexpr (OP == 7) a[j] = a[j] + (0x1234567u + j);                                  // IADD
        }
    }
    unsigned s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s ^= a[j] ^ __float_as_uint(f[j]);
    if (s == 0x12345678u) out[0] = s;
}

template <int OP>
static int run(const char* name, int nsm, int clk_khz, double per) {
    unsigned* out;
    CK(cudaMalloc(&out, 4));
    k_op<OP><<<nsm * 4, 512>>>(out, 1);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    k_op<OP><<<nsm * 4, 512>>>(out, 2);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double ops = (double) nsm * 4 * 512 * IT * 8 * per;
    const double per_clk_sm = ops / (ms * 1e-3) / nsm / (clk_khz * 1e3);
    std::printf("%-6s %8.3f ms  %6.1f ops a clock and SM (at the max clock %d MHz)\n", name, ms, per_clk_sm, clk_khz / 1000);
    CK(cudaFree(out));
    return 0;
}

int main() {
    CK(cudaSetDevice(0));
    int nsm, clk;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
    run<3>("FADD", nsm, clk, 1);
    run<4>("FFMA", nsm, clk, 1);
    run<7>("IADD", nsm, clk, 1);
    run<0>("PRMT", nsm, clk, 1);
    run<1>("LOP3", nsm, clk, 1);
    run<2>("SHR+IADD", nsm, clk, 2);
    run<5>("IMUL", nsm, clk, 1);
    run<6>("I2F+3", nsm, clk, 4);
    return 0;
}
