// p100_dma_box.cuh: the copy engine's mailbox and its words in VRAM (p100_dma.cuh); the router's last block writes them too (FNX_FOLD,
// moe.cuh). Included inside fnx's unnamed namespace.
#ifndef FNX_P100_DMA_BOX
#define FNX_P100_DMA_BOX
constexpr int DMA_MAX = MAXT * TOPK;   // a layer's distinct picks, at most
struct DmaEnt {
    const char* src_gu;
    char* dst_gu;
    const char* src_dn;
    char* dst_dn;
};
struct DmaBox {   // mapped host memory: the card writes the entries and n, then seq
    volatile unsigned seq;
    int n;
    size_t gu_bytes, dn_bytes;
    DmaEnt ent[DMA_MAX];
};
struct DmaDev {   // VRAM
    unsigned seq;    // the card's count of lists
    unsigned want;   // the last list's number, 0 when it was empty
    unsigned flag;   // the host thread's: the last list it copied
    unsigned err;    // 1: a wait timed out, 2: a wait for guessed experts did
    unsigned seq2, want2, flag2;   // FNX_PREFETCH: the same for the lists of guessed experts (box2, cs2)
    unsigned flag_gu, flag2_gu;    // the lists whose gate|up parts have landed (the copier sends them first; FNX_NOC_FILE split)
    unsigned gu_done[DMA_MAX], dn_done[DMA_MAX];   // split 2: the list whose k-th expert's gate|up / down part has landed
};
// the CPU path's mailbox (p100_cpu.cuh) and the copy into it: k_cpu_post's, and with FNX_CPU_POST_RR the router's last block's
struct CpuBox {   // mapped host memory: the card writes the list, the picks and the rows, then seq
    volatile unsigned seq;
    int n, T, layer;
    unsigned sum;                // the sum of every 32-bit word of the list, the picks and the rows: the host thread checks it
    unsigned pad[3];             // the rows stay on a 16-byte boundary (the kernels copy them 16 bytes a step)
    int list[DMA_MAX];           // the listed experts (layer * NEXP + expert)
    int topi[MAXT * TOPK];       // the window's picks, pair t * TOPK + k
    uint16_t x[MAXT * N];        // the window's FFN input rows, f16
};
// rows r0..r1-1 of the window (16 bytes a step), and with row 0 the list and the picks, into the mailbox: this thread's share, and the
// sum of the 32-bit words it wrote
__device__ __forceinline__ unsigned box_copy(const int* __restrict__ list, const int* __restrict__ topi, int T, const uint16_t* __restrict__ xh, CpuBox* box, int k, int tid,
                                             int nth, int r0, int r1) {
    unsigned sum = 0;
    const uint4* src = reinterpret_cast<const uint4*>(xh);
    uint4* dst = reinterpret_cast<uint4*>(box->x);
    for (int i = r0 * (N / 8) + tid; i < r1 * (N / 8); i += nth) {
        const uint4 v = src[i];
        dst[i] = v;
        sum += v.x + v.y + v.z + v.w;
    }
    if (r0 == 0) {
        for (int i = tid; i < k; i += nth) {
            const int v = list[1 + i];
            box->list[i] = v;
            sum += (unsigned) v;
        }
        for (int i = tid; i < T * TOPK; i += nth) {
            const int v = topi[i];
            box->topi[i] = v;
            sum += (unsigned) v;
        }
    }
    return sum;
}
#endif
