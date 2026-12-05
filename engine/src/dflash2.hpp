// dflash2.hpp - the DFlash 2 drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2; a GGUF of it: foobarbif's
// dflash2-Qwen4-35B-A3B-Q8_0.gguf) beside the MTP layer: FNX_DFLASH2=<its gguf>. A block pass drafts up to D2BLK - 1 tokens at once
// from the model's own layer inputs; every draft is checked by the model as an MTP draft is, so the output does not change.
//
// After llama.cpp's dflash.cpp / dflash2.cpp graphs and Megla's port of the Inkling 2 Mini drafter (engine-inkling2/src/
// ink2_dflash2.cuh). Qwen4's drafter: 5 layers of N = 2048, 16 query heads of 128 on 2 KV heads, FFN 6144, NeoX RoPE (the file's
// base), RMS norms, a two-tap grouped dynamic convolution around the attention and the FFN, causal attention in a window of 2048.
//  - context: the mixed input of the model's layers 20, 24, 28, 32, 36 (what each layer's hyper-connection read hands its mixer),
//    5 x N through fc and a norm, then every layer's k and v projections into a ring of D2RING positions. llama.cpp (qwen4exp.cpp,
//    hc_stream_mean) feeds it the mean of the four residual streams there instead: with that the drafter's first draft stood
//    63 % of the time here against 71 %, and six answers took 1,055 rounds of 7 drafts against 823 (window w50). SGLang, where the
//    drafter is served, captures the rows read here (sgl-project/sglang#55182), and ggml-org/llama.cpp#33695 changes llama.cpp to them;
//  - a block: the last checked token and D2BLK - 1 mask tokens at positions P .. P + D2BLK - 1 (the model's embedding rows as they
//    are), 5 layers (their products on the engine's Q8_0 kernels, the input rows as q8_1), the output norm, the model's head (the
//    draft vocabulary's rows, as the MTP layer's head) and its top D2K a row; one graph a card, about 3 ms;
//  - the selector: score[c] = logit[c] + <A[prev] * gate, B[cand c]> over the top D2K, gate = selector_hidden . hidden; the host
//    walks it (the best of each row, the one before it as prev) and stops under a floor of the best one's share.
// The whole drafter is on every card (both compute the block, each its part of the head).
#pragma once

#include "model.hpp"

#if FNX_Q35

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace fnx {

constexpr int D2L = 5, D2HD = 128, D2H = 16, D2KVH = 2, D2QPK = D2H / D2KVH, D2Q = D2H * D2HD, D2KVD = D2KVH * D2HD, D2FF = 6144;
constexpr int D2TAPS = 5, D2G = 16, D2NG = N / D2G, D2DYN = 4 * D2NG, D2K = 16, D2RANK = 256, D2BLK = 8;
constexpr int D2WIN = 2048, D2RING = 2560, D2KC = 32;   // the window; ring rows (the window, a block, a window's rows); keys a part
constexpr int D2NP = (D2WIN + D2BLK + D2KC - 1) / D2KC; // the attention's parts
constexpr int D2TS = 32;                                // the top-16's first pass: parts of a row
constexpr int D2QKV = D2Q + 2 * D2KVD;                  // a layer's q | k | v rows
static_assert(N == 2048 && D2Q == N && D2QPK == 8 && D2DYN == 512, "dflash2: Qwen4-35B-A3B's drafter");

struct D2Mat {
    Q8S s;
    int rows = 0, cols = 0;
};

// one card's copy: the weights (Q8_0 in the split layout, as the file has them), the rings and the buffers
struct D2Card {
    int dev = 0;
    D2Mat fck[D2TAPS];            // fc's five N-column blocks, [N][N] each (a tap's product on its own)
    D2Mat kv_all;                 // every layer's k | v rows: [D2L][2 * D2KVD][N] (the context's projections in one product)
    D2Mat qkv[D2L];               // [D2QKV][N]
    D2Mat wo[D2L], gu[D2L], down[D2L], aproj[D2L], mproj[D2L], selh;   // gu: gate | up, [2 * D2FF][N]
    float *hnorm = nullptr, *onorm = nullptr, *anorm[D2L] = {}, *fnorm[D2L] = {}, *qn[D2L] = {}, *kn_all = nullptr, *abase[D2L] = {},
          *mbase[D2L] = {};
    uint16_t *kc = nullptr, *vc = nullptr;   // [D2L][D2RING][D2KVD] f16
    // a window's rows (the context of what the model just read)
    float *cx = nullptr, *xin = nullptr, *kvb = nullptr;   // [MAXT][N], [MAXT][N], [MAXT][D2L * 2 * D2KVD]
    // the block
    float *emb = nullptr, *x = nullptr, *xn = nullptr, *c = nullptr, *dyn = nullptr, *qkvb = nullptr, *ao = nullptr, *o = nullptr,
          *t1 = nullptr, *gub = nullptr, *h = nullptr, *part = nullptr, *hid = nullptr, *gout = nullptr, *tv1 = nullptr, *tv = nullptr;
    int *ti1 = nullptr, *ti = nullptr, *ctl = nullptr;   // ctl: {P, the oldest position the ring holds}
    void* hq = nullptr;                                  // the block's hidden rows as q8_1 (the head's input)
    void* xq = nullptr;                                  // FNX_DFLASH2_Q8: a product's input rows as q8_1, [D2BLK][up to D2FF]
    float* logits = nullptr;                             // this card's part of the head over them, [D2BLK][its draft vocabulary]
    void *ev_b0 = nullptr, *ev_b1 = nullptr;             // the block's start and end on side_st
    float* gpart = nullptr;       // the products' column chunks before their sum
    // FNX_DFLASH2_SIDE: a window's taps [D2TAPS][MAXT][N], their products and the rings' rows on a stream beside the layers after the last tap
    float* taps = nullptr;
    void *side_st = nullptr, *ev_fork = nullptr, *ev_join = nullptr;
    bool forked = false;          // the window being enqueued has work on side_st to join
    // the prompt path: fc's sums of the rows the ring will keep, [D2RING][N], and its groups' first positions
    float *pcx = nullptr, *ptmp = nullptr;   // ptmp [D2WIN][N]: a tap's product before it is added
    uint16_t* ph16 = nullptr;                // [D2WIN][N] f16: a tap's rows for the prompt path's product
    int* ppos = nullptr;
    void* graph = nullptr;        // cudaGraphExec_t: the block pass
    std::vector<void*> allocs;
};

struct Dflash2 {
    std::vector<D2Card> cards;    // one per Model card
    Gguf g;                       // stays mapped: the selector's tables are read from it
    const Tensor *sel_prev = nullptr, *sel_next = nullptr;   // [vocab][D2RANK] Q8_0
    int taps[D2TAPS] = {};        // the model's layers whose inputs are read
    int tap_of[NL] = {};          // layer -> tap index, or -1
    int mask_token = 0;
    float eps = 1e-6f, rope_base = 1e7f;
    // host state
    float *h_tv = nullptr, *h_gate = nullptr, *h_emb = nullptr;   // pinned: [NCARD][D2BLK][D2K], [D2BLK][D2RANK], [2][N]
    int *h_ti = nullptr, *h_ctl = nullptr, *h_pos = nullptr;
    float* h_pcx = nullptr;       // pinned [D2RING][N]: a card's prompt rows on their way to the other
    std::vector<void*> pinned;
    // the ring: positions [lo, hi) hold the model's rows of the lane the ring follows (lane < 0: nothing)
    int lane = -1, lo = 0, hi = 0;
    int win_pos = -1, win_T = 0;  // the window that is not committed yet
    int last_pos = -1, last_T = 0;   // the last window (FNX_DFLASH2_DUMP)
    // the prompt path's rows: positions [pf_from, pf_to) summed so far per card as [first, last) of each
    int pf_from = -1, pf_to = -1;
    std::vector<std::pair<int, int>> pf_have[NCARD];
    // a block started on the cards' side streams and not waited for yet (d2_block_start / d2_block_wait)
    bool pending = false;
    int anchor = -1;
    std::chrono::steady_clock::time_point t_start;
    // counters (FNX_DFLASH2_STATS)
    long n_blocks = 0, n_drafts = 0, n_started = 0;
    double block_ms = 0.0, gpu_ms = 0.0;
    Dflash2(const Model& m, const std::string& gguf);
    ~Dflash2();
    Dflash2(const Dflash2&) = delete;
    Dflash2& operator=(const Dflash2&) = delete;
    // row id of the selector's predecessor / successor table as D2RANK floats
    void sel_row(const Tensor* t, int id, float* out) const;
    // the ring's bookkeeping: rows [a, b_write) are about to be written, [a, b_real) of them the model's own
    void note_write(int a, int b_real, int b_write);
};

// kernels' host wrappers (dflash2.cu), for engine.cu and prefill.cu; st: the card's stream
// d.cx[t] (+)= fck . taps[t] for T <= MAXT rows of a layer's input
void d2_fc(const D2Card& d, const D2Mat& fck, const float* taps, int T, bool add, void* st);
// FNX_DFLASH2_TAP=0 (an experiment): the mean of the HC streams of T rows as the layer's hc read sees them (R, and bo still to be
// added with inj), into out [T][N]
void d2_tap_rows(const float* R, const float* bo, const float* inj, int T, float* out, void* st);
void d2_acc(float* y, const float* x, size_t n, bool add, void* st);
// T <= MAXT rows of fc sums -> the rings: xin = rms(cx) * hnorm, every layer's k | v, K = rope(rms_head(k) * k_norm) and V at *pos0 + t
void d2_ingest(const Dflash2& d2, const D2Card& d, const float* cx, int T, const int* pos0, void* st);

}  // namespace fnx

#endif   // FNX_Q35
