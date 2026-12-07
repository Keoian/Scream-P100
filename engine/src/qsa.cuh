// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. Every card computes the same selection from the same inputs.
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

// FNX_PF_SEL_SPLIT: card < 0 selects for every card, as global block numbers (the cells j * QSA_POOL + m of each selected block j in
// index order, then the tail's); k_sel_split splits such a row between the cards. card >= 0: this card's blocks as local numbers, as before
__device__ __forceinline__ bool sel_own(int j, int card) { return card < 0 || kv_card(j) == card; }
__device__ __forceinline__ int sel_blk(int j, int card) { return card < 0 ? j : kv_local_block(j); }


__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
#pragma unroll 4
    for (int c = lane * 2; c < N; c += 64) {
        const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
        const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    if ((p + 1) % QSA_POOL != 0) return;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    const int j = (p + 1) / QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        const int j = (p + 1) / QSA_POOL - 1;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = s;
}

// k_idx_score in tiles (FNX_QSA_TILE=1, the P100 port). k_idx_score reads a key again for every row and a query value from shared
// memory for every multiply (~0.5 T MAC/s: at a 130k position a quarter and at 400k over a half of the prompt path's time, and a
// tenth and more of a decode window's). Here a thread scores R rows by P pools at once: a key is read once for R rows and a row's
// query values once for P pools. A (row, pool, head)'s sum runs over the dims in k_idx_score's order with its fmaf pairs and the
// heads' relus are summed as there, so the same scores bit for bit (mikro/khc/qsa_adapt_test.cu compares them).
// The best tile depends on the rows and the position, and a decode window's launches are captured in a graph per T, so the
// kernel picks the tile itself, from T and the window's position: every block of a launch picks the same one. The grid is a
// count of blocks from T and the context only; a tile of rows gets an equal share of them and its threads stride over the pools
// the tile's last row sees. One position for all rows (*pos0p + t): not for lanes (k_idx_score there).
// The rows a thread are as measured with the rows forced (qsa_adapt_test.cu's f columns; mikro/khc/pravilo.py scores a rule on
// them). A prompt's group (T > 16): 4 everywhere (8 are no faster even with the keys far past the L2). A decode window: 8 only
// where the keys are far past the L2 and 8 rows leave half the tiles of 4; else 4 from QSA_TILE_FAR pools; nearer whichever of
// 1, 2, 4 takes the least time by the waves of threads it needs (a wave: the threads the card runs at once; about 9, 19 and
// 35 us for 1, 2 and 4 rows a thread), the more rows on a tie.
constexpr int QSA_TILE_WAVE = 13824;   // threads
constexpr int QSA_TILE_FAR = 16384;    // pools
__host__ __device__ __forceinline__ int qsa_tile_rows(int T, int nv) {
    if (T <= 2) return 1;
    if (T <= 4) return T * nv <= 45000 ? 1 : 4;
    if (T > 16) return 4;
    if (nv >= ((((T - 1) >> 2) & 1) ? 24576 : 81920)) return 8;   // T 5..8 and 13..16: two tiles of 4 become one of 8
    if (nv >= QSA_TILE_FAR) return 4;
    const int h = (nv + 1) / 2;   // threads a tile of 2 pools a thread keeps busy
    const int c1 = ((T * nv + QSA_TILE_WAVE - 1) / QSA_TILE_WAVE) * 9;
    const int c2 = ((((T + 1) / 2) * h + QSA_TILE_WAVE - 1) / QSA_TILE_WAVE) * 19;
    const int c4 = ((((T + 3) / 4) * h + QSA_TILE_WAVE - 1) / QSA_TILE_WAVE) * 35;
    return c4 <= c2 && c4 <= c1 ? 4 : c2 <= c1 ? 2 : 1;
}

// the tile's R rows (from t0; `rows` of them real, the rest zeros in qs) against the pools j0, j0 + step, ... below nvm, P at a time
template <int R, int P>
__device__ __forceinline__ void idx_score_tile(const float* qs, const __half* __restrict__ pooled, const KvPages& g, float* __restrict__ scores,
                                               int max_pools, int t0, int rows, int p0, int nvm, int j_first, int step) {
    const float w = rsqrtf((float) QSA_DIM);
    for (int j0 = j_first; j0 < nvm; j0 += step) {
        const uint4* kr[P];
#pragma unroll
        for (int a = 0; a < P; ++a) kr[a] = reinterpret_cast<const uint4*>(pooled + kvp_block(g, min(j0 + a, nvm - 1)));
        float d[R][P][QSA_HEADS];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int a = 0; a < P; ++a)
#pragma unroll
                for (int h = 0; h < QSA_HEADS; ++h) d[r][a][h] = 0.f;
#pragma unroll 2
        for (int c = 0; c < QSA_DIM / 8; ++c) {
            float2 kv[P][4];
#pragma unroll
            for (int a = 0; a < P; ++a) {
                const uint4 u = kr[a][c];
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
                for (int k = 0; k < 4; ++k) kv[a][k] = __half22float2(h2[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int dim = c * 8 + 2 * k;
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int h = 0; h < QSA_HEADS; ++h) {
                        const float qx = qs[(r * QSA_HEADS + h) * QSA_DIM + dim], qy = qs[(r * QSA_HEADS + h) * QSA_DIM + dim + 1];
#pragma unroll
                        for (int a = 0; a < P; ++a) d[r][a][h] = fmaf(qx, kv[a][k].x, fmaf(qy, kv[a][k].y, d[r][a][h]));
                    }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int nv = (p0 + r + 1) / QSA_POOL;   // the row's own pools, as k_idx_score's
            if (r >= rows || nv <= QSA_TOP) continue;
#pragma unroll
            for (int a = 0; a < P; ++a) {
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[r][a][h], 0.f) * w;
                if (j0 + a < nv) scores[(size_t) (t0 + r) * max_pools + j0 + a] = s;
            }
        }
    }
}

// RMAX: the most rows a thread (a power of two, 8 at most; no less than qsa_tile_rows gives for the launch's T: 1 for T <= 2,
// 4 for T <= 4, else 8; the instance sizes the shared queries and what the compiler has to keep in registers). The grid: no
// fewer blocks than the next power of two from T, so every tile has one (a tile's share is a power of two: shifts, no division,
// since a block with nothing to score should leave as fast as it can).
template <int RMAX>
__global__ void __launch_bounds__(256) k_idx_score_a(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                     float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    const int pos0 = *pos0p;
    int R = qsa_tile_rows(T, (pos0 + T) / QSA_POOL);
    if (R > RMAX) R = RMAX;
    const int lr = 31 - __clz(R), P = R > 1 ? 2 : 1, tiles = (T + R - 1) >> lr;
    const int lb = (31 - __clz((int) gridDim.x)) - (32 - __clz(tiles - 1));   // a tile's share of the blocks: 1 << lb
    const int ti = blockIdx.x >> lb, bi = blockIdx.x & ((1 << lb) - 1);
    if (ti >= tiles) return;
    const int t0 = ti * R, rows = min(R, T - t0), p0 = pos0 + t0;
    const int nvm = (p0 + rows) / QSA_POOL;   // the tile's last row sees the most pools
    if (nvm <= QSA_TOP || bi * (int) blockDim.x * P >= nvm) return;   // the whole block: no pool of the tile's to score
    __shared__ float qs[RMAX * QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < R * QSA_HEADS * QSA_DIM; k += blockDim.x)
        qs[k] = k < rows * QSA_HEADS * QSA_DIM ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + k] : 0.f;
    __syncthreads();
    const int j0 = (bi * (int) blockDim.x + (int) threadIdx.x) * P, step = ((int) blockDim.x << lb) * P;
    switch (R) {
        case 1: idx_score_tile<1, 1>(qs, pooled, g, scores, max_pools, t0, rows, p0, nvm, j0, step); break;
        case 2:
            if (RMAX >= 2) idx_score_tile<2, 2>(qs, pooled, g, scores, max_pools, t0, rows, p0, nvm, j0, step);
            break;
        case 4:
            if (RMAX >= 4) idx_score_tile<4, 2>(qs, pooled, g, scores, max_pools, t0, rows, p0, nvm, j0, step);
            break;
        default:
            if (RMAX >= 8) idx_score_tile<8, 2>(qs, pooled, g, scores, max_pools, t0, rows, p0, nvm, j0, step);
            break;
    }
}

// FNX_QSA_STAGE (qsa_stage.inc, 29 Nov 2026): a decode window's indexer scores with the visible blocks' keys staged in
// shared memory. A block takes QS_K = 64 keys at a time (128 f16 each, 256 bytes), read once with whole 16-byte lanes (16 lanes a key)
// for every row of the window. Its 8 warps are 4 heads x 2 groups of 32 keys: a warp runs one head's dot product for its 32 keys (a lane
// a key) over the 128 dims in the order k_idx_score and idx_score_tile run it (dims in pairs, fmaf(qx, kx, fmaf(qy, ky, d)), the
// query read by every lane at once), then the heads meet in shared memory and the first head's warps sum relu(d) * w in head order
// as those kernels do. So every score is the same bits as theirs; a tile of up to RMAX rows a pass. Rows past RMAX in further passes.
constexpr int QS_K = 64, QS_LD = QSA_DIM / 8 + 1;   // a staged key: 16 uint4 and one of padding (the lanes' keys 68 words apart)
template <int RMAX>
__global__ void __launch_bounds__(256) k_idx_score_s(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                     float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    __shared__ uint4 sk[QS_K * QS_LD];
    __shared__ float qs[RMAX * QSA_HEADS * QSA_DIM];
    __shared__ float sd[RMAX * QSA_HEADS * QS_K];
    const int pos0 = *pos0p;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, h = wi & 3, key = (wi >> 2) * 32 + lane;
    const float w = rsqrtf((float) QSA_DIM);
    for (int t0 = 0; t0 < T; t0 += RMAX) {
        const int rows = min(RMAX, T - t0), p0 = pos0 + t0;
        const int nvm = (p0 + rows) / QSA_POOL;   // the tile's last row sees the most blocks
        if (nvm <= QSA_TOP) continue;
        __syncthreads();
        for (int k = tid; k < RMAX * QSA_HEADS * QSA_DIM; k += blockDim.x)
            qs[k] = k < rows * QSA_HEADS * QSA_DIM ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + k] : 0.f;
        for (int j0 = blockIdx.x * QS_K; j0 < nvm; j0 += gridDim.x * QS_K) {
            __syncthreads();
#pragma unroll
            for (int m = 0; m < QS_K * (QSA_DIM / 8) / 256; ++m) {   // 4 uint4 a thread
                const int i = tid + m * 256, kk = i >> 4, c = i & 15;
                const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, min(j0 + kk, nvm - 1)));
                sk[kk * QS_LD + c] = kr[c];
            }
            __syncthreads();
            float d[RMAX];
#pragma unroll
            for (int r = 0; r < RMAX; ++r) d[r] = 0.f;
#pragma unroll 2
            for (int c = 0; c < QSA_DIM / 8; ++c) {
                const uint4 u = sk[key * QS_LD + c];
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                float2 kv[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) kv[k] = __half22float2(h2[k]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int dim = c * 8 + 2 * k;
#pragma unroll
                    for (int r = 0; r < RMAX; ++r) {
                        const float qx = qs[(r * QSA_HEADS + h) * QSA_DIM + dim], qy = qs[(r * QSA_HEADS + h) * QSA_DIM + dim + 1];
                        d[r] = fmaf(qx, kv[k].x, fmaf(qy, kv[k].y, d[r]));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RMAX; ++r) sd[(r * QSA_HEADS + h) * QS_K + key] = d[r];
            __syncthreads();
            if (h == 0) {
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const int nv = (p0 + r + 1) / QSA_POOL;   // the row's own blocks, as k_idx_score's
                    if (r >= rows || nv <= QSA_TOP || j0 + key >= nv) continue;
                    float s = 0.f;
#pragma unroll
                    for (int hh = 0; hh < QSA_HEADS; ++hh) s += fmaxf(sd[(r * QSA_HEADS + hh) * QS_K + key], 0.f) * w;
                    scores[(size_t) (t0 + r) * max_pools + j0 + key] = s;
                }
            }
        }
    }
}

#if FNX_ARCH >= 70
// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score's order
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
}
#endif  // FNX_ARCH >= 70

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
constexpr int QSA_SEL_THREADS = 1024;

__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
        // atomics all hit two or three bins and queue)
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
#elif FNX_ARCH >= 70
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
#endif
#if FNX_HIP || FNX_ARCH >= 70
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
#else
            if (in) atomicAdd(&hist[bin], 1u);
#endif
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    // exclusive scans (Hillis-Steele over the block)
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && sel_own(j, card);
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && sel_own(j, card)) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = sel_blk(j, card) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (sel_own(jt, card))
            for (int m = 0; m < n_tail; ++m) row[n++] = sel_blk(jt, card) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

// k_idx_select with a bound and candidates (FNX_QSA_SEL=1, the P100 port). k_idx_select passes over a row's scores seven times:
// four with an atomic a key into 256 counters and three in a chunk a thread (a line a lane, so a warp's step touches 32 lines);
// at a 130k position that is 5.6 us a row and at 390k 22 us (a tenth and more of the prompt path's time there), with over 70
// barriers a row. Here three light passes, a line a warp's step each: (1) a thread's largest score over its strided share; the
// bound L is the least over the warps of a warp's 16th largest such maximum, so 32 x 16 = 512 scores at least are no less than L
// and every block k_idx_select would take is among the scores no less than L (about 1,100 of them whatever the row's length:
// mikro/khc/sim_meja.py); (2) the count of those a warp, a warp's scores being a contiguous range; (3) their keys and indices
// into shared memory in index order. Then k_idx_select's own radix steps, ties and output on the candidates alone, with the
// prefix sums a warp by shuffles (two barriers a sum). The 512th largest of the candidates is the 512th largest of the row and
// the ties at it keep their index order, so the same cells and count as k_idx_select's (mikro/khc/qsa_sel_test.cu compares
// them). A row with more candidates than QSA_SELC_CAP (scores nearly all equal) goes through k_idx_select's passes as they were.
// ALL: a row of no more scores than that skips (1) and (2), every score a candidate. One position for all rows (*pos0p + t):
// not for lanes (k_idx_select there).
constexpr int QSA_SELC_CAP = 3072;                                                       // candidates a row at most
constexpr int QSA_SELC_PER = (QSA_SELC_CAP + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS;   // candidates a thread at most

// the block's exclusive prefix sum of v in thread order, and the sum (32 warps; s: 32 shared ints, free again at return)
__device__ __forceinline__ int selc_scan(int v, int* s, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += u;
    }
    if (lane == 31) s[warp] = inc;
    __syncthreads();
    const int w = s[lane];   // the warps' sums, one a lane
    int winc = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += u;
    }
    const int before = __shfl_sync(0xffffffffu, winc - w, warp);
    total = __shfl_sync(0xffffffffu, winc, 31);
    __syncthreads();
    return before + inc - v;
}

// k_idx_select's passes over all the row's scores (its text; hist: 256, ps: 2, s_gt and s_eq: QSA_SEL_THREADS shared words)
static __device__ __noinline__ void selc_all(const unsigned* __restrict__ key, int* __restrict__ row, int* __restrict__ n_cells, int t, int p,
                                      int card, unsigned* hist, unsigned* ps, int* s_gt, int* s_eq) {
    const int tid = threadIdx.x, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            if (j < nv && (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const int lane = tid, hi = 255 - 8 * lane;
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                ps[0] = prefix | ((unsigned) b << shift);
                ps[1] = want - acc;
            }
        }
        __syncthreads();
        prefix = ps[0];
        want = ps[1];
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_eq = 0;
    for (int j = j0; j < j1; ++j) n_eq += key[j] == thr;
    s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_eq[tid] += e;
        __syncthreads();
    }
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && sel_own(j, card);
        }
    }
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && sel_own(j, card)) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = sel_blk(j, card) * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (sel_own(jt, card))
            for (int m = 0; m < n_tail; ++m) row[n++] = sel_blk(jt, card) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = n;
    }
}

// FNX_QSA_SEL=2 (6 Dec 2026): k_idx_select_c with its first pass on the whole card. k_idx_select_c's three passes over a row's
// scores run in one block (one multiprocessor of 56 for a row): at a 262k position 60 us a layer whatever the window's rows,
// at 917k about 0.2 ms, a tenth of a decode window there. Here k_qsa_cmax first reads the row once with every multiprocessor and
// keeps two things: k_idx_select_c's pass 1 itself (thread tid's largest of the scores tid, tid + 1024, ...: atomicMax of the
// blocks' parts, the same values) and the maxima of up to QSA_CM contiguous chunks; the row's block then (1) takes the bound L
// from pass 1 exactly as k_idx_select_c does (the same L, so the same candidates); (2) lists the chunks whose maximum is no less
// than L, in order; (3) runs
// k_idx_select_c's passes 2 and 3 over those chunks' scores alone, as one array in index order. Every score no less than L is in
// such a chunk, so the candidates, in the same order, and the cells are k_idx_select_c's. More than QSA_QC_CAP such chunks or
// QSA_SELC_CAP candidates: k_idx_select's passes, as there. Windows only (T <= MAXT: the maxima are kept for MAXT rows).
// FNX_QSA_SELSTAT=1 (a count): rows past ALL, of them through selc_all, their candidates, and (SEL=2) the chunks they came from
__device__ unsigned long long qsa_stat_d[4];
__device__ int qsa_stat_on_d;
constexpr int QSA_CM = 16384;      // chunk maxima a row
constexpr int QSA_QC_CAP = QSA_SELC_CAP;   // chunks the candidates come from, at most (no more than the candidates: no more fallbacks than SEL=1)

// a row's words: QSA_CM chunk maxima, then the QSA_SEL_THREADS column maxima (k_idx_select_c's pass 1: thread tid's largest of the
// scores tid, tid + 1024, ...), kept at 0 between launches (the row's block reads them and puts 0 back)
constexpr int QSA_CMW = QSA_CM + QSA_SEL_THREADS;
constexpr int QSA_CMB = 64;   // k_qsa_cmax's blocks a row
// rows of at least this many blocks take the chunks (w102 on natural text: 3-4 % faster windows at 917k, level at 262k); shorter
// rows run k_idx_select_c's own passes in the same launch
constexpr int QSA_CM_MIN = 98304;
// the chunks' size: a power of two (a warp's lanes hold whole chunks), at most 32, so that a row's chunks fit QSA_CM
__host__ __device__ __forceinline__ int qsa_cs(int nv) {
    int c = 1;
    while (c < 32 && c * QSA_CM < nv) c <<= 1;
    return c;
}
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_qsa_cmax(const float* __restrict__ scores, unsigned* __restrict__ cm, int max_pools,
                                                             const int* pos0p) {
    const int t = blockIdx.y, p = *pos0p + t, nv = (p + 1) / QSA_POOL;
    if (nv < QSA_CM_MIN) return;   // k_idx_select_c's own passes there
    const int tid = int(threadIdx.x), nr = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS;   // the row's lines of 1024 scores
    const int r0 = int(blockIdx.x) * nr / QSA_CMB, r1 = (int(blockIdx.x) + 1) * nr / QSA_CMB;
    if (r0 >= r1) return;
    const int cs = qsa_cs(nv);
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    unsigned* cmr = cm + (size_t) t * QSA_CMW;
    unsigned col = 0;
    for (int r = r0; r < r1; ++r) {
        const int j = r * QSA_SEL_THREADS + tid;
        unsigned k = j < nv ? key[j] : 0u;
        col = max(col, k);
        for (int o = 1; o < cs; o <<= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, o));
        if ((tid & (cs - 1)) == 0 && j < nv) cmr[j / cs] = k;
    }
    if (col) atomicMax(&cmr[QSA_CM + tid], col);
}

template <int ALL, bool CM = false>
__global__ void __launch_bounds__(QSA_SEL_THREADS, CM ? 1 : 2) k_idx_select_c(const float* __restrict__ scores, int* __restrict__ cells,
                                                                     int* __restrict__ n_cells, int max_pools, const int* pos0p, int card,
                                                                     unsigned* __restrict__ cm = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    int* row = cells + (size_t) t * QSA_MAXSEL;
    __shared__ unsigned ck[QSA_SELC_CAP];   // the candidates' keys and indices, in index order
    __shared__ int cj[QSA_SELC_CAP];
    __shared__ unsigned hist[256];
    __shared__ unsigned sw[32], ps[2];
    __shared__ int sc[32];
    const unsigned FULL = 0xffffffffu;
    // a warp's scores in passes 2 and 3: wc of them from warp * wc, 32 a step
    const int wc = (((nv + 31) >> 5) + 31) & ~31, w0 = min(nv, warp * wc), w1 = min(nv, w0 + wc);
    unsigned L = 0;
    int woff = w0, nc = nv;
    // FNX_QSA_SEL=2 (CM): passes 2 and 3 over the chunks no less than L, as one array v = 0 .. Q - 1 (cs scores a chunk)
    __shared__ int qc[CM ? QSA_QC_CAP : 1];
    const bool virt = CM && nv > ALL && nv >= QSA_CM_MIN;
    const int cs = qsa_cs(nv);
    int Q = nv, ww0 = w0, ww1 = w1;
    if (nv > ALL) {
        unsigned m = 0;   // 1: the largest of the thread's scores (tid, tid + 1024, ...); none: 0, which bounds nothing wrongly
        int c0 = 0, c1 = 0;
        if (virt) {   // ... as k_qsa_cmax took it on the whole card (the same bits: a largest), put back to 0 for the next launch
            unsigned* mc = cm + (size_t) t * QSA_CMW + QSA_CM + tid;
            m = *mc;
            *mc = 0u;
            const int nch = (nv + cs - 1) / cs;
            c0 = tid * nch / QSA_SEL_THREADS, c1 = (tid + 1) * nch / QSA_SEL_THREADS;   // the thread's chunks for the list, in order
        } else {
            for (int j = tid; j < nv; j += QSA_SEL_THREADS) m = max(m, key[j]);
        }
        int rank = 0;   // the lanes with a larger maximum (ties: the lower lane first)
#pragma unroll
        for (int r = 1; r < 32; ++r) {
            const int o = (lane + r) & 31;
            const unsigned v = __shfl_sync(FULL, m, o);
            rank += v > m || (v == m && o < lane);
        }
        const unsigned hit = __ballot_sync(FULL, rank == 15);
        const unsigned wm = __shfl_sync(FULL, m, __ffs(hit) - 1);   // the warp's 16th largest
        if (lane == 0) sw[warp] = wm;
        __syncthreads();
        L = sw[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) L = min(L, __shfl_xor_sync(FULL, L, o));
        if (virt) {   // the chunks no less than L, in order
            int q = 0;
            for (int c = c0; c < c1; ++c) q += cm[(size_t) t * QSA_CMW + c] >= L;
            int nq;
            int o = selc_scan(q, sc, nq);
            if (qsa_stat_on_d && tid == 0) atomicAdd(&qsa_stat_d[3], (unsigned long long) nq);
            if (nq > QSA_QC_CAP) {
                if (qsa_stat_on_d && tid == 0) atomicAdd(&qsa_stat_d[0], 1ull), atomicAdd(&qsa_stat_d[1], 1ull);
                selc_all(key, row, n_cells, t, p, card, hist, ps, cj, cj + QSA_SEL_THREADS);
                return;
            }
            for (int c = c0; c < c1; ++c)
                if (cm[(size_t) t * QSA_CMW + c] >= L) qc[o++] = c;
            __syncthreads();
            Q = nq * cs;
            const int wq = (((Q + 31) >> 5) + 31) & ~31;
            ww0 = min(Q, warp * wq), ww1 = min(Q, ww0 + wq);
        }
        int cnt = 0;   // 2: the warp's candidates
        for (int j0 = ww0; j0 < ww1; j0 += 32) {
            const int v = j0 + lane;
            const int j = !virt ? v : v < ww1 ? qc[v / cs] * cs + v % cs : nv;
            const bool in = v < ww1 && j < nv;
            const unsigned k = in ? key[j] : 0u;
            cnt += __popc(__ballot_sync(FULL, in && k >= L));
        }
        if (lane == 0) sc[warp] = cnt;
        __syncthreads();
        const int w = sc[lane];
        int winc = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(FULL, winc, o);
            if (lane >= o) winc += u;
        }
        woff = __shfl_sync(FULL, winc - w, warp);
        nc = __shfl_sync(FULL, winc, 31);
        __syncthreads();   // sc is free again
        if (qsa_stat_on_d && tid == 0) atomicAdd(&qsa_stat_d[0], 1ull), atomicAdd(&qsa_stat_d[2], (unsigned long long) nc);
        if (nc > QSA_SELC_CAP) {
            if (qsa_stat_on_d && tid == 0) atomicAdd(&qsa_stat_d[1], 1ull);
            selc_all(key, row, n_cells, t, p, card, hist, ps, cj, cj + QSA_SEL_THREADS);
            return;
        }
    }
    for (int j0 = ww0; j0 < ww1; j0 += 32) {   // 3: the candidates in index order
        const int v = j0 + lane;
        const int j = !virt ? v : v < ww1 ? qc[v / cs] * cs + v % cs : nv;
        const bool in = v < ww1 && j < nv;
        const unsigned k = in ? key[j] : 0u;
        const bool c = in && k >= L;
        const unsigned mk = __ballot_sync(FULL, c);
        if (c) {
            const int i = woff + __popc(mk & ((1u << lane) - 1u));
            ck[i] = k;
            cj[i] = j;
        }
        woff += __popc(mk);
    }
    __syncthreads();
    // a thread's candidates: per of them from tid * per, in registers from here on
    const int per = (nc + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, i0 = min(nc, tid * per), n = min(nc, i0 + per) - i0;
    unsigned k[QSA_SELC_PER];
    int jj[QSA_SELC_PER];
#pragma unroll
    for (int s = 0; s < QSA_SELC_PER; ++s) {
        k[s] = s < n ? ck[i0 + s] : 0u;
        jj[s] = s < n ? cj[i0 + s] : 0;
    }
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // k_idx_select's radix steps: the want-th largest among the keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int s = 0; s < QSA_SELC_PER; ++s) {
            const bool in = s < n && (k[s] & mask) == prefix;
            const unsigned bin = (k[s] >> shift) & 255u;
            if (shift == 24) {   // the candidates share their high bits: a warp's keys of one bin counted with one atomic
                unsigned todo = __ballot_sync(FULL, in);
                while (todo) {
                    const int lead = __ffs(todo) - 1;
                    const unsigned b = __shfl_sync(FULL, bin, lead);
                    const unsigned same = __ballot_sync(FULL, in && bin == b);
                    if (lane == lead) atomicAdd(&hist[b], (unsigned) __popc(same));
                    todo &= ~same;
                }
            } else if (in) {
                atomicAdd(&hist[bin], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(FULL, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(FULL, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                ps[0] = prefix | ((unsigned) b << shift);
                ps[1] = want - acc;
            }
        }
        __syncthreads();
        prefix = ps[0];
        want = ps[1];
        mask |= 255u << shift;
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index)
    const unsigned thr = prefix;
    int n_eq = 0;
#pragma unroll
    for (int s = 0; s < QSA_SELC_PER; ++s) n_eq += s < n && k[s] == thr;
    int total;
    int eq_before = selc_scan(n_eq, sc, total);
    int own = 0;
    unsigned mine = 0;   // the thread's candidates taken and on this card
#pragma unroll
    for (int s = 0; s < QSA_SELC_PER; ++s)
        if (s < n) {
            bool take = k[s] > thr;
            if (k[s] == thr) take = eq_before++ < (int) want;
            if (take && sel_own(jj[s], card)) {
                mine |= 1u << s;
                ++own;
            }
        }
    int out = selc_scan(own, sc, total);   // owned selected blocks before this thread's; total: the card's selected-block count
#pragma unroll
    for (int s = 0; s < QSA_SELC_PER; ++s)
        if ((mine >> s) & 1u) {
#pragma unroll
            for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = sel_blk(jj[s], card) * QSA_POOL + m;
            ++out;
        }
    if (tid == 0) {
        int nn = total * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (sel_own(jt, card))
            for (int m = 0; m < n_tail; ++m) row[nn++] = sel_blk(jt, card) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = nn;
    }
}

// FNX_PF_SEL_SPLIT (a prompt group's rows halved between the two cards): a mailbox row is one header word (tag << 32 | the count, ~0u for a
// dense row) and then the other card's selected blocks, as its local block numbers, in index order
constexpr int QSA_MBW = 1 + QSA_TOP / 2;   // u64 words a mailbox row
// a row selected for every card (card < 0 above): this card's blocks into its cells (as the single-card selection writes them), the
// other card's into the other card's mailbox row, then its header
__global__ void __launch_bounds__(QSA_TOP) k_sel_split(const int* __restrict__ full, const int* __restrict__ nfull, const int* pos0p, int card,
                                                     int* __restrict__ cells, int* __restrict__ n_cells, unsigned long long* mb, unsigned tag) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = *pos0p + t, n_tail = (p + 1) % QSA_POOL, nf = nfull[t];
    unsigned long long* mrow = mb + (size_t) t * QSA_MBW;
    if (nf < 0) {   // dense (no selection): the same on both cards
        if (tid == 0) {
            n_cells[t] = -1;
            __threadfence_system();
            *(volatile unsigned long long*) mrow = ((unsigned long long) tag << 32) | 0xffffffffull;
        }
        return;
    }
    const int* in = full + (size_t) t * QSA_MAXSEL;
    int* out = cells + (size_t) t * QSA_MAXSEL;
    int* mblk = reinterpret_cast<int*>(mrow + 1);
    const int nb = (nf - n_tail) / QSA_POOL;
    const int j = tid < nb ? in[tid * QSA_POOL] / QSA_POOL : 0;
    const bool own = tid < nb && kv_card(j) == card, oth = tid < nb && !own;
    __shared__ int wo[QSA_TOP / 32], wt[QSA_TOP / 32];
    const unsigned FULL = 0xffffffffu, bo = __ballot_sync(FULL, own), bt = __ballot_sync(FULL, oth);
    if (lane == 0) wo[warp] = __popc(bo), wt[warp] = __popc(bt);
    __syncthreads();
    int po = __popc(bo & ((1u << lane) - 1u)), pt = __popc(bt & ((1u << lane) - 1u)), to = 0, tt = 0;
    for (int w = 0; w < QSA_TOP / 32; ++w) {
        if (w < warp) po += wo[w], pt += wt[w];
        to += wo[w];
        tt += wt[w];
    }
    if (own)
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) out[po * QSA_POOL + m] = kv_local_block(j) * QSA_POOL + m;
    if (oth) mblk[pt] = kv_local_block(j);
    __syncthreads();
    if (tid == 0) {
        int nn = to * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) out[nn++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = nn;
        __threadfence_system();   // after the barrier: the block's mailbox writes before the header
        *(volatile unsigned long long*) mrow = ((unsigned long long) tag << 32) | (unsigned) tt;
    }
}
// the rows the other card selected: wait for each row's header in this card's mailbox, then its blocks into this card's cells, and the
// tail's cells if the tail's block is this card's
__global__ void __launch_bounds__(256) k_sel_recv(const unsigned long long* mb, const int* pos0p, int card, int* __restrict__ cells,
                                                 int* __restrict__ n_cells, unsigned tag, unsigned* err) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int p = *pos0p + t, n_tail = (p + 1) % QSA_POOL;
    const unsigned long long* mrow = mb + (size_t) t * QSA_MBW;
    __shared__ int sn;
    if (tid == 0) {
        const long long t0 = clock64();
        unsigned long long w;
        for (;;) {
            w = *(const volatile unsigned long long*) mrow;
            if ((unsigned) (w >> 32) == tag) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
        }
        __threadfence_system();
        sn = (int) (unsigned) w;
    }
    __syncthreads();
    const int n = sn;
    if (n < 0) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const volatile int* mblk = reinterpret_cast<const volatile int*>(mrow + 1);
    int* out = cells + (size_t) t * QSA_MAXSEL;
    for (int i = tid; i < n; i += blockDim.x) {
        const int b = mblk[i];
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) out[i * QSA_POOL + m] = b * QSA_POOL + m;
    }
    if (tid == 0) {
        int nn = n * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (kv_card(jt) == card)
            for (int m = 0; m < n_tail; ++m) out[nn++] = kv_local_block(jt) * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        n_cells[t] = nn;
    }
}

}  // namespace

