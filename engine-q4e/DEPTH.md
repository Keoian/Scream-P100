# q4e windows at depth: where an attention layer's time goes, and the switches under test (6 Dec 2026)

A window of T tokens (writing, drafts) at position p pays, in each of the ten attention layers, for QSA's indexer over the
pooled keys of every earlier block of 4 positions (`nv = p / 4` blocks) and for the attention over the 2,048 selected positions.
Up to 2,051 positions the attention is dense and only the keys are made. Measured (m22b, 768k graphs, `Q4E_SKIP=attn`
differences): the ten layers together cost T1 0.64 → 1.99 ms and T2 0.74 → 2.40 ms from position 200 to 36k.

In order, on a card (`enqueue_wpart`, attention sublayer):

| Step | Kernel | Stream | Grows with depth |
|---|---|---|---|
| keys' projection, norm + RoPE, pooled keys | `bf32(idx_k)`, `k_idx_kp` | second | no |
| q's projection, norm + RoPE | `bf32(idx_q)`, `k_idx_prep` | second | no |
| scores of every visible block | `k_idx_score_w` (one read of the keys a window) | second | yes: 256 B a block and layer |
| selection of the 512 best blocks a token | `k_idx_sel` (before `SEL_DEEP` = 16,384 blocks), `k_sel_bound` + `k_sel_fin` (from there on) | second | yes |
| q k v projection, norms, K / V rows written | `bq8(wqkv)`, `k_w_attn_prep` | main | no |
| two tiers: slots for the window's blocks, selected blocks from host memory | `k_kv_claim` (third stream), `k_kv_fill`, `k_kv_copy` | main | only once the conversation no longer fits the cache (`idn` 0) |
| attention over the selected positions, combine | `k_w_attn3`, `k_w_attn3c` | main | no (2,048 positions) |

## Switches (each off by default; with all off the bits and the kernels are the base's)

All of them keep the bits: the same kernels' values, lists and sums in another order of launches or reads.

- `Q4E_SELR=1`: the one-block selection reads a token's scores once (`k_idx_selr`: thread i keeps the bits of a run of blocks, up
  to 16 or 32 a thread, the four radix passes count from registers, two scans make the lists) instead of once a pass and again
  for the lists (`k_idx_sel`). Tokens of up to `SELR_MAX` = 32,768 blocks before the deep line; past it `k_idx_sel` as before.
  The reader's one-block selection takes the same switch.
- `Q4E_SEL_DEEP=n`: the line (visible blocks) from which a window's token selects with `k_sel_*` (default 16,384; 2,048 at
  least). The lists are the same wherever the line is. For finding the cheaper side at each depth: e.g. 4096, 8192, 32768, 65536.
- `Q4E_IDX_GRID=n`: `k_idx_score_w` over a grid of n blocks instead of `MAXPOS / 256` (3,072 at 768k), each block taking tiles
  `blockIdx.x`, `+ n`, … up to the visible ones. At 768k all but the visible tiles' blocks only start and return; try 112, 224, 448.
- `Q4E_ON=idxpar`: in the long graphs the keys' half of the indexer (projection + `k_idx_kp`) on the third stream beside the q's
  half on the second, joined before the scores.
- `Q4E_ON=kvrows`: for a conversation past the K / V cache (`idn` 0). `k_kv_fill`, which runs before the attention and already
  walks the window's picks, also leaves every entry of the lists resolved: the card's row where the block has a slot (after the
  window's misses got theirs), else the position in host memory. `k_w_attn3` then reads a list's rows straight from that, the
  card's ones as in one tier, instead of looking each row up in the block table from every thread (64 threads a position and
  matrix: 131k lookups a token, each before its row's load can start). The clock's marks are made in the fill. Needs the fill first
  (`Q4E_KV_FIRST` as by default); one chat's windows only (several chats' windows and the reader as before).
- `Q4E_ON=scorep` (7 Dec): the block scores of a window of 1 to 8 tokens with `k_idx_score_p` instead of `k_idx_score_w`. The
  profile at 137k put `i:score` at 1.37 ms a T1 window, 137 µs a layer for 8.8 MB of pooled keys, about an eighth of the
  cards' bandwidth: each block staged half a tile, waited for it, scored it, and so had little in flight. `k_idx_score_p` runs a
  grid of the blocks that fit at once (`Q4E_SCOREP_GRID=n` to try others); each takes tiles `blockIdx.x`, `+ gridDim.x`, … and
  loads its next tile's 16 KB into registers while it scores the current one from shared memory (a whole tile a pass; rows and
  q heads padded against bank conflicts). The window size is the graph's, so a thread keeps exactly T dots. Every dot, score and
  group maximum is made as before: the same bits. `bench/mb_score.cu` times both kernels at 36k, 137k and 529k for T 1, 2, 4,
  8 on one card and checks every word they write.
- `Q4E_ON=selfast` (7 Dec): `k_sel_fin` marks the taken blocks in a bitmap of the visible blocks and writes the lists in the
  bitmap's order with one scan, instead of gathering them and putting them in order with `sort_block` (45 steps of the whole block,
  each ending in a barrier; the selection runs one block a token, on one SM, while the rest of the card waits for it). The same
  blocks ascending: the same lists. With it, try the deep paths for all windows at depth: `Q4E_SEL_DEEP=2048` (36k's tokens on
  `k_sel_*` too, instead of the one-block `k_idx_sel` / `k_idx_selr`) and `Q4E_SEL_BOUND=0` (`k_sel_hist` + `k_sel_cand` over 64
  blocks a token instead of the one-block `k_sel_bound`). `bench/mb_sel.cu` times every path at 36k, 137k and 529k for T 1, 2, 4,
  on random scores and on scores with many ties, and checks each against `k_idx_sel`'s lists.
- `Q4E_ON=msel,mscore` (7 Dec): the same two for several conversations' windows (`--batch`, slots). `msel`: each row selects with
  `k_idx_selq` (the `Q4E_SELR=2` kernel, the row's position from the layout) instead of `k_idx_sel`; a slot 0 row past `SELR_MAX`
  (131k positions) keeps `k_idx_sel` in a second launch. `mscore`: the scores with `k_idx_score_p<T, true>` (entry `blockIdx.y`
  over its slot's keys) instead of `k_idx_score_w<true>`, for windows of up to 8 rows. The same lists and scores (`Q4E_MULTI=4`
  over long prompts: the same files). Slot 0 at 36k beside a short slot: windows 3.6 to 4.7 % shorter.
- Tried and dropped (7 Dec): `Q4E_ON=ipri` (the indexer's stream at the highest priority, graphs by node priority: T1 -0.5 %, T4
  +1.3 %); a selection by a sample's bound and the candidates' ranks counted (the same lists, 10x slower: the count is O(n^2) on
  one SM); a bound from the threads' maxima (Strata's idea) before `k_sel_fin` (the same lists, 28.8 / 43.3 / 95.3 us at 36k / 137k
  / 529k against `selq` 22.8 / `bound` 35.4 / 49.1). The one-block selection is near its floor at about 20 us.

- 8 Dec, all exact (d14/ 32/32, 36k greedy files, `Q4E_MULTI=4` files the same), off by default:
  - `Q4E_ON=a3p`: `k_w_attn3p`, the next tile's K / V rows loaded while the current one is summed (`bench/mb_a3p.cu`: 1.10 to
    1.17x the kernel; windows at 36k -0.03 ms).
  - `Q4E_ON=rbf`: the router's rows read as BF16 when every F32 of them is one (this GGUF's are: low halves 0), 1 MB a layer
    instead of 2 (short windows -0.08 / -0.12 / -0.11 ms at T 1 / 2 / 4).
  - `Q4E_ON=ifirst`: I1's projection on the main stream before the fork (no gain: 36k T 2 -0.04, T 4 +0.06 ms).
  - `Q4E_ON=gq8w`: `k_gq8` in blocks of 16 warps for windows of 3 or more (x in shared memory left one block of 8 warps an SM at
    T 4; a row is still one warp's). Short windows T 3 / 4 / 5 -0.17 / -0.25 / -0.40 ms; with `rbf`, fresh writing with MTP 3
    (16 prompts x 128, the CLI) 160.2 / 160.3 -> 163.0 / 162.9 tok/s.
  - `Q4E_TREESTAT=1` (a measurement): each MTP draft's runner-up. Fresh, MTP 3: drafts right 81-86 % by depth, the runner-up right
    in 5-8 % of the positions; one more window row costs ~2.2-2.7 ms of a ~14 ms round of 2.3 tokens, so tree drafts do not pay here.
  - Timing only: `Q4E_SKIP=iscore`, `isel`, `a3`, `deep`, `fill` (the deep path's and the fill's launches cost 0.07 and 0.04 to
    0.08 ms a window at 36k, where they have no work); `Q4E_SCDUMP=file` dumps every row's block scores (a selection from the last
    window's bound was measured with it and dropped: 15 to 50 % of the rows at 36k, 7 to 47 % at 137k, would have fallen back).
  - nvprof in the graphs (36k, T 1, an attention layer): `k_w_attn3` 36 us, `k_idx_selq` 27, `k_bbf16` 15, `k_idx_score_p` 12,
    `k_w_attn3c` 11, `k_idx_kpq` 9; the main stream waits ~56 us a layer for the indexer's chain.

## Profile of the steps (`Q4E_PROF=2`)

`Q4E_PROF=1` runs the windows' parts in turn without graphs and prints ms a window by part; `=2` adds marks inside the attention
sublayer: `a:qkv`, `a:claim`, `a:prep`, `a:fill`, `a:attn`, `a:c`, then `w_attn` (the rest: out projection and joins). The
indexer's marks `i:kproj`, `i:kp`, `i:qproj`, `i:prep`, `i:score`, `i:sel` come only where it runs in line (`Q4E_OFF=idxside`);
beside the projections its time shows as the wait in `a:fill`. `Q4E_OFF=claimside` puts `k_kv_claim` in line for `a:claim`.
Events are only recorded on the stream (no sync a mark), so the sum stays close to a window without graphs.

Since 6 Dec the profile runs at any depth (the windows take QSA's path as the long graphs do; before, without graphs the context
was at most 32,768), and the bench drops the prompt's and the warm-up's windows from it:

```bash
# ms a window of 1, 2, 4 tokens at the prompt's end, by step. Q4E_MTP stays unset (the drafter's windows launch graphs); no
# reader in this mode: the prompt goes in by windows of 16 (well over 9 min for 137k). Q4E_CTX as in the release profile, so the
# K/V cache, the tiers and the scores' grid are the ones measured
Q4E_PROF=2 Q4E_OFF=idxside,claimside Q4E_CTX=786432 Q4E_BENCH=1,2,4 ./q4e --model MODEL.gguf --prompts PROMPTS
```

The line `q4e: K/V: …` at the start gives the cache's size in positions: a conversation past it leaves the identity (`idn` 0) and
its windows read K / V through the block table from then on.

Run it with and without each switch above; the tok/s that count are the graphs' (`ab`, the depth table).
