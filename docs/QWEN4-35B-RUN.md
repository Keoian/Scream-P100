# Qwen4-35B-A3B on two Tesla P100: this branch (`qwen4-35b-on-megla`)

Megla's Qwen4 port (upstream `main` 2048431e, `MODEL=q35`, [QWEN4-35B.md](QWEN4-35B.md)) with what our own port of the model
had and upstream does not:

- **the file's own tensors**: the output head (Q6_K), the token embedding (IQ4_NL) and the n-gram projections (BF16) are read
  as the file has them (upstream converts them to Q8_0 at load; `FNX_Q35_CONVERT=1` does that here too). The head's values go
  to the Q8_0 kernels as int8 values with an f32 scale per 16 columns: the same numbers;
- **Q5_K prompt rows on the 64-row tiles** (`FNX_Q5K_V64`, default 2): a 38,844-token read 1,685 → 1,786 tok/s here;
- **pictures**: Strata's encoder on the CPU with Unsloth's `mmproj-BF16.gguf` and a vocabulary-only copy of the model (the
  encoder does not know the tokenizer name `qwen4`; `engine-q35/qwen4_vocab_gguf.py`);
- **the 8-bit file** (Q8_0): 7 GiB of its least-used experts in RAM, computed on the CPU when picked (`gu_chunk_q8`), its
  files read through the page cache (`FNX_KEEP_PAGE_CACHE=1`);
- **the CPU path for the 4-bit file** (`FNX_CPU_EXPERTS=1`): `cpu_experts.cpp` reads the Q6_K half blocks (`T_Q6_KH`) the
  cards hold (`ref_q6_kh`, `simd_q6_kh`: the Q6_K decoder's values, bit for bit), so an expert whose slot a long chat's K/V
  has taken is computed on the CPU instead of copied back;
- **1M context** on both quants (`qwen4-setup.sh --1m`, below);
- **`FNX_CPU_TAKE1=1`**: the CPU hand-off's wait and scatter in one launch (`k_cpu_take`). With any expert in RAM every
  layer of a window runs the hand-off, 33 us a layer even when its list is empty (1.3 ms of a 16.5 ms round on the 8-bit
  file); this takes 0.15 ms of it, about 1 % a round, and changes no value (the yardstick on the CPU path is byte-identical
  with and without it). Both templates set it;
- **`FNX_CPU_POST_RR=1`**: the router's last block posts the CPU's list, the picks and the window's rows into the mailbox
  itself (it has the rows in f16 with `FNX_FOLD` 2): no `k_cpu_post` on the third stream and no fork and join of it, which
  cost a layer about as much again as the post (the events 0.4 ms a round on the 8-bit file, the post 0.2). The yardstick on
  the CPU path is byte-identical with and without it. And **`FNX_PREFETCH_MIN_T=3`** on the 8-bit profile: the prefetch's
  plan kernel ran every layer of a 2-row window (0.4 ms a round), where it buys nothing. Together, three interleaved rounds
  on the 8-bit file: a fresh round 16.6 against 17.8 ms, fresh 112.1 against 107.2 tok/s, edits 213 / 231 against 212 / 228,
  the read 1,750 either way. Both templates set both: on the 4-bit file they act once a long chat has taken expert slots (a
  938,595-token chat written at 74.5 tok/s against 69.3, one run);
- **the bf16 n-gram projections on `k_gemv_bf16_sm`** (the 4-bit file keeps them in bf16): the window's rows are staged in
  shared memory once a block of 8 output rows instead of read from L2 again by every row's warp, the columns in 1, 2 or 4
  parts so that a window of any size is one launch. The same sums in the same order (the yardstick's file is byte-identical);
  0.14 -> 0.12 ms a round at 2 rows, 0.74 -> 0.39 at 16 (`FNX_PLE_BF16_SM=0`: the kernel before).

## Set up

Needs two Tesla P100 16 GB, CUDA 12.x with a gcc it accepts, and a Strata v0.2.9 checkout with its `.venv` (Megla's
`setup.sh DATA ...` makes one at `DATA/strata-v0.2.9`; `--strata DIR` names another). RAM: the 4-bit config holds about
40 GiB, the 8-bit one about 60 GiB.

```bash
MODEL=q35 bash build.sh                          # build-q35/split/strata-split-2 (HOSTCXX=g++-14 CUDA=/usr/local/cuda-12.8 where needed)
bash qwen4-setup.sh DATA --quant q4 --pictures   # 37 GB of files, the tokenizer folder, the server's patch, DATA/profile-qwen4-q4.json
bash run.sh DATA --config DATA/profile-qwen4-q4.json            # http://127.0.0.1:8080/v1 ; --host 0.0.0.0 for the LAN
```

`--quant q8` takes the Q8_0 file instead (60 GB, `DATA/profile-qwen4-q8.json`). `--1m` writes
`DATA/profile-qwen4-<quant>-1m.json` beside it (a context of 1,048,576). `--no-download` only checks the files
(`DATA/models/qwen4-35b-a3b/UD-Q4_K_XL/`, `Q8_0/`, `mmproj-BF16.gguf`). `qwen4-setup.sh` applies `engine-q35/serve_qwen4.py`
to that Strata checkout (Qwen4's effort words behind the config's `"family": "qwen4"`; a Flash-Next config on the same
checkout runs as before). The draft layer is the file's own block 40 (`--mtp nextn`): there is nothing to prepare.
Upstream's `setup.sh DATA --model qwen4_35b` still works here (4-bit, no pictures, its own profile).

## The two configs

- `profile/qwen4-35b-a3b-ud-q4_k_xl.template.json` (4-bit): upstream's 768k profile with `FNX_CPU_EXPERTS=1`. Every expert
  on the cards at the start; the K/V pool has 164,928 positions of its own and borrows the coldest expert slots as a chat
  grows, up to 828,096; the experts it pushes out are computed on the CPU (AVX2; on a box with slow CPUs delete the line:
  they are then copied to the cards when picked).
- `--1m` on 4-bit: prompt chunks of 1,024 rows (`FNX_PF_ROWS`) and a 384 MiB reserve (`FNX_ARENA_RESERVE_MIB`) leave the
  K/V pool 395,136 positions of its own and a reach of 1,058,304 (only the pool of layers 24-39 lends, 4.4 GiB a card).
  Short reads are a fifth slower with the smaller chunks (1,440 against 1,786 tok/s), so it is a profile of its own.
- `--1m` on 8-bit: the same profile with `--max-context 1048576` (its experts are one pool; the reach is 1,324,224).
- `profile/qwen4-35b-a3b-q8_0.template.json` (8-bit): the arena with 7 GiB of the experts in RAM by
  `engine/data/expert-routes-qwen4-35b.bin` (their use counted on our prompts), misses on the CPU (`FNX_CPU_EXPERTS=1`, AVX2;
  on a box with slow CPUs delete the line: they are then copied to the cards when picked), the prompt path borrowing expert
  slots while it reads, 262,144 positions.
  `FNX_CPU_TAKE1=3` there: the CPU's rows are taken in the launch of the card's own down rows (extra rows of blocks in its
  grid) instead of a launch after it. The same values (the yardstick with experts on the CPU path is byte-identical); three
  interleaved rounds with the drafter: fresh 115.7 against 113.6 tok/s, edits 214 / 231 against 214 / 230, the six questions
  126.4 against 126.8 (level), a window of one or two rows 0.2 ms shorter. Not set on 4-bit, where the path only runs deep
  in a chat (not measured there).

## Measured

One box: 2 x P100 at 150 W (one on PCIe x8), 2 x Xeon E5-2696 v3, driver 580.196, the cards' clocks pinned. Megla's bench.py
through the patched Strata v0.2.9 server, three rounds with a fresh load each (means; the profiles as `qwen4-setup.sh`
writes them; the 4-bit rows with this commit's engine, six and three rounds, the 8-bit row with 41b463c1's), tok/s:

| | fresh | edit py / md | a 38,844-token read | writing after it | a picture's first answer, then writing |
|---|---:|---:|---:|---:|---|
| **4-bit**, this branch | **120.4** | **226 / 240** | **1,815** | **119.2** | 0.72 s, 111 |
| **4-bit with `--dflash2`** | **123.1** | 225 / 240 | 1,808 | 115.7 | 0.72 s, 111 |
| upstream's build and profile on this box (one run) | 120.3 | 223 / 240 | 1,685 | 114.9 | no pictures |
| **8-bit**, this branch | **112.1** | **213 / 231** | **1,750** | **102.2** | 2.62 s, 60 |
| **8-bit with `--dflash2`** (beside 111.5, 212 / 230, 1,746, 105.7 in the same rounds) | **114.3** | 213 / 230 | 1,728 | 100.8 | |
| stock llama.cpp 72a780e, 4-bit (one run) | 43.4 | 44 / 44 | 504 | 38.0 | |

A cold 200,065-token read on 4-bit: 1,678 tok/s, then 104.9 tok/s written (one run).

A cold read of 938,595 tokens with the `--1m` profiles, then 300 tokens, then a second turn (one run each):

| | read | writing at that depth | the second turn |
|---|---:|---:|---|
| 4-bit, 1M profile | 919 tok/s | 74.5 tok/s (69.3 before `FNX_CPU_POST_RR`, 60.8 without the CPU path) | 28 tokens read, 938,894 reused, 69.3 tok/s |
| 8-bit, 1M profile | 1,284 tok/s | 69.8 tok/s | 28 read, 938,894 reused, 59.2 tok/s |
 Both configs pass a functional check in every round
through the server (an answer without thinking, a tool call, the answer after its result, a second turn of a chat, a
"medium" effort request).

Against llama.cpp on the CPU over 4,995 positions (the same GGUF): top-1 91.75 %, KL 0.065, perplexity 6.342 (llama.cpp
6.311); with upstream's conversions 92.43 %, 0.053, 6.332. The difference is inside what the order of a sum does to this
measure here: our earlier port moved from 0.055 to 0.065 between two and four lanes a gate/up row, the same values in
another order.

**Every expert pool lends to a long conversation, and what is lent changes no value** (6 Dec; the 4-bit template sets
`FNX_ARENA_ALL=1`, `FNX_ROWS_P2_G1=1` and `FNX_CPU_EXPERTS=0`). UD-Q4_K_XL's experts sit in three pools by size (layers
0-15, 16-23, 24-39) and a long conversation's K/V pages borrowed the slots of the largest only. `FNX_ARENA_ALL=1` puts all
three in the arena and lends the coldest slot a byte of any pool next (with `--vram-elastic` the picture reader's pages are
given back a run a pool). `FNX_ROWS_P2_G1=1` runs the experts copied in for a window (phase 2) on the lanes of phases 0 and 1,
so a copied-in expert gives a resident one's bits; `FNX_CPU_EXACT` (now for Qwen4's Q5_K and Q6_K half-block down rows, and
gate|up lanes as `FNX_ROWS_G1` gives them: the second machine's commit) does the same for the CPU path. With either, the
yardstick is byte-identical with 1,500 or 3,000 borrowed pages held, the six test answers are the same with the reader's
memory or 3,000 pages held, and a 690,970-token chat gets the same answer with one pool lending or all three. Copying the
lent experts in beats computing them on the CPU exactly here, so the profile turns the CPU path off. Writing with borrowed
pages held, three interleaved rounds, tok/s:

| held (a chat about) | one pool, the CPU path (before) | every pool, copies, phase 2's lanes |
|---|---:|---:|
| nothing | 170.1 | 169.1 |
| the reader's 1,623 MiB | 151.8 | 152.0 |
| 1,300 pages (400k tokens) | 153.0 | 154.2 |
| 2,600 (650k) | 135.1 | **139.7** |
| 3,200 (760k) | 120.9 | **131.3** |

**1M with the 4,096-row chunks:** the K/V pool's reach is 1,621,440 positions (1,048,576 needed 1,024-row chunks before,
a short read 19 % slower): a 938,595-token chat was read at 1,094.5 tok/s (907 before) with the exact CPU path (one run). The
LAN service runs `--max-context 1048576` since 6 Dec 10:5x UTC.

**Two exact switches of 6 Dec night, in the 4-bit template** (`FNX_QSA_SEL=2`, `FNX_RING_X1=1`; served since 23:46 UTC).
`FNX_QSA_SEL=2`: QSA's block selection reads a deep row's scores once on every SM first (k_qsa_cmax: k_idx_select_c's own first
pass, the same bound, plus chunk maxima), and the row's block then gathers its candidates only from the chunks that can hold one;
rows under 98,304 blocks (393k positions) run the old passes in the same launch. The same cells (a self-test on made-up rows at
start with `FNX_QSA_SELTEST=1`). Decode windows at 917k on natural text 2-4 % faster; a real 938,595-token chat written at 80.1
against 78.0 tok/s, the same text. `FNX_RING_X1=1` (the second machine's session): two cards' window sums in one host round trip
instead of two, with the ring's own operands in the same order (the ring's bits). Three rounds here: the six questions 166.2
against 164.0, fresh 146.6 / 145.4, edits 267.8 / 287.9 against 263.9 / 280.5; the same answers.

**Megla's kernels of 5 Dec** (main 675afa93, merged here: a faster hc kernel, and the FNX_ROWS_W expert row kernels for the
4-bit file's rows; the 4-bit template sets `FNX_ROWS_W=1`). On this build with the drafter, three interleaved rounds against
the build before: the six questions 164.7 against 138.8 tok/s, fresh 145.4 against 123.7, the edits 264.5 / 280.9 against
223.4 / 238.6, the answer after the 38k read 131.7 against 115.7, the read level; the yardstick byte for byte the same.
The tables above are from before them. `FNX_ROWS_W`'s down kernels step aside for a launch that carries the CPU's rows
(`FNX_CPU_TAKE1=3`).

**The 4-bit profile converts three tables at load** (`FNX_Q35_CONVERT=1`, in its template since 5 Dec): the output head
(Q6_K), the token embedding (IQ4_NL) and the n-gram projections (BF16) go to Q8_0, as Megla's main does, instead of being
used as the file stores them (the engine's default here, and what the tables above were measured with). On this build with
the drafter, three interleaved rounds: fresh 123.9 against 122.8 tok/s, the six questions 138.2 against 137.5, the answer
after the 38k read 116.1 against 114.6, the edits 222.7 / 238.5 against 225.0 / 239.5, the read level. The yardstick with it
is Megla's main's file byte for byte, and against llama.cpp neither way is the closer one by more than the yardstick moves
on its own. The K/V pool reaches 812,544 positions instead of 802,176. The 8-bit profile is as before (not measured).

## The DFlash 2 drafter (`--dflash2`)

`qwen4-setup.sh DATA --dflash2` fetches foobarbif's GGUF of RadixArk/Qwen4-35B-A3B-Dflash2 (0.43 GB) and sets
`FNX_DFLASH2=<it>` (`engine/src/dflash2.hpp`, `dflash2.cu`). The drafter writes up to 7 drafts in one block pass from the
model's own layer inputs; the model checks every draft as it checks an MTP draft, so **the answers do not change** (the six
test answers are the same text, byte for byte, with it and without, in every run here).

Six questions through the server, greedy, three rounds (zzzprojectpage's set: two code answers, a story, a code answer
with thinking, summaries of a 9k- and a 16k-token document), tok/s:

| | Python | Rust | prose | thinking, Python | 9k document | 16k document | average |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4-bit, the MTP layer alone | 136.8 | 128.6 | 111.6 | 131.2 | 122.5 | 128.6 | 126.5 |
| **4-bit with `--dflash2`** | **159.0** | **148.1** | 110.9 | **155.6** | 123.2 | 130.8 | **137.9** |
| 8-bit, the MTP layer alone | 124.6 | 119.2 | 100.6 | 118.9 | 112.5 | 120.0 | 116.0 |
| **8-bit with `--dflash2`** | **144.0** | **143.7** | 101.7 | **135.4** | 113.3 | 117.1 | **125.9** |

Code is written 14 to 21 % faster on both; prose, the edits and the reads stay where they were (the table above: fresh +2 %,
reads -1 %, a short answer after a 38k read -3 to -5 %: there an answer's first blocks are tried and keep too little). A
3,600-token answer and a second turn on it on 4-bit: 147.8 and 145.0 tok/s against 132.1 and 127.4 (one run each, the same
two texts).

- **It costs** 336 MiB of each card (the drafter whole on both: 282 MiB of Q8_0 matrices, rings of 2,560 positions,
  buffers). The setup script lowers the arena's reserve to 320 MiB, so the K/V pool still reaches 802,176 positions; its own
  pages before it borrows expert slots fall from 858 to 724 (139,008 positions). Not set up for `--1m` (not measured).
- **8-bit** makes the room from its experts in RAM (2,492 of 10,240 instead of 2,268); its windows are no slower for it.
  A single pair of short 8-bit answers says little (8-bit's greedy answers differ from run to run): judge it by rounds.
- **The feature matters.** The drafter reads the model at layers 20, 24, 28, 32, 36. llama.cpp (qwen4exp.cpp,
  `hc_stream_mean`) gives it the mean of the four residual streams there; with that its first draft stood 63 % of the time
  here and 7 drafts gave 2.8 tokens a round. With each layer's mixed input (what the hyper-connection read hands the layer's
  mixer) it is 71 % and 3.65, on the Python question 4.83 against 3.07. `FNX_DFLASH2_TAP=0` is the mean, for the record.
  Exactly: the token mixer's (attention-side) mixed input, not the FFN-side one: the output of the layer's first
  hyper-connection read (each stream's RMS norm, the gates, the streams' mean), with no norm after it; layers counted
  from 0 (the drafter's own config says 19, 23, 27, 31, 35, "the output of"; the GGUF adds one). SGLang, where the drafter
  was trained and is served, captures the same rows (sgl-project/sglang#55182, `_prepare_attn_stage`), and llama.cpp's
  open ggml-org/llama.cpp#33695 changes its capture to them (`attn_mix.cur`).
- **When a block runs** (`engine/src/session.cpp`; every round still starts with the MTP layer's first draft, 0.9 ms):
  - the MTP layer's share for its first draft is at least 0.95 (`FNX_DFLASH2_P1`): only where the next tokens can be told
    do a block's drafts pay for its 3.75 ms and their rows (a window is about 7 ms + 3.2 ms a row here);
  - the answer's recent blocks kept at least 2 drafts on average (`FNX_DFLASH2_KEEP`; the first two blocks are free, every
    8th such round tries one again): prose goes back to the chain;
  - less than half of the answer's recent tokens came from lookup runs (`FNX_DFLASH2_COPY`): an edit's copy is the lookup's.
  The block's first draft is the surer of its own and the MTP layer's; a further draft is kept while its share among its 16
  candidates is at least 0.6 and the product of the shares at least 0.55.
- **How the rules were chosen.** `FNX_DFLASH2_LOG=<file>` writes, for every position of an answer, the MTP chain and the
  block's drafts with their shares (none used: slow). `engine-q35/d2_policy.py` replays drafting rules over such a log with
  the measured cost of a window, a block and an MTP call (`D2_COST` for another profile's); with the engine's own chain
  planner modelled it gives the chain's measured speeds within 1 % on the four short questions and the edits, and it
  predicted the block's on both quants before they were measured (8-bit: 142.7 / 141.5 / 99.0 / 139.6 said, 141.7 / 141.5 /
  99.1 / 139.5 measured). 8-bit's own log gives the same settings.
- **Checks.** `FNX_DFLASH2_DUMP=<dir>` dumps a block's inputs and every stage; `engine-q35/d2_ref.py` computes the block in
  numpy after llama.cpp's graphs: all 80 stages agree, the block's hidden rows to 1e-4 of the largest value.
  `FNX_DFLASH2_STATS=1` prints each answer's rounds by source (chain, block, lookup); `FNX_DFLASH2_PROF=1` a block's stages.
- A block is 3.0 ms as one graph. Its products run on the engine's own Q8_0 kernels with the input rows as q8_1
  (`FNX_DFLASH2_Q8=0`: the drafter's float kernel, 3.7 ms; as many drafts stand either way). Run stage by stage (3.3 ms)
  gate | up take 0.7 ms, down 0.6, the attention 0.5, the head over the draft vocabulary 0.4.
- Half precision would not be faster: cuBLAS over f16 weights at 8 rows takes 0.153 ms for a layer's gate | up and 0.125 for
  its down on a P100 (the Q8_0 kernel with its quantization: 0.144 and 0.116), the same for the small products, with twice
  the memory. A drafter on one card would give 8-bit back 224 expert slots on that card, which cost it nothing that shows.

## Tried here without a gain (4 Dec, one run each unless said)

- The draft planner's starting costs at this model's own (11.6 / 2.3 / 0.85 ms), a lower floor on a draft's probability
  (0.5, 0.35, none), `--spec 6`, the fitted stop tables, the English draft vocabulary: all within a run's scatter.
- Prompt chunks of 5,120 and 6,144 rows: the read stays at 1,781-1,785 tok/s and the K/V pool has less.
- The DFlash 2 block started early, beside the draft layer's call, after a block round whose drafts stood: a fifth of such
  blocks go unused, and they cost the next window what the others save.
- A choice between the chain and the block by each one's measured tokens per ms: two noisy rates; a few early blocks on a
  short context turn it to the chain for the rest of an answer (a Rust question 129 tok/s against 145 by the rule in use).
- The cards' application clocks pinned (`nvidia-smi -ac 715,1328`): reads +1.8 % in three interleaved rounds (1,833
  against 1,801 tok/s), writing the same. A setting of the box, not of this repository.
