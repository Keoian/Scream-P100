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

## Measured

One box: 2 x P100 at 150 W (one on PCIe x8), 2 x Xeon E5-2696 v3, driver 580.196. Megla's bench.py through the patched
Strata v0.2.9 server, three rounds with a fresh load each (means; the profiles as `qwen4-setup.sh` writes them, engine
of this commit; the 8-bit row and the 4-bit read with the cards' clocks pinned, which reads about 2 % faster), tok/s:

| | fresh | edit py / md | a 38,844-token read | writing after it | a picture's first answer, then writing |
|---|---:|---:|---:|---:|---|
| **4-bit**, this branch | **119.0** | **226 / 240** | **1,831** | **118.0** | 0.72 s, 111 |
| upstream's build and profile on this box (one run) | 120.3 | 223 / 240 | 1,685 | 114.9 | no pictures |
| **8-bit**, this branch | **112.1** | **213 / 231** | **1,750** | **102.2** | 2.62 s, 60 |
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

## Tried here without a gain (4 Dec, one run each unless said)

- The draft planner's starting costs at this model's own (11.6 / 2.3 / 0.85 ms), a lower floor on a draft's probability
  (0.5, 0.35, none), `--spec 6`, the fitted stop tables, the English draft vocabulary: all within a run's scatter.
- Prompt chunks of 5,120 and 6,144 rows: the read stays at 1,781-1,785 tok/s and the K/V pool has less.
- A DFlash 2 drafter in place of the MTP layer (RadixArk/Qwen4-35B-A3B-Dflash2, foobarbif's GGUF), measured in llama.cpp
  72a780e on the same cards and file: 2.21 / 2.29 tokens a round with 4 / 7 drafts against the MTP layer's 2.34 with 3 on
  bench.py's prompts; more on Python (3.12 against 2.71), less on documents and in Slovenian. Not ported.
- The cards' application clocks pinned (`nvidia-smi -ac 715,1328`): reads +1.8 % in three interleaved rounds (1,833
  against 1,801 tok/s), writing the same. A setting of the box, not of this repository.
