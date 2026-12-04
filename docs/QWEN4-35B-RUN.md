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
  files read through the page cache (`FNX_KEEP_PAGE_CACHE=1`).

## Set up

Needs two Tesla P100 16 GB, CUDA 12.x with a gcc it accepts, and a Strata v0.2.9 checkout with its `.venv` (Megla's
`setup.sh DATA ...` makes one at `DATA/strata-v0.2.9`; `--strata DIR` names another). RAM: the 4-bit config holds about
40 GiB, the 8-bit one about 60 GiB.

```bash
MODEL=q35 bash build.sh                          # build-q35/split/strata-split-2 (HOSTCXX=g++-14 CUDA=/usr/local/cuda-12.8 where needed)
bash qwen4-setup.sh DATA --quant q4 --pictures   # 37 GB of files, the tokenizer folder, the server's patch, DATA/profile-qwen4-q4.json
bash run.sh DATA --config DATA/profile-qwen4-q4.json            # http://127.0.0.1:8080/v1 ; --host 0.0.0.0 for the LAN
```

`--quant q8` takes the Q8_0 file instead (60 GB, `DATA/profile-qwen4-q8.json`). `--no-download` only checks the files
(`DATA/models/qwen4-35b-a3b/UD-Q4_K_XL/`, `Q8_0/`, `mmproj-BF16.gguf`). `qwen4-setup.sh` applies `engine-q35/serve_qwen4.py`
to that Strata checkout (Qwen4's effort words behind the config's `"family": "qwen4"`; a Flash-Next config on the same
checkout runs as before). The draft layer is the file's own block 40 (`--mtp nextn`): there is nothing to prepare.
Upstream's `setup.sh DATA --model qwen4_35b` still works here (4-bit, no pictures, its own profile).

## The two configs

- `profile/qwen4-35b-a3b-ud-q4_k_xl.template.json` (4-bit): upstream's 768k profile. Every expert on the cards at the
  start; the K/V pool has 164,928 positions of its own and borrows the coldest expert slots as a chat grows, up to 828,096.
- `profile/qwen4-35b-a3b-q8_0.template.json` (8-bit): the arena with 7 GiB of the experts in RAM by
  `engine/data/expert-routes-qwen4-35b.bin` (their use counted on our prompts), misses on the CPU (`FNX_CPU_EXPERTS=1`, AVX2;
  on a box with slow CPUs delete the line: they are then copied to the cards when picked), the prompt path borrowing expert
  slots while it reads, 262,144 positions.

## Measured

One box: 2 x P100 at 150 W (one on PCIe x8), 2 x Xeon E5-2696 v3, driver 580.196. Megla's bench.py through the patched
Strata v0.2.9 server, three rounds with a fresh load each (means), tok/s:

| | fresh | edit py / md | a 38,844-token read | writing after it | a picture's first answer, then writing |
|---|---:|---:|---:|---:|---|
| **4-bit**, this branch | **118.2** | **223 / 237** | **1,786** | **116.7** | 0.70 s, 111 |
| upstream's build and profile on this box (one run) | 120.3 | 223 / 240 | 1,685 | 114.9 | no pictures |
| **8-bit**, this branch | **106.7** | **211 / 228** | **1,709** | **99.0** | 2.64 s, 58 |
| stock llama.cpp 72a780e, 4-bit (one run) | 43.4 | 44 / 44 | 504 | 38.0 | |

A cold 200,065-token read on 4-bit: 1,678 tok/s, then 104.9 tok/s written (one run). Both configs pass a functional check
through the server (an answer without thinking, a tool call, the answer after its result, a second turn of a chat, a
"medium" effort request).

Against llama.cpp on the CPU over 4,995 positions (the same GGUF): top-1 91.75 %, KL 0.065, perplexity 6.342 (llama.cpp
6.311); with upstream's conversions 92.43 %, 0.053, 6.332. The difference is inside what the order of a sum does to this
measure here: our earlier port moved from 0.055 to 0.065 between two and four lanes a gate/up row, the same values in
another order.
