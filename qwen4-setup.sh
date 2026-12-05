#!/bin/bash
# qwen4-setup.sh DATA [--quant q4|q8] [--1m] [--dflash2] [--strata DIR] [--pictures] [--no-download] [--gpu 0,1]
# Sets up Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF) for this branch's engine on a box with two Tesla P100 16 GB:
#   1. the model's files into DATA/models/qwen4-35b-a3b/ (4-bit: the two UD-Q4_K_XL shards, 36 GB; 8-bit: the two Q8_0
#      shards, 60 GB; --pictures: mmproj-BF16.gguf, 0.9 GB), resumable; --no-download only checks they are there
#   2. the tokenizer folder DATA/prep-qwen4/tokenizer from the GGUF (Strata's tools/strata_tokenizer.py)
#   3. Strata v0.2.9's server taught Qwen4's effort words and template (engine-q35/serve_qwen4.py: behind the config's
#      "family": "qwen4", a Flash-Next config runs as before)
#   4. with --pictures: a vocabulary-only copy of the model for Strata's picture encoder (it does not know the name "qwen4")
#   5. the run config DATA/profile-qwen4-<quant>.json from profile/qwen4-35b-a3b-*.template.json; with --1m
#      DATA/profile-qwen4-<quant>-1m.json: --max-context 1048576, and on 4-bit prompt chunks of 1,024 rows with a 384 MiB reserve
#      (the K/V pool then reaches 1,058,304 positions; short reads are about a fifth slower, so it is a profile of its own)
#   6. with --dflash2 (not with --1m): the DFlash 2 drafter's GGUF (foobarbif/Qwen4-35B-A3B-DFlash2-GGUF, 0.43 GB) into
#      DATA/models/qwen4-35b-a3b/dflash2/, and the config gets FNX_DFLASH2=<it>; on 4-bit also FNX_ARENA_RESERVE_MIB=320 (the
#      drafter takes 336 MiB of each card; the K/V pool still reaches 768k), on 8-bit the experts in RAM make the room. Code is
#      written 13-17 % faster with it on both, see docs/QWEN4-35B-RUN.md
# Needs: the engine built (MODEL=q35 bash build.sh), and a Strata v0.2.9 checkout with its .venv (and build-vision/ for
# --pictures) at --strata, default DATA/strata-v0.2.9, as Megla's setup.sh makes it.
# Then: bash run.sh DATA --config DATA/profile-qwen4-<quant>.json [--host 0.0.0.0] [--port 8080]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "qwen4-setup.sh: $*"; }
die() { echo "qwen4-setup.sh: $*" >&2; exit 1; }
[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || die "usage: bash qwen4-setup.sh DATA [--quant q4|q8] [--1m] [--dflash2] [--strata DIR] [--pictures] [--no-download] [--gpu 0,1]"
DATA=$(mkdir -p "$1" && cd "$1" && pwd); shift
QUANT=q4 STRATA='' PICTURES=0 DOWNLOAD=1 GPU=0,1 ONE_M=0 DFLASH2=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quant) QUANT=${2:?--quant q4|q8}; shift 2 ;;
    --strata) STRATA=${2:?--strata DIR}; shift 2 ;;
    --gpu) GPU=${2:?--gpu A,B}; shift 2 ;;
    --pictures) PICTURES=1; shift ;;
    --1m) ONE_M=1; shift ;;
    --dflash2) DFLASH2=1; shift ;;
    --no-download) DOWNLOAD=0; shift ;;
    *) die "unknown option $1" ;;
  esac
done
case $QUANT in q4|q8) ;; *) die "--quant q4 (UD-Q4_K_XL) or q8 (Q8_0)" ;; esac
STRATA=${STRATA:-$DATA/strata-v0.2.9}
PY=$STRATA/.venv/bin/python
[ -x "$PY" ] && [ -f "$STRATA/serve/server.py" ] && [ -f "$STRATA/tools/strata_tokenizer.py" ] ||
  die "no Strata v0.2.9 checkout with its .venv at $STRATA (Megla's setup.sh makes one at DATA/strata-v0.2.9; --strata DIR names another)"
EXE=$HERE/build-q35/split/strata-split-2
[ -x "$EXE" ] || die "no $EXE: build the engine first (MODEL=q35 bash build.sh)"
GG=${GG:-$HERE/third_party/llama.cpp}
[ -d "$GG/gguf-py" ] || die "no $GG/gguf-py (build.sh fetches the pinned llama.cpp there)"
M=$DATA/models/qwen4-35b-a3b
URL=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
if [ "$QUANT" = q4 ]; then
  FILES=(UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf)
  TEMPLATE=$HERE/profile/qwen4-35b-a3b-ud-q4_k_xl.template.json
else
  FILES=(Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf)
  TEMPLATE=$HERE/profile/qwen4-35b-a3b-q8_0.template.json
fi
[ "$PICTURES" = 1 ] && FILES+=(mmproj-BF16.gguf)
for f in "${FILES[@]}"; do
  mkdir -p "$M/$(dirname "$f")"
  if [ "$DOWNLOAD" = 1 ]; then
    say "$f (resumes; nothing is fetched when it is whole)"
    curl -fSL -C - --retry 8 --retry-delay 5 "$URL/$f" -o "$M/$f" || [ $? = 33 ] || die "download of $f failed"
  fi
  [ -s "$M/$f" ] || die "missing $M/$f"
done
SHARD1=$M/${FILES[0]}
D2=''
if [ "$DFLASH2" = 1 ]; then
  [ "$ONE_M" = 0 ] || die "--dflash2: not with --1m (not measured there)"
  D2=$M/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf
  mkdir -p "$M/dflash2"
  if [ "$DOWNLOAD" = 1 ]; then
    say "the DFlash 2 drafter (resumes; nothing is fetched when it is whole)"
    curl -fSL -C - --retry 8 --retry-delay 5 https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q8_0.gguf -o "$D2" ||
      [ $? = 33 ] || die "download of the drafter failed"
  fi
  [ -s "$D2" ] || die "missing $D2"
fi
PREP=$DATA/prep-qwen4
if [ ! -f "$PREP/tokenizer/vocab.json" ]; then
  say "the tokenizer folder $PREP/tokenizer"
  mkdir -p "$PREP"
  (cd "$STRATA" && STRATA_GGUF_PY="$GG/gguf-py" .venv/bin/python tools/strata_tokenizer.py --gguf "$SHARD1" --out "$PREP")
fi
"$PY" "$HERE/engine-q35/serve_qwen4.py" "$STRATA"
VIS=''
if [ "$PICTURES" = 1 ]; then
  VEXE=$STRATA/build-vision/bin/strata-vision
  [ -x "$VEXE" ] || die "--pictures: no $VEXE (Strata's picture encoder; Megla's setup.sh builds it)"
  [ -f "$PREP/qwen4-vocab-qwen35pre.gguf" ] || (cd "$HERE" && "$PY" engine-q35/qwen4_vocab_gguf.py "$SHARD1" "$PREP/qwen4-vocab-qwen35pre.gguf" "$GG/gguf-py")
  VIS=$VEXE
fi
mkdir -p "$DATA/logs"
OUT=$DATA/profile-qwen4-$QUANT.json
[ "$ONE_M" = 1 ] && OUT=$DATA/profile-qwen4-$QUANT-1m.json
"$PY" - "$TEMPLATE" "$OUT" "$HERE" "$M" "$PREP" "$EXE" "$DATA/logs" "$GPU" "$VIS" "$ONE_M" "$QUANT" "$D2" <<'PYEOF'
import json, sys
tpl, out, rel, models, prep, exe, logs, gpu, vis, one_m, quant, d2 = sys.argv[1:13]
s = open(tpl).read()
for k, v in (("{{RELEASE}}", rel), ("{{MODELS}}", models), ("{{PREP}}", prep), ("{{EXE}}", exe), ("{{LOGS}}", logs)):
    s = s.replace(k, v)
c = json.loads(s)
c["gpu"] = gpu
if one_m == "1":
    a = c["args"]
    a[a.index("--max-context") + 1] = "1048576"
    if quant == "q4":
        c["env"].update({"FNX_PF_ROWS": "1024", "FNX_ARENA_RESERVE_MIB": "384"})
if d2:
    c["env"]["FNX_DFLASH2"] = d2
    if quant == "q4":
        c["env"]["FNX_ARENA_RESERVE_MIB"] = "320"
if vis:
    c["vision"] = {"exe": vis, "mmproj": models + "/mmproj-BF16.gguf", "model": prep + "/qwen4-vocab-qwen35pre.gguf", "gpu": False,
                   "max_tokens": 1024, "cuda_device": 0}
    c["args"].append("--vision")
import os
for p in [c["exe"], c["tokenizer"], c["env"]["FNX_EXPERT_PROFILE"]] + [a for a in c["args"] if a.startswith("/")]:
    if not os.path.exists(p):
        sys.exit(f"qwen4-setup.sh: the config names {p}, which is not there")
json.dump(c, open(out, "w"), indent=1)
PYEOF
say "wrote $OUT"
say "start it with: bash $HERE/run.sh $DATA --config $OUT --strata $STRATA"
