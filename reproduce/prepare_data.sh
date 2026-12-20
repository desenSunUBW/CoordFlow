#!/bin/bash
# Build every dataset file the reproduction scripts read, under $OUT/datasets (and $FIXED_DIR), and check each
# against the checksum of the file the paper's runs used (reproduce/datasets.sha256).
#
#   bash reproduce/prepare_data.sh              # build what is missing, then verify
#   DOWNLOAD=1 bash reproduce/prepare_data.sh   # first fetch LongBench, LooGLE and ShareGPT from the Hub
#
# Needs VLLM_BIN (the tokenizers come from that environment's transformers) and HF_HOME with the model
# tokenizers. Only CPU work; about 15 minutes. Existing files are kept, so a rerun only verifies.
#   LB_ROOT   THUDM/LongBench snapshot root   (default: $HF_HOME/hub/datasets--THUDM--LongBench)
#   LG_ROOT   LooGLE data directory           (default: $HF_HOME/hub/datasets--bigainlco--LooGLE/snapshots/*/data)
source "$(dirname "$0")/common.sh"
need VLLM_BIN
PY=$VLLM_BIN/python
X=$COORDFLOW_HOME/integrations/vllm T=$COORDFLOW_HOME/reproduce/tools D=$OUT/datasets
mkdir -p "$D" "$FIXED_DIR"

if [ "${DOWNLOAD:-0}" = 1 ]; then
  HF=$VLLM_BIN/hf
  $HF download THUDM/LongBench --repo-type dataset
  $HF download bigainlco/LooGLE --repo-type dataset
  $HF download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json \
      --repo-type dataset --local-dir "$(dirname "$SHAREGPT")"
fi
export HF_HUB_OFFLINE=1
: "${LB_ROOT:=$HF_HOME/hub/datasets--THUDM--LongBench}"
: "${LG_ROOT:=$(ls -d "$HF_HOME"/hub/datasets--bigainlco--LooGLE/snapshots/*/data 2>/dev/null | head -1)}"
[ -d "$LB_ROOT" ] || { echo "LongBench not found at $LB_ROOT (DOWNLOAD=1 fetches it)"; exit 2; }
[ -d "$LG_ROOT" ] || { echo "LooGLE not found under $HF_HOME (DOWNLOAD=1 fetches it)"; exit 2; }
[ -f "$SHAREGPT" ] || { echo "ShareGPT not found at $SHAREGPT (DOWNLOAD=1 fetches it)"; exit 2; }

build() {   # build FILE CMD... : run CMD unless FILE exists
  local f=$1; shift
  if [ -s "$f" ]; then echo "have  $f"; return; fi
  echo "build $f"
  [ "$DRY" = 1 ] && { echo "+ $*"; return; }
  "$@" > "$D/.build.log" 2>&1 || { echo "FAILED: $*"; tail -5 "$D/.build.log"; exit 1; }
}

# S2 / S4: LongBench prompts, truncated to the model's context
build "$D/longbench_Qwen3-30B-A3B.jsonl" $PY $X/make_longbench.py --model $QWEN3 --max-tokens 30000 \
    --root "$LB_ROOT" --out "$D/longbench_Qwen3-30B-A3B.jsonl"
build "$D/longbench_OLMoE-1B-7B-0924.jsonl" $PY $X/make_longbench.py --model $OLMOE --max-tokens 3500 \
    --root "$LB_ROOT" --out "$D/longbench_OLMoE-1B-7B-0924.jsonl"
# S2: LooGLE, one request per question
tmp=$(mktemp -d)
build "$D/loogle_Qwen3-30B-A3B.jsonl" $PY $X/make_sessions.py loogle --model $QWEN3 --root "$LG_ROOT" \
    --max-tokens 32000 --out "$tmp/s.jsonl" --flat "$D/loogle_Qwen3-30B-A3B.jsonl"
build "$D/loogle_OLMoE-1B-7B-0924.jsonl" $PY $X/make_sessions.py loogle --model $OLMOE --root "$LG_ROOT" \
    --max-tokens 4096 --cut --flat "$D/loogle_OLMoE-1B-7B-0924.jsonl" --out "$D/sessions_loogle_OLMoE-1B-7B-0924.jsonl"
rm -rf "$tmp"
# S3: LooGLE multi-turn sessions
for m in $QWEN32 $CODELLAMA; do
  b=$(basename $m)
  build "$D/sessions_loogle_$b.jsonl" $PY $X/make_sessions.py loogle --model $m --root "$LG_ROOT" \
      --max-tokens 38000 --out "$D/sessions_loogle_$b.jsonl"
done
build "$D/corpus_sharegpt.jsonl" $PY $T/make_corpus.py --sharegpt "$SHAREGPT" --n 200 --out "$D/corpus_sharegpt.jsonl"
# S5, ablations and fixed-batch measurements: prompts of exact lengths
build "$FIXED_DIR/Qwen3-30B-A3B_32000.jsonl" $PY $X/make_longbench.py --model $QWEN3 --root "$LB_ROOT" \
    --exact 1024,2048,4096,8192,16384,32000 --out "$FIXED_DIR/Qwen3-30B-A3B_{L}.jsonl"
build "$FIXED_DIR/OLMoE-1B-7B-0924_4000.jsonl" $PY $X/make_longbench.py --model $OLMOE --root "$LB_ROOT" \
    --exact 1024,2048,4000 --out "$FIXED_DIR/OLMoE-1B-7B-0924_{L}.jsonl"
rm -f "$D/.build.log"

[ "$DRY" = 1 ] && exit 0
echo; echo "checksums (against the files the paper's runs used):"
bad=0
while read -r sum rel; do
  case $rel in fixed/*) f=$FIXED_DIR/${rel#fixed/} ;; *) f=$D/$rel ;; esac
  if [ ! -f "$f" ]; then echo "  MISSING  $rel"; bad=1
  elif [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ]; then echo "  ok       $rel"
  else echo "  DIFFERS  $rel"; bad=1; fi
done < "$COORDFLOW_HOME/reproduce/datasets.sha256"
[ $bad = 0 ] && echo "all dataset files match" || echo "some files differ: a different tokenizer or dataset snapshot?"
