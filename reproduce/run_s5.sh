#!/bin/bash
# S5, MoE expert-parallel exchange without offload (vLLM, DP4+EP4), prefill only, as ThunderEP / VarioPath /
# Zepp evaluate it: batch 24 at once, LongBench text cut to exact lengths, 5 reps, the batch time.
#   arms: vllm (NCCL all-gather + reduce-scatter), thunderep, variopath, ours (CE exchange, producer/consumer,
#   pushed combine); every method moves the same bytes: dense layout for both models (on EP4 a token reaches a
#   given rank with probability ~0.92), COORDFLOW_EXCHANGE_LAYOUT=dense
#   Qwen3-30B-A3B at 1024 / 2048 / 4096 / 8192 / 16384 tokens; OLMoE-1B-7B-0924 at 1024 / 2048 / 4000
#   (its native context is 4096)
#
#   bash reproduce/run_s5.sh [qwen3] [olmoe]          (default: both)
#   results: $OUT/moe_exchange/s5_<model>_<arm>_p<len>_r<rep>.json
source "$(dirname "$0")/common.sh"
need VLLM_BIN
args=" ${*:-qwen3 olmoe} "
freeze s5
for model in qwen3 olmoe; do
  [[ "$args" == *" $model "* ]] || continue
  if [ $model = qwen3 ]; then m=$QWEN3 lens="1024 2048 4096 8192 16384" ml=34816
  else m=$OLMOE lens="1024 2048 4000" ml=4096; fi
  b=$(basename $m)
  for n in $lens; do need_file "$FIXED_DIR/${b}_$n.jsonl" "fixed-length prompts"; done
  for arm in vllm thunderep variopath ours; do
    run COORDFLOW_EXCHANGE_LAYOUT=dense LENS="$lens" BATCH=24 REPS=5 MODEL=$m MAXLEN=$ml TAG=s5_${b}_$arm \
      bash $V/moe_exchange.sh $arm fixed
  done
done
echo S5_DONE
