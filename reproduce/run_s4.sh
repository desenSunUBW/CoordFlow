#!/bin/bash
# S4, EPLB expert rebalancing (vLLM, DP4+EP4): the same rearrangement trigger in every arm, so the arms differ
# only in how the experts move. Redundant experts 25% (Qwen3 32 of 128, OLMoE 16 of 64). Prefix caching off.
#   arms: vllm (vLLM's EPLB: stop the server, NCCL), director (Director: migrate in compute windows, NCCL), ours
#   a rearrangement every 1000 steps (ShareGPT) or 1500 steps (LongBench); 2 reps per rate on one server
#   Qwen3-30B-A3B: ShareGPT 600 requests at 5 / 8 / 11 / 14 req/s, LongBench 100 at 0.4 / 0.7 / 0.95 / 1.2
#   OLMoE-1B-7B-0924: ShareGPT and LongBench (3.5K) at 0.3/0.5/0.7/0.9 x capacity, requests for ~90 s
#   (ShareGPT) or ~110 s (LongBench) at 0.7 x capacity
#   capacity: a no-EPLB burst (CALIBRATE=1 also for Qwen3; its paper rates are ~30/50/70/90% of 16 and 1.36)
#   ablation (LongBench at 0.7 x capacity: Qwen3 0.95): L0 = the e2e vLLM cell; L1 +D1 (EXCHANGE=serial
#   XFER=ce: stop the server, move every layer at once on the copy engine in rotation); L2 +D2 (EXCHANGE=serial:
#   paced, sliced migration); L3 +D3 (= the e2e ours cell, with the CE exchange under HYBRID)
#
#   bash reproduce/run_s4.sh [qwen3] [olmoe] [e2e] [ablation]     (default: everything)
#   results: $OUT/eplb/s4_<model>_<dataset>_<arm>_q<rate>_r<rep>.json, ab4_<model>_L<i>_q<rate>_r<rep>.json
source "$(dirname "$0")/common.sh"
need VLLM_BIN
args=" ${*:-qwen3 olmoe e2e ablation} "
[[ "$args" == *" qwen3 "* || "$args" == *" olmoe "* ]] || args+="qwen3 olmoe "
[[ "$args" == *" e2e "* || "$args" == *" ablation "* ]] || args+="e2e ablation "
freeze s4
E=$OUT/eplb
need_file "$SHAREGPT" "ShareGPT"

# rates and request counts of (model, dataset): "rates|requests"
plan() {
  local m=$1 b=$2 ds=$3 c f n
  if [ "$CALIBRATE" = 1 ] || [ $b = OLMoE-1B-7B-0924 ]; then
    f=$E/s4cal_${b}_${ds}_r1.txt
    n=$([ $ds = sharegpt ] && echo 1000 || echo 300)
    if [ "$CALIBRATE" = 1 ]; then
      [ -f "$f" ] || run "${MX[@]}" WORKLOAD=$ds RATE=inf NPROMPTS=$n REPS=1 TAG=s4cal_${b}_$ds bash $V/eplb.sh noeplb >&2
      c=$(cap "$f"); [ -n "$c" ] || { echo "no capacity in $f" >&2; exit 1; }
    else
      c=$([ $ds = sharegpt ] && echo 54.19 || echo 14.97)       # OLMoE, measured on the original machine
    fi
    if [ $b = OLMoE-1B-7B-0924 ]; then n=$(nreq $c $([ $ds = sharegpt ] && echo 90 || echo 110))
    else n=$([ $ds = sharegpt ] && echo 600 || echo 100); fi
    echo "$(fr $c 0.3 0.5 0.7 0.9)|$n"
  elif [ $ds = sharegpt ]; then echo "5 8 11 14|600"
  else echo "0.4 0.7 0.95 1.2|100"; fi
}

for model in qwen3 olmoe; do
  [[ "$args" == *" $model "* ]] || continue
  if [ $model = qwen3 ]; then m=$QWEN3 MX=(MODEL=$m REDUNDANT=32); else m=$OLMOE MX=(MODEL=$m REDUNDANT=16 MAXLEN=4096); fi
  b=$(basename $m)
  need_file "$OUT/datasets/longbench_$b.jsonl" "S4 LongBench data for $b"
  declare -A IV=([sharegpt]=1000 [longbench]=1500)
  if [[ "$args" == *" e2e "* ]]; then
    for ds in sharegpt longbench; do
      p=$(plan $m $b $ds) || exit 1; q=${p%|*} n=${p#*|}
      echo "-- S4 $b $ds: rates $q, $n requests"
      for arm in vllm director ours; do
        run "${MX[@]}" WORKLOAD=$ds NPROMPTS=$n STEP_INTERVAL=${IV[$ds]} WINDOW=${IV[$ds]} RATES="$q" REPS=2 \
          TAG=s4_${b}_${ds}_$arm bash $V/eplb.sh $arm
      done
    done
  fi
  if [[ "$args" == *" ablation "* ]]; then
    p=$(plan $m $b longbench) || exit 1; n=${p#*|}
    if [ $model = qwen3 ] && [ "$CALIBRATE" != 1 ]; then q=0.95; else q=$(echo ${p%|*} | cut -d' ' -f3); fi
    echo "-- S4 ablation $b: LongBench at $q req/s"
    for L in 1 2; do
      x=(EXCHANGE=serial); [ $L = 1 ] && x+=(XFER=ce)
      run "${x[@]}" "${MX[@]}" WORKLOAD=longbench NPROMPTS=$n STEP_INTERVAL=1500 WINDOW=1500 RATES=$q REPS=2 \
        TAG=ab4_${b}_L$L bash $V/eplb.sh ours
    done
    [[ "$args" == *" e2e "* ]] || echo "  (L0 and L3 are the e2e vllm and ours cells at $q: run e2e too)"
  fi
done
echo S4_DONE
