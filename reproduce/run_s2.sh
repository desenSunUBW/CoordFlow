#!/bin/bash
# S2, MoE expert offloading (vLLM, TP4+EP4): 12.5% of every GPU's routed-expert bytes in pinned host memory
# (FluxMoE's placement; vLLM-O offloads LAYERS/8 whole layers, also 12.5%). Prefix caching off everywhere.
#   arms: vllmo (vLLM's prefetch offloader), fluxmoe (FluxMoE's window), ours
#   Qwen3-30B-A3B (48 layers): LooGLE (<= 32K), LongBench, ShareGPT
#   OLMoE-1B-7B-0924 (16 layers, native context 4096): LooGLE and LongBench cut in the middle to fit
#   rates: fractions of the capacity a FluxMoE burst measures -- LooGLE 0.5/0.7/0.9, the others
#   0.3/0.5/0.7/0.9; 2 reps, a server per (arm, rep)
#   ablation (LongBench at 0.7 x capacity): L0 = FluxMoE; L1 +D1 (two-way exclusion, unsliced:
#   COORDFLOW_EXPERT_GAP=0, 1 GB pieces); L2 +D2 (= ours). S2 has no D3.
#
#   bash reproduce/run_s2.sh [qwen3] [olmoe] [e2e] [ablation]     (default: everything)
#   results: $OUT/moe_offload/s2_<model>_<dataset>_<arm>_rep<rep>_r<rate>.json, ab2_<model>_L<i>_rep<rep>_r<rate>.json
source "$(dirname "$0")/common.sh"
need VLLM_BIN
args=" ${*:-qwen3 olmoe e2e ablation} "
[[ "$args" == *" qwen3 "* || "$args" == *" olmoe "* ]] || args+="qwen3 olmoe "
[[ "$args" == *" e2e "* || "$args" == *" ablation "* ]] || args+="e2e ablation "
freeze s2
O=$OUT/moe_offload

# capacity of (model, dataset): a FluxMoE burst on this machine (CALIBRATE=1), else the paper's value
capacity() {   # model base dataset paper_capacity -> capacity
  local m=$1 b=$2 ds=$3 c=$4 n wl=longbench f
  if [ "$CALIBRATE" = 1 ]; then
    f=$O/s2cal_${b}_${ds}_rinf.txt
    case $ds in sharegpt) wl=online n=1000 ;; longbench) n=$([ $b = OLMoE-1B-7B-0924 ] && echo 200 || echo 100) ;; *) n=100 ;; esac
    [ -f "$f" ] || run "${PX[@]}" MODEL=$m LONGBENCH=$(dataset $b $ds) NPROMPTS=$n RATES=inf TAG=s2cal_${b}_$ds \
      bash $V/moe_offload.sh fluxmoe $wl >&2
    c=$(cap "$f"); [ -n "$c" ] || { echo "no capacity in $f" >&2; exit 1; }
  fi
  echo "$c"
}
dataset() {   # base dataset -> the file moe_offload.sh reads (ShareGPT: $SHAREGPT, via the online workload)
  case $2 in
    loogle) echo "$OUT/datasets/loogle_$1.jsonl" ;;
    longbench) echo "$OUT/datasets/longbench_$1.jsonl" ;;
    sharegpt) echo "$SHAREGPT" ;;
  esac
}

for model in qwen3 olmoe; do
  [[ "$args" == *" $model "* ]] || continue
  if [ $model = qwen3 ]; then
    m=$QWEN3 PX=(TP=4 EP=1 LAYERS=48) sets="loogle longbench sharegpt"
    declare -A PAPER=([loogle]=0.52 [longbench]=0.81 [sharegpt]=6.86)
  else
    m=$OLMOE PX=(TP=4 EP=1 LAYERS=16 MAXLEN=4096) sets="loogle longbench"
    declare -A PAPER=([loogle]=6.40 [longbench]=5.56)
  fi
  b=$(basename $m)
  for ds in $sets; do need_file "$(dataset $b $ds)" "S2 $ds data for $b"; done
  if [[ "$args" == *" e2e "* ]]; then
    for ds in $sets; do
      c=$(capacity $m $b $ds ${PAPER[$ds]}) || exit 1
      if [ $ds = loogle ]; then q=$(fr $c 0.5 0.7 0.9); else q=$(fr $c 0.3 0.5 0.7 0.9); fi
      # requests per rate: Qwen3 as in the paper; OLMoE serves 6-12x more req/s, so ~150 s at 0.7 x capacity
      if [ $b = OLMoE-1B-7B-0924 ]; then n=$(nreq $c 150); elif [ $ds = sharegpt ]; then n=1000; else n=100; fi
      wl=longbench; [ $ds = sharegpt ] && wl=online
      echo "-- S2 $b $ds: capacity $c req/s, rates $q, $n requests"
      for rep in 1 2; do
        for arm in vllmo fluxmoe ours; do
          run "${PX[@]}" MODEL=$m LONGBENCH=$(dataset $b $ds) NPROMPTS=$n RATES="$q" TAG=s2_${b}_${ds}_${arm}_rep$rep \
            bash $V/moe_offload.sh $arm $wl
        done
      done
    done
  fi
  if [[ "$args" == *" ablation "* ]]; then
    c=$(capacity $m $b longbench ${PAPER[longbench]}) || exit 1
    q=$(fr $c 0.7); if [ $b = OLMoE-1B-7B-0924 ]; then n=$(nreq $c 150); else n=100; fi
    echo "-- S2 ablation $b: LongBench at $q req/s, $n requests"
    L=(LONGBENCH=$(dataset $b longbench) NPROMPTS=$n RATES=$q)
    for rep in 1 2; do
      run "${PX[@]}" MODEL=$m "${L[@]}" TAG=ab2_${b}_L0_rep$rep bash $V/moe_offload.sh fluxmoe longbench
      run "${PX[@]}" MODEL=$m "${L[@]}" COORDFLOW_EXPERT_GAP=0 COORDFLOW_EXPERT_PIECE_MB=1024 TAG=ab2_${b}_L1_rep$rep \
        bash $V/moe_offload.sh ours longbench
      run "${PX[@]}" MODEL=$m "${L[@]}" TAG=ab2_${b}_L2_rep$rep bash $V/moe_offload.sh ours longbench
    done
  fi
  unset PAPER
done
echo S2_DONE
