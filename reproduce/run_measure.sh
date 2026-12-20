#!/bin/bash
# Fixed-batch measurements, S1-S4 (COORDFLOW_MEASURE=1): per method, host CPU by category, effective bandwidth
# per transfer kind, GPU time waiting for each transfer, and the critical-path host overhead (GPU idle while
# the forward thread is in a method's host code, reproduce/tools/gpu_idle.c). env.sh preloads reproduce/tools/libyield_sleep.so,
# so the CUDA driver's launch-queue waits sleep instead of spinning and thread CPU time is the method's work.
#   S1 FLUX b8 (layerwise / chunkflow / ours); S2 TP4+EP4 prefill 8 x 8K x 3 and decode 64 x (1K + 256) for
#   Qwen3 (vllmo / fluxmoe / ours / none = the floor), 16 x 4000 for OLMoE; S3 Qwen3-32B, 16 returning 8K
#   documents at once (sglang / strata / ours / floor), batch sizes warmed first (a cold Triton
#   specialization's module load syncs the context); S4 DP4+EP4 closed loop 240 x 4K, 24 in flight, a
#   rearrangement every 100 steps (vllm / director / ours / noeplb) for Qwen3 and OLMoE; 2 reps each
#   No rates: these are not serving runs. The measurement costs some arms a few percent; compare arms
#   within this set only, never against the serving runs.
#
#   bash reproduce/run_measure.sh [s1] [s2] [s3] [s4]       (default: all)
#   results: $OUT/measure/<tag>.json (measure_report.py), and each server log
source "$(dirname "$0")/common.sh"
args=" ${*:-s1 s2 s3 s4} "
freeze measure
export COORDFLOW_MEASURE=1 DEBUG=0
O=$OUT/moe_offload E=$OUT/eplb K=$OUT/kv M=$OUT/measure; mkdir -p $M
report() { [ "$DRY" = 1 ] && { echo "+ $MR $*"; return 0; }; $MR "$@"; }

for rep in 1 2; do
  if [[ "$args" == *" s1 "* ]]; then
    need SGL_BIN
    for arm in layerwise chunkflow ours; do
      fill=(); [ $arm = ours ] && fill=(COORDFLOW_DIT_FILL=0.8)
      run HF_HOME=$FLUX_HF_HOME NG=4 GPUS=0,1,2,3 "${fill[@]}" TAG=m1_flux_b8_${arm}_r$rep bash $D/diffusion.sh flux $arm 8
      report $OUT/diffusion/m1_flux_b8_${arm}_r$rep.log --steps 3 --json $M/m1_${arm}_r$rep.json
    done
  fi
  if [[ "$args" == *" s2 "* ]]; then
    need VLLM_BIN
    for b in Qwen3-30B-A3B OLMoE-1B-7B-0924; do
      if [ $b = Qwen3-30B-A3B ]; then x=(MODEL=$QWEN3 TP=4 EP=1 LAYERS=48)
      else x=(MODEL=$OLMOE TP=4 EP=1 LAYERS=16 LEN=4000 BATCH=16 MAXLEN=4096); fi
      for arm in vllmo fluxmoe ours none; do
        t=m2_${b}_${arm}_r$rep
        run "${x[@]}" REPS=3 TAG=$t bash $V/moe_offload.sh $arm fixed
        for w in prefill decode; do report $O/$t.server.log --windows $O/${t}_fixed.txt --match $w --json $M/${t}_$w.json; done
      done
    done
  fi
  if [[ "$args" == *" s3 "* ]]; then
    need SGL_BIN CLIENT_BIN
    x=(COORDFLOW_NCCL_P2P=1 PAGE=64 MODEL=$QWEN32 SGL_GRAPH=prefill NO_BATCH_COPY=0)
    for arm in sglang strata ours floor; do
      t=m3_${arm}_r$rep a=$arm f=(); [ $arm = floor ] && a=strata f=(FLOOR=1)
      run "${x[@]}" "${f[@]}" TAG=$t bash $D/kv_sessions.sh $a fixed
      report $K/$t.server.log --windows $K/${t}_fixed.txt --json $M/$t.json
      [ "$DRY" = 1 ] || $FR $K/fwdtime $t --bursts | tail -1 | sed "s/^/  $t /"
    done
  fi
  if [[ "$args" == *" s4 "* ]]; then
    need VLLM_BIN
    for b in Qwen3-30B-A3B OLMoE-1B-7B-0924; do
      if [ $b = Qwen3-30B-A3B ]; then x=(MODEL=$QWEN3)
      else x=(MODEL=$OLMOE REDUNDANT=16 LEN=4000 MAXLEN=4096); fi
      for arm in vllm director ours noeplb; do
        t=m4_${b}_${arm}_r$rep
        run "${x[@]}" COORDFLOW_EPLB_ARM_FILE=$E/m4.arm WORKLOAD=fixed REPS=1 STEP_INTERVAL=100 WINDOW=100 TAG=$t bash $V/eplb.sh $arm
        report $E/$t.server.log --windows $E/${t}_fixed.txt --match fixed --json $M/$t.json
      done
    done
  fi
done
echo MEASURE_DONE
