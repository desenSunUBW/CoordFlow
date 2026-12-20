#!/bin/bash
# S3, KV-cache reload (SGLang 0.5.18 HiCache, TP4): LooGLE, Strata's long-document benchmark (doc + one
# question per request, generating the answer's length; docs <= 38K tokens), host pool sized past the GPU pool.
#   arms: sglang (HiCache direct + layer_first, pre-Strata), strata (kernel IO + page_first, SGLang 0.5.18's
#   default), ours. Every arm: page 64, NCCL P2P on, prefill CUDA graph off (SGL_GRAPH=prefill, Strata's best),
#   Strata's native write-back (NO_BATCH_COPY=0: needs sglang-0.5.18-staged-write-back-abi.patch)
#   Qwen3-32B at 0.53 / 0.76 / 1.06 turns/s (35/50/70% of a Strata burst; 70% is already near saturation)
#   CodeLlama-34B-Instruct at 1.05 / 1.50 / 2.10 (50/70/100% of its Poisson saturation ~2.1: its burst
#   overstates capacity 3x, because a burst serves one document's queued questions with one load)
#   2 reps per rate on one server per (model, arm); every run's sessions are salted
#   ablation (Qwen3-32B at 1.06): L0 = the e2e SGLang cell; reference CE batched copies only; L1 = CE + leases
#   (+D1: no pacing, no deferred stores); L2 = the e2e ours cell
#   The rates are this machine's; on another one set S3_RATES_QWEN / S3_RATES_CODELLAMA the same way.
#
#   bash reproduce/run_s3.sh [qwen3] [codellama] [e2e] [ablation]      (default: everything)
#   results: $OUT/kv/s3_<model>_<arm>_q<rate>_r<rep>.json (+ .bench.txt), ab3_{CE,L1}_q1.06_r<rep>.json
source "$(dirname "$0")/common.sh"
need SGL_BIN CLIENT_BIN
args=" ${*:-qwen3 codellama e2e ablation} "
[[ "$args" == *" qwen3 "* || "$args" == *" codellama "* ]] || args+="qwen3 codellama "
[[ "$args" == *" e2e "* || "$args" == *" ablation "* ]] || args+="e2e ablation "
: "${S3_RATES_QWEN:=0.53 0.76 1.06}" "${S3_RATES_CODELLAMA:=1.05 1.50 2.10}"
freeze s3
S3=(COORDFLOW_NCCL_P2P=1 PAGE=64 CTX=40960 SGL_GRAPH=prefill TURNS=300 NO_BATCH_COPY=0)

for model in qwen3 codellama; do
  [[ "$args" == *" $model "* ]] || continue
  if [ $model = qwen3 ]; then m=$QWEN32 q=$S3_RATES_QWEN; else m=$CODELLAMA q=$S3_RATES_CODELLAMA; fi
  b=$(basename $m)
  need_file "$OUT/datasets/sessions_loogle_$b.jsonl" "S3 LooGLE sessions for $b"
  if [[ "$args" == *" e2e "* ]]; then
    for arm in strata ours sglang; do
      run "${S3[@]}" MODEL=$m RATES="$q" REPS=2 TAG=s3_${b}_$arm bash $D/kv_sessions.sh $arm loogle
    done
  fi
  if [[ "$args" == *" ablation "* ]] && [ $model = qwen3 ]; then
    top=${q##* }
    run "${S3[@]}" COORDFLOW_SGL_PACE=0 COORDFLOW_SGL_STORE_DEFER=0 COORDFLOW_SGL_LOAD=shared COORDFLOW_SGL_STORE=shared \
      MODEL=$m RATES=$top REPS=2 TAG=ab3_CE bash $D/kv_sessions.sh ours loogle
    run "${S3[@]}" COORDFLOW_SGL_PACE=0 COORDFLOW_SGL_STORE_DEFER=0 MODEL=$m RATES=$top REPS=2 TAG=ab3_L1 \
      bash $D/kv_sessions.sh ours loogle
  fi
done
echo S3_DONE
