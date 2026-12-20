#!/bin/bash
# The DP+EP MoE exchange while serving: vLLM's NCCL all-gather / reduce-scatter, ThunderEP
# (integrations/baselines/thunderep.py), and ours with every design that applies. MODEL (Qwen3-30B-A3B),
# DP4 attention + EP4 experts, prefill-only requests (output 1 token) of real prompts
# (PROMPTS=dir: dir/<model>.jsonl; else random tokens of PROMPT length).
#
#   scripts/moe_exchange.sh ARM WORKLOAD
#     vllm       vLLM's exchange (NCCL; NCCL_P2P_LEVEL=SYS from env.sh)
#     thunderep  ThunderEP re-implemented: host-staged DMA all-gather / reduce-scatter, per-sender
#                overlap
#     ours       CoordFlow: copy engine, per-source producer/consumer, pushed combine; rotation, or a
#                ring relay when the DP shards are skewed (DENSE_SCHED=adaptive); vLLM's exchange
#                for steps where fewer than two ranks hold HYBRID (6144) tokens; cost-aware prefill
#                chunks (CHUNK_MS=500, integrations/vllm/sitecustomize.py)
#     variopath  VarioPath re-implemented (integrations/baselines/variopath.py)
#     ce_serial  ablation: ours with the copy-engine transfers but no producer/consumer overlap and no
#                pushed combine (dispatch completes, experts run, combine completes)
#   Env DP (4): the data-parallel (= expert-parallel) size
#   Env COORDFLOW_EXCHANGE_LAYOUT=dense|dedup: every arm moves the same bytes (integrations/vllm/coordflow_vllm.py;
#   unset: VarioPath dedup, the others dense); vLLM's own exchange stays dense
#   WORKLOAD
#     burst      NPROMPTS (256) requests at once
#     online     NPROMPTS (600) Poisson arrivals at RATE (8) req/s
#     sharegpt   ShareGPT conversations with their own prompt and reply lengths (SHAREGPT=path),
#                NPROMPTS (1000) Poisson arrivals at each of RATES; TTFT, TPOT, ITL, E2EL
#     longbench  LongBench samples with their task's output length (make_longbench.py; LONGBENCH=
#                path, default $OUT/datasets/longbench_<model>.jsonl), NPROMPTS (300) at each of RATES
#     fixed      ThunderEP's prefill setting: BATCH (24) random-token prompts at once, REPS (5)
#                times, for each prompt length in LENS (256 1024 2048 4096), one server;
#                FIXED_DIR=dir: real text instead, dir/<model>_<len>.jsonl (make_longbench.py --exact)
set -u
source "$(dirname "$0")/env.sh"
arm=$1; wl=${2:-online}
M=${MODEL:-Qwen/Qwen3-30B-A3B}
case $arm in
  vllm)      envs=(COORDFLOW_VLLM_MODE=vllm) ;;
  thunderep) envs=(COORDFLOW_VLLM_MODE=thunderep) ;;
  variopath) envs=(COORDFLOW_VLLM_MODE=variopath) ;;
  split)     envs=(COORDFLOW_VLLM_MODE=split) ;;      # measurement: vLLM's AG/RS, one expert call per source
  # ablation: ours, but the experts wait for every source's tokens; only the pushed combine overlaps them
  ce_combine) envs=(COORDFLOW_VLLM_MODE=coordflow COORDFLOW_DISPATCH_OVERLAP=0 COORDFLOW_DENSE_SCHED=${DENSE_SCHED:-adaptive}
                    COORDFLOW_HYBRID=${HYBRID:-6144}
                    COORDFLOW_CHUNK_MS=${CHUNK_MS-$([ "${2:-}" = sharegpt ] && echo "" || echo 500)}) ;;
  ce_serial) envs=(COORDFLOW_VLLM_MODE=serial COORDFLOW_HYBRID=${HYBRID:-6144}
                   COORDFLOW_CHUNK_MS=${CHUNK_MS-$([ "${2:-}" = sharegpt ] && echo "" || echo 500)}) ;;
  # the copy-engine exchange only where it wins: >= 2 ranks with HYBRID (6144) tokens in the step
  # (measured crossover, 2026-10-17); cost-aware chunks only for long prompts (they hurt ShareGPT)
  ours)      envs=(COORDFLOW_VLLM_MODE=coordflow COORDFLOW_DENSE_SCHED=${DENSE_SCHED:-adaptive} COORDFLOW_HYBRID=${HYBRID:-6144}
                   COORDFLOW_CHUNK_MS=${CHUNK_MS-$([ "${2:-}" = sharegpt ] && echo "" || echo 500)}) ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
case $wl in
  burst)  N=${NPROMPTS:-256}; R=inf ;;
  online) N=${NPROMPTS:-600}; R=${RATE:-8} ;;
  fixed)  N=${BATCH:-24}; R=inf; PROMPTS=""; REPS=${REPS:-5}; MAXLEN=${MAXLEN:-8192} ;;
  sharegpt)  N=${NPROMPTS:-1000}; R="${RATES:-${RATE:-8}}" ;;
  longbench) N=${NPROMPTS:-300}; R="${RATES:-${RATE:-1}}"; MAXLEN=${MAXLEN:-32768} ;;
  *) echo "unknown workload $wl"; exit 2 ;;
esac
O=$OUT/moe_exchange; mkdir -p "$O"
tag=${TAG:-$(basename "$M")_${arm}_${wl}}
# NSYS=path (no extension): the server runs under nsys, which captures eager 8192-token steps NSYS_STEPS
# (first:count, default 6:3) on every rank; the step trigger lives in the per-step profiler, so this also
# sets COORDFLOW_PROFILE_DIR (default $O/prof_$tag)
PRE=()
if [ -n "${NSYS:-}" ]; then
  PRE=("${NSYS_BIN:-/usr/local/cuda/bin/nsys}" profile -t cuda --capture-range=cudaProfilerApi
       --capture-range-end=none -s none --cpuctxsw=none --force-overwrite=true -o "$NSYS")
  envs+=(COORDFLOW_NSYS_STEPS=${NSYS_STEPS:-6:3} COORDFLOW_PROFILE_DIR=${COORDFLOW_PROFILE_DIR:-$O/prof_$tag})
fi
echo "=== $tag: ${envs[*]} | $N requests at $R/s"
wait_gpus_idle
env HF_HUB_OFFLINE=${OFFLINE:-1} COORDFLOW_MAX_TOKENS=8192 "${envs[@]}" setsid "${PRE[@]}" "$VLLM_BIN/vllm" serve "$M" --port "$PORT" \
  --data-parallel-size ${DP:-4} --enable-expert-parallel --max-num-batched-tokens 8192 --max-model-len ${MAXLEN:-4096} \
  --gpu-memory-utilization ${GPU_UTIL:-0.85} --no-enable-prefix-caching > "$O/$tag.server.log" 2>&1 &
pid=$!; ok=0
for _ in $(seq 1 180); do curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 5; done
# fixed: one pass per prompt length (tag suffix _p<len>); otherwise a single pass
if [ "$wl" = fixed ]; then LIST=${LENS:-256 1024 2048 4096}; else LIST=-; fi
METRICS=ttft,e2el
if [ $ok = 1 ]; then
  for p in $LIST; do
    if [ "$wl" = sharegpt ]; then
      DS="--dataset-name sharegpt --dataset-path $SHAREGPT"; METRICS=ttft,tpot,itl,e2el
    elif [ "$wl" = longbench ]; then
      DS="--dataset-name custom --dataset-path ${LONGBENCH:-$OUT/datasets/longbench_$(basename "$M").jsonl} --custom-output-len -1 --skip-chat-template"
      METRICS=ttft,tpot,itl,e2el
    elif [ "$wl" = fixed ] && [ -n "${FIXED_DIR:-}" ]; then
      DS="--dataset-name custom --dataset-path $FIXED_DIR/$(basename "$M")_$p.jsonl --custom-output-len 1 --skip-chat-template"
    elif [ -n "${PROMPTS:-}" ]; then
      DS="--dataset-name custom --dataset-path $PROMPTS/$(basename "$M").jsonl --custom-output-len 1 --skip-chat-template"
    else
      DS="--dataset-name random --random-input-len $([ "$p" = - ] && echo "${PROMPT:-2048}" || echo "$p") --random-output-len 1"
    fi
    t=$tag; [ "$p" = - ] || { t=${tag}_p$p; echo "  prompt $p tokens"; }
    "$VLLM_BIN/vllm" bench serve --model "$M" --port "$PORT" $DS --num-prompts 32 --request-rate inf --ignore-eos --seed 101 > /dev/null 2>&1
    for q in $R; do                                # one rate, or each of RATES (tags <tag>_q<rate>)
      tq=$t; [ "$wl" = sharegpt ] || [ "$wl" = longbench ] && tq=${t}_q$q
      for r in $(seq 1 "${REPS:-2}"); do
        "$VLLM_BIN/vllm" bench serve --model "$M" --port "$PORT" $DS --num-prompts "$N" \
          --request-rate "$q" --ignore-eos --seed "$r" --percentile-metrics $METRICS --metric-percentiles 50,90,99 \
          --save-result --result-dir "$O" --result-filename "${tq}_r$r.json" > "$O/${tq}_r$r.txt" 2>&1
        echo "  q$q r$r: $(grep -E 'Failed|Benchmark duration|Request throughput|Mean TTFT|P99 TTFT|Mean TPOT|P99 TPOT' "$O/${tq}_r$r.txt" | tr -s ' ' | sed 's/ (ms)//' | tr '\n' ';')"
      done
    done
  done
  # proof: which exchange ran
  grep -a -o "\[coordflow-vllm\] mode=.*" "$O/$tag.server.log" | tail -1 | cut -c1-200 | sed 's/^/  /'
  grep -a -o "\[coordflow-vllm\] hybrid:.*" "$O/$tag.server.log" | tail -1 | cut -c1-200 | sed 's/^/  /'
else
  echo "  did not start: $(grep -E 'Error' "$O/$tag.server.log" | grep -v KeyError | tail -3 | cut -c1-300)"
fi
if [ -n "${NSYS:-}" ]; then                      # let nsys write its report before the hard stop
  kill -INT -- -"$pid" 2>/dev/null
  for _ in $(seq 1 120); do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
fi
stop_server $pid
