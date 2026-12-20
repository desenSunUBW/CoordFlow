#!/bin/bash
# Expert rebalancing (EPLB) while serving: what each rearrangement costs the requests in flight.
# Qwen3-30B-A3B, DP4 attention + EP4 experts (PAR=tp: TP4 + EP4), 32 redundant experts, a rearrangement every
# STEP_INTERVAL (200) steps -- deliberately frequent, so the cost shows; RATE (8) req/s of PROMPT
# token prefills (2048), NPROMPTS (600) x REPS (2).
# WORKLOAD=sharegpt: ShareGPT conversations with their own prompt and reply lengths (vLLM's sharegpt
# loader, SHAREGPT=path), NPROMPTS (1000) Poisson arrivals at RATE; TTFT, TPOT, ITL and E2EL.
# WINDOW: EPLB's load window when it differs from STEP_INTERVAL (vLLM's defaults: 1000 / 3000).
# WORKLOAD=longbench: LongBench samples (make_longbench.py; LONGBENCH=path, default
# $OUT/datasets/longbench_<model>.jsonl) with their task's output length; MAXLEN (32768).
# RATES="r1 r2 ...": one server, every rate in turn (tags <tag>_q<rate>_r<rep>).
# REDUNDANT: redundant experts (32; Mixtral's 8 experts on EP4 take 4).
# WORKLOAD=fixed: a closed loop at fixed concurrency (the overhead / bandwidth / wait measurement,
# COORDFLOW_MEASURE=1; reproduce/tools/fixed_batch.py prints the [window]): NPROMPTS (240) LongBench prompts of
# LEN (4096) tokens (FIXED_DIR/<model>_<LEN>.jsonl), BATCH (24) in flight, OUTLEN (64) tokens each, REPS
# times; <tag>_fixed.txt. DEBUG (1): the pacer's per-piece timing events (0 for overhead measurements).
#
#   scripts/eplb.sh ARM
#     noeplb   no rebalancing (reference)
#     vllm     vLLM's EPLB: the server stops while every layer moves (NCCL send/recv per expert)
#     ce_stop  the server stops, CoordFlow moves every layer (CE, rotation) -- ablation
#     serial   online: one layer per step between forwards, CoordFlow exchange -- ablation
#     director Director's migration (arXiv 2607.08782, PCIe RTX 4090; integrations/baselines/director.py):
#              NCCL, only in the compute windows between collectives, sized by a frozen profile
#     moe_only, paced_vllm  ablations of ours (the MoE exchange alone; the migration alone)
#     ours     every design that applies: the migration pulled straight from the peers' live
#              weights, paced into the gaps after collectives (gap-sized pieces, deadline floor,
#              two-way exclusion), one layer per step committed at the next step; and the MoE
#              exchange on CoordFlow (copy engine, per-source producer/consumer, pushed combine;
#              rotation, or a ring relay when DP shards are skewed: DENSE_SCHED=adaptive) with
#              cost-aware prefill chunks (CHUNK_MS=500, integrations/vllm/sitecustomize.py)
set -u
source "$(dirname "$0")/env.sh"
arm=$1
M=${MODEL:-Qwen/Qwen3-30B-A3B}
# KV_BLOCKS: the same KV cache in every arm (--num-gpu-blocks-override; set it to the smallest arm's): the
# online migrations' staging and copy-engine buffers otherwise leave them up to 38% less KV than vLLM (Qwen3 on 40 GB)
# EPLB_COMM: vLLM's EPLB weight-move backend (torch_gloo | pynccl | torch_nccl | nixl). Default pynccl: NCCL over
# PCIe P2P. vLLM 0.23's own default is nixl when installed, else torch_gloo -- host-staged (D2H, gloo over TCP, H2D),
# 1.6x slower here, its stop-the-world stalls past the 5 s HTTP keep-alive and drop requests. Neither env has nixl;
# torch_nccl is avoided because vLLM notes its batched isend/irecv can hang under load.
EPLB_COMM=${EPLB_COMM-pynccl}
# a stop-the-world rearrangement (7.7 s for Qwen3) outlasts vLLM's 5 s HTTP keep-alive: an idle pooled connection is
# closed under the client and its next request fails. A client-side artifact, so every arm gets the same 60 s.
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-60}
EP="--enable-eplb --eplb-config {\"window_size\":${WINDOW:-${STEP_INTERVAL:-200}},\"step_interval\":${STEP_INTERVAL:-200},\"num_redundant_experts\":${REDUNDANT:-32},\"log_balancedness\":false,\"use_async\":false${EPLB_COMM:+,\"communicator\":\"$EPLB_COMM\"}}"
case $arm in
  noeplb)  envs=(COORDFLOW_VLLM_MODE=vllm); ep="" ;;
  vllm)    envs=(COORDFLOW_VLLM_MODE=vllm COORDFLOW_EPLB_TRACE=1); ep=$EP ;;
  ce_stop) envs=(COORDFLOW_VLLM_MODE=vllm COORDFLOW_EPLB_XFER=ce); ep=$EP ;;
  serial)  envs=(COORDFLOW_VLLM_MODE=vllm COORDFLOW_EPLB_XFER=online COORDFLOW_EPLB_ONLINE_MODE=serial); ep=$EP ;;
  director) envs=(COORDFLOW_VLLM_MODE=vllm COORDFLOW_EPLB_XFER=online COORDFLOW_EPLB_ONLINE_MODE=director
                  COORDFLOW_EXPERT_PACE=1); ep=$EP ;;
  # MIG=paced|serial: how ours moves a layer (paced into gaps / between forwards); HYBRID=n: the
  # copy-engine MoE exchange only when >= 2 DP ranks hold n tokens (NCCL for skewed steps)
  # HYBRID (6144): the copy-engine exchange only where it wins (measured crossover, 2026-10-17);
  # cost-aware chunks only for long prompts (they hurt ShareGPT)
  # EXCHANGE=serial: the copy-engine exchange in rotation without the producer/consumer overlap
  # and pushed combine (the ablation's rungs below D3); XFER=ce: the rearrangement stops the server
  # and moves every layer at once on the copy engine (rotation) -- no slicing (the D1 rung)
  ours)    envs=(COORDFLOW_VLLM_MODE=${EXCHANGE:-coordflow} COORDFLOW_DENSE_SCHED=${DENSE_SCHED:-adaptive}
                 COORDFLOW_CHUNK_MS=${CHUNK_MS-$([ "${WORKLOAD:-}" = sharegpt ] && echo "" || echo 500)}
                 COORDFLOW_HYBRID=${HYBRID:-6144} COORDFLOW_EPLB_XFER=${XFER:-online} COORDFLOW_EPLB_ONLINE_MODE=${MIG:-paced}
                 COORDFLOW_EPLB_LAG=${LAG:-2} COORDFLOW_EXPERT_PACE=1 COORDFLOW_EXPERT_DEBUG=${DEBUG:-1}
                 COORDFLOW_EPLB_IDLE_FLUSH=${IDLE_FLUSH:-0}); ep=$EP ;;
  # IDLE_FLUSH=0 (default since 2026-10-31): pieces go only into measured gaps (D2), or at their deadline. With 1, a
  # step with no eager collective (a CUDA-graph decode) sends every queued layer at once, assuming the GPU is idle
  # there; at high load those steps are large decode batches and the next collectives wait for a whole layer
  # (S4 OLMoE LongBench 14.1 req/s: P99 TTFT 0.62 s vs 0.57 without, 3 runs each)
  # ablations of ours: the MoE exchange alone (no rebalancing), the paced migration alone
  moe_only)   envs=(COORDFLOW_VLLM_MODE=coordflow COORDFLOW_DENSE_SCHED=${DENSE_SCHED:-adaptive} COORDFLOW_CHUNK_MS=${CHUNK_MS-500}
                    COORDFLOW_HYBRID=${HYBRID:-0}); ep="" ;;
  paced_vllm) envs=(COORDFLOW_VLLM_MODE=vllm COORDFLOW_EPLB_XFER=online COORDFLOW_EPLB_ONLINE_MODE=paced
                    COORDFLOW_EPLB_LAG=${LAG:-2} COORDFLOW_EXPERT_PACE=1 COORDFLOW_EXPERT_DEBUG=${DEBUG:-1}); ep=$EP ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
# PAR=dp (default): DP4 attention + EP4 experts; PAR=tp: TP4 + EP4 (every rank holds every token)
case ${PAR:-dp} in
  dp) PARFLAGS="--data-parallel-size 4" ;;
  tp) PARFLAGS="--tensor-parallel-size 4" ;;
  *) echo "unknown PAR $PAR"; exit 2 ;;
esac
O=$OUT/eplb; mkdir -p "$O"
tag=${TAG:-eplb_$arm}
echo "=== $tag: ${envs[*]} | $ep"
wait_gpus_idle
# COORDFLOW_EPLB_ARM_FILE: no rearrangement before the measured runs start (sitecustomize.py)
[ -n "${COORDFLOW_EPLB_ARM_FILE:-}" ] && rm -f "$COORDFLOW_EPLB_ARM_FILE"
# PYSPY=path: the server runs under py-spy (raw collapsed stacks, every subprocess; PYSPY_IDLE=1 also
# samples threads that wait; PYSPY_NATIVE=1 adds C/CUDA frames; PYSPY_RATE samples/s); ptrace_scope=1
# only lets py-spy sample its children
SPY=(); [ -n "${PYSPY:-}" ] && SPY=("${PYSPY_BIN:-py-spy}" record
  --subprocesses --rate "${PYSPY_RATE:-50}" --format raw -o "$PYSPY" $([ "${PYSPY_IDLE:-0}" = 1 ] && echo --idle)
  $([ "${PYSPY_NATIVE:-0}" = 1 ] && echo --native) --)
# GPUS=list: run on those GPUs only (one server per socket, side by side; each with its own PORT and
# DP_RPC_PORT); NUMA_BIND=1: workers pinned to their GPU's socket (COORDFLOW_NUMA_AFFINITY, sitecustomize.py)
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES=$GPUS
[ "${NUMA_BIND:-0}" = 1 ] && envs+=(COORDFLOW_NUMA_AFFINITY=1)
env HF_HUB_OFFLINE=${OFFLINE:-1} COORDFLOW_MAX_TOKENS=8192 "${envs[@]}" setsid "${SPY[@]}" "$VLLM_BIN/vllm" serve "$M" --port "$PORT" \
  ${DP_RPC_PORT:+--data-parallel-rpc-port $DP_RPC_PORT} $PARFLAGS --enable-expert-parallel --max-num-batched-tokens 8192 --max-model-len ${MAXLEN:-$(case "${WORKLOAD:-}" in longbench) echo 32768 ;; fixed) echo 8192 ;; *) echo 4096 ;; esac)} \
  --gpu-memory-utilization ${GPU_UTIL:-0.85} ${KV_BLOCKS:+--num-gpu-blocks-override $KV_BLOCKS} --no-enable-prefix-caching $ep > "$O/$tag.server.log" 2>&1 &
pid=$!; ok=0
for _ in $(seq 1 180); do curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 5; done
# PROMPTS=dir: real prompts from dir/<model>.jsonl (routing as in serving); else random tokens
METRICS=ttft,e2el; N=${NPROMPTS:-600}
if [ "${WORKLOAD:-prefill}" = sharegpt ]; then
  DS="--dataset-name sharegpt --dataset-path $SHAREGPT"; METRICS=ttft,tpot,itl,e2el; N=${NPROMPTS:-1000}
elif [ "${WORKLOAD:-prefill}" = longbench ]; then
  DS="--dataset-name custom --dataset-path ${LONGBENCH:-$OUT/datasets/longbench_$(basename "$M").jsonl} --custom-output-len -1 --skip-chat-template"
  METRICS=ttft,tpot,itl,e2el; N=${NPROMPTS:-300}
elif [ -n "${PROMPTS:-}" ]; then
  DS="--dataset-name custom --dataset-path $PROMPTS/$(basename "$M").jsonl --custom-output-len 1 --skip-chat-template"
else
  DS="--dataset-name random --random-input-len ${PROMPT:-2048} --random-output-len 1"
fi
if [ $ok = 1 ] && [ "${WORKLOAD:-}" = fixed ]; then
  W="$O/${tag}_fixed.txt"; : > "$W"    # LENS="1024 2048 ...": each length in turn on this server, outputs <tag>_p<len>_*
  for L in ${LENS:-${LEN:-4096}}; do
    sfx=""; [ -n "${LENS:-}" ] && sfx="_p$L"
    FB=("$VLLM_BIN/python" "$COORDFLOW_HOME/reproduce/tools/fixed_batch.py" --port "$PORT" --model "$M"
      --prompts "$FIXED_DIR/$(basename "$M")_$L.jsonl" --concurrency "${BATCH:-24}" --output "${OUTLEN:-64}")
    "${FB[@]}" --total "${WARM:-48}" --name "warm$sfx" >> "$W" 2>&1
    [ -n "${COORDFLOW_EPLB_ARM_FILE:-}" ] && touch "$COORDFLOW_EPLB_ARM_FILE"
    for r in $(seq 1 "${REPS:-2}"); do
      "${FB[@]}" --total "${NPROMPTS:-240}" --seed "$r" --name "fixed${sfx}_$r" --out "$O/${tag}${sfx}_fixed_r$r.json" >> "$W" 2>&1
    done
  done
  grep -v "^\[window\]" "$W" | sed 's/^/  /'
  echo "  rearrangements: $(grep -a 'DP0_EP0\|TP0_EP0' "$O/$tag.server.log" | grep 'Rearranged experts' | grep -vc profile)"
elif [ $ok = 1 ]; then
  "$VLLM_BIN/vllm" bench serve --model "$M" --port "$PORT" $DS --num-prompts 32 --request-rate inf --ignore-eos --seed 101 > /dev/null 2>&1
  [ -n "${COORDFLOW_EPLB_ARM_FILE:-}" ] && touch "$COORDFLOW_EPLB_ARM_FILE"
  for q in ${RATES:-${RATE:-8}}; do
    [ -n "${RATES:-}" ] && t=${tag}_q$q || t=$tag
    for r in $(seq $((1 + ${REP0:-0})) $((${REPS:-2} + ${REP0:-0}))); do   # REP0: first rep - 1 (its seed)
      "$VLLM_BIN/vllm" bench serve --model "$M" --port "$PORT" $DS --num-prompts "$N" \
        --request-rate "$q" --ignore-eos --seed "$r" --percentile-metrics $METRICS --metric-percentiles 50,90,99,100 \
        --save-result ${DETAILED:+--save-detailed} --result-dir "$O" --result-filename "${t}_r$r.json" > "$O/${t}_r$r.txt" 2>&1
      echo "  q$q r$r: $(grep -E 'Mean TTFT|P99 TTFT|Max TTFT|Mean TPOT|P99 TPOT|Benchmark duration|Failed' "$O/${t}_r$r.txt" | tr -s ' ' | sed 's/ (ms)//' | tr '\n' ';')"
    done
  done
  # how many rearrangements ran during the whole server run (warm-up included)
  echo "  rearrangements: $(grep -a 'DP0_EP0\|TP0_EP0' "$O/$tag.server.log" | grep 'Rearranged experts' | grep -vc profile)"
  # proof: rearrangements that ran, how they moved, the MoE exchange path
  grep -a -o "Initialized EPLB communicator: [A-Za-z]*" "$O/$tag.server.log" | sort -u | sed 's/^/  /'
  grep -o "\[coordflow-eplb\].*" "$O/$tag.server.log" | tail -3 | cut -c1-250 | sed 's/^/  /'
  grep -a -o "\[director\].*" "$O/$tag.server.log" | head -1 | cut -c1-250 | sed 's/^/  /'
  grep -a -o "\[director\] rearrangement.*" "$O/$tag.server.log" | tail -2 | cut -c1-250 | sed 's/^/  /'
  grep -o "\[coordflow-vllm\] mode=.*" "$O/$tag.server.log" | tail -1 | cut -c1-200 | sed 's/^/  /'
  grep -o "\[coordflow-expert\] [0-9]* eager forwards.*" "$O/$tag.server.log" | tail -1 | grep -o "{'jobs.*" | cut -c1-250 | sed 's/^/  /'
else
  echo "  did not start: $(grep -E 'Error' "$O/$tag.server.log" | grep -v KeyError | tail -3 | cut -c1-300)"
fi
stop_server $pid
