#!/bin/bash
# Routed-expert offloading: ours vs FluxMoE (PCIe part) vs Strata-style transfers vs vLLM-O,
# Qwen3-30B-A3B or Mixtral-8x7B TP4+EP4, FluxMoE's placement (12.5% of every GPU's routed-expert
# bytes on the host, down-projections first, every layer, cut by bytes inside an expert so that it is
# exactly 12.5%) for all but vLLM-O, which offloads LAYERS/8 whole layers' experts (also 12.5%).
#
#   scripts/moe_offload.sh ARM WORKLOAD
#     ARM       vllmo   : vLLM prefetch offload of the experts of LAYERS/8 layers, one layer ahead
#                         (FluxMoE's vLLM-O baseline)
#               fluxmoe : FluxMoE's two-block window, cudaMemcpyAsync on a copy stream
#               strata  : the same window, Strata's GPU-assisted I/O (SM kernel over UVA,
#                         2 blocks x 32 warps -- SGLang's kernel io defaults)
#               ours    : every design that pays here -- copies cut into pieces sized to the learned
#                         gap after each collective with a deadline floor, two-way exclusion with
#                         the collectives, on the copy engine; OURS_BLOCKS (2, FluxMoE's memory).
#                         The TP+EP producer/consumer pushed combine is off (OURS_TPEP=1 turns it
#                         on): splitting the experts per destination costs more than it hides
#                         (bench_tpep.py); it is ours under DP+EP.
#     WORKLOAD  offline : FluxMoE offline -- BATCH (256) ShareGPT prompts at once, OUTLEN (4096)
#               online  : FluxMoE online -- Poisson RATES (5 10 20 40) req/s, 10 warm-up + 1000
#                         requests, original ShareGPT reply lengths
#               long    : long prompts 8K-30K tokens (mean 19K), 256 out, Poisson RATES (0.2 0.3)
#               conc    : the long prompts at fixed concurrency CONCS (1 4), 64 out: prefill speed
#               fixed   : fixed batches (the overhead / bandwidth / wait measurement, COORDFLOW_MEASURE=1;
#                         reproduce/tools/fixed_batch.py, which prints each batch's [window]): a warm-up
#                         batch, then BATCH (8) LongBench prompts of LEN (8192) tokens at once, 1 out,
#                         REPS (3) times (FIXED_DIR/<model>_<LEN>.jsonl, make_longbench.py --exact); then
#                         DBATCH (64) random 1024-token prompts at once, 256 out (decode). <tag>_fixed.txt
#               longbench: LongBench samples with their task's output length (make_longbench.py;
#                         LONGBENCH=path), NPROMPTS (300) at each of RATES
#               check   : greedy outputs (check_expert.py on CORPUS: 4 long prompts, a batch of 640
#                         short ones) into <tag>_check.json, to compare with ARM none:
#                         python check_expert.py --compare none_check.json <tag>_check.json
#     ARM none: no offload at all (the floor)
#   Env: DEBUG (1): the arms' debug counters and per-piece timing events (0 for overhead measurements)
#   Env: MODEL; TP (4) and EP (1: --enable-expert-parallel); GPUS (CUDA_VISIBLE_DEVICES); LAYERS (48):
#   the model's MoE layers, vLLM-O offloads LAYERS/8 of them (12.5%). Mixtral-8x7B: the same TP4+EP4
#   as Qwen3 (one parallelism per scenario): MODEL=mistralai/Mixtral-8x7B-v0.1 LAYERS=32.
#   Env VLLMO_DIV (8): vLLM-O offloads LAYERS/VLLMO_DIV layers (8: 12.5%; with COORDFLOW_MOE_FRAC=0.25 use 4)
#   Env NUMA_BIND (0): 1 pins every worker to its GPU's NUMA node (COORDFLOW_NUMA_AFFINITY, sitecustomize.py) --
#   on a two-socket box the pinned expert pages otherwise land on either socket
set -u
source "$(dirname "$0")/env.sh"
arm=$1; wl=$2
M=${MODEL:-Qwen/Qwen3-30B-A3B}
case $arm in
  vllmo)   envs=(COORDFLOW_VLLM_MODE=vllm)
           flags="--offload-backend prefetch --offload-params experts --offload-group-size ${LAYERS:-48} --offload-num-in-group $((${LAYERS:-48} / ${VLLMO_DIV:-8})) --offload-prefetch-step 1" ;;
  none)    envs=(COORDFLOW_VLLM_MODE=vllm); flags="" ;;
  fluxmoe) envs=(COORDFLOW_MOE_OFFLOAD=ce COORDFLOW_MOE_DEBUG=${DEBUG:-1}); flags="" ;;
  strata)  envs=(COORDFLOW_MOE_OFFLOAD=sm COORDFLOW_MOE_DEBUG=${DEBUG:-1}); flags="" ;;
  ours)    envs=(COORDFLOW_MOE_OFFLOAD=ours COORDFLOW_EXPERT_PACE=1 COORDFLOW_MOE_BLOCKS=${OURS_BLOCKS:-2}
                 COORDFLOW_MOE_DEBUG=${DEBUG:-1} COORDFLOW_EXPERT_DEBUG=${DEBUG:-1})
           [ "${OURS_TPEP:-0}" = 1 ] && envs+=(COORDFLOW_VLLM_MODE=coordflow COORDFLOW_TPEP=1)
           flags="" ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
[ "${NUMA_BIND:-0}" = 1 ] && envs+=(COORDFLOW_NUMA_AFFINITY=1)
case $wl in
  offline|online|check) len=8192 ;;
  fixed) len=10240 ;;                    # 8192-token prompts plus their salt and output
  long|conc|longbench) len=32768 ;;
  *) echo "unknown workload $wl"; exit 2 ;;
esac
len=${MAXLEN:-$len}
O=$OUT/moe_offload; mkdir -p "$O"
tag=${TAG:-${arm}_${wl}}
echo "=== $tag: ${envs[*]} | $flags"
wait_gpus_idle
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES=$GPUS
# PYSPY=path: the server runs under py-spy (raw collapsed stacks, every subprocess; PYSPY_IDLE=1 also
# samples threads that wait; PYSPY_NATIVE=1 adds C/CUDA frames; PYSPY_RATE samples/s); ptrace_scope=1
# only lets py-spy sample its children
SPY=(); [ -n "${PYSPY:-}" ] && SPY=("${PYSPY_BIN:-py-spy}" record
  --subprocesses --rate "${PYSPY_RATE:-50}" --format raw -o "$PYSPY" $([ "${PYSPY_IDLE:-0}" = 1 ] && echo --idle)
  $([ "${PYSPY_NATIVE:-0}" = 1 ] && echo --native) --)
env HF_HUB_OFFLINE=${OFFLINE:-1} "${envs[@]}" setsid "${SPY[@]}" "$VLLM_BIN/vllm" serve "$M" --port "$PORT" \
  --tensor-parallel-size ${TP:-4} $([ "${EP:-1}" = 1 ] && echo --enable-expert-parallel) --max-num-seqs 256 --max-model-len $len \
  --gpu-memory-utilization 0.9 --no-enable-prefix-caching $flags \
  > "$O/$tag.server.log" 2>&1 &
pid=$!; ok=0
for _ in $(seq 1 180); do curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 5; done
bench() {   # name, extra args...
  local name=$1; shift
  "$VLLM_BIN/vllm" bench serve --model "$M" --port "$PORT" --ignore-eos --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-detailed \
    --save-result --result-dir "$O" --result-filename "$name.json" "$@" > "$O/$name.txt" 2>&1
  echo "  $name: $(grep -E 'Request throughput|Output token throughput \(|Mean TTFT|P99 TTFT|Mean TPOT|P99 TPOT|Mean E2EL|P99 E2EL' "$O/$name.txt" | tr -s ' ' | sed 's/ (ms)//; s/(tok\/s)//; s/(req\/s)//' | tr '\n' ';')"
}
LONG="--dataset-name random --random-input-len 19000 --random-range-ratio 0.58"
if [ $ok = 1 ]; then
  case $wl in
    offline) bench "${tag}_b${BATCH:-256}" --dataset-name custom --dataset-path "$SHAREGPT_FIRST" --skip-chat-template \
               --custom-output-len "${OUTLEN:-4096}" --num-prompts "${BATCH:-256}" --max-concurrency "${BATCH:-256}" --request-rate inf ;;
    online)  for r in ${RATES:-5 10 20 40}; do
               bench "${tag}_r$r" --dataset-name sharegpt --dataset-path "$SHAREGPT" --num-prompts 1000 --num-warmups 10 --request-rate "$r"
             done ;;
    long)    for r in ${RATES:-0.2 0.3}; do
               n=$(python3 -c "print(max(40, round($r * 300)))")
               bench "${tag}_r$r" $LONG --random-output-len 256 --num-prompts "$n" --num-warmups 2 --request-rate "$r"
             done ;;
    longbench) for r in ${RATES:-0.5 1}; do
               bench "${tag}_r$r" --dataset-name custom --dataset-path "${LONGBENCH:-$OUT/datasets/longbench_$(basename "$M").jsonl}" \
                 --custom-output-len -1 --skip-chat-template --num-prompts "${NPROMPTS:-300}" --num-warmups 4 --request-rate "$r"
             done ;;
    fixed)   W="$O/${tag}_fixed.txt"; FB=("$VLLM_BIN/python" "$COORDFLOW_HOME/reproduce/tools/fixed_batch.py" --port "$PORT" --model "$M")
             : > "$W"                     # LENS="2048 4096 ...": each length in turn on this server, outputs <tag>_p<len>_*
             for L in ${LENS:-${LEN:-8192}}; do
               sfx=""; [ -n "${LENS:-}" ] && sfx="_p$L"
               P8="$FIXED_DIR/$(basename "$M")_$L.jsonl"
               "${FB[@]}" --prompts "$P8" --batch "${BATCH:-8}" --output 1 --reps 1 --name "warm$sfx" >> "$W" 2>&1
               "${FB[@]}" --prompts "$P8" --batch "${BATCH:-8}" --output 1 --reps "${REPS:-3}" --seed 1 --name "prefill$sfx" \
                 --out "$O/${tag}${sfx}_prefill.json" >> "$W" 2>&1
             done
             [ "${DBATCH:-64}" = 0 ] || "${FB[@]}" --random-len 1024 --batch "${DBATCH:-64}" --output 256 --reps 1 --name decode \
               --out "$O/${tag}_decode.json" >> "$W" 2>&1
             grep -v "^\[window\]" "$W" | sed 's/^/  /' ;;
    check)   "$VLLM_BIN/python" "$COORDFLOW_HOME/integrations/vllm/check_expert.py" --port "$PORT" --model "$M" \
               --corpus "$CORPUS" \
               --out "$O/${tag}_check.json" 2>&1 | tail -1 | sed 's/^/  /' ;;
    conc)    for c in ${CONCS:-1 4}; do
               bench "${tag}_c$c" $LONG --random-output-len 64 --num-prompts $((c * 6 > 12 ? c * 6 : 12)) --max-concurrency "$c" --request-rate inf
             done ;;
  esac
  # proof that each design ran: per-step expert loads, pacer releases, pushed-combine calls
  grep -o "\[coordflow-moe\] eager.*" "$O/$tag.server.log" | tail -1 | cut -c1-200 | sed 's/^/  /'
  grep -o "\[coordflow-expert\] [0-9]* eager forwards.*" "$O/$tag.server.log" | tail -1 | cut -c1-400 | sed 's/^/  /'
  grep -o "\[coordflow-vllm\] TP+EP pushed combine.*" "$O/$tag.server.log" | tail -1 | sed 's/^/  /'
else
  echo "  did not start: $(grep -E 'Error' "$O/$tag.server.log" | grep -v KeyError | tail -3 | cut -c1-300)"
fi
stop_server $pid
