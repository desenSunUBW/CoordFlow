# Machine-specific settings for the vLLM experiments. Override any of them in the environment.
: "${COORDFLOW_HOME:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"   # the coordflow checkout
: "${VLLM_BIN:=$(dirname "$(command -v python)")}"    # bin/ of the environment with vllm 0.23
: "${HF_HOME:=$HOME/.cache/huggingface}"
: "${OUT:=$PWD/coordflow_results}"
: "${PORT:=8100}"
: "${SHAREGPT:=$OUT/ShareGPT_V3_unfiltered_cleaned_split.json}"   # anon8231489123/ShareGPT_Vicuna_unfiltered
: "${SHAREGPT_FIRST:=$OUT/sharegpt_first_turn.jsonl}"             # make_sharegpt_first_turn.py
: "${CORPUS:=$OUT/prompts_long.jsonl}"                            # reproduce/tools/make_corpus.py
export COORDFLOW_HOME VLLM_BIN HF_HOME OUT PORT SHAREGPT SHAREGPT_FIRST CORPUS
export PATH="$VLLM_BIN:$PATH"
export PYTHONPATH="$COORDFLOW_HOME:$COORDFLOW_HOME/integrations/vllm:$COORDFLOW_HOME/integrations${PYTHONPATH:+:$PYTHONPATH}"
# COORDFLOW_MEASURE=1: the CUDA driver's launch-queue waits sleep instead of spinning (reproduce/tools/yield_sleep.c),
# as CU_CTX_SCHED_BLOCKING_SYNC does for synchronizations, so thread CPU time is the method's work
if [ "${COORDFLOW_MEASURE:-0}" = 1 ]; then
  [ -f "$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so" ] || gcc -O2 -shared -fPIC -o "$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so" "$COORDFLOW_HOME/reproduce/tools/yield_sleep.c" -ldl
  export LD_PRELOAD="$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so${LD_PRELOAD:+:$LD_PRELOAD}"
  # and coordflow/measure.py loads reproduce/tools/libgpu_idle.so, the GPU idle sampler (reproduce/tools/gpu_idle.c)
  [ -f "$COORDFLOW_HOME/reproduce/tools/libgpu_idle.so" ] || gcc -O2 -shared -fPIC -o "$COORDFLOW_HOME/reproduce/tools/libgpu_idle.so" "$COORDFLOW_HOME/reproduce/tools/gpu_idle.c" -ldl -lpthread
fi
export COORDFLOW_VLLM_MODE=${COORDFLOW_VLLM_MODE:-vllm}    # activates sitecustomize; arms override it
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-SYS}          # P2P on PCIe without NVLink (else SHM staging)
mkdir -p "$OUT"
# Fail rather than measure next to someone else's (or a stale) GPU job or server. GPUS=list: only those GPUs
# (one server per socket of a two-socket box, each with its own PORT, running side by side).
wait_gpus_idle() {
  for _ in $(seq 1 60); do [ "$(nvidia-smi ${GPUS:+-i $GPUS} --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 5; done
  [ "$(nvidia-smi ${GPUS:+-i $GPUS} --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || { echo "  GPUs busy: $(nvidia-smi ${GPUS:+-i $GPUS} --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"; exit 3; }
  if curl -sf "localhost:${PORT:-8100}/health" >/dev/null 2>&1; then echo "  port ${PORT:-8100} already serves"; exit 3; fi
}
# Stop a server started with setsid (pid = its session): its process group, then any of its
# processes that left the group, then wait until the GPUs are free again.
stop_server() {
  local pid=$1
  kill -INT -- -"$pid" 2>/dev/null; sleep 20; kill -9 -- -"$pid" 2>/dev/null
  pkill -9 -u "$(id -u)" -s "$pid" 2>/dev/null
  for _ in $(seq 1 30); do [ "$(nvidia-smi ${GPUS:+-i $GPUS} --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return; sleep 5; done
}
