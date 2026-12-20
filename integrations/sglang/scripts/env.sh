# Machine-specific settings for the SGLang experiments. Override any of them in the environment.
: "${COORDFLOW_HOME:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"   # the coordflow checkout
: "${SGL_BIN:=$(dirname "$(command -v python)")}"     # bin/ of the environment with sglang 0.5.18
: "${CLIENT_BIN:=$SGL_BIN}"                           # bin/ of an environment with aiohttp (session client)
: "${HF_HOME:=$HOME/.cache/huggingface}"
: "${OUT:=$PWD/coordflow_results}"                       # logs, perf dumps, outputs
: "${PORT:=8100}"
# LTX-2.3: a local directory whose name contains "ltx-2.3", with the dev checkpoint, the distilled
# LoRA, the upsampler and gemma-3-12b (see README); SGLang loads it through an overlay repo.
: "${LTX_MODEL:=$HOME/models/ltx-2.3}"
: "${LTX_OVERLAY_REV:=e0cc94f279ec16bb87c230134d40319f6ce40c5e}"
: "${FLUX_MODEL:=black-forest-labs/FLUX.1-dev}"
: "${CORPUS:=$OUT/prompts_long.jsonl}"                # python reproduce/tools/make_corpus.py --out $CORPUS
# the SGLang env (torch 2.13) and the vLLM env (torch 2.11) are both py310/cu130 and would share one torch extension
# build directory: alternating them rebuilds coordflow_ext, and a run killed mid-build leaves a lock every later run waits on
: "${TORCH_EXTENSIONS_DIR:=$HOME/.cache/torch_extensions_sgl}"
export COORDFLOW_HOME SGL_BIN CLIENT_BIN HF_HOME OUT PORT LTX_MODEL FLUX_MODEL CORPUS TORCH_EXTENSIONS_DIR
export PYTHONPATH="$COORDFLOW_HOME/integrations/sglang:$COORDFLOW_HOME${PYTHONPATH:+:$PYTHONPATH}"
# COORDFLOW_MEASURE=1: the CUDA driver's launch-queue waits sleep instead of spinning (reproduce/tools/yield_sleep.c),
# as CU_CTX_SCHED_BLOCKING_SYNC does for synchronizations, so thread CPU time is the method's work
if [ "${COORDFLOW_MEASURE:-0}" = 1 ]; then
  [ -f "$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so" ] || gcc -O2 -shared -fPIC -o "$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so" "$COORDFLOW_HOME/reproduce/tools/yield_sleep.c" -ldl
  export LD_PRELOAD="$COORDFLOW_HOME/reproduce/tools/libyield_sleep.so${LD_PRELOAD:+:$LD_PRELOAD}"
  # and coordflow/measure.py loads reproduce/tools/libgpu_idle.so, the GPU idle sampler (reproduce/tools/gpu_idle.c)
  [ -f "$COORDFLOW_HOME/reproduce/tools/libgpu_idle.so" ] || gcc -O2 -shared -fPIC -o "$COORDFLOW_HOME/reproduce/tools/libgpu_idle.so" "$COORDFLOW_HOME/reproduce/tools/gpu_idle.c" -ldl -lpthread
fi
# NCCL on PCIe without NVLink stages P2P through host shared memory by default; COORDFLOW_NCCL_P2P=1
# makes it use P2P (NCCL_P2P_LEVEL=SYS). It changes every arm's collectives -- keep it the same
# across a comparison and report it.
if [ "${COORDFLOW_NCCL_P2P:-0}" = 1 ]; then export NCCL_P2P_LEVEL=SYS; fi
mkdir -p "$OUT"
# Fail rather than measure next to someone else's (or a stale) GPU job or server.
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
