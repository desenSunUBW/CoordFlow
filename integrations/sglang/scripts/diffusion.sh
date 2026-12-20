#!/bin/bash
# Diffusion weight offloading: per denoising step time, ours vs ChunkFlow vs SGLang layerwise.
#
#   scripts/diffusion.sh MODEL ARM [BATCH]
#     MODEL  flux : FLUX.1-dev 1024x1024, 2 GPUs, Ulysses 2 (ChunkFlow's configuration)
#            ltx  : LTX-2.3 W x H x FRAMES (1536x768x121), 4 GPUs, Ulysses 4, one-stage "stage-2 equivalent"
#     ARM    layerwise | chunkflow | ours | none (no offload)
#     BATCH  FLUX batch (4 or 8; ChunkFlow's points), 1 for LTX
#   Env: STEPS (default 4: only the per-step median matters), NG (GPUs), GPUS (CUDA_VISIBLE_DEVICES).
# Reports the median step (step 0 excluded) and, with offload, the copy/wait/attention breakdown.
set -u
source "$(dirname "$0")/env.sh"
model=$1; arm=$2; b=${3:-1}
LW="--dit-layerwise-offload true --dit-offload-prefetch-size 0"
case $arm in
  none)      envs=(); flags=() ;;
  layerwise) envs=(COORDFLOW_DIT_TIMING=1); flags=($LW) ;;
  chunkflow) envs=(COORDFLOW_DIT_TIMING=1 COORDFLOW_DIT=chunkflow); flags=($LW) ;;
  # ours, every design that applies: link schedule (two-way exclusion, gap-sized batches, byte
  # lookahead) for the weight copies + the Ulysses exchange on the copy engine, source-pipelined
  ours)      envs=(COORDFLOW_DIT_TIMING=1 COORDFLOW_DIT=ours COORDFLOW_ULYSSES=1); flags=($LW) ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
case $model in
  flux)
    NG=${NG:-2}; export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
    args=(--model-path "$FLUX_MODEL" --height 1024 --width 1024
          --prompt "A cinematic photo of a red fox standing in a snowy pine forest at dawn, highly detailed")
    envs+=(COORDFLOW_DIT_BATCH_ANY=1) ;;
  ltx)
    NG=${NG:-4}; export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
    export SGLANG_DIFFUSION_MODEL_OVERLAY_REGISTRY="{\"$LTX_MODEL\": {\"overlay_repo_id\": \"MickJ/LTX-2.3-overlay\", \"overlay_revision\": \"$LTX_OVERLAY_REV\"}}"
    args=(--model-path "$LTX_MODEL" --height "${H:-768}" --width "${W:-1536}" --num-frames "${FRAMES:-121}" --guidance-scale 1.0
          --text-encoder-cpu-offload true --vae-cpu-offload ${LTX_VAE_CPU:-false}
          --prompt "A red fox walks through a snowy pine forest at dawn, cinematic, highly detailed")
    # LTX_VAE_CPU=true: the VAE decodes on the CPU (10 min per run on 8xA100); it runs after the last denoising
    # step, so the metric (the median step) does not depend on where it runs
    envs+=(COORDFLOW_LTX_STAGE2_LIKE=1) ;;
  *) echo "unknown model $model"; exit 2 ;;
esac
tag=${TAG:-${model}_${arm}_b$b}
O=$OUT/diffusion; mkdir -p "$O/img"
echo "=== $tag: ${envs[*]} | ${flags[*]}"
wait_gpus_idle
# PORT_BASE: this run's ports (two runs at once, one per socket); NUMA_BIND=1: every process on the CPUs of its
# GPUs' NUMA node, so the pinned offloaded weights are first touched there (as kv_sessions.sh)
[ -n "${PORT_BASE:-}" ] && flags+=(--master-port "$PORT_BASE" --scheduler-port $((PORT_BASE + 10)) --port $((PORT_BASE + 20)))
BIND=()
if [ "${NUMA_BIND:-0}" = 1 ]; then
  g=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f')
  node=$(cat /sys/bus/pci/devices/$(ls /sys/bus/pci/devices | grep -i "${g: -12}" | head -1)/numa_node)
  BIND=(taskset -c "$(cat /sys/devices/system/node/node$node/cpulist)")
  echo "  NUMA: GPUs $CUDA_VISIBLE_DEVICES on node $node"
fi
env "${envs[@]}" HF_HUB_OFFLINE=${OFFLINE:-1} timeout 1800 "${BIND[@]}" "$SGL_BIN/sglang" generate "${args[@]}" \
  --num-gpus "$NG" --ulysses-degree "$NG" --num-inference-steps "${STEPS:-4}" \
  --num-outputs-per-prompt "$b" --seed 42 --warmup-mode request \
  --output-path "$O/img" --output-file-name "$tag" --perf-dump-path "$O/$tag.perf.json" \
  "${flags[@]}" > "$O/$tag.log" 2>&1
echo "  exit $?"
COORDFLOW_DIT_OUT=$O "$SGL_BIN/python" "$COORDFLOW_HOME/integrations/sglang/step_time.py" "$tag"
"$SGL_BIN/python" "$COORDFLOW_HOME/integrations/sglang/timing_report.py" "$O/$tag.log" | sed 's/^/  /'
