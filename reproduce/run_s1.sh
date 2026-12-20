#!/bin/bash
# S1, diffusion weight loading (SGLang diffusion, layerwise offload of the DiT weights, Ulysses 4 on 4 GPUs).
#   arms: layerwise (SGLang's layerwise offload), chunkflow (ChunkFlow's chunked prefetch), ours
#   FLUX.1-dev 1024x1024 at batch 4 / 8 / 16 (ours FILL 0.8); LTX-2.3 121 frames at 768x512, 1280x704, 1536x768
#   4 denoising steps, the metric is the median step with step 0 excluded; 2 reps; NCCL as its default
#   (SHM staging, no COORDFLOW_NCCL_P2P): with weights offloaded, P2P starves the weight copies and every
#   baseline is slower with it
#   ablation (FLUX b8): L0 = the e2e layerwise cell, L1 +D1, L2 +D2, L3 +D3 (= ours), plus the
#   CE-only concurrent reference (ab1_*_L0)
#
#   bash reproduce/run_s1.sh [e2e] [ablation]          (default: both)
#   results: $OUT/diffusion/s1_<cfg>_<arm>_r<rep>.perf.json, ab1_flux_b8_L<i>_r<rep>.perf.json
source "$(dirname "$0")/common.sh"
need SGL_BIN
parts=${*:-e2e ablation}
freeze s1
FLUX=(HF_HOME=$FLUX_HF_HOME NG=4 GPUS=0,1,2,3)
LTX=(HF_HOME=$HF_HOME LTX_MODEL=$LTX_MODEL)
need_file "$LTX_MODEL" "LTX-2.3 model directory"

if [[ " $parts " == *" e2e "* ]]; then
  for rep in 1 2; do
    for arm in layerwise chunkflow ours; do
      fill=(); [ $arm = ours ] && fill=(COORDFLOW_DIT_FILL=0.8)
      for b in 4 8 16; do
        run "${FLUX[@]}" "${fill[@]}" TAG=s1_flux_b${b}_${arm}_r$rep bash $D/diffusion.sh flux $arm $b
      done
      for res in 768x512 1280x704 1536x768; do
        run "${LTX[@]}" W=${res%x*} H=${res#*x} TAG=s1_ltx_${res}_${arm}_r$rep bash $D/diffusion.sh ltx $arm 1
      done
    done
  done
  echo S1_E2E_DONE
fi

if [[ " $parts " == *" ablation "* ]]; then
  # L0 here is the CE-only concurrent reference; the ladder's L0 is the e2e layerwise cell
  S1L0=(COORDFLOW_DIT_EXCL=0 COORDFLOW_DIT_PACE=0 COORDFLOW_DIT_LOOKAHEAD=0 COORDFLOW_ULYSSES_SCHED=concurrent COORDFLOW_ULYSSES_MODE=groups COORDFLOW_ULYSSES_GROUPS=1)
  S1L1=(COORDFLOW_DIT_PACE=0 COORDFLOW_DIT_LOOKAHEAD=0 COORDFLOW_ULYSSES_MODE=groups COORDFLOW_ULYSSES_GROUPS=1)
  S1L2=(COORDFLOW_ULYSSES_MODE=groups COORDFLOW_ULYSSES_GROUPS=1)
  S1L3=()
  for rep in 1 2; do
    for L in 0 1 2 3; do
      eval "x=(\"\${S1L$L[@]}\")"
      run "${x[@]}" "${FLUX[@]}" COORDFLOW_DIT_FILL=0.8 TAG=ab1_flux_b8_L${L}_r$rep bash $D/diffusion.sh flux ours 8
    done
  done
  echo S1_ABLATION_DONE
fi
