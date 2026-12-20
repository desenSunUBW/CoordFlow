# Shared settings and helpers for reproduce/run_*.sh (sourced). Set any variable beforehand to override it.
#
#   OUT        results root: every scenario writes $OUT/<diffusion|moe_offload|kv|eplb|moe_exchange|measure>
#   HF_HOME    Hugging Face cache with the LLMs (and LTX-2.3's text encoder); FLUX_HF_HOME for FLUX.1-dev
#   LTX_MODEL  the local LTX-2.3 directory (integrations/sglang/README.md)
#   VLLM_BIN   bin/ of the vLLM 0.23 environment (S2, S4, S5, and the S3 session client)
#   SGL_BIN    bin/ of the SGLang 0.5.18 environment (S1, S3)
#   CLIENT_BIN bin/ of an environment with aiohttp for S3's session client (default: VLLM_BIN)
#   SHAREGPT   ShareGPT_V3_unfiltered_cleaned_split.json (eplb.sh / moe_offload.sh look in $OUT otherwise)
#   FIXED_DIR  fixed-length prompts for the fixed-batch runs (make_longbench.py --exact)
#   DRY=1      print every command instead of running it
#   FREEZE=1   (default) run from a frozen copy of the checkout, $OUT/code/<script>_<time>, so editing the
#              repo cannot change runs that are still queued; FREEZE=0 runs from the checkout itself
#   WAIT_IDLE  (default 1) before each run, wait until no process holds a GPU, then QUIET_MIN more idle
#              minutes if someone else's job was seen (its next phase may follow); MIN_FREE_GB of free RAM
#   CALIBRATE=1  measure capacity on this machine and set the rates as the paper did; default: the
#              paper's rates (the capacities measured on the original 4x RTX 6000 Ada box)
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${COORDFLOW_HOME:=$(cd "$EXP/.." && pwd)}"
: "${OUT:=$PWD/coordflow_results}"
: "${HF_HOME:=$HOME/.cache/huggingface}"
: "${FLUX_HF_HOME:=$HF_HOME}"
: "${LTX_MODEL:=$HOME/models/ltx-2.3}"
: "${SHAREGPT:=$OUT/datasets/ShareGPT_V3_unfiltered_cleaned_split.json}"
: "${FIXED_DIR:=$OUT/datasets/longbench_fixed}"
: "${DRY:=0}" "${FREEZE:=1}" "${WAIT_IDLE:=1}" "${QUIET_MIN:=10}" "${MIN_FREE_GB:=0}" "${CALIBRATE:=0}"
export OUT HF_HOME LTX_MODEL SHAREGPT FIXED_DIR OFFLINE=${OFFLINE:-1}
[ -n "${VLLM_BIN:-}" ] && export VLLM_BIN && export CLIENT_BIN=${CLIENT_BIN:-$VLLM_BIN}
[ -n "${SGL_BIN:-}" ] && export SGL_BIN
mkdir -p "$OUT"

QWEN3=Qwen/Qwen3-30B-A3B OLMOE=allenai/OLMoE-1B-7B-0924
QWEN32=Qwen/Qwen3-32B CODELLAMA=codellama/CodeLlama-34b-Instruct-hf

need() {   # need VAR... : stop with a message if a setting is missing
  for v in "$@"; do [ -n "${!v:-}" ] || { echo "set $v (see reproduce/common.sh)"; exit 2; }; done
}
need_file() {   # need_file PATH WHAT : stop if an input file is missing
  [ "$DRY" = 1 ] || [ -e "$1" ] || { echo "missing $2: $1 (bash reproduce/prepare_data.sh builds it)"; exit 2; }
}

# The code the runs use: a frozen copy (FREEZE=1) or the checkout. V and D are the script directories.
freeze() {
  local name=$1 sn
  if [ "$FREEZE" = 1 ] && [ "$DRY" != 1 ]; then
    sn=$OUT/code/${name}_$(date -u +%Y%m%d_%H%M%S); mkdir -p "$sn"
    rsync -a --exclude=.git --exclude=__pycache__ --exclude='*.so' "$COORDFLOW_HOME/" "$sn/coordflow/"
    { echo "frozen for $name, $(date -u +%FT%TZ)"; echo "HEAD $(git -C "$COORDFLOW_HOME" rev-parse HEAD 2>/dev/null)"
      git -C "$COORDFLOW_HOME" status --short 2>/dev/null; } > "$sn/MANIFEST.txt"
    git -C "$COORDFLOW_HOME" diff > "$sn/uncommitted.diff" 2>/dev/null
    R=$sn/coordflow
  else
    R=$COORDFLOW_HOME
  fi
  V=$R/integrations/vllm/scripts D=$R/integrations/sglang/scripts
  MR="python3 $R/reproduce/tools/measure_report.py" FR="python3 $R/integrations/sglang/fwd_report.py"
  echo "code: $R"
}

waitfree() {
  [ "$WAIT_IDLE" = 1 ] && [ "$DRY" != 1 ] || return 0
  local other=0 quiet=0 pids p u
  while :; do
    pids=$(nvidia-smi ${GPUS:+-i $GPUS} --query-compute-apps=pid --format=csv,noheader | tr -d ' ')
    if [ -n "$pids" ]; then
      for p in $pids; do u=$(ps -o user= -p "$p" 2>/dev/null); [ -n "$u" ] && [ "$u" != "$USER" ] && other=1; done
      quiet=0
    elif [ $other = 0 ] || [ $quiet -ge "$QUIET_MIN" ]; then break
    else quiet=$((quiet + 1)); fi
    sleep 60
  done
  until [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge "$MIN_FREE_GB" ]; do sleep 120; done
  sleep 20
}

# run [VAR=value ...] script args : one server run, after the GPUs are free (DRY=1: print it)
run() {
  if [ "$DRY" = 1 ]; then echo "+ $*"; return 0; fi
  waitfree
  env "$@"
}

# Capacity and rates, as the paper set them.
cap() {    # bench output -> its request throughput (req/s), empty if none
  python3 -c "import re,sys; print(re.search(r'Request throughput \(req/s\):\s+([\d.]+)', open(sys.argv[1]).read()).group(1))" "$1" 2>/dev/null
}
fr() {     # capacity f1 f2 ... -> the rates capacity x f
  python3 -c "import sys; c=float(sys.argv[1]); print(' '.join(f'{c*float(f):.2f}' for f in sys.argv[2:]))" "$@"
}
nreq() {   # capacity seconds -> requests for ~seconds at 0.7 x capacity, at least 100
  python3 -c "import sys; print(max(100, round(float(sys.argv[1]) * 0.7 * float(sys.argv[2]))))" "$1" "$2"
}
