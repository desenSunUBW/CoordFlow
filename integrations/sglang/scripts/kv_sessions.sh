#!/bin/bash
# KV-cache offloading under multi-turn sessions in SGLang HiCache: SGLang, Strata (OSDI'26), ours.
#
#   scripts/kv_sessions.sh ARM [WORKLOAD]
#     ARM  sglang : HiCache as before Strata -- direct I/O (cudaMemcpy per page), layer_first host layout
#          strata : HiCache with Strata's GPU-assisted I/O (kernel io, page_first); SGLang 0.5.18's default
#          ours   : every design that applies -- loads at full speed when a forward's collectives
#                   are light, sliced into the measured gaps between heavy ones (prefill chunks),
#                   per-layer deadlines, stores deferred to the gaps, the heavy tensor-parallel
#                   collectives gated against host transfers, batched copy-engine copies
#                   (cudaMemcpyBatchAsync), layer_first host layout
#     WORKLOAD
#          synthetic : SESSIONS (32) x CONTEXT (30000) tokens of corpus text, TURNS (300) at RATE (8) turns/s
#          loogle    : the S3 workload (2026-10-23): Strata's LooGLE (make_sessions.py loogle --max-tokens
#                      38000; SESSIONS_FILE, default $OUT/datasets/sessions_loogle_<model>.jsonl) -- every
#                      request is one document (22.8K tokens mean) and one of its questions, independent of
#                      the others, generating the reference answer's length (~15 tokens), as in Strata's
#                      evaluation; SESSIONS (40 Qwen3-32B / 54 CodeLlama: ~2.4x the GPU KV pool, below the
#                      host pool) documents asked at random, a document whose questions run out replaced by
#                      the next (a full prefill); CYCLE=1: asked them again instead (session_bench --cycle:
#                      the documents are the whole working set, as sglong's sessions). TURNS (300) at each
#                      of RATES, REPS (2), salted
#          sharegpt30k: real ShareGPT turns joined in file order into
#                      long chats (make_sessions.py sharegpt --prefix-tokens 30000 --max-tokens 40000
#                      --max-output 1024; SESSIONS_FILE, default $OUT/datasets/sessions_sharegpt30k_<model>.jsonl):
#                      a session's first turn carries >= 30000 tokens of earlier turns, so every request's
#                      input is 30K+; then real user turns with their original reply lengths until 40000
#                      tokens, when the slot takes a new session (a full prefill). SESSIONS (28 Qwen3-32B /
#                      36 CodeLlama: ~2.5x the GPU KV pool, below the host pool) slots, TURNS (300) at each
#                      of RATES, REPS (2), salted
#          sgmix     : sglong's ShareGPT sessions with the link contended --
#                      every turn adds GROW (2048) tokens (a pasted document: its prefill's TP all-reduces
#                      and its write-back share the link with other sessions' reloads), and a session
#                      whose next turn would pass MAXCTX (36000) tokens is replaced by a new CONTEXT
#                      (24000)-token one (a full prefill and write-back). Sessions as sglong
#          sglong    : long-context sessions built from ShareGPT chat text (SG_CORPUS, default
#                      $OUT/datasets/corpus_sharegpt.jsonl: make_corpus.py --sharegpt): SESSIONS
#                      slots of CONTEXT tokens, every measured turn returns to one (no new sessions),
#                      adds GROW (150) tokens and generates OUTLEN (16), so its whole history is read
#                      back from host memory when it was evicted -- the PCIe-bound regime. Contexts and
#                      turns are cut by the model's tokenizer (ShareGPT's chars per token range 1.8-4.8).
#                      Both models: CONTEXT 30000-token histories (the same reload per turn); Qwen3-32B
#                      32 sessions, CodeLlama 42 -- ~2.4x the GPU KV pool (395K / 522K tokens), below the
#                      host pool. CodeLlama's config caps positions at 16384 (rope theta 1e6, which the
#                      CodeLlama paper extrapolates to 100K): run it with CTX=40960, which sets
#                      SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1. TURNS (300) at each of RATES, REPS (2),
#                      salted
#          sharegpt  : real long conversations (integrations/vllm/make_sessions.py --min-tokens 4000;
#                      SESSIONS_FILE, default $OUT/datasets/sessions_sharegpt_<model>.jsonl), a pool of
#                      SESSIONS (200) slots, each already in progress at a random turn (--resume)
#          longbench : one document per session, its question and 3 more (SESSIONS 100)
#          long      : long sessions -- LongBench question answering over long documents (narrativeqa,
#                      musique, hotpotqa, triviaqa; at least 16K tokens, cut to the model's context),
#                      each document with 32 questions, each generating its reference answer's length
#                      (make_sessions.py longbench --tasks narrativeqa,musique,hotpotqa,triviaqa
#                      --min-tokens 16000 --followups 31 --output-len answer --max-tokens 30000 (15000
#                      for CodeLlama); SESSIONS_FILE, default $OUT/datasets/sessions_longbench_long_<model>.jsonl;
#                      the _maxlen files have LongBench's generation caps), SESSIONS (50) slots
#                      resumed mid-session
#                      sharegpt/longbench: TURNS (600 / 200) at each of RATES turns/s, REPS (2) each,
#                      one server; each run's sessions are salted, so no run hits another's cache
#          check     : host-reload correctness (check_reload_sgl.py on $CORPUS): answers read back
#                      from host memory must equal the GPU-cached ones
#          fixed     : fixed batches (the overhead / bandwidth / wait measurement, COORDFLOW_MEASURE=1;
#                      integrations/sglang/kv_fixed.py): BATCH (16) histories of FIXED_LEN (8192) tokens
#                      come back at once from host memory, REPS (3) times; FLOOR=1: they stay on the
#                      GPU. FIXED_DOCS: the documents (default FIXED_DIR/Qwen3-30B-A3B_<len>.jsonl,
#                      the Qwen3 tokenizer); NO_WARM=1: skip kv_fixed's batch-size warm-up. <tag>_fixed.txt
#                      holds the [window] lines
#   Env: SGL_GRAPH (prefill | all: CUDA graphs off for prefill / prefill and decode, every arm);
#   OUTCAP (session files: at most this many tokens generated per turn);
#   MODEL (Qwen/Qwen3-32B), TP (4), CTX (40960; 16384 for CodeLlama), HICACHE_GB (70 per rank),
#   PAGE (64, the same page size on every arm: at 1 the host pool fragments into single tokens over
#   a server's life), CHUNK (2048, chunked prefill), --enable-mixed-chunk on every arm,
#   COORDFLOW_NCCL_P2P (env.sh), NO_BATCH_COPY (0). Needs integrations/sglang/patches/apply.sh on the SGLang
#   environment: SGLang 0.5.18 calls the CUDA 13 runtime's cudaMemcpyBatchAsync with the 12.x
#   argument list, so the page_first write-back (Strata's) segfaults at page size > 1 unpatched.
# The pool sizes keep the live history at ~2x the GPU KV pool (Qwen3-32B TP4: 395K tokens) and
# below the host pool (70 GB per rank: 1.07M tokens), so returning turns read their K/V back.
set -u
source "$(dirname "$0")/env.sh"
arm=$1; wl=${2:-synthetic}
M=${MODEL:-Qwen/Qwen3-32B}
HC="--enable-hierarchical-cache --hicache-size ${HICACHE_GB:-70} --enable-mixed-chunk"
# SGL_GRAPH (every arm alike): prefill -- the prefill phase runs without CUDA graphs, so its TP
# collectives run eagerly (and COORDFLOW_SGL's leases can gate them); all -- decode too
case ${SGL_GRAPH:-} in
  prefill) HC+=" --cuda-graph-backend-prefill disabled" ;;
  all)     HC+=" --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled" ;;
esac
case $arm in
  sglang) envs=(COORDFLOW_SGL=count); flags="$HC --hicache-io-backend direct --hicache-mem-layout layer_first" ;;
  strata) envs=(COORDFLOW_SGL=count); flags="$HC --hicache-io-backend kernel --hicache-mem-layout page_first" ;;
  ours)   envs=(COORDFLOW_SGL=layerpace COORDFLOW_SGL_CE=1); flags="$HC --hicache-io-backend direct --hicache-mem-layout layer_first" ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
case $wl in
  fixed)     tag=${TAG:-kv_$(basename "$M")_fixed_$arm} ;;
  sglong|sgmix)
             tag=${TAG:-kv_$(basename "$M")_${wl}_$arm}
             SGC=${SG_CORPUS:-$OUT/datasets/corpus_sharegpt.jsonl}
             [ -f "$SGC" ] || { echo "no corpus at $SGC: python $COORDFLOW_HOME/reproduce/tools/make_corpus.py --sharegpt ..."; exit 2; }
             # sessions, context, tokens added per turn, history cap (0: none)
             if [ $wl = sgmix ]; then SGT=(${CONTEXT:-24000} ${GROW:-2048} ${MAXCTX:-36000})
             else SGT=(${CONTEXT:-30000} ${GROW:-150} ${MAXCTX:-0}); fi
             case $(basename "$M") in
               CodeLlama*) SGD=(${SESSIONS:-42} "${SGT[@]}") ;;
               *)          SGD=(${SESSIONS:-32} "${SGT[@]}") ;;
             esac ;;
  synthetic|check)
             tag=${TAG:-kv_${arm}_$([ $wl = check ] && echo check || echo r${RATE:-8})}
             [ -f "$CORPUS" ] || { echo "no corpus at $CORPUS: python $COORDFLOW_HOME/reproduce/tools/make_corpus.py --out $CORPUS"; exit 2; } ;;
  sharegpt|longbench|long|sharegpt30k|loogle)
             tag=${TAG:-kv_$(basename "$M")_${wl}_$arm}
             SF=${SESSIONS_FILE:-$OUT/datasets/sessions_$([ $wl = long ] && echo longbench_long || echo $wl)_$(basename "$M").jsonl}
             [ -f "$SF" ] || { echo "no sessions at $SF: python $COORDFLOW_HOME/integrations/vllm/make_sessions.py $wl ..."; exit 2; }
             case $wl in
               sharegpt) NS=${SESSIONS:-200}; NT=${TURNS:-600}; RES=--resume ;;
               long)     NS=${SESSIONS:-50}; NT=${TURNS:-300}; RES=--resume ;;
               sharegpt30k) case $(basename "$M") in CodeLlama*) NS=${SESSIONS:-36} ;; *) NS=${SESSIONS:-28} ;; esac
                         NT=${TURNS:-300}; RES= ;;
               loogle)   case $(basename "$M") in CodeLlama*) NS=${SESSIONS:-54} ;; *) NS=${SESSIONS:-40} ;; esac
                         NT=${TURNS:-300}; RES=$([ "${CYCLE:-0}" = 1 ] && echo --cycle) ;;
               *)        NS=${SESSIONS:-100}; NT=${TURNS:-200}; RES=$([ "${CYCLE:-0}" = 1 ] && echo --cycle) ;;   # CYCLE=1: as loogle
             esac ;;
  *) echo "unknown workload $wl"; exit 2 ;;
esac
O=$OUT/kv; mkdir -p "$O"
# helper interpreters run without COORDFLOW_MEASURE: its exit report would land in the captured output
SITE=$(env -u COORDFLOW_MEASURE "$SGL_BIN/python" -c "import sglang, os; print(os.path.dirname(sglang.__file__))" 2>/dev/null)
grep -q cuda_memcpy_batch_async_runtime_version "$SITE/kernels/jit/csrc/kvcacheio/staged_write_back.cuh" ||
  { echo "SGLang is not patched: bash $COORDFLOW_HOME/integrations/sglang/patches/apply.sh"; exit 2; }
# NO_BATCH_COPY=1: the page_first write-back's per-page fallback, as every S3 run before the ABI
# patch (2026-10-23) had to use; default 0, Strata's own batched write-back
[ "${NO_BATCH_COPY:-0}" = 1 ] && envs+=(SGLANG_HICACHE_NO_BATCH_COPY=1)
# a context beyond the model's configured positions (CodeLlama: 16384) must be allowed explicitly
mp=$(env -u COORDFLOW_MEASURE "$SGL_BIN/python" -c "import json, sys; from huggingface_hub import hf_hub_download as h; print(json.load(open(h(sys.argv[1], 'config.json')))['max_position_embeddings'])" "$M" 2>/dev/null)
[ -n "$mp" ] && [ "${CTX:-40960}" -gt "$mp" ] && envs+=(SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1)
envs+=(COORDFLOW_SGL_FWDTIME=1 COORDFLOW_SGL_FWDTIME_TAG=$tag COORDFLOW_SGL_FWDTIME_DIR=$O/fwdtime)
echo "=== $tag: ${envs[*]} | $flags | page ${PAGE:-64} | NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-default}"
wait_gpus_idle
# GPUS: run on this subset (one server per socket on a two-socket box); NUMA_BIND=1 pins every server
# process to the CPUs of its GPUs' NUMA node, so the host pool is first touched (and pinned) there.
# Placement is only local while that node has free pages: with zone_reclaim_mode=0 the kernel takes the
# other node's free pages before reclaiming local page cache (check /proc/<pid>/numa_maps)
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES=$GPUS
BIND=()
if [ "${NUMA_BIND:-0}" = 1 ]; then
  g=$(nvidia-smi -i "${GPUS%%,*}" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | sed 's/^0000\(....\)/\1/')
  node=$(cat /sys/bus/pci/devices/$(ls /sys/bus/pci/devices | grep -i "${g: -12}" | head -1)/numa_node)
  BIND=(taskset -c "$(cat /sys/devices/system/node/node$node/cpulist)")
  echo "  NUMA: GPUs ${GPUS:-all} on node $node, CPUs ${BIND[2]}"
fi
# PYSPY=path: the server runs under py-spy (raw collapsed stacks, every subprocess; PYSPY_IDLE=1 also
# samples threads that wait; PYSPY_NATIVE=1 adds C/CUDA frames; PYSPY_RATE samples/s); ptrace_scope=1
# only lets py-spy sample its children
SPY=(); [ -n "${PYSPY:-}" ] && SPY=("${PYSPY_BIN:-py-spy}" record
  --subprocesses --rate "${PYSPY_RATE:-50}" --format raw -o "$PYSPY" $([ "${PYSPY_IDLE:-0}" = 1 ] && echo --idle)
  $([ "${PYSPY_NATIVE:-0}" = 1 ] && echo --native) --)
env PATH="$SGL_BIN:$PATH" HF_HUB_OFFLINE=${OFFLINE:-1} "${envs[@]}" setsid "${BIND[@]}" "${SPY[@]}" "$SGL_BIN/python" -m sglang.launch_server \
  --model-path "$M" --port "$PORT" --tp-size "${TP:-4}" --mem-fraction-static 0.85 \
  --chunked-prefill-size "${CHUNK:-2048}" --context-length "${CTX:-40960}" --page-size "${PAGE:-64}" $flags ${SGL_EXTRA:-} \
  > "$O/$tag.server.log" 2>&1 &
pid=$!; ok=0
for _ in $(seq 1 240); do curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 5; done
# one measured run: its tag, then session_bench's arguments. Prints the forward times of its
# measured window and the host-transfer counters so far (proof that K/V was read back).
measure() {
  local t=$1; shift
  "$CLIENT_BIN/python" "$COORDFLOW_HOME/integrations/vllm/session_bench.py" --port "$PORT" --model "$M" --ranks 1 "$@" \
    --out "$O/$t.json" > "$O/$t.bench.txt" 2>&1
  grep -E "first pass|measured|TTFT|TPOT" "$O/$t.bench.txt" | sed 's/^/    /'
  local secs; secs=$(grep -o "turns ok in [0-9]* s" "$O/$t.bench.txt" | grep -o "[0-9]* s" | cut -d' ' -f1)
  "$SGL_BIN/python" "$COORDFLOW_HOME/integrations/sglang/fwd_report.py" "$O/fwdtime" "$tag" --last "${secs:-0}" | sed 's/^/    /'
  echo "    host loads so far: $(grep -a "\[coordflow-sgl\] load #" "$O/$tag.server.log" | tail -1 |
    grep -o "'load': [0-9]*\|'load_tok': [0-9]*\|load: .*% of [0-9]* s" | tr '\n' ' ')"
}
# GATE=file: start measuring only once it exists (servers started one after the other measure together)
if [ $ok = 1 ] && [ -n "${GATE:-}" ]; then
  echo "  healthy; waiting for $GATE"; while [ ! -e "$GATE" ] && kill -0 $pid 2>/dev/null; do sleep 2; done
fi
if [ $ok = 1 ]; then
  grep -a -o "max_total_num_tokens=[0-9]*" "$O/$tag.server.log" | head -1 | sed 's/^/  GPU KV pool: /'
  if [ $wl = fixed ]; then
    : > "$O/${tag}_fixed.txt"            # LENS="2048 4096 ...": each length in turn on this server, outputs <tag>_p<len>_fixed.json
    nw=${NO_WARM:-0}
    if [ "${ONE_FLOOD:-0}" = all ] && [ -n "${LENS:-}" ]; then   # every length in one client run, one flood per round
      ld=(); for L in $LENS; do ld+=("$L=$FIXED_DIR/Qwen3-30B-A3B_$L.jsonl"); done
      fl=$(( (${FLOOD_TOKENS:-491520} + 8191) / 8192 ))
      echo "-- lengths $LENS, one flood of $fl x 8192 tokens per round" >> "$O/${tag}_fixed.txt"
      "$CLIENT_BIN/python" "$COORDFLOW_HOME/integrations/sglang/kv_fixed.py" --port "$PORT" --model "$M" \
        --lens-docs "${ld[@]}" --flood-docs "$FIXED_DIR/Qwen3-30B-A3B_8192.jsonl" --flood "$fl" \
        --batch "${BATCH:-16}" --reps "${REPS:-3}" $([ -n "${FRESH:-}" ] && echo --fresh "$FRESH") \
        $([ -n "${FRESH_DOCS:-}" ] && echo --fresh-docs "$FRESH_DOCS") $([ -n "${OUTLEN:-}" ] && echo --output "$OUTLEN") \
        --out-prefix "$O/${tag}" >> "$O/${tag}_fixed.txt" 2>&1
    fi
    [ "${ONE_FLOOD:-0}" = all ] && [ -n "${LENS:-}" ] || for L in ${LENS:-${FIXED_LEN:-8192}}; do
      sfx=""; [ -n "${LENS:-}" ] && sfx="_p$L"
      fl=${FLOOD:-60}; [ -n "${FLOOD_TOKENS:-}" ] && fl=$(( (FLOOD_TOKENS + L - 1) / L ))
      [ -n "${LENS:-}" ] && echo "-- length $L, flood $fl" >> "$O/${tag}_fixed.txt"
      "$CLIENT_BIN/python" "$COORDFLOW_HOME/integrations/sglang/kv_fixed.py" --port "$PORT" --model "$M" \
        --docs "${FIXED_DOCS:-$FIXED_DIR/Qwen3-30B-A3B_$L.jsonl}" --batch "${BATCH:-16}" \
        --flood "$fl" --reps "${REPS:-3}" $([ "${FLOOR:-0}" = 1 ] && echo --gpu) \
        $([ -n "${FRESH:-}" ] && echo --fresh "$FRESH") $([ "${ONE_FLOOD:-0}" = 1 ] && echo --one-flood) \
        $([ "$nw" = 1 ] && echo --no-warm) \
        --out "$O/${tag}${sfx}_fixed.json" >> "$O/${tag}_fixed.txt" 2>&1
      nw=1                                 # the batch sizes are warm after the first length
    done
    grep -v "^\[window\]" "$O/${tag}_fixed.txt" | sed 's/^/  /'
    echo "  host loads so far: $(grep -a "\[coordflow-sgl\] load #" "$O/$tag.server.log" | tail -1 |
      grep -o "'load': [0-9]*\|'load_tok': [0-9]*" | tr '\n' ' ')"
  elif [ $wl = check ]; then
    "$CLIENT_BIN/python" "$COORDFLOW_HOME/integrations/sglang/check_reload_sgl.py" --port "$PORT" --model "$M" \
      --corpus "$CORPUS" --log "$O/$tag.server.log" 2>&1 | sed 's/^/  /'
  elif [ $wl = sglong ] || [ $wl = sgmix ]; then
    export HF_HUB_OFFLINE=${OFFLINE:-1}            # the client loads the tokenizer
    for q in ${RATES:-8}; do
      for r in $(seq 1 "${REPS:-2}"); do
        echo "  q$q r$r"
        measure "${tag}_q${q}_r$r" --corpus "$SGC" --sessions "${SGD[0]}" --context "${SGD[1]}" \
          --tokenizer "$M" --grow "${SGD[2]}" --max-context "${SGD[3]}" --output "${OUTLEN:-16}" --turns "${TURNS:-300}" \
          --rate "$q" --new 0 --steady --seed "$r" --salt "q${q}r$r"
      done
    done
  elif [ $wl = synthetic ]; then
    measure "$tag" --corpus "$CORPUS" --sessions "${SESSIONS:-32}" --context "${CONTEXT:-30000}" \
      --turns "${TURNS:-300}" --rate "${RATE:-8}" --new 0 --steady --output 16
  else
    for q in ${RATES:-${RATE:-1}}; do          # one rate, or each of RATES (tags <tag>_q<rate>_r<rep>)
      for r in $(seq $((1 + ${REP0:-0})) $((${REPS:-2} + ${REP0:-0}))); do   # REP0: first rep - 1
        echo "  q$q r$r"
        measure "${tag}_q${q}_r$r" --sessions-file "$SF" --sessions "$NS" --turns "$NT" --rate "$q" \
          --seed "$r" --salt "q${q}r$r" $RES $([ -n "${OUTCAP:-}" ] && echo --output-cap "$OUTCAP")
      done
    done
  fi
else
  echo "  did not start: $(grep -E 'Error' "$O/$tag.server.log" | tail -3 | cut -c1-300)"
fi
stop_server $pid
