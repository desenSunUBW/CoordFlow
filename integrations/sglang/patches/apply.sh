#!/bin/bash
# Patches for the SGLang environment (SGL_BIN, see ../scripts/env.sh), applied once:
#   sglang-0.5.18-staged-write-back-no-batch-copy.patch
#     HiCache's staged JIT write-back (kernel io, page_first host layout) copies staging pages to
#     the host with one cudaMemcpyBatchAsync when a page is >= 128 KB (page size > 1 for most
#     models) and segfaults the scheduler under load (stock SGLang 0.5.18, no CoordFlow hooks,
#     Qwen3-32B TP4, page 64, 2026-10-20). With SGLANG_HICACHE_NO_BATCH_COPY=1 it takes the
#     per-page cudaMemcpyAsync fallback already in the file; unset, nothing changes.
#   sglang-0.5.18-staged-write-back-abi.patch
#     the cause of that segfault (2026-10-23): the JIT builds with the system toolkit's headers
#     (CUDA 12.8) but calls the cudaMemcpyBatchAsync of the runtime torch loaded (13.0), whose
#     argument list dropped failIdx, so the stream argument lands one slot off. The argument list is
#     chosen by the version of the runtime that provides the symbol; Strata's batched write-back
#     then works at page size > 1 (kv_sessions.sh NO_BATCH_COPY=0).
# The JIT build cache is keyed by template arguments only, so it is cleared to rebuild.
set -e
SGL_BIN=${SGL_BIN:-$(dirname "$(command -v python)")}
SITE=$("$SGL_BIN/python" -c "import sglang, os; print(os.path.dirname(os.path.dirname(sglang.__file__)))")
HERE=$(cd "$(dirname "$0")" && pwd)
for p in "$HERE"/*.patch; do
  if patch -d "$SITE" -p1 -N --dry-run --silent < "$p" >/dev/null 2>&1; then
    patch -d "$SITE" -p1 -N < "$p"
  else
    echo "already applied (or does not apply): $(basename "$p")"
  fi
done
rm -rf "$HOME"/.cache/sglang/jit/*/sgl_kernel_jit_hicache_staged_*
