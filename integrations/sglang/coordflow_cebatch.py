"""One cudaMemcpyBatchAsync for a whole batch of host<->GPU copies (copy engine, no SMs,
one host call instead of one per stretch). Built on first use with load_inline."""
import os

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

void batch_copy(torch::Tensor dsts, torch::Tensor srcs, torch::Tensor sizes, int64_t stream_ptr) {
  TORCH_CHECK(dsts.is_cpu() && srcs.is_cpu() && sizes.is_cpu(), "pointer arrays live on the host");
  size_t n = dsts.numel();
  if (n == 0) return;
  cudaMemcpyAttributes attr;
  memset(&attr, 0, sizeof(attr));
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
  size_t idx = 0;
  C10_CUDA_CHECK(cudaMemcpyBatchAsync(
      reinterpret_cast<void* const*>(dsts.data_ptr<int64_t>()),
      reinterpret_cast<const void* const*>(srcs.data_ptr<int64_t>()),
      reinterpret_cast<const size_t*>(sizes.data_ptr<int64_t>()),
      n, &attr, &idx, 1, reinterpret_cast<cudaStream_t>(stream_ptr)));
}
"""
_mod = [None]


def _cuda_home():
    """A toolkit with cudaMemcpyBatchAsync (CUDA >= 12.8): COORDFLOW_CUDA_HOME, else the Python
    environment's own toolkit (pip/conda nvidia packages put nvcc under sys.prefix), else
    torch's choice. CUDA_HOME in the server's environment would also redirect the JIT builds
    of FlashInfer & co., so it is set for this build only."""
    import sys
    h = os.environ.get("COORDFLOW_CUDA_HOME")
    if h:
        return h
    if os.path.exists(os.path.join(sys.prefix, "bin", "nvcc")):
        return sys.prefix
    return None


def ext():
    if _mod[0] is None:
        import torch.utils.cpp_extension as ce
        old, home = ce.CUDA_HOME, _cuda_home()  # read once at import; the env var alone does nothing
        if home:
            ce.CUDA_HOME = home
        try:
            _mod[0] = _load()
        finally:
            ce.CUDA_HOME = old
    return _mod[0]


def _load():
    return load_inline("coordflow_cebatch", cpp_sources="void batch_copy(torch::Tensor, torch::Tensor, torch::Tensor, int64_t);",
                              cuda_sources=_SRC, functions=["batch_copy"], verbose=False,
                              extra_cuda_cflags=["-O2"])


def copy(dst_ptrs, src_ptrs, sizes, stream):
    """dst_ptrs/src_ptrs/sizes: int64 numpy arrays; enqueued on `stream`."""
    ext().batch_copy(torch.from_numpy(np.ascontiguousarray(dst_ptrs, dtype=np.int64)),
                     torch.from_numpy(np.ascontiguousarray(src_ptrs, dtype=np.int64)),
                     torch.from_numpy(np.ascontiguousarray(sizes, dtype=np.int64)),
                     stream.cuda_stream)


if __name__ == "__main__":                       # build + self-test: host -> GPU stretches
    h = torch.arange(1 << 22, dtype=torch.float32).pin_memory()
    d = torch.zeros(1 << 22, dtype=torch.float32, device="cuda")
    runs = [(0, 1000, 5000), (100000, 0, 777), (2000000, 3000000, 65536)]
    es = 4
    dst = np.array([d.data_ptr() + b * es for a, b, n in runs], dtype=np.int64)
    src = np.array([h.data_ptr() + a * es for a, b, n in runs], dtype=np.int64)
    sz = np.array([n * es for a, b, n in runs], dtype=np.int64)
    st = torch.cuda.Stream()
    copy(dst, src, sz, st)
    st.synchronize()
    ok = all(torch.equal(d[b:b + n].cpu(), h[a:a + n]) for a, b, n in runs)
    print("batch_copy self-test", "PASS" if ok else "FAIL")
