"""Raw peer copies and device-side signals, built on first use.

Copies. PyTorch's cross-device ``copy_`` inserts a two-way stream barrier
(the destination's current stream and the source's current stream each wait
on the other). That is right for general code and wrong here: it serializes
the transfer against the compute it is supposed to hide under -- measured 11%
overlap with ``copy_`` against 95% with the raw call. The raw copy carries no
implicit dependency; the backend supplies all ordering explicitly.

The copy is ``cudaMemcpyAsync(..., cudaMemcpyDefault)`` on UVA pointers, not
``cudaMemcpyPeerAsync``: with peer access enabled both take the same DMA path
(25.5 vs 25.1 GB/s measured), but only the former can be captured into a
CUDA graph -- the peer variant invalidates the capture.

Signals. Three one-thread kernels against 64-bit counters in pinned,
device-mapped host memory. The value written or awaited is computed on the
device as ``epoch * a + b``, where ``epoch`` lives in device memory. That is
what makes them graph-safe: ``cuStreamWriteValue``/``cuStreamWaitValue``
bake an immediate into the graph, so every replay would write and await the
value of the capture. One add + write + wait costs about 5 us.
"""
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cstring>

// Raw IPC: [8 x int64 handle words, offset of ptr inside its allocation].
// Opened in the *calling* device's context. torch's IPC rebuild opens the
// handle under the owning device instead, which is fine for DMA (UVA resolves
// it) but leaves kernels on this device with an illegal address.
std::vector<int64_t> ipc_handle(int64_t ptr) {
  CUdeviceptr base; size_t sz;
  TORCH_CHECK(cuMemGetAddressRange(&base, &sz, (CUdeviceptr)ptr) == CUDA_SUCCESS, "cuMemGetAddressRange");
  cudaIpcMemHandle_t h;
  C10_CUDA_CHECK(cudaIpcGetMemHandle(&h, (void*)base));
  std::vector<int64_t> out(9);
  memcpy(out.data(), &h, sizeof(h));
  out[8] = ptr - (int64_t)base;
  return out;
}

std::vector<int64_t> ipc_open(std::vector<int64_t> v) {      // -> {ptr, base}
  cudaIpcMemHandle_t h;
  memcpy(&h, v.data(), sizeof(h));
  void* p = nullptr;
  C10_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  return {(int64_t)p + v[8], (int64_t)p};
}

void ipc_close(int64_t base) { C10_CUDA_CHECK(cudaIpcCloseMemHandle((void*)base)); }

void peer_copy(torch::Tensor dst, torch::Tensor src, int64_t stream_ptr) {
  TORCH_CHECK(dst.is_cuda() && src.is_cuda(), "peer_copy needs CUDA tensors");
  TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(), "peer_copy needs contiguous tensors");
  size_t bytes = src.numel() * src.element_size();
  TORCH_CHECK(bytes == (size_t)(dst.numel() * dst.element_size()), "peer_copy size mismatch");
  if (bytes == 0) return;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
  C10_CUDA_CHECK(cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), bytes, cudaMemcpyDefault, s));
}

void copy_raw(int64_t dst, int64_t src, int64_t nbytes, int64_t stream_ptr) {
  if (nbytes <= 0) return;
  C10_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                                 (size_t)nbytes, cudaMemcpyDefault,
                                 reinterpret_cast<cudaStream_t>(stream_ptr)));
}

__global__ void k_epoch_add(long long* e, long long d) { *e += d; }

__global__ void k_sig_write(volatile unsigned long long* f, const long long* e,
                            long long a, long long b) {
  __threadfence_system();                      // earlier work visible before the flag
  *f = (unsigned long long)((*e) * a + b);
  __threadfence_system();
}

__global__ void k_sig_wait(volatile unsigned long long* f, const long long* e,
                           long long a, long long b) {
  unsigned long long t = (unsigned long long)((*e) * a + b);
  while (*f < t) { __nanosleep(64); }
  __threadfence_system();
}

// ---- push (SM) transport: one kernel writes every destination's bytes into
// that rank's receive slot, then the last block per destination raises the
// destination's flag. Writes only -- no remote reads -- so PCIe ordering of
// posted writes plus a system fence before the flag is all that is needed.
// counters[] are monotonic tickets, never reset, so the kernel is graph-safe.
__global__ void k_push(const char* send, char* const* recv, unsigned long long* const* flags,
                       const long long* jobs, int G, int me, int bpd, unsigned int* counters,
                       const long long* e, long long a, long long b) {
  int d = blockIdx.x / bpd, part = blockIdx.x % bpd;
  long long so = jobs[3 * d], dof = jobs[3 * d + 1], n = jobs[3 * d + 2];
  if (n < 0) return;                       // not this launch's destination: no copy, no flag
  if (n > 0) {
    const char* src = send + so;
    char* dst = recv[d] + dof;
    bool vec = ((so | dof | n) & 15) == 0;
    if (vec) {
      const int4* s4 = reinterpret_cast<const int4*>(src);
      int4* d4 = reinterpret_cast<int4*>(dst);
      long long m = n >> 4;
      for (long long i = (long long)part * blockDim.x + threadIdx.x; i < m; i += (long long)bpd * blockDim.x)
        d4[i] = s4[i];
    } else {
      for (long long i = (long long)part * blockDim.x + threadIdx.x; i < n; i += (long long)bpd * blockDim.x)
        dst[i] = src[i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && d != me) {
    __threadfence_system();
    unsigned int old = atomicAdd(&counters[d], 1u);
    if ((old + 1) % (unsigned int)bpd == 0) {        // last block for this destination
      __threadfence_system();
      volatile unsigned long long* f = flags[d] + me;
      *f = (unsigned long long)((*e) * a + b);
      __threadfence_system();
    }
  }
}

__global__ void k_wait_all(volatile unsigned long long* mine, int G, int me,
                           const long long* e, long long a, long long b) {
  int s = threadIdx.x;
  if (s < G && s != me) {
    unsigned long long t = (unsigned long long)((*e) * a + b);
    while (mine[s] < t) { __nanosleep(32); }
  }
  __threadfence_system();
  __syncthreads();
}

void push(int64_t send, int64_t recv_ptrs, int64_t flag_ptrs, int64_t jobs, int64_t G, int64_t me,
          int64_t bpd, int64_t counters, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr) {
  k_push<<<(int)(G * bpd), 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<const char*>(send), reinterpret_cast<char* const*>(recv_ptrs),
      reinterpret_cast<unsigned long long* const*>(flag_ptrs), reinterpret_cast<const long long*>(jobs),
      (int)G, (int)me, (int)bpd, reinterpret_cast<unsigned int*>(counters),
      reinterpret_cast<const long long*>(epoch), a, b);
  C10_CUDA_CHECK(cudaGetLastError());
}

void wait_all(int64_t mine, int64_t G, int64_t me, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr) {
  k_wait_all<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<unsigned long long*>(mine), (int)G, (int)me,
      reinterpret_cast<const long long*>(epoch), a, b);
  C10_CUDA_CHECK(cudaGetLastError());
}

void epoch_add(int64_t epoch, int64_t d, int64_t stream_ptr) {
  k_epoch_add<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<long long*>(epoch), d);
  C10_CUDA_CHECK(cudaGetLastError());
}

void sig_write(int64_t flag, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr) {
  k_sig_write<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<unsigned long long*>(flag), reinterpret_cast<long long*>(epoch), a, b);
  C10_CUDA_CHECK(cudaGetLastError());
}

void sig_wait(int64_t flag, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr) {
  k_sig_wait<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
      reinterpret_cast<unsigned long long*>(flag), reinterpret_cast<long long*>(epoch), a, b);
  C10_CUDA_CHECK(cudaGetLastError());
}
"""

_DECL = """
#include <vector>
std::vector<int64_t> ipc_handle(int64_t ptr);
std::vector<int64_t> ipc_open(std::vector<int64_t> v);
void ipc_close(int64_t base);
void peer_copy(torch::Tensor dst, torch::Tensor src, int64_t stream_ptr);
void copy_raw(int64_t dst, int64_t src, int64_t nbytes, int64_t stream_ptr);
void epoch_add(int64_t epoch, int64_t d, int64_t stream_ptr);
void sig_write(int64_t flag, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr);
void sig_wait(int64_t flag, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr);
void push(int64_t send, int64_t recv_ptrs, int64_t flag_ptrs, int64_t jobs, int64_t G, int64_t me,
          int64_t bpd, int64_t counters, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr);
void wait_all(int64_t mine, int64_t G, int64_t me, int64_t epoch, int64_t a, int64_t b, int64_t stream_ptr);
"""

_mod = None


def _load():
    global _mod
    if _mod is None:
        # Prefer the nvcc that ships with the active environment (it matches
        # torch's CUDA major version) over a system one.
        envbin = os.path.join(sys.prefix, "bin")
        os.environ["PATH"] = envbin + os.pathsep + os.environ.get("PATH", "")
        _mod = load_inline(
            name="coordflow_ext_v6", cpp_sources=_DECL, cuda_sources=_SRC,
            functions=["peer_copy", "copy_raw", "epoch_add", "sig_write", "sig_wait", "push", "wait_all",
                       "ipc_handle", "ipc_open", "ipc_close"],
            extra_cuda_cflags=["-O2"], extra_ldflags=["-lcuda"], verbose=False)
    return _mod


def peer_copy(dst, src, stream):
    _load().peer_copy(dst, src, stream.cuda_stream)


def copy_raw(dst_ptr, src_ptr, nbytes, stream):
    """Copy to/from a raw device pointer (e.g. peer memory from ipc_open)."""
    _load().copy_raw(int(dst_ptr), int(src_ptr), int(nbytes), stream.cuda_stream)


def epoch_add(epoch, d, stream):
    _load().epoch_add(epoch.data_ptr(), int(d), stream.cuda_stream)


def sig_write(flag_addr, epoch, a, b, stream):
    _load().sig_write(int(flag_addr), epoch.data_ptr(), int(a), int(b), stream.cuda_stream)


def sig_wait(flag_addr, epoch, a, b, stream):
    _load().sig_wait(int(flag_addr), epoch.data_ptr(), int(a), int(b), stream.cuda_stream)


def push(send, recv_ptrs, flag_ptrs, jobs, G, me, bpd, counters, epoch, a, b, stream):
    _load().push(send.data_ptr(), recv_ptrs.data_ptr(), flag_ptrs.data_ptr(), jobs.data_ptr(),
                 int(G), int(me), int(bpd), counters.data_ptr(), epoch.data_ptr(),
                 int(a), int(b), stream.cuda_stream)


def wait_all(mine, G, me, epoch, a, b, stream):
    _load().wait_all(mine.data_ptr(), int(G), int(me), epoch.data_ptr(), int(a), int(b),
                     stream.cuda_stream)


def ipc_handle(t):
    return _load().ipc_handle(t.data_ptr())


def ipc_open(h):
    """-> (pointer usable by kernels on the current device, base to close)."""
    p, base = _load().ipc_open(list(h))
    return p, base


def ipc_close(base):
    _load().ipc_close(int(base))


def build():
    _load()
