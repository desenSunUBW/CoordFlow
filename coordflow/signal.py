"""Cross-process stream signals: 64-bit counters on a pinned, device-mapped
shared host page, written with cuStreamWriteValue64 and awaited with
cuStreamWaitValue64(GEQ).

Why not the alternatives (all measured on the PCIe box this grew up on):

* one-byte NCCL send/recv per sync: correct, but a few hundred microseconds
  per call -- it was the whole loss on small messages;
* interprocess CUDA events: a wait that is enqueued before the matching
  record is a no-op (it sees the *previous* record), and two processes cannot
  order their enqueues without a host round trip;
* a counter in peer *device* memory: the driver refuses stream writes to IPC
  peer memory, and a 4-byte peer copy occupies the copy engine between bulk
  transfers (+2.7% wire time).

Counters only increase, so a wait can never be satisfied by a stale value.
Host memory is reachable from every GPU, so this needs no peer access.
"""
import ctypes
import os
from multiprocessing import shared_memory

import torch
import torch.distributed as dist

_cu = None
_GEQ = 0x0


def _driver():
    global _cu
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        for f in (_cu.cuStreamWriteValue64_v2, _cu.cuStreamWaitValue64_v2):
            f.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint]
            f.restype = ctypes.c_int
        _cu.cuMemHostRegister_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        _cu.cuMemHostRegister_v2.restype = ctypes.c_int
        _cu.cuMemHostUnregister.argtypes = [ctypes.c_void_p]
        _cu.cuMemHostUnregister.restype = ctypes.c_int
        _cu.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        _cu.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    return _cu


def _ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"[coordflow] {what} failed, CUresult={rc}")


class HostSignals:
    """``world x per_rank`` uint64 counters shared by every rank on the node.

    By convention rank r only *writes* row r; anyone may wait on anything.
    Collective to construct and to close.
    """

    def __init__(self, group, per_rank):
        cu = _driver()
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.per_rank = per_rank
        self.size = max(4096, self.world * per_rank * 8)
        name = [f"coordflow_{os.getpid()}_{id(self) & 0xffffff:x}"]
        dist.broadcast_object_list(name, src=dist.get_global_rank(group, 0)
                                   if group is not None else 0, group=group)
        if self.rank == 0:
            self.shm = shared_memory.SharedMemory(create=True, size=self.size, name=name[0])
            self.shm.buf[:self.size] = bytes(self.size)
        dist.barrier(group=group)
        if self.rank != 0:
            self.shm = shared_memory.SharedMemory(name=name[0])
            # Python < 3.13 registers attachers with the resource tracker too,
            # which then "cleans up" a segment it does not own at exit.
            try:
                from multiprocessing import resource_tracker
                resource_tracker.unregister(self.shm._name, "shared_memory")
            except Exception:
                pass
        dist.barrier(group=group)
        if self.rank == 0:
            self.shm.unlink()            # name gone; mappings live until close
        self._cbuf = ctypes.c_char.from_buffer(self.shm.buf)   # must die before shm.close
        self._host = ctypes.addressof(self._cbuf)
        _ck(cu.cuMemHostRegister_v2(ctypes.c_void_p(self._host), self.size, 0x01 | 0x02),
            "cuMemHostRegister")         # PORTABLE | DEVICEMAP
        d = ctypes.c_uint64(0)
        _ck(cu.cuMemHostGetDevicePointer_v2(ctypes.byref(d), ctypes.c_void_p(self._host), 0),
            "cuMemHostGetDevicePointer")
        self.dev = d.value

    def _addr(self, rank, idx):
        if not 0 <= idx < self.per_rank:
            raise IndexError(idx)
        return self.dev + (rank * self.per_rank + idx) * 8

    def write(self, stream, idx, value):
        """After everything already on ``stream``: my counter ``idx`` = value.
        The default flags include a memory barrier, so data written by that
        earlier work is visible to whoever sees the value."""
        _ck(_cu.cuStreamWriteValue64_v2(stream.cuda_stream, self._addr(self.rank, idx),
                                        int(value), 0), "cuStreamWriteValue64")

    def wait(self, stream, rank, idx, value):
        """``stream`` stalls until rank's counter ``idx`` >= value."""
        _ck(_cu.cuStreamWaitValue64_v2(stream.cuda_stream, self._addr(rank, idx),
                                       int(value), _GEQ), "cuStreamWaitValue64")

    # -- graph-safe variants: the value is epoch * a + b, computed on device --
    def write_dev(self, stream, idx, epoch, a, b):
        from . import _ext
        _ext.sig_write(self._addr(self.rank, idx), epoch, a, b, stream)

    def wait_dev(self, stream, rank, idx, epoch, a, b):
        from . import _ext
        _ext.sig_wait(self._addr(rank, idx), epoch, a, b, stream)

    def read(self, rank, idx):
        """Host-side peek, for debugging."""
        off = (rank * self.per_rank + idx) * 8
        return int.from_bytes(self.shm.buf[off:off + 8], "little")

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        _cu.cuMemHostUnregister(ctypes.c_void_p(self._host))
        self._host = None
        del self._cbuf
        self.shm.close()
