"""This GPU's PCIe link as a schedulable resource.

A GPU reaches the host and its peers over one link. Each direction is a
resource of its own:

  IN   host -> GPU reads, and whatever peers send to this GPU
  OUT  GPU -> host writes, and whatever this GPU sends to peers

Measured on PCIe Gen4 (4x RTX 6000 Ada): one flow per direction runs at
~24 GB/s; a host read under this GPU's peer traffic drops to 40-50% of that
(and peer traffic slows with it), while giving the read the link for the few
hundred ms it needs is cheaper for everyone than letting both crawl.

Traffic registers here instead of calling copy_() on a private stream:

  h = link.host_read(gpu, host)                  background: shares the link
  h = link.host_read(gpu, host, exclusive=True)  the link is the read's until
                                                 it ends: peer traffic issued
                                                 meanwhile waits (Link.gate)
  h = link.host_write(host, gpu[, exclusive=True])
  h = link.host_write(host, gpu, pace=nbytes)    not urgent: nbytes are released
                                                 each time the caller says the link
                                                 is idle (link.idle(), e.g. when a
                                                 layer's attention starts); same
                                                 for reads

`Communicator.prepare` calls `gate()` before every exchange, so an exclusive
host transfer holds back this rank's part of the exchange -- and, because an
exchange is collective, the traffic that would have touched this GPU.
"""
import torch

IN, OUT = 0, 1


class Transfer:
    def __init__(self, start, done, nbytes):
        self.start, self.done, self.nbytes = start, done, nbytes

    def ms(self):
        """Duration; valid once done (synchronize the device first)."""
        return self.start.elapsed_time(self.done)


class Link:
    def __init__(self):
        self.streams = {IN: torch.cuda.Stream(), OUT: torch.cuda.Stream()}
        self._excl = {IN: None, OUT: None}       # exclusive transfer in flight, per direction
        self.bytes = {IN: 0, OUT: 0}
        self._paced = []                         # [direction, dst, src, offset, pace, Transfer]

    def _copy(self, d, dst, src, exclusive, chunk):
        st, n = self.streams[d], dst.numel()
        ev = torch.cuda.Event()
        ev.record()                              # after what the caller has queued so far
        start, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(st):
            st.wait_event(ev)
            start.record()
            for o in range(0, n, chunk):
                m = min(chunk, n - o)
                dst[o:o + m].copy_(src[o:o + m], non_blocking=True)
            done.record()
        if exclusive:
            self._excl[d] = done
        self.bytes[d] += n * dst.element_size()
        return Transfer(start, done, n * dst.element_size())

    def _pace(self, d, dst, src, pace):
        st = self.streams[d]
        start, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev = torch.cuda.Event()
        ev.record()
        st.wait_event(ev)
        start.record(st)
        t = Transfer(start, done, dst.numel() * dst.element_size())
        self._paced.append([d, dst, src, 0, pace, t])
        return t

    def host_read(self, gpu, host, exclusive=False, chunk=64 << 20, pace=0):
        """host (pinned) -> gpu, both flat tensors of the same size."""
        return self._pace(IN, gpu, host, pace) if pace else self._copy(IN, gpu, host, exclusive, chunk)

    def host_write(self, host, gpu, exclusive=False, chunk=64 << 20, pace=0):
        """gpu -> host (pinned)."""
        return self._pace(OUT, host, gpu, pace) if pace else self._copy(OUT, host, gpu, exclusive, chunk)

    def idle(self):
        """The caller starts a stretch of compute with no peer traffic of its own:
        release one piece of every paced transfer under it."""
        if self._paced:
            self._pump()

    def _pump(self):
        for job in list(self._paced):
            d, dst, src, o, pace, t = job
            m = min(pace, dst.numel() - o)
            ev = torch.cuda.Event()
            ev.record()
            st = self.streams[d]
            with torch.cuda.stream(st):
                st.wait_event(ev)
                dst[o:o + m].copy_(src[o:o + m], non_blocking=True)
                if o + m >= dst.numel():
                    t.done.record()
            job[3] = o + m
            if job[3] >= dst.numel():
                self._paced.remove(job)

    def pending(self):
        return bool(self._paced)

    def gate(self, stream=None, directions=(IN, OUT)):
        """Called by peer traffic before it uses the link: make `stream` (default: the
        current one) wait for the exclusive host transfers in flight."""
        stream = stream or torch.cuda.current_stream()
        for d in directions:
            ev = self._excl[d]
            if ev is None:
                continue
            if ev.query():
                self._excl[d] = None
            else:
                stream.wait_event(ev)

    def lease(self, d, done):
        """An exclusive transfer issued elsewhere (its copies are already queued):
        `done` is an event recorded right after them."""
        self._excl[d] = done

    def busy(self, d):
        ev = self._excl[d]
        return ev is not None and not ev.query()


_shared = None


def shared():
    """The process's one Link (a process drives one GPU): every communicator and
    every host-transfer path must see the same link state."""
    global _shared
    if _shared is None:
        _shared = Link()
    return _shared


_GATE_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread. set_first: write *set = v, then wait; else wait, then write.
// The wait spins while *wait != 0, at most max_ns (then counts a timeout and
// goes on): a bounded wait can delay, never deadlock.
__global__ void k_gate(volatile int* set, int v, volatile int* wait, volatile int* wait2,
                       long long max_ns, int* timeouts, int set_first,
                       unsigned long long* waited) {
  if (set_first) { *set = v; __threadfence_system(); }
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  while ((*wait | *wait2) != 0) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if ((long long)(t - t0) > max_ns) { atomicAdd(timeouts, 1); break; }
  }
  if (waited) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    atomicAdd(waited, t - t0);
  }
  if (!set_first) { *set = v; __threadfence_system(); }
}

// One thread: spin while any of flags[0..n) is nonzero, at most max_ns.
__global__ void k_wait_any(volatile int* flags, int n, long long max_ns, int* timeouts,
                           unsigned long long* waited) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {
    int any = 0;
    for (int i = 0; i < n; ++i) any |= flags[i];
    if (!any) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if ((long long)(t - t0) > max_ns) { atomicAdd(timeouts, 1); break; }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  atomicAdd(waited, t - t0);
}

void wait_any(int64_t flags, int64_t n, int64_t max_ns, int64_t timeouts, int64_t waited,
              int64_t stream) {
  k_wait_any<<<1, 1, 0, (cudaStream_t)stream>>>((int*)flags, (int)n, max_ns, (int*)timeouts,
                                                (unsigned long long*)waited);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate(int64_t set, int64_t v, int64_t wait, int64_t wait2, int64_t max_ns,
          int64_t timeouts, int64_t set_first, int64_t waited, int64_t stream) {
  k_gate<<<1, 1, 0, (cudaStream_t)stream>>>((int*)set, (int)v, (int*)wait, (int*)wait2, max_ns,
                                            (int*)timeouts, (int)set_first,
                                            (unsigned long long*)waited);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
_gate_mod = None


def _gate_ext():
    global _gate_mod
    if _gate_mod is None:
        import os
        import sys
        from torch.utils.cpp_extension import load_inline
        os.environ["PATH"] = os.path.join(sys.prefix, "bin") + os.pathsep + os.environ.get("PATH", "")
        _gate_mod = load_inline(
            name="coordflow_link_gate_v4",
            cpp_sources="void gate(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);"
                        "void wait_any(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);",
            cuda_sources="#include <c10/cuda/CUDAException.h>\n" + _GATE_SRC,
            functions=["gate", "wait_any"], extra_cuda_cflags=["-O2"], verbose=False)
    return _gate_mod


class DeviceGate:
    """The link handover for work recorded into CUDA graphs (decode).

    A graph is replayed with the order of its capture, so the host-side gate
    above cannot hold it back. Instead both sides meet at flags in this GPU's
    memory, through one-thread kernels that are captured like any other and
    keep their meaning on every replay. Two kinds of host transfer:

      urgent (a request waits for it: KV coming back)   one piece, never yields
      background (KV being offloaded)                   chunks that yield

      collective (in the graph)      urgent transfer      background chunk
      coll = 1                       busy_u = 1           spin while coll (<= xfer_ns)
      spin while busy_u | busy_b     ... transfer ...     busy_b = 1
        (<= coll_ns)                 busy_u = 0           ... chunk ...
      ... collective ...                                  busy_b = 0
      coll = 0

    So a collective waits for an urgent transfer to finish and for the
    background chunk in flight, and background traffic steps aside while a
    collective runs.

    Why spins with a time limit and not cuStreamWaitValue: a background
    chunk's wait for ``coll == 0`` is a wait on compute work its host may
    issue only later (the next graph replay). Streams share a few hardware
    queues; with an unbounded stream wait, compute work queued behind the
    waiting transfer could never clear the flag, and the server hung (it did,
    after ~2 minutes of load). A kernel that spins does not hold the queue,
    and the limit turns any remaining case into a bounded delay;
    ``timeouts()`` counts them.
    """

    def __init__(self, device=None, coll_ns=20_000_000, xfer_ns=500_000):
        self.flags = torch.zeros(5, dtype=torch.int32, device=device or torch.cuda.current_device())
        a = self.flags.data_ptr()
        self.coll, self.busy_u, self.busy_b, self.t_coll, self.t_xfer = (a + 4 * i for i in range(5))
        self.coll_ns, self.xfer_ns = coll_ns, xfer_ns
        self.chunks = 0
        # nanoseconds the collectives / the background chunks spent waiting
        self.waited = torch.zeros(2, dtype=torch.int64, device=self.flags.device)
        self.w_coll, self.w_xfer = self.waited.data_ptr(), self.waited.data_ptr() + 8
        _gate_ext()

    def _fill(self, i, v, stream):
        with torch.cuda.stream(stream or torch.cuda.current_stream()):
            self.flags[i:i + 1].fill_(v)

    def _mark(self, addr, v, stream):
        """Flag write as a stream memory operation: no SM needed (a kernel on a
        transfer stream waits for a free SM, and under a large prefill that
        delayed every transfer), and a write never waits on anything."""
        import ctypes
        cu = getattr(self, "_cu", None)
        if cu is None:
            cu = self._cu = ctypes.CDLL("libcuda.so.1")
            cu.cuStreamWriteValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                                   ctypes.c_uint32, ctypes.c_uint]
            cu.cuStreamWriteValue32_v2.restype = ctypes.c_int
        st = stream or torch.cuda.current_stream()
        rc = cu.cuStreamWriteValue32_v2(st.cuda_stream, addr, v, 0)
        if rc:
            raise RuntimeError(f"cuStreamWriteValue32 failed: {rc}")

    def coll_enter(self, stream=None):
        st = stream or torch.cuda.current_stream()
        _gate_ext().gate(self.coll, 1, self.busy_u, self.busy_b, self.coll_ns, self.t_coll, 1,
                         self.w_coll, st.cuda_stream)

    def coll_exit(self, stream=None):
        self._fill(0, 0, stream)

    def urgent_begin(self, stream=None, background=False):
        self._mark(self.busy_b if background else self.busy_u, 1, stream)

    def urgent_end(self, stream=None, background=False):
        self._mark(self.busy_b if background else self.busy_u, 0, stream)

    def chunk_begin(self, stream=None):
        st = stream or torch.cuda.current_stream()
        _gate_ext().gate(self.busy_b, 1, self.coll, self.coll, self.xfer_ns, self.t_xfer, 0,
                         self.w_xfer, st.cuda_stream)
        self.chunks += 1

    def chunk_end(self, stream=None):
        self._fill(2, 0, stream)

    def timeouts(self):
        """(collectives that gave up waiting for a transfer, background chunks
        that gave up waiting for a collective) so far."""
        t = self.flags[3:5].tolist()
        return t[0], t[1]

    def waited_ms(self):
        """(ms collectives waited for transfers, ms background chunks waited for
        collectives) so far, summed over all waits."""
        w = self.waited.tolist()
        return w[0] / 1e6, w[1] / 1e6


_gate = None


def device_gate():
    """The process's one DeviceGate (created on first use, on the current device)."""
    global _gate
    if _gate is None:
        import os
        _gate = DeviceGate(coll_ns=int(float(os.environ.get("COORDFLOW_LINK_COLL_US", "20000")) * 1000),
                           xfer_ns=int(float(os.environ.get("COORDFLOW_LINK_XFER_US", "500")) * 1000))
    return _gate


class GlobalLink:
    """Every GPU's host transfers on this node, visible to every GPU.

    The PCIe contention that matters is not only this GPU's: in a tensor-
    parallel all-reduce every GPU sends to its peers, and a GPU that is writing
    to the host (d2h) starves its own outgoing peer traffic -- so one GPU's KV
    offload slows the collective on all of them. Per-GPU gating sees only its
    own transfers, and only those issued before the collective (the host runs a
    step ahead, so a host read that starts under an already-enqueued forward is
    missed).

    One shared page (/dev/shm/<name>) mapped into every GPU's address space:
    flag [gpu, direction] is set to 1 / 0 by that GPU's transfer stream itself,
    with stream memory writes, when the transfer starts / ends *on the GPU*.
    ``wait(stream)`` enqueues a one-thread kernel that spins while any flag is
    set, for at most ``max_ns``. A flag is 1 only while a transfer runs, and a
    running transfer depends on nothing else, so the wait cannot form a cycle.
    """

    def __init__(self, name, me=None, world=None, max_ns=50_000_000):
        import ctypes
        import mmap
        import os
        self.me = torch.cuda.current_device() if me is None else me
        self.world = torch.cuda.device_count() if world is None else world
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR | os.O_CREAT, 0o600)
        if os.fstat(fd).st_size < 4096:
            os.ftruncate(fd, 4096)
        self._mm = mmap.mmap(fd, 4096)
        os.close(fd)
        host = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        cu = self._cu = ctypes.CDLL("libcuda.so.1")
        cu.cuMemHostRegister_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        cu.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64),
                                                    ctypes.c_void_p, ctypes.c_uint]
        cu.cuStreamWriteValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                               ctypes.c_uint32, ctypes.c_uint]
        rc = cu.cuMemHostRegister_v2(host, 4096, 0x01 | 0x02)        # PORTABLE | DEVICEMAP
        if rc:
            raise RuntimeError(f"cuMemHostRegister failed: {rc}")
        d = ctypes.c_uint64()
        rc = cu.cuMemHostGetDevicePointer_v2(ctypes.byref(d), host, 0)
        if rc:
            raise RuntimeError(f"cuMemHostGetDevicePointer failed: {rc}")
        self.flags = d.value                     # int32 [world, 2] (IN, OUT)
        self.n = 2 * self.world
        self.max_ns = max_ns
        self.stats = torch.zeros(2, dtype=torch.int64, device="cuda")   # timeouts, waited ns
        self.t_ptr = self.stats.data_ptr()
        self.w_ptr = self.t_ptr + 8
        self.waits = 0
        _gate_ext()

    def mark(self, d, v, stream=None):
        """Flag this GPU's direction d (IN / OUT) as busy (1) or free (0), in
        stream order: call before and after the transfer's copies."""
        st = stream or torch.cuda.current_stream()
        rc = self._cu.cuStreamWriteValue32_v2(st.cuda_stream, self.flags + 4 * (2 * self.me + d),
                                              v, 0)
        if rc:
            raise RuntimeError(f"cuStreamWriteValue32 failed: {rc}")

    def wait(self, stream=None):
        """Peer traffic is about to start on `stream`: wait until no GPU on the
        node has a host transfer running."""
        st = stream or torch.cuda.current_stream()
        _gate_ext().wait_any(self.flags, self.n, self.max_ns, self.t_ptr, self.w_ptr,
                             st.cuda_stream)
        self.waits += 1

    def report(self):
        """(timeouts, ms waited in total) so far -- synchronizes."""
        t, w = self.stats.tolist()
        return t, w / 1e6
