"""COORDFLOW_MEASURE=1: the accounting of the fixed-batch overhead experiment, shared by the
framework integrations (integrations/sglang, integrations/vllm). Per category, cumulative since start:

  cpu   host CPU time (time.thread_time of the calling thread) inside a method's transfer and
        scheduling code -- ours and the baselines' alike. A block nested in another counts in its
        own category and is taken out of the enclosing one (self time), so e.g. a scheduler hook
        run inside an MoE exchange is "sched", not "exchange", in every arm; recording the
        measurement's own events counts as "measure"
  xfer  bytes moved over PCIe and the GPU time the transfers were running: the union of their
        intervals, so concurrent pieces are not counted twice (effective bandwidth = bytes / busy)
  wait  GPU time the compute stream sat blocked on a PCIe transfer: an event before and one after
        the wait (or around a collective that runs on the compute stream)
  idle  GPU time the compute stream had nothing to run -- the GPU waiting for the host -- by the host
        category the forward thread was in meanwhile ("framework": none of them): the part of the
        host's time that is on the critical path (reproduce/tools/gpu_idle.c polls the stream every 200 us;
        COORDFLOW_MEASURE_IDLE=0 turns it off)

A background thread prints one "[coordflow-measure]" JSON line every COORDFLOW_MEASURE_EVERY_S (0.25 s),
idle or not, so the reports bracket the drivers' measured windows; the drivers difference two of
them. vLLM and SGLang capture CUDA graphs in global mode, where a CUDA call from any other thread
invalidates the capture: captures take the lock to begin and are counted, and the reporter makes
no CUDA call while one is in progress (nor does event() during a capture). Measurement runs make
CUDA synchronizations blocking (blocking_sync), so "cpu" counts work, not spin-waiting at a sync; the
launch scripts also preload reproduce/tools/libyield_sleep.so, which makes the driver's waits for room in a full
launch queue sleep instead of spinning on sched_yield (a GPU-bound server's host runs ahead of the GPU
and would otherwise burn CPU in whichever CUDA call met the full queue).
Off: every call is a no-op.
"""
import atexit
import collections
import json
import os
import threading
import time

ON = os.environ.get("COORDFLOW_MEASURE") == "1"
EVERY_S = float(os.environ.get("COORDFLOW_MEASURE_EVERY_S", "0.25"))
_lock = threading.Lock()

_cpu = collections.defaultdict(float)          # category -> seconds
_calls = collections.Counter()
_bytes = collections.defaultdict(int)
_iv = collections.defaultdict(list)            # category -> [(start ms, end ms)] since the reference
_wait = collections.defaultdict(float)         # category -> ms
_pending = []                                  # (kind, category, start event, end event, bytes)
_ref = [None]
_last = [0.0]
_steps = [0]
_open = threading.local()                      # per thread: [child seconds] of each open cpu block
_capturing = [0]                               # CUDA graph captures in progress (any thread)
IDLE = ON and os.environ.get("COORDFLOW_MEASURE_IDLE", "1") == "1"
_idle = [None]                                 # (lib, its `cur`, its `stream_h`) once the sampler runs
_fwd = [None]                                  # thread id of the forward thread (the one calling step())
_cat_id = {}                                   # category -> the sampler's counter (0: framework)
_gi_cap = [0]                                  # captures the sampler was paused for


class cpu:
    """with measure.cpu("ours"): ... -- host CPU time of the block, less its nested blocks. On the
    forward thread it also tells the idle sampler which category the host is in."""
    __slots__ = ("cat", "t")

    def __init__(self, cat):
        self.cat = cat

    def __enter__(self):
        if ON:
            st = getattr(_open, "stack", None)
            if st is None:
                st = _open.stack = []
                _open.cats = []
            st.append(0.0)
            g = _idle[0]
            if g is not None and threading.get_ident() == _fwd[0]:
                i = _cat_id.get(self.cat) or _new_cat(self.cat)
                _open.cats.append(i)
                g[1].value = i
            self.t = time.thread_time()

    def __exit__(self, *exc):
        if ON:
            dt = time.thread_time() - self.t
            st = _open.stack
            nested = st.pop()
            if st:
                st[-1] += dt                     # the enclosing block's nested time
            g = _idle[0]
            if g is not None and threading.get_ident() == _fwd[0]:
                cs = _open.cats
                if cs:
                    cs.pop()
                g[1].value = cs[-1] if cs else 0
            with _lock:
                _cpu[self.cat] += dt - nested
                _calls[self.cat] += 1


def _new_cat(cat):
    with _lock:
        if cat not in _cat_id:
            _cat_id[cat] = min(len(_cat_id) + 1, 63)
        return _cat_id[cat]


def _start_idle():
    """The GPU idle sampler (reproduce/tools/libgpu_idle.so, built by the launch scripts): from the first step on,
    the time the compute stream (this thread's current stream) has nothing to run, by the host
    category this thread is in meanwhile -- the host's time on the critical path."""
    import ctypes
    import torch
    _fwd[0] = threading.get_ident()
    so = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "libgpu_idle.so")
    try:
        lib = ctypes.CDLL(so)
    except OSError as e:
        print(f"[coordflow-measure] GPU idle sampler unavailable: {e}", flush=True)
        return
    lib.gi_start.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.gi_read.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.gi_capture.argtypes = [ctypes.c_int]
    cu = ctypes.CDLL("libcuda.so.1")
    ctx = ctypes.c_void_p()
    cu.cuCtxGetCurrent(ctypes.byref(ctx))
    h = torch.cuda.current_stream().cuda_stream
    rc = lib.gi_start(ctx, h)
    if rc:
        print(f"[coordflow-measure] GPU idle sampler failed to start ({rc})", flush=True)
        return
    _idle[0] = (lib, ctypes.c_int.in_dll(lib, "cur"), ctypes.c_size_t.in_dll(lib, "stream_h"))
    print(f"[coordflow-measure] GPU idle sampler on stream {h:#x} every "
          f"{os.environ.get('COORDFLOW_IDLE_POLL_US', '200')} us, pid {os.getpid()}", flush=True)


def timed(cat):
    """Decorator form of cpu()."""
    def deco(fn):
        if not ON:
            return fn

        def wrapped(*a, **kw):
            with cpu(cat):
                return fn(*a, **kw)
        wrapped.__wrapped__ = fn
        return wrapped
    return deco


def event(stream=None):
    """A timing event recorded on ``stream`` (default: the current stream); None when off. Its
    host cost is the measurement's own ("measure"), taken out of the enclosing method's category:
    the arms record different numbers of measurement events per call."""
    if not ON:
        return None
    import torch
    if torch.cuda.is_current_stream_capturing():
        return None
    with cpu("measure"):
        if _ref[0] is None:
            _ref[0] = torch.cuda.Event(enable_timing=True)
            _ref[0].record()
            threading.Thread(target=_tick, args=(torch.cuda.current_device(),), daemon=True).start()
        e = torch.cuda.Event(enable_timing=True)
        e.record(stream if stream is not None else torch.cuda.current_stream())
    return e


def xfer(cat, start, end, nbytes):
    """A transfer of ``nbytes`` between two events from event()."""
    if ON and start is not None and end is not None:
        with _lock:
            _pending.append(("x", cat, start, end, int(nbytes)))


def wait(cat, start, end, cap_ms=None):
    """The compute stream was blocked between two events from event() (or any two timing events
    on it). cap_ms: a longer interval is not a transfer wait (e.g. between requests) and is dropped."""
    if ON and start is not None and end is not None:
        with _lock:
            _pending.append(("w", cat, start, end, cap_ms))


def wait_event(stream, ev, cat):
    """stream.wait_event(ev), with the stall it causes accounted under ``cat``."""
    if not ON:
        stream.wait_event(ev)
        return
    a = event(stream)
    stream.wait_event(ev)
    wait(cat, a, event(stream))


def _drain():
    keep = []
    for item in _pending:
        kind, cat, a, b, n = item
        if not b.query():
            keep.append(item)
            continue
        if kind == "x":
            _bytes[cat] += n
            _iv[cat].append((_ref[0].elapsed_time(a), _ref[0].elapsed_time(b)))
        else:
            dt = a.elapsed_time(b)
            if n is None or dt < n:
                _wait[cat] += max(0.0, dt)
    _pending[:] = keep


def _busy(iv):
    """Length of the union of intervals (ms); keeps the list merged."""
    iv.sort()
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    iv[:] = [tuple(m) for m in merged]
    return sum(e - s for s, e in merged)


def _tick(device):
    import torch
    ready = False
    while True:
        time.sleep(EVERY_S)
        with _lock:
            if _capturing[0]:
                continue
            if not ready:
                torch.cuda.set_device(device)    # events are queried on their device
                ready = True
            _report()


def _install_capture_guard():
    import torch
    G = torch.cuda.CUDAGraph
    begin, end = G.capture_begin, G.capture_end

    def capture_begin(self, *a, **kw):
        with _lock:                              # not while the reporter is querying events
            _capturing[0] += 1
            if _idle[0] is not None:             # nor the idle sampler its stream
                _idle[0][0].gi_capture(1)
                _gi_cap[0] += 1
        return begin(self, *a, **kw)

    def capture_end(self, *a, **kw):
        try:
            return end(self, *a, **kw)
        finally:
            with _lock:
                _capturing[0] -= 1
                if _gi_cap[0]:
                    _gi_cap[0] -= 1
                    _idle[0][0].gi_capture(0)
    G.capture_begin, G.capture_end = capture_begin, capture_end


def blocking_sync():
    """CUDA synchronizations block (the waiting thread sleeps) instead of spinning, so a thread's CPU
    time is its work, not its waits (with the default spin a host sync shows up as CPU time). Sets
    every device's primary-context flags; it must run before the process creates its CUDA context
    (the sitecustomize patches call it from torch.cuda's lazy init when COORDFLOW_MEASURE=1)."""
    import ctypes
    cu = ctypes.CDLL("libcuda.so.1")
    if cu.cuInit(0):
        return False
    n, ok = ctypes.c_int(), True
    cu.cuDeviceGetCount(ctypes.byref(n))
    for i in range(n.value):
        d = ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(d), i)
        ok = cu.cuDevicePrimaryCtxSetFlags_v2(d, 0x04) == 0 and ok   # CU_CTX_SCHED_BLOCKING_SYNC
    print(f"[coordflow-measure] CUDA syncs block, not spin (host CPU = work): {'set' if ok else 'FAILED'} "
          f"on {n.value} devices, pid {os.getpid()}", flush=True)
    return ok


def install_blocking_sync(torch_cuda):
    """Wrap torch.cuda's lazy init so blocking_sync() runs first (once, in processes that use CUDA)."""
    orig = torch_cuda._lazy_init

    def _lazy_init():
        if not torch_cuda.is_initialized():
            blocking_sync()
        return orig()
    torch_cuda._lazy_init = _lazy_init


def step():
    """Called once per model step by the integration (counted in the reports), on the forward
    thread: the first call starts the idle sampler on its current stream, later ones follow it."""
    if ON:
        _steps[0] += 1
        if IDLE:
            g = _idle[0]
            if g is None:
                if _fwd[0] is None:
                    _start_idle()
            elif threading.get_ident() == _fwd[0]:
                import torch
                h = torch.cuda.current_stream().cuda_stream
                if h != g[2].value:
                    g[2].value = h


def report(force=False, mark=None):
    """mark: a label for this report (e.g. "pass" once per diffusion step), so the drivers can
    pick the integration's own boundaries among the timer's reports."""
    if not ON or (not force and time.time() - _last[0] < EVERY_S):
        return
    with _lock:
        if not _capturing[0]:
            _report(mark)


def _report(mark=None):
    _last[0] = time.time()
    _drain()
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "-1")))
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
    except Exception:
        pass
    out = dict(t=round(time.time(), 3), rank=rank, pid=os.getpid(), steps=_steps[0],
               cpu_ms={k: round(v * 1e3, 3) for k, v in _cpu.items()}, calls=dict(_calls),
               bytes=dict(_bytes), busy_ms={k: round(_busy(v), 3) for k, v in _iv.items()},
               wait_ms={k: round(v, 3) for k, v in _wait.items()})
    if _idle[0] is not None:
        import ctypes
        ms = (ctypes.c_double * 64)()
        _idle[0][0].gi_read(ms, 64)
        names = {0: "framework", **{i: c for c, i in _cat_id.items()}}
        out["idle_ms"] = {names[i]: round(ms[i], 3) for i in names if ms[i]}
    if mark:
        out["mark"] = mark
    print("[coordflow-measure] " + json.dumps(out), flush=True)


if ON:
    _install_capture_guard()
    atexit.register(report, True)
