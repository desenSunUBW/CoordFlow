"""vLLM's native KV offloading (--kv-offloading-size) through CoordFlow's link scheduler.

vLLM copies K/V blocks between the GPU and a pinned host region on streams of
its own, unaware of the expert-parallel exchange that uses the same PCIe link.
With COORDFLOW_LINK=1 every such transfer takes the link exclusively
(coordflow.link): the MoE exchange of this rank -- NCCL or CoordFlow -- waits for it
at its next layer instead of crawling alongside it.

  COORDFLOW_LINK_LOAD=exclusive|shared    host -> GPU (a request's cached prefix comes back)
  COORDFLOW_LINK_STORE=exclusive|shared   GPU -> host (blocks are offloaded)
  COORDFLOW_LINK_GRAPH=1                  also hand the link over inside CUDA graphs (decode),
                                       coordflow.link.DeviceGate: a collective recorded into a
                                       graph waits for the load / store in flight, as eager
                                       collectives do. COORDFLOW_LINK_CHUNK_MB=c (default 0 =
                                       off) instead cuts stores into chunks that step aside
                                       while a collective runs -- measured slower in vLLM:
                                       each chunk starts with a kernel that waits for an SM
"""
import os

import torch

ON = os.environ.get("COORDFLOW_LINK") == "1"
LOAD = os.environ.get("COORDFLOW_LINK_LOAD", "exclusive")
STORE = os.environ.get("COORDFLOW_LINK_STORE", "exclusive")
GRAPH = ON and os.environ.get("COORDFLOW_LINK_GRAPH") == "1"
# COORDFLOW_LINK_GLOBAL=1: every GPU's KV transfers are visible to every GPU (coordflow.link.GlobalLink);
# an eager collective waits until no GPU of the node has a host transfer running
GLOBAL = ON and os.environ.get("COORDFLOW_LINK_GLOBAL") == "1"
_global = None


def global_link():
    global _global
    if _global is None:
        from coordflow.link import GlobalLink
        name = os.environ.get("COORDFLOW_LINK_SHM", f"coordflow_link_{os.getppid()}")
        _global = GlobalLink(name, max_ns=int(float(os.environ.get("COORDFLOW_LINK_GLOBAL_MS", "50")) * 1e6))
        print(f"[coordflow-link] global link state /dev/shm/{name}: GPU {_global.me} of "
              f"{_global.world}", flush=True)
    return _global
CHUNK = int(float(os.environ.get("COORDFLOW_LINK_CHUNK_MB", "0")) * (1 << 20))
_n = dict(load=0, store=0, gates=0, graph_gates=0, chunks=0)


TIMING = os.environ.get("COORDFLOW_LINK_TIMING") == "1"
TIMING_DIR = os.environ.get("COORDFLOW_LINK_TIMING_DIR", "/tmp/coordflow_vllm/timing")


class _Timeline:
    """COORDFLOW_LINK_TIMING=1 (any arm, baseline included): GPU-side intervals of every
    model forward (with its token count and whether it ran as a CUDA graph), of every
    KV transfer, and of every eager wait on the link gate, all relative to one
    reference event. Events are read back in batches once they are complete, so
    nothing adds a host sync to a step; rows go to TIMING_DIR/<tag>_rank<r>.jsonl."""

    def __init__(self):
        self.ref = None
        self.open = []                 # (kind, start, end, info)
        self.n = 0
        self.f = None

    def _ev(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(self):
        if self.ref is None:
            self.ref = self._ev()
        return self._ev()

    def add(self, kind, start, end, info):
        self.open.append((kind, start, end, info))
        self.n += 1
        if self.n % 256 == 0:
            self.flush()

    def flush(self):
        import json
        if self.f is None:
            os.makedirs(TIMING_DIR, exist_ok=True)
            tag = os.environ.get("COORDFLOW_LINK_TIMING_TAG", "run")
            self.f = open(os.path.join(TIMING_DIR, f"{tag}_rank{torch.cuda.current_device()}.jsonl"), "a")
        keep = []
        for kind, a, b, info in self.open:
            if not b.query():
                keep.append((kind, a, b, info))
                continue
            row = dict(k=kind, t0=self.ref.elapsed_time(a), t1=self.ref.elapsed_time(b), **info)
            self.f.write(json.dumps(row) + "\n")
        self.open = keep
        if GRAPH:                      # device counters, copied without a host sync
            from coordflow.link import device_gate
            g = device_gate()
            if getattr(self, "_pend", None) is not None and self._pend[1].query():
                w, t = self._pend[0][:2].tolist(), self._pend[0][2:].tolist()
                self.f.write(json.dumps(dict(k="graph_wait", coll_ms=w[0] / 1e6, xfer_ms=w[1] / 1e6,
                                             timeouts=t)) + "\n")
                self._pend = None
            if getattr(self, "_pend", None) is None:
                buf = torch.empty(4, dtype=torch.int64, pin_memory=True)
                buf[:2].copy_(g.waited, non_blocking=True)
                buf[2:].copy_(g.flags[3:5], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._pend = (buf, ev)
        self.f.flush()


_tl = _Timeline() if TIMING else None
# COORDFLOW_LINK_TIMING_COLL=1 (with TIMING): also every eager collective's GPU interval
COLL_TIMING = _tl is not None and os.environ.get("COORDFLOW_LINK_TIMING_COLL") == "1"


def install_runner(gmr):
    """Time every model forward (eager and CUDA-graph) when COORDFLOW_LINK_TIMING=1; with
    COORDFLOW_LINK_PACE=1 tell the pacer where each forward starts."""
    import coordflow_syncload
    import coordflow_expertpace
    if (_tl is None and not PACE and LOAD_WAIT <= 0 and not coordflow_syncload.ON
            and not coordflow_expertpace.ON):
        return
    runner = gmr.GPUModelRunner
    fwd = runner._model_forward

    def _model_forward(self, input_ids=None, positions=None, *a, **kw):
        ref = input_ids if input_ids is not None else positions
        n = int(ref.shape[0]) if ref is not None else -1
        from vllm.forward_context import get_forward_context
        try:
            mode = str(get_forward_context().cudagraph_runtime_mode)
        except Exception:
            mode = "?"
        if torch.cuda.is_current_stream_capturing():
            return fwd(self, input_ids, positions, *a, **kw)
        _step["eager"] = not ("FULL" in mode or "PIECEWISE" in mode)
        coordflow_syncload.forward_start("FULL" in mode or "PIECEWISE" in mode)
        coordflow_expertpace.forward_start("FULL" in mode or "PIECEWISE" in mode)
        import coordflow_layerload
        if coordflow_layerload.ON:
            coordflow_layerload.loader.forward_start("FULL" in mode)
            try:
                return _fwd_rest(self, input_ids, positions, n, mode, *a, **kw)
            finally:
                coordflow_layerload.loader.forward_end()
        return _fwd_rest(self, input_ids, positions, n, mode, *a, **kw)

    def _fwd_rest(self, input_ids, positions, n, mode, *a, **kw):
        if PACE:
            import coordflow_pace
            coordflow_pace.forward_start("FULL" in mode or "PIECEWISE" in mode)
        if _tl is None:
            return fwd(self, input_ids, positions, *a, **kw)
        s0 = _tl.begin()
        try:
            return fwd(self, input_ids, positions, *a, **kw)
        finally:
            _tl.add("fwd", s0, _tl._ev(), dict(n=n, g=mode))
    runner._model_forward = _model_forward
    print("[coordflow-link] timing model forwards and KV transfers", flush=True)


def _urgent(fn, background=False):
    """fn issued in one piece between DeviceGate.urgent_begin / urgent_end: a
    collective recorded into a graph waits for it to finish."""
    from coordflow.link import device_gate

    def swap(src, dst, sizes, **kw):
        g, st = device_gate(), torch.cuda.current_stream()
        g.urgent_begin(st, background)
        fn(src, dst, sizes, **kw)
        g.urgent_end(st, background)
    return swap


def _chunked(fn):
    """fn(src_ptrs, dst_ptrs, sizes, **kw) issued as pieces of about CHUNK bytes,
    each between DeviceGate.chunk_begin / chunk_end on the current (transfer) stream."""
    import numpy as np
    from coordflow.link import device_gate

    def swap(src, dst, sizes, **kw):
        g, st = device_gate(), torch.cuda.current_stream()
        ends = np.cumsum(sizes.numpy())
        i, n = 0, len(ends)
        while i < n:
            base = ends[i - 1] if i else 0
            j = min(n, max(i + 1, int(np.searchsorted(ends, base + CHUNK, side="right"))))
            g.chunk_begin(st)
            fn(src[i:j], dst[i:j], sizes[i:j], **kw)
            g.chunk_end(st)
            _n["chunks"] += 1
            i = j
    return swap


def install_offload(module):
    cls = module.SingleDirectionOffloadingHandler
    init = cls.__init__

    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        orig = self._swap_blocks_batch
        import coordflow_layerload
        if coordflow_layerload.ON and not self.gpu_to_cpu:
            real = orig

            def orig(src, dst, sizes, _f=real, **k):
                coordflow_layerload.loader.submit(_f, src, dst, sizes, k)
        if GLOBAL:
            inner, d = orig, (1 if self.gpu_to_cpu else 0)          # OUT / IN

            def orig(src, dst, sizes, _f=inner, _d=d, **kw):
                g, st = global_link(), torch.cuda.current_stream()
                g.mark(_d, 1, st)
                _f(src, dst, sizes, **kw)
                g.mark(_d, 0, st)
        if GRAPH:
            if self.gpu_to_cpu:
                orig = _chunked(orig) if CHUNK else _urgent(orig, background=True)
            else:
                orig = _urgent(orig)
        store = self.gpu_to_cpu
        kind = "store" if store else "load"

        def swap(src, dst, sizes, **k):
            if _tl is not None:
                s0 = _tl.begin()
            orig(src, dst, sizes, **k)                   # queued on the transfer's stream
            if _tl is not None:
                _tl.add(kind, s0, _tl._ev(), dict(b=int(sizes.sum())))
            _n[kind] += 1
            if _n[kind] in (1, 100, 1000):
                print(f"[coordflow-link] {kind} #{_n[kind]}: {int(sizes.sum()) / 2**20:.0f} MiB, "
                      f"link scheduling {'on' if ON else 'off'}, chunks so far {_n['chunks']}, "
                      f"graph-recorded collective gates {_n['graph_gates']}"
                      + (", gate timeouts (coll, xfer) %s" % (device_gate_timeouts(),) if GRAPH else "")
                      + (", pace %s" % (__import__("coordflow_pace")._stats,) if PACE else "")
                      + (", load-wait %s" % (_lw,) if LOAD_WAIT > 0 else "")
                      + (", layer %s" % (__import__("coordflow_layerload")._stats,)
                         if __import__("coordflow_layerload").ON else "")
                      + (", sync %s" % (__import__("coordflow_syncload")._stats,)
                         if __import__("coordflow_syncload").ON else "")
                      + (", global waits %d, (timeouts, ms waited) %s" % (global_link().waits,
                                                                          global_link().report())
                         if GLOBAL else ""),
                      flush=True)
            if ON and (STORE if store else LOAD) == "exclusive":
                from coordflow.link import IN, OUT, shared
                ev = torch.cuda.Event()
                ev.record()                              # current stream = the transfer's
                shared().lease(OUT if store else IN, ev)
        self._swap_blocks_batch = swap
    cls.__init__ = __init__
    if PACE:
        import coordflow_pace
        coordflow_pace.install_offload(cls)
    import coordflow_syncload
    if coordflow_syncload.ON:
        ta = cls.transfer_async

        def transfer_async(self, job_id, spec):
            ok = ta(self, job_id, spec)
            if not self.gpu_to_cpu:
                ev = self._transfer_events.get(job_id)
                if ev is not None:
                    coordflow_syncload.note_load(ev)
            return ok
        cls.transfer_async = transfer_async
    if LOAD_WAIT > 0:
        import time
        gf = cls.get_finished

        def get_finished(self):
            if not self.gpu_to_cpu and _step["eager"]:
                jobs = getattr(self, "_pace_jobs", {})

                def pending():
                    for t in self._transfers:
                        job = jobs.get(t.job_id)
                        if (not job.finished()) if job is not None else (not t.end_event.query()):
                            return True
                    return False
                _lw["checks"] += 1
                if pending():
                    t0 = time.perf_counter()
                    _lw["waits"] += 1
                    while pending() and time.perf_counter() - t0 < LOAD_WAIT:
                        time.sleep(0.0002)
                    _lw["ms"] += (time.perf_counter() - t0) * 1e3
                    if not pending():
                        _lw["caught"] += 1
            return gf(self)
        cls.get_finished = get_finished
    print(f"[coordflow-link] KV offload transfers hooked (scheduling {'on' if ON else 'off'}, "
          f"load {LOAD}, store {STORE})", flush=True)


COLL = os.environ.get("COORDFLOW_LINK_COLL") == "1"
PACE = os.environ.get("COORDFLOW_LINK_PACE") == "1"
# COORDFLOW_LOAD_WAIT_MS=t: after an eager forward has been issued, the worker's completion
# check waits up to t ms for KV loads still in flight. A load the check misses is only
# seen one engine step later (~0.5 s for long-context prefill), while the GPU still has
# that forward queued -- so the host wait costs no GPU time.
LOAD_WAIT = float(os.environ.get("COORDFLOW_LOAD_WAIT_MS", "0")) / 1e3
_step = dict(eager=False)
_lw = dict(checks=0, waits=0, caught=0, ms=0.0)


def install_collectives(module):
    """COORDFLOW_LINK_COLL=1: every vLLM collective that runs eagerly -- the tensor-parallel
    all-reduce after attention and after the MoE, the data-parallel exchanges (vLLM's DP+EP
    dispatch and combine are all_gatherv / reduce_scatterv) -- waits
    for exclusive host transfers first, like the MoE exchange does. With COORDFLOW_LINK_GRAPH=1
    the collectives recorded into CUDA graphs (decode) are gated too, on the device:
    they wait for the host-transfer chunk in flight, not for the whole transfer."""
    import coordflow_layerload
    import coordflow_expertpace
    LAYER = coordflow_layerload.ON
    EXPERT = coordflow_expertpace.ON
    from coordflow import measure
    if not ((ON and COLL) or COLL_TIMING or PACE or LAYER or EXPERT or measure.ON):
        return

    def _moved(name, x, out, W):
        """Bytes this rank receives over PCIe: a ring all-reduce brings 2(W-1)/W of the tensor; a
        gather what it did not have; a reduce-scatter (W-1)/W of its input."""
        def size(t):                               # DP+EP gathers a list of tensors at once
            if isinstance(t, torch.Tensor):
                return t.numel() * t.element_size()
            return sum(size(u) for u in t) if isinstance(t, (list, tuple)) else 0
        n = size(x)
        if "all_reduce" in name:
            return 2 * n * (W - 1) // W
        m = size(out)
        return max(0, m - n) if "gather" in name else max(0, n - m)
    cls = module.GroupCoordinator
    for name in ("_all_reduce_out_place", "_all_gather_out_place", "_reduce_scatter_out_place",
                 "all_gatherv", "reduce_scatterv"):
        orig = getattr(cls, name, None)
        if orig is None:
            continue

        def wrapped(self, *a, _orig=orig, _name=name, **kw):
            if self.world_size <= 1:
                return _orig(self, *a, **kw)
            if not torch.cuda.is_current_stream_capturing():
                _n["gates"] += 1
                with measure.cpu("sched"):
                    if ON and COLL:
                        gate()
                    if LAYER:
                        coordflow_layerload.loader.before_collective()
                    if EXPERT:
                        coordflow_expertpace.pacer.before_collective()
                    if PACE:
                        import coordflow_pace
                        coordflow_pace.pacer().before_collective()
                m0 = measure.event()                   # after any gate: the collective itself
                if COLL_TIMING:
                    s0 = _tl.begin()
                    out = _orig(self, *a, **kw)
                    _tl.add("coll", s0, _tl._ev(), dict(op=_name.lstrip("_")[:3] + ("v" if _name.endswith("v") else "")))
                else:
                    with measure.cpu("exchange"):
                        out = _orig(self, *a, **kw)
                if m0 is not None:
                    m1 = measure.event()
                    measure.xfer("p2p", m0, m1, _moved(_name, a[0] if a else None, out, self.world_size))
                    measure.wait("p2p", m0, m1)        # on the compute stream: the GPU waits for it
                if LAYER:
                    coordflow_layerload.loader.after_collective()
                with measure.cpu("sched"):
                    if EXPERT:
                        coordflow_expertpace.pacer.after_collective()
                    if PACE:
                        coordflow_pace.pacer().after_collective()
                return out
            if not GRAPH:
                return _orig(self, *a, **kw)
            from coordflow.link import device_gate
            g = device_gate()
            _n["graph_gates"] += 1
            g.coll_enter()
            out = _orig(self, *a, **kw)
            g.coll_exit()
            return out
        setattr(cls, name, wrapped)
    print(f"[coordflow-link] vLLM collectives gated on the link "
          f"(inside CUDA graphs: {('yes, store chunks %.1f MiB' % (CHUNK / 2**20) if CHUNK else 'yes, whole transfers') if GRAPH else 'no'})", flush=True)


def _busy():
    from coordflow.link import IN, OUT, shared
    return shared().busy(IN) or shared().busy(OUT)


def device_gate_timeouts():
    from coordflow.link import device_gate
    return device_gate().timeouts()


def gate():
    """Called at the start of every MoE layer and (COORDFLOW_LINK_COLL) every eager
    collective: wait for exclusive host transfers."""
    if ON:
        from coordflow.link import shared
        if _tl is not None and _busy():
            s0 = _tl.begin()
            shared().gate()
            _tl.add("gate_wait", s0, _tl._ev(), {})
        else:
            shared().gate()
        if GLOBAL and not torch.cuda.is_current_stream_capturing():
            global_link().wait()
