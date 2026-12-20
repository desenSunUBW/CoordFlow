"""Layerwise DiT weight offloading in SGLang's diffusion runtime, with the host->GPU weight
copies scheduled around the sequence-parallel exchanges.

SGLang's --dit-layerwise-offload (the "Layerwise" baseline of ChunkFlow, arXiv 2605.11335)
copies layer i+1's weights on a copy stream from layer i's pre-hook and lets them run under
whatever comes next -- including the Ulysses all-to-alls, which use the same PCIe link.

COORDFLOW_DIT=ours       our link schedule for the weight copies:
  * two-way exclusion: an exchange waits for the weight batch in flight, and the next batch
    starts only once the exchange before it has landed -- ordered by events only;
  * each batch is sized to the link gap that follows the exchange (COORDFLOW_DIT_FILL x gap x
    COORDFLOW_DIT_BW), gaps learned per exchange position in the layer on the copy-stream
    timeline. Stock collectives (cross-attention, small calls) are link users of the same
    sequence; collectives moving less than COORDFLOW_DIT_MIN_BYTES per peer are not gated;
  * byte-budget lookahead: layers are prefetched as far ahead in execution order as the
    stock policy's peak of offloaded bytes on the GPU allows (COORDFLOW_DIT_LOOKAHEAD=0: off).
  Ablation switches (default on): COORDFLOW_DIT_EXCL=0 -- exchanges and weight batches no longer
  wait for each other; COORDFLOW_DIT_PACE=0 -- no gap-sized batches: a layer's whole copy goes as
  one batch, pair with COORDFLOW_DIT_LOOKAHEAD=0. Without exclusion it is issued when it is
  prefetched (the stock layerwise timing); with exclusion, after the layer's last exchange: the
  exchanges are on the critical path, the copy is for the next layer (issued at the prefetch,
  the layer's first exchange would wait for all of it).
  Pair with COORDFLOW_ULYSSES=1 (coordflow_ulysses): the Ulysses exchange itself on the copy
  engine, source-pipelined, as a link user of this schedule.
COORDFLOW_DIT=chunkflow  ChunkFlow re-implemented from its description: 16 MB chunks stream back
  to back between collectives (after each collective the copy stream waits for it, then gets
  as many chunks as fit the gap measured so far); collectives never wait for chunks, so the
  chunk in flight may overlap the next collective.
Both: when a layer is about to run and part of its copy is still queued, the rest goes at once
(exposed). Every wait is on work already issued.
"""
import collections
import os

import torch
import torch.distributed as dist

from coordflow import measure

MODE = os.environ.get("COORDFLOW_DIT", "")
MODE = "ours" if MODE == "pace" else MODE              # former name
ON = MODE in ("ours", "chunkflow")
CHUNKFLOW = MODE == "chunkflow"
PIECE = int(float(os.environ.get("COORDFLOW_DIT_PIECE_MB", "16")) * (1 << 20))   # ChunkFlow's chunk
# ours: a batch is issued as copies of at most this size (one huge copy of a whole batch measured
# slower than the same bytes in 32 MiB copies)
COPY_CAP = int(float(os.environ.get("COORDFLOW_DIT_COPY_MB", "32")) * (1 << 20))
BW = float(os.environ.get("COORDFLOW_DIT_BW", "22e9"))    # host->GPU bytes/s alone, measured
# Collectives moving less than this per peer (LTX audio all-to-alls, ~0.1-0.4 MB) are neither
# waited for nor gap boundaries: their bytes are negligible next to a weight batch.
MIN_BYTES = int(os.environ.get("COORDFLOW_DIT_MIN_BYTES", str(1 << 20)))
_stats = dict(jobs=0, pieces=0, colls=0, small_colls=0, gap_releases=0, deadline_flushes=0,
              deadline_mb=0.0, immediate=0)


class _Job:
    def __init__(self, key, pairs, event):
        self.key = key                 # (manager id, layer)
        self.pairs = pairs             # [(dst uint8 flat, src uint8 flat)]
        self.event = event             # recorded on the copy stream after the last byte
        self.i, self.o = 0, 0

    def done(self):
        return self.i >= len(self.pairs)

    def left(self):
        return sum(d.numel() for d, _ in self.pairs[self.i:]) - self.o


def _now():
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream())
    return ev


def _tev(stream=None):
    e = torch.cuda.Event(enable_timing=True)
    e.record(stream if stream is not None else torch.cuda.current_stream())
    return e


def _ema(d, k, g):
    if 0 <= g < 1000:
        d[k] = g if k not in d else 0.8 * d[k] + 0.2 * g


class _Copies:
    """The queue of weight copies and how a piece of it is issued (shared by both policies)."""

    def __init__(self):
        self.q = collections.deque()
        self.inflight = None           # event after the last piece issued
        self.copy_stream = None

    def submit(self, key, pairs, event, stream):
        self.copy_stream = stream
        self.q.append(_Job(key, pairs, event))
        self.on_submit()
        _stats["jobs"] += 1
        if _stats["jobs"] in (1, 100) or _stats["jobs"] % 2000 == 0:
            print(f"[coordflow-dit] {MODE}: {_stats} {self.describe()}", flush=True)

    def on_submit(self):
        pass

    def describe(self):
        return ""

    def _piece(self, budget, after, cap=None):
        """Issue up to ``budget`` bytes (None: everything queued) after event ``after``."""
        st = self.copy_stream
        st.wait_event(after)
        sent = 0
        t0 = _tev(st) if TIMING else None
        with torch.cuda.stream(st):
            while self.q and (budget is None or sent < budget):
                job = self.q[0]
                dst, src = job.pairs[job.i]
                m = dst.numel() - job.o
                if budget is not None:
                    m = min(m, budget - sent, cap or m)
                dst[job.o:job.o + m].copy_(src[job.o:job.o + m], non_blocking=True)
                sent += m
                job.o += m
                if job.o >= dst.numel():
                    job.i, job.o = job.i + 1, 0
                if job.done():
                    job.event.record(st)
                    self.q.popleft()
        ev = torch.cuda.Event(enable_timing=TIMING)
        ev.record(st)
        if TIMING and sent:
            _T["copy"].append((t0, ev, sent))
            measure.xfer("h2d", t0, ev, sent)
        _stats["pieces"] += 1
        return ev

    def flush_for(self, key):
        """Layer ``key`` is about to run: whatever of its copy is still queued goes now."""
        if any(j.key == key for j in self.q):
            _stats["deadline_mb"] += sum(j.left() for j in self.q) / 2**20
            self._piece(None, _now())
            _stats["deadline_flushes"] += 1


class Ours(_Copies):
    """Two-way exclusion with every exchange, batches sized to the learned link gap."""

    LINK = True
    FILL = float(os.environ.get("COORDFLOW_DIT_FILL", "1.0"))
    EXCL = os.environ.get("COORDFLOW_DIT_EXCL", "1") == "1"
    PACE = os.environ.get("COORDFLOW_DIT_PACE", "1") == "1"

    def __init__(self):
        super().__init__()
        self.gap = {}                  # exchange position in the layer -> ms of free link after it (EMA)
        self.name = {}                 # position -> what the exchange is (for the log)
        self.marks = collections.deque()   # (position, end of exchange, start of the next)
        self.prev = None               # (position, end event) of the last exchange
        self.k = 0
        self.label = "ours"
        self._start = None
        self._ready = None
        self.nex = 0                   # exchanges so far in this layer
        self.per_layer = 1             # ... in the previous layer (PACE=0: release after the last)

    def describe(self):
        return "link gaps (ms) " + str({k: (round(v, 2), self.name.get(k))
                                        for k, v in sorted(self.gap.items())[:12]})

    def layer_start(self):
        if self.nex:
            self.per_layer = self.nex
        self.k = self.nex = 0

    def on_submit(self):
        if not self.PACE and not self.EXCL:   # the stock timing: the whole copy goes at the prefetch
            self.inflight = self._piece(None, _now())

    def exchange_begin(self, cs):
        """Before an exchange's pulls are enqueued on copy stream ``cs``: they wait for the
        weight batch released after the previous exchange (sized to fit, so rarely). The free
        link before the exchange ends here, where the compute stream has packed it -- not
        where its first pull starts, which includes the wait for our own batch: measured that
        way, a batch sized to the gap keeps the gap that long (FILL 1 makes every length a
        fixed point, and runs settled at 5 ms or 20 ms by chance)."""
        self._ready = _tev()
        self.nex += 1
        if self.inflight is not None:
            if self.EXCL:
                cs.wait_event(self.inflight)
            self.inflight = None

    def exchange_end(self, start, end):
        """``end``: timing event after the exchange's own copies. Learns the free link before it
        (previous exchange's end -> this one ready, see exchange_begin), then releases the weight
        batch for the gap that follows it. ``start``: used when no ready point was recorded."""
        k = self.k
        ready, self._ready = (self._ready or start), None
        if self.prev is not None:
            self.marks.append((self.prev[0], self.prev[1], ready))
        # both ends must have completed: with several exchanges in flight (head groups) the next
        # one can be ready before the previous one's copies end (that gap is negative, skipped)
        while self.marks and self.marks[0][1].query() and self.marks[0][2].query():
            kk, a, b = self.marks.popleft()
            _ema(self.gap, kk, a.elapsed_time(b))
        self.prev = (k, end)
        self.name[k], self.label = self.label, "ours"
        if self.q and not self.PACE:         # the whole batch, once the layer's exchanges are done
            if self.nex >= self.per_layer:
                self.inflight = self._piece(None, end)
                _stats["gap_releases"] += 1
        elif self.q:
            g = self.gap.get(k)
            budget = 0 if g is None else int(self.FILL * g * 1e-3 * BW)
            if budget >= (1 << 20):
                self.inflight = self._piece(budget, end, cap=COPY_CAP)
                _stats["gap_releases"] += 1
        self.k = k + 1

    # a stock collective on the compute stream: the same protocol, timed on that stream
    def before_collective(self):
        cur = torch.cuda.current_stream()
        self._start = _tev(cur)        # the link was free from the last exchange until here
        if self.inflight is not None:
            if self.EXCL:
                cur.wait_event(self.inflight)
            self.inflight = None

    def after_collective(self):
        self.exchange_end(self._start, _tev())


class ChunkFlow(_Copies):
    """ChunkFlow: chunks fill the measured gap after each collective, and collectives never
    wait for them. Gaps are learned per collective position after the layer's copy was
    submitted, on the compute stream."""

    LINK = False

    def __init__(self):
        super().__init__()
        self.gap = {}
        self.marks = collections.deque()
        self.last = None               # (position, end event)
        self.k = 0

    def on_submit(self):
        self.k = 0

    def describe(self):
        return "gaps (ms) " + str({k: round(v, 1) for k, v in sorted(self.gap.items())[:6]})

    def before_collective(self):
        if self.last is not None:
            self.marks.append((self.last[0], self.last[1], _tev()))
            self.last = None
        while self.marks and self.marks[0][1].query() and self.marks[0][2].query():
            k, a, b = self.marks.popleft()
            _ema(self.gap, k, a.elapsed_time(b))
        self.inflight = None

    def after_collective(self):
        e = _tev()
        self.last = (self.k, e)
        if self.q:
            budget = max(PIECE, int(self.gap.get(self.k, 10.0) * 1e-3 * BW))
            self._piece(budget, e, cap=PIECE)
            _stats["gap_releases"] += 1
        self.k += 1


pacer = ChunkFlow() if CHUNKFLOW else Ours()


class _Events(dict):
    """manager._prefetch_events: the pre-hook reads a layer's event right before the layer
    runs -- whatever of its copy is still queued is issued first, so the event it waits on
    is always recorded."""

    def __init__(self, mid):
        super().__init__()
        self.mid = mid

    def __getitem__(self, layer):
        with measure.cpu("offload"):
            pacer.flush_for((self.mid, layer))
        return super().__getitem__(layer)

    def pop(self, layer, *default):
        with measure.cpu("offload"):
            pacer.flush_for((self.mid, layer))
        return super().pop(layer, *default)


def install_offload(module):
    """sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload"""
    if not ON:
        return
    cls = module.LayerwiseOffloadManager
    orig = cls.prefetch_layer
    init = cls._initialize

    def _initialize(self):
        self._prefetch_events = _Events(id(self))
        return init(self)
    cls._initialize = _initialize

    @torch.compiler.disable
    def prefetch_layer(self, layer_idx, non_blocking=True):
        with measure.cpu("offload"):
            return _prefetch(self, layer_idx, non_blocking)

    def _prefetch(self, layer_idx, non_blocking):
        if (LOOKAHEAD and _la["learned"] and non_blocking and not _la["ours"]
                and not torch.cuda.is_current_stream_capturing()):
            _la["suppressed"] += 1                   # placement is the lookahead's job now
            return
        if (not non_blocking or torch.cuda.is_current_stream_capturing()
                or not self.enabled or self.copy_stream is None
                or layer_idx < 0 or layer_idx >= self.num_layers
                or layer_idx in self._gpu_layers
                or layer_idx not in self._consolidated_cpu_weights
                or self._strided_cpu_weights.get(layer_idx)):
            if non_blocking is False and self.enabled:
                _stats["immediate"] += 1
            return orig(self, layer_idx, non_blocking)
        pairs, bufs = [], {}
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.stream(self.copy_stream):
            for dtype, cpu in self._consolidated_cpu_weights[layer_idx].items():
                gpu = torch.empty(cpu.shape, dtype=dtype, device=self.device)
                bufs[dtype] = gpu
                pairs.append((gpu.view(-1).view(torch.uint8), cpu.view(-1).view(torch.uint8)))
            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                local = bufs[meta["dtype"]][meta["offset"]:meta["offset"] + meta["numel"]].view(meta["shape"])
                target.data = self._wrap_for_target(target, local)
        ev = torch.cuda.Event()
        dict.__setitem__(self._prefetch_events, layer_idx, ev)
        self._gpu_layers.add(layer_idx)
        pacer.submit((id(self), layer_idx), pairs, ev, self.copy_stream)
    cls.prefetch_layer = prefetch_layer
    print(f"[coordflow-dit] layerwise offload copies: "
          f"{'ChunkFlow (16 MB chunks yield to collectives)' if CHUNKFLOW else 'ours (two-way, gap-sized, lookahead)'}"
          f"{'' if CHUNKFLOW else f'; exclusion {Ours.EXCL}, gap pacing {Ours.PACE}, lookahead {LOOKAHEAD}'}",
          flush=True)


_depth = [0]


def _wrap(fn):
    """A stock collective: a link user of the pacer (unless it is small)."""
    def wrapped(*a, **kw):
        if _depth[0] or torch.cuda.is_current_stream_capturing():
            return fn(*a, **kw)
        _depth[0] += 1
        try:
            _stats["colls"] += 1
            t = next((x for x in a if isinstance(x, torch.Tensor)), None)
            if (pacer.LINK and t is not None and dist.is_initialized()
                    and t.numel() * t.element_size() // dist.get_world_size() < MIN_BYTES):
                _stats["small_colls"] += 1
                return fn(*a, **kw)
            if pacer.LINK:
                pacer.label = f"{getattr(fn, '__name__', '?')}{tuple(t.shape) if t is not None else ''}"
            pacer.before_collective()
            out = fn(*a, **kw)
            pacer.after_collective()
            return out
        finally:
            _depth[0] -= 1
    return wrapped


_mdepth = [0]


def _measured(fn, kind, world):
    """COORDFLOW_MEASURE: a stock collective on the compute stream -- the bytes it brings in over
    PCIe, its span (link busy and, on the compute stream, waited for) and its host cost. Outside
    the pacer's wrapper, so a pacer-imposed wait counts as waiting for the link too."""
    share = {"a2a": lambda n, W: n * (W - 1) // W, "all_gather": lambda n, W: n * (W - 1),
             "all_reduce": lambda n, W: 2 * n * (W - 1) // W}[kind]

    def wrapped(*a, **kw):
        if _mdepth[0] or torch.cuda.is_current_stream_capturing():
            return fn(*a, **kw)
        W = world(a)
        t = next((x for x in a if isinstance(x, torch.Tensor)), None)
        if W <= 1 or t is None:
            return fn(*a, **kw)
        moved = share(t.numel() * t.element_size(), W)
        _mdepth[0] += 1
        try:
            s = measure.event()
            with measure.cpu("exchange"):
                out = fn(*a, **kw)
            e = measure.event()
        finally:
            _mdepth[0] -= 1
        measure.xfer("p2p", s, e, moved)
        measure.wait("p2p", s, e)
        return out
    return wrapped


def _ulysses_world(a):
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ulysses_parallel_world_size
    return get_ulysses_parallel_world_size()


def install_usp(module):
    """sglang.multimodal_gen.runtime.layers.usp"""
    if not (ON or measure.ON):
        return
    for name in ("_usp_all_to_all_single", "_usp_all_to_all_single_varlen"):
        if hasattr(module, name):
            f = getattr(module, name)
            f = _wrap(f) if ON else f
            setattr(module, name, _measured(f, "a2a", _ulysses_world) if measure.ON else f)


def install_group(module):
    """sglang.multimodal_gen.runtime.distributed.group_coordinator"""
    if not (ON or measure.ON):
        return
    cls = module.GroupCoordinator
    for name, kind in (("all_to_all_4D", "a2a"), ("all_reduce", "all_reduce"), ("all_gather", "all_gather")):
        f = getattr(cls, name, None)
        if f is None:
            continue

        def m(self, *a, _f=f, **kw):
            if self.world_size <= 1:
                return _f(self, *a, **kw)
            return _wrap(_f)(self, *a, **kw) if ON else _f(self, *a, **kw)
        setattr(cls, name, _measured(m, kind, lambda a: a[0].world_size) if measure.ON else m)


def install_ipc(module):
    """sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a: the 2-rank
    Ulysses exchange (a copy into the peer's staging buffer plus a GPU-side flag) bypasses
    torch.distributed and the coordinator."""
    if not ON:
        return
    cls = module.IpcA2AState
    cls.exchange = _wrap(cls.exchange)


def install_admission(module):
    """sglang.multimodal_gen.runtime.managers.dynamic_batch_admission, COORDFLOW_DIT_BATCH_ANY=1:
    the memory-cost admission caps FLUX at 2 requests per batch on 48 GB; admit up to
    --batching-max-size, so every arm runs the same batch."""
    if os.environ.get("COORDFLOW_DIT_BATCH_ANY") != "1":
        return
    cls = module.BatchAdmissionController
    cls.reject_reason_for_candidate = lambda self, cur, cand: None
    cls.batch_is_full = lambda self, reqs: len(reqs) >= self._user_max_batch_size
    cls.limit_reason_for_batch = lambda self, reqs: None
    print("[coordflow-dit] batch admission: any request up to --batching-max-size", flush=True)


def install_scheduler(module):
    """sglang.multimodal_gen.runtime.managers.scheduler, COORDFLOW_DIT_BATCH_ANY=1: a CLI request
    group (--num-outputs-per-prompt B) runs as one merged batch of B instead of one request
    after another."""
    if os.environ.get("COORDFLOW_DIT_BATCH_ANY") != "1":
        return
    cls = module.Scheduler
    orig = cls._dispatch_single_request

    def _dispatch_single_request(self, req_or_group):
        if isinstance(req_or_group, list) and len(req_or_group) > 1 and all(
                isinstance(r, module.Req) for r in req_or_group):
            return self._handle_generation(req_or_group, allow_dynamic_batching=True)
        return orig(self, req_or_group)
    cls._dispatch_single_request = _dispatch_single_request
    print("[coordflow-dit] CLI request groups run as one merged batch", flush=True)


# ---- COORDFLOW_DIT_TIMING=1: per-run breakdown, the same for every arm ------------------------
TIMING = os.environ.get("COORDFLOW_DIT_TIMING") == "1"
_T = dict(copy=[], stall=[], attn=[], last_end=None, per_pass=0)   # per_pass: layers of all managers
_tot = dict(copy_ms=0.0, copy_bytes=0, stall_ms=0.0, attn_ms=0.0, attn_calls=0, layers=0)


def _drain():
    for key, lst in (("copy", _T["copy"]), ("stall", _T["stall"]), ("attn", _T["attn"])):
        while lst and lst[0][1].query():
            a, b, n = lst.pop(0)
            dt = a.elapsed_time(b)
            if key == "copy":
                _tot["copy_ms"] += dt
                _tot["copy_bytes"] += n
            elif key == "stall":
                if dt < 1000:                  # longer: between requests (text encoder, VAE), not weights
                    _tot["stall_ms"] += max(dt, 0.0)
            else:
                _tot["attn_ms"] += dt
                _tot["attn_calls"] += 1


def timing_report():
    """Cumulative since start (warm-up included): difference two reports for per-step values."""
    _drain()
    c = _tot
    bw = c["copy_bytes"] / 1e9 / (c["copy_ms"] / 1e3) if c["copy_ms"] else 0
    L = max(1, c["layers"])
    print(f"[coordflow-dit-timing] layers {c['layers']}: weight copies {c['copy_bytes'] / 2**30:.1f} GiB, "
          f"copy stream busy {c['copy_ms']:.0f} ms at {bw:.1f} GB/s; compute waited for weights "
          f"{c['stall_ms']:.0f} ms ({c['stall_ms'] / L:.2f} ms/layer); attention module "
          f"{c['attn_ms']:.0f} ms over {c['attn_calls']} calls "
          f"({c['attn_ms'] / max(1, c['attn_calls']):.2f} ms/call)", flush=True)


def _copy_span(stream, nbytes, issue):
    """Run issue() on ``stream`` between two timing events."""
    if not TIMING:
        return issue()
    stream.wait_stream(torch.cuda.current_stream())   # the stock prefetch waits here anyway;
    a = _tev(stream)                                  # start the clock after that wait
    with measure.cpu("offload"):
        out = issue()
    b = _tev(stream)
    _T["copy"].append((a, b, nbytes))
    measure.xfer("h2d", a, b, nbytes)
    return out


def install_timing(module):
    """layerwise_offload module: copy spans (stock prefetch and our pieces) and per-layer weight
    stalls (gap between a layer's end and the next layer's compute start)."""
    if not TIMING:
        return
    cls = module.LayerwiseOffloadManager
    pf = cls.prefetch_layer

    def prefetch_layer(self, layer_idx, non_blocking=True):
        if (not self.enabled or self.copy_stream is None or layer_idx in self._gpu_layers
                or layer_idx not in self._consolidated_cpu_weights or ON):
            return pf(self, layer_idx, non_blocking)
        nbytes = sum(t.numel() * t.element_size() for t in self._consolidated_cpu_weights[layer_idx].values())
        return _copy_span(self.copy_stream, nbytes, lambda: pf(self, layer_idx, non_blocking))
    cls.prefetch_layer = prefetch_layer

    reg = cls.register_forward_hooks

    def register_forward_hooks(self):
        reg(self)
        if not self.enabled:
            return
        layers = dict(self.model.named_modules())[self.layers_attr_str]
        _T["per_pass"] += len(layers)                    # FLUX: double- and single-stream stacks
        for i, layer in enumerate(layers):
            def pre(module_, inp, i=i):                   # runs after the manager's wait
                if torch.cuda.is_current_stream_capturing():
                    return
                s = _tev()
                if _T["last_end"] is not None:
                    _T["stall"].append((_T["last_end"], s, 0))
                    measure.wait("h2d", _T["last_end"], s, cap_ms=1000)
                _tot["layers"] += 1
                if _tot["layers"] % _T["per_pass"] == 0:  # once per pass over every stack
                    timing_report()
                    measure.step()
                    measure.report(force=True, mark="pass")   # the denoising step boundary

            def post(module_, inp, out):
                if not torch.cuda.is_current_stream_capturing():
                    _T["last_end"] = _tev()
            self._forward_hooks.append(layer.register_forward_pre_hook(pre))
            self._forward_hooks.append(layer.register_forward_hook(post))
    cls.register_forward_hooks = register_forward_hooks
    import atexit
    atexit.register(timing_report)


def install_timing_attn(module):
    """attention layer module: time spent inside USPAttention.forward (exchange + attention)."""
    if not TIMING:
        return
    cls = module.USPAttention
    f = cls.forward

    def forward(self, *a, **kw):
        if torch.cuda.is_current_stream_capturing():
            return f(self, *a, **kw)
        s = _tev()
        out = f(self, *a, **kw)
        _T["attn"].append((s, _tev(), 0))
        return out
    cls.forward = forward


# ---- byte-budget lookahead (ours; COORDFLOW_DIT_LOOKAHEAD=0 turns it off) ----------------------
LOOKAHEAD = MODE == "ours" and os.environ.get("COORDFLOW_DIT_LOOKAHEAD", "1") == "1"
_la = dict(order=[], learned=False, budget=None, mgrs={}, topups=0, layers_ahead=0, peak_ahead=0,
           stock_peak=0, ours=False, suppressed=0)


def _layer_bytes(mgr, i):
    c = getattr(mgr, "_la_bytes", None)
    if c is None:
        c = mgr._la_bytes = {}
    if i not in c:
        c[i] = sum(t.numel() * t.element_size() for t in mgr._consolidated_cpu_weights.get(i, {}).values())
    return c[i]


def _resident_bytes():
    return sum(_layer_bytes(m, j) for m in _la["mgrs"].values() for j in m._gpu_layers
               if j in m._consolidated_cpu_weights)


def _topup(mgr, i):
    """Layer (mgr, i) is about to run: bring the layers that follow it in execution order onto
    the GPU, in order, while the offloaded bytes on the GPU stay within the budget (the current
    layer included). The copies go through the pacer like any prefetch. The first pass runs
    the stock policy, records the execution order and the stock peak (the budget)."""
    order = _la["order"]
    key = (id(mgr), i)
    if not _la["learned"]:
        _la["stock_peak"] = max(_la["stock_peak"], _resident_bytes())
        if order and order[0] == key:                 # the execution order repeats: learned
            _la["learned"] = True
            mx = max(_layer_bytes(_la["mgrs"][m], j) for m, j in order)
            mb = os.environ.get("COORDFLOW_DIT_BUDGET_MB")
            _la["budget"] = int(float(mb) * 2**20) if mb else _la["stock_peak"]
            print(f"[coordflow-dit] lookahead: {len(order)} layers per pass, budget "
                  f"{_la['budget'] / 2**30:.2f} GiB (= stock peak; largest layer {mx / 2**20:.0f} MiB)",
                  flush=True)
        else:
            if key not in order:
                order.append(key)
            return
    try:
        p = order.index(key)
    except ValueError:
        return
    res = _resident_bytes()
    ahead = 0
    for d in range(1, len(order)):
        m_id, j = order[(p + d) % len(order)]
        m = _la["mgrs"][m_id]
        if j in m._gpu_layers:
            continue
        b = _layer_bytes(m, j)
        if res + b > _la["budget"]:
            break
        _la["ours"] = True
        try:
            m.prefetch_layer(j, non_blocking=True)
        finally:
            _la["ours"] = False
        res += b
        ahead += 1
    _la["topups"] += 1
    _la["layers_ahead"] += ahead
    _la["peak_ahead"] = max(_la["peak_ahead"], res)
    if _la["topups"] in (1, 100) or _la["topups"] % 2000 == 0:
        print(f"[coordflow-dit] lookahead topups {_la['topups']}, stock prefetches suppressed {_la['suppressed']}, "
              f"layers issued ahead {_la['layers_ahead']}, "
              f"peak offloaded bytes on GPU {_la['peak_ahead'] / 2**30:.2f} GiB", flush=True)


def install_lookahead(module):
    if not LOOKAHEAD:
        return
    cls = module.LayerwiseOffloadManager
    reg = cls.register_forward_hooks

    def register_forward_hooks(self):
        reg(self)
        if not self.enabled:
            return
        _la["mgrs"][id(self)] = self
        layers = dict(self.model.named_modules())[self.layers_attr_str]
        for i, layer in enumerate(layers):
            def pre(module_, inp, i=i, mgr=self):          # after the stock pre-hook (and its wait)
                if not torch.cuda.is_current_stream_capturing():
                    _topup(mgr, i)
            self._forward_hooks.append(layer.register_forward_pre_hook(pre))
    cls.register_forward_hooks = register_forward_hooks
    print("[coordflow-dit] byte-budget lookahead prefetch on", flush=True)
