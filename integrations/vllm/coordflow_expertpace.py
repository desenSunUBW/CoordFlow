"""COORDFLOW_EXPERT_PACE=1: host->GPU expert copies paced into the gaps between collectives -- for
vLLM's prefetch expert offloading and for coordflow_moeoffload's "ours" transfer.

A layer's copy is a job. After each eagerly run collective, a piece of the queued jobs goes on
the copy stream, after that collective; the next collective waits for it (two-way exclusion, by
events only). A piece is sized to the gap that follows the collective -- COORDFLOW_EXPERT_FILL x
the gap learned for that collective's position in the forward x 22 GB/s -- but never below what
the oldest job still needs divided by the gaps left before its deadline (the deadline floor),
so no job is left for a flush while compute waits. When a layer needs its experts and pieces
are still queued, the rest goes at once (exposed). Forwards replayed as CUDA graphs are left
to vLLM: before one starts, every queued piece is issued and waited for, so the graph never
reads a half-written buffer.

COORDFLOW_EXPERT_GAP=0: one fixed COORDFLOW_EXPERT_PIECE_MB piece per collective (the first version).
COORDFLOW_EXPERT_PACE=chunkflow: ChunkFlow re-implemented (fixed 16 MB chunks that fill the gap,
collectives never wait for them).
"""
import collections
import os
import time

import torch

from coordflow import measure

MODE = os.environ.get("COORDFLOW_EXPERT_PACE", "")
ON = MODE in ("1", "chunkflow")
CHUNKFLOW = MODE == "chunkflow"
PIECE = int(float(os.environ.get("COORDFLOW_EXPERT_PIECE_MB", "16" if CHUNKFLOW else "32")) * (1 << 20))
_stats = dict(jobs=0, pieces=0, gap_releases=0, deadline_flushes=0, graph_flushes=0, deadline_bytes=0)


class _Job:
    def __init__(self, off, pairs, gaps=2):
        self.off = off                 # vLLM's _ModuleOffloader
        self.pairs = pairs             # [(dst uint8 flat, src uint8 flat)]
        self.i, self.o = 0, 0          # next pair, offset inside it
        self.gaps = gaps               # collective gaps expected before its deadline
        self.n = 0                     # gaps it has been offered so far
        self.pieces = self.skips = 0   # (COORDFLOW_EXPERT_DEBUG) pieces released / gaps skipped as head
        self.fwd0 = pacer.nreset if "pacer" in globals() else 0

    def done(self):
        return self.i >= len(self.pairs)

    def left(self):
        return sum(d.numel() for d, _ in self.pairs[self.i:]) - self.o


class Pacer:
    def __init__(self):
        self.q = collections.deque()
        self.inflight = None
        self.copy_stream = None
        # the gap after each collective (ms, EMA), by (position in the forward, bit length of the
        # step's largest DP batch): under DP a step's gaps follow its batch, and one EMA per
        # position averages small and large steps (pieces sized for a large step overran small
        # ones); by position alone as the fallback for a batch size not seen yet
        self.gap, self.gap_pos = {}, {}
        self.b = self.last_b = 0
        self.marks = collections.deque()           # (position, end of collective, start of the next)
        self._free = []                            # timing events the gap learning has read: reused
        self.last_end = None
        self.k = 0
        self.nreset = 0                            # forwards started
        self.colls = 0                             # eager collectives seen, every rank alike
        self.waits = collections.deque()           # debug: (kind, compute stream ready, piece done)
        self.wait_ms = collections.Counter()
        self.flushlog = []

    def pending(self):
        return bool(self.q)

    def submit(self, off):
        pairs = []
        for _, p in off._param_offloaders.items():
            dst = p._gpu_buffer.view(-1).view(torch.uint8)
            src = p._cpu_storage.view(-1).view(torch.uint8)
            pairs.append((dst, src))
        self.copy_stream = off.copy_stream
        self.q.append(_Job(off, pairs))
        _stats["jobs"] += 1
        if _stats["jobs"] in (12, 1200, 12000):
            print(f"[coordflow-expert] {_stats}", flush=True)

    def _piece(self, budget, after):
        """Issue up to `budget` bytes (None: all) of the oldest job(s), after `after`."""
        with measure.cpu("chunk"):          # cut the chunk and issue its copies (nested: out of the hook's category)
            return self._piece_(budget, after)

    def _piece_(self, budget, after):
        st = self.copy_stream
        st.wait_event(after)
        sent = 0
        m0 = measure.event(st)
        if self.q:
            self._cat = "mig" if hasattr(self.q[0], "take") else "h2d"
        with torch.cuda.stream(st):
            while self.q and (budget is None or sent < budget):
                job = self.q[0]
                if budget is not None and getattr(job, "hold", False):
                    break                         # its turn is its last step before the commit
                if hasattr(job, "take"):          # picks its own copies (coordflow_eplb: by source)
                    sent += job.take(None if budget is None else budget - sent, self.colls)
                    if not job.done():
                        break                     # nothing more of it in this gap
                else:
                    dst, src = job.pairs[job.i]
                    m = dst.numel() - job.o if budget is None else min(dst.numel() - job.o, budget - sent)
                    dst[job.o:job.o + m].copy_(src[job.o:job.o + m], non_blocking=True)
                    sent += m
                    job.o += m
                    if job.o >= dst.numel():
                        job.i, job.o = job.i + 1, 0
                if job.done():
                    job.off._copy_done_event.record(st)
                    job.off._event_valid_for_eager = True
                    self.q.popleft()
        ev = torch.cuda.Event(enable_timing=self.DEBUG)
        ev.record(st)
        measure.xfer(self._cat, m0, measure.event(st), sent)
        _stats["pieces"] += 1
        if self.DEBUG and self.q:
            self.q[0].pieces += 1
        return ev, sent

    def _now(self):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        return ev

    def _tev(self):
        """A timing event for the gap learning: one it has already read, else a new one."""
        return self._free.pop() if self._free else torch.cuda.Event(enable_timing=True)

    # COORDFLOW_EXPERT_GAP=1: each release is sized to the gap that follows the collective
    # (FILL x learned gap x BW, per position of the collective in the forward), as the
    # diffusion and KV pacers do; otherwise one fixed PIECE per collective.
    GAP = os.environ.get("COORDFLOW_EXPERT_GAP", "1") == "1"
    FILL = float(os.environ.get("COORDFLOW_EXPERT_FILL", "0.9"))
    # A piece costs host time to issue whatever its size (measured, EMA). A gap is used only for a
    # piece big enough that this cost is at most HOST_FRAC of the piece's transfer time; smaller
    # gaps are skipped and their bytes go in the next larger gap (or at the deadline floor).
    HOST_FRAC = float(os.environ.get("COORDFLOW_EXPERT_HOST_FRAC", "0.2"))
    # COORDFLOW_EXPERT_GAP_LOW=1: size pieces to a low quantile of each gap instead of its mean, so a
    # piece rarely outlasts its gap (an overrun makes the next collective wait)
    LOW = os.environ.get("COORDFLOW_EXPERT_GAP_LOW", "0") == "1"
    # COORDFLOW_EXPERT_HOST_AHEAD=1: a gap piece only while the host is ahead of the GPU (the compute
    # before this collective has not finished when the piece would be issued). A host-bound rank
    # -- an idle DP rank's dummy forward -- reaches every collective at host speed, so the host
    # time a piece costs there delays the collective on every rank
    HOST_AHEAD = os.environ.get("COORDFLOW_EXPERT_HOST_AHEAD", "0") == "1"
    # COORDFLOW_EXPERT_EXCL=0 (ablation): a collective no longer waits for the piece in flight, so
    # an overrun shares the link with it (no two-way exclusion)
    EXCL = os.environ.get("COORDFLOW_EXPERT_EXCL", "1") == "1"
    _ready = None
    host_ms = 0.0
    BW = 22e9

    DEBUG = os.environ.get("COORDFLOW_EXPERT_DEBUG") == "1"
    _cat = "h2d"                                   # COORDFLOW_MEASURE: what the pieces carry

    def _drain_waits(self):
        while self.waits and self.waits[0][1].query() and self.waits[0][2].query():
            kind, a, b = self.waits.popleft()
            self.wait_ms[kind] += max(0.0, a.elapsed_time(b))
            self.wait_ms[kind + "_n"] += 1

    def forward_reset(self):
        self.nreset += 1
        if self.DEBUG:
            self._drain_waits()
        if getattr(self, "k", 0) > 1:          # eager collectives of the last eager forward
            self.last_k = self.k
        if self.DEBUG and getattr(self, "k", 0):
            self.__dict__.setdefault("ncoll", collections.Counter())[self.k] += 1
            self.nfwd = getattr(self, "nfwd", 0) + 1
            if self.nfwd % 100 == 0 and torch.distributed.get_rank() == 0:
                v = sorted(self.gap_pos.values())
                print(f"[coordflow-expert] host issue cost per piece {self.host_ms:.2f} ms; "
                      f"{self.nfwd} eager forwards; collectives/forward "
                      f"{dict(self.ncoll.most_common(4))}; gap ms min/p50/max "
                      f"{v[0]:.2f}/{v[len(v) // 2]:.2f}/{v[-1]:.2f} over {len(v)} positions; first "
                      f"{ {k: round(self.gap_pos[k], 2) for k in sorted(self.gap_pos)[:6]} }; "
                      f"{len(self.gap)} (position, batch) cells; {_stats}; "
                      f"GPU waits ms {dict((k, round(v_, 1)) for k, v_ in self.wait_ms.items())}", flush=True)
                if self.nfwd % 500 == 0 and self.flushlog:
                    print(f"[coordflow-expert] deadline flushes: {self.flushlog}", flush=True)
        self.k = 0

    def _new_forward(self):
        """Idle DP ranks run dummy forwards that skip _model_forward (no forward_start): a
        collective under a new forward context starts a new forward."""
        try:
            ctx = _forward_context()
        except Exception:                       # not inside a forward
            return
        if ctx is not getattr(self, "_ctx", None):
            self._ctx = ctx
            md = getattr(ctx, "dp_metadata", None)
            self.b = min(15, int(md.num_tokens_across_dp_cpu.max()).bit_length()) if md is not None else 0
            if self.k:
                self.forward_reset()

    @measure.timed("sched")
    def before_collective(self):
        self._new_forward()
        if self.GAP:
            with measure.cpu("profile"):              # the interval profiler, timed apart from the rest of the hook
                s = self._tev()
                s.record(torch.cuda.current_stream())     # the link is free from the last collective until here
                self._ready = s
                if getattr(self, "last_end", None) is not None:
                    self.marks.append(((self.last_k, self.last_b), self.last_end, s))
                    self.last_end = None
                while self.marks and self.marks[0][1].query() and self.marks[0][2].query():
                    k, a, b = self.marks.popleft()
                    g = a.elapsed_time(b)
                    self._free.extend(x for x in (a, b) if x is not s)
                    if 0 <= g < 1000:
                        for d, key in ((self.gap, k), (self.gap_pos, k[0])):
                            v = d.get(key)
                            if v is None:
                                d[key] = g
                            elif self.LOW:                # a low quantile: down fast, up slowly
                                d[key] = 0.5 * v + 0.5 * g if g < v else 0.95 * v + 0.05 * g
                            else:
                                d[key] = 0.8 * v + 0.2 * g
        if self.inflight is not None:
            if self.DEBUG:                       # on the GPU: did the collective wait for it?
                rdy = torch.cuda.Event(enable_timing=True)
                rdy.record(torch.cuda.current_stream())
                self.waits.append(("coll", rdy, self.inflight))
            if self.EXCL and not self.inflight.query():   # the collective waits for the transfer in flight
                measure.wait_event(torch.cuda.current_stream(), self.inflight, self._cat)
            self.inflight = None

    @measure.timed("sched")
    def after_collective(self):
        self.colls += 1
        if not self.GAP:
            if self.q:
                self.inflight, _ = self._piece(PIECE, self._now())
                _stats["gap_releases"] += 1
            return
        with measure.cpu("profile"):                  # the interval profiler's mark: this collective's end
            e = self._tev()
            e.record(torch.cuda.current_stream())
        k = getattr(self, "k", 0)
        self.last_end, self.last_k, self.last_b = e, k, self.b
        self.k = k + 1
        if self.q and not getattr(self.q[0], "boundary_only", False) and not getattr(self.q[0], "hold", False):
            with measure.cpu("decide"):   # predict the gap, size the chunk, deadline floor, release or stop early
                g = self.gap.get((k, self.b))
                if g is None:
                    g = self.gap_pos.get(k)
                budget = PIECE if g is None else int(self.FILL * g * 1e-3 * self.BW)
                head = self.q[0]
                left = head.left_for(self.colls) if hasattr(head, "left_for") else head.left()
                floor = -(-left // max(1, head.gaps - head.n))   # meet the deadline over the gaps left
                for j in self.q:
                    j.n += 1
                forced = floor > budget
                if forced:
                    _stats["floor_releases"] = _stats.get("floor_releases", 0) + 1
                    budget = floor
                bmin = int(self.host_ms / self.HOST_FRAC * 1e-3 * self.BW) if self.host_ms else 0
                ahead = not (self.HOST_AHEAD and self._ready is not None and self._ready.query())
                if not ahead and not forced:
                    _stats["host_behind_skips"] = _stats.get("host_behind_skips", 0) + 1
                elif budget >= (1 << 20) and (budget >= bmin or forced):
                    t0 = time.perf_counter()
                    self.inflight, sent = self._piece(budget, e)
                    dt = (time.perf_counter() - t0) * 1e3
                    self.host_ms = dt if not self.host_ms else 0.8 * self.host_ms + 0.2 * dt
                    _stats["gap_releases"] += 1
                    _stats["gap_bytes"] = _stats.get("gap_bytes", 0) + sent
                elif budget >= (1 << 20):
                    _stats["host_skips"] = _stats.get("host_skips", 0) + 1   # not worth its host cost here
                    head.skips += 1

    @measure.timed("sched")
    def flush_for(self, off):
        """`off`'s layer is about to run: whatever of its copy is still queued goes now."""
        if any(j.off is off for j in self.q):
            left = sum(j.left() for j in self.q)
            if self.DEBUG and len(self.flushlog) < 40:
                j = next(j for j in self.q if j.off is off)
                self.flushlog.append(dict(left_mb=j.left() >> 20, all_mb=left >> 20, offered=j.n,
                                          gaps=j.gaps, pieces=j.pieces, skips=j.skips,
                                          fwds=self.nreset - j.fwd0, queued=len(self.q)))
            self._piece(None, self._now())
            _stats["deadline_flushes"] += 1
            _stats["deadline_bytes"] += left

    @measure.timed("sched")
    def flush_now(self):
        """Everything queued goes now (an idle step's boundary); the next collective waits for it."""
        if self.q:
            left = sum(j.left() for j in self.q)
            self.inflight, _ = self._piece(None, self._now())
            _stats["idle_flushes"] = _stats.get("idle_flushes", 0) + 1
            _stats["idle_bytes"] = _stats.get("idle_bytes", 0) + left

    @measure.timed("sched")
    def flush_all(self, wait):
        """A CUDA-graph forward follows. Jobs it reads must be complete; background jobs (EPLB
        staging, which no graph reads) wait for the next eager forward's gaps instead."""
        if self.q and not all(getattr(j, "background", False) for j in self.q):
            ev, _ = self._piece(None, self._now())
            if wait:
                measure.wait_event(torch.cuda.current_stream(), ev, self._cat)
            _stats["graph_flushes"] += 1


class ChunkFlow(Pacer):
    """ChunkFlow (arXiv 2605.11335) re-implemented from its description, on the main
    thread. Its runtime streams fixed-size chunks back to back on the copy stream and,
    before each chunk, if a collective is in flight, makes the copy stream wait for the
    collective's completion; in-flight chunks are never stopped, so a collective may
    start under one, and collectives never wait for chunks.

    The GPU schedule this produces: copies fill every gap between collectives and pause
    while a collective runs. Emulated here from the collective hooks: after each
    collective, the copy stream waits for its completion, then gets as many chunks as
    fit the gap measured so far (moving average of the last completed gaps), so the
    copy stream keeps streaming through the gap and at most about one chunk overlaps the
    next collective. (A Python worker thread, the first attempt, starves on the GIL
    during eager forwards and issued almost nothing until each layer's deadline.)
    Deadline flush and flush before CUDA-graph replays as in Pacer (ours)."""

    BW = 22e9                                      # host->GPU bytes/s alone, measured

    def __init__(self):
        super().__init__()
        self.gap_ms = 2.0
        self.marks = collections.deque()           # (end of collective i, start of i+1)
        self.last_end = None

    def before_collective(self):
        if self.last_end is not None:
            s = torch.cuda.Event(enable_timing=True)
            s.record(torch.cuda.current_stream())
            self.marks.append((self.last_end, s))
            self.last_end = None
        while self.marks and self.marks[0][1].query():   # learn gap lengths from finished pairs
            a, b = self.marks.popleft()
            g = a.elapsed_time(b)
            if 0 < g < 50:
                self.gap_ms = 0.8 * self.gap_ms + 0.2 * g

    def after_collective(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record(torch.cuda.current_stream())
        self.last_end = e
        if self.q:
            n = max(1, int(round(self.gap_ms * 1e-3 * self.BW / PIECE)))
            self._piece(n * PIECE, e)
            _stats["gap_releases"] += 1


def _forward_context():
    from vllm.forward_context import get_forward_context
    return get_forward_context()


pacer = ChunkFlow() if CHUNKFLOW else Pacer()


def install(module):
    """vllm.model_executor.offloader.prefetch"""
    if not ON:
        return
    mo, po = module._ModuleOffloader, module.PrefetchOffloader
    start = mo.start_onload_to_static

    def start_onload_to_static(self):
        if torch.cuda.is_current_stream_capturing():
            return start(self)
        self._prefetch_in_capture = False
        pacer.submit(self)
    mo.start_onload_to_static = start_onload_to_static

    wait = po._wait_for_layer

    def _wait_for_layer(self, layer_idx):
        if not torch.cuda.is_current_stream_capturing():
            pacer.flush_for(self.module_offloaders[layer_idx])
        return wait(self, layer_idx)
    po._wait_for_layer = _wait_for_layer

    sync = po.sync_prev_onload

    def sync_prev_onload(self):
        pacer.flush_all(wait=False)
        return sync(self)
    po.sync_prev_onload = sync_prev_onload
    print(f"[coordflow-expert] expert copies: {'ChunkFlow (yield to collectives)' if CHUNKFLOW else 'paced into collective gaps'}, "
          f"{PIECE >> 20} MiB pieces", flush=True)


def forward_start(graph):
    if ON:
        if graph:
            pacer.flush_all(wait=True)
        if hasattr(pacer, "forward_reset"):
            pacer.forward_reset()
