"""COORDFLOW_LINK_PACE=1: KV offload transfers paced into the gaps between collectives.

Measured on Qwen3-30B TP4, 30K-token sessions: an eager prefill forward runs
97 collectives that take 52-58% of it; the compute gaps between them are
2.3-2.8 ms (median). A collective that meets a KV transfer on the link takes
24-29 ms instead of 2.3-2.6. Handing the link to the transfer exclusively
(coordflow_link's lease / global gate) stalls compute for the whole transfer --
with 0.5-0.8 GB reads that lost more than it saved.

Here a transfer never runs under a collective and never stalls compute for
more than one piece:

  collective i issued  ->  event E_i on the compute stream
  next piece (COORDFLOW_PACE_MB, loads first) on the transfer stream, after E_i
  collective i+1 waits for that piece          (one gap, ~2.5 ms)

Every wait is on work already issued, so nothing can deadlock. TP ranks run
the same collectives, so the gaps line up across GPUs without any shared
state. Forwards replayed as CUDA graphs (decode) have no such hook and small
collectives: pending pieces are released at their start. So is everything
pending when the engine steps without a forward.

vLLM's own completion check (get_finished / wait) is replaced so that a
transfer counts as done only once its last piece has landed.
"""
import collections
import os

import numpy as np
import torch

ON = os.environ.get("COORDFLOW_LINK_PACE") == "1"
PIECE = int(float(os.environ.get("COORDFLOW_PACE_MB", "40")) * (1 << 20))
# which directions are paced; the others keep vLLM's own issue path (and, with
# COORDFLOW_LINK=1, coordflow_link's exclusive lease): e.g. "store" = loads go at once
# and own the link, stores fill the gaps
DIRS = set(os.environ.get("COORDFLOW_PACE_DIRS", "load,store").split(","))
IN, OUT = 0, 1
_stats = dict(jobs=0, pieces=0, gap_releases=0, flushes=0, bytes=0)


class _Job:
    def __init__(self, d, fn, src, dst, sizes, kw):
        self.d, self.fn, self.src, self.dst, self.sizes, self.kw = d, fn, src, dst, sizes, kw
        self.ends = np.cumsum(sizes.numpy())
        self.pos = 0                      # next descriptor to issue
        self.done = None                  # event after the last piece, once issued

    def finished(self):
        return self.done is not None and self.done.query()


class Pacer:
    def __init__(self):
        self.streams = {IN: torch.cuda.Stream(), OUT: torch.cuda.Stream()}
        self.q = {IN: collections.deque(), OUT: collections.deque()}
        self.inflight = []                # events of pieces issued in the current gap
        self.forwards = 0

    def pending(self):
        return bool(self.q[IN] or self.q[OUT])

    def submit(self, job):
        self.q[job.d].append(job)
        _stats["jobs"] += 1

    def _piece(self, job, budget, after):
        st = self.streams[job.d]
        st.wait_event(after)
        base = job.ends[job.pos - 1] if job.pos else 0
        j = int(np.searchsorted(job.ends, base + budget, side="right"))
        j = min(len(job.ends), max(job.pos + 1, j))
        with torch.cuda.stream(st):
            job.fn(job.src[job.pos:j], job.dst[job.pos:j], job.sizes[job.pos:j], **job.kw)
        nbytes = int(job.ends[j - 1] - base)
        job.pos = j
        ev = torch.cuda.Event()
        ev.record(st)
        if job.pos >= len(job.ends):
            job.done = ev
            self.q[job.d].popleft()
        _stats["pieces"] += 1
        _stats["bytes"] += nbytes
        return ev, nbytes

    def _release(self, budget):
        """Issue up to `budget` bytes (None: everything), loads first, after the
        compute stream's current position."""
        after = torch.cuda.Event()
        after.record(torch.cuda.current_stream())
        evs = []
        for d in (IN, OUT):
            while self.q[d] and (budget is None or budget > 0):
                ev, n = self._piece(self.q[d][0], PIECE if budget is None else budget, after)
                evs.append(ev)
                if budget is not None:
                    budget -= n
        return evs

    def before_collective(self):
        cur = torch.cuda.current_stream()
        for ev in self.inflight:
            cur.wait_event(ev)
        self.inflight = []

    def after_collective(self):
        if self.pending():
            self.inflight = self._release(PIECE)
            _stats["gap_releases"] += 1

    def flush(self):
        if self.pending():
            self.inflight += self._release(None)   # the next eager collective waits for them
            _stats["flushes"] += 1


_pacer = None


def pacer():
    global _pacer
    if _pacer is None:
        _pacer = Pacer()
        print(f"[coordflow-pace] KV transfers paced into collective gaps, {PIECE >> 20} MiB per gap",
              flush=True)
    return _pacer


def install_offload(cls):
    """Wrap SingleDirectionOffloadingHandler: copies are queued to the pacer, and
    completion means "all pieces landed"."""
    init = cls.__init__

    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        fn = self._swap_blocks_batch
        d = OUT if self.gpu_to_cpu else IN
        self._pace_jobs = {}
        self._pace_cur = None
        if ("store" if d == OUT else "load") not in DIRS:
            return

        def swap(src, dst, sizes, **k):
            job = _Job(d, fn, src, dst, sizes, k)
            self._pace_jobs[self._pace_cur] = job
            pacer().submit(job)
        self._swap_blocks_batch = swap

    orig_async = cls.transfer_async

    def transfer_async(self, job_id, spec):
        self._pace_cur = job_id
        return orig_async(self, job_id, spec)

    orig_finished = cls.get_finished

    def get_finished(self):
        p = pacer()
        if p.forwards == getattr(self, "_pace_seen", -1) and p.pending():
            p.flush()                    # the engine stepped without a forward: no gaps coming
        self._pace_seen = p.forwards
        hold = []                        # transfers whose pieces have not all landed
        while self._transfers:
            t = self._transfers[0]
            job = self._pace_jobs.get(t.job_id)
            if job is not None and not job.finished():
                break
            self._pace_jobs.pop(t.job_id, None)
            hold.append(self._transfers.popleft())
        rest = list(self._transfers)
        self._transfers.clear()
        self._transfers.extend(hold)
        try:
            return orig_finished(self)
        finally:
            self._transfers.extend(rest)

    def wait(self, job_ids):
        pacer().flush()
        for j in job_ids:
            job = self._pace_jobs.get(j)
            if job is not None and job.done is not None:
                job.done.synchronize()

    cls.__init__ = __init__
    cls.transfer_async = transfer_async
    cls.get_finished = get_finished
    cls.wait = wait


def forward_start(graph):
    """Called at the start of every model forward."""
    p = pacer()
    p.forwards += 1
    if graph and p.pending():
        p.flush()
