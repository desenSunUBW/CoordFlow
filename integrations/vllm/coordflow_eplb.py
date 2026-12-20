"""COORDFLOW_EPLB_XFER=online COORDFLOW_EPLB_ONLINE_MODE=paced: EPLB rearrangements while serving, with
every design that applies (needs COORDFLOW_EXPERT_PACE=1 for the pacer and its collective hooks):

* producer/consumer migration: each rank pulls the experts its slots will host straight from
  the peers' live weights -- they do not change until the commit -- one contiguous copy per
  expert slot and weight tensor, on the copy engine. No packing on the sender, no cross-rank
  handshake before a pull;
* paced, two-way: a layer's pulls are one job of coordflow_expertpace.Pacer -- pieces sized to the
  learned gap after each eager collective, a deadline floor (the job must finish within the
  collectives of its LAG forwards), and every collective waits for the piece in flight. Pulls run
  under attention and expert compute, never under an exchange (the MoE exchange included);
* rotation by time slot: in the gap after the c-th collective every rank pulls only from rank
  me + 1 + c mod (G - 1), so each GPU's outbound link has one reader at any moment (_MigJob);
* idle steps: a step with no eager collective (CUDA-graph replays, idle DP ranks' dummy
  batches) has no gaps, but the GPU and the link are nearly idle: everything queued goes at its
  boundary, as the serial migration moves its layer, and commits at the next step. Paced's
  limit is serial;
* per-layer commit: COORDFLOW_EPLB_LAYERS_PER_STEP layers start per eager step and commit
  COORDFLOW_EPLB_LAG (2) eager steps later -- one step is too short when a DP rank's batch is tiny
  (its forward has few gaps to pull in); every rank sees the same eager and idle steps.
  At the commit every rank first issues whatever of the layer's pulls is still queued, then
  a 1-element all-reduce on the compute stream confirms every rank's pulls have landed -- no
  rank overwrites a slot a peer is still reading -- then the changed slots are copied in place
  from staging (CUDA graphs keep their addresses) and vLLM's maps for that layer are swapped.

Every wait is on work already issued: the all-reduce follows each rank's own flush.
"""
import os

import collections

import numpy as np
import torch
import torch.distributed as dist

from coordflow import measure
from coordflow.frontends.migrate import plan_layer

_peers = {}


def _peer_weights(weights, group, cpu_group):
    """peer[r][l][t]: rank r's weight tensor t of layer l, mapped here for copy-engine reads.
    Exported once per consumer (torch's IPC reference counting expects each export to be
    rebuilt exactly once) and rebuilt under the owner's device, the mapping CE reads at full
    speed."""
    key = id(weights[0][0])
    if key in _peers:
        return _peers[key]
    from torch.multiprocessing import reductions as red
    G, me = dist.get_world_size(group), dist.get_rank(group)
    flat = [t.data for layer in weights for t in layer]
    mine = {r: [red.reduce_tensor(t) for t in flat] for r in range(G) if r != me}
    allp = [None] * G
    dist.all_gather_object(allp, mine, group=cpu_group)
    T = len(weights[0])
    peer = {}
    for r in range(G):
        if r == me:
            continue
        rebuilt = [fn(*args) for fn, args in allp[r][me]]
        peer[r] = [rebuilt[l * T:(l + 1) * T] for l in range(len(weights))]
    torch.cuda.synchronize()
    dist.barrier(group=group)
    _peers[key] = peer
    return peer


class _Owner:
    """What coordflow_expertpace's jobs report completion to."""

    def __init__(self):
        self._copy_done_event = torch.cuda.Event(enable_timing=os.environ.get("COORDFLOW_EXPERT_DEBUG") == "1")
        self._event_valid_for_eager = False
        self.jobs = 0


class _MigJob:
    """One layer's pulls, as a job of coordflow_expertpace.Pacer. In the gap after the c-th eager
    collective every rank pulls only from rank (me + 1 + c mod (G - 1)) mod G: at any moment each
    GPU's outbound link has one reader, however far each rank has got. (One fixed pull order per
    rank drifts apart across ranks; two readers on one link halve both, and the pieces overran
    their gaps by about their own length, 0.87 ms each.) Copies inside the rank go in any gap."""
    background = True                 # no CUDA graph reads the staging: graph steps need not wait
    # COORDFLOW_EPLB_IN_FORWARD=0 (diagnostic): no pieces in the gaps; everything goes at the commit
    # boundary, as the serial migration does
    boundary_only = os.environ.get("COORDFLOW_EPLB_IN_FORWARD", "1") == "0"
    # COORDFLOW_EPLB_ROTATE=0 (ablation): no time slots -- every piece pulls from all sources at
    # once, each on its own copy stream (the unscheduled all-pairs pattern)
    rotate = os.environ.get("COORDFLOW_EPLB_ROTATE", "1") == "1"
    _side = []                        # rotate=0: a copy stream per source rank
    hold = False                      # set by PacedMigration: not yet in its last eager step

    def __init__(self, own, pairs, G, me, gaps, fwd0=0):
        self.off, self.G, self.me, self.gaps, self.fwd0 = own, G, me, gaps, fwd0
        self.n = self.pieces = self.skips = 0
        self.by = collections.defaultdict(collections.deque)   # source rank (None: local) -> [dst, src, offset]
        for src, d, v in pairs:
            self.by[src].append([d, v, 0])

    def _src(self, c):
        return (self.me + 1 + c % (self.G - 1)) % self.G

    @staticmethod
    def _bytes(q):
        return sum(d.numel() - o for d, _, o in q)

    def done(self):
        return not any(self.by.values())

    def left(self):
        return sum(self._bytes(q) for q in self.by.values())

    def left_for(self, c):
        """What the deadline floor spreads over the gaps left: this slot's source gets one gap in
        G - 1 of them."""
        if not self.rotate:
            return self.left()
        return self._bytes(self.by.get(self._src(c), ())) * (self.G - 1) + self._bytes(self.by.get(None, ()))

    @staticmethod
    def _drain(q, budget):
        """Copies from queue `q` on the current stream, up to `budget` bytes (None: all)."""
        sent = 0
        while q and (budget is None or sent < budget):
            e = q[0]
            d, v, o = e
            m = d.numel() - o if budget is None else min(d.numel() - o, budget - sent)
            d[o:o + m].copy_(v[o:o + m], non_blocking=True)
            sent += m
            e[2] += m
            if e[2] >= d.numel():
                q.popleft()
        return sent

    def take(self, budget, c):
        """Up to `budget` bytes of copies on the current stream: the local ones, then this slot's
        source (budget None: everything left, every source)."""
        if not self.rotate:
            return self._take_all(budget)
        srcs = [None, self._src(c)] if budget is not None else [None] + [(self.me + p) % self.G for p in range(1, self.G)]
        sent = 0
        for src in srcs:
            sent += self._drain(self.by.get(src), None if budget is None else budget - sent)
        return sent

    def _take_all(self, budget):
        """rotate=0: the budget split over every source with copies left, each source's share on
        its own copy stream forked from the current one and joined back into it."""
        cur = torch.cuda.current_stream()
        srcs = [s for s, q in self.by.items() if q]
        share = None if budget is None else max(1, budget // max(1, len(srcs)))
        while len(self._side) < self.G:
            self._side.append(torch.cuda.Stream())
        sent = 0
        for src in srcs:
            st = cur if src is None else self._side[src]
            if st is not cur:
                st.wait_stream(cur)
            with torch.cuda.stream(st):
                sent += self._drain(self.by[src], share)
        for src in srcs:
            if src is not None:
                cur.wait_stream(self._side[src])
        return sent


# COORDFLOW_EPLB_ALAP=1: a layer takes gap pieces only in its last eager step before its commit.
# Idle steps move everything for free, and at 8 req/s three steps in four are idle; a gap piece
# is not free (measured: greedy gap pieces cost 20-40 ms of mean TTFT there), so a layer waits
# for an idle step as long as its deadline allows. With no idle steps (saturation) every layer
# still gets a whole forward's gaps.
ALAP = os.environ.get("COORDFLOW_EPLB_ALAP", "1") == "1"
# COORDFLOW_EPLB_IDLE_FLUSH=0 (ablation): idle steps do not move anything; layers go at their commit
IDLE_FLUSH = os.environ.get("COORDFLOW_EPLB_IDLE_FLUSH", "1") == "1"


class PacedMigration:
    """The same interface as coordflow.frontends.OnlineMigration (advance / done / finish)."""

    def __init__(self, old, new, weights, staging, commit, group, cpu_group, pacer, lag=2):
        self.old, self.new, self.weights, self.staging = old, new, weights, staging
        self.commit = commit
        self.group = group
        self.G, self.me = dist.get_world_size(group), dist.get_rank(group)
        self.peer = _peer_weights(weights, group, cpu_group)
        self.pacer = pacer
        self._colls = None
        if pacer.copy_stream is None:
            pacer.copy_stream = torch.cuda.Stream()
        self.todo = [l for l in range(len(weights)) if not np.array_equal(old[l], new[l])]
        self.skipped = [l for l in range(len(weights)) if l not in set(self.todo)]
        self.inflight = []             # [layer, staging set, changed slots, owner, due eager step, idle-flushed at step]
        self.esteps = 0                # eager steps seen
        self.lag = max(1, lag)
        self.free = list(range(len(staging)))
        self.flag = torch.ones(1, device=weights[0][0].device)
        self.received = 0
        self.steps = 0
        self.pulled_bytes = 0

    def done(self):
        return not self.todo and not self.inflight

    def _pairs(self, l, k):
        """(source rank or None, staging rows, source slots) byte views for layer l into staging
        set k, and the slots that change, in staging-row order."""
        layer = self.weights[l]
        per = layer[0].shape[0]
        views = [t.data.view(per, -1).view(torch.uint8) for t in layer]
        stage = [t.view(per, -1).view(torch.uint8) for t in self.staging[k]]
        xfer, local = plan_layer(self.old[l], self.new[l], self.G, per)
        runs, changed = [], []                      # (source rank or None, source slot, staging row)
        for r, s, d in local:                       # already on this rank, another slot
            if r == self.me:
                runs.append((None, s, len(changed)))
                changed.append(d)
        # from the peers' live weights; _MigJob decides which source each gap pulls from
        mine = [x for x in xfer if x[1] == self.me]
        mine.sort(key=lambda x: ((x[0] - self.me) % self.G, x[2]))
        for src, dst, ss, ds in mine:
            runs.append((src, ss, len(changed)))
            changed.append(ds)
            self.received += 1
        # consecutive slots of one source landing in consecutive staging rows: one copy (each copy
        # costs host time to issue, whatever its size)
        merged = []
        for src, ss, row in runs:
            m = merged[-1] if merged else None
            if m and m[0] == src and m[1] + m[3] == ss and m[2] + m[3] == row:
                m[3] += 1
            else:
                merged.append([src, ss, row, 1])
        pairs = []
        for src, ss, row, n in merged:
            for t, st in enumerate(stage):
                sv = views[t] if src is None else self.peer[src][l][t].view(per, -1).view(torch.uint8)
                pairs.append((src, st[row:row + n].reshape(-1), sv[ss:ss + n].reshape(-1)))
        self.copies = getattr(self, "copies", 0) + len(pairs)
        return pairs, changed

    @measure.timed("mig")
    def advance(self, force=False):
        """Once per model step, on the thread that issues the forward pass.

        After an eager step (its gaps were offered) a layer is due LAG eager steps after it
        started; what it still lacks goes at the commit. A step with no eager collective
        (CUDA-graph replays, the dummy batches of idle DP ranks: 3 steps in 4 at 8 req/s) offered
        no gaps, but the GPU and the link are nearly idle there: everything queued goes at once,
        at this boundary -- as the serial migration moves its layer; paced's limit is serial --
        and those layers commit at the next step. Every rank sees the same eager and idle steps
        (vLLM syncs the CUDA-graph mode across DP ranks), so every rank commits together."""
        c = self.pacer.colls
        eager = c != self._colls
        self._colls = c
        if eager:
            self.esteps += 1
        cur = torch.cuda.current_stream()

        def ready(x):
            return force or x[4] <= self.esteps or (x[5] is not None and x[5] < self.steps)
        due = [x for x in self.inflight if ready(x)]
        self.inflight = [x for x in self.inflight if not ready(x)]
        for l, k, changed, own, _, _ in due:                     # 1. commit what is due
            if own.jobs:
                self.pacer.flush_for(own)                        # the rest of its pulls, now
                if self.pacer.DEBUG and own._event_valid_for_eager:   # the commit's wait on the GPU
                    rdy = torch.cuda.Event(enable_timing=True)
                    rdy.record(cur)
                    self.pacer.waits.append(("commit", rdy, own._copy_done_event))
                m0 = measure.event(cur)                          # the commit waits for its pulls
                if own._event_valid_for_eager:
                    cur.wait_event(own._copy_done_event)
                else:
                    cur.wait_stream(self.pacer.copy_stream)
                measure.wait("mig", m0, measure.event(cur))
            dist.all_reduce(self.flag, group=self.group)        # every rank's pulls have landed
            if changed:
                per = self.weights[l][0].shape[0]
                ix = torch.tensor(changed, dtype=torch.int64).pin_memory().to(self.flag.device,
                                                                               non_blocking=True)
                for t, s_ in zip(self.weights[l], self.staging[k]):
                    v = t.data.view(per, -1)
                    v.index_copy_(0, ix, s_.view(per, -1)[:len(changed)])
            self.commit(l)
            self.free.append(k)
        for l in self.skipped:                                   # unchanged layers: map only
            self.commit(l)
        self.skipped = []
        n = max(1, len(self.staging) // self.lag) if eager else len(self.free)
        for _ in range(min(n, len(self.free), len(self.todo))):  # 2. start the next layers
            k = self.free.pop(0)
            l = self.todo.pop(0)
            pairs, changed = self._pairs(l, k)
            own = _Owner()
            if pairs:
                ev = torch.cuda.Event()
                ev.record(cur)                                   # staging set k is free (committed above)
                self.pacer.copy_stream.wait_event(ev)
                gaps = max(1, getattr(self.pacer, "last_k", 0) or 48) * self.lag
                job = _MigJob(own, pairs, self.G, self.me, gaps, self.pacer.nreset)
                self.pacer.q.append(job)
                own.jobs += 1
                own.job = job
                self.pulled_bytes += sum(d.numel() for _, d, _ in pairs)
            self.inflight.append([l, k, changed, own, self.esteps + self.lag, None])
        for x in self.inflight:                                  # gap pieces only in the last eager step
            job = getattr(x[3], "job", None)
            if job is not None:
                job.hold = ALAP and x[4] - self.esteps > 1
        if not eager and not force and IDLE_FLUSH:               # 3. an idle step: all of it, now
            idle = [x for x in self.inflight if x[5] is None]
            if idle:
                self.pacer.flush_now()
                for x in idle:
                    x[5] = self.steps
        self.steps += 1
        if self.done() and self.pacer.DEBUG and self.me == 0 and not getattr(self, "_reported", False):
            self._reported = True                                # what the migration cost the GPU so far
            import coordflow_expertpace
            self.pacer._drain_waits()
            print(f"[coordflow-eplb] paced rearrangement done (rotate {_MigJob.rotate}, in-forward "
                  f"{not _MigJob.boundary_only}, idle flush {IDLE_FLUSH}, ALAP {ALAP}, exclusion "
                  f"{getattr(self.pacer, 'EXCL', None)}): GPU waits ms "
                  f"{ {k: round(v, 1) for k, v in self.pacer.wait_ms.items()} }; {coordflow_expertpace._stats}",
                  flush=True)
        return self.done()

    def finish(self):
        """Drain: commit everything (the next forwards wait for it)."""
        while not self.done():
            self.advance(force=True)
