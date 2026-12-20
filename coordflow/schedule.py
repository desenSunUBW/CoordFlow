"""Schedulers: turn a ``Plan`` into an ordered list of rounds.

Why rounds. On a PCIe fabric without NVLink, an all-to-all that puts every
edge in flight at once collapses: 4 GPUs behind one host bridge, raw
cudaMemcpyPeerAsync, 96 MB out per GPU --

    12 edges concurrently         14.4-15.9 GB/s per GPU
    3 permutation rounds          24.6 GB/s per GPU   (same as a ring hop)

The bridge forwards a few streams at full rate and many streams badly. So the
model every scheduler here works against is a *port* model: in a round each
rank sends at most one segment and receives at most one segment, and a round
lasts as long as its largest segment. Concurrency beyond that is a separate
knob (``streams`` in the backends) so it can be measured rather than assumed.

Schedulers
----------
``concurrent``  every segment in one round -- the naive all_to_allv.
``rotation``    round k carries i -> (i + k) % G. Exactly a ring: round k is
                hop k. Optimal when the matrix is uniform.
``balanced``    Birkhoff-von Neumann decomposition with preemption. Splits
                segments into pieces so that the total time under the port
                model equals max(largest row sum, largest column sum), the
                lower bound -- the right answer for skewed MoE traffic, where
                heavy segments that share a rotation round would otherwise
                each set that round's length.
``auto``        balanced unless the port model predicts it is worse.

Rates. Given a ``Rates`` (``coordflow.rates``, measured on this node), the port
model is in time rather than bytes: a segment on a slow pair (two switches,
two sockets) is as long as a bigger one on a fast pair, ``balanced`` pairs
segments of equal duration, and the lower bound is the busiest port's time.
Without one, every pair runs at the same rate and bytes are time.

Priority. A plan may carry ``priority[s, d]`` (lower = the consumer on ``d``
needs ``s`` earlier). Rounds can be permuted freely without changing the total
time, so schedulers sort rounds by priority; the backends report a completion
event per source, which is what lets the consumer start on a source as soon as
it lands instead of waiting for the whole collective.
"""
from dataclasses import dataclass, field

import numpy as np

from .plan import Plan, Step


@dataclass
class Schedule:
    world: int
    rounds: list                      # list[list[Step]], off-diagonal only
    local: list = field(default_factory=list)   # src == dst steps
    name: str = ""

    def pulls(self, rank):
        """Steps ``rank`` receives, in round order: [(round, step)]."""
        return [(r, s) for r, rd in enumerate(self.rounds) for s in rd if s.dst == rank]

    def sends(self, rank):
        return [(r, s) for r, rd in enumerate(self.rounds) for s in rd if s.src == rank]

    def port_time(self, bandwidth=1.0, rates=None):
        """Predicted time under the port model: sum over rounds of the
        longest piece, in bytes at the fastest pair's rate (``rates``) or in
        bytes (no rates). Meaningless for ``concurrent`` (one round with many
        edges per port); use only to compare matching schedules."""
        slow = None if rates is None else rates.slow()
        if slow is None:
            return sum(max(s.nbytes for s in rd) for rd in self.rounds if rd) / bandwidth
        return sum(max(s.nbytes * slow[s.src, s.dst] for s in rd) for rd in self.rounds if rd) / bandwidth

    def validate(self, plan):
        """Every byte of every segment covered exactly once, no overlaps."""
        covered = {}
        for st in self.local + [s for rd in self.rounds for s in rd]:
            key = (st.src, st.dst)
            base = plan.segment(st.src, st.dst, 0, 0)
            covered.setdefault(key, []).append(
                (st.src_off - base.src_off, st.dst_off - base.dst_off, st.nbytes))
        for s in range(plan.world):
            for d in range(plan.world):
                want = int(plan.matrix[s, d])
                pieces = sorted(covered.get((s, d), []))
                pos = 0
                for so, do, n in pieces:
                    if so != do or so != pos:
                        raise AssertionError(f"segment {s}->{d}: gap/overlap at {pos} ({pieces})")
                    pos += n
                if pos != want:
                    raise AssertionError(f"segment {s}->{d}: covered {pos} of {want}")
        return True

    def is_matching(self):
        """True if every round respects the port model."""
        for rd in self.rounds:
            srcs = [s.src for s in rd]
            dsts = [s.dst for s in rd]
            if len(set(srcs)) != len(srcs) or len(set(dsts)) != len(dsts):
                return False
        return True


def _local(plan):
    return [plan.segment(r, r) for r in range(plan.world) if plan.matrix[r, r] > 0]


def _round_priority(plan, rd):
    if plan.priority is None or not rd:
        return 0.0
    w = np.array([s.nbytes for s in rd], dtype=np.float64)
    p = np.array([plan.priority[s.src, s.dst] for s in rd])
    return float((w * p).sum() / max(w.sum(), 1.0))


def _sort_rounds(plan, rounds):
    if plan.priority is None:
        return rounds
    return sorted(rounds, key=lambda rd: _round_priority(plan, rd))


def concurrent(plan):
    G = plan.world
    # Source order rotated per receiver, so the first pulls do not all land
    # on rank 0 when the backend caps in-flight copies.
    rd = [plan.segment(s, d) for k in range(1, G) for s in range(G)
          for d in [(s + k) % G] if plan.matrix[s, d] > 0]
    return Schedule(G, [rd] if rd else [], _local(plan), "concurrent")


def rotation(plan):
    G = plan.world
    rounds = []
    for k in range(1, G):
        rd = [plan.segment(i, (i + k) % G) for i in range(G)
              if plan.matrix[i, (i + k) % G] > 0]
        if rd:
            rounds.append(rd)
    return Schedule(G, _sort_rounds(plan, rounds), _local(plan), "rotation")


def _perfect_matching(support):
    """Kuhn's algorithm; returns match[row] = col or None."""
    G = support.shape[0]
    col_of = [-1] * G
    row_of = [-1] * G

    def augment(r, seen):
        for c in np.flatnonzero(support[r]):
            if seen[c]:
                continue
            seen[c] = True
            if row_of[c] < 0 or augment(row_of[c], seen):
                col_of[r] = c
                row_of[c] = r
                return True
        return False

    for r in range(G):
        if not augment(r, [False] * G):
            return None
    return col_of


def _bottleneck_matching(a):
    """Perfect matching on a > 0 that maximizes its smallest entry.

    The larger that entry, the more is peeled off per round and the fewer
    rounds the decomposition needs. Binary search over the distinct values.
    """
    vals = np.unique(a[a > 0])
    lo, hi, best = 0, len(vals) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        m = _perfect_matching(a >= vals[mid])
        if m is not None:
            best, lo = m, mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError("no perfect matching on a balanced matrix (bug)")
    return best


def balanced(plan, quantum=1 << 20, rates=None):
    """Birkhoff-von Neumann schedule in units of ``quantum`` bytes of time.

    A unit is the time ``quantum`` bytes take on the fastest pair; with
    ``rates`` a slower pair moves fewer bytes per unit, without them every
    pair moves ``quantum``. Pad the off-diagonal unit matrix with idle time
    until every row and column sums to the same L (the busiest port's load),
    then peel off permutation matrices. Each peel is one round in which every
    port is busy for the same number of units, so ranks stay in step without
    a barrier, and the total is exactly L units -- nothing in the port model
    can do better.
    """
    G = plan.world
    if G == 1:
        return Schedule(G, [], _local(plan), "balanced")
    unit = np.full((G, G), float(quantum))     # bytes one unit moves on each edge
    if rates is not None:
        unit = unit / rates.slow()
    real = np.ceil(plan.matrix / unit).astype(np.int64)
    np.fill_diagonal(real, 0)
    L = int(max(real.sum(axis=1).max(), real.sum(axis=0).max()))
    if L == 0:
        return Schedule(G, [], _local(plan), "balanced")
    idle = np.zeros_like(real)
    rd_ = L - real.sum(axis=1)
    cd_ = L - real.sum(axis=0)
    for i in range(G):                          # idle on the diagonal first:
        t = min(rd_[i], cd_[i])                 # "this rank waits" is free
        idle[i, i] += t; rd_[i] -= t; cd_[i] -= t
    for i in range(G):
        for j in range(G):
            t = min(rd_[i], cd_[j])
            if t > 0:
                idle[i, j] += t; rd_[i] -= t; cd_[j] -= t
    assert not rd_.any() and not cd_.any()

    done = np.zeros((G, G), dtype=np.int64)     # bytes already scheduled per edge
    rounds = []
    while real.any():
        a = real + idle
        match = _bottleneck_matching(a)
        w = min(int(a[i, match[i]]) for i in range(G))
        rd = []
        for i in range(G):
            j = int(match[i])
            r = min(w, int(real[i, j]))
            real[i, j] -= r
            idle[i, j] -= w - r
            if r == 0 or i == j:
                continue
            left = int(plan.matrix[i, j]) - int(done[i, j])
            n = left if real[i, j] == 0 else min(int(r * unit[i, j]), left)
            rd.append(plan.segment(i, j, int(done[i, j]), n))
            done[i, j] += n
        if rd:
            rounds.append(rd)
    return Schedule(G, _sort_rounds(plan, rounds), _local(plan), "balanced")


def auto(plan, quantum=1 << 20, tie=0.02, rates=None):
    """``rotation`` unless ``balanced`` is not predicted to be worse.

    Neither dominates under the port model: balanced wins when heavy segments
    share a rotation round (random lognormal 8x8: median 0.66x of rotation's
    time), the two tie when one receiver is hot, and balanced can lose a few
    percent to quantum rounding. Ties go to *balanced* because the port model
    under-predicts rotation on hot-receiver plans: measured on 4x RTX 6000 Ada
    over PCIe (copy engine, lockstep), a Zipf-1.5 MoE plan that the model
    calls a tie ran 22.0 ms with rotation and 18.6 ms with balanced.
    """
    r = rotation(plan)
    if plan.world <= 2:
        return r
    b = balanced(plan, quantum, rates)
    return b if b.port_time(rates=rates) <= (1 + tie) * r.port_time(rates=rates) else r


SCHEDULERS = {"concurrent": concurrent, "rotation": rotation, "balanced": balanced,
              "auto": auto}


def make(name, plan, **kw):
    try:
        fn = SCHEDULERS[name]
    except KeyError:
        raise ValueError(f"unknown scheduler {name!r}; have {sorted(SCHEDULERS)}")
    return fn(plan, **kw) if name in ("balanced", "auto") else fn(plan)
