"""VarioPath, re-implemented from its paper (arXiv:2609.34340) for a single
PCIe node -- not the authors' code, which is not public.

What carries over to one node of 4 GPUs:

* AlltoAllv dispatch/combine of routed tokens (we give it the copy-per-rank
  layout, the stronger of the routing-aware layouts);
* transfers grouped into endpoint-disjoint stages -- every rank sends to at
  most one peer and receives from at most one per stage -- chosen per call
  from the demand, skew-aware (Birkhoff-von Neumann when the demand is
  skewed, rotation otherwise: CoordFlow's 'auto' scheduler);
* the stages on NCCL send/recv: the paper runs on NCCL's GPU-initiated API
  (GIN; "supported direct-P2P" paths within a node). COORDFLOW_VP_BACKEND=sm
  instead pushes with SM stores into peers' buffers (CoordFlow's 'sm' backend, one
  launch per stage) -- on this PCIe box 1.5x slower end to end (Qwen3-30B-A3B
  prefill, 8192 tokens/GPU: 1748 vs 1162 ms per forward; more thread blocks
  per destination do not help), so it is not VarioPath's best transport here;
* no overlap with expert computation: dispatch completes, experts run,
  combine runs.

What does not: path selection across PCIe switches and NICs. Within one
node every pair has exactly one direct path, so a "channel" reduces to a
stage.

``schedule(plan, topo, ...)`` below is the faithful scheduler for
multi-level PCIe trees (Sec. 3-4 of the paper): the catalog holds every
derangement whose lanes use each *shared* link at most once per direction
(Eq. 1, "we conservatively make each shared PCIe link exclusive within a
channel"); the online loop is Algorithm 2 -- group-level shape selection by
bottleneck pressure (Eq. 6), endpoint binding, lane volumes min(tau * bw,
remaining) (Eq. 9) and the activation with the highest utility (Eq. 10).
Endpoint binding enumerates every channel of the chosen shape instead of the
paper's alternating heuristic, so it is never worse than AA. tau comes from
K_target rounds as in Sec. 5. ``topo.cap`` can be raised to give VarioPath a
measured (rather than conservative) contention model.
"""
import os

import numpy as np

from coordflow import Communicator
from coordflow.frontends import TokenDispatcher

BACKEND = os.environ.get("COORDFLOW_VP_BACKEND", "nccl")
# COORDFLOW_VP_SCHED=auto: CoordFlow's 'auto' scheduler (the earlier single-root re-implementation);
# =variopath: the faithful channel decomposition below, on the detected PCIe tree, with
# COORDFLOW_VP_CAP lanes per shared link (1 = the paper's exclusive links; 2 = measured on the
# Intel L40S box), COORDFLOW_VP_RATE (bench_topo_contention.py --json; default equal rates),
# COORDFLOW_VP_K (K_target as a multiple of N, default 1) and COORDFLOW_VP_LAM_US (default 20).
# The strongest variant measured on that box (bench_vs_variopath.py, "ce vp-meas"):
# COORDFLOW_VP_BACKEND=ce COORDFLOW_VP_SCHED=variopath COORDFLOW_VP_CAP=2 (lockstep is the CE default).
SCHED = os.environ.get("COORDFLOW_VP_SCHED", "auto")


def make_scheduler(world):
    """The scheduler VarioPath's communicator uses: a name, or plan -> Schedule."""
    if SCHED == "auto":
        return "auto"
    from coordflow.topology import Topology, load_rate
    rp = os.environ.get("COORDFLOW_VP_RATE")
    topo = Topology.detect(rate=load_rate(rp) if rp else None, world=world)
    cap = {l: int(os.environ.get("COORDFLOW_VP_CAP", "1")) for l in topo.shared}
    k = int(os.environ.get("COORDFLOW_VP_K", "1")) * world
    lam = float(os.environ.get("COORDFLOW_VP_LAM_US", "20")) * 1e-6

    def vp(plan):
        return schedule(plan, topo, k_target=k, lam=lam, cap=cap)
    vp.__name__ = f"variopath_cap{cap and max(cap.values())}_k{k}"
    return vp


class VarioPathMoE:
    def __init__(self, cfg, expert_fn, comm=None):
        self.comm = comm or Communicator(backend=BACKEND, scheduler=make_scheduler(None))
        self.disp = TokenDispatcher(self.comm, cfg.experts)
        self.fn = expert_fn

    def __call__(self, x, topk_idx, topk_w):
        return self.disp(x, topk_idx, topk_w, self.fn, overlap=False, expert_major=True)


def schedule(plan, topo, k_target=None, lam=20e-6, align=4096, cap=None, name="variopath"):
    """VarioPath's online decomposition of ``plan`` on ``topo`` -> Schedule.

    Activations become rounds. rate is topo.rate in GB/s; lam is the
    per-activation overhead in seconds."""
    from coordflow.schedule import Schedule, _local
    G = plan.world
    bw = np.array(topo.rate, dtype=np.float64) * 1e9
    np.fill_diagonal(bw, 1.0)
    D = plan.matrix.astype(np.int64).copy()
    np.fill_diagonal(D, 0)
    chans = topo.channels(cap)
    grp = topo.group_of
    nG = len(topo.groups)

    def shape(p):
        m = np.zeros((nG, nG), dtype=np.int64)
        for i in range(G):
            m[grp[i], grp[p[i]]] += 1
        return m
    shapes = {}
    for p in chans:
        m = shape(p)
        shapes.setdefault(m.tobytes(), (m, []))[1].append(p)

    t = D / bw
    t_est = max(t.sum(1).max(), t.sum(0).max())
    k = k_target or G
    tau = t_est / k if t_est > 0 else 0.0
    done = np.zeros((G, G), dtype=np.int64)
    rounds = []
    while D.any():
        agg = np.zeros((nG, nG))
        for i in range(G):
            for j in range(G):
                agg[grp[i], grp[j]] += D[i, j]
        m_star, cands = max(shapes.values(), key=lambda mc: float((agg * mc[0]).sum()))
        best = None
        for pool in (cands, chans):           # paper: a positive M* always has a positive candidate
            for p in pool:
                x = np.array([min(int(tau * bw[i, p[i]]), int(D[i, p[i]])) for i in range(G)])
                left = np.array([D[i, p[i]] for i in range(G)])
                x = np.where(x < left, x // align * align, x)
                if x.sum() == 0:
                    continue
                dur = lam + max(x[i] / bw[i, p[i]] for i in range(G))
                u = x.sum() / dur
                if best is None or u > best[0]:
                    best = (u, p, x)
            if best is not None:
                break
        if best is None:                      # tau too small for align: take whole remainders
            tau = max(tau * 2, align / bw.min())
            continue
        _, p, x = best
        rd = []
        for i in range(G):
            j, n = p[i], int(x[i])
            if n > 0:
                rd.append(plan.segment(i, j, int(done[i, j]), n))
                done[i, j] += n
                D[i, j] -= n
        rounds.append(rd)
    return Schedule(G, rounds, _local(plan), name)
