"""MoE expert-parallel dispatch / combine on a coordflow ``Communicator``.

Dispatch lowers top-k routing to a plan: ``M[s, d]`` = bytes of the token
copies on ``s`` routed to experts that live on ``d`` (experts are split
contiguously across ranks). Combine is the transposed plan. Routing skew is
what makes MoE different from attention: segments differ in size, and under
a rotation schedule each round lasts as long as its heaviest segment. Use
``scheduler='auto'`` (or 'balanced') for skewed routing -- 'balanced' bounds
the total by the busiest port.

Dependency-aware consumption: received tokens are grouped by source, and
``state.result.wait(src)`` lets expert compute start on one source's tokens
while the others are still in flight (``dispatch(..., wait=False)``).
"""
import contextlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from ..deps import RankDeps, count
from .. import measure
from ..plan import Plan


@dataclass
class DispatchState:
    plan: Plan
    order: torch.Tensor          # permutation of the T*k token copies, sorted by expert
    topk: int
    num_tokens: int
    hidden: int
    result: object               # backend Result of the dispatch
    local_counts: np.ndarray     # [G, experts_per_rank]: tokens per (source, local expert)
    cplan: object = None         # combine plan, once begin_combine ran
    push: object = None          # copy-engine push call of the combine, if any

    def segment_rows(self, src):
        """Row range of ``src``'s tokens in the received tensor."""
        start = int(self.local_counts[:src].sum())
        return start, start + int(self.local_counts[src].sum())


class MoEDispatcher:
    def __init__(self, comm, num_experts):
        if num_experts % comm.world:
            raise ValueError(f"{num_experts} experts do not split over {comm.world} ranks")
        self.comm = comm
        self.num_experts = num_experts
        self.per_rank = num_experts // comm.world

    def _counts(self, flat):
        E, G = self.num_experts, self.comm.world
        cnt = count(flat, E)
        out = torch.empty(G, E, dtype=torch.int64, device=cnt.device)
        dist.all_gather_into_tensor(out, cnt.reshape(1, -1), group=self.comm.group)
        return out.cpu().numpy()                 # the one host sync of a dispatch

    def dispatch(self, x, topk_idx, wait=True):
        """x [T, H], topk_idx [T, k] (global expert ids) ->
        (tokens [R, H], local expert id per row [R], state)."""
        G, me, epr = self.comm.world, self.comm.rank, self.per_rank
        T, H = x.shape
        k = topk_idx.shape[1]
        flat = topk_idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        allcnt = self._counts(flat)                              # [G, E]
        tok = allcnt.reshape(G, G, epr).sum(-1)                  # [src, dst]
        row = H * x.element_size()
        plan = Plan(tok * row)
        buf = self.comm.prepare(plan).view(x.dtype).view(-1, H)
        torch.index_select(x, 0, order // k, out=buf)
        res = self.comm.run(plan)
        local = allcnt[:, me * epr:(me + 1) * epr]
        R = int(local.sum())
        recv = res.data.view(x.dtype).view(R, H)
        # output_size keeps this off the host: without it repeat_interleave
        # syncs to learn the length, which stalls the launch of the expert
        # work that is supposed to overlap the rest of the dispatch.
        eid = torch.repeat_interleave(
            torch.arange(epr, device=x.device).repeat(G),
            torch.as_tensor(local.reshape(-1)).to(x.device, non_blocking=True),
            output_size=R)
        if wait:
            res.wait()
        return recv, eid, DispatchState(plan, order, k, T, H, res, local)

    def begin_combine(self, state, dtype):
        """Open the combine before the experts run. Returns the send buffer
        [R, H] (rows in received order); write each source's rows into it and
        call ``push(state, src)`` as soon as they are final, then
        ``finish_combine``. On the copy engine each push leaves immediately,
        so the combine overlaps the remaining experts; on other backends the
        exchange runs at ``finish_combine``."""
        state.cplan = state.plan.transpose()
        buf = self.comm.prepare(state.cplan).view(dtype).view(-1, state.hidden)
        state.push = (self.comm.backend.push_run(state.cplan)
                      if getattr(self.comm.backend, "name", "") == "ce" else None)
        return buf

    def push(self, state, src):
        if state.push is not None:
            state.push.push(src)

    def finish_combine(self, state, weights=None, dtype=torch.bfloat16):
        res = state.push.finish() if state.push is not None else self.comm.run(state.cplan)
        res.wait()
        back = res.data.view(dtype).view(-1, state.hidden)            # sorted token-copy order
        src_tok = state.order // state.topk
        acc = torch.zeros(state.num_tokens, state.hidden, dtype=torch.float32, device=back.device)
        if weights is None:
            acc.index_add_(0, src_tok, back.float())
        else:
            w = weights.reshape(-1)[state.order].float().unsqueeze(1)
            acc.index_add_(0, src_tok, back.float() * w)
        return acc.to(dtype)

    def combine(self, y, state, weights=None):
        """y [R, H] in received order -> [T, H], summed over each token's
        k experts (weighted by ``weights`` [T, k] if given)."""
        buf = self.begin_combine(state, y.dtype)
        buf.copy_(y)
        return self.finish_combine(state, weights, y.dtype)


def run_global_experts(hid, ids, w, counts, expert_fn, me, epr):
    """run_local_experts on global expert ids (int32 or int64). An ``expert_fn`` with a
    ``fused_global(x, ids, w)`` method maps them itself (vLLM's expert_map sends every expert not
    on this rank to -1), which saves the global -> local -> global round trip; the result is the
    same bit for bit."""
    fg = getattr(expert_fn, "fused_global", None)
    if fg is not None:
        return fg(hid, ids, w).float()
    ids = ids.long()
    local = torch.where(ids // epr == me, ids - me * epr, -1)
    return run_local_experts(hid, local, w, counts, expert_fn)


def run_local_experts(hid, ids, w, counts, expert_fn):
    """Weighted sum over this rank's experts for each received token.

    hid [n, H] tokens; ids [n, k] local expert id or -1; w [n, k] weights;
    counts[e] = number of (token, e) pairs, known on the host. Pairs are
    grouped by expert with one argsort and nothing syncs with the host.

    If ``expert_fn`` has a ``fused(x, ids, w)`` method (a fused-MoE kernel,
    e.g. vLLM's fused_experts), it does the whole job in one call. Otherwise,
    if ``expert_fn`` has a ``batched(x)`` method (x [E, C, H] -> [E, C, H],
    expert e on x[e]), all experts run as one padded batch: rows are gathered
    into [E, max(counts), H] on the device and each projection is a single
    bmm. That keeps a call to a handful of launches whatever the expert
    count -- which matters when work is split per source: with 16 local
    experts and 4 sources the per-expert loop issues several hundred small
    kernels per layer and leaves the GPU waiting on the host (13 ms of idle in
    a 25 ms OLMoE layer, measured). ``torch._grouped_mm`` would avoid the
    padding but syncs with the host on GPUs before Hopper. Returns [n, H]
    float32.
    """
    fused = getattr(expert_fn, "fused", None)
    if fused is not None:                   # one fused-MoE kernel call, nothing on the host
        return fused(hid, ids, w).float()
    n, k = ids.shape
    epr = len(counts)
    flat = ids.reshape(-1)
    key = torch.where(flat >= 0, flat, torch.full_like(flat, epr))
    order = torch.argsort(key, stable=True)
    rows = order // k
    ww = w.reshape(-1)[order].float()
    acc = torch.zeros(n, hid.shape[1], dtype=torch.float32, device=hid.device)
    batched = getattr(expert_fn, "batched", None)
    if batched is not None:
        total = int(sum(int(c) for c in counts))
        cmax = int(max(int(c) for c in counts)) if counts is not None and len(counts) else 0
        if total == 0:
            return acc
        cnt = torch.zeros(epr + 1, dtype=torch.int64, device=hid.device)
        cnt.scatter_add_(0, key, torch.ones_like(key))
        start = torch.cumsum(cnt[:epr], 0) - cnt[:epr]                        # [E]
        slot = torch.arange(cmax, device=hid.device)
        pos = (start[:, None] + slot[None, :]).clamp(max=total - 1)           # [E, C]
        valid = slot[None, :] < cnt[:epr, None]
        r = rows[pos]                                                          # token row per slot
        y = batched(hid[r])                                                    # [E, C, H]
        wv = torch.where(valid, ww[pos], 0.0).unsqueeze(-1)
        acc.index_add_(0, r.reshape(-1), (y.float() * wv).reshape(-1, hid.shape[1]))
        return acc
    p = 0
    for e, c in enumerate(counts):
        c = int(c)
        if c:
            r = rows[p:p + c]
            acc.index_add_(0, r, expert_fn(e, hid[r]).float() * ww[p:p + c].unsqueeze(1))
        p += c
    return acc


class TokenDispatcher:
    """Expert-parallel MoE exchange with one copy of each token per rank.

    The DeepEP layout. ``MoEDispatcher`` sends a token once per selected
    expert; when several of a token's top-k experts live on the same rank,
    that rank receives the same hidden vector several times. Here a token
    goes to each rank at most once, carrying its local expert ids and
    weights (8k bytes beside H x 2). The receiver reduces its experts'
    outputs locally, so combine also sends one row per (token, rank).
    Expected saving with experts split evenly over G ranks: k copies shrink
    to G (1 - C(E - E/G, k) / C(E, k)) -- 2.2x for OLMoE (E=64, top-8, G=4),
    1.8x for DeepSeek-V2-Lite (top-6), 7% for Mixtral (E=8, top-2).

    The collapse itself is ``RankDeps.from_topk`` -- the same rank-level
    deduplication ``SparseKVExchange`` applies to K/V blocks. After a call,
    ``self.last_deps.dedup_factor`` reports what it saved.

    A rank's own tokens are computed in place, never sent to itself, and the
    combine adds the remote rows onto that result (as ThunderEP does).

    One call does dispatch, experts and combine, because the receiver's
    local reduction sits between them::

        out = disp(x, topk_idx, topk_weights, expert_fn)   # expert_fn(e, rows) -> rows

    ``overlap=True`` runs each source's tokens as soon as they land;
    ``expert_major=True`` waits for everything and runs one GEMM per expert
    over all sources (better for few, large experts).
    """

    def __init__(self, comm, num_experts):
        if num_experts % comm.world:
            raise ValueError(f"{num_experts} experts do not split over {comm.world} ranks")
        self.comm = comm
        self.num_experts = num_experts
        self.per_rank = num_experts // comm.world
        self.timer = None              # optional region timer: timer(kind) -> context manager

    def _t(self, kind):
        return self.timer(kind) if self.timer is not None else contextlib.nullcontext()

    def __call__(self, x, topk_idx, topk_weights, expert_fn, overlap=True, expert_major=False):
        comm = self.comm
        G, me, epr, E = comm.world, comm.rank, self.per_rank, self.num_experts
        T, H = x.shape
        k = topk_idx.shape[1]
        dev = x.device
        # Rank-level dedup: (token, expert) pairs collapse to (token, rank).
        # Per-expert pair counts ride along in the same all-gather; they size
        # each receiver's expert GEMMs.
        with self._t("counts"):
            deps = RankDeps.from_topk(topk_idx, epr, comm.group, extra=count(topk_idx.reshape(-1), E))
        self.last_deps = deps
        tok = deps.counts                                                # [src, dst] tokens
        pairs = deps.extra.reshape(G, G, epr)                            # [src, dst, local e]

        row, meta = H * x.element_size(), 8 * k
        # this rank's own tokens are computed in place, not sent to itself (ThunderEP does the same)
        remote = tok.copy()
        np.fill_diagonal(remote, 0)
        plan = Plan(remote * (row + meta))
        dst = topk_idx // epr
        local_ids = topk_idx - dst * epr
        with self._t("prepare"):
            buf = comm.prepare(plan)
        with self._t("pack"):
            for d in range(G):
                n = int(tok[me, d])
                if n == 0 or d == me:
                    continue
                t = deps.items_for(d)
                off = int(plan.send_off[me, d])
                seg = buf[off:off + n * (row + meta)]
                torch.index_select(x, 0, t, out=seg[:n * row].view(x.dtype).view(n, H))
                seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k).copy_(
                    torch.where(dst[t] == d, local_ids[t], -1))
                seg[n * row + 4 * n * k:].view(torch.float32).view(n, k).copy_(topk_weights[t])
        with self._t("issue"):
            res = comm.run(plan)

        cplan = Plan(remote.T * row)
        with self._t("prepare"):
            cbuf = comm.prepare(cplan)
            # Pushed combine on the copy engine: each source's block leaves as soon
            # as its experts finish (see CopyEngineBackend.push_run).
            push = comm.backend.push_run(cplan) if getattr(comm.backend, "name", "") == "ce" else None

        def parts(s):
            n = int(tok[s, me])
            seg = res.segment(s)
            hid = seg[:n * row].view(x.dtype).view(n, H)
            ids = seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k).long()
            w = seg[n * row + 4 * n * k:].view(torch.float32).view(n, k)
            return n, hid, ids, w

        def out_seg(s, n):
            off = int(cplan.send_off[me, s])
            return cbuf[off:off + n * row].view(x.dtype).view(n, H)

        mine = torch.where(dst == me, local_ids, -1)
        srcs = [s for s in res.sources() if s != me and tok[s, me] > 0]
        if expert_major:                   # own and remote tokens in one call
            own_t = deps.items_for(me)
            res.wait()
            ps = [(len(own_t), x[own_t], mine[own_t], topk_weights[own_t].float())] + [parts(s) for s in srcs]
            out = torch.zeros(T, H, dtype=torch.float32, device=dev)
            if sum(q[0] for q in ps):
                acc = run_local_experts(torch.cat([q[1] for q in ps]), torch.cat([q[2] for q in ps]),
                                        torch.cat([q[3] for q in ps]), pairs[:, me].sum(0), expert_fn)
                out.index_add_(0, own_t, acc[:len(own_t)])
                r = len(own_t)
                for s, (n, *_) in zip(srcs, ps[1:]):
                    out_seg(s, n).copy_(acc[r:r + n])
                    r += n
                    if push is not None:
                        push.push(s)
        else:
            if not overlap:
                with self._t("wait"):
                    res.wait()
            # own tokens first, under the dispatch transfers; the result is the sum's start
            out = (run_local_experts(x, mine, topk_weights.float(), pairs[me, me], expert_fn) if T
                   else torch.zeros(0, H, dtype=torch.float32, device=dev))
            for s in srcs:
                with self._t("wait"):
                    res.wait(s)
                n, hid, ids, w = parts(s)
                acc = run_local_experts(hid, ids, w, pairs[s, me], expert_fn)
                with self._t("out_copy"):
                    out_seg(s, n).copy_(acc)
                if push is not None:
                    with self._t("issue"):
                        push.push(s)

        with self._t("issue"):
            cres = push.finish() if push is not None else comm.run(cplan)
        with self._t("combine_wait"):
            cres.wait()
        with self._t("unpack"):                                          # remote rows onto own
            for d in range(G):
                n = int(tok[me, d])
                if n and d != me:
                    out.index_add_(0, deps.items_for(d), cres.segment(d).view(x.dtype).view(n, H).float())
            out = out.to(x.dtype)
        return out


class DenseDispatcher:
    """All-gather + reduce-scatter EP -- the dense layout vLLM, SGLang and
    Megatron-Core use -- on an CoordFlow schedule and backend.

    Dispatch is a ``BroadcastPlan``: each rank writes its tokens once (hidden
    vector plus top-k ids and weights, 8k bytes per token) and every other
    rank reads them. Each rank runs its experts on the pairs routed to it and
    leaves zeros elsewhere; combine is the transposed plan, a reduce-scatter
    whose sum runs on the receiving GPU. Every token reaches every rank, so
    no routing-dependent layout is needed -- the right choice when a token's
    top-k already covers almost every rank (fine-grained MoE on few GPUs).

    ``overlap=True`` starts on each source's tokens as soon as they land.
    """

    def __init__(self, comm, num_experts, tokens_per_rank=None, scheduler="rotation"):
        """scheduler: "rotation" (direct), "ring" (relayed), "adaptive" (ring when
        the shards are skewed), "planned" (the faster of the two under the
        measured port model, see ``_plan_shape``), "tree", "concurrent".
        tokens_per_rank: if every rank always has this many tokens and
        the expert function is fused (needs no per-expert counts), the
        counts all-gather and its host sync are skipped: the layer issues
        without ever waiting for the GPU."""
        if num_experts % comm.world:
            raise ValueError(f"{num_experts} experts do not split over {comm.world} ranks")
        self.comm = comm
        self.num_experts = num_experts
        self.per_rank = num_experts // comm.world
        self.tokens_per_rank = tokens_per_rank
        self.scheduler = scheduler            # "concurrent" is the unscheduled ablation
        self.skew = 1.15                      # "adaptive": max/mean shard above which to ring
        self._topo = None                     # "planned": the port model, from comm.rates

    def _plan_shape(self, sizes):
        """scheduler="planned": simulate the exchange under the measured port model
        (``comm.rates``; the fitted Ada model if none) for every shape this
        dispatcher can execute and take the fastest: "direct" (each source to
        every destination; a rotation) or "ring" (relay). The combine follows the
        dispatch's shape, so the decision is on dispatch plus combine when the
        ring-reduce rate is measured, on the dispatch alone otherwise."""
        from .. import planner
        if self._topo is None:
            r = getattr(self.comm, "rates", None)
            self._topo = planner.Topo.from_rates(r) if r is not None else planner.Topo(self.comm.world)
        topo, sizes = self._topo, list(sizes)
        _, t = planner.choose(sizes, topo, shapes=["direct", "ring"])
        if topo.reduce_chain is not None:
            _, tr = planner.choose(sizes, topo, reduce=True, shapes=["direct", "ring"])
            t = {sh: t[sh] + tr[sh] for sh in t}
        return {"direct": "rotation", "ring": "ring"}[min(t, key=t.get)]

    def __call__(self, x, topk_idx, topk_weights, expert_fn, overlap=True, push_combine=True,
                 sizes=None, idle_hook=None, order=None, serve=None):
        """sizes: every rank's token count, if the caller already knows them
        on the host (vLLM's DP metadata does); with a fused expert function
        this also skips the counts all-gather.

        order: ranks in the order their tokens are expected to be ready
        (earliest first), when ranks reach the exchange at different times --
        e.g. DP ranks whose attention ran over different context lengths.
        Sources are then served in that order instead of rank-1, rank-2, ...,
        and each source's dispatch is pulled on its own stream, so tokens that
        are already here are not held back by a rank that is still busy
        (asynchronous expert execution). Every rank must pass the same order.

        idle_hook(src): called (on the host) just before this rank starts
        waiting for peer ``src``'s tokens. Work gated on the current stream
        at that point (e.g. host<->GPU KV traffic) starts when everything
        issued so far is done, i.e. in the rank's wait for ``src``."""
        comm = self.comm
        G, me, epr, E = comm.world, comm.rank, self.per_rank, self.num_experts
        T, H = x.shape
        k = topk_idx.shape[1]
        dev = x.device
        # One all-gather: shard sizes, and per-expert pair counts that size
        # each receiver's GEMMs before any token arrives.
        fused = getattr(expert_fn, "fused", None) is not None
        if sizes is not None and fused:
            Ts = np.asarray(sizes, dtype=np.int64)
            if Ts.shape != (G,) or Ts[me] != T:
                raise ValueError(f"sizes {list(sizes)} do not match {T} local tokens on rank {me}")
            mine = [None] * G
        elif self.tokens_per_rank is not None and fused:
            if T != self.tokens_per_rank:
                raise ValueError(f"expected {self.tokens_per_rank} tokens, got {T}")
            Ts = np.full(G, T, dtype=np.int64)
            mine = [None] * G                                            # fused: not needed
        else:
            cnt = torch.cat([torch.tensor([T], device=dev),
                             count(topk_idx.reshape(-1), E)]).to(torch.int64)
            allc = torch.empty(G, 1 + E, dtype=torch.int64, device=dev)
            dist.all_gather_into_tensor(allc, cnt.reshape(1, -1), group=comm.group)
            allc = allc.cpu().numpy()                                    # the one host sync
            Ts = allc[:, 0]
            mine = allc[:, 1 + me * epr:1 + (me + 1) * epr]              # [src, local e]

        row, meta = H * x.element_size(), 8 * k
        plan = Plan.broadcast(Ts * (row + meta))
        buf = comm.prepare(plan)
        buf[:T * row].view(x.dtype).view(T, H).copy_(x)
        buf[T * row:T * row + 4 * T * k].view(torch.int32).view(T, k).copy_(topk_idx)
        buf[T * row + 4 * T * k:].view(torch.float32).view(T, k).copy_(topk_weights)
        # "adaptive": unequal shards (DP ranks at different loads or context
        # offsets) pin a direct exchange to the largest shard's link; the ring
        # paths do not, but cost ~9% when shards are equal. Every rank sees
        # the same sizes, so every rank picks the same path.
        sched = self.scheduler
        if sched == "adaptive":
            sched = "ring" if Ts.max() > self.skew * max(Ts.mean(), 1) else "rotation"
        elif sched == "planned":
            sched = self._plan_shape(Ts * (row + meta))
        tree, sched = sched == "tree", "ring" if sched == "tree" else sched   # tree: relayed dispatch
        remote = ([r for r in order if r != me] if order is not None
                  else [(me - p) % G for p in range(1, G)])
        # one copy stream per source when the order is given: independent arrivals
        res = comm.run(plan, scheduler=sched, streams=0 if order is not None else None)

        # Combine: rank d sends block s (Ts[s] rows) to s; the local block
        # never moves. On the copy engine the combine is pushed block by
        # block as soon as each source's experts finish, so it overlaps the
        # remaining compute instead of waiting for all of it (see
        # CopyEngineBackend.push_run for why push and not progressive pulls).
        if tree:
            return self._tree_combine(x, Ts, res, mine, expert_fn, epr, k, row)
        if sched == "ring":
            return self._ring_combine(x, topk_idx, topk_weights, Ts, res, mine, expert_fn,
                                      idle_hook, remote, serve)
        rm = np.repeat((Ts * row)[None, :], G, axis=0)
        np.fill_diagonal(rm, 0)
        d_ = np.arange(G)
        rplan = Plan(rm, ((d_[:, None] - d_[None, :]) % G).astype(np.float64))
        cbuf = comm.prepare(rplan)
        prog = push_combine and getattr(comm.backend, "name", "") == "ce"
        push = comm.backend.push_run(rplan) if prog else None
        if not overlap:
            res.wait()
        own = None
        # Fixed order -- block (me - s) mod G -- whatever order data lands in:
        # READY is a monotonic count, so blocks must be released in order.
        for s in [me] + remote:
            n = int(Ts[s])
            if n:
                if idle_hook is not None and s != me:
                    idle_hook(s)
                res.wait(s)
                seg = res.segment(s)
                hid = seg[:n * row].view(x.dtype).view(n, H)
                ids = seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k)
                w = seg[n * row + 4 * n * k:].view(torch.float32).view(n, k)
                if serve is not None:        # caller decides which experts run here (None: none)
                    acc = serve(s, hid, ids.long(), w)
                else:
                    acc = run_global_experts(hid, ids, w, mine[s], expert_fn, me, epr)
                if s == me:
                    own = acc
                else:
                    off = int(rplan.send_off[me, s])
                    blk = cbuf[off:off + n * row].view(x.dtype).view(n, H)
                    blk.zero_() if acc is None else blk.copy_(acc)
            if prog and s != me:
                push.push(s)                            # block for s leaves right away
        cres = push.finish() if prog else comm.run(rplan, scheduler=sched)
        cres.wait()
        out = own if own is not None else torch.zeros(T, H, dtype=torch.float32, device=dev)
        for s in range(G):
            if s != me and Ts[me]:
                out = out + cres.segment(s).view(x.dtype).view(T, H).float()
        out = out.to(x.dtype)
        comm.backend.consume()                 # peers may write into these slots from now on
        return out


    def _tree_combine(self, x, Ts, res, mine, expert_fn, epr, k, row):
        """scheduler="tree" (4 ranks): the combine as a two-round reduction tree.
        For destination d: round A, d+2 sends its block to d+1 and d+3 sends its
        block straight to d, at the same time; round B, d+1 sends (its own + the
        relayed block) to d. d's inbound link carries its block twice instead of
        three times (direct), every transfer is one contiguous copy with no
        per-chunk hand-off (ring), and there is one add per destination."""
        comm = self.comm
        G, me = comm.world, comm.rank
        if G != 4 or comm.backend.slots < 3:
            raise ValueError("scheduler='tree' needs 4 ranks and Communicator(slots=3)")
        T, H = x.shape
        up, dn = (me + 1) % G, (me - 1) % G
        ma, mb = np.zeros((G, G), dtype=np.int64), np.zeros((G, G), dtype=np.int64)
        for s in range(G):
            ma[s, (s - 1) % G] = Ts[(s - 2) % G] * row   # two away from that destination: to the relay
            ma[s, (s + 1) % G] = Ts[(s + 1) % G] * row   # three away: straight to the destination
            mb[s, (s - 1) % G] = Ts[(s - 1) % G] * row   # one away: own + relayed
        pa, pb = Plan(ma), Plan(mb)

        def experts(s):
            n = int(Ts[s])
            res.wait(s)
            seg = res.segment(s)
            hid = seg[:n * row].view(x.dtype).view(n, H)
            ids = seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k)
            w = seg[n * row + 4 * n * k:].view(torch.float32).view(n, k)
            return run_global_experts(hid, ids, w, mine[s], expert_fn, me, epr), n

        own, _ = experts(me)
        bufa = comm.prepare(pa)
        pusha = comm.backend.push_run(pa)
        for s, to in (((me - 2) % G, dn), (up, up)):     # blocks that leave as they are
            acc, n = experts(s)
            off = int(pa.send_off[me, to])
            bufa[off:off + n * row].view(x.dtype).view(n, H).copy_(acc)
            pusha.push(to)
        acc, n = experts(dn)                             # the block I relay for
        ra = pusha.finish()
        bufb = comm.prepare(pb)
        pushb = comm.backend.push_run(pb)
        off = int(pb.send_off[me, dn])
        bufb[off:off + n * row].view(x.dtype).view(n, H).copy_(
            acc + ra.segment(up).view(x.dtype).view(n, H).float())
        pushb.push(dn)
        rb = pushb.finish()
        out = (own + ra.segment(dn).view(x.dtype).view(T, H).float()
               + rb.segment(up).view(x.dtype).view(T, H).float()).to(x.dtype)
        comm.backend.consume()
        return out

    def _ring_combine(self, x, topk_idx, topk_weights, Ts, res, mine, expert_fn, idle_hook,
                      remote, serve=None):
        """scheduler="ring": experts per source as usual, but the combine is a
        ring of partial sums (CopyEngineBackend.ring_reduce) instead of G-1
        direct blocks per destination. With the relayed dispatch, no link
        carries more than total - one shard, however unequal the shards are.
        Partial sums are rounded to the token dtype at every hop, as in a
        ring reduce-scatter."""
        comm = self.comm
        G, me, epr = comm.world, comm.rank, self.per_rank
        T, H = x.shape
        row = H * x.element_size()
        k = topk_idx.shape[1]
        m = np.zeros((G, G), dtype=np.int64)
        for r in range(G):
            m[r, (r + 1) % G] = int((Ts.sum() - Ts[r]) * row)
        rplan = Plan(m)
        comm.prepare(rplan)
        rr = comm.backend.ring_reduce(rplan, Ts * row)
        rr.chunk = max(row, rr.chunk // row * row)        # whole rows per chunk
        side = self._side = getattr(self, "_side", None) or torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())     # send slot free (prepare's waits)
        keep = []
        own = None
        for s in [me] + remote:                           # p: my place in s's reduction chain
            p = (me - s) % G
            n = int(Ts[s])
            acc = None
            if n:
                if p:
                    if idle_hook is not None:
                        idle_hook(s)
                    res.wait(s)
                if p:
                    seg = res.segment(s)
                    hid = seg[:n * row].view(x.dtype).view(n, H)
                    ids = seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k)
                    w = seg[n * row + 4 * n * k:].view(torch.float32).view(n, k)
                else:                                    # my own tokens never leave
                    hid, ids, w = x, topk_idx, topk_weights
                if serve is not None:
                    acc = serve(s, hid, ids.long(), w)
                else:
                    acc = run_global_experts(hid, ids, w, mine[s], expert_fn, me, epr)
            if p == 0:
                own = acc
                continue
            # Add-and-forward on a side stream: waiting for the predecessor's
            # partial sum must not hold back the experts of the next source.
            done = torch.cuda.Event()
            done.record()                                 # acc is computed
            keep.append(acc)                              # alive until the side stream used it
            with torch.cuda.stream(side):
                side.wait_event(done)
                o = rr.out(p).view(x.dtype).view(n, H) if n else None
                inc = rr.incoming(p).view(x.dtype).view(n, H) if n and p > 1 else None
                if n and p == 1:
                    o.zero_() if acc is None else o.copy_(acc)
                for kc, (lo, hi) in enumerate(rr.chunks(p)):     # add and forward, chunk by chunk
                    if p > 1:
                        rr.wait_incoming(p, kc, side)
                        if hi > lo:
                            r0, r1 = lo // row, hi // row
                            o[r0:r1].copy_(inc[r0:r1] if acc is None
                                           else inc[r0:r1].float() + acc[r0:r1])
                    rr.push(p, kc)
        t0 = measure.event()
        torch.cuda.current_stream().wait_stream(side)
        measure.wait("p2p", t0, measure.event())         # the compute stream's stall on the ring
        rr.wait_incoming(G)
        out = own if own is not None else torch.zeros(T, H, dtype=torch.float32, device=x.device)
        if T:
            out = out + rr.incoming(G).view(x.dtype).view(T, H).float()
        out = out.to(x.dtype)
        rr.finish()
        comm.backend.consume()
        return out


class DecodeDispatcher:
    """Static-shape EP exchange for decode, capturable into a CUDA graph.

    Decode moves kilobytes per layer; what costs is synchronization and
    launches, not bytes. So this uses the dense AG+RS layout (every token to
    every rank) and makes everything static:

    * a fixed number of tokens per rank, so both plans are built once here and
      nothing ever syncs with the host;
    * one item per token -- hidden vector, top-k ids, top-k weights, back to
      back -- so the send slot and the receive slot are plain tensor views:
      no packing kernels beyond three strided copies, no unpacking at all;
    * experts write straight into the combine send slot.

    Use with ``Communicator(backend="ce", signals="kernel")`` and call
    ``comm.begin_step()`` at the start of each captured step.

    ``expert_fn(X [G*T, H], local_ids [G*T, k] (-1 = not here), weights
    [G*T, k], out [G*T, H])`` writes this rank's weighted expert sum for every
    gathered token into ``out`` (zeros where none of its experts are chosen).
    """

    def __init__(self, comm, num_experts, tokens_per_rank, hidden, topk,
                 dtype=torch.bfloat16):
        if num_experts % comm.world:
            raise ValueError(f"{num_experts} experts do not split over {comm.world} ranks")
        G = comm.world
        self.comm, self.G, self.me = comm, G, comm.rank
        self.epr = num_experts // G
        self.T, self.H, self.k, self.dtype = tokens_per_rank, hidden, topk, dtype
        esz = torch.empty((), dtype=dtype).element_size()
        self.row = hidden * esz
        self.item = self.row + 8 * topk
        self.plan = Plan.broadcast([tokens_per_rank * self.item] * G)
        self.rplan = Plan(np.full((G, G), tokens_per_rank * self.row, dtype=np.int64))

    def __call__(self, x, topk_idx, topk_weights, expert_fn):
        comm, G, T, H, k, row = self.comm, self.G, self.T, self.H, self.k, self.row
        buf = comm.prepare(self.plan).view(T, self.item)
        buf[:, :row].view(self.dtype).copy_(x)
        buf[:, row:row + 4 * k].view(torch.int32).copy_(topk_idx)
        buf[:, row + 4 * k:].view(torch.float32).copy_(topk_weights)
        res = comm.run(self.plan)
        out = comm.prepare(self.rplan).view(self.dtype).view(G * T, H)
        res.wait()
        r = res.data.view(G * T, self.item)
        ids = r[:, row:row + 4 * k].view(torch.int32)
        local = torch.where(ids // self.epr == self.me, ids - self.me * self.epr, -1)
        expert_fn(r[:, :row].view(self.dtype), local, r[:, row + 4 * k:].view(torch.float32), out)
        cres = comm.run(self.rplan)
        cres.wait()
        return cres.data.view(self.dtype).view(G, T, H).sum(0, dtype=torch.float32).to(self.dtype)
