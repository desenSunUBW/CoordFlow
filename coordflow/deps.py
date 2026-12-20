"""Rank-level deduplication: collapse fine-grained dependencies to ranks.

Sparse workloads express their dependencies at a granularity much finer than
the transfer unit:

* sparse attention: (query block, K/V block) pairs;
* MoE: (token, expert) pairs, i.e. top-k copies of every token.

The transfer unit, though, is the *rank*. If any consumer on rank ``d`` needs
item ``i``, then ``d`` needs ``i`` -- once. ``RankDeps`` takes the fine-grained
relation and keeps exactly that: for every item, the set of ranks that need
it. Everything downstream (the plan, the packing order, the receive lists)
comes from that collapsed relation, so no item ever crosses the wire twice
to the same rank.

How much this saves depends on how many consumers on a rank share an item:

    workload (4 GPUs)                     fine-grained pairs -> per-rank items
    HunyuanVideo attention, density 0.15      19,342 -> 998     19.4x
    OLMoE, top-8 of 64 experts                 8 copies -> ~3.6   2.2x
    Mixtral, top-2 of 8 experts                2 copies -> ~1.86  1.07x

For attention the collapse is free: one received K/V block is simply reused
by every query block that needs it. For MoE the receiver must reduce its
experts' outputs locally before combine (``TokenDispatcher``), which costs
more than it saves when almost nothing collides (Mixtral).

Two constructors cover the two ways dependencies are known:

* ``from_block_mask`` / ``from_wants`` -- the relation is known globally
  (every rank computes the same mask). No communication, no host sync.
* ``from_topk`` -- the relation is known only where the items live (each
  rank knows its own tokens' routing). One all-gather of counts, which is the
  single host sync of an MoE dispatch.
"""
import numpy as np
import torch
import torch.distributed as dist

from .plan import Plan



def count(flat, n):
    """torch.bincount(flat, minlength=n) without a host sync (on a CUDA tensor bincount reads
    flat.max() back to size its output); values must lie in [0, n)."""
    return torch.zeros(n, dtype=torch.int64, device=flat.device).index_add_(
        0, flat, torch.ones_like(flat, dtype=torch.int64))

class RankDeps:
    """Dependencies collapsed to (item, rank).

    counts[s, d]   unique items rank ``s`` sends to rank ``d`` (identical on
                   every rank; the diagonal is the local share, if kept)
    send_items     this rank's local item ids, destination-major, ascending
                   within each destination -- the packing order
    recv_items(s)  ``s``-local ids of the items this rank receives from ``s``
                   (available when the relation is known globally)
    pairs          fine-grained cross-rank pairs before the collapse
    """

    def __init__(self, world, rank, counts, send_items, recv_items=None, pairs=None, extra=None):
        self.world = world
        self.rank = rank
        self.counts = np.asarray(counts, dtype=np.int64)
        self.send_items = send_items
        self._recv_items = recv_items
        self.pairs = pairs
        self.extra = extra
        self._send_off = np.concatenate([[0], np.cumsum(self.counts[rank])])

    # -- what to send / what arrives ---------------------------------------
    def items_for(self, dst):
        """Local item ids to send to ``dst``, in packing order."""
        a, b = self._send_off[dst], self._send_off[dst + 1]
        return self.send_items[a:b]

    def recv_items(self, src):
        if self._recv_items is None:
            raise ValueError("receive lists are only known when the relation is global "
                             "(from_block_mask / from_wants)")
        return self._recv_items[src]

    def plan(self, item_bytes, priority=None):
        return Plan(self.counts * int(item_bytes), priority)

    # -- statistics ----------------------------------------------------------
    @property
    def unique(self):
        """Cross-rank (item, rank) transfers after the collapse."""
        off = self.counts.copy()
        np.fill_diagonal(off, 0)
        return int(off.sum())

    @property
    def dedup_factor(self):
        return self.pairs / self.unique if self.pairs and self.unique else 1.0

    # -- constructors: relation known globally ------------------------------
    @classmethod
    def from_incidence(cls, inc, rank, device, include_self=False, pairs=None):
        """inc [G(owner), n, G(consumer rank)] bool, CPU, identical on every rank."""
        inc = torch.as_tensor(inc).bool().clone()
        G = inc.shape[0]
        if not include_self:
            for r in range(G):
                inc[r, :, r] = False
        counts = inc.sum(1).numpy()                                      # [src, dst]
        send = torch.cat([inc[rank, :, d].nonzero().squeeze(1) for d in range(G)])
        recv = {s: inc[s, :, rank].nonzero().squeeze(1).to(device, non_blocking=True)
                for s in range(G)}
        return cls(G, rank, counts, send.to(device, non_blocking=True), recv, pairs)

    @classmethod
    def from_wants(cls, all_want, rank, device, include_self=True):
        """all_want [G(dst), G(src), nb] bool, CPU: rank d wants item b of s."""
        w = torch.as_tensor(all_want).bool()
        return cls.from_incidence(w.permute(1, 2, 0), rank, device, include_self)

    @classmethod
    def from_block_mask(cls, mask, world, rank, device):
        """mask [Nq, Nkv] bool, CPU: query block i attends to K/V block j. The
        sequence is split contiguously: rank r owns query blocks
        [r*Nq/G, (r+1)*Nq/G) and K/V blocks [r*Nkv/G, (r+1)*Nkv/G). A rank's
        own K/V never moves."""
        G = world
        nq, nb = mask.shape[0] // G, mask.shape[1] // G
        m = torch.as_tensor(mask).bool().view(G, nq, G, nb)               # [dst, q, src, kv]
        remote = ~torch.eye(G, dtype=torch.bool)[:, None, :, None]
        pairs = int((m & remote).sum())
        inc = m.any(1).permute(1, 2, 0)                                   # [src, kv, dst]
        return cls.from_incidence(inc, rank, device, include_self=False, pairs=pairs)

    # -- constructor: relation known only where the items live ---------------
    @classmethod
    def from_topk(cls, topk_idx, per_rank, group=None, extra=None):
        """topk_idx [T, k] global expert ids of this rank's tokens; experts
        are split contiguously, ``per_rank`` per rank. Collective: one
        all-gather of [tokens per rank | pairs per rank | extra], one host
        sync. ``extra`` (int tensor) rides along and comes back as
        ``self.extra`` [G, ...] on the host -- MoE uses it for per-expert
        pair counts, which size the receivers' GEMMs."""
        G = dist.get_world_size(group)
        me = dist.get_rank(group)
        T, k = topk_idx.shape
        dev = topk_idx.device
        dst = topk_idx // per_rank
        inc = torch.zeros(T, G, dtype=torch.bool, device=dev)
        inc.scatter_(1, dst, True)
        parts = [inc.sum(0), count(dst.reshape(-1), G)]
        if extra is not None:
            parts.append(extra.reshape(-1))
        payload = torch.cat([p.to(torch.int64) for p in parts])
        allc = torch.empty(G, payload.numel(), dtype=torch.int64, device=dev)
        dist.all_gather_into_tensor(allc, payload.reshape(1, -1), group=group)
        allc = allc.cpu().numpy()
        counts, pair_cnt = allc[:, :G], allc[:, G:2 * G]
        off = pair_cnt.copy()
        np.fill_diagonal(off, 0)
        # destination-major (dst, token) pairs without a host sync: sort the
        # transposed incidence, true entries first, stably
        flat = inc.t().reshape(-1)
        total = int(counts[me].sum())
        sel = torch.argsort((~flat).to(torch.int8), stable=True)[:total]
        ex = allc[:, 2 * G:] if extra is not None else None
        return cls(G, me, counts, sel % T, None, int(off.sum()), ex)
