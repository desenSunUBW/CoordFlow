"""Selective K/V exchange for sparse context-parallel attention.

Each rank holds ``nb`` K/V blocks of the sequence. A block-sparse mask decides
which remote blocks a rank's queries attend to; only those move. The receiver
declares ``want[src, b]`` (it needs block ``b`` of rank ``src``), which is the
natural direction -- the mask is computed where the queries are.

Rank-level deduplication comes first (``RankDeps``): a K/V block that many
query blocks on rank ``d`` attend to still crosses to ``d`` once -- 12-19x
fewer transfers than per (query block, K/V block) pair on the example
masks. Lowered to a plan, ``M[s, d]`` = unique blocks of ``s`` that ``d``
needs. The default
schedule is ``rotation``: round k is ring hop k, so this *is* a selective-KV
ring attention with the ring ordering made explicit (priority[s, d] =
(d - s) mod G), and each source's blocks get their own completion event so
attention on hop k can start while hop k+1 is still on the wire.

Layout. ``blocks`` may keep its block index on any dimension ``dim``. Each
destination's segment is packed as ``blocks.index_select(dim, ids)``, so the
receiver's segment has the sender's layout with ``n`` blocks on ``dim``. With
K/V stored as ``[2, B, H, nb, bs, D]`` and ``dim=3``, a received segment is
directly ``[2, B, H, n * bs, D]`` -- what an attention kernel takes, with no
copy on the receive side.
"""
import numpy as np
import torch
import torch.distributed as dist

from ..deps import RankDeps


class KVResult:
    def __init__(self, result, ids, shape_of, dtype):
        self.result = result
        self._ids = ids                  # src -> LongTensor of block ids, ascending
        self._shape_of = shape_of        # n -> received segment shape
        self._dtype = dtype

    def blocks(self, src):
        """(block ids, tensor) received from ``src``; the tensor has the
        sender's layout with ``len(ids)`` blocks on the block dimension."""
        ids = self._ids[src]
        seg = self.result.segment(src).view(self._dtype)
        return ids, seg.view(self._shape_of(len(ids)))

    def wait(self, src=None):
        self.result.wait(src)

    def sources(self):
        return self.result.sources()


class SparseKVExchange:
    def __init__(self, comm):
        self.comm = comm
        G = comm.world
        d = np.arange(G)
        self.ring_priority = ((d[None, :] - d[:, None]) % G).astype(np.float64)

    def deps_from_mask(self, mask, device):
        """``RankDeps`` from a global [Nq, Nkv] block mask (CPU, identical on
        every rank). Build once per mask and reuse it every call."""
        return RankDeps.from_block_mask(mask, self.comm.world, self.comm.rank, device)

    def exchange(self, blocks, want=None, dim=0, all_want=None, deps=None):
        """Collective. Exactly one of:

        deps      a ``RankDeps`` (e.g. ``deps_from_mask``); no communication,
                  no host sync -- the fast path.
        all_want  [G(dst), G(src), nb] bool *on the CPU*, identical on every
                  rank.
        want      [G, nb] bool, the blocks of each rank this rank needs;
                  exchanged with one all_gather (and one host sync).

        blocks    this rank's K/V blocks, block index on ``dim``.
        """
        G, me = self.comm.world, self.comm.rank
        dev = blocks.device
        nb = blocks.shape[dim]
        if deps is None:
            if all_want is None:
                w = want.to(device=dev, dtype=torch.uint8).contiguous()
                allw = torch.empty(G, G, nb, dtype=torch.uint8, device=dev)
                dist.all_gather_into_tensor(allw, w.unsqueeze(0), group=self.comm.group)
                all_want = allw.cpu().bool()
            elif torch.as_tensor(all_want).is_cuda:
                raise ValueError("all_want must be on the CPU (it drives host-side planning)")
            deps = RankDeps.from_wants(all_want, me, dev)
        bb = blocks.numel() // nb * blocks.element_size()
        plan = deps.plan(bb, self.ring_priority)

        def shape_of(n):
            s = list(blocks.shape)
            s[dim] = n
            return s

        buf = self.comm.prepare(plan)
        if dim == 0:
            out = buf.view(blocks.dtype).view(-1, *blocks.shape[1:])
            torch.index_select(blocks, 0, deps.send_items, out=out)      # dst-major already
        else:
            for d in range(G):
                n = int(deps.counts[me, d])
                if n == 0:
                    continue
                off = int(plan.send_off[me, d])
                seg = buf[off:off + n * bb].view(blocks.dtype).view(shape_of(n))
                torch.index_select(blocks, dim, deps.items_for(d), out=seg)
        res = self.comm.run(plan)
        ids = {s: deps.recv_items(s) for s in range(G)}
        return KVResult(res, ids, shape_of, blocks.dtype)
