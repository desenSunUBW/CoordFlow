"""Expert-weight migration for expert-parallel load balancing (EPLB).

A rebalancer (e.g. DeepSeek's EPLB) maps every physical expert slot to a
logical expert. Moving from one map to the next, each rank must obtain the
logical experts its slots now host and does not hold yet. ``ExpertMigrator``
does that as one all-to-allv per layer on an CoordFlow communicator:

* an expert already on the rank is copied locally and never sent;
* an expert held by several ranks is fetched from the least-loaded holder;
* the experts a rank owes each peer are packed into one contiguous segment
  (one ``index_select`` per weight tensor), so a layer is a single plan --
  on the copy-engine backend, rotation rounds over PCIe -- instead of one
  send/receive per expert and tensor;
* layers are issued back to back with no host synchronization; the backend's
  double-buffered slots pipeline packing, transfer and unpacking across
  layers.

Weights are handled as bytes: any number of tensors per layer, any dtype, as
long as dimension 0 indexes the rank's slots and each tensor is contiguous.
"""
import numpy as np
import torch

from ..plan import Plan


def plan_layer(old, new, world, per):
    """One layer's moves.

    old, new: [world * per] logical expert of every physical slot.
    Returns (transfers, local): transfers is a sorted list of
    (src_rank, dst_rank, src_slot, dst_slot); local is a list of
    (rank, src_slot, dst_slot) copies within a rank.
    """
    holders = {}
    for p, e in enumerate(old):
        holders.setdefault(int(e), []).append(p)
    sent = np.zeros(world, dtype=np.int64)
    xfer, local = [], []
    for dst in range(world):
        mine = {}
        for j in range(per):
            mine.setdefault(int(old[dst * per + j]), j)
        for j in range(per):
            e = int(new[dst * per + j])
            if e in mine:
                if mine[e] != j:
                    local.append((dst, mine[e], j))
                continue
            src_p = min(holders[e], key=lambda p: sent[p // per])
            sent[src_p // per] += 1
            xfer.append((src_p // per, dst, src_p % per, j))
    xfer.sort()
    return xfer, local


class ExpertMigrator:
    def __init__(self, comm):
        self.comm = comm

    @staticmethod
    def _views(layer, per):
        return [t.data.view(per, -1).view(torch.uint8) for t in layer]

    def reserve(self, per, slot_bytes):
        """Allocate the worst case (a whole layer leaving / arriving) now, e.g.
        during a memory-profiling pass, so later migrations allocate nothing."""
        G = self.comm.world
        each = -(-per * slot_bytes // max(G - 1, 1))
        m = np.full((G, G), each, dtype=np.int64)
        np.fill_diagonal(m, 0)
        self.comm.prepare(Plan(m))

    def migrate(self, old, new, weights):
        """old, new: [layers, world * per] numpy maps; weights[layer] is the
        list of that layer's expert tensors on this rank, shape [per, ...].
        Returns the number of experts this rank received."""
        comm = self.comm
        G, me = comm.world, comm.rank
        received = 0
        for l, layer in enumerate(weights):
            per = layer[0].shape[0]
            views = self._views(layer, per)
            sizes = [v.shape[1] for v in views]
            slot = sum(sizes)
            xfer, local = plan_layer(old[l], new[l], G, per)
            m = np.zeros((G, G), dtype=np.int64)
            for src, dst, _, _ in xfer:
                m[src, dst] += slot
            plan = Plan(m)
            buf = comm.prepare(plan)
            for dst in range(G):                              # pack what I owe each peer
                rows = [ss for s, d, ss, _ in xfer if s == me and d == dst]
                if rows:
                    idx = torch.tensor(rows, device=buf.device)
                    off = int(plan.send_off[me, dst])
                    for v, b in zip(views, sizes):
                        n = len(rows)
                        torch.index_select(v, 0, idx, out=buf[off:off + n * b].view(n, b))
                        off += n * b
            res = comm.run(plan)
            mine = [(s, d) for r, s, d in local if r == me]   # sends are packed: slots are free
            if mine:
                src = torch.tensor([s for s, _ in mine], device=buf.device)
                dst = torch.tensor([d for _, d in mine], device=buf.device)
                for v in views:
                    v.index_copy_(0, dst, v.index_select(0, src))
            for src in range(G):
                rows = [ds for s, d, _, ds in xfer if s == src and d == me]
                if not rows:
                    continue
                res.wait(src)
                seg = res.segment(src)
                idx = torch.tensor(rows, device=buf.device)
                off = 0
                for v, b in zip(views, sizes):
                    n = len(rows)
                    v.index_copy_(0, idx, seg[off:off + n * b].view(n, b))
                    off += n * b
                received += len(rows)
        return received


class OnlineMigration:
    """Move to a new expert map while the model keeps serving.

    ``ExpertMigrator.migrate`` rewrites every layer in place, so the server
    must stop until the last byte has landed. Here one call to ``advance()``
    per model step does two things:

    1. commit the layers whose transfers were issued at the previous call: the
       compute stream waits for those transfers, copies the changed slots from
       the staging buffer into the live weights (``index_copy_``, in place, so
       CUDA graphs keep their addresses) and calls ``commit(layer)`` -- the
       caller swaps that layer's expert maps right there, on the same stream;
    2. issue the next ``per_step`` layers on a side stream: pack what peers
       need from the live weights (still the old layout, still being read by
       the forward pass -- reads only), exchange, and land the new slots in
       the staging buffer, compactly in the order of ``changed``.

    Every rank calls ``advance()`` at the same steps, so every rank switches a
    layer's map in the same step, and a layer's weights and map always change
    together. The forward pass that follows a commit waits for that layer's
    transfer only if it is still in flight; otherwise migration costs only
    link and copy-engine time under the forward pass.

    staging: ``per_step`` lists of tensors shaped like one layer's weights.
    """

    def __init__(self, migrator, old, new, weights, staging, commit, stream=None, serial=False):
        self.m = migrator
        self.old, self.new = old, new
        self.weights = weights
        self.staging = staging
        self.commit = commit
        self.stream = stream or torch.cuda.Stream()
        self.todo = [l for l in range(len(weights)) if not np.array_equal(old[l], new[l])]
        self.skipped = [l for l in range(len(weights)) if l not in set(self.todo)]
        self.inflight = []             # (layer, set index, changed idx tensor, done event)
        self.received = 0
        self.steps = 0
        self._free_ev = None           # compute stream: staging sets free after this
        # serial: the next forward waits for the layers issued now (they move alone,
        # between forwards) instead of running under the forward
        self.serial = serial

    def done(self):
        return not self.todo and not self.inflight

    def _issue(self, l, k):
        comm = self.m.comm
        G, me = comm.world, comm.rank
        layer = self.weights[l]
        per = layer[0].shape[0]
        views = self.m._views(layer, per)
        stage = self.m._views(self.staging[k], per)
        sizes = [v.shape[1] for v in views]
        slot = sum(sizes)
        xfer, local = plan_layer(self.old[l], self.new[l], G, per)
        m = np.zeros((G, G), dtype=np.int64)
        for src, dst, _, _ in xfer:
            m[src, dst] += slot
        plan = Plan(m)
        dev = views[0].device

        def idx(rows):
            return torch.tensor(rows, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)

        buf = comm.prepare(plan)
        for dst in range(G):                                     # pack what I owe each peer
            rows = [ss for s, d, ss, _ in xfer if s == me and d == dst]
            if rows:
                ix = idx(rows)
                off = int(plan.send_off[me, dst])
                for v, b in zip(views, sizes):
                    n = len(rows)
                    torch.index_select(v, 0, ix, out=buf[off:off + n * b].view(n, b))
                    off += n * b
        res = comm.run(plan)
        changed, row = [], 0
        mine = [(s, d) for r, s, d in local if r == me]
        if mine:                                                 # moves within this rank
            ix = idx([s for s, _ in mine])
            n = len(mine)
            for v, s_ in zip(views, stage):
                torch.index_select(v, 0, ix, out=s_[row:row + n])
            changed += [d for _, d in mine]
            row += n
        for src in range(G):
            rows = [ds for s, d, _, ds in xfer if s == src and d == me]
            if not rows:
                continue
            res.wait(src)
            seg = res.segment(src)
            n, off = len(rows), 0
            for s_, b in zip(stage, sizes):
                s_[row:row + n].copy_(seg[off:off + n * b].view(n, b))
                off += n * b
            changed += rows
            row += n
            self.received += n
        return idx(changed) if changed else None

    def advance(self):
        """Once per model step, on the thread that issues the forward pass."""
        cur = torch.cuda.current_stream()
        for l, k, ix, ev in self.inflight:                       # 1. commit
            cur.wait_event(ev)
            if ix is not None:
                per = self.weights[l][0].shape[0]
                n = ix.numel()
                for v, s_ in zip(self.m._views(self.weights[l], per),
                                 self.m._views(self.staging[k], per)):
                    v.index_copy_(0, ix, s_[:n])
            self.commit(l)
        self.inflight = []
        for l in self.skipped:                                   # unchanged layers: map only
            self.commit(l)
        self.skipped = []
        if self.todo:                                            # 2. issue
            free = torch.cuda.Event()
            free.record(cur)
            self.stream.wait_event(free)
            with torch.cuda.stream(self.stream):
                for k in range(min(len(self.staging), len(self.todo))):
                    l = self.todo.pop(0)
                    ix = self._issue(l, k)
                    ev = torch.cuda.Event()
                    ev.record(self.stream)
                    self.inflight.append((l, k, ix, ev))
            if self.serial:
                for _, _, _, ev in self.inflight:
                    cur.wait_event(ev)
        self.steps += 1
        return self.done()

    def finish(self):
        """Drain: commit everything (blocks the next forward until it lands)."""
        while not self.done():
            self.advance()
