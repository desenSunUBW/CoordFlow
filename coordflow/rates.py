"""Measured link rates: the topology as the schedulers see it.

Nothing here is a constant of the machine. A ``Rates`` holds what one probe
measured on this node, and the schedulers that take one turn bytes into
time with it:

  pair[s, d]    GB/s of one copy from s's outbound port to d's inbound port
                with the fabric otherwise idle: the link rate for peers that
                meet at one switch or root complex, less for pairs whose
                traffic crosses between them
  start_ms      ms a copy costs before it moves its first byte (issue + wait)
  chain         GB/s of a chunk-by-chunk ring relay: a shard forwarded hop by
                hop as each chunk lands (``relay_run``); below the pair rate
                because every hop waits for a chunk before it forwards it
  reduce_chain  the same for a ring reduce, where each hop also adds; None
                until measured -- the planner then offers no ring reduce

``probe(comm)`` is a collective: every pair is measured alone, one after the
other, so each number is a port's exclusive rate rather than a share of it.
``resolve(comm, spec)`` turns a ``Communicator(rates=...)`` argument, or the
COORDFLOW_RATES environment variable, into a ``Rates``: ``"probe"`` measures at
start-up, a path loads a saved probe (and probes and saves when the file is
missing), None keeps the schedulers in bytes.

    torchrun --nproc_per_node 4 -m coordflow.rates [out.json]      probe, print, save
"""
import json
import os
import socket

import numpy as np
import torch
import torch.distributed as dist

from .plan import Plan


class Rates:
    def __init__(self, pair, start_ms=0.0, chain=None, reduce_chain=None, meta=None):
        pair = np.asarray(pair, dtype=np.float64)
        if pair.ndim != 2 or pair.shape[0] != pair.shape[1]:
            raise ValueError(f"pair must be square, got {pair.shape}")
        self.pair = pair
        self.G = pair.shape[0]
        off = pair[~np.eye(self.G, dtype=bool)]
        self.max = float(off.max()) if off.size else 1.0
        self.start_ms = float(start_ms)
        self.chain = None if chain is None else float(chain)
        self.reduce_chain = None if reduce_chain is None else float(reduce_chain)
        self.meta = meta or {}

    def gbs(self, a, b):
        return self.max if a == b else float(self.pair[a, b])

    def slow(self):
        """Factor by which each pair is slower than the fastest one (1.0 on the
        fastest pairs, >1 on cross-group pairs; diagonal and unmeasured pairs 1.0)."""
        f = np.ones_like(self.pair)
        ok = self.pair > 0
        np.fill_diagonal(ok, False)
        f[ok] = self.max / self.pair[ok]
        return f

    def groups(self, tol=0.15):
        """Ranks whose pairwise rate is within ``tol`` of the fastest pair form one
        group (one switch / root complex); transitive closure of that relation."""
        G = self.G
        parent = list(range(G))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        lim = (1 - tol) * self.max
        for a in range(G):
            for b in range(a + 1, G):
                if self.pair[a, b] >= lim and self.pair[b, a] >= lim:
                    parent[find(a)] = find(b)
        out = {}
        for r in range(G):
            out.setdefault(find(r), []).append(r)
        return sorted(out.values(), key=lambda g: g[0])

    def cross(self):
        """Mean rate of the pairs that cross between groups, or None if there are none."""
        groups = self.groups()
        of = {r: i for i, g in enumerate(groups) for r in g}
        x = [self.pair[a, b] for a in range(self.G) for b in range(self.G)
             if a != b and of[a] != of[b] and self.pair[a, b] > 0]
        return float(np.mean(x)) if x else None

    # -- persistence -----------------------------------------------------------
    def to_dict(self):
        return dict(pair=self.pair.tolist(), start_ms=self.start_ms, chain=self.chain,
                    reduce_chain=self.reduce_chain, meta=self.meta)

    @classmethod
    def from_dict(cls, d):
        return cls(d["pair"], d.get("start_ms", 0.0), d.get("chain"), d.get("reduce_chain"), d.get("meta"))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __repr__(self):
        g = self.groups()
        s = f"Rates(G={self.G}, link {self.max:.1f} GB/s, groups {g}"
        c = self.cross()
        if c is not None:
            s += f", cross {c:.1f} GB/s"
        s += f", start {self.start_ms * 1e3:.0f} us"
        if self.chain is not None:
            s += f", chain {self.chain:.1f} GB/s"
        if self.reduce_chain is not None:
            s += f", reduce chain {self.reduce_chain:.1f} GB/s"
        return s + ")"


def _timed(comm, plan, run):
    """Run ``run()`` after a barrier; ms on this rank from before the call until
    every piece it receives has landed."""
    dist.barrier(group=comm.group)
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    res = run()
    res.wait()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1)


def probe(comm, nbytes=32 << 20, reps=3, chain=True, small=1 << 16):
    """Collective. Measures every ordered pair alone (``reps`` copies of
    ``nbytes``, the fastest counts), the per-copy start cost (a ``small`` copy),
    and, if ``chain``, the ring relay rate of the copy-engine backend."""
    G, me = comm.world, comm.rank
    dev = comm.backend.device
    pair = np.zeros((G, G))
    starts = []
    for s in range(G):
        for d in range(G):
            if s == d:
                continue
            best = {}
            for n in (small, nbytes):
                m = np.zeros((G, G), dtype=np.int64)
                m[s, d] = n
                plan = Plan(m)
                ts = []
                for _ in range(reps):
                    comm.prepare(plan)                      # whatever is in the slot is the payload
                    ts.append(_timed(comm, plan, lambda: comm.run(plan, scheduler="concurrent")))
                best[n] = min(ts)
            if me == d:
                starts.append(best[small])
                pair[s, d] = nbytes / ((best[nbytes] - best[small]) * 1e6)     # bytes/ms -> GB/s
    t = torch.tensor(pair, device=dev)
    dist.all_reduce(t, group=comm.group)                                       # one writer per entry
    pair = t.cpu().numpy()
    st = torch.tensor([sum(starts), float(len(starts))], device=dev)
    dist.all_reduce(st, group=comm.group)
    start_ms = float(st[0] / st[1]) if st[1] > 0 else 0.0

    ch = None
    be = comm.backend
    if chain and G >= 3 and getattr(be, "name", "") == "ce" and hasattr(be, "relay_run"):
        chunk = 4 << 20
        ts = []
        for s in range(G):                      # every ring position once; the last hop measures
            sizes = np.zeros(G, dtype=np.int64)
            sizes[s] = nbytes
            plan = Plan.broadcast(sizes)
            for _ in range(reps):
                comm.prepare(plan)
                t_ = _timed(comm, plan, lambda: be.relay_run(plan, chunk=chunk))
                be.consume()
                if me == (s - 1) % G:
                    ts.append(t_)
        # G-1 hops pipelined at chunk granularity: the last hop ends one chunk
        # per extra hop after the first would have, so the bytes it effectively
        # waited for are nbytes + (G-2) chunks.
        local = torch.tensor([min(ts) if ts else 0.0, 1.0 if ts else 0.0], device=dev)
        dist.all_reduce(local, group=comm.group)
        if local[1] > 0:
            t_ms = float(local[0] / local[1])
            ch = (nbytes + (G - 2) * min(chunk, nbytes)) / ((t_ms - start_ms) * 1e6)

    meta = dict(host=socket.gethostname(), device=torch.cuda.get_device_name(dev), nbytes=nbytes, reps=reps)
    return Rates(pair, start_ms, ch, None, meta)


def resolve(comm, spec=None):
    """``Communicator(rates=spec)``: None (then COORDFLOW_RATES if set), "probe", a
    path, a dict, or a ``Rates``. A path that does not exist is probed and written
    by rank 0."""
    if spec is None:
        spec = os.environ.get("COORDFLOW_RATES") or None
    if spec is None or isinstance(spec, Rates):
        return spec
    if isinstance(spec, dict):
        return Rates.from_dict(spec)
    if spec == "probe":
        return probe(comm)
    if os.path.exists(spec):
        r = Rates.load(spec)
        if r.G != comm.world:
            raise ValueError(f"{spec} holds rates for {r.G} GPUs, group has {comm.world}")
        return r
    r = probe(comm)
    if comm.rank == 0:
        r.save(spec)
    return r


if __name__ == "__main__":
    import sys
    from .comm import Communicator

    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    comm = Communicator(backend="ce")
    r = probe(comm)
    if dist.get_rank() == 0:
        print(r)
        with np.printoptions(precision=1, suppress=True):
            print(r.pair)
        if len(sys.argv) > 1:
            r.save(sys.argv[1])
            print("saved", sys.argv[1])
    comm.close()
    dist.destroy_process_group()
