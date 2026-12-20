"""Communication plan: who sends how many bytes to whom.

A plan is a G x G byte matrix ``M`` where ``M[s, d]`` is what rank ``s`` sends
to rank ``d``. Every workload is lowered to this one object:

* sparse attention -- ``M[s, d]`` is the K/V blocks of ``s`` that some query
  block on ``d`` attends to;
* MoE dispatch -- ``M[s, d]`` is the tokens on ``s`` routed to experts on ``d``;
  combine is the transpose.

Buffer layout follows all_to_allv: rank ``s``'s send buffer holds its G
outgoing segments back to back in destination order, rank ``d``'s receive
buffer holds its G incoming segments back to back in source order. Every rank
holds the whole matrix, so every rank can compute every offset -- which is what
lets a receiver *pull* from a peer's buffer without asking it anything.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Step:
    """One contiguous copy: ``nbytes`` from ``src``'s send buffer at ``src_off``
    to ``dst``'s receive buffer at ``dst_off``."""
    src: int
    dst: int
    src_off: int
    dst_off: int
    nbytes: int


class Plan:
    def __init__(self, matrix, priority=None):
        m = np.asarray(matrix, dtype=np.int64)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError(f"plan matrix must be square, got {m.shape}")
        if (m < 0).any():
            raise ValueError("plan matrix has negative entries")
        self.matrix = m
        self.world = m.shape[0]
        # send_off[s, d]: where the segment for d starts in s's send buffer.
        self.send_off = np.cumsum(m, axis=1) - m
        # recv_off[s, d]: where the segment from s starts in d's receive buffer.
        self.recv_off = np.cumsum(m, axis=0) - m
        if priority is not None:
            priority = np.asarray(priority, dtype=np.float64)
            if priority.shape != m.shape:
                raise ValueError("priority must have the plan's shape")
        # priority[s, d]: lower is needed earlier by the consumer on d.
        self.priority = priority
        self._key = None

    @classmethod
    def uniform(cls, world, nbytes):
        m = np.full((world, world), nbytes, dtype=np.int64)
        return cls(m)

    def send_bytes(self, rank):
        return int(self.matrix[rank].sum())

    def recv_bytes(self, rank):
        return int(self.matrix[:, rank].sum())

    def max_send(self):
        return int(self.matrix.sum(axis=1).max())

    def max_recv(self):
        return int(self.matrix.sum(axis=0).max())

    def segment(self, src, dst, start=0, nbytes=None):
        """The ``Step`` for bytes ``[start, start + nbytes)`` of segment s->d."""
        total = int(self.matrix[src, dst])
        if nbytes is None:
            nbytes = total - start
        if start < 0 or start + nbytes > total:
            raise ValueError(f"piece [{start}, {start + nbytes}) outside segment of {total}")
        return Step(src, dst, int(self.send_off[src, dst]) + start,
                    int(self.recv_off[src, dst]) + start, nbytes)

    def transpose(self):
        """The reverse plan (MoE combine): everything that came in goes back."""
        pr = None if self.priority is None else self.priority.T
        return Plan(self.matrix.T, pr)

    def key(self):
        """Hashable identity, for caching schedules across calls."""
        if self._key is None:
            pr = None if self.priority is None else self.priority.tobytes()
            self._key = (self.world, self.matrix.tobytes(), pr)
        return self._key

    @classmethod
    def broadcast(cls, sizes, priority=None):
        """All-gather: every rank sends its whole shard to every rank."""
        return BroadcastPlan(sizes, priority)

    def __repr__(self):
        return f"Plan(world={self.world}, total={int(self.matrix.sum())} B)"


class BroadcastPlan(Plan):
    """An all-gather as a plan: ``M[s, d] = sizes[s]`` for every ``d``.

    The send side is *aliased*: rank ``s`` keeps one copy of its shard
    (``send_off[s, d] = 0`` for every ``d``), and every receiver reads the
    same bytes. Nothing is packed per destination, so the sender writes
    ``sizes[s]`` bytes, not ``G x sizes[s]``. The receive side is the usual
    source-major layout, so ``Result.segment(s)`` is ``s``'s shard. With the
    rotation schedule, each source is read by one receiver per round -- the
    port model again, now for a broadcast.

    ``transpose()`` is the matching reduce-scatter layout: rank ``d`` sends
    block ``s`` (``sizes[s]`` bytes) to ``s``, blocks in rank order.
    """

    def __init__(self, sizes, priority=None):
        sizes = np.asarray(sizes, dtype=np.int64)
        G = len(sizes)
        super().__init__(np.repeat(sizes[:, None], G, axis=1), priority)
        self.sizes = sizes
        self.send_off = np.zeros((G, G), dtype=np.int64)

    def send_bytes(self, rank):
        return int(self.sizes[rank])

    def max_send(self):
        return int(self.sizes.max())

    def key(self):
        if self._key is None:
            self._key = ("broadcast",) + super().key()
        return self._key

    def __repr__(self):
        return f"BroadcastPlan(world={self.world}, shard={self.sizes.tolist()} B)"
