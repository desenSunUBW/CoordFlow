"""Backend contract.

A backend owns a small ring of persistent send/receive buffers ("slots") and
executes a ``Schedule`` between them. The caller's side of a call is:

    send = backend.prepare(plan)     # uint8 view of this call's send slot;
                                     # current stream already waits until the
                                     # slot is no longer being read by peers
    ... pack into ``send`` on the current stream ...
    res = backend.run(plan, schedule, streams)
    res.wait(src)                    # current stream waits for src's data
    res.segment(src)                 # uint8 view of what src sent

Packing in place is what makes this zero-copy for frontends that already
gather (MoE token permutation, sparse K/V block selection); ``Communicator``
wraps it for callers that just have a tensor.

The receive slot of a call stays valid until ``slots`` further calls.
"""
import os

import torch
import torch.distributed as dist

from .. import measure


class Result:
    def __init__(self, plan, rank, recv, events, all_done):
        self.plan = plan
        self.rank = rank
        self._recv = recv
        self._events = events            # src -> [Event] (one per piece)
        self._all = all_done             # Event: every piece of this call landed

    def segment(self, src):
        off = int(self.plan.recv_off[src, self.rank])
        n = int(self.plan.matrix[src, self.rank])
        return self._recv[off:off + n]

    @property
    def data(self):
        return self._recv[:self.plan.recv_bytes(self.rank)]

    def wait(self, src=None, stream=None):
        """Make ``stream`` (default: current) wait for ``src``'s data, or for
        everything when ``src`` is None."""
        t0 = measure.event() if stream is None else None   # the caller's (compute) stream's stall only
        stream = stream or torch.cuda.current_stream()
        if src is None:
            stream.wait_event(self._all)
        else:
            for ev in self._events.get(src, ()):
                stream.wait_event(ev)
        measure.wait("p2p", t0, measure.event(stream))

    def sources(self):
        """Sources in the order their data is scheduled to land."""
        return list(self._events)


class Backend:
    name = "base"

    def consume(self):
        """Declare every result issued so far consumed (see the copy-engine
        backend); a no-op where slots are not written by peers."""

    def __init__(self, group=None, slots=2, min_capacity=1 << 20):
        if not dist.is_initialized():
            raise RuntimeError("coordflow needs torch.distributed initialized")
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.slots = slots
        self.slot = -1
        self.min_capacity = min_capacity
        self.send_cap = 0
        self.recv_cap = 0
        self.send = []
        self.recv = []

    def _global(self, r):
        """Group rank -> global rank, which is what P2POp wants."""
        return dist.get_global_rank(self.group, r) if self.group is not None else r

    def _grow(self, need_send, need_recv):
        """Collective: every rank computes the same need from the same plan."""
        if need_send <= self.send_cap and need_recv <= self.recv_cap:
            return
        cap_s = max(self.send_cap, self.min_capacity)
        cap_r = max(self.recv_cap, self.min_capacity)
        while cap_s < need_send:
            cap_s = cap_s * 3 // 2
        while cap_r < need_recv:
            cap_r = cap_r * 3 // 2
        self._alloc(cap_s, cap_r)
        self.send_cap, self.recv_cap = cap_s, cap_r

    def _alloc(self, send_cap, recv_cap):
        self.send = [torch.empty(send_cap, dtype=torch.uint8, device=self.device)
                     for _ in range(self.slots)]
        self.recv = [torch.empty(recv_cap, dtype=torch.uint8, device=self.device)
                     for _ in range(self.slots)]

    def begin_step(self):
        """Start of a step that may be captured into a CUDA graph. Backends
        whose synchronization is graph-safe as-is need nothing here."""

    def close(self):
        """Collective. Release buffers; call before destroy_process_group."""
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.send, self.recv = [], []
        self.send_cap = self.recv_cap = 0

    def prepare(self, plan):
        raise NotImplementedError

    def run(self, plan, schedule, streams=1):
        raise NotImplementedError


def env_flag(name, default="0"):
    return os.environ.get(name, default) not in ("0", "", "false", "False")
