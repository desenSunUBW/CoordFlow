"""SM push backend for small messages (decode).

At decode sizes the copy engine loses to NCCL: every DMA transfer and every
signal costs microseconds of launch and scheduling latency, serialized along
the copy stream (measured 0.135-0.223 ms of communication per MoE layer at 8
tokens/GPU, against 0.061 ms for NCCL's all-gather + reduce-scatter). This
backend does what NCCL's low-latency path does, minus the generality:

* one kernel per call writes every destination's bytes straight into that
  rank's receive slot (IPC-mapped peer memory, SM stores over P2P), then the
  last block per destination raises a flag in the *destination's* memory;
* one tiny kernel waits until every source's flag for this call is up --
  polling local memory, not across PCIe.

Only writes cross PCIe, never reads. DeepEP's intranode kernels, which also
read remote queue state, deadlock on this fabric within a few calls; this
protocol has nothing to reorder but posted writes behind a system fence.

Flags carry ``epoch * STRIDE + j`` (``j`` = call index within the step,
``epoch`` on the device), so a captured step replays correctly. Flags only
increase, so nothing is ever reset.

Slot reuse. A sender overwrites a receiver's slot without asking, so this
backend relies on the call chain: a slot is reused every second call, and by
the time a rank pushes call k+2 it has received the peer's call k+1 -- which
the peer only sent after consuming call k. That holds whenever each call's
result is consumed before the next call is issued (true for ``DecodeDispatcher``:
dispatch -> experts -> combine -> sum -> next layer). Steps must contain an
even number of calls so slot assignment repeats across graph replays.
"""
import os

import numpy as np
import torch
import torch.distributed as dist

from .. import _ext
from .base import Backend, Result

STRIDE = 1 << 20


class PushBackend(Backend):
    name = "sm"

    def __init__(self, group=None, slots=2, min_capacity=1 << 20, block_bytes=128 << 10,
                 max_blocks=None):
        if slots != 2:
            raise ValueError("the push backend's slot-reuse argument needs exactly 2 slots")
        super().__init__(group, slots, min_capacity)
        _ext.build()
        G = self.world
        # thread blocks per destination: 16 suits decode-size messages; prefill-size ones need more
        # SMs pushing to fill a PCIe link (COORDFLOW_SM_MAX_BLOCKS)
        if max_blocks is None:
            max_blocks = int(os.environ.get("COORDFLOW_SM_MAX_BLOCKS", "16"))
        self.block_bytes, self.max_blocks = block_bytes, max_blocks
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.flags = torch.zeros(G, dtype=torch.int64, device=self.device)   # flags[src]
        self.call = 0               # global call count: slot parity
        self.j = 0                  # call index within the step: flag values
        self.step_start = 0
        self._plans = {}
        self._opened = []                     # IPC bases to close
        # Peer memory is opened in *this* device's context: kernels here store
        # into it (see _ext.ipc_open).
        peer_flags = self._open_all(self.flags)
        self.flag_ptrs = torch.tensor(peer_flags, dtype=torch.int64, device=self.device)
        self._recv_opened = []
        self.recv_ptrs = []

    def _open_all(self, t):
        """All-gather t's IPC handle; return every rank's pointer to its copy."""
        allh = [None] * self.world
        dist.all_gather_object(allh, _ext.ipc_handle(t), group=self.group)
        ptrs = []
        for r in range(self.world):
            if r == self.rank:
                ptrs.append(t.data_ptr())
            else:
                p, base = _ext.ipc_open(allh[r])
                self._opened.append(base)
                ptrs.append(p)
        return ptrs

    def _alloc(self, send_cap, recv_cap):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        for base in self._recv_opened:
            _ext.ipc_close(base)
        self._recv_opened = []
        super()._alloc(send_cap, recv_cap)
        n_before = len(self._opened)
        self.recv_ptrs = [torch.tensor(self._open_all(t), dtype=torch.int64, device=self.device)
                          for t in self.recv]
        self._recv_opened = self._opened[n_before:]
        del self._opened[n_before:]
        torch.cuda.synchronize()
        dist.barrier(group=self.group)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        for base in self._recv_opened + self._opened:
            _ext.ipc_close(base)
        self._recv_opened, self._opened = [], []
        super().close()
        torch.cuda.synchronize()
        dist.barrier(group=self.group)

    def begin_step(self):
        if (self.call - self.step_start) % 2:
            raise RuntimeError("push backend: a step must contain an even number of calls")
        _ext.epoch_add(self.epoch, 1, torch.cuda.current_stream())
        self.j = 0
        self.step_start = self.call

    def prepare(self, plan):
        need = plan.max_send() > self.send_cap or plan.max_recv() > self.recv_cap
        if need and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("buffers must grow before CUDA-graph capture")
        self._grow(plan.max_send(), plan.max_recv())
        self.call += 1
        self.j += 1
        self.slot = self.call % self.slots
        return self.send[self.slot][:plan.send_bytes(self.rank)]

    def _launches(self, plan, schedule):
        """Per plan: a list of (jobs, counters, blocks per destination), one
        entry per kernel launch. With a matching schedule (rotation), one
        launch per round, each writing to that round's destination only --
        all destinations at once collapses on a PCIe host bridge exactly as
        DMA does (1.3 GB/s per port for SM stores, against 18.8 GB/s on a
        single edge). Destinations with no bytes still need their flag; they
        ride in the first launch."""
        key = (plan.key(), None if schedule is None else schedule.name)
        if key in self._plans:
            return self._plans[key]
        me, G = self.rank, self.world
        full = np.stack([plan.send_off[me], plan.recv_off[me], plan.matrix[me]], 1)
        if schedule is not None and schedule.is_matching() and schedule.rounds:
            groups = [[st.dst for st in rd if st.src == me] for rd in schedule.rounds]
            groups = [g for g in groups if g]
            empty = [d for d in range(G) if d != me and plan.matrix[me, d] == 0]
            if not groups:
                groups = [[]]
            groups[0] = groups[0] + empty + ([me] if plan.matrix[me, me] > 0 else [])
        else:
            groups = [list(range(G))]
        launches = []
        for g in groups:
            jobs = full.copy()
            mask = np.ones(G, dtype=bool)
            mask[g] = False
            jobs[mask, 2] = -1
            nmax = int(max([plan.matrix[me, d] for d in g] + [0]))
            bpd = int(min(self.max_blocks, max(1, -(-nmax // self.block_bytes))))
            launches.append((torch.tensor(jobs.reshape(-1), dtype=torch.int64, device=self.device),
                             torch.zeros(G, dtype=torch.int32, device=self.device), bpd))
        self._plans[key] = launches
        return launches

    def run(self, plan, schedule=None, streams=1):
        s, me, G = self.slot, self.rank, self.world
        cur = torch.cuda.current_stream()
        for jobs, counters, bpd in self._launches(plan, schedule):
            _ext.push(self.send[s], self.recv_ptrs[s], self.flag_ptrs, jobs, G, me, bpd, counters,
                      self.epoch, STRIDE, self.j, cur)
        _ext.wait_all(self.flags, G, me, self.epoch, STRIDE, self.j, cur)
        ev = torch.cuda.Event()
        ev.record(cur)
        return Result(plan, me, self.recv[s], {src: [ev] for src in range(G)}, ev)
