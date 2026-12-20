"""NCCL backend.

Two modes:

* ``schedule is None`` -- one ``all_to_all_single``. This is the reference
  every result is measured against. Run it with ``NCCL_P2P_LEVEL=SYS`` on a
  PCIe box whose GPUs sit behind host bridges: NCCL's default refuses direct
  P2P across a host bridge and stages through host memory (measured 4.2 vs
  20.4 GB/s per ring hop). The faster CUDA_MEMCPY settings are not usable
  under attention workloads, so SYS is the baseline.
* a ``Schedule`` -- each group of ``streams`` rounds becomes one
  ``batch_isend_irecv``. Same transport, our ordering: this separates what
  the schedule buys from what the copy engine buys.
"""
import torch
import torch.distributed as dist

from .base import Backend, Result


class NcclBackend(Backend):
    name = "nccl"

    def __init__(self, group=None, slots=2, min_capacity=1 << 20):
        super().__init__(group, slots, min_capacity)
        self.cs = torch.cuda.Stream()
        self.freed = [None] * slots        # event: slot's sends have completed
        # Bring the communicator up now, so the first timed call does not.
        t = torch.zeros(1, device=self.device)
        dist.all_reduce(t, group=group)
        torch.cuda.synchronize()

    def _alloc(self, send_cap, recv_cap):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        super()._alloc(send_cap, recv_cap)
        self.freed = [None] * self.slots

    def prepare(self, plan):
        self._grow(plan.max_send(), plan.max_recv())
        self.slot = (self.slot + 1) % self.slots
        ev = self.freed[self.slot]
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        return self.send[self.slot][:plan.send_bytes(self.rank)]

    def run(self, plan, schedule=None, streams=1):
        s, me, G = self.slot, self.rank, self.world
        send, recv = self.send[s], self.recv[s]
        cs = self.cs
        cs.wait_stream(torch.cuda.current_stream())
        events = {}
        with torch.cuda.stream(cs):
            if schedule is None and getattr(plan, "sizes", None) is not None:
                # broadcast plan, native: NCCL's own all_gather. Unequal
                # shards are padded to the largest and compacted afterwards.
                n = int(plan.sizes.max())
                if (plan.sizes == n).all():
                    dist.all_gather_into_tensor(recv[:G * n], send[:n], group=self.group)
                else:
                    pad = torch.zeros(n, dtype=send.dtype, device=send.device)
                    pad[:plan.sizes[me]].copy_(send[:plan.sizes[me]])
                    tmp = torch.empty(G * n, dtype=send.dtype, device=send.device)
                    dist.all_gather_into_tensor(tmp, pad, group=self.group)
                    for src in range(G):
                        o, m = int(plan.recv_off[src, me]), int(plan.sizes[src])
                        recv[o:o + m].copy_(tmp[src * n:src * n + m])
                ev = torch.cuda.Event()
                ev.record(cs)
                events = {src: [ev] for src in range(G)}
            elif schedule is None:
                ins = [int(x) for x in plan.matrix[me]]
                outs = [int(x) for x in plan.matrix[:, me]]
                dist.all_to_all_single(recv[:sum(outs)], send[:sum(ins)], outs, ins,
                                       group=self.group)
                ev = torch.cuda.Event()
                ev.record(cs)
                events = {src: [ev] for src in range(G)}
            else:
                for st in schedule.local:
                    if st.dst == me:
                        recv[st.dst_off:st.dst_off + st.nbytes].copy_(
                            send[st.src_off:st.src_off + st.nbytes])
                        ev = torch.cuda.Event()
                        ev.record(cs)
                        events.setdefault(me, []).append(ev)
                step = max(1, streams if streams > 0 else len(schedule.rounds))
                for g in range(0, len(schedule.rounds), step):
                    ops, srcs = [], []
                    for rd in schedule.rounds[g:g + step]:
                        for st in rd:
                            if st.src == me:
                                ops.append(dist.P2POp(
                                    dist.isend, send[st.src_off:st.src_off + st.nbytes],
                                    self._global(st.dst), group=self.group))
                            if st.dst == me:
                                ops.append(dist.P2POp(
                                    dist.irecv, recv[st.dst_off:st.dst_off + st.nbytes],
                                    self._global(st.src), group=self.group))
                                srcs.append(st.src)
                    if not ops:
                        continue
                    for w in dist.batch_isend_irecv(ops):
                        w.wait()
                    ev = torch.cuda.Event()
                    ev.record(cs)
                    for src in srcs:
                        events.setdefault(src, []).append(ev)
            done = torch.cuda.Event()
            done.record(cs)
        self.freed[s] = done
        return Result(plan, me, recv, events, done)
