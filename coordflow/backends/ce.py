"""Copy-engine backend: receivers pull from peers' send slots with
cudaMemcpyPeerAsync, so the bytes move on the DMA engines and no SM is spent.

Why it exists. On PCIe, NCCL's P2P drives copies from SMs; compute placed
under a transfer competes with it rather than filling idle capacity (a
transfer of identical bytes ran 22% longer with compute beside it). The copy
engine does not take SMs. It still writes local HBM at line rate, so kernels
beside it run a few percent slower -- not free, but a different resource.

Protocol. Every rank's send slots are IPC-exported once (re-exported only when
they grow). All synchronization is stream-ordered counters on a shared host
page (``signal.HostSignals``); no NCCL call and no host wait on the data path.
Call ``c`` uses slot ``c % slots``:

  READY[r] = c   rank r has packed call c        (written after the pack)
  PROG[r]  = t   rank r finished the piece whose token is t
  DONE[r]  = c   rank r finished every pull of call c

  * a pull from ``s`` waits READY[s] >= c;
  * ``prepare`` waits DONE[r] >= c - slots for every peer before handing out
    the slot again -- nobody is still reading the old contents;
  * lockstep (``streams == 1``): a pull from ``s`` in round k also waits for
    the previous puller of ``s`` to finish its piece. That enforces the port
    model -- one reader per source at a time -- as a dependency graph rather
    than a barrier. Without it, ranks with light rounds run ahead and pile
    onto sources a heavy receiver is still reading: on a skewed MoE plan
    that cost 22.5 ms against NCCL's 16.2, because NCCL's send/recv
    rendezvous enforces the same thing implicitly.

Requirements: every process sees every GPU under the same index (torchrun's
default); direct peer access between every pair the schedule uses (checked);
PYTORCH_CUDA_ALLOC_CONF without expandable_segments -- that memory is exported
by file descriptor, which ptrace_scope=1 blocks between processes.
"""
import os

import torch
import torch.distributed as dist
import torch.multiprocessing.reductions as red

from .. import _ext, measure
from ..signal import HostSignals
from .base import Backend, Result

READY, DONE, PROG, CONSUMED = 0, 1, 2, 3
LANDED = 4                # LANDED + d: "my push of call c into d's slot has landed"
MAX_ROUNDS = 1 << 16
SEG = 64                  # READY = call * SEG + segments ready; SEG - 1 = all of them
STRIDE = 1 << 20          # calls per step, in "kernel" signal mode


class CopyEngineBackend(Backend):
    name = "ce"

    def __init__(self, group=None, slots=2, min_capacity=1 << 20, max_streams=8,
                 lockstep=True, signals="stream", stage_sync=None):
        """signals: "stream" -- cuStreamWaitValue / WriteValue on immediates,
        no kernels at all (the default; best for eager prefill).
        "kernel" -- one-thread kernels whose values derive from a device-side
        epoch, so a step can be captured into a CUDA graph and replayed (decode).
        Call ``begin_step()`` at the start of every step, inside the capture."""
        if signals not in ("stream", "kernel"):
            raise ValueError(f"signals must be 'stream' or 'kernel', not {signals!r}")
        conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments:True" in conf.replace(" ", ""):
            raise RuntimeError(
                "copy-engine backend cannot export expandable_segments memory across "
                "processes; unset expandable_segments in PYTORCH_CUDA_ALLOC_CONF")
        super().__init__(group, slots, min_capacity)
        _ext.build()
        self.lockstep = lockstep
        # How stages (rounds) are kept apart at run time, for matching
        # schedules with one copy stream. "lockstep": a pull waits only for
        # the previous reader of the same source (default); "none": no wait;
        # "barrier": every rank finished the previous round; "pairwise": the
        # two partners of this round (my source, my reader) finished it.
        self.stage_sync = stage_sync or ("lockstep" if lockstep else "none")
        if self.stage_sync not in ("lockstep", "none", "barrier", "pairwise"):
            raise ValueError(f"unknown stage_sync {self.stage_sync!r}")
        self.copy_streams = [torch.cuda.Stream() for _ in range(max_streams)]
        self.ctrl = torch.cuda.Stream()
        self.sig = HostSignals(group, LANDED + 2 * self.world)   # LANDED+dst, RELAY+src
        self.peer_recv = {}
        self._recv_bases = []
        self.signals = signals
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.call = 0
        self.peer = {}
        self._consumed_upto = 0          # last call whose result the caller has declared consumed
        self.on_pull = None              # optional (begin, end) callbacks around each pull's copy
        self._consumed_ev = None

    def _peers(self):
        return [r for r in range(self.world) if r != self.rank]

    def _alloc(self, send_cap, recv_cap):
        # Every peer must be done reading the old slots before they go away.
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.peer, self.peer_recv = {}, {}
        for b in self._recv_bases:
            _ext.ipc_close(b)
        self._recv_bases = []
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        torch.cuda.ipc_collect()
        super()._alloc(send_cap, recv_cap)
        # One export per consumer: torch's IPC reference counting assumes each
        # reduce_tensor is rebuilt exactly once; sharing one with G-1 peers
        # leaves the producer's counters wrong and the process crashing at exit.
        mine = {r: [red.reduce_tensor(t) for t in self.send] for r in self._peers()}
        allp = [None] * self.world
        dist.all_gather_object(allp, (mine, [_ext.ipc_handle(t) for t in self.recv]),
                               group=self.group)
        for r in self._peers():
            snd, rcv = allp[r]
            self.peer[r] = [fn(*args) for fn, args in snd[self.rank]]
            # Receive slots are written *by us* (push calls), so they are
            # opened in this device's context. torch's rebuild opens under the
            # owning device: fine for our copy engine reading peer memory, but
            # a copy issued here that *writes* through such a mapping stages
            # through host memory (measured: a 4x slower layer).
            opened = [_ext.ipc_open(h) for h in rcv]
            self.peer_recv[r] = [p for p, _ in opened]
            self._recv_bases.extend(b for _, b in opened)
        dev = self.device.index
        bad = [r for r in self._peers()
               if not torch.cuda.can_device_access_peer(dev, self.peer[r][0].device.index)]
        if bad:
            raise RuntimeError(
                f"rank {self.rank} (cuda:{dev}) has no direct peer access to ranks {bad}; "
                f"cudaMemcpyPeerAsync would silently stage through host memory (~20x "
                f"slower). Use the nccl backend on this topology.")
        for r in self._peers():              # let PyTorch do its peer-access bookkeeping
            self.recv[0][:1].copy_(self.peer[r][0][:1])
        torch.cuda.synchronize()
        dist.barrier(group=self.group)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.peer, self.peer_recv = {}, {}   # unmap peers before anyone frees
        for b in self._recv_bases:
            _ext.ipc_close(b)
        self._recv_bases = []
        self.sig.close()
        super().close()
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        torch.cuda.ipc_collect()

    # -- signal values ------------------------------------------------------
    # A signal's value is (epoch * STRIDE + k) * scale + add, with k the call
    # index (within the step in "kernel" mode, global in "stream" mode, where
    # the epoch is always 0 and the value is an immediate).
    def _put(self, stream, idx, k, scale=1, add=0):
        if self.signals == "kernel":
            self.sig.write_dev(stream, idx, self.epoch, STRIDE * scale, k * scale + add)
        else:
            self.sig.write(stream, idx, k * scale + add)

    def _get(self, stream, rank, idx, k, scale=1, add=0):
        if self.signals == "kernel":
            self.sig.wait_dev(stream, rank, idx, self.epoch, STRIDE * scale, k * scale + add)
        else:
            self.sig.wait(stream, rank, idx, k * scale + add)

    def begin_step(self):
        """Kernel mode: start a new step (one CUDA-graph replay). Advances the
        device epoch and waits until every peer finished every call of the
        previous step, so slots can be reused from call 1. A no-op in stream
        mode."""
        if self.signals != "kernel":
            return
        cur = torch.cuda.current_stream()
        prev_calls = self.call
        _ext.epoch_add(self.epoch, 1, cur)
        if prev_calls > 0:
            for r in self._peers():          # DONE[r] >= (epoch-1)*STRIDE + prev_calls
                self._get(cur, r, DONE, prev_calls - STRIDE)
        self.call = 0

    def prepare(self, plan):
        need = plan.max_send() > self.send_cap or plan.max_recv() > self.recv_cap
        if need and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("buffers must grow before CUDA-graph capture: run the "
                               "step once eagerly first")
        self._grow(plan.max_send(), plan.max_recv())
        self.call += 1
        self.slot = self.call % self.slots
        prev = self.call - self.slots
        if prev >= 1:
            cur = torch.cuda.current_stream()
            # Callers consume a call's result before issuing the call that
            # reuses its slot, so everything on this stream so far includes
            # that consumption: publish it for peers that push into us.
            if prev > self._consumed_upto:               # not already published by consume()
                self._put(cur, CONSUMED, prev)
                self._consumed_upto = prev
            for r in self._peers():
                self._get(cur, r, DONE, prev)
        return self.send[self.slot][:plan.send_bytes(self.rank)]

    def consume(self):
        """The caller is done (on the current stream) with every result issued so
        far: publish it now, so peers may push into those receive slots, instead
        of at the ``prepare`` that reuses them. With pushes (relay, pushed
        combine) the difference is what keeps a rank that is still busy with its
        own work -- a long attention before its next exchange -- from holding
        back the ranks that write into it."""
        cur = torch.cuda.current_stream()
        if self.call > self._consumed_upto:
            self._put(cur, CONSUMED, self.call)
            self._consumed_upto = self.call
        ev = torch.cuda.Event()
        ev.record(cur)
        self._consumed_ev = ev

    def _staged(self, schedule, mode, c, s, cs, recv, events, progressive):
        """Round-by-round execution with explicit stage alignment (the
        baselines lockstep is compared against). Every rank writes PROG at the
        end of every round -- idle rounds included -- so peers can align."""
        me = self.rank
        mine = {k: st for k, rd in enumerate(schedule.rounds) for st in rd if st.dst == me}
        reader = {k: st.dst for k, rd in enumerate(schedule.rounds) for st in rd if st.src == me}
        waited = set()
        for k in range(len(schedule.rounds)):
            if k > 0:
                if mode == "barrier":
                    partners = [r for r in range(self.world) if r != me]
                else:
                    partners = {p for p in (getattr(mine.get(k), "src", None), reader.get(k))
                                if p is not None and p != me}
                for p in partners:
                    self._get(cs, p, PROG, c, MAX_ROUNDS, k)      # p finished round k-1
            st = mine.get(k)
            if st is not None:
                if st.src not in waited:
                    need = SEG - 1 if progressive is None else int(progressive(st.src))
                    self._get(cs, st.src, READY, c, SEG, need)
                    waited.add(st.src)
                src = self.peer[st.src][s][st.src_off:st.src_off + st.nbytes]
                t0 = measure.event(cs)
                _ext.peer_copy(recv[st.dst_off:st.dst_off + st.nbytes], src, cs)
                measure.xfer("p2p", t0, measure.event(cs), st.nbytes)
                ev = torch.cuda.Event()
                ev.record(cs)
                events.setdefault(st.src, []).append(ev)
            self._put(cs, PROG, c, MAX_ROUNDS, k + 1)                # finished round k

    @staticmethod
    def _after(schedule):
        """For each (round, src): who read ``src`` last before this round,
        and in which round -- the piece a lockstep pull must wait for."""
        last, dep = {}, {}
        for k, rd in enumerate(schedule.rounds):
            for st in rd:
                dep[(k, st.src)] = last.get(st.src)
            for st in rd:
                last[st.src] = (st.dst, k)
        return dep

    def push_run(self, plan):
        """Sender-driven call, for producers that finish segments one at a
        time (a combine after per-source experts). Call after ``prepare``;
        then ``h.push(d)`` as soon as the segment for ``d`` is in the slot,
        and ``h.finish()`` once all are pushed.

        Why push and not progressive pulls. A pull that waits for a segment
        the sender has not computed yet is a GPU wait on *future* host work
        on another rank. Any implicitly synchronizing call meanwhile -- a
        cudaMalloc from a cold caching allocator is enough -- stalls each
        rank's host until its streams drain, and the streams wait on each
        other's future work: a cross-rank deadlock, hit on the first call of
        every fresh process. A push only waits on work already issued: the
        local compute that produced the segment, and the receiver's
        consumption of a call two slots back."""
        return _PushCall(self, plan)

    def run(self, plan, schedule, streams=1, progressive=None):
        """progressive: None, or ``need(src) -> int`` -- the pull from ``src``
        waits only until ``src`` has marked that many of its segments ready
        (``Result.mark(n)``, called by the sender as it fills its slot),
        instead of the whole slot. Lets a combine start on the first expert
        outputs while the rest are still being computed."""
        c, s, me = self.call, self.slot, self.rank
        send, recv = self.send[s], self.recv[s]
        cur = torch.cuda.current_stream()
        if progressive is None:
            self._put(cur, READY, c, SEG, SEG - 1)   # after the pack: everything ready

        pulls = schedule.pulls(me)
        ns = len(pulls) if streams <= 0 else streams
        ns = max(1, min(ns, len(pulls), len(self.copy_streams)))
        css = self.copy_streams[:ns]
        mode = self.stage_sync if (ns == 1 and schedule.is_matching()) else "none"
        lock = mode == "lockstep"
        dep = self._after(schedule) if lock else {}
        for cs in css:
            cs.wait_stream(cur)                  # receive slot no longer in use
        events = {}
        for st in schedule.local:
            if st.dst == me:
                with torch.cuda.stream(css[0]):
                    recv[st.dst_off:st.dst_off + st.nbytes].copy_(
                        send[st.src_off:st.src_off + st.nbytes])
                ev = torch.cuda.Event()
                ev.record(css[0])
                events.setdefault(me, []).append(ev)
        ready = set()
        if mode in ("barrier", "pairwise"):
            self._staged(schedule, mode, c, s, css[0], recv, events, progressive)
            pulls = []
        for j, (k, st) in enumerate(pulls):
            cs = css[j % ns]
            if (st.src, j % ns) not in ready:
                need = SEG - 1 if progressive is None else int(progressive(st.src))
                self._get(cs, st.src, READY, c, SEG, need)
                ready.add((st.src, j % ns))
            prev = dep.get((k, st.src))
            if prev is not None and prev[0] != me:
                self._get(cs, prev[0], PROG, c, MAX_ROUNDS, prev[1] + 1)
            src = self.peer[st.src][s][st.src_off:st.src_off + st.nbytes]
            hook = self.on_pull                  # (begin(stream), end(stream)) around the copy itself,
            if hook is not None:                 # after the wait for the source to be ready
                hook[0](cs)
            t0 = measure.event(cs)
            _ext.peer_copy(recv[st.dst_off:st.dst_off + st.nbytes], src, cs)
            measure.xfer("p2p", t0, measure.event(cs), st.nbytes)
            if hook is not None:
                hook[1](cs)
            if lock:
                self._put(cs, PROG, c, MAX_ROUNDS, k + 1)
            ev = torch.cuda.Event()
            ev.record(cs)
            events.setdefault(st.src, []).append(ev)

        ctrl = self.ctrl
        for cs in css:
            ctrl.wait_stream(cs)
        all_done = torch.cuda.Event()
        all_done.record(ctrl)
        self._put(ctrl, DONE, c)
        if torch.cuda.is_current_stream_capturing():
            cur.wait_stream(ctrl)                # every forked stream must rejoin the capture
        res = Result(plan, me, recv, events, all_done)
        res.mark = lambda n, c=c: self._put(torch.cuda.current_stream(), READY, c, SEG, int(n))
        return res


    def relay_run(self, plan, chunk=4 << 20):
        """Broadcast plan as a pipelined ring relay: every rank pushes to its
        successor its own shard, then each chunk it has itself received, as
        soon as that chunk has landed. Shards arrive in the order rank-1,
        rank-2, ... like a rotation.

        Sent directly, a shard leaves its owner G-1 times, so the largest
        shard's link carries (G-1) * max(shard); relayed, every link carries
        total - one shard. Equal shards: nothing to gain (same bytes per link,
        more signalling). Unequal shards (DP ranks with different token
        counts): the transfer no longer scales with the largest shard.

        Pushes, not pulls: a copy that *reads* a peer's receive slot through a
        mapping opened in this device's context stages through host memory
        (measured ~1.7 GB/s); writes through it are direct."""
        c, s, me, G = self.call, self.slot, self.rank, self.world
        send, recv = self.send[s], self.recv[s]
        cur = torch.cuda.current_stream()
        cs, ctrl, arr = self.copy_streams[0], self.ctrl, self.copy_streams[1]
        own = self.copy_streams[2]
        own.wait_stream(cur)                             # my shard is packed
        # Forwarding other ranks' chunks must not wait for my own shard (my
        # attention may still be running): it only needs this slot's previous
        # contents to be consumed.
        if self._consumed_ev is not None and self._consumed_upto >= c - self.slots:
            cs.wait_event(self._consumed_ev)
        else:
            cs.wait_stream(cur)
        prev, nxt = (me - 1) % G, (me + 1) % G
        relay = LANDED + G

        def chunks(src):
            n = int(plan.matrix[src, (src + 1) % G])
            return [(o, min(chunk, n - o)) for o in range(0, n, chunk)]

        if c - self.slots >= 1:                          # nxt done with this slot's last use
            self._get(cs, nxt, CONSUMED, c - self.slots)
            self._get(own, nxt, CONSUMED, c - self.slots)
        to = self.peer_recv[nxt][s]
        for h in range(G - 1):                           # my shard, then prev's, prev-1's
            src = (me - h) % G
            st = own if h == 0 else cs
            if h == 0:
                frm = send.data_ptr() + int(plan.send_off[me, nxt])
            else:
                frm = recv.data_ptr() + int(plan.recv_off[src, me])
            dst = to + int(plan.recv_off[src, nxt])
            for k, (o, m) in enumerate(chunks(src)):
                if h > 0:                                # that chunk has landed here
                    self._get(st, prev, relay + src, c, MAX_ROUNDS, k + 1)
                t0 = measure.event(st)
                _ext.copy_raw(dst + o, frm + o, m, st)
                measure.xfer("p2p", t0, measure.event(st), m)
                self._put(st, relay + src, c, MAX_ROUNDS, k + 1)
        events = {}
        arr.wait_stream(cur)
        n = int(plan.matrix[me, me])
        if n:                                            # my own shard: a local copy
            so, do = int(plan.send_off[me, me]), int(plan.recv_off[me, me])
            with torch.cuda.stream(arr):
                recv[do:do + n].copy_(send[so:so + n])
            ev = torch.cuda.Event()
            ev.record(arr)
            events[me] = [ev]
        for h in range(1, G):                            # what lands here, in arrival order
            src = (me - h) % G
            nch = len(chunks(src))
            if nch:
                self._get(arr, prev, relay + src, c, MAX_ROUNDS, nch)
            ev = torch.cuda.Event()
            ev.record(arr)
            events[src] = [ev]
        ctrl.wait_stream(cs)
        ctrl.wait_stream(own)
        ctrl.wait_stream(arr)
        all_done = torch.cuda.Event()
        all_done.record(ctrl)
        self._put(ctrl, DONE, c)
        if torch.cuda.is_current_stream_capturing():
            cur.wait_stream(ctrl)
        return Result(plan, me, recv, events, all_done)


    def ring_reduce(self, plan, part_bytes):
        """Reduce-scatter as a ring of partial sums, for producers that finish
        one destination at a time (a combine after per-source experts). Call
        after ``prepare(plan)``, ``plan`` being the ring plan: rank r sends
        ``sum(part_bytes) - part_bytes[r]`` bytes to r+1 and nothing else.

        The partial sum for destination d travels d+1 -> d+2 -> ... -> d; each
        rank adds its own contribution and pushes it on. Sent directly, the
        rank with the largest shard receives G-1 blocks of its own size;
        ring-reduced, every link again carries total - one shard. A rank's
        position in the chain for destination ``me - p`` is p, which is also
        the order in which it computes that source."""
        return _RingReduce(self, plan, part_bytes)


class _RingReduce:
    """Part p (1 .. G-1) on a rank is its partial sum for destination me - p.
    Send-slot layout: parts in order of p; the receive slot mirrors the
    predecessor's send slot, so its part q is destination me - 1 - q:
    q = p - 1 is what this rank adds to for its part p, q = G - 1 is its own
    final result.

    Parts move in chunks of ``chunk`` bytes: a rank adds and forwards chunk k
    as soon as the predecessor's chunk k has landed, so the G-1 hops of a
    destination's partial sum run as a pipeline (latency ~ one block plus a
    few chunks) instead of one after another (G-1 blocks)."""

    def __init__(self, be, plan, part_bytes, chunk=4 << 20):
        self.be, self.plan = be, plan
        self.c, self.s = be.call, be.slot
        G, me = be.world, be.rank
        self.G, self.me = G, me
        self.nxt, self.prev = (me + 1) % G, (me - 1) % G
        self.cs = be.copy_streams[0]
        self.nb = [int(b) for b in part_bytes]
        self.chunk = chunk
        self.relay = LANDED + G
        self.first = True

    def _off(self, rank, q):                              # offset of part q in rank's send slot
        return sum(self.nb[(rank - j) % self.G] for j in range(1, q))

    def chunks(self, p):
        """Byte ranges (lo, hi) of part p's chunks; one empty chunk if the
        destination has no tokens, so that every part has a first chunk."""
        n = self.nb[(self.me - p) % self.G]
        return [(o, min(o + self.chunk, n)) for o in range(0, n, self.chunk)] or [(0, 0)]

    def out(self, p):
        """Where to write this rank's partial sum for destination me - p."""
        o, n = self._off(self.me, p), self.nb[(self.me - p) % self.G]
        return self.be.send[self.s][o:o + n]

    def incoming(self, p):
        """The predecessor's partial sum for destination me - p (p >= 2), or
        for this rank itself (p = G); chunk k is valid after
        ``wait_incoming(p, k)``."""
        q = p - 1
        o, n = self._off(self.prev, q), self.nb[(self.me - p) % self.G]
        return self.be.recv[self.s][o:o + n]

    def wait_incoming(self, p, k=None, stream=None):
        """Make ``stream`` (default: current) wait until chunk k of the
        predecessor's part has landed (default: the last chunk)."""
        be = self.be
        dest = (self.me - p) % self.G
        if k is None:
            k = len(self.chunks(p)) - 1
        st = stream or torch.cuda.current_stream()
        t0 = measure.event(st) if stream is None else None   # not a side stream's wait (add-forward)
        be._get(st, self.prev, self.relay + dest, self.c, MAX_ROUNDS, k + 1)
        measure.wait("p2p", t0, measure.event(st))

    def push(self, p, k):
        """Chunk k of part p is written (on the current stream): send it on."""
        be, c, s = self.be, self.c, self.s
        cs = self.cs
        cs.wait_stream(torch.cuda.current_stream())
        if self.first and c - be.slots >= 1:              # successor done with the slot's last use
            be._get(cs, self.nxt, CONSUMED, c - be.slots)
        self.first = False
        dest = (self.me - p) % self.G
        lo, hi = self.chunks(p)[k]
        o = self._off(self.me, p)
        if hi > lo:
            t0 = measure.event(cs)
            _ext.copy_raw(be.peer_recv[self.nxt][s] + o + lo, be.send[s].data_ptr() + o + lo,
                          hi - lo, cs)
            measure.xfer("p2p", t0, measure.event(cs), hi - lo)
        be._put(cs, self.relay + dest, c, MAX_ROUNDS, k + 1)

    def finish(self):
        """After the final ``incoming(G)`` has been consumed on the current
        stream: mark the call done."""
        be = self.be
        be.ctrl.wait_stream(self.cs)
        be.ctrl.wait_stream(torch.cuda.current_stream())
        be._put(be.ctrl, DONE, self.c)


class _PushCall:
    def __init__(self, be, plan):
        self.be, self.plan = be, plan
        self.c, self.s = be.call, be.slot
        self.cs = be.copy_streams[0]
        self.pushed = set()

    def push(self, dst):
        be, c, s, me = self.be, self.c, self.s, self.be.rank
        cur = torch.cuda.current_stream()
        cs = self.cs
        cs.wait_stream(cur)                              # the segment is computed
        n = int(self.plan.matrix[me, dst])
        if dst != me:
            if c - be.slots >= 1:                        # dst done reading this slot's last use
                be._get(cs, dst, CONSUMED, c - be.slots)
            if n:
                so, do = int(self.plan.send_off[me, dst]), int(self.plan.recv_off[me, dst])
                t0 = measure.event(cs)
                _ext.copy_raw(be.peer_recv[dst][s] + do, be.send[s].data_ptr() + so, n, cs)
                measure.xfer("p2p", t0, measure.event(cs), n)
            be._put(cs, LANDED + dst, c)
        elif n:
            so, do = int(self.plan.send_off[me, me]), int(self.plan.recv_off[me, me])
            with torch.cuda.stream(cs):
                be.recv[s][do:do + n].copy_(be.send[s][so:so + n])
        self.pushed.add(dst)

    def finish(self):
        """Push whatever is left, wait for every source's push to land, and
        return the Result."""
        be, c, s, me = self.be, self.c, self.s, self.be.rank
        for d in range(be.world):
            if d not in self.pushed:
                self.push(d)
        cur = torch.cuda.current_stream()
        t0 = measure.event(cur)
        cur.wait_stream(self.cs)                         # local copy, and our pushes issued
        for src in range(be.world):
            if src != me:
                be._get(cur, src, LANDED + me, c)
        measure.wait("p2p", t0, measure.event(cur))      # the compute stream's stall on the combine
        be._put(be.ctrl, DONE, c)                        # keep DONE monotonic for prepare()
        ev = torch.cuda.Event()
        ev.record(cur)
        return Result(self.plan, me, be.recv[s], {src: [ev] for src in range(be.world)}, ev)
