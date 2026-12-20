"""Director's expert migration (arXiv 2607.08782), re-implemented from its paper inside vLLM's
EPLB -- not the authors' code, which is not public. Director predicts routing, re-plans the
placement and migrates experts while serving, on RTX 4090 nodes over PCIe 4.0, with NCCL. Its
migration as described there:

* migrations run only in computation phases, while the network is idle: never concurrently with
  the all-to-all, and each window's migration completes before the next all-to-all begins;
* the window lengths come from offline-profiled latency functions of the batch, and how much
  fits a window from a profiled transfer cost;
* NCCL is the transport.

Here, under vLLM's EPLB (its trigger, its placement and its per-layer map commit, as in the
other arms -- COORDFLOW_EPLB_XFER=online COORDFLOW_EPLB_ONLINE_MODE=director COORDFLOW_EXPERT_PACE=1):

* the latency model: the gap after every eager collective, by position in the forward and by
  the bit length of the step's largest DP batch, measured over the serving steps before the
  first rearrangement, merged over the ranks (the smallest: a move must fit both ends'
  windows), then frozen;
* the transfer cost: a point-to-point NCCL transfer, timed at startup (idle GPUs) with every
  rank sending to its neighbour at once (one transfer per link: ~20 GB/s with NCCL_P2P_LEVEL=SYS
  on 4x RTX 6000 Ada; all pairs at once fall to ~2.7 GB/s, which Director's cost model does
  not see);
* after each collective, the moves (one expert slot, every weight tensor of it, in vLLM's plan
  order) that fit COORDFLOW_DIRECTOR_FILL x window x bandwidth on both the sender's and the
  receiver's link go out as one batched NCCL send/recv on a communicator of their own; the next
  collective waits for them. Every rank computes the same windows and the same moves, so the
  sends and receives match;
* a layer commits at the first step boundary after its last move went out (no deadline:
  Director migrates only in windows). A rearrangement that arrives before the previous one is
  done sends what is left at once.
"""
import collections
import os

import numpy as np
import torch
import torch.distributed as dist

from coordflow import measure
from coordflow.frontends.migrate import plan_layer

FILL = float(os.environ.get("COORDFLOW_DIRECTOR_FILL", "0.9"))
# COORDFLOW_DIRECTOR_TRANSPORT: torch (default, as every Ada run) -- torch.distributed.batch_isend_irecv; pynccl -- each window's moves as one ncclGroupStart/Send/Recv/GroupEnd
# on a stream of its own, through vLLM's PyNcclCommunicator on a communicator of its own (what vLLM's own
# pynccl EPLB communicator does); ce -- CoordFlow's copy-engine
# transport instead of NCCL: each receiver pulls its window's experts from the peers' live weights (CUDA IPC,
# cudaMemcpyAsync on a stream of its own), every rank's pulls of a layer land before any rank commits it (one
# all_reduce, as CoordFlow's own migration), and the budget's bandwidth is the CE pull rate timed at the first
# rearrangement. Director's schedule is unchanged. On 8x A100 every NCCL transport hung the Qwen3 S4 cell
# mid-migration (one rank's batch never completed while its peers' did; ops verified to pair up).
TRANSPORT = os.environ.get("COORDFLOW_DIRECTOR_TRANSPORT", "torch")
# COORDFLOW_DIRECTOR_STEP_WAIT=1 (default 0): at every step boundary the compute stream waits for the migrations in
# flight. vLLM's DP padding sync at the start of the next step is a torch NCCL all_reduce on the DP group that no
# collective hook sees; without this wait it can run while a migration batch is still on the wire (two NCCL
# communicators at once). Director's rule: no collective under a migration. On 8x A100 it made the NCCL-transport
# Qwen3 hang rarer, not gone.
STEP_WAIT = os.environ.get("COORDFLOW_DIRECTOR_STEP_WAIT", "0") == "1"
# COORDFLOW_DIRECTOR_CAP_MB: at most this many MB out of and into each rank per window (and per batch when a new
# rearrangement flushes what is left); 0 = no cap. Qwen3's widest windows otherwise carry 1.2-1.4 GB per rank
# as 130-280 point-to-point ops in one NCCL group
CAP = float(os.environ.get("COORDFLOW_DIRECTOR_CAP_MB", "0")) * 2**20
# COORDFLOW_DIRECTOR_DEBUG=dir: every rank appends (step, forward, position, bucket, budget, ops) per window
# to dir/director_<pid>.txt, flushed every 2 s from a thread (a hung rank's host still flushes): diff the
# ranks to find the first window where they disagree (unmatched sends/receives hang NCCL)
_DBG = os.environ.get("COORDFLOW_DIRECTOR_DEBUG")
_dbg = []
if _DBG:
    import faulthandler
    import signal
    import threading
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # kill -USR1 <pid>: every thread's stack
    import time as _time

    def _flush():
        os.makedirs(_DBG, exist_ok=True)
        with open(os.path.join(_DBG, f"director_{os.getpid()}.txt"), "a") as f:
            while True:
                _time.sleep(2)
                while _dbg:
                    f.write(_dbg.pop(0) + "\n")
                f.flush()
    threading.Thread(target=_flush, daemon=True).start()
NB = 16                                   # batch buckets: bit length of the largest DP batch
_stats = collections.Counter()


class _EvWork:
    """A pynccl batch's completion, as the torch Work the pacer waits on (the current stream waits)."""

    def __init__(self, stream):
        self.e = torch.cuda.Event()
        self.e.record(stream)

    def wait(self):
        torch.cuda.current_stream().wait_event(self.e)


def _ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record(torch.cuda.current_stream())
    return e


def _forward_context():
    from vllm.forward_context import get_forward_context
    return get_forward_context()


class DirectorPacer:
    """Takes coordflow_expertpace.pacer's place: the same hooks around every eager collective."""

    def __init__(self):
        self.ctx, self.k, self.b = None, 0, 0
        self.prof = {}                    # (position, bucket) -> gap ms (EMA), until frozen
        self.marks = collections.deque()
        self.last = None
        self.table = None                 # [positions, NB] ms, merged over ranks
        self.bw = None                    # bytes/s per rank, all pairs at once
        self.group = None
        self.works = []
        self.waits = collections.deque()
        self.mig = None

    def _forward(self):
        try:
            ctx = _forward_context()
        except Exception:
            return
        if ctx is self.ctx:
            return
        self.ctx, self.k = ctx, 0
        self.nfwd = getattr(self, "nfwd", 0) + 1
        md = getattr(ctx, "dp_metadata", None)
        t = int(md.num_tokens_across_dp_cpu.max()) if md is not None else 0
        self.b = min(NB - 1, t.bit_length())

    def forward_reset(self):
        pass                              # forwards are told apart by their forward context

    def flush_all(self, wait):
        self._wait()                      # a CUDA-graph forward: its collectives cannot wait

    def _wait(self):
        while self.waits and self.waits[0][1].query():
            a, b = self.waits.popleft()
            _stats["gpu_wait_us"] += int(a.elapsed_time(b) * 1e3)
            _stats["gpu_waits"] += 1
        if not self.works:
            return
        a = _ev()
        for w in self.works:
            w.wait()                      # the current stream waits; the host does not
        b = _ev()
        self.waits.append((a, b))         # how long it waited, on the GPU
        measure.wait("mig", a, b)
        self.works = []

    @measure.timed("sched")
    def before_collective(self):
        self._forward()
        if self.table is None:            # profiling: the window that just ended
            s = _ev()
            if self.last is not None:
                self.marks.append((*self.last, s))
                self.last = None
            while self.marks and self.marks[0][1].query() and self.marks[0][2].query():
                key, a, b = self.marks.popleft()
                g = a.elapsed_time(b)
                if 0 <= g < 1000:
                    self.prof[key] = g if key not in self.prof else 0.8 * self.prof[key] + 0.2 * g
        self._wait()                      # the exchange never runs under a migration

    @measure.timed("sched")
    def after_collective(self):
        key = (self.k, self.b)
        self.k += 1
        if self.table is None:
            self.last = (key, _ev())
        elif self.mig is not None:
            self.mig.window(self.table[min(key[0], self.table.shape[0] - 1), key[1]], key)

    def calibrate(self, group):
        """The transfer cost, timed once while the GPUs are idle (vLLM's profile rearrangement at
        startup; Director profiles it offline) -- timed under serving traffic it reads 3 GB/s
        instead of 17-18. Creates the migration communicator."""
        if self.bw is not None:
            return
        dev = torch.device("cuda", torch.cuda.current_device())
        ranks = dist.get_process_group_ranks(group)
        if len(ranks) != dist.get_world_size():
            raise RuntimeError("Director re-implementation: the EP group must span every rank")
        self.group = dist.new_group(ranks, backend="nccl")
        self.pyn = self.mstream = None
        if TRANSPORT == "ce":
            self.mstream = torch.cuda.Stream()
        if TRANSPORT == "pynccl":
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
            self.pyn = PyNcclCommunicator(dist.new_group(ranks, backend="gloo"), device=dev)
            self.mstream = torch.cuda.Stream()
        G, me = len(ranks), dist.get_rank(group)
        n = 64 << 20
        buf = torch.empty(2 * n, dtype=torch.uint8, device=dev)

        def exchange(peers, m):
            ops = []
            for i, q in enumerate(peers):                 # one slot per peer, m bytes each
                ops.append(dist.P2POp(dist.isend, buf[i * m:(i + 1) * m], group=self.group, group_peer=q))
                ops.append(dist.P2POp(dist.irecv, buf[n + i * m:n + (i + 1) * m], group=self.group,
                                      group_peer=(2 * me - q) % G if len(peers) == 1 else q))
            if self.pyn is not None:
                self.pyn.batch_isend_irecv(ops, stream=torch.cuda.current_stream())
                return
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        exchange([q for q in range(G) if q != me], 1 << 20)   # the group's first call: every rank, every peer
        exchange([(me + 1) % G], n)                          # warm-up
        torch.cuda.synchronize()
        evs = [_ev()]
        for _ in range(5):
            exchange([(me + 1) % G], n)                      # to the neighbour, from the other neighbour
            evs.append(_ev())
        evs[-1].synchronize()
        # the steady link speed, as an offline profile reports it: the fastest of the five
        ms = torch.tensor([min(a.elapsed_time(b) for a, b in zip(evs, evs[1:]))], device=dev)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX, group=group)
        self.bw = n / (ms.item() * 1e-3)

    def freeze(self, group):
        """At the first rearrangement (every rank): merge the window profile, time the link."""
        dev = torch.device("cuda", torch.cuda.current_device())
        K = torch.tensor([1 + max((k for k, _ in self.prof), default=0)], device=dev)
        dist.all_reduce(K, op=dist.ReduceOp.MAX, group=group)
        t = np.full((int(K.item()), NB), np.inf)
        for (k, b), g in self.prof.items():
            t[k, b] = g
        tt = torch.from_numpy(t).to(dev)
        dist.all_reduce(tt, op=dist.ReduceOp.MIN, group=group)
        t = tt.cpu().numpy()
        for k in range(t.shape[0]):       # never profiled: the next smaller batch's window
            for b in range(NB):
                if np.isinf(t[k, b]):
                    t[k, b] = t[k, b - 1] if b else 0.0
        self.table = t
        self.calibrate(group)
        me = dist.get_rank(group)
        if me == 0:
            v = t[t > 0]
            print(f"[director] window profile: {len(self.prof)} (position, batch) cells, "
                  f"{int(K.item())} positions, window ms p10/p50/p90 "
                  f"{np.percentile(v, 10):.2f}/{np.percentile(v, 50):.2f}/{np.percentile(v, 90):.2f}; "
                  f"NCCL point-to-point {self.bw / 1e9:.1f} GB/s (timed at startup)", flush=True)


class _Layer:
    def __init__(self, l, k, moves, changed):
        self.l, self.k, self.moves, self.changed = l, k, moves, changed


class DirectorMigration:
    """coordflow.frontends.OnlineMigration's interface (advance / done / finish)."""

    def __init__(self, old, new, weights, staging, commit, group, pacer):
        if pacer.table is None:
            pacer.freeze(group)
        self.old, self.new, self.weights, self.staging = old, new, weights, staging
        self.commit, self.pacer, self.mg = commit, pacer, pacer.group
        self.G, self.me = dist.get_world_size(group), dist.get_rank(group)
        self.todo = [l for l in range(len(weights)) if not np.array_equal(old[l], new[l])]
        self.skipped = [l for l in range(len(weights)) if l not in set(self.todo)]
        self.active = []
        self.free = list(range(len(staging)))
        self.slot = sum(t[0].numel() * t.element_size() for t in weights[0])
        self.received = self.steps = 0
        self.group = group
        self.peer = None
        if TRANSPORT == "ce":
            import coordflow_eplb
            from vllm.distributed import get_ep_group
            self.peer = coordflow_eplb._peer_weights(weights, group, get_ep_group().cpu_group)
            self.flag = torch.ones(1, device=weights[0][0].device)
            if not getattr(pacer, "ce_timed", False):
                self._time_ce()
        self.stats0 = dict(_stats)
        pacer.mig = self

    def _time_ce(self):
        """Director's transfer cost on the CE transport: every rank pulls one layer from its
        neighbour at once (one transfer per link), idle GPUs, the fastest of five, the slowest rank."""
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        src = (self.me + 1) % self.G
        pairs = [(d.view(-1).view(torch.uint8), p.data.view(-1).view(torch.uint8))
                 for d, p in zip(self.staging[0], self.peer[src][0])]
        n = sum(d.numel() for d, _ in pairs)
        ms = self.pacer.mstream
        best = float("inf")
        for _ in range(6):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(ms)
            with torch.cuda.stream(ms):
                for d, p in pairs:
                    d.copy_(p, non_blocking=True)
            b.record(ms)
            b.synchronize()
            best = min(best, a.elapsed_time(b))
        t = torch.tensor([best], device=self.flag.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        self.pacer.bw = n / (t.item() * 1e-3)
        self.pacer.ce_timed = True
        if self.me == 0:
            print(f"[director] transport ce: copy-engine pull {self.pacer.bw / 1e9:.1f} GB/s per link "
                  f"(timed at the first rearrangement, idle GPUs)", flush=True)

    def done(self):
        return not self.todo and not self.active and not self.skipped

    def _layer(self, l, k):
        """Layer l into staging set k: local moves now (on the compute stream, after the set's
        last commit), and every rank's transfers in vLLM's plan order."""
        layer = self.weights[l]
        per = layer[0].shape[0]
        live = [t.data.view(per, -1).view(torch.uint8) for t in layer]
        stage = [t.view(per, -1).view(torch.uint8) for t in self.staging[k]]
        xfer, local = plan_layer(self.old[l], self.new[l], self.G, per)
        changed = []
        for r, s, d in local:
            if r == self.me:
                for a, b in zip(stage, live):
                    a[len(changed)].copy_(b[s], non_blocking=True)
                changed.append(d)
        moves = []
        for src, dst, ss, ds in xfer:
            send = [t[ss] for t in live] if src == self.me and self.peer is None else None
            recv = None
            if dst == self.me and self.peer is not None:     # ce: (staging row, the peer's slot) per tensor
                recv = [(t[len(changed)], self.peer[src][l][i].data.view(per, -1).view(torch.uint8)[ss])
                        for i, t in enumerate(stage)]
                changed.append(ds)
                self.received += 1
            elif dst == self.me:
                recv = [t[len(changed)] for t in stage]
                changed.append(ds)
                self.received += 1
            moves.append((src, dst, send, recv))
        return _Layer(l, k, moves, changed)

    def window(self, ms, key=None):
        """The moves that fit this window on both ends' links, as one batched send/recv
        (ms None: every move left)."""
        if not self.active:
            return
        B = float("inf") if ms is None else FILL * ms * 1e-3 * self.pacer.bw
        if CAP:
            B = min(B, max(CAP, self.slot))
        if B < self.slot:
            _stats["small_windows"] += 1
            if _DBG:
                _dbg.append(f"s{self.steps} f{getattr(self.pacer, 'nfwd', 0)} k{key} small")
            return
        out, inn, ops, pulls = [0] * self.G, [0] * self.G, [], []
        for job in self.active:
            keep = []
            for m in job.moves:
                src, dst, send, recv = m
                if out[src] + self.slot <= B and inn[dst] + self.slot <= B:
                    out[src] += self.slot
                    inn[dst] += self.slot
                    if send is not None:
                        ops += [dist.P2POp(dist.isend, t, group=self.mg, group_peer=dst) for t in send]
                    if recv is not None and self.peer is not None:
                        pulls += recv
                    elif recv is not None:
                        ops += [dist.P2POp(dist.irecv, t, group=self.mg, group_peer=src) for t in recv]
                else:
                    keep.append(m)
            job.moves = keep
        _stats["windows"] += 1
        _stats["moves"] += sum(out) // self.slot
        if _DBG:
            _dbg.append(f"s{self.steps} f{getattr(self.pacer, 'nfwd', 0)} k{key} B{B:.0f} "
                        f"out{out} in{inn} ops{len(ops)} jobs{[(j.l, len(j.moves)) for j in self.active]} "
                        f"me{self.me} p2p{[('s' if o.op is dist.isend else 'r', o.group_peer, o.tensor.numel()) for o in ops]}")
        if pulls:
            ms = self.pacer.mstream
            ms.wait_stream(torch.cuda.current_stream())        # after the collective that opened the window
            m0 = measure.event(ms)
            with torch.cuda.stream(ms):
                for d, p in pulls:
                    d.copy_(p, non_blocking=True)
            if m0 is not None:
                measure.xfer("mig", m0, measure.event(ms), sum(d.numel() for d, _ in pulls))
            self.pacer.works.append(_EvWork(ms))
            _stats["bytes"] += sum(d.numel() for d, _ in pulls)
        if ops:
            if measure.ON:
                if not hasattr(self, "_ms"):
                    self._ms = torch.cuda.Stream()
                ms = self._ms
                ms.wait_stream(torch.cuda.current_stream())
                m0 = measure.event(ms)
                with torch.cuda.stream(ms):
                    works = dist.batch_isend_irecv(ops)
                    for w in works:
                        w.wait()
                got = sum(op.tensor.numel() * op.tensor.element_size() for op in ops if op.op is dist.irecv)
                measure.xfer("mig", m0, measure.event(ms), got)
                self.pacer.works += works
            elif self.pacer.pyn is not None:
                ms = self.pacer.mstream
                ms.wait_stream(torch.cuda.current_stream())    # as torch's NCCL stream: after the collective
                self.pacer.pyn.batch_isend_irecv(ops, stream=ms)
                self.pacer.works.append(_EvWork(ms))
            else:
                self.pacer.works += dist.batch_isend_irecv(ops)
            _stats["bytes"] += sum(op.tensor.numel() for op in ops)

    @measure.timed("mig")
    def advance(self):
        """Once per model step, on the thread that issues the forward pass."""
        ready = [j for j in self.active if not j.moves]
        if ready:
            self.pacer._wait()                         # their sends left, their receives landed
            if self.peer is not None:
                dist.all_reduce(self.flag, group=self.group)   # ce: every rank's pulls have landed
            for j in ready:
                if j.changed:
                    per = self.weights[j.l][0].shape[0]
                    dev = self.weights[j.l][0].device
                    ix = torch.tensor(j.changed, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)
                    for t, s_ in zip(self.weights[j.l], self.staging[j.k]):
                        t.data.view(per, -1).index_copy_(0, ix, s_.view(per, -1)[:len(j.changed)])
                self.commit(j.l)
                self.free.append(j.k)
            self.active = [j for j in self.active if j.moves]
        for l in self.skipped:                         # unchanged layers: map only
            self.commit(l)
        self.skipped = []
        while self.free and self.todo:
            self.active.append(self._layer(self.todo.pop(0), self.free.pop(0)))
        self.steps += 1
        if STEP_WAIT:
            self.pacer._wait()                         # nothing on the wire into the next step's DP sync
        if _DBG:
            _dbg.append(f"adv s{self.steps} f{getattr(self.pacer, 'nfwd', 0)} active{[j.l for j in self.active]} "
                        f"todo{len(self.todo)}")
        if self.done():
            self.pacer.mig = None
            if self.me == 0:
                d = {k: v - self.stats0.get(k, 0) for k, v in _stats.items()}
                print(f"[director] rearrangement moved in {d.get('windows', 0)} windows "
                      f"({d.get('small_windows', 0)} too small for one expert), "
                      f"{d.get('bytes', 0) / 1e9:.2f} GB sent+received here; the compute stream "
                      f"waited {d.get('gpu_wait_us', 0) / 1e3:.1f} ms for migrations "
                      f"({d.get('gpu_waits', 0)} waits)", flush=True)
        return self.done()

    def finish(self):
        """A new rearrangement arrived first: what is left goes now."""
        while not self.done():
            self.window(None)
            self.advance()
