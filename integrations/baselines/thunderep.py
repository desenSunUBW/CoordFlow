"""ThunderEP, re-implemented from its paper (arXiv:2609.40093) -- not the
authors' code, which is not public.

Design as described there (prefill path):

* dense all-gather + reduce-scatter formulation (every token to every GPU);
* single-step all-gather through *host memory*: each GPU uploads its shard
  once into a shared pinned buffer (D2H) and downloads the other G-1 shards
  (H2D) -- the paper targets GPUs without P2P, where every transfer stages
  through the host anyway (sec. 4.2);
* bulk movement on DMA engines, uploads and downloads on separate streams,
  chunked so the two directions of the PCIe link pipeline (sec. 4.3);
* completion flags in host memory, separate from the data, per chunk;
  each receiver waits per sender, not for all of them (sec. 4.4);
* compute starts on each sender's tokens as soon as they arrive, and in the
  combine each destination's block is released as soon as it is written
  (sec. 4.4-4.5);
* reduce-scatter with GPU reduction: each GPU uploads the G-1 blocks destined
  to others; each destination downloads its blocks and sums (sec. 4.2);
* host buffers double-buffered; reuse waits for readers' credits.

Flags are our host-page counters awaited with cuStreamWaitValue (the paper
polls them with a few GPU threads); everything else follows the text.

COORDFLOW_EXCHANGE_LAYOUT=dedup (not in the paper; to compare methods at the same bytes as the
deduplicating exchanges, e.g. Mixtral): the all-gather becomes per-destination shards -- each
GPU uploads, per peer, only the tokens with an expert there (local ids, -1 elsewhere), and
each peer downloads only its shard; combine blocks carry only those rows. The same host
staging, chunk flags, credits and per-sender compute; the shard sizes come from one count
all-gather per call (coordflow RankDeps, as the other dedup exchanges).
"""
import contextlib
import ctypes
import os
from multiprocessing import shared_memory

import numpy as np
import torch
import torch.distributed as dist

from coordflow import _ext, measure
from coordflow.frontends import run_global_experts, run_local_experts
from coordflow.signal import HostSignals, _ck, _driver

UP, DONE_D, DONE_C, CUP = 0, 1, 2, 3          # flag indices; CUP + d per destination
CH = 1 << 12                                  # chunk ids per call in the UP counter
DEDUP = os.environ.get("COORDFLOW_EXCHANGE_LAYOUT") == "dedup"


class _SharedPinned:
    """One pinned, shared host buffer that every rank maps and registers."""

    def __init__(self, nbytes, group=None):
        me = dist.get_rank(group)
        name = [f"coordflow_te_{os.getpid()}_{nbytes}"]
        dist.broadcast_object_list(name, src=dist.get_global_rank(group, 0) if group else 0,
                                   group=group)
        if me == 0:
            self.shm = shared_memory.SharedMemory(create=True, size=nbytes, name=name[0])
        dist.barrier(group=group)
        if me != 0:
            self.shm = shared_memory.SharedMemory(name=name[0])
            try:
                from multiprocessing import resource_tracker
                resource_tracker.unregister(self.shm._name, "shared_memory")
            except Exception:
                pass
        dist.barrier(group=group)
        if me == 0:
            self.shm.unlink()
        self._c = ctypes.c_char.from_buffer(self.shm.buf)
        self.ptr = ctypes.addressof(self._c)
        # First touch from rank 0 before anyone registers: the tmpfs pages land on rank 0's NUMA node,
        # which is this group's GPUs' node when the workers are pinned to it (COORDFLOW_NUMA_AFFINITY).
        # Left to whichever process faults a page first, a two-socket box put the buffer on the other
        # socket for one of two servers: D2H 7.6-12.9 GB/s there against 20-23 local.
        if me == 0:
            ctypes.memset(self.ptr, 0, nbytes)
        dist.barrier(group=group)
        cu = _driver()
        _ck(cu.cuMemHostRegister_v2(ctypes.c_void_p(self.ptr), nbytes, 0x01 | 0x02),
            "cuMemHostRegister")


class ThunderEPMoE:
    """One MoE layer. Layers share one ``ThunderEPState`` (buffers, streams,
    flags, call counter) -- calls are sequential, as in a real deployment,
    and per-layer host buffers would exceed pinned-memory limits."""

    def __init__(self, cfg, expert_fn, tokens_per_rank, state=None):
        self.st = state or ThunderEPState(cfg, tokens_per_rank)
        self.fn = expert_fn

    def __call__(self, x, topk_idx, topk_w, sizes=None):
        return self.st.run(x, topk_idx, topk_w, self.fn, sizes)


class ThunderEPState:
    def __init__(self, cfg, tokens_per_rank, chunk_bytes=4 << 20, group=None):
        """tokens_per_rank: the most tokens any rank brings to one call
        (buffers are sized for it); calls may bring fewer via ``sizes``."""
        self.G, self.me = dist.get_world_size(group), dist.get_rank(group)
        self.group = group
        G, T, H, k = self.G, tokens_per_rank, cfg.hidden, cfg.topk
        self.T, self.H, self.k, self.epr = T, H, k, cfg.experts // G
        self.row, self.item = H * 2, H * 2 + 8 * k
        self.chunk = chunk_bytes
        dev = torch.device("cuda", torch.cuda.current_device())
        self.dbytes = T * self.item                     # one dispatch shard
        self.cbytes = T * self.row                      # one combine block
        # [slot][sender] shards; dedup: [slot][sender][dest]
        self.hd = _SharedPinned(2 * G * (G if DEDUP else 1) * self.dbytes, group)
        self.hc = _SharedPinned(2 * G * G * self.cbytes, group)  # [slot][sender][dest] blocks
        self.sig = HostSignals(group, CUP + 2 * G)               # dedup: dispatch flags UPD + d
        self.send = torch.empty((G if DEDUP else 1) * self.dbytes, dtype=torch.uint8, device=dev)
        self.recv = torch.empty(G, self.dbytes, dtype=torch.uint8, device=dev)
        self.cbuf = torch.empty(G, T, H, dtype=torch.bfloat16, device=dev)
        self.crecv = torch.empty(G, T, H, dtype=torch.bfloat16, device=dev)
        self.up, self.down = torch.cuda.Stream(), torch.cuda.Stream()
        self.c = 0
        self.timer = None              # optional region timer: timer(kind) -> context manager

    def _t(self, kind):
        return self.timer(kind) if self.timer is not None else contextlib.nullcontext()

    def _wait_down(self, cur):
        """The compute stream waits for the downloads (timed as a PCIe wait under COORDFLOW_MEASURE)."""
        ev = torch.cuda.Event()
        ev.record(self.down)
        measure.wait_event(cur, ev, "p2p")

    def _hd(self, slot, src, dst=0):
        return self.hd.ptr + ((slot * self.G + src) * (self.G if DEDUP else 1) + dst) * self.dbytes

    def _hc(self, slot, src, dst):
        return self.hc.ptr + ((slot * self.G + src) * self.G + dst) * self.cbytes

    def run(self, x, topk_idx, topk_w, fn, sizes=None):
        """sizes: every rank's token count (default: all ``tokens_per_rank``)."""
        if DEDUP:
            return self._run_dedup(x, topk_idx, topk_w, fn)
        G, me, H, k, row, item = self.G, self.me, self.H, self.k, self.row, self.item
        Ts = [self.T] * G if sizes is None else [int(t) for t in sizes]
        T = Ts[me]
        if x.shape[0] != T or max(Ts) > self.T:
            raise ValueError(f"sizes {Ts} vs {x.shape[0]} local tokens, capacity {self.T}")
        sig, up, down = self.sig, self.up, self.down
        cur = torch.cuda.current_stream()
        self.c += 1
        c, s = self.c, self.c % 2
        cur.wait_stream(up)                              # send/cbuf no longer being uploaded
        sv = self.send[:T * item].view(T, item)
        sv[:, :row].view(torch.bfloat16).copy_(x)
        sv[:, row:row + 4 * k].view(torch.int32).copy_(topk_idx)
        sv[:, row + 4 * k:].view(torch.float32).copy_(topk_w)

        # all-gather, upload: one shard, chunked, a flag per chunk
        up.wait_stream(cur)
        if c > 2:
            for r in range(G):
                if r != me:
                    sig.wait(up, r, DONE_D, c - 2)       # readers done with this host slot
        def chunks(src):
            n = Ts[src] * item
            return [(o, min(self.chunk, n - o)) for o in range(0, n, self.chunk)]
        for i, (o, m) in enumerate(chunks(me)):
            _ext.copy_raw(self._hd(s, me) + o, self.send.data_ptr() + o, m, up)
            sig.write(up, UP, c * CH + i + 1)
        # all-gather, download: per sender, per chunk, as soon as it is up
        down.wait_stream(cur)                            # receive buffers free
        arrived = {}
        order = [(me + p) % G for p in range(1, G)]
        for src in order:
            for i, (o, m) in enumerate(chunks(src)):
                sig.wait(down, src, UP, c * CH + i + 1)
                _ext.copy_raw(self.recv[src].data_ptr() + o, self._hd(s, src) + o, m, down)
            ev = torch.cuda.Event()
            ev.record(down)
            arrived[src] = ev
        sig.write(down, DONE_D, c)

        # experts per sender as it arrives; each block released when written
        epr = self.epr
        own = None
        first_upload = True
        for src in [me] + order:
            if src == me:
                buf = sv
            else:
                measure.wait_event(cur, arrived[src], "p2p")
                buf = self.recv[src][:Ts[src] * item].view(Ts[src], item)
            acc = run_global_experts(buf[:, :row].view(torch.bfloat16), buf[:, row:row + 4 * k].view(torch.int32),
                                     buf[:, row + 4 * k:].view(torch.float32), None, fn, me, epr)
            if src == me:
                own = acc
                continue
            self.cbuf[src][:Ts[src]].copy_(acc)
            up.wait_stream(cur)
            if first_upload and c > 2:
                for r in range(G):
                    if r != me:
                        sig.wait(up, r, DONE_C, c - 2)
            first_upload = False
            _ext.copy_raw(self._hc(s, me, src), self.cbuf[src].data_ptr(), Ts[src] * row, up)
            sig.write(up, CUP + src, c)
        # reduce-scatter, GPU reduction: download my blocks, then sum
        for src in order:
            sig.wait(down, src, CUP + me, c)
            _ext.copy_raw(self.crecv[src].data_ptr(), self._hc(s, src, me), T * row, down)
        sig.write(down, DONE_C, c)
        self._wait_down(cur)
        out = own
        for src in order:
            out = out + self.crecv[src][:T].float()
        return out.to(x.dtype)

    def _run_dedup(self, x, topk_idx, topk_w, fn):
        """The same pipeline over per-destination shards (COORDFLOW_EXCHANGE_LAYOUT=dedup)."""
        from coordflow.deps import RankDeps
        G, me, H, k, row, item, epr = self.G, self.me, self.H, self.k, self.row, self.item, self.epr
        UPD = CUP + G
        topk_idx = topk_idx.long()
        with self._t("counts"):
            deps = RankDeps.from_topk(topk_idx, epr, self.group)
        tok = deps.counts                                # [src, dst] tokens
        if int(tok.max()) > self.T:
            raise ValueError(f"{int(tok.max())} tokens to one rank, capacity {self.T}")
        sig, up, down = self.sig, self.up, self.down
        cur = torch.cuda.current_stream()
        self.c += 1
        c, s = self.c, self.c % 2
        order = [(me + p) % G for p in range(1, G)]
        cur.wait_stream(up)                              # send/cbuf no longer being uploaded
        dst = topk_idx // epr
        with self._t("pack"):
            for d in order:                              # per-destination shards
                n = int(tok[me, d])
                if n:
                    t = deps.items_for(d)
                    sv = self.send[d * self.dbytes:d * self.dbytes + n * item].view(n, item)
                    torch.index_select(x, 0, t, out=sv[:, :row].view(torch.bfloat16))
                    sv[:, row:row + 4 * k].view(torch.int32).copy_(torch.where(dst[t] == d, topk_idx[t] - d * epr, -1))
                    sv[:, row + 4 * k:].view(torch.float32).copy_(topk_w[t])

        def chunks(n):
            return [(o, min(self.chunk, n - o)) for o in range(0, n, self.chunk)]
        with self._t("issue"):
            # dispatch, upload: one shard per peer, chunked, a flag per (peer, chunk)
            up.wait_stream(cur)
            if c > 2:
                for r in range(G):
                    if r != me:
                        sig.wait(up, r, DONE_D, c - 2)   # readers done with this host slot
            for d in order:
                for i, (o, m) in enumerate(chunks(int(tok[me, d]) * item)):
                    _ext.copy_raw(self._hd(s, me, d) + o, self.send.data_ptr() + d * self.dbytes + o, m, up)
                    sig.write(up, UPD + d, c * CH + i + 1)
            # dispatch, download: my shard from each sender, per chunk, as soon as it is up
            down.wait_stream(cur)                        # receive buffers free
            arrived = {}
            for src in order:
                for i, (o, m) in enumerate(chunks(int(tok[src, me]) * item)):
                    sig.wait(down, src, UPD + me, c * CH + i + 1)
                    _ext.copy_raw(self.recv[src].data_ptr() + o, self._hd(s, src, me) + o, m, down)
                ev = torch.cuda.Event()
                ev.record(down)
                arrived[src] = ev
            sig.write(down, DONE_D, c)

        # experts: my own tokens, then each sender's shard as it arrives; blocks released when written
        own = run_global_experts(x, topk_idx, topk_w.float(), None, fn, me, epr)
        first_upload = True
        for src in order:
            n = int(tok[src, me])
            if not n:
                continue
            with self._t("wait"):
                measure.wait_event(cur, arrived[src], "p2p")
            buf = self.recv[src][:n * item].view(n, item)
            acc = run_local_experts(buf[:, :row].view(torch.bfloat16), buf[:, row:row + 4 * k].view(torch.int32).long(),
                                    buf[:, row + 4 * k:].view(torch.float32), None, fn)
            with self._t("out_copy"):
                self.cbuf[src][:n].copy_(acc)
            up.wait_stream(cur)
            if first_upload and c > 2:
                for r in range(G):
                    if r != me:
                        sig.wait(up, r, DONE_C, c - 2)
            first_upload = False
            _ext.copy_raw(self._hc(s, me, src), self.cbuf[src].data_ptr(), n * row, up)
            sig.write(up, CUP + src, c)
        # combine, GPU reduction: download my rows from each peer, add them at their tokens
        for src in order:
            n = int(tok[me, src])
            if n:
                sig.wait(down, src, CUP + me, c)
                _ext.copy_raw(self.crecv[src].data_ptr(), self._hc(s, src, me), n * row, down)
        sig.write(down, DONE_C, c)
        with self._t("combine_wait"):
            self._wait_down(cur)
        with self._t("unpack"):
            out = own.float()
            for src in order:
                n = int(tok[me, src])
                if n:
                    out.index_add_(0, deps.items_for(src), self.crecv[src][:n].float())
            out = out.to(x.dtype)
        return out
