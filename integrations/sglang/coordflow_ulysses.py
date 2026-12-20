"""COORDFLOW_ULYSSES=1: Ulysses sequence parallelism in SGLang's diffusion runtime on CoordFlow's
all-to-all: copy-engine transport, PCIe round schedule, producer/consumer pipelining.

Stock: q, k and v go through NCCL all-to-alls on the compute stream (SMs drive the PCIe
copies), attention runs on all local heads, the output goes back the same way; every exchange
is exposed.

COORDFLOW_ULYSSES_MODE=src (default): one exchange in, on the copy engine with a rotation
  schedule. Attention is computed block by block as sources arrive -- q from source a against
  k/v from source b -- and merged per q block with the softmax LSE (one-pass merge_state
  kernel, fp32 accumulator); one exchange out. Calls whose per-source payload is below
  COORDFLOW_ULYSSES_MIN_BYTES (LTX audio, ~0.1 MB) stay on the stock path: their per-block
  launches and merges cost more than the exchange saves.
COORDFLOW_ULYSSES_MODE=groups: the local heads are split into COORDFLOW_ULYSSES_GROUPS groups, each
  group's q/k/v one exchange, all issued up front; attention runs group by group as groups
  land, each group's output sent back under the next group's attention.
Joint attention with a replicated text prefix (FLUX) always uses the head-group pipeline.
COORDFLOW_ULYSSES_SCHED=concurrent (ablation; default rotation): every pull of an exchange in
flight at once on its own copy stream, no round schedule.

With COORDFLOW_DIT=ours (coordflow_dit) each exchange is a link user of the weight-copy schedule:
its copies wait for the weight batch in flight, and their timing feeds the gap learning.
"""
import os

import numpy as np
import torch

from coordflow import measure

ON = os.environ.get("COORDFLOW_ULYSSES") == "1"
G = int(os.environ.get("COORDFLOW_ULYSSES_GROUPS", "2"))
SRC = os.environ.get("COORDFLOW_ULYSSES_MODE", "src") == "src"
SCHED = os.environ.get("COORDFLOW_ULYSSES_SCHED", "rotation")
_st = dict(calls=0, fallback=0)
_comm = [None]
_plans = {}


def _group():
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
    return get_sp_group().ulysses_group


def _c():
    if _comm[0] is None:
        from coordflow import Communicator
        _comm[0] = Communicator(group=_group(), backend="ce", scheduler=SCHED,
                                streams=0 if SCHED == "concurrent" else 1, slots=2 * G + 2)
        print(f"[coordflow-ulysses] copy-engine all-to-all, {SCHED} schedule, "
              f"{'source-pipelined' if SRC else f'{G} head groups'}", flush=True)
    return _comm[0]


def _plan(nbytes, world):
    p = _plans.get(nbytes)
    if p is None:
        from coordflow.plan import Plan
        p = Plan(np.full((world, world), nbytes, dtype=np.int64))
        _plans[nbytes] = p
    return p


# Calls whose per-source payload is below this (LTX audio: ~0.1 MB vs 28 MB for video) stay
# on the stock path: the per-block launches and merges cost more than the exchange saves.
MIN_BYTES = int(os.environ.get("COORDFLOW_ULYSSES_MIN_BYTES", str(1 << 20)))


@measure.timed("exchange")
def _run(c, p):
    """One exchange. Under coordflow_dit's link schedule its pulls wait for the weight batch in
    flight, and the copy-stream interval of its pulls (first starts -> last ends) is what the
    gap learning measures."""
    import coordflow_dit
    pc = coordflow_dit.pacer if coordflow_dit.ON else None
    if pc is None:
        return c.run(p)
    if not pc.LINK:                                  # ChunkFlow: an exchange like any collective
        pc.before_collective()
        res = c.run(p)
        pc.after_collective()
        return res
    pc.exchange_begin(c.backend.copy_streams[0])
    ev = [None, torch.cuda.Event(enable_timing=True)]

    def begin(s_):
        if ev[0] is None:
            ev[0] = torch.cuda.Event(enable_timing=True)
            ev[0].record(s_)

    def end(s_):
        ev[1].record(s_)
    c.backend.on_pull = (begin, end)
    try:
        res = c.run(p)
    finally:
        c.backend.on_pull = None
    if ev[0] is not None:                            # no remote pull (W == 1): nothing to learn
        pc.exchange_end(ev[0], ev[1])
    return res


def install(module):
    """sglang.multimodal_gen.runtime.layers.attention.layer"""
    if not ON:
        return
    cls = module.USPAttention
    orig = cls._forward_with_replicated_prefix
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ulysses_parallel_rank, get_ulysses_parallel_world_size)

    def _forward_with_replicated_prefix(self, q, k, v, ctx_attn_metadata, num_rep):
        W = get_ulysses_parallel_world_size()
        r = get_ulysses_parallel_rank()
        B, S, H, D = q.shape
        Hkv = k.shape[2]
        S_loc = S - num_rep
        if (W <= 1 or torch.cuda.is_current_stream_capturing() or H % W or Hkv % W
                or (H // W) % G or (Hkv // W) % G):
            _st["fallback"] += 1
            return orig(self, q, k, v, ctx_attn_metadata, num_rep)
        Hl, Hkl = H // W, Hkv // W
        hg, hkg = Hl // G, Hkl // G
        dt, esz = q.dtype, q.element_size()
        qs, ks, vs = q[:, num_rep:], k[:, num_rep:], v[:, num_rep:]
        c = _c()
        nq, nk = B * S_loc * hg * D, B * S_loc * hkg * D

        ins = []
        for g in range(G):                                   # producer: every group's q/k/v out now
            p = _plan((nq + 2 * nk) * esz, W)
            buf = c.prepare(p).view(dt).view(W, nq + 2 * nk)
            for j in range(W):
                h0, k0 = j * Hl + g * hg, j * Hkl + g * hkg
                buf[j, :nq].view(B, S_loc, hg, D).copy_(qs[:, :, h0:h0 + hg])
                buf[j, nq:nq + nk].view(B, S_loc, hkg, D).copy_(ks[:, :, k0:k0 + hkg])
                buf[j, nq + nk:].view(B, S_loc, hkg, D).copy_(vs[:, :, k0:k0 + hkg])
            ins.append(_run(c, p))

        no = B * S_loc * hg * D
        rep_out, outs = [], []
        for g in range(G):                                   # consumer: group by group
            res = ins[g]
            res.wait()
            seg = [res.segment(j).view(dt) for j in range(W)]
            qg = torch.cat([s[:nq].view(B, S_loc, hg, D) for s in seg], dim=1)
            kg = torch.cat([s[nq:nq + nk].view(B, S_loc, hkg, D) for s in seg], dim=1)
            vg = torch.cat([s[nq + nk:].view(B, S_loc, hkg, D) for s in seg], dim=1)
            h0, k0 = r * Hl + g * hg, r * Hkl + g * hkg
            qq = torch.cat([q[:, :num_rep, h0:h0 + hg], qg], dim=1)
            kk = torch.cat([k[:, :num_rep, k0:k0 + hkg], kg], dim=1)
            vv = torch.cat([v[:, :num_rep, k0:k0 + hkg], vg], dim=1)
            o = self.attn_impl.forward(qq, kk, vv, ctx_attn_metadata)
            rep_out.append(o[:, :num_rep])
            osh = o[:, num_rep:]
            p = _plan(no * esz, W)
            ob = c.prepare(p).view(dt).view(W, no)
            for j in range(W):
                ob[j].view(B, S_loc, hg, D).copy_(osh[:, j * S_loc:(j + 1) * S_loc])
            outs.append(_run(c, p))

        out = torch.empty(B, S_loc, H, D, dtype=dt, device=q.device)
        for g, res in enumerate(outs):
            res.wait()
            for j in range(W):
                h0 = j * Hl + g * hg
                out[:, :, h0:h0 + hg].copy_(res.segment(j).view(dt)[:no].view(B, S_loc, hg, D))
        c.backend.consume()

        out_rep = torch.cat(rep_out, dim=2).contiguous()     # [B, num_rep, Hl, D]
        gathered = [torch.empty_like(out_rep) for _ in range(W)]
        torch.distributed.all_gather(gathered, out_rep, group=_group())
        _st["calls"] += 1
        if _st["calls"] in (1, 100) or _st["calls"] % 5000 == 0:
            print(f"[coordflow-ulysses] {_st}", flush=True)
        return torch.cat([torch.cat(gathered, dim=2), out], dim=1)

    cls._forward_with_replicated_prefix = _forward_with_replicated_prefix

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ring_parallel_world_size, get_sequence_parallel_world_size)
    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
    fwd = cls.forward
    _why = set()

    def forward(self, q, k, v, attn_mask=None, num_replicated_prefix=0, num_replicated_suffix=0,
                num_replicated_kv_prefix=0, skip_sequence_parallel_override=False,
                attn_mask_meta=None, qkv_pre_all_to_all=False, seq_lens=None):
        kw = dict(attn_mask=attn_mask, num_replicated_prefix=num_replicated_prefix,
                  num_replicated_suffix=num_replicated_suffix,
                  num_replicated_kv_prefix=num_replicated_kv_prefix,
                  skip_sequence_parallel_override=skip_sequence_parallel_override,
                  attn_mask_meta=attn_mask_meta, qkv_pre_all_to_all=qkv_pre_all_to_all,
                  seq_lens=seq_lens)
        W = get_ulysses_parallel_world_size()
        reason = None
        if W <= 1 or get_sequence_parallel_world_size() != W:
            reason = "no ulysses / ring"
        elif self.skip_sequence_parallel or skip_sequence_parallel_override:
            reason = "skip_sp"
        elif attn_mask is not None or (attn_mask_meta is not None and any(
                attn_mask_meta.get(x) is not None for x in ("pad_start", "gap_start"))
                if isinstance(attn_mask_meta, dict) else attn_mask_meta is not None):
            reason = "mask/pad"
        elif num_replicated_prefix or num_replicated_suffix or num_replicated_kv_prefix:
            reason = "replicated" if not num_replicated_prefix else None
            if reason is None:
                return fwd(self, q, k, v, **kw)          # -> our _forward_with_replicated_prefix
        elif qkv_pre_all_to_all or seq_lens is not None:
            reason = "pre_a2a/varlen"
        elif q.shape[1] != k.shape[1] or k.shape[1] != v.shape[1]:
            reason = "q/kv lengths differ (cross-attention)"
        elif getattr(self, "sp_attention_mode", None) == "kv_gather":
            reason = "kv_gather"
        elif (q.numel() + k.numel() + v.numel()) * q.element_size() // W < MIN_BYTES:
            reason = "small (per-source payload below COORDFLOW_ULYSSES_MIN_BYTES)"
        if reason is not None:
            key = (reason, tuple(q.shape), tuple(k.shape))
            if key not in _why:
                _why.add(key)
                print(f"[coordflow-ulysses] stock path for a call: {reason} q{tuple(q.shape)} k{tuple(k.shape)}", flush=True)
            _st["fallback"] += 1
            return fwd(self, q, k, v, **kw)
        meta = get_forward_context().attn_metadata
        return _plain(self, q, k, v, meta, W, get_ulysses_parallel_rank())

    def _plain_src(self, q, k, v, meta, W, r):
        """One exchange in; attention computed block by block as sources arrive (q from
        source a against k/v from source b), merged per q block with the LSE; one
        exchange out."""
        from sglang.kernels.ops.attention.merge_state import merge_state_triton
        B, S_loc, H, D = q.shape
        Hkv = k.shape[2]
        Hl, Hkl = H // W, Hkv // W
        dt, esz = q.dtype, q.element_size()
        if (B, S_loc, H, Hkv, D) not in _why:
            _why.add((B, S_loc, H, Hkv, D))
            print(f"[coordflow-ulysses] src-pipelined shape B={B} S_loc={S_loc} H={H} Hkv={Hkv} D={D}", flush=True)
        c = _c()
        import coordflow_dit
        if coordflow_dit.ON and coordflow_dit.pacer.LINK:
            coordflow_dit.pacer.layer_start()
        nq, nk = B * S_loc * Hl * D, B * S_loc * Hkl * D
        p = _plan((nq + 2 * nk) * esz, W)
        buf = c.prepare(p).view(dt).view(W, nq + 2 * nk)
        for j in range(W):
            buf[j, :nq].view(B, S_loc, Hl, D).copy_(q[:, :, j * Hl:(j + 1) * Hl])
            buf[j, nq:nq + nk].view(B, S_loc, Hkl, D).copy_(k[:, :, j * Hkl:(j + 1) * Hkl])
            buf[j, nq + nk:].view(B, S_loc, Hkl, D).copy_(v[:, :, j * Hkl:(j + 1) * Hkl])
        res = _run(c, p)
        order = [r] + [s_ for s_ in res.sources() if s_ != r]
        order += [s_ for s_ in range(W) if s_ not in order]
        blk = {}
        acc = {}

        def attend(a, b):
            qa, _, _ = blk[a]
            _, kb, vb = blk[b]
            o, lse = self.attn_impl.forward(qa, kb, vb, None, return_softmax_lse=True)[:2]
            n = o.shape[0] * o.shape[1]
            o = o.reshape(n, o.shape[2], o.shape[3])                       # [tokens, heads, dim]
            l = lse.transpose(1, 2).reshape(n, lse.shape[1]).contiguous()  # [tokens, heads]; at B=1 reshape is a strided view
            if a not in acc:
                acc[a] = (o, l)
                return
            oa, la = acc[a]
            if oa.dtype != torch.float32:            # first merge: into an fp32 accumulator
                out, outl = torch.empty(oa.shape, dtype=torch.float32, device=oa.device), torch.empty_like(la)
                merge_state_triton(oa, la, o, l, output=out, output_lse=outl)
                acc[a] = (out, outl)
            else:                                    # one pass, in place
                merge_state_triton(oa, la, o, l, output=oa, output_lse=la)

        for s_ in order:
            res.wait(s_)
            seg = res.segment(s_).view(dt)
            blk[s_] = (seg[:nq].view(B, S_loc, Hl, D), seg[nq:nq + nk].view(B, S_loc, Hkl, D),
                       seg[nq + nk:].view(B, S_loc, Hkl, D))
            for a in list(blk):
                attend(a, s_)                        # earlier q blocks against the new k/v
                if a != s_:
                    attend(s_, a)                    # the new q block against earlier k/v
        no = B * S_loc * Hl * D
        p2 = _plan(no * esz, W)
        ob = c.prepare(p2).view(dt).view(W, no)
        for a in range(W):
            ob[a].view(B, S_loc, Hl, D).copy_(acc[a][0].view(B, S_loc, Hl, D))   # q rows of source a go back to a
        res2 = _run(c, p2)
        res2.wait()
        out = torch.empty(B, S_loc, H, D, dtype=dt, device=q.device)
        for j in range(W):
            out[:, :, j * Hl:(j + 1) * Hl].copy_(res2.segment(j).view(dt)[:no].view(B, S_loc, Hl, D))
        c.backend.consume()
        _st["calls"] += 1
        if _st["calls"] in (1, 100) or _st["calls"] % 5000 == 0:
            print(f"[coordflow-ulysses] src-pipelined {_st}", flush=True)
        return out

    def _plain(self, q, k, v, meta, W, r):
        B, S_loc, H, D = q.shape
        if SRC and not torch.cuda.is_current_stream_capturing() \
                and q.shape[2] % W == 0 and k.shape[2] % W == 0:
            return _plain_src(self, q, k, v, meta, W, r)
        Hkv = k.shape[2]
        if H % W or Hkv % W or (H // W) % G or (Hkv // W) % G or torch.cuda.is_current_stream_capturing():
            _st["fallback"] += 1
            return fwd(self, q, k, v)
        Hl, Hkl = H // W, Hkv // W
        hg, hkg = Hl // G, Hkl // G
        dt, esz = q.dtype, q.element_size()
        c = _c()
        import coordflow_dit
        if coordflow_dit.ON and coordflow_dit.pacer.LINK:
            coordflow_dit.pacer.layer_start()
        nq, nk = B * S_loc * hg * D, B * S_loc * hkg * D
        ins = []
        for g in range(G):
            p = _plan((nq + 2 * nk) * esz, W)
            buf = c.prepare(p).view(dt).view(W, nq + 2 * nk)
            for j in range(W):
                h0, k0 = j * Hl + g * hg, j * Hkl + g * hkg
                buf[j, :nq].view(B, S_loc, hg, D).copy_(q[:, :, h0:h0 + hg])
                buf[j, nq:nq + nk].view(B, S_loc, hkg, D).copy_(k[:, :, k0:k0 + hkg])
                buf[j, nq + nk:].view(B, S_loc, hkg, D).copy_(v[:, :, k0:k0 + hkg])
            ins.append(_run(c, p))
        no = B * S_loc * hg * D
        outs = []
        for g in range(G):
            res = ins[g]
            res.wait()
            seg = [res.segment(j).view(dt) for j in range(W)]
            qg = torch.cat([s_[:nq].view(B, S_loc, hg, D) for s_ in seg], dim=1)
            kg = torch.cat([s_[nq:nq + nk].view(B, S_loc, hkg, D) for s_ in seg], dim=1)
            vg = torch.cat([s_[nq + nk:].view(B, S_loc, hkg, D) for s_ in seg], dim=1)
            o = self.attn_impl.forward(qg, kg, vg, meta)
            p = _plan(no * esz, W)
            ob = c.prepare(p).view(dt).view(W, no)
            for j in range(W):
                ob[j].view(B, S_loc, hg, D).copy_(o[:, j * S_loc:(j + 1) * S_loc])
            outs.append(_run(c, p))
        out = torch.empty(B, S_loc, H, D, dtype=dt, device=q.device)
        for g, res in enumerate(outs):
            res.wait()
            for j in range(W):
                h0 = j * Hl + g * hg
                out[:, :, h0:h0 + hg].copy_(res.segment(j).view(dt)[:no].view(B, S_loc, hg, D))
        c.backend.consume()
        _st["calls"] += 1
        if _st["calls"] in (1, 100) or _st["calls"] % 5000 == 0:
            print(f"[coordflow-ulysses] plain {_st}", flush=True)
        return out

    cls.forward = forward
