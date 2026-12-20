"""Ulysses attention at diffusion shapes, without the model: where the source-pipelined
path spends its time.

  torchrun --nproc_per_node 4 bench_usp_src.py --seq 18432 --heads 32 --dim 128

Per rank, CUDA-event timed, median of --iters:
  full      one attention call over the whole sequence for the local heads (no exchange)
  blocks    W*W block calls + LSE merges in torch ops (no exchange)
  blocks_f  same, each merge one pass (merge_state kernel)
  wire      exchange in + exchange out, no attention
  stock     exchange in, wait for every source, one attention call, exchange out
  src       blocks computed as sources arrive, torch-op merges (coordflow_ulysses._plain_src)
  src_f     same, one-pass merges
  src_p     one call per arriving source over every arrived block (paged K/V, the
            sources' segments as pages), one-pass merges: W calls, W(W-1)/2 merges
"""
import argparse
import os
import statistics

import numpy as np
import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
from sglang.kernels.ops.attention.merge_state import merge_state_triton
from coordflow import Communicator
from coordflow.plan import Plan

ap = argparse.ArgumentParser()
ap.add_argument("--seq", type=int, default=18432)
ap.add_argument("--heads", type=int, default=32)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--only", default="")
a = ap.parse_args()

dist.init_process_group("nccl")
r, W = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", r)))
dt = torch.bfloat16
B, S, H, D = a.batch, a.seq, a.heads, a.dim
S_loc, Hl = S // W, H // W
torch.manual_seed(r)
q, k, v = (torch.randn(B, S_loc, H, D, dtype=dt, device="cuda") for _ in range(3))
c = Communicator(backend="ce", scheduler="rotation", slots=6)
nq = B * S_loc * Hl * D
plans = {}


def plan(nbytes):
    if nbytes not in plans:
        plans[nbytes] = Plan(np.full((W, W), nbytes, dtype=np.int64))
    return plans[nbytes]


def fa(qa, kb, vb):
    o, lse = flash_attn_varlen_func(qa, kb, vb, None, None, max_seqlen_q=qa.shape[1],
                                    max_seqlen_k=kb.shape[1], softmax_scale=D ** -0.5,
                                    return_softmax_lse=True, ver=3)[:2]
    return o, lse                                    # [B, s, h, d], [B, h, s]


def merge_torch(acc, i, o, lse):
    l = lse.transpose(1, 2).unsqueeze(-1).to(torch.float32)
    o = o.to(torch.float32)
    if i not in acc:
        acc[i] = (o, l)
    else:
        oa, la = acc[i]
        nl = torch.logaddexp(la, l)
        acc[i] = (oa * torch.exp(la - nl) + o * torch.exp(l - nl), nl)


def merge_fused(acc, i, o, lse):
    n = o.shape[0] * o.shape[1]
    o = o.reshape(n, o.shape[2], o.shape[3])
    l = lse.transpose(1, 2).reshape(n, lse.shape[1]).contiguous()  # [tokens, heads]; B=1 reshape is a strided view
    if i not in acc:
        acc[i] = (o, l)
        return
    oa, la = acc[i]
    if oa.dtype != torch.float32:                      # first merge: into an fp32 accumulator
        out = torch.empty(oa.shape, dtype=torch.float32, device=oa.device)
        outl = torch.empty_like(la)
        merge_state_triton(oa, la, o, l, output=out, output_lse=outl)
        acc[i] = (out, outl)
    else:
        merge_state_triton(oa, la, o, l, output=oa, output_lse=la)


def blocks(merge):
    qs = [x.view(B, S_loc, W, Hl, D)[:, :, 0].contiguous() for x in (q, k, v)]
    acc = {}
    for i in range(W):
        for j in range(W):
            merge(acc, i, *fa(qs[0], qs[1], qs[2]))
    return acc


def exchange_in():
    p = plan(3 * nq * 2)
    buf = c.prepare(p).view(dt).view(W, 3 * nq)
    for j in range(W):
        for t, x in enumerate((q, k, v)):
            buf[j, t * nq:(t + 1) * nq].view(B, S_loc, Hl, D).copy_(x[:, :, j * Hl:(j + 1) * Hl])
    return c.run(p)


def exchange_out(get):
    p2 = plan(nq * 2)
    ob = c.prepare(p2).view(dt).view(W, nq)
    for i in range(W):
        ob[i].view(B, S_loc, Hl, D).copy_(get(i))
    res2 = c.run(p2)
    res2.wait()
    out = torch.empty(B, S_loc, H, D, dtype=dt, device="cuda")
    for j in range(W):
        out[:, :, j * Hl:(j + 1) * Hl].copy_(res2.segment(j).view(dt)[:nq].view(B, S_loc, Hl, D))
    c.backend.consume()
    return out


def seg(res, s):
    x = res.segment(s).view(dt)
    return tuple(x[t * nq:(t + 1) * nq].view(B, S_loc, Hl, D) for t in range(3))


def wire():
    res = exchange_in()
    res.wait()
    return exchange_out(lambda i: seg(res, i)[0])


def stock():
    res = exchange_in()
    res.wait()
    qf, kf, vf = (torch.cat([seg(res, s)[t] for s in range(W)], 1) for t in range(3))
    o, _ = fa(qf, kf, vf)
    return exchange_out(lambda i: o[:, i * S_loc:(i + 1) * S_loc])


def src(merge):
    res = exchange_in()
    order = [r] + [s for s in res.sources() if s != r]
    order += [s for s in range(W) if s not in order]
    blk, acc = {}, {}
    for s in order:
        res.wait(s)
        blk[s] = seg(res, s)
        for i in list(blk):
            merge(acc, i, *fa(blk[i][0], blk[s][1], blk[s][2]))
            if i != s:
                merge(acc, s, *fa(blk[s][0], blk[i][1], blk[i][2]))
    return exchange_out(lambda i: acc[i][0].view(B, S_loc, Hl, D))


whole = [x.view(B, S_loc, W, Hl, D)[:, :, 0].repeat(1, W, 1, 1) for x in (q, k, v)]
Pq = S_loc * Hl * D                                    # one batch row of one source's q (elements)
unit = 3 * Pq                                          # segment layout for src_p: [b][q|k|v]
pt_cache = {}


def exchange_in_rows():
    p = plan(3 * nq * 2)
    buf = c.prepare(p).view(dt).view(W, B, 3, S_loc, Hl, D)
    for j in range(W):
        for t, x in enumerate((q, k, v)):
            buf[j, :, t].copy_(x[:, :, j * Hl:(j + 1) * Hl])
    return c.run(p)


def tables(order):
    """Per arrival position: page table, k lengths and q lengths for the W*B rows."""
    key = tuple(order)
    if key not in pt_cache:
        out = []
        for n, s in enumerate(order):
            A = order[:n + 1]
            pt = torch.zeros(W * B, W, dtype=torch.int32)
            sk = torch.zeros(W * B, dtype=torch.int32)
            sq = torch.zeros(W * B, dtype=torch.int32)
            for i in A:
                for b in range(B):
                    pages = [B * j + b for j in A] if i == s else [B * s + b]
                    pt[B * i + b, :len(pages)] = torch.tensor(pages, dtype=torch.int32)
                    sk[B * i + b] = len(pages) * S_loc
                    sq[B * i + b] = S_loc
            out.append(tuple(x.cuda() for x in (pt, sk, sq)) + (len(A),))
        pt_cache[key] = out
    return pt_cache[key]


def src_p():
    res = exchange_in_rows()
    order = [r] + [s for s in res.sources() if s != r]
    order += [s for s in range(W) if s not in order]
    base = res.segment(0).view(dt)
    st = (res.segment(1).view(dt).data_ptr() - base.data_ptr()) // 2 if W > 1 else 0
    assert W == 1 or st == B * unit, (st, B * unit)
    o0 = base.storage_offset()
    view = lambda t: torch.as_strided(base, (W * B, S_loc, Hl, D), (unit, Hl * D, D, 1), o0 + t * Pq)
    Q, K, Vv = view(0), view(1), view(2)
    acc = {}
    for n, (s, (pt, sk, sq, na)) in enumerate(zip(order, tables(order))):
        res.wait(s)
        o, lse = flash_attn_varlen_func(Q, K, Vv, None, None, max_seqlen_q=S_loc,
                                        max_seqlen_k=na * S_loc, seqused_q=sq, seqused_k=sk,
                                        page_table=pt, softmax_scale=D ** -0.5,
                                        return_softmax_lse=True, ver=3)[:2]
        for i in order[:n + 1]:
            rows = slice(B * i, B * i + B)
            merge_fused(acc, i, o[rows], lse[rows])
    return exchange_out(lambda i: acc[i][0].view(B, S_loc, Hl, D))


V = dict(full=lambda: fa(*whole),
         blocks=lambda: blocks(merge_torch), blocks_f=lambda: blocks(merge_fused),
         wire=wire, stock=stock, src=lambda: src(merge_torch), src_f=lambda: src(merge_fused), src_p=src_p)
ref = None
for name, f in V.items():
    if a.only and name not in a.only.split(","):
        continue
    dist.barrier()
    for _ in range(3):
        out = f()
    torch.cuda.synchronize()
    dist.barrier()
    ts = []
    for _ in range(a.iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = f()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    err = ""
    if name == "stock":
        ref = out
    elif name.startswith("src") and ref is not None:
        err = f"  max|diff| vs stock {(out.float() - ref.float()).abs().max().item():.2e}"
    t = torch.tensor([statistics.median(ts)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    if r == 0:
        print(f"{name:9s} {t.item():8.3f} ms (slowest rank's median){err}", flush=True)
dist.barrier()
dist.destroy_process_group()
