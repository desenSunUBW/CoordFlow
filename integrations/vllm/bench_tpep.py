"""The TP+EP MoE combine at prefill shapes, without the model: vLLM's path (fused experts over
all tokens + NCCL all-reduce) against CoordFlow's pushed combine (coordflow_vllm.tpep_exchange), and
the pieces in between. Qwen3-30B-A3B: 128 experts, top-8, hidden 2048, intermediate 768, 32
local experts per GPU.

  torchrun --nproc_per_node 4 integrations/vllm/bench_tpep.py --tokens 8192

Arms (median of --iters, slowest rank):
  experts      fused experts over all tokens, no communication
  experts4     the same work as G calls on token chunks (the cost of splitting)
  nccl         experts + NCCL all-reduce (vLLM)
  allreduce    the NCCL all-reduce alone
  exchange     tpep_exchange with a free partial (communication only)
  ours         tpep_exchange with the fused experts per chunk
"""
import argparse
import os
import statistics
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=8192)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()

dist.init_process_group("nccl")
r, G = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", r)))
from coordflow import Communicator  # noqa: E402
from coordflow_vllm import tpep_exchange  # noqa: E402
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts  # noqa: E402

E, K, H, I = 128, 8, 2048, 768
epr = E // G
T = a.tokens
dev = "cuda"
torch.manual_seed(0)
x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
w1 = torch.randn(epr, 2 * I, H, device=dev, dtype=torch.bfloat16) / H ** 0.5
w2 = torch.randn(epr, H, I, device=dev, dtype=torch.bfloat16) / I ** 0.5
ids = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).to(torch.int32)
w = torch.softmax(torch.randn(T, K, device=dev), -1)
emap = torch.full((E,), -1, dtype=torch.int32, device=dev)
emap[r * epr:(r + 1) * epr] = torch.arange(epr, dtype=torch.int32, device=dev)
comm = Communicator(backend="ce", scheduler="rotation")


def experts(lo, hi):
    return fused_experts(x[lo:hi], w1, w2, w[lo:hi], ids[lo:hi], global_num_experts=E, expert_map=emap)


rows = [T // G + (1 if d < T % G else 0) for d in range(G)]
off = [sum(rows[:d]) for d in range(G + 1)]
zero = torch.zeros(T, H, device=dev, dtype=torch.bfloat16)


def arm_experts():
    return experts(0, T)


def arm_experts4():
    return [experts(off[d], off[d + 1]) for d in range(G)]


def arm_nccl():
    y = experts(0, T)
    dist.all_reduce(y)
    return y


def arm_allreduce():
    y = zero.clone()
    dist.all_reduce(y)
    return y


def arm_exchange():
    return tpep_exchange(comm, x, lambda lo, hi: zero[lo:hi])


def arm_ours():
    return tpep_exchange(comm, x, experts)


for name, f in [("experts", arm_experts), ("experts4", arm_experts4), ("nccl", arm_nccl),
                ("allreduce", arm_allreduce), ("exchange", arm_exchange), ("ours", arm_ours)]:
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    dist.barrier()
    ts = []
    for _ in range(a.iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = f()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    t = torch.tensor([statistics.median(ts)], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    if name == "nccl":
        ref = out
    if name == "ours":
        err = (out.float() - ref.float()).abs().max().item()
    if r == 0:
        print(f"{name:10s} {t.item():7.2f} ms" + (f"   max|ours - nccl| {err:.2e}" if name == "ours" else ""),
              flush=True)
dist.barrier()
os._exit(0)
