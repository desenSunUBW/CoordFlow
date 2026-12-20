"""The TP+EP pushed combine (coordflow_vllm.tpep_exchange) against the sum it replaces.

Every rank holds the same tokens x; rank r's "expert partial" is x * (r + 1), so the reduced
output must equal the sum of the G partials on every rank, bit for bit. Token counts that do
not split evenly and many calls in a row (receive-slot reuse) included.

  torchrun --nproc_per_node 4 integrations/vllm/test_tpep_exchange.py
"""
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coordflow import Communicator  # noqa: E402
from coordflow_vllm import tpep_exchange  # noqa: E402

dist.init_process_group("nccl")
r, G = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", r)))
comm = Communicator(backend="ce", scheduler="rotation")
H = 2048
ok = True
for it, T in enumerate([256, 257, 8192, 1003, 4096, 255, 256] * 3):
    g = torch.Generator(device="cuda").manual_seed(1000 + it)
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, generator=g)
    out = tpep_exchange(comm, x, lambda a, b: (x[a:b].float() * (r + 1)).to(x.dtype))
    # the same bf16 partials summed in fp32 (exact for four of them), rounded once
    want = sum((x.float() * (k + 1)).to(x.dtype).float() for k in range(G)).to(x.dtype)
    err = (out.float() - want.float()).abs().max().item()
    if err != 0:
        ok = False
        if r == 0:
            print(f"call {it} T={T}: max |out - want| {err:.3e}", flush=True)
flag = torch.tensor([1 if ok else 0], device="cuda")
dist.all_reduce(flag, op=dist.ReduceOp.MIN)
if r == 0:
    print("tpep_exchange", "PASS" if flag.item() else "FAIL", flush=True)
dist.barrier()
dist.destroy_process_group()
