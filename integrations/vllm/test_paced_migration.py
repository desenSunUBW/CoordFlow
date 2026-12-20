"""coordflow_eplb.PacedMigration: after every layer commits, each physical slot holds the logical
expert the new map assigns it, on every rank. Each slot's weights encode (layer, logical
expert), maps are random with redundant copies. Two rearrangements with the real pacer: the
first paced into the gaps after (fake) collectives -- time-slot rotation, deadline floor --
with a CUDA-graph-like step (no collectives) in between, where everything queued goes at the
boundary and nothing may commit until the next step; the second cut short by finish().

  torchrun --nproc_per_node 4 integrations/vllm/test_paced_migration.py
"""
import os
import sys

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coordflow_eplb  # noqa: E402
import coordflow_expertpace as ep  # noqa: E402

dist.init_process_group("nccl")
r, G = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", r)))
cpu = dist.new_group(backend="gloo")
L, E, per = 6, 16, 6                        # 16 logical experts in 24 slots: 8 redundant copies
rng = np.random.default_rng(0)


def layout():
    m = np.concatenate([rng.permutation(E), rng.integers(0, E, G * per - E)])
    return np.stack([rng.permutation(m) for _ in range(L)])


def value(l, e):
    return float(l * 1000 + e)


lay = [layout(), layout(), layout()]
weights = []
for l in range(L):                          # two tensors per layer, like w13 / w2 (~4 MB a slot)
    a = torch.empty(per, 3, 1 << 18, device="cuda")
    b = torch.empty(per, 1 << 18, 2, device="cuda", dtype=torch.bfloat16)
    for j in range(per):
        a[j] = value(l, lay[0][l, r * per + j])
        b[j] = value(l, lay[0][l, r * per + j]) % 256
    weights.append([a, b])
staging = [[torch.empty_like(t) for t in weights[0]] for _ in range(2)]
x = torch.randn(2048, 2048, device="cuda")
flag = torch.zeros(1, device="cuda")
pacer = ep.Pacer()
pacer.copy_stream = torch.cuda.Stream()


def forward(n=8):
    """n collectives, each followed by a compute window"""
    pacer.forward_reset()
    for _ in range(n):
        pacer.before_collective()
        dist.all_reduce(flag)
        pacer.after_collective()
        for _ in range(4):
            torch.mm(x, x)


def check(m):
    bad = 0
    for l in range(L):
        for j in range(per):
            e = int(m[l, r * per + j])
            bad += int(not torch.all(weights[l][0][j] == value(l, e)))
            bad += int(not torch.all(weights[l][1][j] == torch.tensor(value(l, e) % 256, dtype=torch.bfloat16)))
    return bad


for _ in range(3):                          # the pacer learns the gaps
    forward()
res = []
for i, (o, n_) in enumerate(((lay[0], lay[1]), (lay[1], lay[2]))):
    committed = []
    pm = coordflow_eplb.PacedMigration(o, n_, weights, staging, committed.append, dist.group.WORLD,
                                    cpu, pacer)
    steps = graph_steps = 0
    while not pm.done():
        if i == 1 and steps == 1:
            pm.finish()                     # the next rearrangement arrives early
            break
        if steps == 2 and not graph_steps:  # a step with no eager collective: flush, no commit yet
            graph_steps, before = 1, len(committed)
            pm.advance()
            assert len(committed) == before, "a step without gaps counted towards the lag"
            continue
        forward()
        pm.advance()
        steps += 1
    torch.cuda.synchronize()
    res += [check(n_), int(sorted(committed) == list(range(L))), steps]
t = torch.tensor(res, device="cuda")
dist.all_reduce(t)
if r == 0:
    ok = t[0] == 0 and t[3] == 0 and int(t[1]) == G and int(t[4]) == G
    print(f"paced migration: wrong slot tensors {int(t[0])} (gaps, {int(t[2]) // G} steps) and {int(t[3])} "
          f"(finish); all layers committed on every rank: {int(t[1]) == G}, {int(t[4]) == G}; "
          f"{ep._stats}; {'PASS' if ok else 'FAIL'}", flush=True)
dist.barrier()
dist.destroy_process_group()
