"""Run vLLM's expert-parallel MoE exchange on CoordFlow (or on a re-implemented
baseline), for end-to-end measurements inside a real serving engine.

    COORDFLOW_VLLM_MODE=coordflow PYTHONPATH=integrations/vllm:$PYTHONPATH \\
        NCCL_P2P_LEVEL=SYS vllm serve Qwen/Qwen3-30B-A3B \\
        --data-parallel-size 4 --enable-expert-parallel

vLLM (0.23) runs unquantized DP+EP through ``FusedMoEKernel`` with the naive
prepare/finalize: all-gather (hidden, top-k weights, top-k ids) across the
DP group, fused experts over every gathered token with an ``expert_map``,
reduce-scatter back. ``sitecustomize.py`` (next to this file) patches
``FusedMoEKernelModularImpl.apply`` in every worker so that, for that
prepare/finalize, the whole dispatch -> experts -> combine is replaced by:

  COORDFLOW_VLLM_MODE=vllm       unchanged (the NCCL AG+RS baseline)
  COORDFLOW_VLLM_MODE=coordflow     CoordFlow dense AG+RS on the copy engine: rotation
                              schedule, per-source overlap, pushed combine
  COORDFLOW_VLLM_MODE=thunderep  ThunderEP re-implementation (host-staged DMA)
  COORDFLOW_VLLM_MODE=variopath  VarioPath re-implementation (staged a2a on NCCL send/recv)
  COORDFLOW_VLLM_MODE=floor|floor1|floor-sync  timing-only compute floors (see _floor)
  COORDFLOW_VLLM_MODE=serial     CoordFlow CE transfers, no overlap (see _serial)
  COORDFLOW_VLLM_MODE=split      vLLM's AG/RS, experts split per source (see _split)

COORDFLOW_EXCHANGE_LAYOUT=dense|dedup gives every method the same bytes to move (unset: each its
own -- VarioPath dedup, the others dense): dense sends every token to every rank (AG+RS); dedup
sends a token once to each rank that holds one of its experts (coordflow TokenDispatcher), which
pays when routing is sparse over the ranks (Mixtral at EP4: 1.86 of 4 ranks per token; Qwen3:
3.6). coordflow: the dedup dispatcher on the copy engine (rotation, per-source overlap, pushed
combine); variopath dense: its staged transfers (NCCL, 'auto' scheduler) over the dense
AG+RS, no overlap, the experts in one call; thunderep: see baselines/thunderep.py. vLLM's own
exchange has no dedup path that runs on PCIe (pplx and DeepEP need NVSHMEM), so it stays dense.

The expert computation is vLLM's own Triton ``fused_experts`` on the layer's
weights in every mode. Calls made while a CUDA graph is being captured (the
decode batches vLLM captures) keep vLLM's path, so these modes change eager
-- prefill -- batches only; every rank captures the same sizes, so all
ranks always take the same path.
"""
import contextlib
import os
import sys
import time

import torch

from coordflow import measure

MODE = os.environ.get("COORDFLOW_VLLM_MODE", "vllm")
# COORDFLOW_DISPATCH_OVERLAP=0 (ablation, dense layout): the experts start only once every source's tokens are here;
# the combine is still pushed per source as its experts finish (overlap of the combine only)
DISPATCH_OVERLAP = os.environ.get("COORDFLOW_DISPATCH_OVERLAP", "1") == "1"
_HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT = os.environ.get("COORDFLOW_EXCHANGE_LAYOUT", "")
_LINK = os.environ.get("COORDFLOW_LINK") == "1"
_HYBRID = int(os.environ.get("COORDFLOW_HYBRID", "0"))
sys.path.insert(0, os.path.dirname(_HERE))                      # integrations/ (baselines)

_state = {}
_stats = {"coordflow_calls": 0, "fallback_calls": 0}


class _Cfg:
    """The few model facts the dispatchers need."""

    def __init__(self, experts, hidden, topk, name):
        self.experts, self.hidden, self.topk, self.name = experts, hidden, topk, name


class _Experts:
    """``fused(x, local_ids, w)``: this rank's weighted expert sum per token
    through vLLM's fused_experts (local_ids: -1 = not on this rank)."""

    def __init__(self, w1, w2, expert_map, num_experts, offset, epr, activation):
        self.w1, self.w2, self.map = w1, w2, expert_map
        self.E, self.offset, self.epr, self.act = num_experts, offset, epr, activation
        self.sentinel = (offset + epr) % num_experts if num_experts > epr else 0

    def fused_global(self, x, gids, w):
        """fused() on global expert ids: expert_map already sends every expert not on this rank
        to -1, so the local-id round trip is not needed (the same kernels, bit for bit)."""
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        with _prof.part("experts") if _prof is not None else contextlib.nullcontext():
            return fused_experts(x.contiguous(), self.w1, self.w2, w.float().contiguous(),
                                 gids.to(torch.int32).contiguous(), activation=self.act,
                                 global_num_experts=self.E, expert_map=self.map)

    def fused(self, x, local_ids, w):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        gids = torch.where(local_ids >= 0, local_ids + self.offset,
                           torch.full_like(local_ids, self.sentinel)).to(torch.int32)
        with _prof.part("experts") if _prof is not None else contextlib.nullcontext():
            return fused_experts(x.contiguous(), self.w1, self.w2, w.float().contiguous(), gids,
                                 activation=self.act, global_num_experts=self.E,
                                 expert_map=self.map)


def _setup(H, k, E):
    """One communicator per process, built on the first eligible call (all
    ranks reach it together)."""
    if "comm" in _state:
        return _state
    from vllm.distributed import get_ep_group
    from coordflow import Communicator
    from coordflow.frontends import DenseDispatcher, TokenDispatcher

    ep = get_ep_group()
    group = ep.device_group
    cfg = _Cfg(E, H, k, "vllm")
    _state.update(group=group, G=ep.world_size, me=ep.rank_in_group, cfg=cfg)
    if MODE in ("coordflow", "serial"):
        comm = Communicator(group, backend="ce", scheduler="rotation")
        # COORDFLOW_DENSE_SCHED=relay: ring-relayed dispatch, for unequal per-rank token counts
        _state["disp"] = DenseDispatcher(comm, E,
                                         scheduler=os.environ.get("COORDFLOW_DENSE_SCHED", "rotation"))
        if LAYOUT == "dedup":
            _state["tdisp"] = TokenDispatcher(comm, E)
            if _prof is not None:
                _state["tdisp"].timer = _prof.part
    elif MODE == "variopath":
        from baselines.variopath import BACKEND, VarioPathMoE, make_scheduler
        from coordflow import schedule as _sched
        vs = make_scheduler(ep.world_size)          # 'auto', or the paper's scheduler (COORDFLOW_VP_SCHED=variopath)
        if callable(vs):                            # registered by name: Communicator takes scheduler names
            _sched.SCHEDULERS[vs.__name__] = vs
            vs = vs.__name__
        _state["vp_sched"] = vs
        comm = Communicator(group, backend=BACKEND, scheduler=vs)
        _state["vp"] = VarioPathMoE(cfg, None, comm)
        print(f"[coordflow-vllm] variopath backend={BACKEND} scheduler={vs}", flush=True)
        if _prof is not None:
            _state["vp"].disp.timer = _prof.part
    elif MODE == "thunderep":
        from baselines.thunderep import ThunderEPState
        cap = int(os.environ.get("COORDFLOW_MAX_TOKENS", "8192"))
        _state["te"] = ThunderEPState(cfg, cap, group=group)
        if _prof is not None:
            _state["te"].timer = _prof.part
        comm = None
    elif MODE in ("nccl_overlap", "nccl_serial"):
        comm = None                      # torch.distributed (NCCL) on the EP group
    elif MODE.startswith("floor") or MODE == "split":
        comm = None                      # timing-only modes: no exchange at all
    else:
        raise ValueError(f"unknown COORDFLOW_VLLM_MODE {MODE!r}")
    _state["comm"] = comm
    return _state


def _check_placement(expert_map, E, G, me):
    """The dispatchers assume vLLM's linear placement: rank r owns experts
    [r*E/G, (r+1)*E/G)."""
    epr = E // G
    if expert_map is None or E % G:
        return False
    want = torch.full((E,), -1, dtype=expert_map.dtype, device=expert_map.device)
    want[me * epr:(me + 1) * epr] = torch.arange(epr, dtype=expert_map.dtype,
                                                  device=expert_map.device)
    return bool(torch.equal(expert_map, want))


def _hybrid_report():
    """Every 20000 MoE calls: how many took the copy-engine path and how many vLLM's."""
    n = _stats.get("hybrid_ours", 0) + _stats.get("hybrid_nccl", 0)
    if n % 20000 == 0:
        o = _stats.get("hybrid_ours", 0)
        print(f"[coordflow-vllm] hybrid: {o} of {n} MoE calls on the copy-engine path "
              f"({o / n:.1%}), rest on vLLM's", flush=True)


@measure.timed("exchange")
def moe_apply(impl, orig, hidden_states, w1, w2, topk_ids, topk_weights, activation=None,
              global_num_experts=-1, expert_map=None, apply_router_weight_on_input=False,
              shared_experts=None, shared_experts_input=None):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular)

    if _LINK and not torch.cuda.is_current_stream_capturing():
        import coordflow_link
        coordflow_link.gate()               # an exclusive host transfer has the link first
    args = (hidden_states, w1, w2, topk_ids, topk_weights)
    kw = dict(global_num_experts=global_num_experts, expert_map=expert_map,
              apply_router_weight_on_input=apply_router_weight_on_input,
              shared_experts=shared_experts, shared_experts_input=shared_experts_input)
    if activation is not None:
        kw["activation"] = activation
    if _prof is not None and _prof.cur is not None and expert_map is not None:
        _count_load(topk_ids, global_num_experts)
    if TPEP and _tpep_eligible(impl, hidden_states, expert_map, shared_experts,
                                           apply_router_weight_on_input):
        return _tpep_apply(hidden_states, w1, w2, topk_ids, topk_weights, activation,
                           global_num_experts, expert_map)
    if (MODE == "vllm" or torch.cuda.is_current_stream_capturing()
            or not isinstance(impl.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular)
            or apply_router_weight_on_input or hidden_states.dtype != torch.bfloat16):
        _stats["fallback_calls"] += 1
        return orig(impl, *args, **kw)

    T, H = hidden_states.shape
    k = topk_ids.shape[1]
    E = global_num_experts
    st = _setup(H, k, E)
    G, me = st["G"], st["me"]
    key = ("placement", id(expert_map))
    if key not in _state:
        _state[key] = _check_placement(expert_map, E, G, me)
        if not _state[key]:
            raise RuntimeError("CoordFlow vLLM patch needs linear expert placement")
    sizes = list(get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank())
    # COORDFLOW_HYBRID=n: the copy-engine exchange only when at least two ranks hold n or
    # more tokens. One busy rank (NCCL's broadcast is the better relay) and decode-size
    # batches (small messages are latency-bound) stay on vLLM's exchange. Every rank
    # sees the same sizes, so every rank takes the same path.
    if _HYBRID:
        from vllm.v1.worker.workspace import current_workspace_manager
        # vLLM sizes its MoE workspace during the warm-up runs and then locks it: those
        # runs must go through its own path, or the fallback below finds it too small
        if (not current_workspace_manager().is_locked()
                or sum(1 for s_ in sizes if s_ >= _HYBRID) < 2):
            _stats["fallback_calls"] += 1
            _stats["hybrid_nccl"] = _stats.get("hybrid_nccl", 0) + 1
            _hybrid_report()
            return orig(impl, *args, **kw)
        _stats["hybrid_ours"] = _stats.get("hybrid_ours", 0) + 1
        _hybrid_report()
    if shared_experts is not None:
        # Shared experts (DeepSeek-V2) run on this rank's own tokens. The MoE runner calls them
        # outside the modular kernel unless the kernel overlaps them itself (an async finalize, not
        # this naive DP+EP path); that case is this call, a no-op otherwise. Every mode below
        # (ours, ThunderEP, VarioPath) passes here, after the last fallback to vLLM's own kernel.
        from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
        shared_experts.apply(shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
    if _prof is not None and _prof.cur is not None:
        _prof.cur["ce"] = _prof.cur.get("ce", 0) + 1
    epr = E // G
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    fn = _Experts(w1, w2, expert_map, E, me * epr, epr,
                  activation if activation is not None else MoEActivation.SILU)
    ids = topk_ids.to(torch.int32)
    w = topk_weights.float()
    _stats["coordflow_calls"] += 1
    n = _stats["coordflow_calls"]
    if n == 1 or n % 5000 == 0:                  # proof in the server log that this path ran
        print(f"[coordflow-vllm] mode={MODE} rank={me} calls={n} fallback={_stats['fallback_calls']}"
              f" sizes={sizes}", flush=True)
    if MODE == "coordflow":
        hook = None
        if KV_TRAFFIC == "naive":
            _kv_issue()                                   # as soon as this layer's MoE starts
        elif KV_TRAFFIC == "window":
            first = (me - 1) % G
            hook = lambda s: _kv_issue() if s == first else None   # noqa: E731
        elif KV_TRAFFIC == "defer":
            hook = _kv_defer_hook(st, me, G, impl)
        pace = _expert_pacer()
        if pace is not None:
            pace.before_collective()             # the exchange owns the link (two-way)
        if LAYOUT == "dedup":
            out = st["tdisp"](hidden_states, ids.long(), w, fn, overlap=True)
        else:
            out = st["disp"](hidden_states, ids, w, fn, sizes=sizes, idle_hook=hook, overlap=DISPATCH_OVERLAP)
        if pace is not None:
            pace.after_collective()              # host or migration pieces go in the gap after it
        if KV_TRAFFIC:                                    # the next layer's attention needs it
            torch.cuda.current_stream().wait_stream(_kv["stream"])
        return out
    if MODE in ("nccl_overlap", "nccl_serial"):
        return _nccl(hidden_states, ids, w, fn, sizes, st, MODE == "nccl_overlap")
    if MODE == "thunderep":
        return st["te"].run(hidden_states, ids, w, fn, sizes)
    if MODE.startswith("floor"):
        return _floor(hidden_states, ids, w, fn, G, me, epr, st)
    if MODE == "serial":                         # a link user like the overlapped exchange
        pace = _expert_pacer()
        if pace is not None:
            pace.before_collective()
        out = _serial(hidden_states, ids, w, fn, sizes, st)
        if pace is not None:
            pace.after_collective()
        return out
    if MODE == "split":
        return _split(hidden_states, ids, w, fn, sizes, me, epr)
    if MODE == "variopath":
        vp = st["vp"]
        if LAYOUT == "dense":                    # its stages over the dense AG+RS, no overlap
            return _serial(hidden_states, ids, w, fn, sizes, st, comm=vp.comm, scheduler=st["vp_sched"],
                           one_call=True)
        return vp.disp(hidden_states, ids.long(), w, fn, overlap=False, expert_major=True)
    raise AssertionError


# ---------------------------------------------------------------- TP+EP (no DP), COORDFLOW_TPEP=1
# Every rank holds every token and runs its experts on all of them; vLLM then all-reduces the
# partial sums. That all-reduce is the combine. Here the tokens are cut into G chunks (chunk d
# belongs to rank d): the partial for each other rank's chunk is computed and pushed to it as
# soon as it is ready -- a pushed reduce-scatter that overlaps the remaining expert compute --
# the owner adds what lands, and the reduced chunks go back to every rank as a rotation
# all-gather (the next layer's tensor-parallel attention needs every token). The runner's own
# all-reduce then passes that output through (install_moe_runner).
# Measured on 4x RTX 6000 Ada (bench_tpep.py): splitting the fused experts into G token chunks
# costs +38-123%, and the copy-engine RS+AG is no faster than NCCL's all-reduce, so this path
# is opt-in (an ablation of the TP+EP case); under DP+EP the per-source split comes for free.
TPEP = MODE == "coordflow" and os.environ.get("COORDFLOW_TPEP") == "1"
TPEP_MIN = int(os.environ.get("COORDFLOW_TPEP_MIN", "256"))      # smaller batches: vLLM's all-reduce
_reduced = [False]


def _tpep_eligible(impl, x, expert_map, shared_experts, router_on_input):
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular)
    if (torch.cuda.is_current_stream_capturing() or expert_map is None or shared_experts is not None
            or router_on_input or x.dtype != torch.bfloat16 or x.shape[0] < TPEP_MIN
            or not isinstance(impl.prepare_finalize, MoEPrepareAndFinalizeNoDPEPModular)):
        return False
    from vllm.distributed import get_ep_group, get_tp_group
    if not (get_ep_group().world_size > 1 and get_ep_group().world_size == get_tp_group().world_size):
        return False
    # vLLM sizes its MoE workspace in the warm-up runs and then locks it: those runs must take its
    # own path, or a later fallback finds the workspace too small
    from vllm.v1.worker.workspace import current_workspace_manager
    return current_workspace_manager().is_locked()


def _tpep_apply(x, w1, w2, topk_ids, topk_weights, activation, E, expert_map):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    T, H = x.shape
    st = _setup(H, topk_ids.shape[1], E)
    comm, G, me = st["comm"], st["G"], st["me"]
    key = ("placement", id(expert_map))
    if key not in _state:
        _state[key] = _check_placement(expert_map, E, G, me)
        if not _state[key]:
            raise RuntimeError("CoordFlow TP+EP path needs linear expert placement")
    epr = E // G
    fn = _Experts(w1, w2, expert_map, E, me * epr, epr,
                  activation if activation is not None else MoEActivation.SILU)
    ids = topk_ids.to(torch.int32)
    local = torch.where(ids // epr == me, ids - me * epr, torch.full_like(ids, -1))
    w = topk_weights.float()
    pace = _expert_pacer()
    if pace is not None:
        pace.before_collective()                  # the exchange owns the link (two-way)
    out = tpep_exchange(comm, x, lambda a, b: fn.fused(x[a:b], local[a:b], w[a:b]))
    if pace is not None:
        pace.after_collective()                   # host-transfer pieces go in the gap after it
    _reduced[0] = True
    _stats["tpep_calls"] = _stats.get("tpep_calls", 0) + 1
    if _stats["tpep_calls"] in (1, 2000) or _stats["tpep_calls"] % 20000 == 0:
        print(f"[coordflow-vllm] TP+EP pushed combine: rank={me} calls={_stats['tpep_calls']} T={T}", flush=True)
    return out


def tpep_exchange(comm, x, partial):
    """The TP+EP combine on CoordFlow: ``partial(a, b)`` is this rank's expert sum for token rows
    [a, b) ([b - a, H], or None). Rows are cut into world-size chunks, chunk d owned by rank d;
    the other ranks' chunks are computed first, each pushed as soon as it is ready (pushed
    reduce-scatter on the copy engine, overlapping the next chunk's experts), the owner adds
    what lands, and the reduced chunks are all-gathered back (rotation broadcast). Returns the
    reduced [T, H] in x's dtype."""
    import numpy as np
    from coordflow.plan import Plan
    G, me = comm.world, comm.rank
    T, H = x.shape
    rows = [T // G + (1 if d < T % G else 0) for d in range(G)]
    off = np.cumsum([0] + rows)
    row = H * x.element_size()
    rm = np.array([[0 if s_ == d else rows[d] * row for d in range(G)] for s_ in range(G)],
                  dtype=np.int64)
    d_ = np.arange(G)
    rplan = Plan(rm, ((d_[:, None] - d_[None, :]) % G).astype(np.float64))
    cbuf = comm.prepare(rplan)
    push = comm.backend.push_run(rplan)
    own = None
    for d in [(me - p) % G for p in range(1, G)] + [me]:      # pushes leave in (me - d) mod G order
        a, b = int(off[d]), int(off[d + 1])
        acc = partial(a, b) if b > a else None
        if d == me:
            own = acc
            continue
        o = int(rplan.send_off[me, d])
        blk = cbuf[o:o + (b - a) * row].view(x.dtype).view(b - a, H)
        blk.zero_() if acc is None else blk.copy_(acc)
        push.push(d)                              # this chunk's partial leaves while the next computes
    cres = push.finish()
    cres.wait()
    n = rows[me]
    red = own.float() if own is not None else torch.zeros(n, H, dtype=torch.float32, device=x.device)
    for s_ in range(G):
        if s_ != me and n:
            red += cres.segment(s_).view(x.dtype)[:n * H].view(n, H).float()
    red = red.to(x.dtype)
    comm.backend.consume()
    bplan = Plan.broadcast(np.array(rows, dtype=np.int64) * row)
    buf = comm.prepare(bplan)
    buf[:n * row].view(x.dtype).view(n, H).copy_(red)
    res = comm.run(bplan)
    out = torch.empty(T, H, dtype=x.dtype, device=x.device)
    out[int(off[me]):int(off[me + 1])].copy_(red)
    for s_ in range(G):
        if s_ != me and rows[s_]:
            res.wait(s_)
            out[int(off[s_]):int(off[s_ + 1])].copy_(res.segment(s_).view(x.dtype)[:rows[s_] * H].view(rows[s_], H))
    comm.backend.consume()
    return out


def install_moe_runner(mr):
    """vLLM decides whether the MoE output still needs its all-reduce in the runner's forward,
    which torch.compile traces: the decision is baked into the graph at trace time. The runner's
    all-reduce is therefore replaced by an opaque op that decides at run time -- the output our
    TP+EP path already reduced is passed through, anything else is all-reduced as before.
    Called on import of vllm.model_executor.layers.fused_moe.runner.moe_runner (sitecustomize)."""
    if not TPEP:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    orig = mr.tensor_model_parallel_all_reduce

    def impl(x: torch.Tensor) -> torch.Tensor:
        if _reduced[0]:
            _reduced[0] = False
            return x.clone()                   # an op's output may not alias its input
        return orig(x)

    def fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)
    direct_register_custom_op(op_name="coordflow_moe_all_reduce", op_func=impl, mutates_args=[],
                              fake_impl=fake)
    mr.tensor_model_parallel_all_reduce = torch.ops.vllm.coordflow_moe_all_reduce


def _expert_pacer():
    try:
        import coordflow_expertpace
    except ImportError:
        return None
    return coordflow_expertpace.pacer if coordflow_expertpace.ON else None


# ---------------------------------------------------------------- profiling
# COORDFLOW_PROFILE_DIR=dir: per eager forward step, CUDA-event times of the whole
# model forward, the MoE layers, the expert computation ("experts", every mode) and
# (mode "vllm") vLLM's all-gather / reduce-scatter stages; plus every rank's token count. Events are read back
# a few steps later, so nothing adds a host sync to the step being timed.
PROFILE_DIR = os.environ.get("COORDFLOW_PROFILE_DIR")
MIN_TOKENS = int(os.environ.get("COORDFLOW_PROFILE_MIN_TOKENS", "1024"))   # default: eager prefill steps only
DUMP_EVERY = int(os.environ.get("COORDFLOW_PROFILE_DUMP_EVERY", "100"))     # steps between writes


class _Prof:
    def __init__(self):
        self.steps = []                  # open steps: dict(ev, parts, ntok, sizes)
        self.rows = []
        self.cur = None
        self.rank = None

    def begin_step(self, ntok):
        if self.rank is None:
            from vllm.distributed import get_dp_group
            self.rank = get_dp_group().rank_in_group
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self.cur = dict(ev=(e0, e1), parts=[], ntok=ntok, sizes=None)

    def end_step(self):
        st, self.cur = self.cur, None
        if st.get("load") is not None:
            buf = torch.empty(st["load"].shape, dtype=st["load"].dtype, pin_memory=True)
            buf.copy_(st["load"], non_blocking=True)
            st["load"] = buf                     # complete once the end event is
        if st.get("eload"):
            e = torch.stack(st["eload"])
            ebuf = torch.empty(e.shape, dtype=e.dtype, pin_memory=True)
            ebuf.copy_(e, non_blocking=True)
            st["eload"] = ebuf
        st["ev"][1].record()
        self.steps.append(st)
        self._drain()

    def part(self, kind):
        """Context: time one region of the current step under ``kind``."""
        prof = self

        class _C:
            def __enter__(self):
                if prof.cur is None:
                    self.on = False
                    return
                self.on = True
                self.e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                self.e[0].record()
                self.h = time.perf_counter()

            def __exit__(self, *a):
                if self.on:
                    self.e[1].record()
                    prof.cur["parts"].append((kind, self.e, (time.perf_counter() - self.h) * 1e3))
        return _C()

    def _drain(self):
        added = False
        while self.steps and self.steps[0]["ev"][1].query():     # finished; no host wait
            st = self.steps.pop(0)
            row = dict(ntok=st["ntok"], sizes=st["sizes"],
                       step=st["ev"][0].elapsed_time(st["ev"][1]))
            if st.get("kv_bytes"):
                row["kv_bytes"] = st["kv_bytes"]
            if st.get("ce"):
                row["ce"] = st["ce"]                     # MoE calls of the step on the copy-engine path
            if st.get("load") is not None:
                row["load"] = st["load"].tolist()
            if st.get("eload") is not None:
                row["eload"] = st["eload"].tolist()      # [layer][expert]
            for kind, (a, b), *host in st["parts"]:
                ms = a.elapsed_time(b)
                row[kind] = row.get(kind, 0.0) + ms
                row.setdefault(kind + "_per_layer", []).append(round(ms, 3))
                if host:                                 # host wall time of the region (launches, syncs)
                    row[kind + "_host"] = row.get(kind + "_host", 0.0) + host[0]
            self.rows.append(row)
            added = True
        if added and len(self.rows) - getattr(self, "_dumped", 0) >= DUMP_EVERY:
            self.dump()
            self._dumped = len(self.rows)

    def dump(self):
        import json
        os.makedirs(PROFILE_DIR, exist_ok=True)
        with open(os.path.join(PROFILE_DIR, f"{MODE}_rank{self.rank}.json"), "w") as f:
            json.dump(self.rows, f)


_prof = _Prof() if PROFILE_DIR else None


def _count_load(topk_ids, E):
    """(token, expert) pairs this rank's tokens send to each EP rank, summed
    over the step's layers; summing the rows of all ranks gives every rank's
    expert load. Stays on the GPU; read back with the step's timings."""
    from vllm.distributed import get_ep_group
    G = get_ep_group().world_size
    c = torch.bincount((topk_ids.reshape(-1).long() // (E // G)), minlength=G)[:G]
    cur = _prof.cur
    cur["load"] = c if cur.get("load") is None else cur["load"] + c
    if os.environ.get("COORDFLOW_EXPERT_LOAD"):          # per layer, per expert (this rank's tokens)
        cur.setdefault("eload", []).append(
            torch.bincount(topk_ids.reshape(-1).long(), minlength=E)[:E])


def install_runner(gmr):
    """Called when vllm.v1.worker.gpu_model_runner is imported (sitecustomize)."""
    if measure.ON:                                 # COORDFLOW_MEASURE: one step per eager forward
        fwd_m = gmr.GPUModelRunner._model_forward

        def _model_forward_m(self, *a, **kw):
            out = fwd_m(self, *a, **kw)
            if not torch.cuda.is_current_stream_capturing():
                measure.step()
            return out
        gmr.GPUModelRunner._model_forward = _model_forward_m
    if _prof is None:
        return
    runner = gmr.GPUModelRunner
    fwd = runner._model_forward

    def _model_forward(self, input_ids=None, positions=None, *a, **kw):
        ref = input_ids if input_ids is not None else positions
        n = int(ref.shape[-1]) if ref is not None else 0
        if not torch.cuda.is_current_stream_capturing():
            _state["fwd"] = _state.get("fwd", 0) + 1      # every eager forward, on every rank
            _state["ntok"] = n
            if KV_TRAFFIC == "defer":
                _state["ctx"] = int(positions.max()) if positions is not None and n else 0
        if n < MIN_TOKENS or torch.cuda.is_current_stream_capturing():
            return fwd(self, input_ids, positions, *a, **kw)
        _nsys_tick(n)
        _prof.begin_step(n)
        try:
            return fwd(self, input_ids, positions, *a, **kw)
        finally:
            _prof.end_step()
    runner._model_forward = _model_forward


# COORDFLOW_NSYS_STEPS=first:count -- with `nsys profile --capture-range=cudaProfilerApi`,
# capture only eager steps first .. first+count-1 that have 8192 tokens on this rank.
_nsys = dict(seen=0, on=False)


def _nsys_tick(ntok):
    spec = os.environ.get("COORDFLOW_NSYS_STEPS")
    if not spec:
        return
    first, count = (int(v) for v in spec.split(":"))
    if _nsys["on"] and _nsys["seen"] >= first + count:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        _nsys["on"] = False
    if ntok == 8192:
        _nsys["seen"] += 1
        if _nsys["seen"] == first:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            _nsys["on"] = True


def _install_profiler():
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk

    impl = mk.FusedMoEKernelModularImpl
    for name, kind in (("_prepare", "ag"), ("_fused_experts", "experts"), ("_finalize", "rs")):
        orig = getattr(impl, name)

        def wrapped(self, *a, _orig=orig, _kind=kind, **kw):
            with _prof.part(_kind):
                return _orig(self, *a, **kw)
        setattr(impl, name, wrapped)


def _floor(x, ids, w, fn, G, me, epr, st):
    """Timing-only lower bounds for the expert work of one MoE layer; the
    output is NOT the layer's output. Each rank stands its own tokens in for
    every source's (same count, same routing statistics), so no data moves.

      floor       our per-source structure: G fused_experts calls of T tokens,
                  fp32 accumulation -- what CoordFlow computes, minus all transfers
      floor1      one fused_experts call over G*T tokens -- vLLM's expert call
      floor-sync  floor + a 1-element all-reduce first: adds only the wait for
                  the slowest rank to reach the layer
    """
    local = torch.where(ids // epr == me, ids - me * epr, -1)
    if MODE == "floor1":
        return fn.fused(x.repeat(G, 1), local.repeat(G, 1), w.repeat(G, 1))[:x.shape[0]]
    if MODE == "floor-sync":
        torch.distributed.all_reduce(torch.zeros(1, device=x.device), group=st["group"])
    acc = None
    for _ in range(G):
        y = fn.fused(x, local, w).float()
        acc = y if acc is None else acc + y
    return (acc / G).to(x.dtype)     # keep the residual stream finite over many layers


def _nccl(x, ids, w, fn, sizes, st, overlap):
    """NCCL transport, CoordFlow's ordering. One broadcast per source (what vLLM does for
    unequal shards), all issued up front on NCCL's stream. overlap: each rank runs a
    source's experts as soon as that source's broadcast has landed, and each
    destination's block is reduced back as soon as it is computed, under the experts
    of the next source. Not overlap ("nccl_serial"): gather everything, then experts,
    then the reduces -- vLLM's order, for an A/B on the same code path."""
    import torch.distributed as dist
    g, G, me = st["group"], st["G"], st["me"]
    epr = st["cfg"].experts // G
    T, H = x.shape
    k = ids.shape[1]
    row = H * 2
    rank = [dist.get_global_rank(g, s) for s in range(G)]
    bufs, works = [], []
    for s in range(G):
        n = sizes[s]
        buf = torch.empty(n * (row + 8 * k), dtype=torch.uint8, device=x.device)
        if s == me:
            buf[:n * row].view(x.dtype).view(n, H).copy_(x)
            buf[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k).copy_(ids)
            buf[n * row + 4 * n * k:].view(torch.float32).view(n, k).copy_(w)
        works.append(dist.broadcast(buf, src=rank[s], group=g, async_op=True))
        bufs.append(buf)
    if not overlap:
        for wk in works:
            wk.wait()
    outs, red = [], []
    for s in range(G):
        n = sizes[s]
        works[s].wait()                                  # this source has landed
        buf = bufs[s]
        hid = buf[:n * row].view(x.dtype).view(n, H)
        gi = buf[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k).long()
        ww = buf[n * row + 4 * n * k:].view(torch.float32).view(n, k)
        local = torch.where(gi // epr == me, gi - me * epr, -1)
        out = fn.fused(hid, local, ww).to(x.dtype).contiguous()
        outs.append(out)
        if overlap:
            red.append(dist.reduce(out, dst=rank[s], op=dist.ReduceOp.SUM, group=g, async_op=True))
    if not overlap:
        red = [dist.reduce(outs[s], dst=rank[s], op=dist.ReduceOp.SUM, group=g, async_op=True)
               for s in range(G)]
    for wk in red:
        wk.wait()
    return outs[me]


def _serial(x, ids, w, fn, sizes, st, comm=None, scheduler="rotation", one_call=False):
    """CoordFlow's dense AG+RS on the copy engine (rotation schedule) with no
    overlap at all: dispatch completes, experts run per source, combine
    completes. Profiled as "ag" / "experts" / "rs" -- the CE transfer times
    inside vLLM, comparable to vLLM's NCCL stages. Exact output.
    comm/scheduler: another communicator (VarioPath's NCCL stages, dense);
    one_call: the experts in one call over every gathered token."""
    import numpy as np
    from coordflow import Plan
    comm = comm or st["comm"]
    G, me = st["G"], st["me"]
    epr = st["cfg"].experts // G
    T, H = x.shape
    k = ids.shape[1]
    ctx = (lambda kd: _prof.part(kd)) if _prof is not None else (lambda kd: contextlib.nullcontext())
    Ts = np.asarray(sizes, dtype=np.int64)
    row, meta = H * x.element_size(), 8 * k
    plan = Plan.broadcast(Ts * (row + meta))
    buf = comm.prepare(plan)
    buf[:T * row].view(x.dtype).view(T, H).copy_(x)
    buf[T * row:T * row + 4 * T * k].view(torch.int32).view(T, k).copy_(ids)
    buf[T * row + 4 * T * k:].view(torch.float32).view(T, k).copy_(w)
    with ctx("ag"):
        res = comm.run(plan, scheduler=scheduler)
        res.wait()
    rm = np.repeat((Ts * row)[None, :], G, axis=0)
    np.fill_diagonal(rm, 0)
    d_ = np.arange(G)
    rplan = Plan(rm, ((d_[:, None] - d_[None, :]) % G).astype(np.float64))
    cbuf = comm.prepare(rplan)
    own = None
    with ctx("experts"):
        def parts(s_, n):
            seg = res.segment(s_)
            return (seg[:n * row].view(x.dtype).view(n, H),
                    seg[n * row:n * row + 4 * n * k].view(torch.int32).view(n, k),
                    seg[n * row + 4 * n * k:].view(torch.float32).view(n, k))
        srcs = [s_ for s_ in range(G) if Ts[s_]]
        if one_call:
            ps = [parts(s_, int(Ts[s_])) for s_ in srcs]
            gi = torch.cat([q[1] for q in ps])
            accs = fn.fused_global(torch.cat([q[0] for q in ps]), gi,
                                   torch.cat([q[2] for q in ps])).float().split([int(Ts[s_]) for s_ in srcs])
        else:
            accs = []
            for s_ in srcs:
                hid, gi, gw = parts(s_, int(Ts[s_]))
                accs.append(fn.fused_global(hid, gi, gw).float())
        for s_, acc in zip(srcs, accs):
            n = int(Ts[s_])
            if s_ == me:
                own = acc
            else:
                off = int(rplan.send_off[me, s_])
                cbuf[off:off + n * row].view(x.dtype).view(n, H).copy_(acc)
    with ctx("rs"):
        cres = comm.run(rplan, scheduler=scheduler)
        cres.wait()
        out = own if own is not None else torch.zeros(T, H, dtype=torch.float32, device=x.device)
        for s_ in range(G):
            if s_ != me and T:
                out = out + cres.segment(s_).view(x.dtype).view(T, H).float()
    return out.to(x.dtype)


def _split(x, ids, w, fn, sizes, me, epr):
    """vLLM's own all-gather and reduce-scatter (profiled as "ag" / "rs"), with
    the experts run CoordFlow's way -- one fused call per source, fp32 sum --
    on the real gathered tokens (profiled as "experts"). Exact output; it
    measures the per-source compute structure on real routing, without
    overlap."""
    from vllm.distributed import get_ep_group
    prof = _prof if _prof is not None else None
    ctx = (lambda k: prof.part(k)) if prof is not None else (lambda k: contextlib.nullcontext())
    with ctx("ag"):
        gx, gw, gi = get_ep_group().dispatch(x, w, ids)
    with ctx("experts_split"):          # the whole per-source loop; each call is also timed as "experts"
        gi = gi.long()
        local = torch.where(gi // epr == me, gi - me * epr, -1)
        out = torch.empty(gx.shape[0], gx.shape[1], dtype=torch.float32, device=x.device)
        o = 0
        for n in sizes:
            if n:
                out[o:o + n] = fn.fused(gx[o:o + n], local[o:o + n], gw[o:o + n]).float()
            o += n
    with ctx("rs"):
        return get_ep_group().combine(out.to(x.dtype))


# COORDFLOW_KV_TRAFFIC=naive|window: emulate host->GPU KV traffic (prefix-cache load, sparse
# prefetch) of COORDFLOW_KV_MB_PER_LAYER MiB at every MoE layer, on its own stream.
#   naive   starts when the layer's MoE starts (overlaps the dispatch / combine P2P)
#   window  starts when this rank has finished its own tokens and only waits for peers
#   defer   the rank with the longest context this step (the one everybody waits for) loads
#           nothing and owes it; the others load -- this step's share plus what they owe --
#           when they start waiting for that rank's tokens
KV_TRAFFIC = os.environ.get("COORDFLOW_KV_TRAFFIC")
_kv = {}
KV_BURST = 4                                             # at most this many layers' worth at once


def _kv_init():
    if not _kv:
        n = int(os.environ.get("COORDFLOW_KV_MB_PER_LAYER", "42")) << 20
        _kv.update(n=n, host=torch.empty(KV_BURST * n, dtype=torch.uint8, pin_memory=True),
                   dev=torch.empty(KV_BURST * n, dtype=torch.uint8, device="cuda"),
                   stream=torch.cuda.Stream(), owed=0, step=None, slow=None)


def _kv_defer_hook(st, me, G, impl):
    """Per MoE layer: decide what this rank loads and when (see `defer` above).
    Every layer adds one layer's worth to what the rank owes; a rank that is not
    the slow one pays back up to KV_BURST layers' worth per layer."""
    import torch.distributed as dist
    _kv_init()
    # A step starts whenever the model's first MoE layer comes round again. (Not the
    # _model_forward hook: vLLM's dummy batches on idle ranks bypass it, and every rank
    # must take part in the exchange below.)
    first = _kv.setdefault("first_layer", id(impl))
    if id(impl) == first:
        _kv["ntok"] = _state.pop("ntok", 0)              # 0 on a dummy step
        t = torch.tensor([_state.pop("ctx", 0)], device="cuda")
        allc = torch.empty(G, dtype=t.dtype, device="cuda")
        dist.all_gather_into_tensor(allc, t, group=st["group"])
        ctxs = allc.tolist()                             # one host sync per step
        slow = int(max(range(G), key=lambda r: ctxs[r]))
        _kv["slow"] = slow if ctxs.count(ctxs[slow]) == 1 else None
    if _kv.get("ntok", 0) >= MIN_TOKENS:                 # demand only on real prefill steps
        _kv["owed"] += _kv["n"]
    slow = _kv["slow"]
    if slow == me:
        return None                                       # everybody waits for me: load later
    nbytes = min(_kv["owed"], KV_BURST * _kv["n"])
    if nbytes <= 0:
        return None
    _kv["owed"] -= nbytes
    target = slow if slow is not None else (me - 1) % G
    return lambda s: _kv_issue(nbytes) if s == target else None


def _kv_issue(nbytes=None):
    from coordflow import _ext
    _kv_init()
    if nbytes is None:
        nbytes = _kv["n"]
    ks = _kv["stream"]
    gate = torch.cuda.Event()
    gate.record()                                         # current (compute) stream
    ks.wait_event(gate)
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record(ks)
    _ext.copy_raw(_kv["dev"].data_ptr(), _kv["host"].data_ptr(), nbytes, ks)
    t1.record(ks)
    if _prof is not None and _prof.cur is not None:
        _prof.cur["parts"].append(("kv", (t0, t1)))
        _prof.cur["kv_bytes"] = _prof.cur.get("kv_bytes", 0) + nbytes


def eplb_xfer_ce(orig):
    """Replacement for vLLM's rearrange_expert_weights_inplace that moves the
    weights with CoordFlow's ExpertMigrator (copy engines, rotation rounds, one
    plan per layer, no host sync between layers). The profile pass only
    reserves the migrator's buffers so vLLM's memory accounting sees them."""
    import numpy as np
    import torch.distributed as dist

    def xfer(old, new, expert_weights, expert_buffer, ep_group, communicator,
             is_profile=False, rank_mapping=None, *a, **kw):
        if rank_mapping is not None:                      # elastic EP: not handled here
            return orig(old, new, expert_weights, expert_buffer, ep_group, communicator,
                        is_profile, rank_mapping, *a, **kw)
        mig = _state.get("eplb_migrator")
        if mig is None:
            from coordflow import Communicator
            from coordflow.frontends import ExpertMigrator
            mig = ExpertMigrator(Communicator(ep_group, backend="ce", scheduler="rotation"))
            _state["eplb_migrator"] = mig
        layer0 = expert_weights[0]
        per = layer0[0].shape[0]
        if is_profile:
            mig.reserve(per, sum(t.numel() * t.element_size() // per for t in layer0))
            return None
        torch.cuda.synchronize()                          # the server stops here, as in vLLM's sync EPLB
        t0 = time.perf_counter()
        mig.migrate(np.asarray(old.cpu()), np.asarray(new.cpu()),
                    [list(layer) for layer in expert_weights])
        torch.cuda.synchronize()
        if dist.get_rank(ep_group) == 0:
            print(f"[coordflow-eplb] stop-the-world rearrangement on the copy engine: "
                  f"{(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
        return None
    return xfer


def _eplb_migrator(ep_group):
    mig = _state.get("eplb_migrator")
    if mig is None:
        from coordflow import Communicator
        from coordflow.frontends import ExpertMigrator
        mig = ExpertMigrator(Communicator(ep_group, backend="ce", scheduler="rotation"))
        _state["eplb_migrator"] = mig
    return mig


EPLB_LAG = int(os.environ.get("COORDFLOW_EPLB_LAG", "2"))      # paced: steps from a layer's start to its commit


def eplb_online(module):
    """COORDFLOW_EPLB_XFER=online: EPLB rearrangements without stopping the server.

    vLLM's sync EPLB moves every layer's experts, then swaps all maps, while no
    request makes progress (6.6-8.4 s per rearrangement for Qwen3 +32 redundant;
    0.6 s with CoordFlow's transfer). Here the rearrangement only records the new
    map; coordflow.frontends.OnlineMigration then moves COORDFLOW_EPLB_LAYERS_PER_STEP
    layers (default 1) per model step on a side stream, under the forward pass,
    and commits each layer's weights and maps at the next step boundary
    (vLLM's own _commit_eplb_maps_for_layer). Staging: one layer's weights per
    layer in flight, allocated in the profile pass so the KV cache leaves room."""

    import numpy as np
    from coordflow.frontends import OnlineMigration

    per_step = int(os.environ.get("COORDFLOW_EPLB_LAYERS_PER_STEP", "1"))
    mode = os.environ.get("COORDFLOW_EPLB_ONLINE_MODE", "serial")
    if mode == "director":                    # baseline: its pacer profiles the windows from the start
        import coordflow_expertpace
        from baselines.director import DirectorPacer
        if not coordflow_expertpace.ON:
            raise RuntimeError("COORDFLOW_EPLB_ONLINE_MODE=director needs COORDFLOW_EXPERT_PACE=1 (the collective hooks)")
        coordflow_expertpace.pacer = DirectorPacer()
    orig_xfer = module.rearrange_expert_weights_inplace
    orig_commit = module._commit_eplb_maps
    commit_layer = module._commit_eplb_maps_for_layer

    def xfer(old, new, expert_weights, expert_buffer, ep_group, communicator,
             is_profile=False, rank_mapping=None, *a, **kw):
        if rank_mapping is not None:                      # elastic EP: not handled here
            return orig_xfer(old, new, expert_weights, expert_buffer, ep_group, communicator,
                             is_profile, rank_mapping, *a, **kw)
        mig = _eplb_migrator(ep_group)
        layer0 = expert_weights[0]
        per = layer0[0].shape[0]
        if is_profile:
            mig.reserve(per, sum(t.numel() * t.element_size() // per for t in layer0))
            if mode == "director":                        # its transfer cost, timed while idle
                import coordflow_expertpace
                coordflow_expertpace.pacer.calibrate(ep_group)
            if "eplb_staging" not in _state:
                n = per_step * (EPLB_LAG if mode in ("paced", "director") else 1)
                _state["eplb_staging"] = [[torch.empty_like(t) for t in layer0] for _ in range(n)]
            return None
        om = _state.pop("eplb_online", None)
        if om is not None:                                # previous one still moving
            om.finish()
        _state["eplb_new"] = (np.asarray(old.cpu()), np.asarray(new.cpu()),
                              [list(layer) for layer in expert_weights])
        _state["eplb_group"] = ep_group
        return None

    def commit(model_state, new_physical_to_logical_map):
        pend = _state.pop("eplb_new", None)
        if pend is None:
            return orig_commit(model_state, new_physical_to_logical_map)
        old, new, weights = pend
        newmap = new_physical_to_logical_map
        if os.environ.get("COORDFLOW_EPLB_CHECK") == "1" and "eplb_fp" not in _state:
            check_reference(old, weights)
        _state["eplb_model_state"] = model_state

        def c(l):
            commit_layer(model_state, newmap[l], l)
        if mode == "paced":                       # all our designs: see coordflow_eplb.py
            import coordflow_eplb
            import coordflow_expertpace
            from vllm.distributed import get_ep_group
            om = coordflow_eplb.PacedMigration(old, new, weights, _state["eplb_staging"], c,
                                            _state["eplb_group"], get_ep_group().cpu_group,
                                            coordflow_expertpace.pacer, lag=EPLB_LAG)
        elif mode == "director":                  # baseline: integrations/baselines/director.py
            import coordflow_expertpace
            from baselines.director import DirectorMigration
            om = DirectorMigration(old, new, weights, _state["eplb_staging"], c,
                                   _state["eplb_group"], coordflow_expertpace.pacer)
        else:
            om = OnlineMigration(_state["eplb_migrator"], old, new, weights,
                                 _state["eplb_staging"], c, serial=mode == "serial")
        om.t0 = time.perf_counter()
        _state["eplb_online"] = om
        _stats["eplb_online"] = _stats.get("eplb_online", 0) + 1
        print(f"[coordflow-eplb] online rearrangement #{_stats['eplb_online']}: "
              f"{len(om.todo)} of {len(weights)} layers change, {per_step}/step, mode {mode}", flush=True)

    def fingerprints(weights):
        """[layers, slots on this rank] float64: a sum over a strided sample of every
        weight tensor of the slot -- equal bytes give equal sums."""
        out = []
        for layer in weights:
            per = layer[0].shape[0]
            out.append(sum(t.reshape(per, -1)[:, ::997].double().sum(1) for t in layer))
        return torch.stack(out)

    def check_reference(old, weights):
        """Once, before anything moves: every logical expert's fingerprint, gathered
        from wherever the old map holds it."""
        import torch.distributed as dist
        g = _state["eplb_group"]
        mine = fingerprints(weights)
        allfp = [torch.empty_like(mine) for _ in range(dist.get_world_size(g))]
        dist.all_gather(allfp, mine, group=g)
        allfp = torch.cat(allfp, 1).cpu().numpy()            # [L, G*per] by physical slot
        ref = {}
        for l in range(old.shape[0]):
            for p, e in enumerate(old[l]):
                ref[(l, int(e))] = allfp[l, p]
        _state["eplb_fp"] = ref

    def check(om, model_state):
        import torch.distributed as dist
        g = _state["eplb_group"]
        me = dist.get_rank(g)
        fp = fingerprints(om.weights).cpu().numpy()
        per = fp.shape[1]
        ref = _state["eplb_fp"]
        bad = sum(int(fp[l, s] != ref[(l, int(om.new[l, me * per + s]))])
                  for l in range(fp.shape[0]) for s in range(per))
        maps = bool((model_state.physical_to_logical_map.cpu().numpy() == om.new).all())
        moved = int((om.old != om.new).sum())
        print(f"[coordflow-eplb] check: {bad} of {fp.size} slots hold the wrong expert; "
              f"vLLM maps equal the new layout: {maps}; {moved} slots changed expert", flush=True)

    module.rearrange_expert_weights_inplace = xfer
    module._commit_eplb_maps = commit
    cls = module.EplbState
    orig_step = cls.step

    def step(self, *a, **kw):
        out = orig_step(self, *a, **kw)
        om = _state.get("eplb_online")
        if om is not None:
            import coordflow_link
            if coordflow_link._tl is not None:
                e = coordflow_link._tl.begin()
                coordflow_link._tl.add("mig", e, e, dict(left=len(om.todo)))
        if om is not None and om.advance():
            _state.pop("eplb_online", None)
            if os.environ.get("COORDFLOW_EPLB_CHECK") == "1":
                torch.cuda.synchronize()
                check(om, _state["eplb_model_state"])
            print(f"[coordflow-eplb] online rearrangement #{_stats['eplb_online']} done: "
                  f"{om.steps} steps, {time.perf_counter() - om.t0:.3f} s wall, "
                  f"received {om.received} experts", flush=True)
        return out
    cls.step = step


def install():
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk

    cls = mk.FusedMoEKernelModularImpl
    if getattr(cls, "_coordflow_patched", False):
        return
    orig = cls.apply

    def apply(self, *a, **kw):
        if _prof is None or _prof.cur is None:
            return moe_apply(self, orig, *a, **kw)
        if _prof.cur["sizes"] is None:
            from vllm.forward_context import get_forward_context
            md = get_forward_context().dp_metadata
            if md is not None and md.local_sizes is not None:
                _prof.cur["sizes"] = [int(t) for t in md.local_sizes]
        with _prof.part("moe"):
            return moe_apply(self, orig, *a, **kw)

    cls.apply = apply
    cls._coordflow_patched = True

    if _prof is not None:
        _install_profiler()
    import atexit

    def _report():
        if _stats["coordflow_calls"] or MODE != "vllm":
            print(f"[coordflow-vllm] mode={MODE} pid={os.getpid()} {_stats}", flush=True)
    atexit.register(_report)
