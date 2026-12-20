"""COORDFLOW_MOE_OFFLOAD=fluxmoe|strata|ours: routed experts partly in host memory, placed and windowed
as in FluxMoE (arXiv 2604.02715, the PCIe part only: no exponent compression), moved in one of
three ways.

Placement (FluxMoE): COORDFLOW_MOE_FRAC (0.125, the paper's common budget) of every GPU's
routed-expert bytes lives in pinned host memory, spread over all MoE layers and filled with
down-projection tensors first. The offloaded tail of each layer is cut by bytes, not by whole
experts (the resident part ends on a VMM granule), so every layer moves exactly FRAC, as vLLM-O's
LAYERS/8 whole layers do. Qwen3-30B-A3B with EP4: the w2 of 12 of the 32 local experts (36 MiB)
in every layer. Mixtral-8x7B with EP4: the last 84 MiB of the 2 local experts' w2, 3/4 of one
expert (one whole expert would be 16.7%). Each layer's weight stays one contiguous tensor: CUDA VMM
maps its resident part to memory of its own and its offloaded tail to one of COORDFLOW_MOE_BLOCKS
reusable blocks (layer i -> block i % blocks), FluxMoE's PagedTensor.

Window: once layer i's MoE has run, block i % blocks is free and layer i+blocks's tail starts
loading into it; that layer's MoE waits for the load. FluxMoE uses 2 blocks. Waits are on
rank-local events only.

Transfer:
  fluxmoe (or ce)  FluxMoE: cudaMemcpyAsync on a copy stream (DMA, copy engine)
  strata  (or sm)  Strata's GPU-assisted I/O (SGLang --hicache-io-backend kernel): SM loads of the
                   pinned host memory through UVA, with the sgl-kernel transfer defaults of 2
                   thread blocks x 32 warps
  ours    (or pace) copy engine, cut into pieces sized to the learned gap after each collective
                   with a deadline floor, two-way exclusion with the collectives (eager forwards:
                   coordflow_expertpace.Pacer, needs COORDFLOW_EXPERT_PACE=1); inside CUDA graphs as fluxmoe
COORDFLOW_MOE_DEBUG=1 prints load/wait counters (proof that the copies run every step).
"""
import math
import os

import torch

from coordflow import measure

MODE = {"fluxmoe": "ce", "strata": "sm", "ours": "pace"}.get(os.environ.get("COORDFLOW_MOE_OFFLOAD", ""),
                                                            os.environ.get("COORDFLOW_MOE_OFFLOAD", ""))
ON = MODE in ("ce", "sm", "pace")
FRAC = float(os.environ.get("COORDFLOW_MOE_FRAC", "0.125"))
SM_BLOCKS = int(os.environ.get("COORDFLOW_MOE_SM_BLOCKS", "2"))      # sgl-kernel block_quota
# reusable blocks per tensor = how far ahead loads may run (FluxMoE: 2, layer i+2 after MoE i);
# each block costs one layer's tail (36 MiB). 4 blocks measured no better than 2 for ours.
NB = int(os.environ.get("COORDFLOW_MOE_BLOCKS", "2"))
SM_WARPS = int(os.environ.get("COORDFLOW_MOE_SM_WARPS", "32"))       # sgl-kernel num_warps_per_block
_stats = dict(loads=0, bytes=0, waits=0, cap_starts=0, cap_waits=0, cap_skips=0, joins=0)
DEBUG = os.environ.get("COORDFLOW_MOE_DEBUG") == "1"


# ---- CUDA VMM: one contiguous tensor over a resident range plus a shared block ----------
def _cu():
    from cuda.bindings import driver as cu
    return cu


def _ok(r):
    cu = _cu()
    err = r[0] if isinstance(r, tuple) else r
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    if isinstance(r, tuple):
        return r[1] if len(r) == 2 else r[1:]
    return None


def _prop(dev):
    cu = _cu()
    p = cu.CUmemAllocationProp()
    p.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    p.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    p.location.id = dev
    return p


def _gran(dev):
    cu = _cu()
    _ok(cu.cuInit(0))
    torch.cuda.init()                            # the runtime's primary context is the current one
    return int(_ok(cu.cuMemGetAllocationGranularity(
        _prop(dev), cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)))


def _phys(nbytes, dev):
    return _ok(_cu().cuMemCreate(nbytes, _prop(dev), 0))


class _Arr:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = dict(shape=(n,), typestr="|u1", data=(ptr, False),
                                             version=3, strides=None)


def _mapped(parts, dev):
    """parts: [(handle, nbytes)] mapped back to back into one fresh VA range -> uint8 tensor."""
    cu = _cu()
    total = sum(n for _, n in parts)
    va = int(_ok(cu.cuMemAddressReserve(total, 0, 0, 0)))
    off = 0
    for h, n in parts:
        _ok(cu.cuMemMap(va + off, n, 0, h, 0))
        off += n
    d = cu.CUmemAccessDesc()
    d.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    d.location.id = dev
    d.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _ok(cu.cuMemSetAccess(va, total, [d], 1))
    return torch.as_tensor(_Arr(va, total), device=f"cuda:{dev}")


# ---- Strata-style transfer: SM loads from pinned host memory --------------------------
_kern = [None]


def _sm_copy(dst_u8, src_u8_uva):
    if _kern[0] is None:
        import triton
        import triton.language as tl

        @triton.jit
        def uva_copy(src, dst, n, BLOCK: tl.constexpr):
            pid, nprog = tl.program_id(0), tl.num_programs(0)
            for start in range(pid * BLOCK, n, nprog * BLOCK):
                o = start + tl.arange(0, BLOCK)
                m = o < n
                tl.store(dst + o, tl.load(src + o, mask=m), mask=m)
        _kern[0] = uva_copy
    assert dst_u8.numel() % 4 == 0, dst_u8.numel()
    n = dst_u8.numel() // 4                      # 4-byte words
    _kern[0][(SM_BLOCKS,)](src_u8_uva.view(torch.int32), dst_u8.view(torch.int32), n,
                           BLOCK=SM_WARPS * 32 * 4, num_warps=SM_WARPS)


# ---- per-layer state --------------------------------------------------------------------
class _Layer:
    def __init__(self, idx, experts):
        self.idx = idx
        self.experts = experts
        self.pairs = []                          # [(dst uint8 on GPU, src uint8 pinned host)]
        self.uva = []                            # src views through UVA (sm mode)
        self._copy_done_event = torch.cuda.Event()
        self._event_valid_for_eager = False
        self.in_capture = False


class MoEOffloader:
    """vLLM offloader interface (BaseOffloader): wrap_modules, post_init, _wait_for_layer,
    _start_prefetch, sync_prev_onload, join_after_forward."""

    def __init__(self):
        self.copy_stream = torch.cuda.Stream()
        self.layers = []
        self._keep = []                          # VMM-backed tensors and handles stay alive

    # vLLM calls this with the decoder layers while building the model
    def wrap_modules(self, modules_generator):
        mods = list(modules_generator)
        for m in mods:
            exp = next((s for s in m.modules() if hasattr(s, "w2_weight") and hasattr(s, "w13_weight")), None)
            if exp is not None:
                self._hook(_Layer(len(self.layers), exp))
        return mods

    def _hook(self, L):
        self.layers.append(L)
        exp, orig = L.experts, L.experts.forward

        def forward(*a, **kw):
            x = kw.get("hidden_states", a[0] if a else None)
            torch.ops.vllm.coordflow_moe_wait(x, L.idx)
            out = orig(*a, **kw)
            y = out[0] if isinstance(out, tuple) else out
            torch.ops.vllm.coordflow_moe_start(y, (L.idx + NB) % len(self.layers))
            return out
        exp.forward = forward

    def post_init(self):
        if not self.layers:
            return
        dev = self.layers[0].experts.w2_weight.device.index
        g = _gran(dev)
        plans, host_bytes, exp_bytes = [], 0, 0
        for L in self.layers:
            nbytes = sum(getattr(L.experts, n).numel() * getattr(L.experts, n).element_size()
                         for n in ("w2_weight", "w13_weight"))
            budget, exp_bytes = FRAC * nbytes, exp_bytes + nbytes
            plan = []
            for name in ("w2_weight", "w13_weight"):            # down-projections first
                if budget <= 0:
                    break
                w = getattr(L.experts, name)
                total = w.numel() * w.element_size()
                b = total - (total - min(total, math.ceil(budget))) // g * g   # tail starts on a VMM granule
                plan.append((name, b))
                budget -= b
                host_bytes += b
            plans.append(plan)
        # two reusable blocks per tensor name, sized to the largest tail
        tail = {}
        for L, plan in zip(self.layers, plans):
            for name, b in plan:
                tail[name] = max(tail.get(name, 0), -(-b // g) * g)
        assert len(self.layers) % NB == 0, (len(self.layers), NB)   # layer i and i+NB share a block
        blocks = {n: [_phys(sz, dev) for _ in range(NB)] for n, sz in tail.items()}
        self._keep.append(blocks)
        host = torch.empty(host_bytes, dtype=torch.uint8).pin_memory()
        self._keep.append(host)
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        host_off = 0
        for L, plan in zip(self.layers, plans):
            for name, b in plan:
                p = getattr(L.experts, name)
                w = p.data
                flat = w.contiguous().view(-1).view(torch.uint8)
                res = flat.numel() - b
                h_res = _phys(res, dev) if res else None
                parts = ([(h_res, res)] if res else []) + [(blocks[name][L.idx % NB], tail[name])]
                t = _mapped(parts, dev)
                self._keep.append((t, h_res))
                t[:res].copy_(flat[:res])
                src = host[host_off:host_off + b]
                src.copy_(flat[res:])
                host_off += b
                p.data = t[:flat.numel()].view(w.dtype).view(w.shape)   # the old storage is freed
                dst = t[res:res + b]
                L.pairs.append((dst, src))
                if MODE == "sm":
                    L.uva.append(get_accelerator_view_from_cpu_tensor(src))
        torch.cuda.synchronize()
        print(f"[coordflow-moe] {MODE}: {len(self.layers)} MoE layers, {host_bytes / 2**30:.2f} GiB "
              f"of routed experts per GPU on the host ({host_bytes / exp_bytes:.2%}, FRAC {FRAC:.1%}); per layer "
              f"{[(n, round(b / 2**20, 2)) for n, b in plans[0]]} MiB; {NB} blocks of "
              f"{[(n, s >> 20) for n, s in tail.items()]} MiB",
              flush=True)
        for i in range(min(NB, len(self.layers))):
            self._start_prefetch(i)

    # ---- the window --------------------------------------------------------------------
    def _issue(self, L):
        st = self.copy_stream
        m0 = None if torch.cuda.is_current_stream_capturing() else measure.event(st)
        with torch.cuda.stream(st):
            if MODE == "sm":
                for (dst, _), uva in zip(L.pairs, L.uva):
                    _sm_copy(dst, uva)
            else:
                for dst, src in L.pairs:
                    dst.copy_(src, non_blocking=True)
        L._copy_done_event.record(st)
        if m0 is not None:
            measure.xfer("h2d", m0, measure.event(st), sum(d.numel() for d, _ in L.pairs))

    @measure.timed("offload")
    def _start_prefetch(self, idx):
        L = self.layers[idx]
        _stats["loads"] += 1
        _stats["bytes"] += sum(d.numel() for d, _ in L.pairs)
        fork = torch.cuda.Event()
        fork.record(torch.cuda.current_stream())     # block idx % 2 is free: its last MoE is done
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            _stats["cap_starts"] += 1
        if MODE == "pace" and not capturing:
            import coordflow_expertpace as ep
            ep.pacer.copy_stream = self.copy_stream
            self.copy_stream.wait_event(fork)
            ep.pacer.q.append(ep._Job(L, list(L.pairs), gaps=2 * (NB - 1)))   # two collectives per layer ahead
            L.in_capture = False
            return
        self.copy_stream.wait_event(fork)
        self._issue(L)
        L.in_capture = capturing
        L._event_valid_for_eager = not capturing

    @measure.timed("offload")
    def _wait_for_layer(self, idx):
        L = self.layers[idx]
        cur = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            if L.in_capture:
                cur.wait_event(L._copy_done_event)
                L.in_capture = False
                _stats["cap_waits"] += 1
            else:
                _stats["cap_skips"] += 1
            return
        if MODE == "pace":
            import coordflow_expertpace as ep
            ep.pacer.flush_for(L)
        _stats["waits"] += 1
        if DEBUG and _stats["waits"] % 4800 == 0 and torch.distributed.get_rank() == 0:
            extra = ""
            if MODE == "pace":
                import coordflow_expertpace as ep
                extra = f" pacer {ep._stats}"
            print(f"[coordflow-moe] eager {_stats}{extra}", flush=True)
        m0 = measure.event(cur)                       # the MoE waits for its experts
        if L._event_valid_for_eager:
            cur.wait_event(L._copy_done_event)
        else:
            cur.wait_stream(self.copy_stream)
        measure.wait("h2d", m0, measure.event(cur))

    def sync_prev_onload(self):
        if MODE == "pace":
            import coordflow_expertpace as ep
            ep.pacer.flush_all(wait=False)
        torch.cuda.current_stream().wait_stream(self.copy_stream)

    def join_after_forward(self):
        _stats["joins"] += 1
        if DEBUG and torch.distributed.get_rank() == 0:
            print(f"[coordflow-moe] join #{_stats['joins']} capturing={torch.cuda.is_current_stream_capturing()} {_stats}", flush=True)
        for L in self.layers:
            if L.in_capture:
                torch.cuda.current_stream().wait_event(L._copy_done_event)
                L.in_capture = False


_off = [None]


def _register_ops():
    from vllm.utils.torch_utils import direct_register_custom_op

    def wait_impl(x: torch.Tensor, layer_idx: int) -> None:
        _off[0]._wait_for_layer(layer_idx)

    def start_impl(y: torch.Tensor, layer_idx: int) -> None:
        _off[0]._start_prefetch(layer_idx)

    def wait_fake(x: torch.Tensor, layer_idx: int) -> None:
        return

    def start_fake(y: torch.Tensor, layer_idx: int) -> None:
        return
    direct_register_custom_op(op_name="coordflow_moe_wait", op_func=wait_impl,
                              mutates_args=["x"], fake_impl=wait_fake)
    direct_register_custom_op(op_name="coordflow_moe_start", op_func=start_impl,
                              mutates_args=["y"], fake_impl=start_fake)


def install_runner(gmr):
    """vllm.v1.worker.gpu_model_runner: our offloader instead of vLLM's."""
    if not ON:
        return
    from vllm.model_executor.offloader.base import BaseOffloader
    _register_ops()
    cls = type("CoordFlowMoEOffloader", (MoEOffloader, BaseOffloader), {})

    def create_offloader(cfg):
        _off[0] = cls()
        return _off[0]
    gmr.create_offloader = create_offloader
    print(f"[coordflow-moe] FluxMoE placement, transfer={MODE}", flush=True)


def install_prefetch_measure(module):
    """COORDFLOW_MEASURE, vLLM-O (vllm.model_executor.offloader.prefetch): its copies (bytes, busy),
    the forward's waits for them, and the host cost of both. The copy stream first waits for the
    compute stream, as vLLM's own fork event makes it do, so the clock starts at the copies."""
    if not measure.ON:
        return
    mo, po = module._ModuleOffloader, module.PrefetchOffloader
    start = mo.start_onload_to_static

    def start_onload_to_static(self):
        if torch.cuda.is_current_stream_capturing():
            return start(self)
        with measure.cpu("offload"):
            self.copy_stream.wait_stream(torch.cuda.current_stream())
            m0 = measure.event(self.copy_stream)
            out = start(self)
            n = sum(o._cpu_storage.numel() * o._cpu_storage.element_size()
                    for o in self._param_offloaders.values() if o._cpu_storage is not None)
            measure.xfer("h2d", m0, measure.event(self.copy_stream), n)
        return out
    mo.start_onload_to_static = start_onload_to_static
    wait = po._wait_for_layer

    def _wait_for_layer(self, layer_idx):
        if torch.cuda.is_current_stream_capturing():
            return wait(self, layer_idx)
        with measure.cpu("offload"):
            m0 = measure.event()
            out = wait(self, layer_idx)
            measure.wait("h2d", m0, measure.event())
        return out
    po._wait_for_layer = _wait_for_layer
    print("[coordflow-measure] vLLM-O prefetch offload measured", flush=True)
