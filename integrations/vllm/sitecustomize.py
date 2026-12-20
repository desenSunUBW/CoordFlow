"""Post-import patches for every Python process of a vLLM server (engine
cores and workers are spawned processes, so a plain monkeypatch in the
launcher would not reach them). Active only when COORDFLOW_VLLM_MODE is set.

* vllm...fused_moe.modular_kernel: install the CoordFlow MoE exchange
  (coordflow_vllm.install; a no-op path in mode "vllm").
* vllm.v1.worker.gpu_model_runner: step timing when COORDFLOW_PROFILE_DIR is set.
* vllm.distributed.eplb.eplb_state: cap EPLB rearrangements (COORDFLOW_EPLB_MAX_REARRANGE),
  move expert weights with CoordFlow (COORDFLOW_EPLB_XFER=ce), trace transfers (COORDFLOW_EPLB_TRACE).
* vllm.v1.core.sched.scheduler: cost-aware prefill chunk sizes (COORDFLOW_CHUNK_MS).
* vllm.v1.worker.gpu_worker: COORDFLOW_NUMA_AFFINITY=1 pins each worker to its GPU's NUMA node.
* prometheus_fastapi_instrumentator.routing: with fastapi >= 0.137 included
  routers have no ``.path`` and every request fails with a 500; fall back to
  the raw request path for the metrics label. Affects metrics names only.
"""
import os
import sys

if (os.environ.get("COORDFLOW_CP") == "1" or os.environ.get("COORDFLOW_MOE_OFFLOAD")
        or os.environ.get("COORDFLOW_TPEP") == "1"):
    # these patch code that torch.compile traces (attention, the MoE hooks, the MoE runner's
    # all-reduce): vLLM's compile cache is keyed on the model's source files, so a cached graph
    # would silently be the unpatched one
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

if os.environ.get("COORDFLOW_VLLM_MODE"):
    import importlib.abc
    import importlib.util

    def _patch_moe(module):
        import coordflow_vllm
        coordflow_vllm.install()

    def _patch_routing(module):
        orig = module.get_route_name

        def get_route_name(request):
            try:
                return orig(request)
            except AttributeError:
                return request.scope.get("path")
        module.get_route_name = get_route_name

    def _patch_runner(module):
        import coordflow_vllm
        coordflow_vllm.install_runner(module)
        import coordflow_cp
        coordflow_cp.install_runner(module)
        import coordflow_link
        coordflow_link.install_runner(module)
        import coordflow_layerload
        coordflow_layerload.install_runner(module)
        import coordflow_moeoffload
        coordflow_moeoffload.install_runner(module)

    def _patch_attn(module):
        import coordflow_cp
        coordflow_cp.install_attn(module)

    def _patch_offload(module):
        import coordflow_link
        coordflow_link.install_offload(module)

    def _patch_parallel_state(module):
        import coordflow_link
        coordflow_link.install_collectives(module)

    def _patch_offload_sched(module):
        import coordflow_syncload
        coordflow_syncload.install_scheduler(module)

    def _patch_offload_worker(module):
        import coordflow_syncload
        coordflow_syncload.install_worker(module)
        import coordflow_layerload
        coordflow_layerload.install_worker(module)

    def _patch_offload_connector(module):
        import coordflow_layerload
        coordflow_layerload.install_connector(module)

    def _patch_prefetch(module):
        import expert_trace
        expert_trace.install(module)
        import coordflow_expertpace
        coordflow_expertpace.install(module)
        import coordflow_moeoffload
        coordflow_moeoffload.install_prefetch_measure(module)

    def _patch_moe_runner(module):
        import coordflow_vllm
        coordflow_vllm.install_moe_runner(module)

    def _patch_qwen3(module):
        import coordflow_cp
        coordflow_cp.install_model(module)

    def _patch_olmoe(module):
        import olmoe_eplb
        olmoe_eplb.install(module)

    def _trace_eplb(module):
        """COORDFLOW_EPLB_TRACE=1: for every real rearrangement, log per rank the
        experts and bytes it must receive from other ranks, the time of the
        weight transfer alone, and of the whole rearrangement (incl. policy)."""
        import time
        import torch
        orig_xfer = module.rearrange_expert_weights_inplace

        def xfer(old, new, expert_weights, expert_buffer, ep_group, communicator,
                 is_profile=False, *a, **kw):
            if is_profile:
                return orig_xfer(old, new, expert_weights, expert_buffer, ep_group,
                                 communicator, is_profile, *a, **kw)
            r, G = ep_group.rank(), ep_group.size()
            o, n_ = old.cpu(), new.cpu()
            per = o.shape[1] // G
            recv = 0
            nbytes = 0
            for l in range(o.shape[0]):
                have = set(o[l, r * per:(r + 1) * per].tolist())
                need = set(n_[l, r * per:(r + 1) * per].tolist())
                k = len(need - have)                      # experts this rank receives
                slot = sum(w[0].numel() * w.element_size() for w in expert_weights[l])
                recv += k
                nbytes += k * slot
            torch.cuda.synchronize()
            from coordflow import measure
            m0 = measure.event()
            t0 = time.perf_counter()
            with measure.cpu("mig"):
                out = orig_xfer(old, new, expert_weights, expert_buffer, ep_group,
                                communicator, is_profile, *a, **kw)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            measure.xfer("mig", m0, measure.event(), nbytes)
            print(f"[coordflow-eplb] rank={r} layers={o.shape[0]} recv_experts={recv} "
                  f"recv_GB={nbytes / 1e9:.3f} transfer_s={dt:.3f} "
                  f"GBps={nbytes / 1e9 / dt:.2f}", flush=True)
            return out
        module.rearrange_expert_weights_inplace = xfer

        cls = module.EplbState
        orig_re = cls.rearrange

        def rearrange(self, *a, **kw):
            torch.cuda.synchronize()
            from coordflow import measure
            m0 = measure.event()
            t0 = time.perf_counter()
            out = orig_re(self, *a, **kw)
            torch.cuda.synchronize()
            prof = kw.get("is_profile") or (a and a[0] is True)
            if not prof:
                measure.wait("mig", m0, measure.event())   # serving stops for the whole of it
            print(f"[coordflow-eplb] whole rearrange{' (profile)' if prof else ''} "
                  f"{time.perf_counter() - t0:.3f} s", flush=True)
            return out
        cls.rearrange = rearrange

    def _patch_eplb(module):
        """COORDFLOW_EPLB_MAX_REARRANGE=n: after n real (non-profile) rearrangements
        the expert layout is frozen, so a short benchmark measures EPLB's
        steady state instead of its multi-second reshuffles. Every rank makes
        the same calls in the same order, so all ranks freeze together.
        COORDFLOW_EPLB_ARM_FILE=path: rearrangements are skipped until that file
        exists (the benchmark creates it when its measured run starts; EPLB's
        step counter also counts idle DP ranks' dummy steps, so a step count
        alone lands in the warm-up). The ranks agree by an all-reduce."""
        if os.environ.get("COORDFLOW_EPLB_XFER") == "ce":    # before tracing, so the trace times it
            import coordflow_vllm
            module.rearrange_expert_weights_inplace = coordflow_vllm.eplb_xfer_ce(
                module.rearrange_expert_weights_inplace)
            print("[coordflow-vllm] EPLB weight transfer: CoordFlow copy engine", flush=True)
        elif os.environ.get("COORDFLOW_EPLB_XFER") == "online":
            import coordflow_vllm
            coordflow_vllm.eplb_online(module)
            print("[coordflow-vllm] EPLB weight transfer: CoordFlow, online (server keeps running)",
                  flush=True)
        if os.environ.get("COORDFLOW_EPLB_TRACE"):
            _trace_eplb(module)
        cap = os.environ.get("COORDFLOW_EPLB_MAX_REARRANGE")
        arm = os.environ.get("COORDFLOW_EPLB_ARM_FILE")
        if cap is None and arm is None:
            return
        cap = int(cap) if cap is not None else 1 << 30
        cls = module.EplbState
        orig = cls.rearrange

        def armed():
            import torch
            import torch.distributed as dist
            from vllm.distributed import get_ep_group
            t = torch.tensor([int(os.path.exists(arm))])
            dist.all_reduce(t, op=dist.ReduceOp.MIN, group=get_ep_group().cpu_group)
            return bool(t.item())

        def rearrange(self, *a, **kw):
            if kw.get("is_profile") or (a and a[0] is True):
                return orig(self, *a, **kw)
            if arm and not armed():
                return None
            n = getattr(self, "_coordflow_rearranges", 0)
            if n >= cap:
                return None
            self._coordflow_rearranges = n + 1
            print(f"[coordflow-vllm] EPLB rearrangement {n + 1}/{cap}", flush=True)
            return orig(self, *a, **kw)
        cls.rearrange = rearrange

    def _patch_scheduler(module):
        """COORDFLOW_CHUNK_MS=T: cost-aware prefill chunks. A chunk of c tokens that
        continues a prompt at position p costs about c * (a0 + b * (p + c / 2)) ms of
        attention, so equal-sized chunks make the DP rank with the longest context
        the slow one and, under EP, every other rank waits for it at each MoE layer.
        Each step's token budget is set so that the chunk of the request being
        prefilled costs T ms wherever it is in its prompt.
        COORDFLOW_CHUNK_A0 / COORDFLOW_CHUNK_B: the model's fitted constants (ms/token and
        ms/token per token of context)."""
        import ttft_trace
        ttft_trace.install(module)
        T = os.environ.get("COORDFLOW_CHUNK_MS")
        if not T:
            return
        T = float(T)
        a0 = float(os.environ.get("COORDFLOW_CHUNK_A0", "0.0131"))
        b = float(os.environ.get("COORDFLOW_CHUNK_B", "4.09e-6"))
        cls = module.Scheduler
        orig = cls.schedule

        def budget(pos, ms=T):
            if ms <= 0:
                return 0
            A, B = b / 2, a0 + b * pos
            return int(((B * B + 4 * A * ms) ** 0.5 - B) / (2 * A))

        def cost(c, pos):
            return c * (a0 + b * (pos + c / 2))

        def schedule(self, *a, **kw):
            full = self.max_num_scheduled_tokens
            head = None
            for q in (self.running, self.waiting, self.skipped_waiting):
                for r in q:
                    if r.num_computed_tokens < r.num_prompt_tokens:
                        head = r
                        break
                if head is not None:
                    break
            if head is None:
                return orig(self, *a, **kw)
            pos = head.num_computed_tokens
            rem = head.num_prompt_tokens - pos
            c = budget(pos)
            if rem < c:        # the prompt ends inside this step: spend what is left of the
                c = rem + budget(0, T - cost(rem, pos))    # target on the next prompt's start
            c = max(1024, min(full, c // 16 * 16))
            self.max_num_scheduled_tokens = c
            try:
                return orig(self, *a, **kw)
            finally:
                self.max_num_scheduled_tokens = full
        cls.schedule = schedule
        print(f"[coordflow-vllm] cost-aware prefill chunks: target {T:.0f} ms, chunk at "
              f"0/8K/16K/24K = {[budget(p) for p in (0, 8192, 16384, 24576)]}", flush=True)

    def _cpulist(text):
        cpus = set()
        for part in text.strip().split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        return cpus

    def _patch_gpu_worker(module):
        # COORDFLOW_NUMA_AFFINITY=1: once the device is set, pin every thread of the worker to the CPUs
        # of its GPU's NUMA node, so host memory allocated afterwards (the model load's pinned expert
        # and KV pools) lands on the GPU's socket by first touch. vLLM's --numa-bind does this with
        # memory policies, which a container without CAP_SYS_NICE may not set; CPU affinity it may.
        if os.environ.get("COORDFLOW_NUMA_AFFINITY") != "1":
            return
        orig = module.Worker.init_device

        def init_device(self, *a, **kw):
            out = orig(self, *a, **kw)
            import torch
            dev = torch.cuda.current_device()
            p = torch.cuda.get_device_properties(dev)
            bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
            with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
                node = int(f.read())
            if node >= 0:
                with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
                    cpus = _cpulist(f.read())
                for tid in os.listdir("/proc/self/task"):
                    try:
                        os.sched_setaffinity(int(tid), cpus)
                    except OSError:
                        pass
                print(f"[coordflow-numa] pid {os.getpid()} cuda:{dev} ({bus}) pinned to node {node}",
                      flush=True)
            return out
        module.Worker.init_device = init_device
        orig_load = module.Worker.load_model

        def load_model(self, *a, **kw):
            # The weights are on the GPU now; their page cache is not needed, and on a two-socket box it
            # fills this socket's memory, so host buffers allocated next (staging, offloaded experts)
            # would land on the other socket (zone_reclaim_mode=0 falls back instead of reclaiming).
            out = orig_load(self, *a, **kw)
            root = getattr(getattr(self, "model_config", None), "model", None)
            if root and os.path.isdir(root):
                for dp, _, fs in os.walk(root):
                    for f in fs:
                        try:
                            fd = os.open(os.path.join(dp, f), os.O_RDONLY)
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            os.close(fd)
                        except OSError:
                            pass
                print(f"[coordflow-numa] pid {os.getpid()}: dropped the page cache of {root}", flush=True)
            return out
        module.Worker.load_model = load_model

    _TARGETS = {
        "vllm.v1.worker.gpu_worker": _patch_gpu_worker,
        "vllm.v1.core.sched.scheduler": _patch_scheduler,
        "vllm.distributed.eplb.eplb_state": _patch_eplb,
        "vllm.model_executor.layers.fused_moe.modular_kernel": _patch_moe,
        "vllm.model_executor.layers.fused_moe.runner.moe_runner": _patch_moe_runner,
        "vllm.v1.worker.gpu_model_runner": _patch_runner,
        "vllm.v1.attention.backends.flash_attn": _patch_attn,
        "vllm.model_executor.models.qwen3_moe": _patch_qwen3,
        "vllm.model_executor.models.gpt_oss": _patch_qwen3,
        "vllm.model_executor.models.olmoe": _patch_olmoe,
        "vllm.v1.kv_offload.cpu.gpu_worker": _patch_offload,
        "vllm.distributed.parallel_state": _patch_parallel_state,
        "vllm.model_executor.offloader.prefetch": _patch_prefetch,
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler": _patch_offload_sched,
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker": _patch_offload_worker,
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector": _patch_offload_connector,
        "prometheus_fastapi_instrumentator.routing": _patch_routing,
    }

    if os.environ.get("COORDFLOW_MEASURE") == "1":         # host CPU without spin-waits at syncs
        import torch.cuda                               # (importing coordflow imports torch anyway)
        from coordflow import measure as _measure
        _measure.install_blocking_sync(torch.cuda)

    if os.environ.get("COORDFLOW_ALLOW_PTRACE") == "1":    # diagnostics: py-spy dump --pid from any process of
        import ctypes                                   # this user (yama ptrace_scope=1 allows only parents)
        ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1 & (2**64 - 1)), 0, 0, 0)   # PR_SET_PTRACER_ANY

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _TARGETS.pop(name, None)
            if patch is None:
                return None
            sys.meta_path.remove(self)              # let the normal finders resolve it
            try:
                spec = importlib.util.find_spec(name)
            finally:
                if _TARGETS:
                    sys.meta_path.insert(0, self)
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                patch(module)
            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
