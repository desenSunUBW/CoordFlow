"""Post-import patches for every Python process of an SGLang server (schedulers
are spawned processes, so a monkeypatch in the launcher would not reach them).
Active only when one of _SWITCHES is set; see coordflow_sgl.py (KV), coordflow_dit.py and
coordflow_ulysses.py (diffusion)."""
import os
import sys

_SWITCHES = ("COORDFLOW_SGL", "COORDFLOW_DIT", "COORDFLOW_DIT_BATCH_ANY", "COORDFLOW_ULYSSES", "COORDFLOW_DIT_TIMING",
             "COORDFLOW_LTX_NO_LORA", "COORDFLOW_LTX_STAGE2_LIKE", "COORDFLOW_MEASURE", "COORDFLOW_SGL_TRACE")
if any(os.environ.get(k) for k in _SWITCHES):
    import importlib.abc
    import importlib.util

    def _transfer(module):
        import coordflow_sgl
        coordflow_sgl.install_transfer(module)
        import coordflow_trace                      # COORDFLOW_SGL_TRACE: wraps whatever is installed
        coordflow_trace.install_transfer(module)

    def _parallel_state(module):
        import coordflow_sgl
        coordflow_sgl.install_collectives(module)
        import coordflow_trace
        coordflow_trace.install_collectives(module)

    def _runner(module):
        import coordflow_sgl
        coordflow_sgl.install_runner(module)
        import coordflow_trace
        coordflow_trace.install_runner(module)

    def _dit_offload(module):
        import coordflow_dit
        coordflow_dit.install_offload(module)
        coordflow_dit.install_timing(module)
        coordflow_dit.install_lookahead(module)

    def _dit_usp(module):
        import coordflow_dit
        coordflow_dit.install_usp(module)

    def _dit_group(module):
        import coordflow_dit
        coordflow_dit.install_group(module)

    def _dit_ipc(module):
        import coordflow_dit
        coordflow_dit.install_ipc(module)

    def _dit_admission(module):
        import coordflow_dit
        coordflow_dit.install_admission(module)

    def _dit_scheduler(module):
        import coordflow_dit
        coordflow_dit.install_scheduler(module)

    def _ulysses(module):
        import coordflow_ulysses
        coordflow_ulysses.install(module)
        import coordflow_dit
        coordflow_dit.install_timing_attn(module)

    def _counter(module):
        import coordflow_sgl
        coordflow_sgl.install_counter(module)
        import coordflow_trace
        coordflow_trace.install_counter(module)

    def _ltx_pipeline(module):
        # COORDFLOW_LTX_NO_LORA=1: skip the stage-2 distilled-LoRA switch. With layerwise
        # offload SGLang first loads every layer onto the GPU to apply it (OOM for the 22B
        # DiT on 48 GB). A merged LoRA leaves every matmul's shape unchanged, so the
        # per-step time of stage 2 is the same; only the output differs.
        if os.environ.get("COORDFLOW_LTX_NO_LORA") != "1":
            return
        n = 0
        for v in list(vars(module).values()):
            if isinstance(v, type) and hasattr(v, "should_skip_ltx2_lora_switch_stage"):
                v.should_skip_ltx2_lora_switch_stage = lambda self: True
                n += 1
        print(f"[coordflow-ltx] stage-2 distilled LoRA switch skipped ({n} classes)", flush=True)

    def _ltx_denoise(module):
        # COORDFLOW_LTX_STAGE2_LIKE=1: a one-stage LTX-2.3 run at stage-2 resolution with stage 2's
        # per-step work: no multi-guider passes (CFG/STG/modality), one DiT forward per step.
        if os.environ.get("COORDFLOW_LTX_STAGE2_LIKE") != "1":
            return
        n = 0
        for v in list(vars(module).values()):
            if isinstance(v, type) and hasattr(v, "_get_ltx2_stage1_guider_params"):
                v._get_ltx2_stage1_guider_params = lambda self, *a, **k: None
                n += 1
        print(f"[coordflow-ltx] stage-2-like steps: one DiT forward per step ({n} classes)", flush=True)

    _PATCHES = {
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising": _ltx_denoise,
        "sglang.multimodal_gen.runtime.pipelines.ltx_2_pipeline": _ltx_pipeline,
        "sglang.srt.managers.cache_controller": _counter,
        "sglang.multimodal_gen.runtime.layers.attention.layer": _ulysses,
        "sglang.multimodal_gen.runtime.managers.scheduler": _dit_scheduler,
        "sglang.multimodal_gen.runtime.managers.dynamic_batch_admission": _dit_admission,
        "sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a": _dit_ipc,
        "sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload": _dit_offload,
        "sglang.multimodal_gen.runtime.layers.usp": _dit_usp,
        "sglang.multimodal_gen.runtime.distributed.group_coordinator": _dit_group,
        "sglang.srt.model_executor.model_runner": _runner,
        "sglang.srt.mem_cache.l2_transfer": _transfer,
        "sglang.srt.distributed.parallel_state": _parallel_state,
    }

    if os.environ.get("COORDFLOW_MEASURE") == "1":         # host CPU without spin-waits at syncs
        import torch.cuda                               # (importing coordflow imports torch anyway)
        from coordflow import measure as _measure
        _measure.install_blocking_sync(torch.cuda)

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _PATCHES.get(name)
            if patch is None:
                return None
            sys.meta_path.remove(self)              # let the normal finders resolve it
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                patch(module)
            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
