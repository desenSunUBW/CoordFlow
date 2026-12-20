"""COORDFLOW_EXPERT_TRACE=1 (with COORDFLOW_LINK_TIMING=1): where vLLM's prefetch expert
offloading spends time, in forwards that run eagerly (events cannot be recorded
inside a replayed CUDA graph).

Rows added to coordflow_link's timeline:
  ecopy  one layer's host->GPU copy on the copy stream (start after its fork
         wait, end after the last parameter), with bytes
  ewait  the compute stream waiting for a layer's copy (_wait_for_layer)
"""
import os

import torch

ON = os.environ.get("COORDFLOW_EXPERT_TRACE") == "1"


def install(module):
    if not ON:
        return
    import coordflow_link
    tl = coordflow_link._tl
    if tl is None:
        print("[expert-trace] needs COORDFLOW_LINK_TIMING=1", flush=True)
        return
    mo = module._ModuleOffloader
    po = module.PrefetchOffloader
    start = mo.start_onload_to_static

    def start_onload_to_static(self):
        if torch.cuda.is_current_stream_capturing():
            return start(self)
        # same work as vLLM's, with a timing event once the fork wait is passed
        self._prefetch_in_capture = False
        fork = torch.cuda.Event()
        torch.cuda.current_stream().record_event(fork)
        self.copy_stream.wait_event(fork)
        s0 = torch.cuda.Event(enable_timing=True)
        nbytes = 0
        with torch.cuda.stream(self.copy_stream):
            s0.record(self.copy_stream)
            for name, off in self._param_offloaders.items():
                off._gpu_buffer.copy_(off._cpu_storage, non_blocking=True)
                nbytes += off._gpu_buffer.numel() * off._gpu_buffer.element_size()
            e = torch.cuda.Event(enable_timing=True)
            e.record(self.copy_stream)
        self._copy_done_event.record(self.copy_stream)
        self._event_valid_for_eager = True
        if tl.ref is None:
            tl.begin()
        tl.add("ecopy", s0, e, dict(b=nbytes, layer=self.layer_idx))
    mo.start_onload_to_static = start_onload_to_static

    wait = po._wait_for_layer

    def _wait_for_layer(self, layer_idx):
        if torch.cuda.is_current_stream_capturing():
            return wait(self, layer_idx)
        s0 = tl.begin()
        out = wait(self, layer_idx)
        tl.add("ewait", s0, tl._ev(), dict(layer=layer_idx,
                                           valid=bool(self.module_offloaders[layer_idx]._event_valid_for_eager)))
        return out
    po._wait_for_layer = _wait_for_layer
    print("[expert-trace] timing expert prefetch copies and waits (eager forwards)", flush=True)
