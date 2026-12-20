"""COORDFLOW_SGL_TRACE=dir: GPU timestamps of every KV load and every eager collective, for the
priority motivation (any S3 arm; Strata's is the one measured). TP rank 0 writes
dir/trace_<pid>.jsonl, one record per line, times in ms from one reference event:

  fwd   s, e: the model forward; mode, tok, bs
  coll  b, a: the stream reaches the collective / the collective is done; bytes, fwd
  load  issue: the scheduler issues the load (its start event is recorded then);
        start: the copy stream starts copying (after it waits for that event);
        done[l]: layer l's copies are done; bytes, tok, ctr (the LayerLoadingEvent), seq
  wait  b: the forward reaches layer l's attention, which asks for layer l's KV;
        a: it may proceed (b if the KV was already there); layer, ctr, fwd

A collective's output is read by the next kernel of its stream, so its slack is zero by
construction; a load's slack for layer l is wait.b - load.done[l].
Only the hooks' timing events are added: nothing waits for them on the host until a record's
events have all completed (query), so the arm's schedule is unchanged.
"""
import json
import os

import torch

DIR = os.environ.get("COORDFLOW_SGL_TRACE")
ON = bool(DIR)
_st = dict(ref=None, rank=None, out=None, fwd=0, seq=0, pend=[], n=0)


def _rank0():
    if _st["rank"] is None:
        import torch.distributed as dist
        if not dist.is_available() or not dist.is_initialized():
            return False
        _st["rank"] = dist.get_rank()
    return _st["rank"] == 0


def _ev(stream=None):
    e = torch.cuda.Event(enable_timing=True)
    e.record(stream) if stream is not None else e.record()
    return e


def _on():
    if not ON or torch.cuda.is_current_stream_capturing() or not _rank0():
        return False
    if _st["ref"] is None:
        _st["ref"] = _ev()
    return True


def _t(e):
    return round(_st["ref"].elapsed_time(e), 4)


def _events(rec):
    for k, v in rec.items():
        if isinstance(v, torch.cuda.Event):
            yield v
        elif k == "done":
            for _, e in v:
                yield e


def _drain(final=False):
    if not _st["pend"]:
        return
    if _st["out"] is None:
        os.makedirs(DIR, exist_ok=True)
        _st["out"] = open(os.path.join(DIR, f"trace_{os.getpid()}.jsonl"), "a")
    keep = []
    for rec in _st["pend"]:
        if not all(e.query() for e in _events(rec)):
            keep.append(rec)
            continue
        row = {}
        for k, v in rec.items():
            if isinstance(v, torch.cuda.Event):
                row[k] = _t(v)
            elif k == "done":
                row[k] = [[l, _t(e)] for l, e in v]
            else:
                row[k] = v
        _st["out"].write(json.dumps(row) + "\n")
        _st["n"] += 1
    _st["pend"] = keep
    _st["out"].flush()


def install_transfer(module):
    """sglang.srt.mem_cache.l2_transfer: wraps the (possibly already patched) h2d submit."""
    if not ON:
        return
    eng = module.L2TransferEngine
    orig = eng.submit_host_to_device

    def submit_host_to_device(self, transfers, *a, **kw):
        if not _on():
            return orig(self, transfers, *a, **kw)
        cb = kw.get("on_layer_done")
        _st["seq"] += 1
        tok = int(transfers[0].host_indices.numel()) if transfers else 0
        rec = dict(k="load", seq=_st["seq"], fwd=_st["fwd"], tok=tok,
                   bytes=tok * transfers[0].host_pool.size_per_token if transfers else 0,
                   ctr=id(getattr(cb, "__self__", None)), issue=_ev(), done=[])

        def on_layer_done(layer, _cb=cb):
            rec["done"].append((layer, _ev()))     # inside SGLang's `with stream(h2d)`: the copy stream
            if _cb is not None:
                _cb(layer)
        kw["on_layer_done"] = on_layer_done
        c = orig(self, transfers, *a, **kw)
        if getattr(c, "timing_enabled", False):
            rec["start"] = c.start_event               # recorded on the copy stream after its wait
        _st["pend"].append(rec)
        return c
    eng.submit_host_to_device = submit_host_to_device
    print(f"[coordflow-trace] KV loads traced to {DIR}", flush=True)


def install_collectives(module):
    """sglang.srt.distributed.parallel_state"""
    if not ON:
        return
    cls = module.GroupCoordinator
    names = ("all_reduce", "fused_allreduce_rmsnorm", "fused_allreduce_rmsnorm_quant_per_group",
             "reduce_scatter_tensor", "reduce_scatter", "reduce_scatterv",
             "all_gather_into_tensor", "all_gather", "all_gatherv", "all_to_all_single")
    for name in names:
        orig = getattr(cls, name, None)
        if orig is None:
            continue

        def wrapped(self, *a, _orig=orig, _name=name, **kw):
            if self.world_size <= 1 or not _on():
                return _orig(self, *a, **kw)
            x = next((v for v in list(a) + list(kw.values()) if isinstance(v, torch.Tensor)), None)
            if x is None or not x.is_cuda:
                return _orig(self, *a, **kw)
            b = _ev()
            out = _orig(self, *a, **kw)
            _st["pend"].append(dict(k="coll", name=_name, fwd=_st["fwd"],
                                    bytes=x.numel() * x.element_size(), b=b, a=_ev()))
            return out
        setattr(cls, name, wrapped)
    print("[coordflow-trace] eager collectives traced", flush=True)


def install_counter(module):
    """sglang.srt.managers.cache_controller: LayerDoneCounter.wait_until is where layer l's
    attention asks for its loaded KV."""
    if not ON:
        return
    cls = module.LayerDoneCounter
    orig = cls.wait_until

    def wait_until(self, threshold):
        if self.consumer_index < 0 or not _on():
            return orig(self, threshold)
        b = _ev()
        out = orig(self, threshold)
        _st["pend"].append(dict(k="wait", layer=int(threshold), fwd=_st["fwd"],
                                ctr=id(self.events[self.consumer_index]), b=b, a=_ev()))
        return out
    cls.wait_until = wait_until


def install_runner(module):
    """sglang.srt.model_executor.model_runner: forward boundaries, and the drain point."""
    if not ON:
        return
    cls = module.ModelRunner
    raw = cls._forward_raw

    def _forward_raw(self, forward_batch, *a, **kw):
        if not _on():
            return raw(self, forward_batch, *a, **kw)
        _st["fwd"] += 1
        s = _ev()
        out = raw(self, forward_batch, *a, **kw)
        fm = forward_batch.forward_mode
        mode = "decode" if fm.is_decode() else ("extend" if fm.is_extend() else str(fm))
        tok = (int(getattr(forward_batch, "extend_num_tokens", 0) or 0) if mode == "extend"
               else int(forward_batch.batch_size))
        _st["pend"].append(dict(k="fwd", id=_st["fwd"], mode=mode, tok=tok,
                                bs=int(forward_batch.batch_size), s=s, e=_ev()))
        if len(_st["pend"]) > 2048 or _st["fwd"] % 16 == 0:
            _drain()
        return out
    cls._forward_raw = _forward_raw
    import atexit
    atexit.register(lambda: _drain(final=True))
