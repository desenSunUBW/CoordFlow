"""COORDFLOW_SYNC_LOAD=1: a request whose prefix comes back from the host offload
store is computed in the same engine step as its load.

vLLM's native offloading loads asynchronously: the request is parked
(WAITING_FOR_REMOTE_KVS) while its K/V is read back, and the scheduler only
learns of the finished load from that step's output -- so the request starts
one whole engine step later, whatever the transfer took. Measured with 30K-token
sessions, Qwen3-30B TP4: the read takes ~26 ms on the GPU, the request waits
0.38 s (one long prefill step) for it.

Here the scheduler is told the load is synchronous, so the request is
scheduled right away with its loaded tokens counted as computed; the worker
issues the load before the forward (start_load_kv, unchanged), and the forward
waits for the step's loads before it starts. vLLM tracks load completion for its
host store separately (worker meta completed_jobs), so only the per-request
finished_recving signal -- meant for parked requests -- is dropped.

COORDFLOW_SYNC_LOAD=layer: instead of the whole forward, each attention layer waits
for its own layer's K/V (connector.wait_for_layer_load); forwards replayed as
full CUDA graphs still wait at their start.
"""
import os

import torch

MODE = os.environ.get("COORDFLOW_SYNC_LOAD", "")
ON = MODE in ("1", "whole", "layer")
_events = []                      # load end events issued for the current step
_stats = dict(sync_requests=0, step_waits=0)
ext = {}                          # request id -> tokens it loads from the host (for ttft_trace)


class _Lenient(set):
    """A request's pending-job set from which synchronous loads were dropped:
    vLLM's later remove(load id) must not fail."""

    def remove(self, x):
        self.discard(x)


def install_scheduler(module):
    if not ON:
        return
    cls = module.OffloadingConnectorScheduler
    orig = cls.get_num_new_matched_tokens

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        n, is_async = orig(self, request, num_computed_tokens)
        if not n:
            return n, is_async
        if num_computed_tokens + n >= request.num_tokens:
            # the whole prompt is stored: nothing would be left to compute in this
            # step (vLLM's async path recomputes the last token); keep it async
            _stats["async_full_hits"] = _stats.get("async_full_hits", 0) + 1
            return n, is_async
        _stats["sync_requests"] += 1
        ext[request.request_id] = n
        return n, False
    cls.get_num_new_matched_tokens = get_num_new_matched_tokens

    # The connector finds the blocks to load as those not yet cached (no block
    # hash). On vLLM's synchronous path allocate_slots caches every block right
    # away -- including the ones still to be loaded -- so the connector would see
    # nothing to load and the forward would read stale blocks. Delay caching for
    # a request with external tokens, as the async path does; its next
    # allocation (next step) caches them, after the load has landed.
    # A preempted request may still carry its (synchronous) load job, not yet
    # acknowledged: vLLM asserts that only store jobs can be pending there, since
    # an async-loading request never runs. Flush it like a store -- its blocks
    # must not be reused before the load has landed.
    build = cls.build_connector_meta

    def build_connector_meta(self, scheduler_output):
        held, extra = {}, set()
        for rid in scheduler_output.preempted_req_ids or ():
            rs = self._req_status.get(rid)
            if rs is None or not rs.transfer_jobs:
                continue
            if not self._jobs[next(iter(rs.transfer_jobs))].is_store:
                held[rid] = rs.transfer_jobs
                extra |= set(rs.transfer_jobs)
                rs.transfer_jobs = set()
                _stats["preempted_loads"] = _stats.get("preempted_loads", 0) + 1
        try:
            meta = build(self, scheduler_output)
        finally:
            for rid, jobs in held.items():
                self._req_status[rid].transfer_jobs = jobs
        if extra:
            meta.jobs_to_flush.update(extra)
        return meta
    cls.build_connector_meta = build_connector_meta

    # vLLM also asserts, when it creates a store job, that no load is pending on the
    # request -- true for async loads, never for a request that loads and computes
    # in one step while the scheduler runs ahead of its output. A synchronous load
    # is over before anything else of the request touches the link (the forward
    # waits for it; later stores wait for that forward), so the load is dropped
    # from the request's pending set at once. Its completion bookkeeping (releasing
    # the host blocks) still runs when the worker reports it.
    after = cls.update_state_after_alloc

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        after(self, request, blocks, num_external_tokens)
        rs = self._req_status.get(request.request_id)
        if rs is None or not rs.transfer_jobs:
            return
        loads = {j for j in rs.transfer_jobs if not self._jobs[j].is_store}
        if loads:
            rs.transfer_jobs = _Lenient(rs.transfer_jobs - loads)
    cls.update_state_after_alloc = update_state_after_alloc

    from vllm.v1.core import kv_cache_manager as kvm
    alloc = kvm.KVCacheManager.allocate_slots

    def allocate_slots(self, request, num_new_tokens, *a, **kw):
        if kw.get("num_external_computed_tokens", 0) > 0:
            kw["delay_cache_blocks"] = True
        return alloc(self, request, num_new_tokens, *a, **kw)
    kvm.KVCacheManager.allocate_slots = allocate_slots
    print(f"[coordflow-sync] offload loads are synchronous ({MODE})", flush=True)


def install_worker(module):
    if not ON:
        return
    cls = module.OffloadingConnectorWorker
    orig = cls.get_finished

    def get_finished(self, finished_req_ids):
        sending, _ = orig(self, finished_req_ids)
        return sending, set()              # no request is parked on a load
    cls.get_finished = get_finished


def note_load(event):
    """A CPU->GPU transfer was issued (its end event)."""
    if ON:
        _events.append(event)


def forward_start(graph):
    """Before a forward: wait for this step's loads."""
    if not ON or not _events:
        return
    if os.environ.get("COORDFLOW_SYNC_DEBUG") == "nowait":   # negative control: do not wait
        _events.clear()
        return
    if os.environ.get("COORDFLOW_SYNC_DEBUG") == "sync":     # diagnosis: drain the whole GPU
        torch.cuda.synchronize()
        _events.clear()
        _stats["step_waits"] += 1
        return
    cur = torch.cuda.current_stream()
    for e in _events:
        cur.wait_event(e)
    _events.clear()
    _stats["step_waits"] += 1
