"""CoordFlow's link scheduling inside SGLang's hierarchical KV cache (HiCache).

SGLang -- with Strata's GPU-assisted I/O (--hicache-io-backend kernel, page_first host layout)
-- moves KV between the GPU and pinned host memory on two streams of its own: loads layer by
layer when a request's prefix comes back, write-through backups after prefill. Neither knows
about the tensor-parallel collectives that share the GPU's PCIe link.

COORDFLOW_SGL=layerpace  ours (use with --hicache-io-backend direct --hicache-mem-layout layer_first):
    * loads issued in order and sliced into the link's idle periods (_Loader): a light forward --
      its collectives move fewer bytes (tokens x hidden row x 2 per layer) than the loads queued
      for it -- leaves the link to the loads, so every queued load goes at its start, at full
      speed; in a heavy one (prefill chunks without CUDA graphs) the gap after each collective is
      measured and the next FILL x gap x bandwidth bytes of the queued loads -- down to page runs
      inside a layer -- are released after it, so the next collective barely waits for them; when layer l's
      attention asks for its KV (LayerDoneCounter.wait_until) whatever of layers <= l is still
      queued goes at once; without eager collectives, k layers per attention instead
      (k = FILL x measured layer period x bandwidth);
    * every host transfer leases its direction of the link (the event after its copies); each
      eagerly run collective of a heavy forward waits for the leases in flight, so it never shares
      the link with this GPU's host transfers; those of a light forward, and any collective under
      one load piece (COORDFLOW_SGL_LIGHT_BYTES), share it (waiting would cost more than it saves);
    * write-through stores deferred (COORDFLOW_SGL_STORE_DEFER, default on): under the overlap
      scheduler a backup is issued after the next forward is launched; its stream first waits
      for that forward, so it runs in the gap before the one after, whose collectives wait;
    * COORDFLOW_SGL_CE=1: each layer's loads (and a batch's stores) as one cudaMemcpyBatchAsync
      over the page runs, on the copy engine (coordflow_cebatch).
    Ablation switches: COORDFLOW_SGL_PACE=0 -- no pacing: every layer of a load is issued when
    SGLang submits it (its own timing), pair with COORDFLOW_SGL_STORE_DEFER=0;
    COORDFLOW_SGL_LOAD=shared / COORDFLOW_SGL_STORE=shared -- collectives no longer wait for loads /
    stores (no exclusion).
COORDFLOW_SGL=local      ablation: leases and deferred stores only; loads as SGLang issues them,
    and the forward stream waits for this GPU's loads in flight at every forward start.
COORDFLOW_SGL=count      no scheduling: the hooks only count and time transfers (baseline arms).
COORDFLOW_SGL_FWDTIME=1  per-forward GPU time, mode and token counts to COORDFLOW_SGL_FWDTIME_DIR.

Only stream dependencies and the copy calls change; the data path is SGLang's.
"""
import os

import numpy as np
import torch

from coordflow import measure

MODE = os.environ.get("COORDFLOW_SGL", "")
ON = MODE in ("local", "layerpace")
LAYERPACE = MODE == "layerpace"
COUNT = MODE in ("local", "layerpace", "count")            # count: hooks only count transfers, no gating
LOAD = os.environ.get("COORDFLOW_SGL_LOAD", "exclusive") == "exclusive"
STORE = os.environ.get("COORDFLOW_SGL_STORE", "exclusive") == "exclusive"
DEFER = os.environ.get("COORDFLOW_SGL_STORE_DEFER", "1") == "1"
PACE = os.environ.get("COORDFLOW_SGL_PACE", "1") == "1"
LIGHT = int(os.environ.get("COORDFLOW_SGL_LIGHT_BYTES", str(1 << 20)))   # smaller collectives share the link
IN, OUT = 0, 1
_fwd = None                                    # stream the eager collectives run on
_lease = {IN: None, OUT: None}
FWD_STORE = os.environ.get("COORDFLOW_SGL_FWD_STORE", "0") == "1"
EVERY = int(os.environ.get("COORDFLOW_SGL_PRINT_EVERY", "10"))
TIMEP = os.environ.get("COORDFLOW_SGL_TIMEP", "1") == "1"     # time every released batch of layers
_pieces = []
_pt = [0, 0.0]                                            # bytes, busy ms of released batches


def _piece_timing():
    while _pieces and _pieces[0][1].query():
        a, b, nb = _pieces.pop(0)
        _pt[0] += nb
        _pt[1] += a.elapsed_time(b)
    if not _pt[1]:
        return ""
    return f" paced loads: {_pt[0] / 2**30:.0f} GiB at {_pt[0] / 1e9 / (_pt[1] / 1e3):.1f} GB/s while copying"


_n = dict(load=0, store=0, colls=0, waits_in=0, waits_out=0, fwds=0, fwd_waits=0,
          ce_jobs=0, ce_runs=0, ce_copies=0, ce_store_copies=0,
          load_tok=0, store_tok=0, lp_jobs=0, lp_layers=0, lp_releases=0, lp_deadline_layers=0,
          lp_flush_all=0, lp_fwd_end_flush=0, lp_gap_releases=0, lp_split_layers=0,
          colls_light=0, lp_light_flush=0, lp_stale_flush=0)
# per-transfer GPU timing from the completions' timing events: [pending], totals
_tm = {"load": [[], 0, 0.0, None, None], "store": [[], 0, 0.0, None, None]}   # pending, bytes, busy ms, first, last


def _note(kind, c, nbytes):
    if not getattr(c, "timing_enabled", False):
        return
    if not (LAYERPACE and kind == "load"):         # ours' loads: per released piece (_Loader._issue)
        measure.xfer("h2d" if kind == "load" else "d2h", c.start_event, c.finish_event, nbytes)
    t = _tm[kind]
    t[0].append((c.start_event, c.finish_event, nbytes))
    while t[0] and t[0][0][1].query() and (not isinstance(t[0][0][0], _LateEvent) or t[0][0][0].done):
        s, e, b = t[0].pop(0)
        s = s.ev if isinstance(s, _LateEvent) else s
        e = e.ev if isinstance(e, _LateEvent) else e
        t[1] += b
        t[2] += s.elapsed_time(e)
        if t[3] is None:
            t[3] = s
        t[4] = e


def _timing(kind):
    t = _tm[kind]
    if not t[2] or t[3] is None:
        return ""
    span = t[3].elapsed_time(t[4])
    return (f" {kind}: {t[1] / 2**30:.0f} GiB at {t[1] / 1e9 / (t[2] / 1e3):.1f} GB/s while running, "
            f"link busy {100 * t[2] / max(span, 1e-9):.1f}% of {span / 1e3:.0f} s")


def _report(kind):
    if _n[kind] in (1, 5) or _n[kind] % EVERY == 0:
        g = loader.gap
        gaps = (f" link gaps after collectives: {len(g)} positions, mean {sum(g.values()) / len(g):.2f} ms, "
                f"first {[round(g[p], 2) for p in sorted(g)[:4]]}") if g else ""
        print(f"[coordflow-sgl] {kind} #{_n[kind]}: {_n}{_timing('load')}{_timing('store')}{_piece_timing()}{gaps}",
              flush=True)


def install_transfer(module):
    """sglang.srt.mem_cache.l2_transfer"""
    if not COUNT:
        return
    eng = module.L2TransferEngine
    d2h, h2d = eng.submit_device_to_host, eng.submit_host_to_device

    def _ce_store(self, transfers):
        import numpy as np
        import coordflow_cebatch
        start = self._start_event(None)
        a0, a1, timing = module.make_timing_event_pair()
        st = self.device_to_host_stream
        with torch.cuda.stream(st):
            start.wait(st)
            a0.record()
            dsts, srcs, sizes = [], [], []
            for t in transfers:
                h0, d0, nb = _run_arrays(t)
                hp, dp = t.host_pool, t.device_pool
                for lid in range(dp.layer_num if hasattr(dp, "layer_num") else hp.layer_num):
                    hl = hp._host_layer_index(lid) if getattr(hp, "device_pool", None) is not None else lid
                    for hb, db in ((hp.k_buffer[hl], dp.k_buffer[lid]), (hp.v_buffer[hl], dp.v_buffer[lid])):
                        dsts.append(hb.data_ptr() + h0)
                        srcs.append(db.data_ptr() + d0)
                        sizes.append(nb)
            if dsts:
                coordflow_cebatch.copy(np.concatenate(dsts), np.concatenate(srcs), np.concatenate(sizes), st)
                _n["ce_store_copies"] += sum(len(x) for x in sizes)
            a1.record()
            self._record_stream(transfers, st)
        return module.TransferCompletion(a0, a1, timing)

    def submit_device_to_host(self, transfers, *a, **kw):
        if ON and DEFER and _fwd is not None:
            ev = torch.cuda.Event()
            ev.record(_fwd)                    # work already launched on the forward stream
            self.device_to_host_stream.wait_event(ev)
        if CE and transfers and transfers[0].host_pool.layout == "layer_first" and \
                not torch.cuda.is_current_stream_capturing():
            c = _ce_store(self, transfers)
        else:
            c = d2h(self, transfers, *a, **kw)
        _n["store"] += 1
        _n["store_tok"] += int(transfers[0].host_indices.numel()) if transfers else 0
        _note("store", c, int(transfers[0].host_indices.numel()) * transfers[0].host_pool.size_per_token
              if transfers else 0)
        if ON and STORE:
            _lease[OUT] = c.finish_event       # recorded on the d2h stream after the copies
        _report("store")
        return c

    def submit_host_to_device(self, transfers, *a, **kw):
        if LAYERPACE and not torch.cuda.is_current_stream_capturing():
            start = self._start_event(kw.get("start_event"))
            job = loader.submit(self, transfers, kw["layer_num"], start, kw.get("on_layer_done"))
            if not PACE:                       # SGLang's own timing: all layers at submit
                loader._issue(job, job["n"] - 1)
            c = module.TransferCompletion(job["s"], job["f"], True)
            _n["load"] += 1
            _n["load_tok"] += int(transfers[0].host_indices.numel()) if transfers else 0
            _note("load", c, int(transfers[0].host_indices.numel()) * transfers[0].host_pool.size_per_token
                  if transfers else 0)
            _report("load")
            return c
        c = h2d(self, transfers, *a, **kw)
        _n["load"] += 1
        _n["load_tok"] += int(transfers[0].host_indices.numel()) if transfers else 0
        _note("load", c, int(transfers[0].host_indices.numel()) * transfers[0].host_pool.size_per_token
              if transfers else 0)
        if ON and LOAD:
            _lease[IN] = c.finish_event
        _report("load")
        return c
    eng.submit_device_to_host = measure.timed("kv")(submit_device_to_host)   # host cost: ours or SGLang's
    eng.submit_host_to_device = measure.timed("kv")(submit_host_to_device)
    print(f"[coordflow-sgl] HiCache transfers lease the link (load "
          f"{'exclusive' if LOAD else 'shared'}, store {'exclusive' if STORE else 'shared'}"
          f"{', deferred behind the launched forward' if DEFER else ''})",
          flush=True)


class _LateEvent:
    """A completion event recorded only once the copies it closes have been issued.
    Until then query() is False, so SGLang does not release a host page whose copy
    is still queued with us."""

    def __init__(self):
        self.ev = torch.cuda.Event(enable_timing=True)
        self.done = False

    def record(self, stream=None):
        self.ev.record(stream) if stream is not None else self.ev.record()
        self.done = True

    def query(self):
        return self.done and self.ev.query()

    def synchronize(self):
        if not self.done:
            loader.flush_all()
        self.ev.synchronize()

    def wait(self, stream=None):
        if not self.done:
            loader.flush_all()
        (stream or torch.cuda.current_stream()).wait_event(self.ev)

    def elapsed_time(self, other):
        return self.ev.elapsed_time(other.ev if isinstance(other, _LateEvent) else other)


CE = os.environ.get("COORDFLOW_SGL_CE") == "1"     # merged copy-engine loads (needs --hicache-io-backend direct, layer_first)
MAX_RUNS = int(os.environ.get("COORDFLOW_SGL_CE_MAX_RUNS", "512"))


def _runs(host_idx, dev_idx):
    """Maximal stretches where host and device token indices both advance by one:
    [(host_start, dev_start, n)]."""
    import numpy as np
    h = host_idx.cpu().numpy().astype(np.int64)
    d = dev_idx.cpu().numpy().astype(np.int64)
    if h.size == 0:
        return []
    brk = np.nonzero((np.diff(h) != 1) | (np.diff(d) != 1))[0] + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk, [h.size]])
    return [(int(h[a]), int(d[a]), int(b - a)) for a, b in zip(starts, ends)]


def _run_arrays(t):
    """Byte offsets of the contiguous stretches of transfer t: (host_off, dev_off, nbytes)."""
    import numpy as np
    r = _runs(t.host_indices, t.device_indices)
    ts = t.host_pool.token_stride_size
    a = np.array(r, dtype=np.int64).reshape(-1, 3)
    return a[:, 0] * ts, a[:, 1] * ts, a[:, 2] * ts


class _Loader:
    """Strata's layer-wise loads, issued in order and sliced into the link's idle periods.

    With eager collectives (prefill without CUDA graphs) the link's idle periods are measured: the
    gap after the p-th collective of a forward runs from its end to the moment the forward reaches
    the next one (its ready point, before it waits for a lease), an EMA per position p. After each
    collective the next FILL x gap x BW bytes of the queued loads are released -- down to single
    page runs of a layer, K and V together, so a piece ends before the next collective needs the
    link and that collective barely waits for it (lease). A layer is handed to SGLang (its done
    event) once its last piece is issued. A light forward (its collectives move fewer bytes than
    the queued loads) issues every queued load at its start. When layer l's attention asks for its KV
    (LayerDoneCounter.wait_until), whatever of layers <= l is still queued goes at once (deadline).
    Without eager collectives in a forward (CUDA-graph prefill) there are no gaps to measure: at
    each attention the next k layers are released instead, k = FILL x layer period x BW / layer
    bytes."""

    FILL = float(os.environ.get("COORDFLOW_SGL_FILL", "0.7"))
    BW = float(os.environ.get("COORDFLOW_SGL_BW", "20e9"))
    MIN_PIECE = 1 << 20

    def __init__(self):
        self.q = []
        self.period = None                       # ms between consecutive layers' attention
        self.last = None                         # (layer, timing event) of the previous wait
        self.gap = {}                            # collective position in the forward -> ms of idle link after it (EMA)
        self.marks = []                          # (position, its end event, next collective's ready event)
        self.pos, self.prev_end, self.in_fwd = 0, None, False
        self.light = False                       # the current forward is light: its collectives share the link

    def submit(self, eng, transfers, layer_num, start_event, cb):
        job = dict(eng=eng, tr=transfers, n=layer_num, start=start_event, cb=cb, next=0, off=0,
                   s=_LateEvent(), f=_LateEvent(), owner=getattr(cb, "__self__", None),
                   lb=(int(transfers[0].host_indices.numel()) * transfers[0].host_pool.size_per_token
                       / max(1, layer_num)) if transfers else 0)
        if CE and transfers and transfers[0].host_pool.layout == "layer_first":
            job["runs"] = [_run_arrays(t) for t in transfers]
            nr = len(job["runs"][0][0])
            _n["ce_jobs"] += 1
            _n["ce_runs"] += nr
        # SGLang's LayerDoneCounter reuses 3 event slots and only asserts that a slot's previous
        # finish event is done -- ours is recorded late, so a job whose batch never ran a forward
        # (and so was never flushed) would share its slot with this one: issue it first
        for old in [j for j in self.q if job["owner"] is not None and j["owner"] is job["owner"]]:
            self._issue(old, old["n"] - 1)
            _n["lp_stale_flush"] += 1
        self.q.append(job)
        _n["lp_jobs"] += 1
        return job

    def _splittable(self, job):
        """Loads of one transfer on the copy engine can stop inside a layer (between page runs)."""
        runs = job.get("runs")
        return runs is not None and len(job["tr"]) == 1 and runs[0] is not None and not job["tr"][0].is_draft

    def _copy_layer(self, job, layer_id, a=0, b=None):
        """Copy page runs [a, b) of layer `layer_id` (every run: the whole layer) on the current stream."""
        primary = job["tr"][0] if job["tr"] else None
        for ti, t in enumerate(job["tr"]):
            lid = t.layer_mapper(layer_id) if t.layer_mapper is not None else layer_id
            if lid is None or (t is not primary and t.layer_mapper is None and layer_id >= t.host_pool.layer_num):
                continue
            runs = job.get("runs")
            if runs is not None and runs[ti] is not None and not t.is_draft:
                hp, dp = t.host_pool, t.device_pool
                hl = hp._host_layer_index(lid) if getattr(hp, "device_pool", None) is not None else lid
                h0, d0, nb = (r[a:b] for r in runs[ti])          # token offsets / bytes, precomputed
                if not len(nb):
                    continue
                hk, hv = hp.k_buffer[hl].data_ptr(), hp.v_buffer[hl].data_ptr()
                dk, dv = dp.k_buffer[lid].data_ptr(), dp.v_buffer[lid].data_ptr()
                import coordflow_cebatch
                coordflow_cebatch.copy(np.concatenate([dk + d0, dv + d0]), np.concatenate([hk + h0, hv + h0]),
                                    np.concatenate([nb, nb]), torch.cuda.current_stream())   # one call, copy engine
                _n["ce_copies"] += 2 * len(nb)
            else:
                t.host_pool.load_to_device_per_layer(t.device_pool, t.host_indices, t.device_indices,
                                                     lid, job["eng"].io_backend, is_draft=t.is_draft)

    def _issue(self, job, upto, after=None, budget=None):
        """Issue the job's queued loads in order, from where the last piece stopped, through layer
        `upto` -- or only `budget` bytes of them (whole page runs, at least one). Returns the bytes."""
        with measure.cpu("chunk"):          # cut the chunk and issue its copies (nested: out of the hook's category)
            return self._issue_(job, upto, after, budget)

    def _issue_(self, job, upto, after=None, budget=None):
        upto = min(upto, job["n"] - 1)
        if job["next"] > upto:
            return 0
        eng, st = job["eng"], job["eng"].host_to_device_stream
        if after is None:
            after = torch.cuda.Event()
            after.record(torch.cuda.current_stream())
        split = budget is not None and self._splittable(job)
        with torch.cuda.stream(st):
            st.wait_event(after)
            if job["next"] == 0 and job["off"] == 0:
                job["start"].wait(st)
                job["s"].record(st)
            if TIMEP:
                t0 = torch.cuda.Event(enable_timing=True)
                t0.record(st)
            nbytes = 0
            while job["next"] <= upto and (budget is None or nbytes < budget):
                layer_id = job["next"]
                nb = job["runs"][0][2] if job.get("runs") is not None and job["runs"][0] is not None else None
                if split and len(nb) > job["off"]:
                    left = np.cumsum(2 * nb[job["off"]:])    # K and V of each page run
                    take = max(1, int(np.searchsorted(left, budget - nbytes, side="right")))
                    b = min(len(nb), job["off"] + take)
                    self._copy_layer(job, layer_id, job["off"], b)
                    nbytes += int(left[b - job["off"] - 1])
                    job["off"] = b
                    if b < len(nb):
                        _n["lp_split_layers"] += 1
                        break                            # the budget ends inside this layer
                else:
                    self._copy_layer(job, layer_id, job["off"])
                    nbytes += int(2 * nb[job["off"]:].sum()) if nb is not None else job["lb"]
                job["next"], job["off"] = layer_id + 1, 0
                if job["cb"] is not None:
                    job["cb"](layer_id)
                _n["lp_layers"] += 1
            end = torch.cuda.Event(enable_timing=TIMEP)
            end.record(st)
            if TIMEP:
                _pieces.append((t0, end, nbytes))
                measure.xfer("h2d", t0, end, nbytes)
            if job["next"] >= job["n"]:
                job["f"].record(st)
                eng._record_stream(job["tr"], st)
        if job["next"] >= job["n"]:
            self.q.remove(job)
        if LOAD:
            _lease[IN] = end                     # eager collectives wait for the layers in flight
        return nbytes

    def flush_all(self):
        for job in list(self.q):
            self._issue(job, job["n"] - 1)
            _n["lp_flush_all"] += 1

    def flush_jobs(self, jobs):
        for job in jobs:
            if job in self.q:
                self._issue(job, job["n"] - 1)
                _n["lp_fwd_end_flush"] += 1

    # ---- the link's idle periods, between eager collectives ------------------------
    def queued_bytes(self):
        return sum(j["lb"] * (j["n"] - j["next"]) for j in self.q)

    def forward_start(self, light=False):
        self.pos, self.prev_end, self.in_fwd, self.light = 0, None, True, light
        if light:                                # the loads outweigh the collectives: everything now
            for job in list(self.q):
                self._issue(job, job["n"] - 1)
                _n["lp_light_flush"] += 1

    def forward_end(self):
        self.in_fwd = self.light = False

    def before_collective(self):
        """The forward reached a collective: its ready point (before any lease wait). Only inside
        SGLang's forwards on their own stream -- not the warm-up and capture passes."""
        if not self.in_fwd:
            return None
        with measure.cpu("profile"):        # the interval profiler's mark: this collective's ready point
            ready = torch.cuda.Event(enable_timing=True)
            ready.record()
        return ready, torch.cuda.current_stream()

    def after_collective(self, start):
        """Learn the gap before this collective; release the queued loads that fit the gap after it."""
        ready, st = start
        with measure.cpu("profile"):        # the interval profiler: this collective's end, the gaps that completed
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            if self.prev_end is not None and self.prev_end[1] == st:
                self.marks.append((self.pos - 1, self.prev_end[0], ready))
            while self.marks and self.marks[0][1].query() and self.marks[0][2].query():
                p, a, b = self.marks.pop(0)
                dt = a.elapsed_time(b)
                if 0 <= dt < 1000:
                    self.gap[p] = dt if p not in self.gap else 0.8 * self.gap[p] + 0.2 * dt
        self.prev_end = (end, st)
        with measure.cpu("decide"):         # predict the gap, size the chunk, release or stop early
            g = self.gap.get(self.pos)
            self.pos += 1
            if g is None or not self.q:
                return
            budget = int(self.FILL * g * 1e-3 * self.BW)
            if budget < self.MIN_PIECE:
                return
            for job in list(self.q):
                budget -= self._issue(job, job["n"] - 1, end, budget)
                _n["lp_gap_releases"] += 1
                if budget < self.MIN_PIECE:
                    break

    def on_wait(self, counter, layer):
        """Layer `layer`'s attention is about to read its KV."""
        if counter.consumer_index < 0:
            return
        owner = counter.events[counter.consumer_index]
        jobs = [j for j in self.q if j["owner"] is owner]
        cur = torch.cuda.current_stream()
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(cur)
        if self.last is not None and self.last[0] == layer - 1:
            self._pend = (self.last[1], ev)
        if getattr(self, "_pend", None) is not None and self._pend[1].query():
            a, b = self._pend
            dt = a.elapsed_time(b)
            if 0 < dt < 500:
                self.period = dt if self.period is None else 0.8 * self.period + 0.2 * dt
            self._pend = None
        self.last = (layer, ev)
        for job in jobs:
            if job["next"] <= layer:             # deadline: this layer's KV is needed now
                _n["lp_deadline_layers"] += layer + 1 - job["next"]
                self._issue(job, layer, ev)
            if job in self.q and job["lb"] and not self.gap:   # no eager collectives: no gaps to fill
                per = self.period if self.period is not None else 2.0
                k = max(1, int(self.FILL * per * 1e-3 * self.BW / job["lb"]))
                self._issue(job, job["next"] + k - 1, ev)
                _n["lp_releases"] += 1


loader = _Loader()


def gate(dirs=(IN, OUT)):
    global _fwd
    st = torch.cuda.current_stream()
    _fwd = st
    for d, key in ((IN, "waits_in"), (OUT, "waits_out")):
        if d not in dirs:
            continue
        ev = _lease[d]
        if ev is None:
            continue
        if ev.query():
            _lease[d] = None
        else:
            st.wait_event(ev)
            _n[key] += 1


def _cuda_arg(a, kw):
    """The collective's first tensor argument (or list of them) if it is on the GPU, else None."""
    for x in list(a) + list(kw.values()):
        if isinstance(x, torch.Tensor):
            return x if x.is_cuda else None
        if isinstance(x, (list, tuple)) and x and isinstance(x[0], torch.Tensor):
            return x if x[0].is_cuda else None
    return None


def _nbytes(x):
    return (x.numel() * x.element_size() if isinstance(x, torch.Tensor)
            else sum(t.numel() * t.element_size() for t in x))


def install_collectives(module):
    """sglang.srt.distributed.parallel_state"""
    if not ON:
        return
    cls = module.GroupCoordinator
    names = ("all_reduce", "fused_allreduce_rmsnorm", "fused_allreduce_rmsnorm_quant_per_group",
             "reduce_scatter_tensor", "reduce_scatter", "reduce_scatterv",
             "all_gather_into_tensor", "all_gather", "all_gatherv", "all_to_all_single")
    hooked = []
    for name in names:
        orig = getattr(cls, name, None)
        if orig is None:
            continue

        def wrapped(self, *a, _orig=orig, **kw):
            x = _cuda_arg(a, kw) if self.world_size > 1 and not torch.cuda.is_current_stream_capturing() else None
            if x is not None:
                _n["colls"] += 1
                if _nbytes(x) < LIGHT or loader.light:   # shares the link: no lease wait, no gap after it
                    _n["colls_light"] += 1
                    return _orig(self, *a, **kw)
                with measure.cpu("kv"):
                    ready = loader.before_collective() if LAYERPACE and PACE else None
                    gate()
                out = _orig(self, *a, **kw)
                if ready is not None:
                    with measure.cpu("kv"):
                        loader.after_collective(ready)
                return out
            return _orig(self, *a, **kw)
        setattr(cls, name, wrapped)
        hooked.append(name)
    print(f"[coordflow-sgl] eager collectives wait for this GPU's leased host transfers: "
          f"{', '.join(hooked)}", flush=True)


FWDTIME = os.environ.get("COORDFLOW_SGL_FWDTIME") == "1"
_fw = []                                          # (start, end, mode, tokens, bs, had_load)
_fw_out = [None]
_fw_last = [0]


def _fw_drain(final=False):
    import json
    if _fw_out[0] is None:
        d = os.environ.get("COORDFLOW_SGL_FWDTIME_DIR", "fwdtime")
        os.makedirs(d, exist_ok=True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        _fw_out[0] = open(f"{d}/{os.environ.get('COORDFLOW_SGL_FWDTIME_TAG', 'run')}_rank{rank}.jsonl", "w")
        _fw_out.append(None)                     # reference event
    ref = _fw_out[1]
    while _fw and (final or _fw[0][1].query()):
        a, b, mode, tok, bs, ld = _fw.pop(0)
        if final:
            b.synchronize()
        if ref is None:
            ref = _fw_out[1] = a
        _fw_out[0].write(json.dumps(dict(t0=ref.elapsed_time(a), dur=a.elapsed_time(b), mode=mode,
                                          tok=tok, bs=bs, load=ld)) + "\n")
    _fw_out[0].flush()


def _light(runner, a, kw):
    """A light forward: its tensor-parallel collectives (two all-reduces of tokens x hidden row
    bytes per layer) move fewer bytes than the loads queued for it, so the loads, not the
    collectives, decide when it can finish."""
    fb = a[0] if a else kw.get("forward_batch")
    q = loader.queued_bytes()
    if fb is None or not q:
        return False
    per_tok = getattr(runner, "_coordflow_coll_bytes", None)
    if per_tok is None:
        mc = runner.model_config
        per_tok = runner._coordflow_coll_bytes = (2 * mc.num_hidden_layers * mc.hidden_size
                                               * torch.empty((), dtype=runner.dtype).element_size())
    fm = fb.forward_mode
    tok = int(getattr(fb, "extend_num_tokens", 0) or 0) if fm.is_extend() else int(fb.batch_size)
    return tok * per_tok < q


def install_runner(module):
    """sglang.srt.model_executor.model_runner"""
    if measure.ON:                                 # COORDFLOW_MEASURE: one step per forward
        cls_ = module.ModelRunner
        raw_m = cls_._forward_raw

        def _forward_raw_m(self, *a, **kw):
            out = raw_m(self, *a, **kw)
            if not torch.cuda.is_current_stream_capturing():
                measure.step()
            return out
        cls_._forward_raw = _forward_raw_m
    if FWDTIME:
        cls = module.ModelRunner
        raw0 = cls._forward_raw

        def _forward_raw_t(self, forward_batch, *a, **kw):
            if torch.cuda.is_current_stream_capturing():
                return raw0(self, forward_batch, *a, **kw)
            loads = _n["load"] - _fw_last[0]            # loads submitted for this batch (before its launch)
            _fw_last[0] = _n["load"]
            s_ = torch.cuda.Event(enable_timing=True)
            s_.record()
            out = raw0(self, forward_batch, *a, **kw)
            e_ = torch.cuda.Event(enable_timing=True)
            e_.record()
            fm = forward_batch.forward_mode
            mode = "decode" if fm.is_decode() else ("extend" if fm.is_extend() else str(fm))
            tok = int(getattr(forward_batch, "extend_num_tokens", 0) or 0) if mode == "extend" else int(forward_batch.batch_size)
            _fw.append((s_, e_, mode, tok, int(forward_batch.batch_size), loads))
            if len(_fw) > 64:
                _fw_drain()
            return out
        cls._forward_raw = _forward_raw_t
        import atexit
        atexit.register(lambda: _fw_drain(final=True))
    if not ON:
        return
    cls = module.ModelRunner
    raw = cls._forward_raw

    def _forward_raw(self, *a, **kw):
        if torch.cuda.is_current_stream_capturing():
            return raw(self, *a, **kw)
        _n["fwds"] += 1
        if LAYERPACE:
            loader.forward_start(light=PACE and _light(self, a, kw))
            pending = list(loader.q)
            if FWD_STORE:
                gate((OUT,))
            try:
                out = raw(self, *a, **kw)
            finally:
                loader.forward_end()
            loader.flush_jobs(pending)           # nothing this forward needed stays queued
            return out
        before = _n["waits_in"] + _n["waits_out"]
        gate((IN, OUT) if FWD_STORE else (IN,))
        _n["fwd_waits"] += (_n["waits_in"] + _n["waits_out"]) > before
        return raw(self, *a, **kw)
    cls._forward_raw = _forward_raw
    print(f"[coordflow-sgl] every forward waits for this GPU's loads in flight"
          f"{' and stores' if FWD_STORE else ''}", flush=True)


def install_counter(module):
    """sglang.srt.managers.cache_controller: LayerDoneCounter.wait_until is where a
    layer's attention asks for its loaded KV (a wait_event on the forward stream)."""
    cls = module.LayerDoneCounter
    if measure.ON:                                 # every arm: the stall at the consumer
        w0 = cls.wait_until

        def wait_until_m(self, threshold):
            if torch.cuda.is_current_stream_capturing():
                return w0(self, threshold)
            a = measure.event()
            out = w0(self, threshold)
            measure.wait("h2d", a, measure.event())
            return out
        cls.wait_until = wait_until_m
    if not LAYERPACE:
        return
    orig = cls.wait_until

    def wait_until(self, threshold):
        if not torch.cuda.is_current_stream_capturing():
            with measure.cpu("kv"):
                loader.on_wait(self, threshold)
        return orig(self, threshold)
    cls.wait_until = wait_until
    print(f"[coordflow-sgl] layer-wise loads paced into attention gaps (fill {loader.FILL}); pacing {PACE}, "
          f"load exclusion {LOAD}, store exclusion {STORE}, store defer {DEFER}; collectives under {LIGHT} B "
          f"and those of light forwards (collective bytes < queued loads) share the link", flush=True)
