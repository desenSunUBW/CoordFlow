"""COORDFLOW_SYNC_LOAD=layer: synchronous KV loads delivered layer by layer.

With vLLM's cross-layer KV layout (OffloadingConnector prefers it), a block's
page holds all layers back to back: (layers, 2, block_size, heads, head_dim). A
load is therefore cut into pieces of COORDFLOW_LAYER_GROUP layers (default 4):
piece p copies bytes [p*G*L, (p+1)*G*L) of every block's page (L = one layer's
bytes). Attention layer l waits only for the piece holding l
(connector.wait_for_layer_load), so a returning request's prefix arrives while
the forward already runs.

When the pieces go on the link:
  COORDFLOW_LAYER_PACE=0  all at the start of the forward (layer-wise loading
                       without link awareness)
  COORDFLOW_LAYER_PACE=1  piece 0 at the start of the forward, then one piece in
                       each gap between two eager collectives (the next
                       collective waits for it), and, where collectives run
                       inside CUDA-graph pieces, one piece ahead at each
                       attention layer
A forward replayed as a full CUDA graph waits for all pieces at its start.
Every wait is on work already issued.
"""
import os
import re

import numpy as np
import torch

ON = os.environ.get("COORDFLOW_SYNC_LOAD") == "layer"
GROUP = int(os.environ.get("COORDFLOW_LAYER_GROUP", "4"))
PACE = os.environ.get("COORDFLOW_LAYER_PACE", "1") == "1"
# COORDFLOW_LAYER_PACE=ca: CachedAttention (USENIX ATC'24) layer-wise pre-loading, re-implemented
# from its description: a dedicated read stream loads layer by layer as soon as the load is
# known, without waiting for the running job (its HBM read buffer); each layer's attention
# waits for its own layer; no awareness of other traffic on the link.
CA = os.environ.get("COORDFLOW_LAYER_PACE") == "ca"
_stats = dict(jobs=0, pieces=0, gap_releases=0, attn_releases=0, start_releases=0, layer_waits=0)


class _Loader:
    def __init__(self):
        self.layers = None            # layer name -> index in the cross-layer page
        self.num_layers = None
        self.stream = None
        self.jobs = []                # this step's loads: (fn, kw, [(src, dst, sizes) per piece])
        self.next = 0                 # next piece to release
        self.pieces = 0
        self.ends = {}                # piece -> event after it (all jobs)
        self.inflight = None          # piece released in the current gap

    def setup(self, layer_names):
        self.layers = {n: i for i, n in enumerate(layer_names)}
        self.num_layers = len(layer_names)
        self.stream = torch.cuda.Stream()

    def piece_of(self, layer_name):
        i = self.layers.get(layer_name)
        if i is None:
            m = re.search(r"layers\.(\d+)\.", layer_name)
            i = int(m.group(1)) if m else 0
        return i // GROUP

    def submit(self, fn, src, dst, sizes, kw):
        """One load (vLLM's descriptor arrays, one op per block, page = all layers)."""
        L = int(sizes[0]) // self.num_layers
        assert all(int(s) == L * self.num_layers for s in sizes.numpy()[:4])
        s, d = src.numpy().astype(np.int64), dst.numpy().astype(np.int64)
        n = len(s)
        P = -(-self.num_layers // GROUP)
        pieces = []
        for p in range(P):
            a, b = p * GROUP, min(self.num_layers, (p + 1) * GROUP)
            ps = torch.from_numpy(s + a * L).pin_memory()
            pd = torch.from_numpy(d + a * L).pin_memory()
            pz = torch.full((n,), (b - a) * L, dtype=torch.int64).pin_memory()
            pieces.append((ps, pd, pz))
        self.jobs.append((fn, kw, pieces))
        self.pieces = max(self.pieces, P)
        _stats["jobs"] += 1
        if CA:                                       # issue every piece now, in layer order
            for p in range(P):
                with torch.cuda.stream(self.stream):
                    fn(*pieces[p], **kw)
                ev = torch.cuda.Event()
                ev.record(self.stream)
                self.ca_ends = getattr(self, "ca_ends", {})
                self.ca_ends.setdefault(p, []).append(ev)
            _stats["pieces"] += P

    def pending(self):
        return bool(self.jobs) and self.next < self.pieces

    def _release_one(self, after=None):
        p = self.next
        st = self.stream
        if after is not None:
            st.wait_event(after)
        with torch.cuda.stream(st):
            for fn, kw, pieces in self.jobs:
                if p < len(pieces):
                    fn(*pieces[p], **kw)
        ev = torch.cuda.Event()
        ev.record(st)
        self.ends[p] = ev
        self.next += 1
        _stats["pieces"] += 1
        return ev

    def _now(self):
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        return ev

    def forward_start(self, full_graph):
        if not self.jobs:
            return
        if CA:
            if full_graph:                           # no per-layer hook inside a full graph
                cur = torch.cuda.current_stream()
                for evs in self.ca_ends.values():
                    for ev in evs:
                        cur.wait_event(ev)
            return
        after = self._now()                          # not under the previous forward
        if full_graph or not PACE:
            while self.pending():
                self._release_one(after)
            _stats["start_releases"] += 1
            if full_graph:                           # no per-layer hook inside a full graph
                cur = torch.cuda.current_stream()
                for ev in self.ends.values():
                    cur.wait_event(ev)
            return
        self._release_one(after)                     # piece 0: needed by the first layer
        _stats["start_releases"] += 1

    def before_collective(self):
        if CA:
            return
        if self.inflight is not None:
            torch.cuda.current_stream().wait_event(self.inflight)
            self.inflight = None

    def after_collective(self):
        if CA:
            return
        if PACE and self.pending():
            self.inflight = self._release_one(self._now())
            _stats["gap_releases"] += 1

    def wait_layer(self, layer_name):
        if not self.jobs:
            return
        if CA:
            for ev in self.ca_ends.get(self.piece_of(layer_name), ()):
                torch.cuda.current_stream().wait_event(ev)
            _stats["layer_waits"] += 1
            return
        p = self.piece_of(layer_name)
        while self.next <= p:                        # needed now: release what is missing
            self._release_one(self._now())
        if PACE and self.pending() and self.next == p + 1:
            self._release_one(self._now())           # one ahead (graph pieces have no gap hook)
            _stats["attn_releases"] += 1
        torch.cuda.current_stream().wait_event(self.ends[p])
        _stats["layer_waits"] += 1

    def forward_end(self):
        """This step's loads are consumed (every attention layer waited for its
        piece); pieces no layer asked for are issued now so nothing is left."""
        if not self.jobs:
            return
        if CA:
            self.jobs, self.pieces, self.ca_ends = [], 0, {}
            return
        if self.pending():
            after = self._now()
            while self.pending():
                self._release_one(after)
            _stats["leftover_releases"] = _stats.get("leftover_releases", 0) + 1
        self.jobs, self.next, self.pieces, self.ends = [], 0, 0, {}
        self.inflight = None


loader = _Loader()


def install_worker(module):
    """OffloadingConnectorWorker: learn the layer order of the cross-layer page;
    OffloadingConnector.wait_for_layer_load: wait for the layer's piece."""
    if not ON:
        return
    cls = module.OffloadingConnectorWorker
    reg = cls.register_cross_layers_kv_cache

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend):
        loader.setup(list(self.spec.kv_cache_config.kv_cache_groups[0].layer_names))
        print(f"[coordflow-layer] cross-layer KV: {loader.num_layers} layers, pieces of {GROUP}, "
              f"paced {PACE}", flush=True)
        return reg(self, kv_cache, attn_backend)
    cls.register_cross_layers_kv_cache = register_cross_layers_kv_cache


def install_connector(module):
    if not ON:
        return
    cls = module.OffloadingConnector

    def wait_for_layer_load(self, layer_name):
        loader.wait_layer(layer_name)
    cls.wait_for_layer_load = wait_for_layer_load


EAGER = os.environ.get("COORDFLOW_LAYER_EAGER") == "1"


def install_runner(gmr):
    """COORDFLOW_LAYER_EAGER=1: a step that carries KV loads runs without CUDA graphs,
    so its collectives are issued from the host and the pieces can be paced into
    the gaps between them (inside a graph piece they cannot be seen). Every TP
    rank gets the same scheduler output, so all take the same decision."""
    if not (ON and EAGER):
        return
    cls = gmr.GPUModelRunner
    ex = cls.execute_model

    def execute_model(self, scheduler_output, *a, **kw):
        meta = getattr(scheduler_output, "kv_connector_metadata", None)
        loader.step_has_loads = bool(getattr(meta, "load_jobs", None))
        return ex(self, scheduler_output, *a, **kw)
    cls.execute_model = execute_model

    det = cls._determine_batch_execution_and_padding

    def _determine_batch_execution_and_padding(self, *a, **kw):
        if getattr(loader, "step_has_loads", False):
            kw["force_eager"] = True
            _stats["eager_steps"] = _stats.get("eager_steps", 0) + 1
        return det(self, *a, **kw)
    cls._determine_batch_execution_and_padding = _determine_batch_execution_and_padding
    print("[coordflow-layer] steps with KV loads run eagerly", flush=True)
