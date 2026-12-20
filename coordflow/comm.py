"""User-facing communicator: plan -> schedule -> backend."""
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as dist

from . import rates as rates_mod
from . import schedule as sched
from .plan import Plan
from .link import shared as shared_link


def _make_backend(name, group, **kw):
    if name == "ce":
        from .backends.ce import CopyEngineBackend
        return CopyEngineBackend(group, **kw)
    if name == "nccl":
        from .backends.nccl import NcclBackend
        return NcclBackend(group, **kw)
    if name == "sm":
        from .backends.push import PushBackend
        return PushBackend(group, **kw)
    raise ValueError(f"unknown backend {name!r}; have 'ce', 'nccl', 'sm'")


class Communicator:
    """
    backend    'ce' (copy engine), 'nccl', or 'sm' (SM push, small messages / decode).
    scheduler  'rotation', 'balanced', 'auto', 'concurrent', or 'native' (nccl only:
               one all_to_all_single, the reference).
    streams    how many scheduled pieces a rank keeps in flight; 1 is the
               strict port model, 0 means all at once.
    quantum    granularity of the 'balanced' decomposition, in bytes.
    rates      measured pair rates (``coordflow.rates``): None (bytes are time;
               COORDFLOW_RATES, if set, applies), "probe" (measure now, a collective),
               a path to a saved probe (probed and written when missing), or a
               ``Rates``. With rates, 'balanced' and 'auto' schedule in time.
    **backend_kw  passed to the backend (e.g. ``lockstep=False`` for 'ce').
    """

    def __init__(self, group=None, backend="ce", scheduler="rotation", streams=1,
                 quantum=1 << 20, slots=2, cache=64, rates=None, **backend_kw):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.backend = _make_backend(backend, group, slots=slots, **backend_kw)
        if scheduler == "native" and backend != "nccl":
            raise ValueError("scheduler='native' means NCCL's own all_to_all_single")
        self.scheduler = scheduler
        self.streams = streams
        self.quantum = quantum
        self._cache = OrderedDict()
        self._cache_size = cache
        self.link = shared_link()        # this GPU's PCIe link: host transfers register here
        self.rates = rates_mod.resolve(self, rates)

    # -- planning -----------------------------------------------------------
    def plan_from_counts(self, send_bytes, priority=None):
        """Collective. ``send_bytes[d]`` is what this rank sends to ``d``;
        returns the full plan, identical on every rank. One host sync, the
        same one ``all_to_all_single`` with split sizes needs."""
        t = torch.as_tensor(send_bytes, dtype=torch.int64, device=self.backend.device)
        out = torch.empty(self.world, self.world, dtype=torch.int64, device=t.device)
        dist.all_gather_into_tensor(out, t.reshape(1, -1).contiguous(), group=self.group)
        return Plan(out.cpu().numpy(), priority)

    def schedule(self, plan, scheduler=None):
        name = scheduler or self.scheduler
        if name == "native":
            return None
        key = (name, self.quantum, plan.key())
        s = self._cache.get(key)
        if s is None:
            kw = {"quantum": self.quantum, "rates": self.rates} if name in ("balanced", "auto") else {}
            s = sched.make(name, plan, **kw)
            self._cache[key] = s
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return s

    def begin_step(self):
        """Call at the start of every step that is captured into a CUDA graph
        (and inside the capture). See ``CopyEngineBackend(signals="kernel")``."""
        self.backend.begin_step()

    def close(self):
        """Collective."""
        self.backend.close()

    # -- execution ----------------------------------------------------------
    def prepare(self, plan):
        """uint8 view of this call's send buffer, for packing in place."""
        self.link.gate()                 # an exclusive host transfer has the link first
        return self.backend.prepare(plan)

    def run(self, plan, scheduler=None, streams=None, progressive=None):
        if (scheduler or self.scheduler) in ("relay", "ring"):   # ring relay of a broadcast plan
            return self.backend.relay_run(plan)
        s = self.schedule(plan, scheduler)
        st = self.streams if streams is None else streams
        if progressive is not None:
            return self.backend.run(plan, s, st, progressive=progressive)
        return self.backend.run(plan, s, st)

    def all_to_allv(self, x, plan, scheduler=None, streams=None):
        """``x`` holds this rank's segments back to back in destination order
        (any dtype, contiguous, ``plan.send_bytes(rank)`` bytes)."""
        flat = x.reshape(-1).view(torch.uint8)
        buf = self.prepare(plan)
        if flat.numel() != buf.numel():
            raise ValueError(f"x has {flat.numel()} bytes, plan says {buf.numel()}")
        buf.copy_(flat)
        return self.run(plan, scheduler, streams)


def byte_matrix(counts, row_bytes):
    """Element counts -> byte plan matrix."""
    return np.asarray(counts, dtype=np.int64) * int(row_bytes)
