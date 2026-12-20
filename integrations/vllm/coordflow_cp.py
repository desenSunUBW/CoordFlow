"""Context-parallel prefill attention inside vLLM (COORDFLOW_CP=1).

Under DP+EP every engine runs every layer of every step together (the MoE
exchange forces it), but attention is private: a rank that prefills a chunk
behind a long context computes for seconds while the others idle. Here the
owner of such a chunk keeps the first part of its queries and sends the rest
to the ranks with room; each helper attends over the request's K/V -- history
read from a pinned host store over its own host link, this chunk's keys from
the owner -- and returns the attention output. vLLM's scheduler, K/V cache and
MoE token ownership are untouched: only FlashAttentionImpl.forward is wrapped.

  owner, layer l:  hidden states of the helpers' slices + the chunk's keys
                   before each slice             --P2P-->  helpers
                   k/v of the chunk              --D2H-->  host store (mirror)
                   attention for its own slice (vLLM's kernel, fewer queries)
  helper, layer l: history K/V [0, c)  <--H2D-- host store (prefetched under
                   the previous layer), q/k/v from the hidden states (its own
                   weights), flash attention, output projection --P2P--> owner

Requests get a host-store slot when they start (prompt >= COORDFLOW_CP_MINPROMPT)
and are mirrored on every prefill chunk; a chunk is offloaded when its context
is >= COORDFLOW_CP_MINCTX and the split
predicts the slowest rank gets >= 10% faster.
"""
import copy
import ctypes
import os
import re

import numpy as np
import torch
import torch.distributed as dist

ON = os.environ.get("COORDFLOW_CP") == "1"
MINPROMPT = int(os.environ.get("COORDFLOW_CP_MINPROMPT", "6144"))
MINCTX = int(os.environ.get("COORDFLOW_CP_MINCTX", "4096"))
MINQ = int(os.environ.get("COORDFLOW_CP_MINQ", "2048"))
SLOTS = int(os.environ.get("COORDFLOW_CP_SLOTS", "4"))            # per rank
MAXLEN = int(os.environ.get("COORDFLOW_CP_MAXLEN", "33792"))      # tokens a slot holds
OFF = float(os.environ.get("COORDFLOW_CP_OFF", "0.015"))          # ms per offloaded token (hidden out, result back)
WAIT = float(os.environ.get("COORDFLOW_CP_WAIT", "25"))           # ms per offloaded slice
GAIN = float(os.environ.get("COORDFLOW_CP_GAIN", "1.1"))
# COORDFLOW_CP_NSYS=n:m -- with `nsys --capture-range=cudaProfilerApi --capture-range-end=stop`,
# every rank captures m steps starting at the n-th step with offload (the same steps on all)
NSYS = [int(v) for v in os.environ.get("COORDFLOW_CP_NSYS", "0:0").split(":")]
LATE = os.environ.get("COORDFLOW_CP_PREFETCH") == "late"
LINKTEST = os.environ.get("COORDFLOW_CP_LINKTEST") == "1"
KMAX = 4                                                       # candidates a rank may announce per step
# attention ms per token = A0 + B_ * keys before it. Defaults: Qwen3-30B (48 full-attention layers)
A0 = float(os.environ.get("COORDFLOW_CP_A0", "0.0166"))
B_ = float(os.environ.get("COORDFLOW_CP_B", "5.33e-6"))

_s = dict(slots={}, steps=0, active_steps=0, off_tok=0, own_tok=0)


def install_runner(gmr):
    if not ON:
        return
    R = gmr.GPUModelRunner
    orig = R._prepare_inputs

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens, *a, **kw):
        ib = self.input_batch
        _s["batch"] = [(rid, int(ib.num_computed_tokens_cpu[i]), int(num_scheduled_tokens[i]),
                        int(self.requests[rid].num_prompt_tokens))
                       for i, rid in enumerate(ib.req_ids[:len(num_scheduled_tokens)])]
        return orig(self, scheduler_output, num_scheduled_tokens, *a, **kw)
    R._prepare_inputs = _prepare_inputs


_mods = []                       # this rank's attention modules, in layer order


def install_model(module):
    """The model's attention module, with two eager points around the attention op: the
    owner needs the layer's input hidden states (to send instead of q/k/v) and takes
    its helpers' rows after the output projection. Qwen3-MoE and gpt-oss."""
    if not ON:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    cls = getattr(module, "Qwen3MoeAttention", None) or module.OAIAttention
    qwen = hasattr(module, "Qwen3MoeAttention")
    init = cls.__init__

    def stash(hidden_states: torch.Tensor, lid: int) -> None:
        if not torch.cuda.is_current_stream_capturing():
            _s["hid"] = hidden_states

    def merge(output: torch.Tensor, lid: int) -> None:
        res2 = _s.pop("res2", None)
        if res2 is None or torch.cuda.is_current_stream_capturing():
            return
        hb, i_ = _s["hb"], {}
        for slot, c, n, cu, k, helpers in _s["out"]:
            for r, off, cnt in helpers:
                res2.wait(r)
                p = i_.get(r, 0)
                output[cu + off:cu + off + cnt].copy_(
                    res2.segment(r)[p:p + cnt * hb].view(output.dtype).view(cnt, hb // 2))
                i_[r] = p + cnt * hb
        res2.wait()
        _s["comm"].backend.consume()

    def fake(*a, **kw) -> None:
        return

    direct_register_custom_op("coordflow_cp_stash", stash, mutates_args=["hidden_states"], fake_impl=fake)
    direct_register_custom_op("coordflow_cp_merge", merge, mutates_args=["output"], fake_impl=fake)

    def __init__(self, *a, **kw):
        init(self, *a, **kw)
        self._cp_lid = len(_mods)
        _mods.append(self)

    def forward_qwen(self, positions, hidden_states):
        torch.ops.vllm.coordflow_cp_stash(hidden_states, self._cp_lid)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
        q = self.q_norm(q_by_head).view(q.shape)
        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
        k = self.k_norm(k_by_head).view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        torch.ops.vllm.coordflow_cp_merge(output, self._cp_lid)
        return output

    def forward_oai(self, hidden_states, positions):
        torch.ops.vllm.coordflow_cp_stash(hidden_states, self._cp_lid)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        torch.ops.vllm.coordflow_cp_merge(output, self._cp_lid)
        return output
    cls.__init__, cls.forward = __init__, forward_qwen if qwen else forward_oai


def install_attn(module):
    if not ON:
        return
    cls = module.FlashAttentionImpl
    orig = cls.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw):
        if torch.cuda.is_current_stream_capturing():
            return orig(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw)
        return _forward(self, orig, layer, query, key, value, kv_cache, attn_metadata, output, a, kw)
    cls.forward = forward
    print("[coordflow-cp] context-parallel prefill attention installed", flush=True)


def _init(impl, layer):
    from vllm.distributed import get_ep_group
    from vllm.forward_context import get_forward_context
    from multiprocessing import shared_memory
    from coordflow import Communicator
    from coordflow.signal import _ck, _driver
    ep = get_ep_group()
    g = ep.device_group
    G, me = ep.world_size, ep.rank_in_group
    L = len(_mods)
    # layers with full (not sliding-window) attention: only those are shared
    full = [i for i, m in enumerate(_mods) if tuple(m.attn.impl.sliding_window) == (-1, -1)]
    _s.update(lid={id(m.attn): i for i, m in enumerate(_mods)}, full=set(full),
              nxt={a: b for a, b in zip(full, full[1:])}, fpos={l: i for i, l in enumerate(full)})
    nh, nkv, hd = impl.num_heads, impl.num_kv_heads, impl.head_size
    kvb, qb = nkv * hd * 2, nh * hd * 2
    hb = int(_mods[0].o_proj.weight.shape[0]) * 2        # one hidden state, bytes
    per = MAXLEN * 2 * kvb                               # one slot, one layer: K then V
    nbytes = G * SLOTS * L * per
    name = [f"coordflow_cp_{os.getpid()}"]
    dist.broadcast_object_list(name, src=dist.get_global_rank(g, 0), group=g)
    if me == 0:
        shm = shared_memory.SharedMemory(create=True, size=nbytes, name=name[0])
    dist.barrier(group=g)
    if me != 0:
        shm = shared_memory.SharedMemory(name=name[0])
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
    dist.barrier(group=g)
    if me == 0:
        shm.unlink()
    c_ = ctypes.c_char.from_buffer(shm.buf)
    ptr = ctypes.addressof(c_)
    _ck(_driver().cuMemHostRegister_v2(ctypes.c_void_p(ptr), nbytes, 0x01 | 0x02), "cuMemHostRegister")
    _s.update(g=g, G=G, me=me, L=L, nh=nh, nkv=nkv, hd=hd, kvb=kvb, qb=qb, hb=hb, per=per, ptr=ptr,
              shm=shm, _c=c_, comm=Communicator(g, backend="ce", scheduler="rotation"),
              hs=torch.cuda.Stream(), free=list(range(me * SLOTS, (me + 1) * SLOTS)), ready=True)
    if LINKTEST:                                         # see _linktest
        tc = Communicator(g, backend="ce", scheduler="rotation")
        tc.backend._grow(64 << 20, 64 << 20)
        _s.update(tc=tc, ts=torch.cuda.Stream(), tlog=[], tev=None)
    print(f"[coordflow-cp] rank {me}/{G}: {L} layers, host K/V store {nbytes / 2**30:.1f} GiB "
          f"({G * SLOTS} slots x {MAXLEN} tokens)", flush=True)


def _host(slot, l, tok, v=False):
    return _s["ptr"] + (slot * _s["L"] + l) * _s["per"] + (MAXLEN * _s["kvb"] if v else 0) + tok * _s["kvb"]


def _cost(c, a, b):
    return (b - a) * (A0 + B_ * (c + (a + b) / 2))


def _split(base, cands, G):
    """cands: (owner, slot, c, n). Returns {(owner, slot): [(rank, off, cnt), ...]},
    the owner's slice first, or {} when sharing is not worth it."""
    load = np.array(base, dtype=np.float64)
    alone = load.copy()
    for o, _, c, n in cands:
        alone[o] += _cost(c, 0, n)
    level = alone.sum() / G
    if not cands or alone.max() < GAIN * level:
        return {}
    q, asg, pend, left = 64, {}, [], 0.0
    for o, s_, c, n in cands:                            # owners keep what fits under the level
        k = 0
        while k < n:
            m = min(q, n - k)
            if k >= 256 and load[o] + _cost(c, k, k + m) / 2 > level:
                break
            load[o] += _cost(c, k, k + m)
            k += m
        if n - k < 256:
            load[o] += _cost(c, k, n)
            k = n
        asg[o, s_] = [(o, 0, k)]
        if k < n:
            pend.append((o, s_, c, n, k))
            left += _cost(c, k, n) + OFF * (n - k)
    if not pend:
        return {}
    lo, hi = load.min(), load.max() + left + WAIT * G
    for _ in range(50):                                  # water level that absorbs the rest
        mid = (lo + hi) / 2
        if np.maximum(mid - load - WAIT, 0).sum() < left:
            lo = mid
        else:
            hi = mid
    rem = np.maximum(hi - load, 0)
    for o, s_, c, n, pos in sorted(pend, key=lambda p: -p[2]):
        taken = {o}
        while pos < n:
            free = [r for r in range(G) if r not in taken
                    and rem[r] >= WAIT + 256 * (A0 + B_ * (c + pos) + OFF)]
            if not free or n - pos < 256:                # nobody has room: grow the last slice
                r_, a_, k_ = asg[o, s_][-1]
                asg[o, s_][-1] = (r_, a_, k_ + n - pos)
                break
            r = max(free, key=lambda r_: rem[r_])
            taken.add(r)
            rem[r] -= WAIT
            start = pos
            while pos < n:
                m = min(q, n - pos)
                cq = _cost(c, pos, pos + m) + OFF * m
                if rem[r] < cq / 2:
                    break
                rem[r] -= cq
                pos += m
            if pos > start:
                asg[o, s_].append((r, start, pos - start))
    if all(len(v) == 1 for v in asg.values()):
        return {}
    return asg


def _linktest():
    """COORDFLOW_CP_LINKTEST=1: at the start of every step each rank pushes 64 MB to its
    successor from buffers of its own and times it with CUDA events -- the link's
    bandwidth inside the serving processes, without a profiler."""
    from coordflow import _ext
    st = _s
    if st["tev"] is not None:
        e0, e1 = st["tev"]
        if e1.query():
            st["tlog"].append((64 << 20) / 1e9 / (e0.elapsed_time(e1) / 1e3))
    be, ts = st["tc"].backend, st["ts"]
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(ts)
    _ext.copy_raw(be.peer_recv[(st["me"] + 1) % st["G"]][0], be.send[0].data_ptr(), 64 << 20, ts)
    e1.record(ts)
    st["tev"] = (e0, e1)
    n = len(st["tlog"])
    if n and n % 100 == 0:
        v = np.sort(np.array(st["tlog"]))
        print(f"[coordflow-cp] linktest rank {st['me']}: {n} pushes of 64 MB, GB/s min {v[0]:.1f} "
              f"p10 {v[n // 10]:.1f} p50 {v[n // 2]:.1f} p90 {v[n * 9 // 10]:.1f} max {v[-1]:.1f}", flush=True)


def _plan(impl, layer):
    """Layer 0 of a step, every rank: announce my offloadable chunks and my other
    attention load, agree on the split."""
    from coordflow import Plan
    st = _s
    if "ready" not in st:
        _init(impl, layer)
    G, me, kvb, hb = st["G"], st["me"], st["kvb"], st["hb"]
    if LINKTEST:
        _linktest()
    for rid in [r for r, e in st["slots"].items() if e[1]]:      # prefill finished last step
        st["free"].append(st["slots"].pop(rid)[0])
    batch = st.pop("batch", None) or []
    base, cu, mirror, mine = 0.0, 0, [], []
    for rid, c, n, P in batch:
        pre = c < P
        if pre and c == 0 and MINPROMPT <= P <= MAXLEN and n < P and rid not in st["slots"] and st["free"]:
            st["slots"][rid] = [st["free"].pop(), False]
        ent = st["slots"].get(rid)
        if ent is not None and pre:
            if c + n >= P:
                ent[1] = True
            mirror.append((ent[0], cu, c, n))
            if c >= MINCTX and n >= MINQ and len(mine) < KMAX:
                mine.append((ent[0], c, n, cu))
            else:
                base += _cost(c, 0, n)
        else:
            base += _cost(c, 0, n)
        cu += n
    row = [int(base * 1000)] + [0] * (3 * KMAX)
    for i, (slot, c, n, _) in enumerate(mine):
        row[1 + 3 * i:4 + 3 * i] = [slot + 1, c, n]
    t = torch.tensor([row], dtype=torch.int64, device="cuda")
    out = torch.empty(G, len(row), dtype=torch.int64, device="cuda")
    dist.all_gather_into_tensor(out, t, group=st["g"])
    tab = out.cpu().numpy()
    cands = [(o, int(tab[o, 1 + 3 * i]) - 1, int(tab[o, 2 + 3 * i]), int(tab[o, 3 + 3 * i]))
             for o in range(G) for i in range(KMAX) if tab[o, 1 + 3 * i]]
    asg = _split(tab[:, 0] / 1000.0, cands, G)
    st.update(mirror=mirror, active=bool(asg), out=[], inn=[], pf={}, total=cu, keep=[])
    st["steps"] += 1
    if st.get("nsys", -1) >= 0 and st["steps"] >= st["nsys"] + NSYS[1]:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        st["nsys"] = -1
        print(f"[coordflow-cp] nsys capture off (rank {me}, step {st['steps']})", flush=True)
    if me == 0 and st["steps"] % 200 == 0:
        print(f"[coordflow-cp] {st['steps']} steps, {st['active_steps']} with offload; rank 0 offloaded "
              f"{st['off_tok']} tokens, kept {st['own_tok']}", flush=True)
    if not asg:
        return
    mf, mr = np.zeros((G, G), dtype=np.int64), np.zeros((G, G), dtype=np.int64)
    cu_of = {slot: cu_ for slot, _, _, cu_ in mine}
    for o, slot, c, n in cands:
        sl = asg.get((o, slot), [])
        for r, off, cnt in sl[1:]:
            mf[o, r] += cnt * hb + off * 2 * kvb
            mr[r, o] += cnt * hb
            if r == me:                                   # a slice I compute for o
                S = c + off + cnt
                dev = "cuda"
                scr = [(torch.empty(S, st["nkv"], st["hd"], dtype=torch.bfloat16, device=dev),
                        torch.empty(S, st["nkv"], st["hd"], dtype=torch.bfloat16, device=dev))
                       for _ in range(2)]
                st["inn"].append((o, slot, c, off, cnt, scr,
                                  torch.tensor([0, cnt], dtype=torch.int32, device=dev),
                                  torch.tensor([0, S], dtype=torch.int32, device=dev),
                                  torch.arange(c + off, S, dtype=torch.int64, device=dev)))
        if o == me and len(sl) > 1:
            st["out"].append((slot, c, n, cu_of[slot], sl[0][2], sl[1:]))
            st["off_tok"] += n - sl[0][2]
            st["own_tok"] += sl[0][2]
    st["pf_plan"], st["pr_plan"] = Plan(mf), Plan(mr)
    st["active_steps"] += 1
    if st["active_steps"] == NSYS[0] and "nsys" not in st:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        st["nsys"] = st["steps"]
        print(f"[coordflow-cp] nsys capture on (rank {me}, step {st['steps']})", flush=True)
    if st["out"]:                                        # my attention call, minus the offloaded rows
        keepn = {cu_: k for _, _, _, cu_, k, _ in st["out"]}
        idx, cu2, dseq, p = [], [0], [], 0
        for _, c, n, _ in batch:
            k = keepn.get(p, n)
            idx.append(torch.arange(p, p + k))
            cu2.append(cu2[-1] + k)
            dseq.append(n - k)
            p += n
        st["idx"] = torch.cat(idx).cuda()
        st["cu2"] = torch.tensor(cu2, dtype=torch.int32, device="cuda")
        st["dseq"] = torch.tensor(dseq, dtype=torch.int32, device="cuda")
        st["maxq"] = max(b - a for a, b in zip(cu2, cu2[1:]))
    if me == 0 and st["active_steps"] % 50 == 1:
        print(f"[coordflow-cp] step {st['steps']}: {st['active_steps']} steps with offload so far; "
              f"this step {[(k, v) for k, v in asg.items() if len(v) > 1]}", flush=True)


def _forward(impl, orig, layer, query, key, value, kv_cache, md, output, a, kw):
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    from coordflow import _ext
    st = _s
    l = st["lid"][id(layer)] if "lid" in st else _mods.index(next(m for m in _mods if m.attn is layer))
    if l == 0:
        _plan(impl, layer)
    if (not st.get("active") and not st.get("mirror")) or l not in st["full"]:
        return orig(impl, layer, query, key, value, kv_cache, md, output, *a, **kw)
    comm, me, G, kvb, hb = st["comm"], st["me"], st["G"], st["kvb"], st["hb"]
    H, mod = hb // 2, _mods[l]
    nh, nkv, hd, hs, L = st["nh"], st["nkv"], st["hd"], st["hs"], st["L"]
    nx, par = st["nxt"].get(l), st["fpos"][l] % 2        # next shared layer; scratch in use
    cur = torch.cuda.current_stream()
    st["keep"] = keep = []                               # tensors the host stream still reads
    res = None
    if st["active"]:                                     # queries and this chunk's keys to the helpers
        pf = st["pf_plan"]
        buf = comm.prepare(pf)
        o_ = {r: int(pf.send_off[me, r]) for r in range(G)}
        for slot, c, n, cu, k, helpers in st["out"]:
            for r, off, cnt in helpers:
                # the slice's hidden states (the helper has the weights: it derives q, k, v)
                # and the keys of the chunk before the slice
                p = o_[r]
                buf[p:p + cnt * hb].view(query.dtype).view(cnt, H).copy_(st["hid"][cu + off:cu + off + cnt])
                p += cnt * hb
                kn = off * kvb
                buf[p:p + kn].view(key.dtype).view(off, nkv, hd).copy_(key[cu:cu + off])
                buf[p + kn:p + 2 * kn].view(key.dtype).view(off, nkv, hd).copy_(value[cu:cu + off])
                o_[r] = p + 2 * kn
        res = comm.run(pf)
    if st["mirror"]:                                     # this chunk's K/V joins the host history
        ev = torch.cuda.Event()
        for slot, cu, c, n in st["mirror"]:
            keep.append((key[cu:cu + n].contiguous(), value[cu:cu + n].contiguous(), slot, c, n))
        ev.record()
        with torch.cuda.stream(hs):
            hs.wait_event(ev)
            for kk, vv, slot, c, n in keep:
                _ext.copy_raw(_host(slot, l, c), kk.data_ptr(), n * kvb, hs)
                _ext.copy_raw(_host(slot, l, c, True), vv.data_ptr(), n * kvb, hs)
    res2 = None
    if st["active"]:                                     # slices I compute for other ranks
        pr = st["pr_plan"]
        buf2 = comm.prepare(pr)
        i_ = {}
        o2 = {r: int(pr.send_off[me, r]) for r in range(G)}
        for j, (o, slot, c, off, cnt, scr, cq, ck, pos) in enumerate(st["inn"]):
            K, V = scr[par]
            if (j, l) in st["pf"]:
                cur.wait_event(st["pf"].pop((j, l)))
            else:
                _ext.copy_raw(K.data_ptr(), _host(slot, l, 0), c * kvb, cur)
                _ext.copy_raw(V.data_ptr(), _host(slot, l, 0, True), c * kvb, cur)
            res.wait(o)
            seg = res.segment(o)
            p = i_.get(o, 0)
            h = seg[p:p + cnt * hb].view(query.dtype).view(cnt, H)
            p += cnt * hb
            kn = off * kvb
            K[c:c + off].copy_(seg[p:p + kn].view(key.dtype).view(off, nkv, hd))
            V[c:c + off].copy_(seg[p + kn:p + 2 * kn].view(key.dtype).view(off, nkv, hd))
            i_[o] = p + 2 * kn
            # Next layer's history: read it now, under this slice's attention. A GPU that
            # is sending to a peer reads the host at a third of the link (and at half
            # while receiving); here its inputs have landed and nothing leaves it until
            # the result does. COORDFLOW_CP_PREFETCH=late: after the attention, where the
            # read runs into the result going back and the MoE dispatch.
            if nx is not None and not LATE:
                K2, V2 = scr[1 - par]
                ev = torch.cuda.Event()
                ev.record()
                with torch.cuda.stream(hs):
                    hs.wait_event(ev)
                    _ext.copy_raw(K2.data_ptr(), _host(slot, nx, 0), c * kvb, hs)
                    _ext.copy_raw(V2.data_ptr(), _host(slot, nx, 0, True), c * kvb, hs)
                    done = torch.cuda.Event()
                    done.record()
                st["pf"][j, nx] = done
            qkv, _ = mod.qkv_proj(h)                     # as Qwen3MoeAttention.forward
            q, k, v = qkv.split([mod.q_size, mod.kv_size, mod.kv_size], dim=-1)
            if hasattr(mod, "q_norm"):                   # Qwen3: qk-norm
                q = mod.q_norm(q.view(cnt, nh, hd)).view(cnt, nh * hd)
                k = mod.k_norm(k.view(cnt, nkv, hd)).view(cnt, nkv * hd)
            q, k = mod.rotary_emb(pos, q, k)
            K[c + off:].copy_(k.view(cnt, nkv, hd))
            V[c + off:].copy_(v.view(cnt, nkv, hd))
            y = flash_attn_varlen_func(q.view(cnt, nh, hd).contiguous(), K, V, cu_seqlens_q=cq,
                                       cu_seqlens_k=ck, max_seqlen_q=cnt,
                                       max_seqlen_k=c + off + cnt, causal=True,
                                       softmax_scale=impl.scale, s_aux=getattr(impl, "sinks", None),
                                       fa_version=impl.vllm_flash_attn_version)
            y, _ = mod.o_proj(y.reshape(cnt, nh * hd))   # the owner gets hidden-sized rows back
            buf2[o2[o]:o2[o] + cnt * hb].view(query.dtype).view(cnt, H).copy_(y)
            o2[o] += cnt * hb
            if nx is not None and LATE:
                K2, V2 = scr[1 - par]
                ev = torch.cuda.Event()
                ev.record()
                with torch.cuda.stream(hs):
                    hs.wait_event(ev)
                    _ext.copy_raw(K2.data_ptr(), _host(slot, nx, 0), c * kvb, hs)
                    _ext.copy_raw(V2.data_ptr(), _host(slot, nx, 0, True), c * kvb, hs)
                    done = torch.cuda.Event()
                    done.record()
                st["pf"][j, nx] = done
        res.wait()
        res2 = comm.run(pr)
    if st["active"] and st["out"] and md is not None:    # my own attention, fewer queries
        md2 = copy.copy(md)
        idx = st["idx"]
        md2.query_start_loc = st["cu2"]
        md2.seq_lens = md.seq_lens - st["dseq"]
        md2.max_query_len = st["maxq"]
        md2.num_actual_tokens = int(idx.numel())
        if hasattr(md2, "scheduler_metadata"):
            md2.scheduler_metadata = None
        q2 = query.index_select(0, idx)
        out2 = torch.empty(idx.numel(), nh, hd, dtype=output.dtype, device=output.device)
        orig(impl, layer, q2, key, value, kv_cache, md2, out2, *a, **kw)
        output.index_copy_(0, idx, out2)
    else:
        orig(impl, layer, query, key, value, kv_cache, md, output, *a, **kw)
    if res2 is not None:
        if st["out"]:                                    # my helpers' rows: merged after o_proj
            st["res2"] = res2
        else:
            res2.wait()
            comm.backend.consume()
    if st["mirror"]:
        cur.wait_stream(hs)                              # written before this layer's MoE leaves
    return output
