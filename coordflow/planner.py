"""Which shape should a dense exchange take on this machine?

A dense dispatch is one broadcast per source (its shard goes to every other
rank); the combine is the mirror image (every rank's block for a destination
is summed into it). On PCIe the scarce resource is each GPU's link, one
direction at a time, so a plan is judged under a port model: a GPU sends one
copy and receives one copy at a time, each at the bandwidth of that pair.

Shapes, per source s:
  direct   s sends its shard to every destination, one after the other
  ring     s -> s+1 -> s+2 ..., each hop forwarding chunks as they land
  tree     binomial: every rank that holds the shard passes it to one more per round
  hybrid   (grouped topologies) s feeds one head per other group, then a ring
           inside every group

`choose(sizes, topo)` simulates each shape for the whole exchange (all sources
at once) and returns the fastest; `python -m coordflow.planner` prints the choice
for 2-8 GPUs, flat and two-switch topologies, and several load patterns.

The numbers come from a ``Rates`` probe of this node (``Topo.from_rates``,
``coordflow.rates``): per-pair copy rate, copy start cost, ring-relay rate and,
when measured, ring-reduce rate. A ``Topo`` built without one carries the
values fitted on 4x RTX 6000 Ada (PCIe Gen4) and is a prediction for any
other machine, not a measurement; it is what the command line and the tests
use. A shape whose rate was not measured (a ring reduce before any
``reduce_chain`` probe) is not offered.
"""
import numpy as np

LINK_GBS = 24.0        # one copy on an otherwise idle link (measured 24-25)
CHAIN_GBS = 22.0       # chunk-by-chunk forwarding of a broadcast (fits ring dispatch: 1.76 ms for 34 MB)
REDUCE_CHAIN_GBS = 7.5 # the same for a reduce: every hop also adds its block, chunk by chunk
#                        (fits the ring combine: 4.93 ms for 34 MB; one measurement)
CHUNK = 4 << 20        # forwarding chunk
START_MS = 0.035       # launching a copy after a wait


class Topo:
    """groups: lists of ranks behind one switch / root port; cross_gbs: bandwidth
    of a pair in different groups (same-group pairs run at ``link``). Built
    by hand this is the fitted Ada model; ``from_rates`` builds it from a probe."""

    def __init__(self, G, groups=None, cross_gbs=None, link=LINK_GBS, chain=CHAIN_GBS,
                 reduce_chain=REDUCE_CHAIN_GBS, start_ms=START_MS, pair=None):
        self.G = G
        self.groups = groups or [list(range(G))]
        self.of = {r: i for i, g in enumerate(self.groups) for r in g}
        self.link = link
        self.cross = cross_gbs or link
        self.chain = chain
        self.reduce_chain = reduce_chain
        self.start_ms = start_ms
        self.pair = pair                                  # measured per-pair matrix, if any

    @classmethod
    def from_rates(cls, rates):
        """The topology a probe measured: groups from the rate structure, every
        pair at its own rate, chain rates as measured (None = not offered)."""
        return cls(rates.G, rates.groups(), rates.cross(), link=rates.max, chain=rates.chain,
                   reduce_chain=rates.reduce_chain, start_ms=rates.start_ms, pair=rates.pair)

    def gbs(self, a, b):
        if self.pair is not None and a != b and self.pair[a, b] > 0:
            return float(self.pair[a, b])
        return self.link if self.of[a] == self.of[b] else self.cross


def _edges(shape, s, topo):
    """[(src, dst, parent edge index or None, pipelined)] for source s, in issue order."""
    G = topo.G
    others = [(s + i) % G for i in range(1, G)]
    if shape == "direct":
        return [(s, d, None, False) for d in others]
    if shape == "ring":
        return [((s + i) % G, (s + i + 1) % G, i - 1 if i else None, True) for i in range(G - 1)]
    if shape == "tree":
        out, have, left = [], [(s, None)], list(others)
        while left:
            for holder, via in list(have):
                if not left:
                    break
                d = left.pop(0)
                out.append((holder, d, via, False))
                have.append((d, len(out) - 1))
        return out
    if shape == "hybrid":
        out = []
        mine = topo.of[s]
        for gi, grp in enumerate(topo.groups):           # other groups first: their heads relay on
            if gi == mine:
                continue
            out.append((s, grp[0], None, False))
            head = len(out) - 1
            for a, b in zip(grp, grp[1:]):
                out.append((a, b, head if a == grp[0] else len(out) - 1, True))
        chain = [s] + [r for r in topo.groups[mine] if r != s]
        for a, b in zip(chain, chain[1:]):
            out.append((a, b, None if a == s else len(out) - 1, True))
        return out
    raise ValueError(shape)


def simulate(shape, sizes, topo, reduce=False):
    """ms until every rank holds every shard (sizes[s] bytes from source s). reduce:
    the mirror image, a combine into each destination (sizes[d] bytes per block)."""
    chain = topo.reduce_chain if reduce else topo.chain
    if chain is None and shape != "direct":
        raise ValueError(f"{'reduce' if reduce else 'relay'} chain rate not measured: {shape} not available")
    G = topo.G
    out_free, in_free = np.zeros(G), np.zeros(G)
    plans = {s: _edges(shape, s, topo) for s in range(G) if sizes[s] > 0}
    done = {}
    depth = max(len(p) for p in plans.values())
    for i in range(depth):                               # issue round by round, big shards first
        for s in sorted(plans, key=lambda s_: -sizes[s_]):
            if i >= len(plans[s]):
                continue
            a, b, par, pipe = plans[s][i]
            n = sizes[s]
            gbs = min(topo.gbs(a, b), chain) if pipe and shape != "direct" else topo.gbs(a, b)
            dur = n / (gbs * 1e6) + topo.start_ms        # ms
            ready = 0.0
            if par is not None:
                ps, pf = done[s, par]
                first = min(CHUNK, n) / (topo.gbs(a, b) * 1e6)
                ready = ps + first if pipe else pf
            start = max(ready, out_free[a], in_free[b])
            fin = start + dur
            if par is not None and pipe:                 # cannot finish before the last chunk arrives
                fin = max(fin, done[s, par][1] + min(CHUNK, n) / (gbs * 1e6))
            out_free[a] = in_free[b] = fin
            done[s, i] = (start, fin)
    return max(f for _, f in done.values())


def choose(sizes, topo, reduce=False, shapes=None):
    """(best shape, {shape: ms}) among ``shapes`` (default: all the topology
    can rate). Every rank sees the same sizes and topology, so every rank
    picks the same shape."""
    if shapes is None:
        shapes = ["direct", "ring", "tree"] + (["hybrid"] if len(topo.groups) > 1 else [])
    chain = topo.reduce_chain if reduce else topo.chain
    if chain is None:                                     # unmeasured: only shapes with no relay
        shapes = [sh for sh in shapes if sh == "direct"]
    t = {sh: simulate(sh, list(sizes), topo, reduce) for sh in shapes}
    return min(t, key=t.get), t


if __name__ == "__main__":
    S = 34 << 20                                         # 8192 tokens x (4 KB hidden + ids, weights)
    loads = {"even": lambda G: [S] * G,
             "one busy": lambda G: [S] + [4096] * (G - 1),
             "half busy": lambda G: [S if r < G // 2 else 4096 for r in range(G)],
             "skewed 4:1": lambda G: [S if r == 0 else S // 4 for r in range(G)]}
    print("time (ms) of one dense exchange: dispatch | combine. * = chosen\n")
    for G in (2, 3, 4, 6, 8):
        topos = [("flat", Topo(G))]
        if G >= 4:
            half = [list(range(G // 2)), list(range(G // 2, G))]
            topos.append(("two switches, cross link at half rate", Topo(G, half, LINK_GBS / 2)))
        for tname, topo in topos:
            print(f"{G} GPUs, {tname}")
            for lname, mk in loads.items():
                best, t = choose(mk(G), topo)
                rbest, rt = choose(mk(G), topo, reduce=True)
                print(f"   {lname:11s} " + " ".join(
                    f"{'*' if sh == best else ' '}{sh} {v:5.2f}" for sh, v in t.items()) + "  |  " + " ".join(
                    f"{'*' if sh == rbest else ' '}{sh} {v:5.2f}" for sh, v in rt.items()))
