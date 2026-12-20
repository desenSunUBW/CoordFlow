"""PCIe tree of the local GPUs: which links a peer transfer crosses.

Read from sysfs. Every device's path under /sys/devices names its chain of
bridges; the link between a device and its parent is named by the device.
A peer transfer s -> d climbs from s to the lowest common ancestor and
descends to d, so it uses

    (link, "up")   for every link on s's side below the ancestor
    (link, "down") for every link on d's side below it

A link with one GPU below it is that GPU's own attachment: the port model
already gives each GPU one transfer per direction per round, so these never
conflict and are dropped. What is left -- links with several GPUs below them
-- is the set of *shared* resources (VarioPath's U). ``groups`` are GPUs with
the same shared ancestors (VarioPath's switch-local rank groups).

``Topology.synthetic`` builds the same object from a description, for tests
and for planning on machines one does not have.
"""
import glob
import os
from itertools import permutations

import torch


def _bdf(i):
    p = torch.cuda.get_device_properties(i)
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def _all_bdfs():
    """Every GPU's PCI address in nvidia-smi index order, whatever CUDA_VISIBLE_DEVICES hides
    from this process (vLLM's data-parallel workers see one GPU each)."""
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.split()
    return [b[-12:].lower() for b in out]          # 00000000:0A:00.0 -> 0000:0a:00.0


class Topology:
    def __init__(self, chains, rate=None, cap=None):
        """chains[g]: list of link names from the root down to GPU g (the last is
        the GPU's own). rate[s][d]: exclusive GB/s of s -> d (default 1).
        cap[link]: concurrent lanes a shared link carries per direction at full
        rate (default 1, VarioPath's conservative model)."""
        self.G = len(chains)
        self.chains = [list(c) for c in chains]
        below = {}
        for g, c in enumerate(self.chains):
            for link in c:
                below.setdefault(link, set()).add(g)
        self.below = below
        self.shared = {l for l, s in below.items() if len(s) > 1}
        self.rate = rate or [[1.0] * self.G for _ in range(self.G)]
        self.cap = {l: 1 for l in self.shared}
        self.cap.update(cap or {})
        self.res = {}
        for s in range(self.G):
            for d in range(self.G):
                if s != d:
                    self.res[s, d] = self._path(s, d)
        key = {g: tuple(l for l in self.chains[g] if l in self.shared) for g in range(self.G)}
        order = []
        for g in range(self.G):
            if key[g] not in order:
                order.append(key[g])
        self.groups = [[g for g in range(self.G) if key[g] == k] for k in order]
        self.group_of = {g: i for i, grp in enumerate(self.groups) for g in grp}

    def _path(self, s, d):
        a, b = self.chains[s], self.chains[d]
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        up = [(l, "up") for l in a[k:] if l in self.shared]
        down = [(l, "down") for l in b[k:] if l in self.shared]
        return frozenset(up + down)

    @classmethod
    def detect(cls, rate=None, cap=None, world=None):
        """world: the number of ranks (one per GPU, in index order); default every GPU."""
        try:
            bdfs = _all_bdfs()
        except (OSError, Exception):
            bdfs = [_bdf(i) for i in range(torch.cuda.device_count())]
        if world is not None:
            bdfs = bdfs[:world]
        chains = []
        for b in bdfs:
            real = os.path.realpath(f"/sys/bus/pci/devices/{b}")
            parts = [p for p in real.split("/") if p.count(":") == 2 and "." in p]
            root = [p for p in real.split("/") if p.startswith("pci")][0]
            chains.append([root] + parts)
        return cls(chains, rate, cap)

    @classmethod
    def synthetic(cls, groups, rate=None, cap=None):
        """groups: list of GPU lists, each behind its own switch under one root."""
        chains = [None] * sum(len(g) for g in groups)
        for i, grp in enumerate(groups):
            for g in grp:
                chains[g] = ["root", f"sw{i}" if len(grp) > 1 else f"sw{i}_{g}", f"gpu{g}"]
        return cls(chains, rate, cap)

    # -- channels -----------------------------------------------------------
    def lanes_on(self, pairs):
        """{(link, dir): lanes} used by a set of concurrent (s, d) pairs."""
        use = {}
        for s, d in pairs:
            for r in self.res[s, d]:
                use[r] = use.get(r, 0) + 1
        return use

    def feasible(self, pairs, cap=None):
        cap = self.cap if cap is None else cap
        return all(n <= cap.get(l, 1) for (l, _), n in self.lanes_on(pairs).items())

    def channels(self, cap=None):
        """Every derangement of the GPUs whose lanes fit the shared links:
        VarioPath's complete catalog (it enumerates the same set by DFS over
        path instances; with one path per pair the two coincide)."""
        G = self.G
        out = []
        for p in permutations(range(G)):
            if any(p[i] == i for i in range(G)):
                continue
            if self.feasible([(i, p[i]) for i in range(G)], cap):
                out.append(p)
        return out

    def describe(self):
        lines = [f"{self.G} GPUs; groups {self.groups}; shared links:"]
        for l in sorted(self.shared):
            lines.append(f"  {l}: GPUs {sorted(self.below[l])}, cap {self.cap[l]} lane(s)/dir")
        return "\n".join(lines)


def load_rate(path):
    """Exclusive pair rates from bench_topo_contention.py --json."""
    import json
    with open(path) as f:
        return json.load(f)["pair"]


if __name__ == "__main__":
    t = Topology.detect()
    print(t.describe())
    for s in range(t.G):
        print("  " + "  ".join(f"{s}>{d}:{sorted(x for x, _ in t.res[s, d]) or '-'}"
                               for d in range(t.G) if d != s))
    print(f"channels, cap 1 (VarioPath): {len(t.channels())}  -> {t.channels()}")
    print(f"channels, cap 2:             {len(t.channels({l: 2 for l in t.shared}))}")
