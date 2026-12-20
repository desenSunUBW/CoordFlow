"""Forward-level timing from COORDFLOW_SGL_FWDTIME=1 runs (rank 0): prefill/extend forwards (with
and without host loads), decode forwards, and the interval between forwards.

  python fwd_report.py DIR TAG [--last SECONDS] [--bursts]

--last: only the forwards of the last SECONDS of the run -- the measured window the session
benchmark reports ("... turns ok in N s"); 0 keeps every forward.
--bursts: fixed-batch runs (kv_fixed.py): the forwards split at GPU idle periods longer than
--burst-gap ms; for every burst with host loads, its load phase (first forward to the end of the
last forward with loads) as GPU busy + GPU idle between forwards. The idle part is where a loader
that blocks the scheduler makes requests wait (it never shows as an in-forward wait).
"""
import argparse
import collections
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("tag")
ap.add_argument("--last", type=float, default=0)
ap.add_argument("--bursts", action="store_true")
ap.add_argument("--burst-gap", type=float, default=2000)
a = ap.parse_args()
rows = sorted((json.loads(l) for l in open(f"{a.dir}/{a.tag}_rank0.jsonl")), key=lambda r: r["t0"])
if a.last > 0:
    rows = [r for r in rows if r["t0"] >= rows[-1]["t0"] - a.last * 1e3]


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


ext = [r for r in rows if r["mode"] != "decode"]
dec = [r["dur"] for r in rows if r["mode"] == "decode"]
gaps = np.diff([r["t0"] for r in rows]) if len(rows) > 1 else []
print(f"{a.tag}: {len(rows)} forwards {dict(collections.Counter(r['mode'] for r in rows))}; extend forwards: "
      f"mean {np.mean([r['bs'] for r in ext]) if ext else float('nan'):.2f} requests, "
      f"{sum(r['load'] > 0 for r in ext)} with host loads")
for name, x in (("extend with load", [r["dur"] for r in ext if r["load"] > 0]),
                ("extend no load", [r["dur"] for r in ext if r["load"] == 0]), ("decode", dec),
                ("forward-to-forward", gaps)):
    print(f"   {name:20s} n={len(x):5d}  mean {np.mean(x) if len(x) else float('nan'):7.1f}  "
          f"p50 {pct(x, 50):7.1f}  p90 {pct(x, 90):7.1f}  p99 {pct(x, 99):7.1f} ms")

if a.bursts:
    bursts, cur = [], [rows[0]] if rows else []
    for prev, r in zip(rows, rows[1:]):
        if r["t0"] - (prev["t0"] + prev["dur"]) > a.burst_gap:
            bursts.append(cur)
            cur = []
        cur.append(r)
    if cur:
        bursts.append(cur)
    phases = []
    for b in bursts:
        last = max((i for i, r in enumerate(b) if r["mode"] != "decode" and r["load"] > 0), default=None)
        if last is None:
            continue
        ph = b[:last + 1]
        span = ph[-1]["t0"] + ph[-1]["dur"] - ph[0]["t0"]
        busy = sum(r["dur"] for r in ph)
        phases.append((span, busy, span - busy, sum(r["load"] > 0 for r in ph)))
    if phases:
        sp, bu, idle, nl = (np.mean([p[i] for p in phases]) for i in range(4))
        print(f"   load phase of {len(phases)} bursts: {sp:7.1f} ms = GPU busy {bu:7.1f} + GPU idle between "
              f"forwards {idle:7.1f} ms; {nl:.1f} forwards with loads each")
