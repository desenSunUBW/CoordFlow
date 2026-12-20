"""Per-window (or per-step) numbers from COORDFLOW_MEASURE=1 server logs: bytes, busy time and
effective bandwidth per traffic class, GPU time waiting for PCIe, host CPU time of the method, and
GPU idle time by the host category it fell in (the host's time on the critical path).

Every process prints cumulative "[coordflow-measure]" JSON reports; a measured interval is the
difference of two reports of one process, averaged over processes (ranks).

  python measure_report.py SERVER_LOG --windows CLIENT_OUT    # each "[window] t0 t1 [name]" line
  python measure_report.py SERVER_LOG --windows CLIENT_OUT --match prefill   # windows named *prefill*
  python measure_report.py SERVER_LOG --steps 3               # the last 3 per-step reports (diffusion)
  add --json OUT to save the numbers
"""
import argparse
import collections
import json
import re
import statistics

PAT = re.compile(r"\[coordflow-measure\] (\{.*\})")
FIELDS = ("cpu_ms", "calls", "bytes", "busy_ms", "wait_ms", "idle_ms")


def reports(path):
    by = collections.defaultdict(list)
    for line in open(path, errors="ignore"):
        m = PAT.search(line)
        if m:
            try:      # the first object only: workers sharing a log can append to each other's lines
                r, _ = json.JSONDecoder().raw_decode(m.group(1))
            except ValueError:
                continue
            by[r["pid"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["t"])
    return by


def delta(a, b):
    out = {f: {k: b.get(f, {}).get(k, 0) - a.get(f, {}).get(k, 0) for k in set(a.get(f, {})) | set(b.get(f, {}))}
           for f in FIELDS}
    out["steps"] = b["steps"] - a["steps"]
    out["wall_s"] = b["t"] - a["t"]                # report to report: the interval actually covered
    return out


def add(x, y):
    if x is None:
        return y
    for f in FIELDS:
        for k, v in y[f].items():
            x[f][k] = x[f].get(k, 0) + v
    x["steps"] += y["steps"]
    x["wall_s"] += y["wall_s"]
    return x


def summarize(per_proc, n):
    """Mean over processes, divided by n (windows or steps)."""
    keys = {f: set().union(*(p[f] for p in per_proc)) for f in FIELDS}
    mean = {f: {k: statistics.mean(p[f].get(k, 0) for p in per_proc) / n for k in keys[f]} for f in FIELDS}
    bw = {k: mean["bytes"][k] / 1e6 / mean["busy_ms"][k] for k in mean["bytes"] if mean["busy_ms"].get(k)}
    per_call = {k: mean["cpu_ms"][k] / mean["calls"][k] for k in mean["cpu_ms"] if mean["calls"].get(k)}
    return dict(per=n, procs=len(per_proc), cpu_ms=mean["cpu_ms"], calls=mean["calls"], cpu_ms_per_call=per_call,
                wall_s=statistics.mean(p["wall_s"] for p in per_proc) / n,
                mb={k: v / 1e6 for k, v in mean["bytes"].items()}, busy_ms=mean["busy_ms"],
                gbps=bw, wait_ms=mean["wait_ms"], idle_ms=mean["idle_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--windows", help="client output with [window] t0 t1 lines")
    ap.add_argument("--match", default="", help="only windows whose name contains this")
    ap.add_argument("--steps", type=int, help="difference the last N+1 per-step reports")
    ap.add_argument("--json")
    a = ap.parse_args()
    by = reports(a.log)
    if not by:
        raise SystemExit(f"{a.log}: no [coordflow-measure] reports")
    per_proc = []
    if a.windows:
        wins = [(float(m.group(1)), float(m.group(2))) for m in
                re.finditer(r"\[window\] ([\d.]+) ([\d.]+) ?(\S*)", open(a.windows).read())
                if a.match in m.group(3)]
        if not wins:
            raise SystemExit(f"{a.windows}: no [window] lines matching {a.match!r}")
        for rs in by.values():
            acc = None
            for t0, t1 in wins:
                before = [r for r in rs if r["t"] <= t0]
                after = [r for r in rs if r["t"] >= t1]
                if before and after:
                    acc = add(acc, delta(before[-1], after[0]))
            if acc is not None:
                per_proc.append(acc)
        n = len(wins)
    else:
        for pid, rs in by.items():
            marked = [r for r in rs if r.get("mark") == "pass"]
            rs = marked or rs                          # per-step reports, if the integration marks them
            if len(rs) > a.steps:
                per_proc.append(delta(rs[-a.steps - 1], rs[-1]))
        n = a.steps
    if not per_proc:
        raise SystemExit("no process has reports around the measured interval")
    s = summarize(per_proc, n)
    unit = "window" if a.windows else "step"
    print(f"{a.log}: per {unit} ({n} {unit}s, {s['procs']} processes, {s['wall_s']:.2f} s between the reports)")
    for k in sorted(s["mb"]):
        print(f"  {k:6s} {s['mb'][k]:10.1f} MB in {s['busy_ms'].get(k, 0):9.2f} ms busy = "
              f"{s['gbps'].get(k, 0):6.2f} GB/s")
    for k in sorted(s["wait_ms"]):
        print(f"  GPU waited for {k}: {s['wait_ms'][k]:9.2f} ms")
    for k in sorted(s["cpu_ms"]):
        print(f"  host CPU in {k}: {s['cpu_ms'][k]:9.3f} ms over {s['calls'].get(k, 0):8.0f} calls "
              f"({s['cpu_ms_per_call'].get(k, 0):.3f} ms each)")
    if s["idle_ms"]:
        print(f"  GPU idle (waiting for the host): {sum(s['idle_ms'].values()):9.2f} ms of {s['wall_s'] * 1e3:.0f}")
        for k in sorted(s["idle_ms"], key=lambda k: -s["idle_ms"][k]):
            print(f"    while the host was in {k}: {s['idle_ms'][k]:9.2f} ms")
    if a.json:
        json.dump(s, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
