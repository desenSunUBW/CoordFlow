"""Per denoising step weight-copy / weight-wait / attention breakdown from COORDFLOW_DIT_TIMING=1
logs. The timing lines are cumulative since start (warm-up included) and printed once per pass
over the layers by every rank: this differences the first and the last report, averaged over
ranks, and divides by the passes in between.

  python timing_report.py LOG [LOG ...]
"""
import re
import statistics as S
import sys

PAT = re.compile(r"layers (\d+): weight copies ([\d.]+) GiB, copy stream busy (\d+) ms .*?waited for weights "
                 r"(\d+) ms .*?attention module (\d+) ms over (\d+) calls")
for path in sys.argv[1:]:
    w = {}
    for line in open(path, errors="ignore"):
        m = PAT.search(line)
        if m and int(m[1]) > 0:
            w.setdefault(int(m[1]), []).append([float(x) for x in m.groups()[1:]])
    if len(w) < 2:
        print(f"{path}: fewer than two timing reports")
        continue
    a, b = min(w), max(w)
    per_pass = min(w)                          # the first report comes after one pass
    n = (b - a) // per_pass
    A = [S.mean(x[i] for x in w[a]) for i in range(5)]
    B = [S.mean(x[i] for x in w[b]) for i in range(5)]
    gib, busy, wait, attn, calls = ((B[i] - A[i]) / n for i in range(5))
    print(f"{path}: per step over {n} steps: weights {gib:.1f} GiB, copy busy {busy:.0f} ms = "
          f"{gib * 2**30 / busy / 1e6 if busy else 0:.1f} GB/s, weight wait {wait:.0f} ms, "
          f"attention module {attn:.0f} ms over {calls:.0f} calls")
