"""Median denoising-step time (step 0 excluded) from SGLang diffusion perf dumps.

  python step_time.py TAG [TAG ...]     reads $COORDFLOW_DIT_OUT/TAG.perf.json (default: .)
"""
import json
import os
import statistics
import sys

root = os.environ.get("COORDFLOW_DIT_OUT", ".")
for tag in sys.argv[1:]:
    try:
        d = json.load(open(os.path.join(root, f"{tag}.perf.json")))
    except Exception as e:
        print(f"{tag}: missing ({e.__class__.__name__})")
        continue
    st = [s["duration_ms"] for s in d.get("denoise_steps_ms", []) if s["step"] >= 1]
    print(f"{tag}: median step {statistics.median(st) / 1e3:.4f} s over {len(st)} steps (step 0 excluded)"
          if st else f"{tag}: no step timings")
