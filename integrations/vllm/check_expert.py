"""Greedy outputs with expert offloading, for comparing two servers' runs.

  python check_expert.py --port 8100 --model M --corpus prompts.jsonl --out a.json
  python check_expert.py --compare a.json b.json

Greedy text also differs between two equivalent runs (a batch's composition per step depends on
timing, and near-ties flip), so "lp" holds the teacher-forced logprobs of the 4 long prompts, one
request at a time: wrong weights move them by far more than the numerical noise of a different
kernel fusion.
"""
import argparse
import json
import random
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--model")
ap.add_argument("--corpus")
ap.add_argument("--out")
ap.add_argument("--compare", nargs=2)
a = ap.parse_args()
if a.compare:
    x, y = (json.load(open(f)) for f in a.compare)
    for k in x:
        if k == "lp":
            d = [abs(p - q) for u, v in zip(x[k], y[k]) for p, q in zip(u, v) if p is not None and q is not None]
            print(f"lp: mean |dlogprob| {sum(d) / len(d):.4f}, max {max(d):.3f} over {len(d)} prompt tokens")
            continue
        same = sum(p == q for p, q in zip(x[k], y[k]))
        print(f"{k}: {same}/{len(x[k])} identical")
    raise SystemExit


def post(prompt, n, **kw):
    req = urllib.request.Request(
        f"http://localhost:{a.port}/v1/completions",
        json.dumps(dict(model=a.model, prompt=prompt, max_tokens=n, temperature=0, **kw)).encode(),
        {"Content-Type": "application/json"})
    return sorted(json.load(urllib.request.urlopen(req, timeout=1800))["choices"], key=lambda c: c["index"])


rng = random.Random(3)
text = "".join(json.loads(l)["prompt"] for l in open(a.corpus))
long = [text[o:o + 10000] for o in (rng.randrange(len(text) - 10001) for _ in range(4))]
short = [text[o:o + 220] for o in (rng.randrange(len(text) - 221) for _ in range(640))]
res = dict(long=[post(p, 32)[0]["text"] for p in long], batch=[c["text"] for c in post(short, 16)],
           lp=[post(p, 1, echo=True, logprobs=0)[0]["logprobs"]["token_logprobs"] for p in long])
json.dump(res, open(a.out, "w"))
print("wrote", a.out)
