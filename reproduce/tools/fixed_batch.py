"""Fixed-batch client for the overhead / bandwidth / wait measurements (OpenAI completions API,
vLLM or SGLang): only the measured requests are sent, and each measured interval is printed as
"[window] <start> <end> <name>" (unix seconds) for reproduce/tools/measure_report.py.

  # BATCH prompts at once, REPS times (each rep a window)
  python fixed_batch.py --port 8100 --model M --prompts file.jsonl --batch 8 --output 1 --reps 3 --name prefill
  # random-token prompts (--random-len), e.g. a decode batch
  python fixed_batch.py --port 8100 --model M --random-len 1024 --batch 64 --output 256 --name decode
  # closed loop: TOTAL requests, CONCURRENCY in flight, one window over all of them
  python fixed_batch.py --port 8100 --model M --prompts file.jsonl --total 240 --concurrency 24 --output 64

Prompts are salted per rep and request, so no request hits another's cached prefix.
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp
import numpy as np


def _is_token(chunk):
    """A streamed completion chunk that carries a generated token: its text may decode to "" (a
    special or partial token); the closing chunk (finish_reason set, empty text) does not count."""
    c = chunk["choices"][0] if chunk.get("choices") else {}
    return "text" in c and (c["text"] != "" or c.get("finish_reason") is None)


async def ask(http, a, prompt, n):
    t0 = time.perf_counter()
    first = last = None
    k = 0
    body = dict(model=a.model, prompt=prompt, max_tokens=n, temperature=0, stream=True, ignore_eos=True)
    async with http.post(f"http://localhost:{a.port}/v1/completions", json=body) as r:
        if r.status != 200:
            return dict(error=f"{r.status} {(await r.text())[:200]}")
        async for line in r.content:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                if _is_token(json.loads(line[6:])):
                    last = time.perf_counter()
                    first = first or last
                    k += 1
    end = time.perf_counter()
    first = first or end
    return dict(ttft=first - t0, e2e=end - t0, tokens=k,
                tpot=(last - first) / (k - 1) if last is not None and k > 1 else None)


def prompts(a, rng, rep, n):
    if a.prompts:
        pool = [json.loads(l)["prompt"] for l in open(a.prompts)]
        picks = rng.sample(range(len(pool)), min(n, len(pool)))
        base = [pool[i] for i in picks] + [pool[rng.randrange(len(pool))] for _ in range(n - len(picks))]
    else:                                         # random words, about one token each
        words = "the of and to in is was for on as with by at from that this it be are or an".split()
        base = [" ".join(rng.choice(words) for _ in range(a.random_len)) for _ in range(n)]
    return [f"[{a.name} rep {rep} req {i}] " + p for i, p in enumerate(base)]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", help="jsonl with 'prompt'")
    ap.add_argument("--random-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--total", type=int, help="closed loop: this many requests at --concurrency")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--output", type=int, default=1)
    ap.add_argument("--settle", type=float, default=3.0,
                    help="idle seconds before each window and after the last (the server's reports, a "
                         "few per second, must bracket every window)")
    ap.add_argument("--name", default="batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        runs = [(r, a.batch, a.batch) for r in range(a.reps)] if a.total is None else [(0, a.total, a.concurrency)]
        for rep, n, conc in runs:
            ps = prompts(a, rng, rep, n)
            sem = asyncio.Semaphore(conc)

            async def one(p):
                async with sem:
                    return await ask(http, a, p, a.output)
            await asyncio.sleep(a.settle)
            t0 = time.time()
            res = await asyncio.gather(*[one(p) for p in ps])
            t1 = time.time()
            print(f"[window] {t0:.3f} {t1:.3f} {a.name}_r{rep}", flush=True)
            ok = [x for x in res if "ttft" in x]
            if not ok:
                print(f"{a.name} rep {rep}: all {n} requests failed, e.g. {res[0].get('error')}", flush=True)
                rows.append(dict(rep=rep, start=t0, end=t1, results=res))
                continue
            tt = np.array([x["ttft"] for x in ok])
            tp = np.array([x["tpot"] for x in ok if x["tpot"] is not None])
            print(f"{a.name} rep {rep}: {len(ok)}/{n} ok in {t1 - t0:.3f} s; TTFT mean {tt.mean() * 1e3:.1f} "
                  f"max {tt.max() * 1e3:.1f} ms" + (f"; TPOT mean {tp.mean() * 1e3:.2f} ms" if len(tp) else ""),
                  flush=True)
            rows.append(dict(rep=rep, start=t0, end=t1, results=res))
        await asyncio.sleep(a.settle)                # a report after the last window
    if a.out:
        json.dump(dict(args=vars(a), reps=rows), open(a.out, "w"))


if __name__ == "__main__":
    asyncio.run(main())
