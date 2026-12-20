"""Fixed-batch KV reload: BATCH returning requests at once, their history in host memory.

Per rep: BATCH documents (salted, so no rep hits another's cache) are prefilled; --flood other
documents push them out of the GPU KV pool into HiCache's host pool; after --settle seconds (the
write-backs drain) all BATCH documents come back at once with a short question, and their TTFT
is measured. --gpu: no flood -- the floor where every history is still on the GPU.

--fresh N: N new documents of the same length come in with the returning batch, ahead of it in the
send order, so their prefill chunks (heavy tensor-parallel all-reduces) run while the returning
histories are loaded back from the host -- the reloads contend with the collectives on the link.
The window then times all BATCH + N requests; each result carries its kind (back / fresh).

--one-flood: every rep's BATCH documents are prefilled first, then one flood pushes them all to the
host, then the reps are measured one after another (settling in between) -- one flood per run
instead of one per rep. A rep's reload brings back only its own histories; the later reps' stay
on the host.

--lens-docs L=path ... (with --flood-docs and --out-prefix): every length in one run, REPS rounds. A
round prefills the BATCH histories of every length, floods once (--flood documents of --flood-docs)
and then measures every length in turn (its histories back, with --fresh new documents of that
length); <out-prefix>_p<L>_fixed.json per length, one rep per round. One flood per round instead of
one per length and rep. The rounds keep the host pool from overflowing: a round writes ~870K tokens
to it (Qwen3-32B at 1K-32K, 4 + 4 documents per length, a 491,520-token flood), under the 70 GB per
rank (~1.15M tokens); two rounds' histories before one flood would not fit, and the host pool would
drop the least recently used -- the histories not yet measured.

First, unless --no-warm, groups of 1, 2, ..., BATCH short new prompts are sent at once, one group
at a time: SGLang specializes some kernels on the prefill batch size (alloc_extend_kernel on
next_power_of_2(bs)), and the first launch of each loads a CUDA module, which synchronizes the
context -- in a cold server it stalls the scheduler for as long as the host loads already queued,
an artifact a long-running server never shows.

  python kv_fixed.py --port 8100 --model Qwen/Qwen3-32B --docs longbench_fixed/Qwen3-30B-A3B_8192.jsonl \
      --batch 16 --flood 60 --reps 3 --out kv_fixed.json

Prints "[window] <start> <end>" (unix seconds) around each measured batch, for lining up the
server's [coordflow-measure] reports.
"""
import argparse
import asyncio
import json
import time

import aiohttp
import numpy as np

QUESTION = "\n\nQuestion: In one sentence, what is the passage above about?\nAnswer:"


def _is_token(chunk):
    """A streamed completion chunk that carries a generated token: its text may decode to "" (a
    special or partial token); the closing chunk (finish_reason set, empty text) does not count."""
    c = chunk["choices"][0] if chunk.get("choices") else {}
    return "text" in c and (c["text"] != "" or c.get("finish_reason") is None)


async def ask(http, a, prompt, n):
    t0 = time.perf_counter()
    first = None
    body = dict(model=a.model, prompt=prompt, max_tokens=n, temperature=0, stream=True, ignore_eos=True)
    try:
        async with http.post(f"http://localhost:{a.port}/v1/completions", json=body) as r:
            if r.status != 200:
                err = f"{r.status} {(await r.text())[:500]}"
                print(f"request failed ({prompt[:40]!r}...): {err}", flush=True)
                return dict(error=err)
            async for line in r.content:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    d = json.loads(line[6:])
                    if "error" in d or d.get("object") == "error":
                        print(f"stream error ({prompt[:40]!r}...): {json.dumps(d)[:500]}", flush=True)
                        return dict(error=json.dumps(d)[:500])
                    if _is_token(d) and first is None:
                        first = time.perf_counter()
    except aiohttp.ClientError as e:                      # the server dropped the connection
        print(f"request failed ({prompt[:40]!r}...): {type(e).__name__}: {e}", flush=True)
        return dict(error=f"{type(e).__name__}: {e}")
    end = time.perf_counter()
    return dict(ttft=(first or end) - t0, e2e=end - t0)


async def many(http, a, prompts, n, conc):
    sem = asyncio.Semaphore(conc)

    async def one(p):
        async with sem:
            return await ask(http, a, p, n)
    return await asyncio.gather(*[one(p) for p in prompts])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--model", required=True)
    ap.add_argument("--docs", help="jsonl with 'prompt' (make_longbench.py --exact)")
    ap.add_argument("--lens-docs", nargs="+", default=[], help="L=path per length: every length in one run")
    ap.add_argument("--flood-docs", help="the flood's documents with --lens-docs")
    ap.add_argument("--out-prefix", default="", help="with --lens-docs: <prefix>_p<L>_fixed.json")
    ap.add_argument("--fresh-docs", help="with --lens-docs: the fresh documents' file (default: the length's own)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--flood", type=int, default=60, help="documents that push the batch out of the GPU")
    ap.add_argument("--fresh", type=int, default=0,
                    help="new documents sent with the returning batch (their prefill contends with its reloads)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--output", type=int, default=16)
    ap.add_argument("--settle", type=float, default=5.0,
                    help="idle seconds before each window (write-backs drain) and after the last (the "
                         "server's reports must bracket every window)")
    ap.add_argument("--gpu", action="store_true", help="floor: no flood, histories stay on the GPU")
    ap.add_argument("--one-flood", action="store_true", help="one flood for all reps (their histories prefilled first)")
    ap.add_argument("--no-warm", action="store_true", help="skip the batch-size warm-up")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.lens_docs:
        return await all_lengths(a)
    docs = [json.loads(l)["prompt"] for l in open(a.docs)]
    one = a.one_flood and not a.gpu
    need = a.reps * (a.batch + a.fresh) + (0 if a.gpu else a.flood * (1 if one else a.reps))
    if len(docs) < need:
        raise SystemExit(f"{a.docs} has {len(docs)} documents, {need} needed")
    rows, k = [], 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     # a new connection per request, as session_bench.py: an idle
                                     # pooled one may be closed by the server's 5 s keep-alive as the
                                     # next phase (after --settle 5 s) reuses it -- "Server disconnected"
                                     connector=aiohttp.TCPConnector(limit=0, force_close=True)) as http:
        if not a.no_warm:                                # every prefill batch size, once
            for g in range(1, a.batch + a.fresh + 1):
                await many(http, a, [f"[warm {g} {i}] Say hello." for i in range(g)], 1, g)
        pre = []
        if one:                                          # every rep's histories, then one flood for all of them
            for rep in range(a.reps):
                pre.append([f"[rep {rep} doc {i}] " + docs[k + i] for i in range(a.batch)])
                k += a.batch
                await many(http, a, pre[-1], 1, 8)
            flood = [f"[flood {i}] " + docs[k + i] for i in range(a.flood)]
            k += a.flood
            await many(http, a, flood, 1, 8)
        for rep in range(a.reps):
            if one:
                batch = pre[rep]
            else:
                batch = [f"[rep {rep} doc {i}] " + docs[k + i] for i in range(a.batch)]
                k += a.batch
                await many(http, a, batch, 1, 8)                 # their KV: GPU, written through to host
            if not a.gpu and not one:
                flood = [f"[rep {rep} flood {i}] " + docs[k + i] for i in range(a.flood)]
                k += a.flood
                await many(http, a, flood, 1, 8)                 # ... now only on the host
            fresh = [f"[rep {rep} fresh {i}] " + docs[k + i] for i in range(a.fresh)]
            k += a.fresh
            await asyncio.sleep(a.settle)
            kinds = ["fresh"] * len(fresh) + ["back"] * len(batch)
            t0 = time.time()
            res = await many(http, a, [p + QUESTION for p in fresh + batch], a.output, len(fresh) + len(batch))
            t1 = time.time()
            for r, kind in zip(res, kinds):
                r["kind"] = kind
            print(f"[window] {t0:.3f} {t1:.3f}", flush=True)
            ok = [r for r in res if "ttft" in r]
            if not ok:
                print(f"rep {rep}: all {a.batch} requests failed, e.g. {res[0].get('error')}", flush=True)
                rows.append(dict(rep=rep, start=t0, end=t1, results=res))
                continue
            tt = np.array([r["ttft"] for r in ok if r["kind"] == "back"] or [float("nan")])
            tf = (f"; fresh TTFT mean {np.mean([r['ttft'] for r in ok if r['kind'] == 'fresh']):.3f} s"
                  if any(r["kind"] == "fresh" for r in ok) else "")
            print(f"rep {rep}: {len(ok)}/{len(res)} ok; TTFT mean {tt.mean():.3f} s, max {tt.max():.3f} s{tf}; "
                  f"batch done in {t1 - t0:.3f} s", flush=True)
            rows.append(dict(rep=rep, start=t0, end=t1, results=res))
        await asyncio.sleep(a.settle)                # a report after the last window
    if a.out:
        json.dump(dict(args=vars(a), reps=rows), open(a.out, "w"))


async def measure(http, a, tag, batch, fresh):
    """One window: the returning batch first, the fresh documents 30 ms later -- under SGLang's FCFS the returning
    requests (a few new tokens each) are then admitted with the first fresh prefill chunk in one batch, so their
    loads run beside its all-reduces; sent the other way round, the fresh chunks fill the token budget and the
    returning requests wait until every fresh prefill is done, no overlap. Every request's kind kept."""
    await asyncio.sleep(a.settle)
    kinds = ["back"] * len(batch) + ["fresh"] * len(fresh)
    t0 = time.time()
    back = [asyncio.create_task(ask(http, a, p + QUESTION, a.output)) for p in batch]
    await asyncio.sleep(0.03)
    new = [asyncio.create_task(ask(http, a, p + QUESTION, a.output)) for p in fresh]
    res = await asyncio.gather(*back, *new)
    t1 = time.time()
    for r, kind in zip(res, kinds):
        r["kind"] = kind
    print(f"[window] {t0:.3f} {t1:.3f}", flush=True)
    ok = [r for r in res if "ttft" in r]
    if ok:
        tt = np.array([r["ttft"] for r in ok if r["kind"] == "back"] or [float("nan")])
        tf = (f"; fresh TTFT mean {np.mean([r['ttft'] for r in ok if r['kind'] == 'fresh']):.3f} s"
              if any(r["kind"] == "fresh" for r in ok) else "")
        print(f"{tag}: {len(ok)}/{len(res)} ok; TTFT mean {tt.mean():.3f} s, max {tt.max():.3f} s{tf}; "
              f"batch done in {t1 - t0:.3f} s", flush=True)
    else:
        print(f"{tag}: all {len(res)} requests failed, e.g. {res[0].get('error')}", flush=True)
    return dict(start=t0, end=t1, results=res)


async def all_lengths(a):
    lens = [int(x.split("=", 1)[0]) for x in a.lens_docs]
    docs = {int(x.split("=", 1)[0]): [json.loads(l)["prompt"] for l in open(x.split("=", 1)[1])] for x in a.lens_docs}
    fdocs = [json.loads(l)["prompt"] for l in open(a.flood_docs)]
    ndocs = [json.loads(l)["prompt"] for l in open(a.fresh_docs)] if a.fresh_docs else None
    nk = 0
    for L in lens:
        if len(docs[L]) < a.reps * (a.batch + a.fresh):
            raise SystemExit(f"length {L}: {len(docs[L])} documents, {a.reps * (a.batch + a.fresh)} needed")
    if len(fdocs) < a.reps * a.flood:
        raise SystemExit(f"{a.flood_docs}: {len(fdocs)} documents, {a.reps * a.flood} needed")
    rows = {L: [] for L in lens}
    k = {L: 0 for L in lens}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0, force_close=True)) as http:
        if not a.no_warm:
            for g in range(1, a.batch + a.fresh + 1):
                await many(http, a, [f"[warm {g} {i}] Say hello." for i in range(g)], 1, g)
        for rnd in range(a.reps):
            hist = {}
            for L in lens:                               # every length's histories: GPU, written through to host
                hist[L] = [f"[L{L} round {rnd} doc {i}] " + docs[L][k[L] + i] for i in range(a.batch)]
                k[L] += a.batch
                await many(http, a, hist[L], 1, 8)
            flood = [f"[round {rnd} flood {i}] " + fdocs[rnd * a.flood + i] for i in range(a.flood)]
            await many(http, a, flood, 1, 8)             # ... now only on the host
            for L in lens:
                if ndocs:
                    fresh = [f"[L{L} round {rnd} fresh {i}] " + ndocs[nk + i] for i in range(a.fresh)]
                    nk += a.fresh
                else:
                    fresh = [f"[L{L} round {rnd} fresh {i}] " + docs[L][k[L] + i] for i in range(a.fresh)]
                    k[L] += a.fresh
                row = await measure(http, a, f"L{L} round {rnd}", hist[L], fresh)
                rows[L].append(dict(rep=rnd, **row))
        await asyncio.sleep(a.settle)
    for L in lens:
        json.dump(dict(args={**vars(a), "len": L}, reps=rows[L]), open(f"{a.out_prefix}_p{L}_fixed.json", "w"))


if __name__ == "__main__":
    asyncio.run(main())
