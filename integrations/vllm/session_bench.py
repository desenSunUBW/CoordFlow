"""Multi-session load for a vLLM server: more long sessions than fit in GPU memory.

Every session has a long context (``--context`` tokens of text) and comes back
for short turns; a turn's prompt is the session's whole history plus a little
new text, so its K/V is either still on the GPU (prefix-cache hit), in the host
offload store (it must be read back), or gone (the whole prompt is prefilled
again). Sessions are pinned to a data-parallel rank (X-data-parallel-rank), as
a session-affine router would do.

    python session_bench.py --port 8100 --model M --corpus prompts.jsonl \
        --sessions 48 --context 30000 --turns 240 --rate 2 --out result.json

Reports TTFT and TPOT per turn (streamed), for the first pass (every session's
first turn) and for the measured turns.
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


async def turn(http, a, sid, prompt, ranks, out=None):
    t0 = time.perf_counter()
    first = last = None
    n = 0
    body = dict(model=a.model, prompt=prompt, max_tokens=out or a.output, temperature=0, stream=True,
                ignore_eos=True)
    async with http.post(f"http://localhost:{a.port}/v1/completions", json=body,
                         headers={"X-data-parallel-rank": str(sid % ranks)}) as r:
        if r.status != 200:
            return dict(sid=sid, error=f"{r.status} {(await r.text())[:200]}")
        async for line in r.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            if _is_token(json.loads(line[6:])):
                last = time.perf_counter()
                first = first or last
                n += 1
    if first is None:
        return dict(sid=sid, error="no tokens")
    return dict(sid=sid, ttft=first - t0, tpot=(last - first) / max(n - 1, 1), e2e=last - t0,
                tokens=n, start=t0)


def file_sessions(a, rng):
    """--sessions-file (make_sessions.py): a pool of --sessions slots, each holding one real
    session; a measured turn picks a slot at random and sends that session's next turn (its
    whole history so far, then the turn's text); a slot whose session has no turn left takes the
    next session from the file (a new session: a full prefill). Prompts are fixed when the trace
    is planned, so they do not depend on how fast the server answers. --salt goes into every
    session's first token, so runs against one server do not hit each other's cached prefixes.
    --resume: the first pass finds every slot's session already in progress, at a random turn
    (its history up to there is the prompt), as in steady state; otherwise all start at turn 1.
    A session with a "context" (make_sessions.py loogle) asks independent questions about that
    document: every prompt is context + question, nothing accumulates. --cycle: a slot whose
    questions run out asks them again instead of taking a new session, so the slots' documents are
    the whole working set (no prefill of a new document during the measured turns).
    Returns the first pass [(slot, prompt, output)] and the plan [(gap, slot, prompt, output, new)]."""
    pool = [json.loads(l) for l in open(a.sessions_file)]
    st = dict(next=0)
    sess, pos, hist, ctx = [None] * a.sessions, [0] * a.sessions, [""] * a.sessions, [None] * a.sessions

    def step(slot, resume=False):
        if a.cycle and sess[slot] is not None and pos[slot] >= len(sess[slot]):
            pos[slot] = 0                                # --cycle: the same document's questions again
        new = sess[slot] is None or pos[slot] >= len(sess[slot])
        if new:
            s_ = pool[st["next"] % len(pool)]
            sess[slot], ctx[slot], pos[slot] = s_["turns"], s_.get("context"), 0
            hist[slot] = f"[{a.salt + ' ' if a.salt else ''}session {st['next']}] "
            st["next"] += 1
            if resume:                                   # fast-forward to a random turn, keeping one after it
                for t in sess[slot][:rng.randrange(len(sess[slot]) - 1)]:
                    if ctx[slot] is None:
                        hist[slot] += t["text"] + t["reply"]
                    pos[slot] += 1
        t = sess[slot][pos[slot]]
        if ctx[slot] is not None:                        # independent questions about one document
            prompt = hist[slot] + ctx[slot] + t["text"]
        else:
            prompt = hist[slot] + t["text"]
            hist[slot] = prompt + t["reply"]
        pos[slot] += 1
        return prompt, min(int(t["output_tokens"]), a.output_cap or 1 << 30), new
    warm = [(slot, *step(slot, a.resume)[:2]) for slot in range(a.sessions)]
    plan = []
    for _ in range(a.turns):
        slot = rng.randrange(a.sessions)
        plan.append((rng.expovariate(a.rate), slot, *step(slot)))
    return warm, plan


def stats(rows, key):
    v = np.array([r[key] for r in rows if key in r])
    if not len(v):
        return "-"
    f = 1e3 if key == "tpot" else 1.0
    return (f"mean {v.mean() * f:8.2f} p50 {np.percentile(v, 50) * f:8.2f} "
            f"p90 {np.percentile(v, 90) * f:8.2f} p99 {np.percentile(v, 99) * f:8.2f} max {v.max() * f:8.2f}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", help="text for synthetic sessions (or --sessions-file)")
    ap.add_argument("--sessions-file", help="real sessions (make_sessions.py) instead of the corpus")
    ap.add_argument("--sessions", type=int, default=48)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--context", type=int, default=30000)
    ap.add_argument("--grow", type=int, default=150, help="tokens of new text per turn")
    ap.add_argument("--chars-per-token", type=float, default=3.4,
                    help="--corpus characters per token with the model's tokenizer (wikitext, Qwen: 3.4)")
    ap.add_argument("--tokenizer", help="cut --context / --grow by this tokenizer's tokens instead "
                                        "(text whose chars per token vary, e.g. ShareGPT)")
    ap.add_argument("--output", type=int, default=64)
    ap.add_argument("--turns", type=int, default=240)
    ap.add_argument("--rate", type=float, default=2.0, help="measured turns per second")
    ap.add_argument("--new", type=float, default=0.0,
                    help="share of measured turns that open a NEW session (a full-context prefill, "
                         "whose K/V is written to the offload store while others resume)")
    ap.add_argument("--max-context", type=int, default=0,
                    help="--steady: a session whose next turn would pass this many tokens is replaced "
                         "by a new one (a full-context prefill)")
    ap.add_argument("--steady", action="store_true",
                    help="fixed pool of --sessions slots: a new session replaces a random slot "
                         "(its old K/V is never asked for again), returning turns pick a slot; "
                         "the working set stays the same size for the whole run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--salt", default="", help="prefix of every session's first token")
    ap.add_argument("--warm-concurrency", type=int, default=16, help="--sessions-file: first-pass requests in flight")
    ap.add_argument("--resume", action="store_true", help="--sessions-file: sessions start in progress (steady state)")
    ap.add_argument("--cycle", action="store_true", help="--sessions-file: a slot whose turns run out starts its "
                                                         "session over instead of taking a new one")
    ap.add_argument("--output-cap", type=int, default=0, help="--sessions-file: generate at most this many tokens per turn")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.sessions_file:
        return await run_file_sessions(a, rng)
    text = "".join(json.loads(l)["prompt"] for l in open(a.corpus))
    salt = a.salt + " " if a.salt else ""
    if a.tokenizer:                                      # exact token counts, whatever the text
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

        def piece(n):
            m = 6 * n
            while True:
                o = rng.randrange(0, len(text) - m - 1)
                ids = tok(text[o:o + m], add_special_tokens=False)["input_ids"]
                if len(ids) >= n:
                    return tok.decode(ids[:n])
                m *= 2                                   # whitespace-heavy text: a longer slice
    else:
        def piece(n):
            m = int(n * a.chars_per_token)
            o = rng.randrange(0, len(text) - m - 1)
            return text[o:o + m]
    hist = []
    for s in range(a.sessions):                          # distinct text from the first token on
        hist.append(f"[{salt}session {s}] " + piece(a.context))

    def grow(s):
        hist[s] += f"\n\n[turn] " + piece(a.grow)
        return hist[s]

    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0, force_close=True)) as http:
        t0 = time.perf_counter()
        sem = [asyncio.Semaphore(1) for _ in range(a.ranks)]     # first pass: one per rank at a time

        async def first(s):
            async with sem[s % a.ranks]:
                return await turn(http, a, s, hist[s], a.ranks)
        warm = await asyncio.gather(*[first(s) for s in range(a.sessions)])
        print(f"first pass: {a.sessions} sessions x ~{a.context} tokens in {time.perf_counter() - t0:.0f} s; "
              f"errors {sum('error' in r for r in warm)}", flush=True)
        for r in warm:
            if "error" in r:
                print("  ", r, flush=True)
                break
        busy, tasks = set(), []

        async def one(s, new=False):
            try:
                r = await turn(http, a, s, hist[s] if new else grow(s), a.ranks)
            except Exception as e:                       # a dropped connection is one failed turn
                r = dict(sid=s, error=f"{type(e).__name__}: {e}")
            finally:
                busy.discard(s)
            r["new"] = new
            return r
        # The trace is fixed by the seed alone: arrival gaps, which turns open a new
        # session, and which session returns do not depend on how fast the server is
        # (a session may get its next turn while the previous one is still running).
        plan, n = [], a.sessions
        size = [a.context] * a.sessions                  # steady: tokens in each slot's history
        for _ in range(a.turns):
            gap = rng.expovariate(a.rate)
            if a.steady:
                new = rng.random() < a.new
                s = rng.randrange(a.sessions)
                if new or (a.max_context and size[s] + a.grow + 8 > a.max_context):
                    plan.append((gap, ("new", s)))       # a full session would outgrow the cap: a new one
                    size[s] = a.context
                else:
                    plan.append((gap, s))
                    size[s] += a.grow + 8                # the turn's text and its "[turn]" marker
            elif rng.random() < a.new:
                plan.append((gap, None))
                n += 1
            else:
                plan.append((gap, rng.randrange(n)))
        opened = a.sessions
        t0 = time.perf_counter()
        for gap, s in plan:
            await asyncio.sleep(gap)
            if isinstance(s, tuple):                     # steady pool: a new session takes slot s[1]
                hist[s[1]] = f"[{salt}session {opened}] " + piece(a.context)
                opened += 1
                tasks.append(asyncio.create_task(one(s[1], True)))
            elif s is None:                              # a new session arrives
                hist.append(f"[{salt}session {len(hist)}] " + piece(a.context))
                tasks.append(asyncio.create_task(one(len(hist) - 1, True)))
            else:
                tasks.append(asyncio.create_task(one(s)))
        rows = await asyncio.gather(*tasks)
        dur = time.perf_counter() - t0
    ok = [r for r in rows if "error" not in r]
    print(f"measured: {len(ok)}/{len(rows)} turns ok in {dur:.0f} s ({len(ok) / dur:.2f} turns/s)")
    old, new = [r for r in ok if not r.get("new")], [r for r in ok if r.get("new")]
    print(f"  TTFT s   {stats(old, 'ttft')}   (returning sessions, {len(old)} turns)")
    if new:
        print(f"  TTFT s   {stats(new, 'ttft')}   (new sessions, {len(new)})")
    print(f"  TPOT ms  {stats(ok, 'tpot')}")
    ok = old
    print(f"  E2E s    {stats(ok, 'e2e')}")
    tt = np.array([r["ttft"] for r in ok])
    print(f"  turns with TTFT < 0.5 s: {(tt < 0.5).mean():.0%}, 0.5-2 s: {((tt >= 0.5) & (tt < 2)).mean():.0%}, "
          f">= 2 s: {(tt >= 2).mean():.0%}")
    if a.out:
        json.dump(dict(args=vars(a), warm=warm, turns=rows, duration=dur), open(a.out, "w"))


def report(a, warm, rows, dur):
    ok = [r for r in rows if "error" not in r]
    print(f"measured: {len(ok)}/{len(rows)} turns ok in {dur:.0f} s ({len(ok) / dur:.2f} turns/s)")
    old, new = [r for r in ok if not r.get("new")], [r for r in ok if r.get("new")]
    print(f"  TTFT s   {stats(old, 'ttft')}   (returning sessions, {len(old)} turns)")
    if new:
        print(f"  TTFT s   {stats(new, 'ttft')}   (new sessions, {len(new)})")
    print(f"  TPOT ms  {stats(ok, 'tpot')}")
    print(f"  E2E s    {stats(ok, 'e2e')}")
    if a.out:
        json.dump(dict(args=vars(a), warm=warm, turns=rows, duration=dur), open(a.out, "w"))


async def run_file_sessions(a, rng):
    warm_plan, plan = file_sessions(a, rng)
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0, force_close=True)) as http:
        t0 = time.perf_counter()
        sem = asyncio.Semaphore(a.warm_concurrency)    # first pass: fills the caches, one output token

        async def first(slot, prompt, out):
            async with sem:
                return await turn(http, a, slot, prompt, a.ranks, 1)
        warm = await asyncio.gather(*[first(*w) for w in warm_plan])
        print(f"first pass: {a.sessions} sessions in {time.perf_counter() - t0:.0f} s; "
              f"errors {sum('error' in r for r in warm)}", flush=True)

        async def one(slot, prompt, out, new):
            try:
                r = await turn(http, a, slot, prompt, a.ranks, out)
            except Exception as e:                       # a dropped connection is one failed turn
                r = dict(sid=slot, error=f"{type(e).__name__}: {e}")
            r["new"] = new
            return r
        tasks = []
        t0 = time.perf_counter()
        for gap, slot, prompt, out, new in plan:
            await asyncio.sleep(gap)
            tasks.append(asyncio.create_task(one(slot, prompt, out, new)))
        rows = await asyncio.gather(*tasks)
        dur = time.perf_counter() - t0
    report(a, warm, rows, dur)


if __name__ == "__main__":
    asyncio.run(main())
