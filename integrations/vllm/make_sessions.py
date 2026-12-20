"""Multi-turn sessions from real data, for session_bench.py --sessions-file.

  python make_sessions.py sharegpt  --model Qwen/Qwen3-32B --data ShareGPT_V3_unfiltered_cleaned_split.json \
      --max-tokens 30000 --min-tokens 4000 --out sessions_sharegpt_qwen3-32b.jsonl
  python make_sessions.py longbench --model Qwen/Qwen3-32B --root <THUDM/LongBench snapshot> \
      --max-tokens 30000 --out sessions_longbench_qwen3-32b.jsonl

Each line is a session: {"turns": [{"text", "reply", "output_tokens"}, ...]}. Turn k's prompt is
the session's history (every earlier turn's text and reply) followed by its own text, so its K/V
up to the previous turn is a prefix-cache hit -- on the GPU, in the host store, or recomputed.
- sharegpt: conversations with >= 2 user turns, in their own order; reply = the assistant's
  original reply, output_tokens = its length (capped at --max-output). The _split file cuts long
  conversations into ~2K-token pieces (ids <conv>_<k>); they are joined back in piece order.
  Only conversations of at least --min-tokens are kept (long sessions: their K/V is re-read).
  --prefix-tokens N: long-context sessions -- conversations joined in file order into one chat;
  a session's first turn carries at least N tokens of earlier turns (text and replies) before its
  own question, so every request's input is > N tokens; real turns follow until the history
  would pass --max-tokens, and the next session starts with the following turns.
- longbench: one session per document. Turn 1 is the document and its question; then --followups
  questions of other samples of the same task (lengths as LongBench's; their wording does not
  matter for serving speed). Output length (--output-len): maxlen, its task's generation cap
  (LongBench's dataset2maxlen), or answer, the reference answer's own length (as sharegpt's
  replies). --tasks keeps only some tasks; --min-tokens only documents at least that long (long
  sessions).
- loogle (bigainlco/LooGLE, --root its data/ directory; Strata's long-document benchmark): one
  session per document, {"context", "turns"}; each turn is one of the document's questions
  (--tasks, default shortdep_qa,longdep_qa) and generates its reference answer's length (capped at
  --max-output). session_bench sends every turn as an independent request, context + question, as
  Strata does (no accumulated history). Documents above --max-tokens (question and answer counted)
  are dropped, or with --cut cut in the middle to fit (LongBench's truncation, for short-context
  models). --flat OUT also writes one request per question, shuffled, for vLLM's
  `bench serve --dataset-name custom --custom-output-len -1`: {"prompt", "output_tokens", "doc"}.
Sessions whose whole history exceeds --max-tokens (the model's tokenizer, every turn's text and
reply counted) are cut: sharegpt drops the later turns, longbench cuts the document in the middle
(LongBench's own truncation).
"""
import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_longbench import MAXLEN, samples  # noqa: E402


def sharegpt(a, tok):
    parts = collections.defaultdict(list)
    for conv in json.load(open(a.data)):
        m = re.match(r"(.+)_(\d+)$", conv.get("id", ""))
        parts[m.group(1) if m else conv.get("id")].append((int(m.group(2)) if m else 0, conv.get("conversations", [])))
    out = []
    for ps in parts.values():
        msgs = [x for _, c in sorted(ps, key=lambda p: p[0]) for x in c]
        if sum(len(x["value"]) for x in msgs) < 3 * a.min_tokens:      # cheap pre-filter on characters
            continue
        pairs = [(msgs[i], msgs[i + 1]) for i in range(len(msgs) - 1)
                 if msgs[i].get("from") == "human" and msgs[i + 1].get("from") == "gpt"]
        turns, total = [], 0
        for u, g in pairs:
            text = f"User: {u['value']}\nAssistant:"
            reply = f" {g['value']}\n"
            n_out = len(tok(g["value"], add_special_tokens=False)["input_ids"])
            n = len(tok(text, add_special_tokens=False)["input_ids"]) + n_out
            if total + n > a.max_tokens or n_out == 0:
                break
            turns.append(dict(text=text, reply=reply, output_tokens=min(n_out, a.max_output)))
            total += n
        if len(turns) >= 2 and total >= a.min_tokens:
            out.append(dict(turns=turns, tokens=total))
            if len(out) >= a.limit:
                break
    return out


def sharegpt_long(a, tok):
    parts = collections.defaultdict(list)
    for conv in json.load(open(a.data)):
        m = re.match(r"(.+)_(\d+)$", conv.get("id", ""))
        parts[m.group(1) if m else conv.get("id")].append((int(m.group(2)) if m else 0, conv.get("conversations", [])))
    n = lambda x: len(tok(x, add_special_tokens=False)["input_ids"])
    out, prefix, np_, turns, total = [], [], 0, [], 0
    for ps in parts.values():
        msgs = [x for _, c in sorted(ps, key=lambda p: p[0]) for x in c]
        for i in range(len(msgs) - 1):
            u, g = msgs[i], msgs[i + 1]
            if u.get("from") != "human" or g.get("from") != "gpt" or not g.get("value"):
                continue
            text, reply = f"User: {u['value']}\nAssistant:", f" {g['value']}\n"
            nt, nr = n(text), n(reply)
            if np_ < a.prefix_tokens:                    # the session's earlier history
                prefix.append(text + reply)
                np_ += nt + nr
                continue
            out_tok = min(nr, a.max_output)
            if (total if turns else np_) + nt + out_tok > a.max_tokens:   # no longer fits: the session ends
                if len(turns) >= 2:
                    out.append(dict(turns=turns, tokens=total))
                    if len(out) >= a.limit:
                        return out
                # the chat goes on in a new session; a prefix that alone is too long is dropped
                prefix, np_ = ([text + reply], nt + nr) if turns else ([], 0)
                turns, total = [], 0
                continue
            if not turns:
                text, total = "".join(prefix) + text, np_
            turns.append(dict(text=text, reply=reply, output_tokens=out_tok))
            total += nt + nr
    return out


def loogle(a, tok):
    by = collections.OrderedDict()
    for task in (a.tasks or "shortdep_qa,longdep_qa").split(","):
        for line in open(os.path.join(a.root, f"{task}.jsonl")):
            r = json.loads(line)
            by.setdefault(r["doc_id"], []).append(r)
    n = lambda x: len(tok(x, add_special_tokens=False)["input_ids"])
    out = []
    for doc, qs in by.items():
        ctx = qs[0]["context"]
        nc = n(ctx)
        if nc < a.min_tokens:
            continue
        qa = []
        for r in qs:
            text, reply = f"\n\nQuestion: {r['question']}\nAnswer:", f" {r['answer']}\n"
            qa.append((text, reply, n(text), max(1, min(n(reply), a.max_output))))
        if a.cut:                                # the document gets what its longest question leaves
            room = a.max_tokens - max(nt + o for _, _, nt, o in qa) - 16
            if room < 256:
                continue
            if nc > room:
                ids = tok(ctx, add_special_tokens=False)["input_ids"]
                ctx = tok.decode(ids[:room // 2]) + tok.decode(ids[-(room - room // 2):])
                nc = n(ctx)
        turns = [dict(text=text, reply=reply, output_tokens=o)
                 for text, reply, nt, o in qa if nc + nt + o <= a.max_tokens]
        if len(turns) >= 2:
            out.append(dict(context=ctx, turns=turns, tokens=nc, doc=doc, title=qs[0].get("title")))
    return out


def longbench(a, tok):
    rng = random.Random(a.seed)
    by_task, seen = {}, set()
    keep = set(a.tasks.split(",")) if a.tasks else None
    for task, s in samples(a.root):
        if keep is None or task in keep:
            by_task.setdefault(task, []).append(s)
    n = lambda x: len(tok(x, add_special_tokens=False)["input_ids"])
    out = []
    for task, ss in by_task.items():
        for s in ss:
            if s["context"] in seen:
                continue
            seen.add(s["context"])
            qa = [(f"\n\nQuestion: {s['input']}\nAnswer:", f" {s['answers'][0]}\n")]
            qa += [(f"\nQuestion: {o['input']}\nAnswer:", f" {o['answers'][0]}\n")
                   for o in rng.sample(ss, min(a.followups, len(ss)))]
            outs = [MAXLEN[task] if a.output_len == "maxlen" else max(1, n(r)) for _, r in qa]
            # the document gets what the questions, the answers and the generated tokens leave
            room = a.max_tokens - sum(n(q) + n(r) + o for (q, r), o in zip(qa, outs)) - 16
            if room < 256:
                continue
            ids = tok(s["context"], add_special_tokens=False)["input_ids"]
            if len(ids) < a.min_tokens:
                continue
            ctx = s["context"] if len(ids) <= room else tok.decode(ids[:room // 2]) + tok.decode(ids[-room // 2:])
            turns = [dict(text=(ctx if i == 0 else "") + q, reply=r, output_tokens=o)
                     for i, ((q, r), o) in enumerate(zip(qa, outs))]
            out.append(dict(turns=turns, tokens=min(len(ids), room) + sum(n(q) + n(r) for q, r in qa), task=task))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["sharegpt", "longbench", "loogle"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", help="sharegpt: ShareGPT_V3_unfiltered_cleaned_split.json")
    ap.add_argument("--root", help="longbench: the THUDM/LongBench snapshot (with data.zip)")
    ap.add_argument("--max-tokens", type=int, required=True, help="a whole session's history")
    ap.add_argument("--max-output", type=int, default=1024)
    ap.add_argument("--prefix-tokens", type=int, default=0,
                    help="sharegpt: long-context sessions, every request's input past this many tokens")
    ap.add_argument("--min-tokens", type=int, default=0,
                    help="keep sessions (sharegpt) / documents (longbench) at least this long")
    ap.add_argument("--tasks", default="", help="longbench: comma list of tasks to keep")
    ap.add_argument("--followups", type=int, default=3)
    ap.add_argument("--output-len", choices=["maxlen", "answer"], default="maxlen",
                    help="longbench: generated tokens per turn, the task's cap or the reference answer's length")
    ap.add_argument("--limit", type=int, default=3000, help="sharegpt: stop after this many sessions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flat", help="loogle: also one request per question here (vLLM custom dataset)")
    ap.add_argument("--cut", action="store_true", help="loogle: cut long documents in the middle, not drop them")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.source == "sharegpt":
        sess = sharegpt_long(a, tok) if a.prefix_tokens else sharegpt(a, tok)
    elif a.source == "loogle":
        sess = loogle(a, tok)
    else:
        sess = longbench(a, tok)
    random.Random(a.seed).shuffle(sess)
    if a.flat:
        reqs = [dict(prompt=s["context"] + t["text"], output_tokens=t["output_tokens"], doc=s["doc"])
                for s in sess for t in s["turns"]]
        random.Random(a.seed).shuffle(reqs)
        with open(a.flat, "w") as f:
            for r in reqs:
                f.write(json.dumps(r) + "\n")
        print(f"{len(reqs)} requests written to {a.flat}")
    with open(a.out, "w") as f:
        for s in sess:
            f.write(json.dumps(s) + "\n")
    t = sorted(s["tokens"] for s in sess)
    nt = sum(len(s["turns"]) for s in sess)
    no = sum(x["output_tokens"] for s in sess for x in s["turns"])
    print(f"{len(sess)} sessions, {nt} turns ({nt / len(sess):.1f} per session); session tokens mean "
          f"{sum(t) / len(t):.0f}, median {t[len(t) // 2]}, max {t[-1]}; output tokens per turn mean "
          f"{no / nt:.1f}; written to {a.out}")


if __name__ == "__main__":
    main()
