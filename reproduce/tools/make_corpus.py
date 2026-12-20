"""Long-prompt corpus for the session and long-context benchmarks: text cut into documents of
--chars characters, one JSON object per line ({"prompt": ...}). The text is wikitext-103, or with
--sharegpt the ShareGPT conversations, each written as "User: ... / Assistant: ..." turns and
joined in file order (long multi-turn chat history).

  python make_corpus.py --out prompts_long.jsonl            (needs `datasets`, network once)
  python make_corpus.py --sharegpt ShareGPT_V3_unfiltered_cleaned_split.json --n 200 --out corpus_sharegpt.jsonl
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--chars", type=int, default=360000)
ap.add_argument("--sharegpt", help="ShareGPT json (anon8231489123/ShareGPT_Vicuna_unfiltered) instead of wikitext")
a = ap.parse_args()

if a.sharegpt:
    who = {"human": "User", "gpt": "Assistant"}
    convs = (c.get("conversations", []) for c in json.load(open(a.sharegpt)))
    parts, n = [], 0
    for conv in convs:
        t = "".join(f"{who.get(m.get('from'), m.get('from'))}: {m['value']}\n" for m in conv if m.get("value"))
        if t:
            parts.append(t + "\n")
            n += len(t) + 1
            if n >= a.n * a.chars:
                break
    text = "".join(parts)
else:
    from datasets import load_dataset
    text = "".join(r["text"] for r in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train"))
if len(text) < a.n * a.chars:
    raise SystemExit(f"only {len(text)} characters, {a.n * a.chars} needed")
with open(a.out, "w") as f:
    for i in range(a.n):
        f.write(json.dumps({"prompt": text[i * a.chars:(i + 1) * a.chars]}) + "\n")
print(f"wrote {a.n} prompts of {a.chars} characters to {a.out}")
