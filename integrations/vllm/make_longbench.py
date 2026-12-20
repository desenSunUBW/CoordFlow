"""LongBench (THUDM/LongBench, v1) as a serving workload: one request per sample, for vLLM's
`bench serve --dataset-name custom --custom-output-len -1` (and the session clients).

  python make_longbench.py --model Qwen/Qwen3-30B-A3B --max-tokens 30000 --out longbench_qwen3.jsonl
  python make_longbench.py --model Qwen/Qwen3-30B-A3B --exact 1024,4096,32000 --out 'lb_qwen3_{L}.jsonl'

Each line: {"prompt", "output_tokens", "task", "doc"}.
- prompt: the sample's context and question in a generic template ("{context}\\n\\nQuestion:
  {input}\\nAnswer:"); for serving speed only the length matters, not LongBench's per-task wording.
- output_tokens: LongBench's per-task generation length (its dataset2maxlen).
- Prompts longer than --max-tokens (counted with the model's tokenizer) are cut in the middle,
  first half and last half kept, as LongBench's own evaluation does.
- doc: a hash of the context, so session clients can group the questions asked about one document.
--exact L1,L2,...: fixed-length prompts (prefill at a given sequence length), one file per length
(--out with {L}): every sample at least L tokens long, cut in the middle to L tokens.
English tasks only (the Chinese ones need a Chinese-capable model).
"""
import argparse
import glob
import hashlib
import io
import json
import os
import random
import zipfile

# LongBench's dataset2maxlen, English tasks
MAXLEN = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32,
          "musique": 32, "gov_report": 512, "qmsum": 512, "multi_news": 512, "trec": 64, "triviaqa": 32,
          "samsum": 128, "passage_count": 32, "passage_retrieval_en": 32, "lcc": 64, "repobench-p": 64}


def samples(root):
    """(task, sample) from the downloaded dataset repo: data.zip with data/<task>.jsonl."""
    zips = glob.glob(os.path.join(root, "**", "data.zip"), recursive=True)
    if not zips:
        raise SystemExit(f"no data.zip under {root}")
    with zipfile.ZipFile(zips[0]) as z:
        for name in z.namelist():
            task = os.path.basename(name)[:-len(".jsonl")] if name.endswith(".jsonl") else None
            if task not in MAXLEN:
                continue
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8"):
                yield task, json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, help="prompt tokens after truncation")
    ap.add_argument("--exact", help="comma-separated prompt lengths: one file each (--out containing {L})")
    ap.add_argument("--root", default=os.path.expanduser("~/.cache/huggingface/hub/datasets--THUDM--LongBench"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.exact:
        return exact(a, tok, [int(x) for x in a.exact.split(",")])
    if a.max_tokens is None:
        ap.error("--max-tokens or --exact")
    rows = []
    for task, s in samples(a.root):
        prompt = f"{s['context']}\n\nQuestion: {s['input']}\nAnswer:"
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > a.max_tokens:
            h = a.max_tokens // 2
            prompt = tok.decode(ids[:h]) + tok.decode(ids[-h:])
        rows.append(dict(prompt=prompt, output_tokens=MAXLEN[task], task=task,
                         doc=hashlib.sha1(s["context"].encode()).hexdigest()[:12],
                         prompt_tokens=min(len(ids), a.max_tokens)))
    random.Random(a.seed).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = [r["prompt_tokens"] for r in rows]
    print(f"{len(rows)} requests from {len(set(r['task'] for r in rows))} tasks, {len(set(r['doc'] for r in rows))} "
          f"documents; prompt tokens mean {sum(n) / len(n):.0f}, max {max(n)}; written to {a.out}")


def exact(a, tok, lens):
    rows = {L: [] for L in lens}
    for task, s in samples(a.root):
        ids = tok(f"{s['context']}\n\nQuestion: {s['input']}\nAnswer:", add_special_tokens=False)["input_ids"]
        for L in lens:
            if len(ids) >= L:
                prompt = tok.decode(ids[:L // 2]) + tok.decode(ids[len(ids) - (L - L // 2):])
                rows[L].append(dict(prompt=prompt, output_tokens=1, task=task,
                                    doc=hashlib.sha1(s["context"].encode()).hexdigest()[:12]))
    for L in lens:
        random.Random(a.seed).shuffle(rows[L])
        with open(a.out.format(L=L), "w") as f:
            for r in rows[L]:
                f.write(json.dumps(r) + "\n")
        n = [len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) for r in rows[L][:64]]
        print(f"{L}: {len(rows[L])} prompts from {len(set(r['task'] for r in rows[L]))} tasks, re-tokenized "
              f"length {min(n)}-{max(n)} (first 64); written to {a.out.format(L=L)}")


if __name__ == "__main__":
    main()
