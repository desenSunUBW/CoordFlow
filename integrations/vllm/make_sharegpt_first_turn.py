"""ShareGPT first human turns (4-1024 tokens) for the offline expert-offload batches, as a vLLM
`custom` dataset ({"prompt", "output_tokens"} per line). FluxMoE's offline workload is ShareGPT
prompts with a fixed output length; vLLM's sharegpt loader drops every sample once prompt +
output > 2048, so a fixed 4096-token output needs this file.

  python make_sharegpt_first_turn.py --sharegpt ShareGPT_V3_unfiltered_cleaned_split.json \\
      --model Qwen/Qwen3-30B-A3B --out sharegpt_first_turn.jsonl
"""
import argparse
import json
import random
import statistics

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--sharegpt", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=4000)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
d = json.load(open(a.sharegpt))
random.Random(0).shuffle(d)
out, lens = [], []
for c in d:
    conv = c.get("conversations") or []
    if len(conv) < 2 or conv[0].get("from") != "human":
        continue
    n = len(tok(conv[0]["value"]).input_ids)
    if 4 <= n <= 1024:
        out.append({"prompt": conv[0]["value"], "output_tokens": len(tok(conv[1]["value"]).input_ids)})
        lens.append(n)
    if len(out) >= a.n:
        break
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"{len(out)} prompts; prompt tokens mean {statistics.mean(lens):.1f} median {statistics.median(lens)} "
      f"max {max(lens)}")
