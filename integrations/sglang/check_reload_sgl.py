"""Host-reload correctness for SGLang HiCache with our copy paths.

A prompt is answered (greedy), answered again from the GPU cache (T_gpu), pushed out of
the GPU by other long prompts, then answered from host memory (T_host). Pass when
T_host == T_gpu for every probe and the server log shows host loads happened.

  python check_reload_sgl.py --port 8100 --model Qwen/Qwen3-32B --corpus prompts.jsonl --log server.log
"""
import argparse
import json
import re
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--model", required=True)
ap.add_argument("--corpus", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--probes", type=int, default=3)
ap.add_argument("--flood", type=int, default=24)
ap.add_argument("--chars", type=int, default=90000)
a = ap.parse_args()
text = "".join(json.loads(l)["prompt"] for l in open(a.corpus))


def ask(prompt, n=48):
    req = urllib.request.Request(
        f"http://localhost:{a.port}/v1/completions",
        json.dumps(dict(model=a.model, prompt=prompt, max_tokens=n, temperature=0)).encode(),
        {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["text"]


def loads():
    m = re.findall(r"\[coordflow-sgl\] load #(\d+)", open(a.log, errors="ignore").read())
    return max(map(int, m)) if m else 0


probes = [text[i * a.chars:(i + 1) * a.chars] for i in range(a.probes)]
first = [ask(p) for p in probes]
gpu = [ask(p) for p in probes]
off = a.probes * a.chars
for i in range(a.flood):                                      # push the probes out of the GPU
    ask(text[off + i * a.chars:off + (i + 1) * a.chars], n=1)
before = loads()
host = [ask(p) for p in probes]
after = loads()
same = [h == g for h, g in zip(host, gpu)]
print(f"first==gpu {[f == g for f, g in zip(first, gpu)]}  host==gpu {same}  "
      f"host loads during the host pass: {after - before} (log counts every 1/5/10th)")
print("PASS" if all(same) and after > before else "FAIL")
