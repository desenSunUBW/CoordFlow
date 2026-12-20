#!/usr/bin/env python3
"""The paper's end-to-end and ablation tables, recomputed from the raw results under $OUT.

  python reproduce/summarize.py [--out DIR] [--layout paper|runner] [s1 s2 s3 s4 s5 ablation ...]

--layout runner (the default) reads the tags that reproduce/run_*.sh write; --layout paper reads the
tags of the original October 2026 runs and is kept only for the authors' archive. Every ratio is baseline / ours, so > 1 means ours is faster; cells are means over reps
(S5: median over reps, as ThunderEP reports it).

Metrics per scenario:
  S1  median denoising step (s), step 0 excluded             SGLang perf dump  <tag>.perf.json
  S2  TTFT mean / p99, TPOT mean / p99 (ms)                  vllm bench serve  <tag>_r<rate>.json
  S3  the same, over every measured turn                     session_bench     <tag>_q<rate>_r<rep>.json
  S4  the same                                               vllm bench serve  <tag>_q<rate>_r<rep>.json
  S5  prefill batch time (s), batch 24 at each length        vllm bench serve  <tag>_p<len>_r<rep>.json
"""
import argparse
import glob
import json
import os
import re
import statistics

QWEN3, OLMOE = "Qwen3-30B-A3B", "OLMoE-1B-7B-0924"
QWEN32, CODELLAMA = "Qwen3-32B", "CodeLlama-34b-Instruct-hf"
S1_CFGS = ["flux_b4", "flux_b8", "flux_b16", "ltx_768x512", "ltx_1280x704", "ltx_1536x768"]


# ---- tags: where each cell's files are, for the paper's runs and for reproduce/run_*.sh

def tag_s1(layout, cfg, arm):
    if layout == "paper" and arm == "ours":
        return f"s1r_{cfg}_ours"                     # rerun_1021: ours after the 10-20 fixes
    return f"s1_{cfg}_{arm}"


def tag_s2(layout, model, ds, arm):
    if layout == "runner":
        return f"s2_{model}_{ds}_{arm}"
    if model == OLMOE:
        return f"s2o_{ds}_{arm}"                     # olmoe_1027
    if ds == "loogle":
        return f"s2l_{model}_loogle_{arm}"           # night2b_1023
    return f"s2n_{model}_{ds}_{arm}"                 # s2_rerun (prefix caching off)


def tag_s3(layout, model, arm, ds="loogle"):
    if ds == "longbench":                            # lb_loogle_1031 (the same tag in both layouts)
        return f"s3lb_{model}_{arm}"
    if layout == "paper" and model == CODELLAMA:
        return f"s3r_{model}_{arm}"                  # rerun_1102: seeds 1 and 9 (seed 2's trace is an outlier)
    if layout == "paper" and model == QWEN32 and arm == "sglang":
        return f"s3l_{model}_sglang"                 # night_1023 (s3_final reran Strata and ours only)
    return f"s3n_{model}_{arm}" if layout == "paper" else f"s3_{model}_{arm}"


def tag_s4(layout, model, ds, arm):
    if layout == "runner":
        return f"s4_{model}_{ds}_{arm}"
    if ds == "loogle":                               # OLMoE lb_loogle_1031; Qwen3 rerun_1102 (300 requests)
        return f"s4l_{model}_loogle_{arm}" if model == OLMOE else f"s4lx_{model}_loogle_{arm}"
    if arm == "vllm":                                # eplbnccl_1030: vLLM's transfer on NCCL (earlier: gloo staging)
        return f"s4n_{model}_{ds}_vllm"
    if model == OLMOE:
        return f"s4o_{ds}_{arm}"                     # s4o_1027b
    if ds == "sharegpt":                             # baselines 10-17; ours on the current code, night2b
        return f"s4d_{model}_sharegpt_ours" if arm == "ours" else f"s4_{model}_sharegpt_{arm}"
    # LongBench at a rearrangement every 1500 steps: baselines after_s5 (s4b), ours rerun_1023 (s4c)
    return f"s4c_{model}_longbench_ours" if arm == "ours" else f"s4b_{model}_longbench_{arm}"


def tag_s5(layout, model, arm):
    if layout == "paper" and arm == "vllm":         # fill3_1103, on s5g's code; s5f (10-23) ran OLMoE 8-22% slow
        return f"s5lad_{model}_vllm"
    return f"s5g_{model}_{arm}" if layout == "paper" else f"s5_{model}_{arm}"


# ---- readers

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def serving(path):
    d = json.load(open(path))
    return [d["mean_ttft_ms"], d["p99_ttft_ms"], d["mean_tpot_ms"], d["p99_tpot_ms"]]


def sessions(path):
    t = [x for x in json.load(open(path))["turns"] if x.get("ttft") is not None]
    ttft = [x["ttft"] * 1e3 for x in t]
    tpot = [x["tpot"] * 1e3 for x in t if x.get("tpot") is not None]
    return [mean(ttft), pct(ttft, 99), mean(tpot), pct(tpot, 99)]


def by_rate(pattern, rx, reader):
    """{rate: [metrics averaged over reps]} for files matching pattern; rx captures the rate."""
    cells = {}
    for p in glob.glob(pattern):
        m = re.search(rx, os.path.basename(p))
        if m:
            cells.setdefault(m.group(1), []).append(reader(p))
    return {r: [mean([v[i] for v in vs]) for i in range(4)] + [len(vs)] for r, vs in cells.items()}


def step_median(root, tag):
    out = []
    for p in sorted(glob.glob(f"{root}/{tag}_r*.perf.json")):
        st = [s["duration_ms"] for s in json.load(open(p)).get("denoise_steps_ms", []) if s["step"] >= 1]
        if st:
            out.append(statistics.median(st) / 1e3)
    return out


NAMES = {"fluxmoe": "FluxMoE", "vllmo": "vLLM-O", "strata": "Strata", "sglang": "SGLang", "director": "Director",
         "vllm": "vLLM", "thunderep": "ThunderEP", "variopath": "VarioPath", "layerwise": "layerwise",
         "chunkflow": "ChunkFlow", "L1": "D1 only"}


def table(title, header, rows):
    """A markdown table (readable in a terminal too)."""
    print(f"\n**{title}**\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    if not rows:
        print("| (no results) |" + " |" * (len(header) - 1))


def serving_table(title, cells, baselines, key="rate"):
    """cells: {arm: {rate: metrics}}. Ours in ms, then baseline / ours per metric."""
    header = [key, "reps", "ours TTFT mean", "p99", "TPOT mean", "p99"]
    for b in baselines:
        header += [f"vs {NAMES[b]}: TTFT mean", "p99", "TPOT mean", "p99"]
    rows, ours = [], cells.get("ours", {})
    for r in sorted(ours, key=float):
        o = ours[r]
        row = [r, str(o[4]), f"{o[0]:.0f}", f"{o[1]:.0f}", f"{o[2]:.1f}", f"{o[3]:.1f}"]
        for b in baselines:
            x = cells.get(b, {}).get(r)
            row += [f"{x[i] / o[i]:.2f}" for i in range(4)] if x else ["missing"] * 4
        rows.append(row)
    table(title, header, rows)


# ---- scenarios

def s1(out, layout):
    root = f"{out}/diffusion"
    rows = []
    for cfg in S1_CFGS:
        t = {a: step_median(root, tag_s1(layout, cfg, a)) for a in ("layerwise", "chunkflow", "ours")}
        o = mean(t["ours"])
        rows.append([cfg] + ["/".join(f"{x:.3f}" for x in t[a]) or "missing" for a in t] +
                    [f"{mean(t[b]) / o:.2f}" for b in ("layerwise", "chunkflow")])
    table("S1 diffusion weight loading: median step (s) per rep, 4 GPUs",
          ["config", "layerwise", "ChunkFlow", "ours", "vs layerwise", "vs ChunkFlow"], rows)


def s2(out, layout):
    root = f"{out}/moe_offload"
    for model, sets in ((QWEN3, ("loogle", "longbench", "sharegpt")), (OLMOE, ("loogle", "longbench"))):
        for ds in sets:
            cells = {a: by_rate(f"{root}/{tag_s2(layout, model, ds, a)}_rep*_r*.json", r"_r([\d.]+)\.json$", serving)
                     for a in ("ours", "fluxmoe", "vllmo")}
            serving_table(f"S2 expert offload, {model}, {ds}", cells, ("fluxmoe", "vllmo"))


def s3(out, layout):
    root = f"{out}/kv"
    for ds, name in (("loogle", "LooGLE"), ("longbench", "LongBench long sessions")):
        for model in (QWEN32, CODELLAMA):
            cells = {a: by_rate(f"{root}/{tag_s3(layout, model, a, ds)}_q*_r*.json", r"_q([\d.]+)_r\d+\.json$",
                                sessions) for a in ("ours", "strata", "sglang")}
            serving_table(f"S3 KV reload, {model}, {name} (turns/s)", cells, ("strata", "sglang"))


def s4(out, layout):
    root = f"{out}/eplb"
    for model in (QWEN3, OLMOE):
        for ds in ("sharegpt", "longbench", "loogle"):
            cells = {a: by_rate(f"{root}/{tag_s4(layout, model, ds, a)}_q*_r*.json", r"_q([\d.]+)_r\d+\.json$", serving)
                     for a in ("ours", "director", "vllm")}
            serving_table(f"S4 EPLB, {model}, {ds}", cells, ("director", "vllm"))


def s5_times(root, tag):
    """{prompt tokens: median batch time (s)} of one arm."""
    per = {}
    for p in glob.glob(f"{root}/{tag}_p*_r*.json"):
        n = int(re.search(r"_p(\d+)_r\d+\.json$", p).group(1))
        per.setdefault(n, []).append(json.load(open(p))["duration"])
    return {n: statistics.median(v) for n, v in per.items()}


def s5(out, layout):
    root = f"{out}/moe_exchange"
    sets = [("LongBench", lambda model, a: tag_s5(layout, model, a))]
    if layout == "paper":
        sets.append(("LooGLE", lambda model, a: f"s5lg_{model}_{a}"))
    for name, tag in sets:
        rows = []
        for model in (QWEN3, OLMOE):
            t = {a: s5_times(root, tag(model, a)) for a in ("ours", "vllm", "thunderep", "variopath")}
            for n in sorted(t["ours"]):
                o = t["ours"][n]
                rows.append([model, str(n), f"{o:.3f}"] + [f"{t[b][n] / o:.2f}" if n in t[b] else "missing"
                                                           for b in ("vllm", "thunderep", "variopath")])
        table(f"S5 MoE exchange, {name} batches: prefill batch time (s), batch 24, median over reps",
              ["model", "tokens", "ours (s)", "vs vLLM", "vs ThunderEP", "vs VarioPath"], rows)


def ablation(out, layout):
    """Each ladder starts at the e2e baseline cell and ends at the e2e ours cell (same code)."""
    d = f"{out}/diffusion"
    ab = "ab1b" if layout == "paper" else "ab1"
    rungs = [("L0 layerwise (e2e)", tag_s1(layout, "flux_b8", "layerwise"))] + \
            [(f"L{i} +D{i}" + (" (= ours)" if i == 3 else ""), f"{ab}_flux_b8_L{i}") for i in (1, 2, 3)] + \
            [("ref: CE only, concurrent", f"{ab}_flux_b8_L0")]
    table("S1 ladder, FLUX b8: median step (s) per rep", ["rung", "step (s)"],
          [[name, "/".join(f"{x:.3f}" for x in step_median(d, tag)) or "missing"] for name, tag in rungs])

    def ladder(title, rungs, reader, rx):
        rows = []
        for name, pattern in rungs:
            c = by_rate(pattern, rx, reader)
            rows += [[name, r, str(v[4]), f"{v[0]:.0f}", f"{v[1]:.0f}", f"{v[2]:.1f}", f"{v[3]:.1f}"]
                     for r, v in sorted(c.items())] or [[name, "missing", "", "", "", "", ""]]
        table(title, ["rung", "rate", "reps", "TTFT mean (ms)", "p99", "TPOT mean (ms)", "p99"], rows)

    o, e, k = f"{out}/moe_offload", f"{out}/eplb", f"{out}/kv"
    for model, rate in ((QWEN3, "0.57"), (OLMOE, "3.89")):
        pre = ("ab2" if model == QWEN3 else "ab2o") if layout == "paper" else f"ab2_{model}"
        ladder(f"S2 ladder, {model}, LongBench at {rate} req/s: L0 = FluxMoE; L1 +D1 (exclusion, unsliced); L2 +D2 (= ours)",
               [(f"L{i}", f"{o}/{pre}_L{i}_rep*_r{rate}.json") for i in (0, 1, 2)], serving, r"_r([\d.]+)\.json$")
    rate = "1.06"
    pre = "ab3n" if layout == "paper" else "ab3"
    ladder(f"S3 ladder, {QWEN32}, LooGLE at {rate} turns/s: L0 = e2e SGLang; L1 = CE + leases (D1); L2 = ours",
           [("L0 SGLang (e2e)", f"{k}/{tag_s3(layout, QWEN32, 'sglang')}_q{rate}_r*.json"),
            ("ref: CE batched copies", f"{k}/{'ab3l' if layout == 'paper' else 'ab3'}_CE_q{rate}_r*.json"),
            ("L1 +D1", f"{k}/{pre}_L1_q{rate}_r*.json"),
            ("L2 ours (e2e)", f"{k}/{tag_s3(layout, QWEN32, 'ours')}_q{rate}_r*.json")],
           sessions, r"_q([\d.]+)_r\d+\.json$")
    for model, rate in ((QWEN3, "0.95"), (OLMOE, "10.48")):
        pre = ("ab4c" if model == QWEN3 else "ab4o") if layout == "paper" else f"ab4_{model}"
        ladder(f"S4 ladder, {model}, LongBench at {rate} req/s: L0 = e2e vLLM; L1 +D1 (CE stop-the-world in rotation); "
               f"L2 +D2 (paced); L3 +D3 (= ours)",
               [("L0 vLLM (e2e)", f"{e}/{tag_s4(layout, model, 'longbench', 'vllm')}_q{rate}_r*.json"),
                ("L1", f"{e}/{pre}_L1_q{rate}_r*.json"), ("L2", f"{e}/{pre}_L2_q{rate}_r*.json"),
                ("L3 ours (e2e)", f"{e}/{tag_s4(layout, model, 'longbench', 'ours')}_q{rate}_r*.json"),
                ("ref: Director (e2e)", f"{e}/{tag_s4(layout, model, 'longbench', 'director')}_q{rate}_r*.json")],
               serving, r"_q([\d.]+)_r\d+\.json$")
    if layout == "paper":
        s = f"{out}/moe_exchange"
        for model in (QWEN3, OLMOE):
            t = {name: s5_times(s, tag) for name, tag in (("L0 vLLM (e2e)", tag_s5(layout, model, "vllm")),
                                                          ("D1 only (CE, one flow at a time)", f"s5lad_{model}_ce_serial"),
                                                          ("D3 without D1 (concurrent schedule)", f"s5lad_{model}_ours_conc"),
                                                          ("ours (e2e)", tag_s5(layout, model, "ours")))}
            lens = sorted(t["ours (e2e)"])
            table(f"S5 ladder, {model}, LongBench batches: batch time (s), median over reps", ["rung"] + [str(n) for n in lens],
                  [[name] + [f"{v[n]:.3f}" if n in v else "missing" for n in lens] for name, v in t.items()])


def sensitivity(out, layout):
    """The sweeps of fill_1102 (paper layout only): every point a new run with the same code, 2 reps."""
    if layout != "paper":
        return
    o, e, k, d = f"{out}/moe_offload", f"{out}/eplb", f"{out}/kv", f"{out}/diffusion"
    rx2, rx4 = r"_r([\d.]+)\.json$", r"_q([\d.]+)_r\d+\.json$"
    one = lambda pattern, rx, reader: next(iter(by_rate(pattern, rx, reader).values()), None)
    cells = {a: {f"{float(f) * 100:g}": one(f"{o}/s2frac{f}_{a}_rep*_r0.41.json", rx2, serving)
                 for f in ("0.0625", "0.125", "0.25")} for a in ("ours", "fluxmoe", "vllmo")}
    serving_table(f"S2 offloaded fraction, {QWEN3}, LongBench at 0.41 req/s (12.5% is the e2e setting)", cells,
                  ("fluxmoe", "vllmo"), "experts offloaded (%)")
    cells = {a: {str(n): one(f"{e}/s4iv{n}_{QWEN3}_{a}_q0.95_r*.json", rx4, serving) for n in (500, 1500, 3000)}
             for a in ("ours", "director", "vllm", "L1")}
    serving_table(f"S4 rearrangement interval, {QWEN3}, LongBench at 0.95 req/s, 300 requests (1500 is the e2e "
                  "setting); D1 only = CE stop-the-world in rotation", cells, ("director", "vllm", "L1"), "steps")
    rows = []
    for x, tag in (("0.6", "s1f0.6_flux_b8_ours"), ("0.8 (default)", tag_s1(layout, "flux_b8", "ours")),
                   ("1.0", "s1f1.0_flux_b8_ours"), ("ref: layerwise", tag_s1(layout, "flux_b8", "layerwise")),
                   ("ref: ChunkFlow", tag_s1(layout, "flux_b8", "chunkflow"))):
        rows.append([x, "/".join(f"{v:.3f}" for v in step_median(d, tag)) or "missing"])
    table("S1 gap fill (COORDFLOW_DIT_FILL), FLUX b8: median step (s) per rep", ["fill", "step (s)"], rows)

    def sweep(title, points, rx, reader):
        rows = []
        for x, pattern in points:
            v = one(pattern, rx, reader)
            rows.append([x, str(v[4]), f"{v[0]:.0f}", f"{v[1]:.0f}", f"{v[2]:.1f}", f"{v[3]:.1f}"] if v else [x, "missing"] + [""] * 4)
        table(title, ["setting", "reps", "TTFT mean (ms)", "p99", "TPOT mean (ms)", "p99"], rows)

    sweep(f"S2 gap fill (COORDFLOW_EXPERT_FILL), {QWEN3}, LongBench at 0.57 req/s",
          [(f"{f}" + (" (default)" if f == "0.9" else ""), f"{o}/s2fill{f}_ours_rep*_r0.57.json") for f in ("0.6", "0.9", "1.2")] +
          [("ref: FluxMoE", f"{o}/s2fill_fluxmoe_rep*_r0.57.json")], rx2, serving)
    sweep(f"S3 gap fill (COORDFLOW_SGL_FILL), {QWEN32}, LooGLE at 1.06 turns/s",
          [(f"{f}" + (" (default)" if f == "0.7" else ""), f"{k}/s3fill{f}_{QWEN32}_ours_q1.06_r*.json") for f in ("0.5", "0.7", "0.9")] +
          [("ref: Strata", f"{k}/s3fill_{QWEN32}_strata_q1.06_r*.json")], rx4, sessions)
    for model, rate in ((OLMOE, "13.47"), (QWEN3, "1.2")):
        sweep(f"S4 COORDFLOW_HYBRID gate, {model}, LongBench at {rate} req/s",
              [(f"{h}" + (" (default)" if h == 6144 else ""), f"{e}/s4hyb{h}_{model}_ours_q{rate}_r*.json") for h in (3072, 6144)],
              rx4, serving)

    def reqs(tag, q):
        """Each request's (TTFT, TPOT) in ms; TPOT from its ITLs, as vLLM's own mean and p99."""
        out = []
        for f in sorted(glob.glob(f"{e}/{tag}_q{q}_r*.json")):
            x = json.load(open(f))
            tp = x["tpots_ms"] if "itls" not in x else [   # the compact archives keep tpots_ms instead of itls
                sum(i) / (o - 1) * 1e3 if o and o > 1 else None for i, o in zip(x["itls"], x["output_lens"])]
            out += [(t * 1e3, p) for t, o, p in zip(x["ttfts"], x["output_lens"], tp) if t and t > 0 and o and o > 1]
        return out

    for model, ds, rates in ((QWEN3, "longbench", ("0.4", "0.7", "0.95", "1.2")),
                             (OLMOE, "loogle", ("5.68", "9.46", "13.25", "17.04")),
                             (OLMOE, "longbench", ("4.49", "7.49", "10.48", "13.47"))):
        ref = reqs(f"s4slo_{model}_{ds}_vllm", rates[0])
        if not ref:
            continue
        rt, rp = statistics.median(t for t, _ in ref), statistics.median(p for _, p in ref)
        rows = []
        for q in rates:
            row = [q]
            for arm in ("vllm", "director", "ours"):
                r = reqs(f"s4slo_{model}_{ds}_{arm}", q)
                row.append("/".join(f"{100 * sum(t <= k * rt and p <= k * rp for t, p in r) / len(r):.0f}" for k in (2, 3, 5))
                           if r else "missing")
            rows.append(row)
        table(f"S4 SLO attainment (%), {model}, {ds}: TTFT and TPOT both within k x vLLM's median at {rates[0]} req/s "
              f"({rt:.0f} ms, {rp:.1f} ms), k = 2/3/5", ["rate", "vLLM", "Director", "ours"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("OUT", "coordflow_results"))
    ap.add_argument("--layout", choices=("paper", "runner"), default="runner")
    ap.add_argument("what", nargs="*", default=["s1", "s2", "s3", "s4", "s5", "ablation", "sensitivity"])
    a = ap.parse_args()
    for w in a.what:
        globals()[w](a.out, a.layout)


if __name__ == "__main__":
    main()
