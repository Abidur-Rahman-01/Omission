"""Scores of restoration on VQA v2 questions, rules G0-G3 (spec docs/superpowers/specs/2026-12-29-restoration-vqa.md).

    .venv/Scripts/python.exe scripts/om_vqa_eval.py --split dev|test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

MODELS = ["llava", "qwen", "qwen7b", "internvl"]
ALPHAS = (2, 4, 8, 16, 32)
BASE = ROOT / "outputs/omission/vqa"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    args = parser.parse_args()
    from fcct.io import write_json
    from fcct.om_restore_gen import vqa_accuracy
    from fcct.rb_metrics import cluster_bootstrap
    from om_w1_eval import holm
    alphas = json.loads((BASE / "alpha.json").read_text(encoding="utf-8")) if (BASE / "alpha.json").exists() else {}
    result, pvals = {}, {}
    for model in MODELS:
        path = BASE / model / f"{args.split}_results.jsonl"
        if not path.exists():
            continue
        got = {r["question_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        qs = json.loads((BASE / model / f"{args.split}_plan.json").read_text(encoding="utf-8"))["questions"]
        if any(q["question_id"] not in got for q in qs):
            print(f"{model} {args.split}: incomplete ({len(got)}/{len(qs)})", flush=True)
            continue
        names = list(got[qs[0]["question_id"]]["answers"])
        S = {n: np.array([100 * vqa_accuracy(got[q["question_id"]]["answers"][n], q["answers"]) for q in qs]) for n in names}
        kind, small = np.array([q["kind"] for q in qs]), np.array([q["small"] for q in qs])
        group = np.array([str(q["image_id"]) for q in qs])
        if args.split == "dev":
            gain = {a: float((S[f"boost:own:x{a}"] - S[f"boost:shift:x{a}"]).mean()) for a in ALPHAS}
            alphas[model] = max(ALPHAS, key=lambda a: (round(gain[a], 9), -a))
            g0 = [r["own_generation"] == r["answers"]["sham"] for r in got.values() if "own_generation" in r]
            print(model, len(qs), "G0", f"{sum(g0)}/{len(g0)}", "alpha", alphas[model],
                  {n: {k: round(float(S[n][kind == k].mean()), 1) for k in ("open", "count")} for n in names}, flush=True)
            continue
        a, entry, pvals[model] = alphas[model], {}, {}
        own, shift, rand = (f"boost:{c}:x{a}" for c in ("own", "shift", "rand"))

        def ci(x, y, m):
            d, draws = (S[x] - S[y])[m], []
            s = cluster_bootstrap(lambda i: draws.append(float(d[i].mean())) or draws[-1], group[m], n=2000, seed=17)
            v = np.array(draws[:-1])
            return {**{k: s[k] for k in ("estimate", "lo", "hi")}, "p": float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}

        for name, m in (("open", kind == "open"), ("count", kind == "count"), ("open_small", (kind == "open") & small),
                        ("open_larger", (kind == "open") & ~small), ("count_small", (kind == "count") & small)):
            e = {"n": int(m.sum()), "accuracy": {n: float(S[n][m].mean()) for n in names},
                 "own_minus_sham": ci(own, "sham", m), "own_minus_shift": ci(own, shift, m), "own_minus_rand": ci(own, rand, m),
                 "read_only_minus_sham": ci("read_only:own", "sham", m)}
            wrong, right = m & (S["sham"] == 0), m & (S["sham"] == 100)
            e["n_wrong"], e["n_right"] = int(wrong.sum()), int(right.sum())
            e["fixed"] = {n: 100 * float((S[n][wrong] == 100).mean()) for n in names}
            e["broken"] = {n: 100 * float((S[n][right] == 0).mean()) for n in names}
            e["holds"] = bool(e["own_minus_sham"]["lo"] > 0 and e["own_minus_shift"]["lo"] > 0)
            entry[name] = e
            pvals[model][name] = max(e["own_minus_sham"]["p"], e["own_minus_shift"]["p"])
            f = lambda s: f"{s['estimate']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]"
            print(f"{model} a={a} {name} n={e['n']} sham {e['accuracy']['sham']:.1f} own-sham {f(e['own_minus_sham'])} own-shift "
                  f"{f(e['own_minus_shift'])} read_only-sham {f(e['read_only_minus_sham'])} fixed own/shift {e['fixed'][own]:.1f}/"
                  f"{e['fixed'][shift]:.1f} of {e['n_wrong']}, broken {e['broken'][own]:.1f}/{e['broken'][shift]:.1f} of {e['n_right']}", flush=True)
        result[model] = {"alpha": a, **entry}
    if args.split == "dev":
        write_json(BASE / "alpha.json", alphas)
        return
    for name in ("open", "count"):
        for m, p in holm({m: pvals[m][name] for m in pvals}).items():
            result[m][name]["p_holm"] = p
    write_json(ROOT / "outputs/omission/vqa.json", result)


if __name__ == "__main__":
    main()
