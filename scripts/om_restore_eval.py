"""Scores of in-context evidence restoration, rules V0 and A1-A6 (spec docs/superpowers/specs/2026-12-29-context-restoration.md).

    .venv/Scripts/python.exe -u scripts/om_restore_eval.py --split dev    (alpha per model -> restore/alpha.json)
    .venv/Scripts/python.exe -u scripts/om_restore_eval.py --split test   (-> outputs/omission/restore.json)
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
TOLERANCE = {"llava": 0.05, "qwen": 0.30, "qwen7b": 1.0, "internvl": 1.0, "smolvlm": 0.30, "idefics3": 1.0}
ARCH = ["smolvlm", "idefics3"]  # spec 2026-12-29-restoration-architectures.md; --arch writes restore_arch.json
ALPHAS = (2, 4, 8, 16, 32, 64)
N_BOOT, SEED = 2000, 17
BASE = ROOT / "outputs/omission/restore"


def load(model, split):
    """Plan arrays and {condition: margins}, or None if the forwards are incomplete."""
    plan = json.loads((BASE / model / f"{split}_plan.json").read_text(encoding="utf-8"))
    path = BASE / model / f"{split}_results.jsonl"
    if not path.exists():
        return None
    got = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        got[(r["sample_id"], r["role"], r["paired_with"])] = r
    qs = plan["questions"]
    keys = [(q["sample_id"], q["role"], q.get("paired_with")) for q in qs]
    if any(k not in got for k in keys):
        print(f"{model} {split}: incomplete ({sum(k in got for k in keys)}/{len(keys)})", flush=True)
        return None
    R = [got[k] for k in keys]
    names = sorted({n for r in R for n in r["margins"]})
    data = {"f": plan["answer_fpr"], "role": np.array([q["role"] for q in qs]),
            "group": np.array([str(q["image_id"]) for q in qs]), "saved": np.array([q["saved_margin"] for q in qs]),
            "k": np.array([q["k"] for q in qs]), "R": R,
            "m": {n: np.array([r["margins"].get(n, np.nan) for r in R], float) for n in names}}
    return data


def threshold(d, name, i, overall=False):
    """Amendment 1: threshold of a condition at the sham's yes-rate on the same absent questions; 0 for the sham.
    ``overall`` gives the original rule, the answer's FPR over all absent questions of the split."""
    from fcct.om_analysis import threshold_at_fpr
    if name == "sham" and not overall:
        return 0.0
    s = d["m"][name][i]
    neg = np.isfinite(s) & (d["role"][i] == "negative")
    if not neg.any():
        raise ValueError("empty")
    return threshold_at_fpr(s, neg, d["f"] if overall else float((d["m"]["sham"][i][neg] > 0).mean()))


def share(d, name, role, i, overall=False):
    """Percent of ``role`` read as present under a condition at its matched-FPR threshold."""
    s = d["m"][name][i]
    pos = np.isfinite(s) & (d["role"][i] == role)
    if not pos.any():
        raise ValueError("empty")
    return 100 * float((s[pos] > threshold(d, name, i, overall)).mean())


def ranking(d, name, i):
    """AUROC (percent) of misses against absent questions under a condition: no threshold involved."""
    from fcct.rb_metrics import auroc
    s, r = d["m"][name][i], d["role"][i]
    j = np.isfinite(s) & (r != "hit")
    return 100 * auroc(s[j], r[j] == "miss")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--arch", action="store_true")
    args = parser.parse_args()
    models = ARCH if args.arch else MODELS
    alpha_file = BASE / ("alpha_arch.json" if args.arch else "alpha.json")
    from fcct.io import write_json
    from fcct.rb_metrics import cluster_bootstrap
    from om_w1_eval import holm

    data = {m: d for m in models if (d := load(m, args.split)) is not None}
    if args.split == "dev":
        out = {}
        for model, d in data.items():
            every = np.arange(len(d["role"]))
            table = {a: {c: share(d, f"boost:{c}:x{a}", "miss", every) for c in ("own", "shift")} for a in ALPHAS}
            gain = {a: table[a]["own"] - table[a]["shift"] for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: (round(gain[a], 9), -a))
            other = {n: {r: round(share(d, n, r, every), 1) for r in ("miss", "hit")} for n in d["m"]}
            out[model] = {"own_best": best, "n_miss": int((d["role"] == "miss").sum()), "table": table, "all": other}
            print(model, "n", out[model]["n_miss"], "best", best, {a: (round(t["own"], 1), round(t["shift"], 1)) for a, t in table.items()}, flush=True)
            print("   ", {n: v for n, v in other.items() if "boost" not in n}, flush=True)
        if args.arch and set(out) == set(ARCH):  # fixed rule: 32 with fewer than 30 dev misses
            alpha = {m: e["own_best"] if e["n_miss"] >= 30 else 32 for m, e in out.items()}
            write_json(alpha_file, {"alpha": alpha, "dev": out})
            print("alpha", alpha, flush=True)
        if set(out) == set(MODELS):  # fixed rule: InternVL3-8B takes the median of the other three, on the grid
            med = float(np.median([out[m]["own_best"] for m in MODELS[:3]]))
            alpha = {m: out[m]["own_best"] for m in MODELS[:3]}
            alpha["internvl"] = max(a for a in ALPHAS if a <= med)
            write_json(BASE / "alpha.json", {"alpha": alpha, "dev": out})
            print("alpha", alpha, flush=True)
        return

    alpha = json.loads(alpha_file.read_text(encoding="utf-8"))["alpha"]
    result, pvals = {}, {}
    for model, d in data.items():
        a = alpha[model]
        own, shift, rand, other = (f"boost:{c}:x{a}" for c in ("own", "shift", "rand", "other"))
        window = {w: f"boost:own@{w}:x{a}" for w in ("early", "mid", "late")}

        def boot(fn):
            s = cluster_bootstrap(fn, d["group"], n=N_BOOT, seed=SEED)
            return {k: s[k] for k in ("estimate", "lo", "hi")}

        def gap(x, y, role="miss"):
            return boot(lambda i: share(d, x, role, i) - share(d, y, role, i))

        def pvalue(fn):
            """Two-sided bootstrap p: twice the smaller share of resamples on either side of zero."""
            draws = []
            cluster_bootstrap(lambda i: draws.append(fn(i)) or draws[-1], d["group"], n=N_BOOT, seed=SEED)
            v = np.array(draws[:-1])
            return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))

        role, sham = d["role"], d["m"]["sham"]
        miss, hit, neg = role == "miss", role == "hit", role == "negative"
        diff = np.abs(sham - d["saved"])
        v0 = {"max": float(diff.max()), "within": 100 * float((diff <= TOLERANCE[model]).mean()),
              "agreement": 100 * float(((sham > 0) == (d["saved"] > 0)).mean())}

        def drop(i):
            h = i[hit[i]]
            return float(np.mean(d["m"]["knockout:rand"][h] - d["m"]["knockout:own"][h]))

        def overlap(i):
            b, s = d["m"][own][i], d["m"]["isolate:own"][i]
            m = miss[i]
            rb, rs = b > threshold(d, own, i), s > threshold(d, "isolate:own", i)
            if not (m & rs).any() or not (m & ~rs).any():
                raise ValueError("empty")
            return 100 * float(rb[m & rs].mean() - rb[m & ~rs].mean())

        a1, a1r = gap(own, shift), gap(own, rand)
        a1s, a4s = gap(own, "sham"), gap("isolate:own", "sham")
        a3, a4, a6 = gap("read_only:own", "no_mix:own"), gap("isolate:own", "isolate:shift"), boot(drop)
        lens = {n: {r: np.mean([x["lens"][n] for x, q in zip(d["R"], role) if q == r], 0).round(3).tolist()
                    for r in ("miss", "hit", "negative")} for n in ("sham", own, shift, "read_only:own", "isolate:own")}
        result[model] = {
            "alpha": a, "n": {r: int((role == r).sum()) for r in ("miss", "hit", "negative")},
            "images": len(set(d["group"])), "answer_fpr": 100 * d["f"], "V0": v0,
            "recovery": {n: boot(lambda i, n=n: share(d, n, "miss", i)) for n in d["m"]},
            "retention": {n: boot(lambda i, n=n: share(d, n, "hit", i)) for n in d["m"]},
            "recovery_overall_fpr": {n: share(d, n, "miss", np.arange(len(role)), True) for n in d["m"]},
            "auroc_minus_sham": {n: boot(lambda i, n=n: ranking(d, n, i) - ranking(d, "sham", i)) for n in d["m"] if n != "sham"},
            "at_zero": {n: {r: 100 * float((s[(role == r) & np.isfinite(s)] > 0).mean()) for r in ("miss", "hit", "negative")}
                        for n, s in d["m"].items()},
            "A1": {"own_minus_sham": a1s, "own_minus_shift": a1, "own_minus_rand": a1r, "own_minus_other": gap(own, other),
                   "holds": bool(a1["estimate"] >= 10 and a1["lo"] > 0 and a1r["lo"] > 0
                                 and a1s["estimate"] >= 10 and a1s["lo"] > 0)},
            "A3": {"read_only_minus_no_mix": a3,
                   "verdict": "reading" if a3["lo"] > 0 else "mixing" if a3["hi"] < 0 else "unresolved"},
            "A4": {"own_minus_sham": a4s, "own_minus_shift": a4,
                   "holds": bool(a4["estimate"] >= 10 and a4["lo"] > 0 and a4s["estimate"] >= 10 and a4s["lo"] > 0)},
            "A5": {"mid_minus_early": gap(window["mid"], window["early"]), "mid_minus_late": gap(window["mid"], window["late"])},
            "A6": {"knockout_own_minus_rand": a6, "holds": bool(a6["lo"] > 0)},
            "overlap": boot(overlap), "lens": lens}
        pvals[model] = {"A1": max(pvalue(lambda i, c=c: share(d, own, "miss", i) - share(d, c, "miss", i)) for c in ("sham", shift, rand)),
                        "A3": pvalue(lambda i: share(d, "read_only:own", "miss", i) - share(d, "no_mix:own", "miss", i)),
                        "A4": max(pvalue(lambda i, c=c: share(d, "isolate:own", "miss", i) - share(d, c, "miss", i)) for c in ("sham", "isolate:shift")),
                        "A6": pvalue(drop)}
        e, show = result[model], lambda s: f"{s['estimate']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}]"
        print(f"{model} a={a} n={e['n']} V0 {v0}\n   A1 {e['A1']['holds']} own-sham {show(a1s)}, own-shift {show(a1)}, own-rand {show(a1r)}, own-other "
              f"{show(e['A1']['own_minus_other'])}\n   A3 {e['A3']['verdict']} {show(a3)}; A4 {e['A4']['holds']} own-sham {show(a4s)}, own-shift {show(a4)}; "
              f"A6 {e['A6']['holds']} {show(a6)}; overlap {show(e['overlap'])}", flush=True)
        for n in sorted(d["m"]):
            z = e["at_zero"][n]
            print(f"   {n:22s} recovery {show(e['recovery'][n]):22s} retention {show(e['retention'][n]):22s} yes@0 absent {z['negative']:.1f}", flush=True)
    for rule in ("A1", "A3", "A4", "A6"):
        for m, p in holm({m: pvals[m][rule] for m in pvals}).items():
            result[m][rule]["p_holm"] = p
    write_json(ROOT / f"outputs/omission/restore{'_arch' if args.arch else ''}.json", result)


if __name__ == "__main__":
    main()
