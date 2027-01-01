"""Object-prior control for the R1 comparisons (descriptive, post hoc).

    .venv/Scripts/python.exe -u scripts/om_prior_check.py

A probe that sees the asked object (the last-token probe Q, or a per-category MIL probe with its bias) can score
"is this category usually present?" without looking at the image. Pooled AUROC rewards that prior whenever the
positives and negatives being compared come from different categories, which is the case for small-object
subsets. The within-category AUROC counts only (positive, negative) pairs of the same object category, so a
category prior cannot help. For every stage and the answer margin it reports pooled and within-category AUROC on
all unique questions and on small-object positives (smallest area fifth, two smallest fifths) against all
negatives, with image-clustered bootstrap CIs of the difference to the answer.
Writes outputs/omission/prior_check.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

N_BOOT = 2000
MODELS = ("llava", "qwen", "qwen7b", "internvl")
STAGES = ("Q", "E_full", "P_full", "E_matched")
# Review follow-ups, included when present: (name, probe directory, file stem).
EXTRA = (("E_full_x", "probes_x", "E_full"), ("P_full_x", "probes_x", "P_full"), ("E_mlp", "probes_mlp", "E_mlp"))


def within_category_auroc(score, y, category) -> float:
    """P(score_pos > score_neg) over (positive, negative) pairs of the same category; ties count one half."""
    concordant, pairs = 0.0, 0
    for c in np.unique(category):
        m = category == c
        pos, neg = score[m & y], score[m & ~y]
        if len(pos) == 0 or len(neg) == 0:
            continue
        both = np.concatenate([neg, pos])
        ranks = _ranks(both)
        r_pos = ranks[len(neg):].sum()
        concordant += r_pos - len(pos) * (len(pos) + 1) / 2
        pairs += len(pos) * len(neg)
    if pairs == 0:
        raise ValueError("no same-category pairs")
    return concordant / pairs


def _ranks(x):
    """1-based ranks, ties get their average rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    return (upper - (counts - 1) / 2)[inverse]


def main():
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import scale, unique_first
    from fcct.rb_data import question_object
    from fcct.rb_metrics import auroc, cluster_bootstrap

    test = read_jsonl(ROOT / "data/fcct/pope.jsonl")
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    areas = json.loads((ROOT / "data/fcct/object_areas.json").read_text(encoding="utf-8"))
    ids = [r["sample_id"] for r in test]
    groups = np.array([str(r["image_id"]) for r in test])
    keep = np.array([i in repope for i in ids])
    y = np.array([repope.get(i) == "yes" for i in ids])
    category = np.array([question_object(r) for r in test])
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    unique = unique_first(keys) & keep
    positives = unique & y
    area = np.array([areas.get(i, np.nan) for i in ids])
    with_area = positives & np.isfinite(area)
    edges = np.quantile(area[with_area], [0, 0.2, 0.4])
    q1 = with_area & (area < edges[1])
    q1q2 = with_area & (area < edges[2])
    negatives = unique & ~y
    subsets = {"all": unique, "q1": q1 | negatives, "q1q2": q1q2 | negatives}

    result = {"n_boot": N_BOOT, "note": __doc__.split("\n\n")[1].replace("\n", " ")}
    for model in MODELS:
        readback = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")
        if list(readback["ids"]) != ids:
            raise ValueError(f"{model}: read-back scores not aligned with pope.jsonl")
        O = readback["output"]
        scores = {"Q": readback["probe_best"]}
        for stage in STAGES[1:]:
            npz = np.load(ROOT / "outputs/omission" / model / "base/probes" / f"{stage}.npz")
            if list(npz["test_ids"]) != ids:
                raise ValueError(f"{model}/{stage} not aligned")
            scores[stage] = npz["test"]
        for name, folder, stem in EXTRA:
            path = ROOT / "outputs/omission" / model / "base" / folder / f"{stem}.npz"
            if path.exists():
                npz = np.load(path)
                if list(npz["test_ids"]) != ids:
                    raise ValueError(f"{model}/{name} not aligned")
                scores[name] = npz["test"]
        entry = {}
        for sub, mask in subsets.items():
            idx = np.flatnonzero(mask)
            g, yy, cc, oo = groups[idx], y[idx], category[idx], O[idx]
            entry[sub] = {"n_pos": int(yy.sum()), "n_neg": int((~yy).sum()),
                          "answer": {"pooled": 100 * auroc(oo, yy), "within_category": 100 * within_category_auroc(oo, yy, cc)}}
            for name, s in scores.items():
                ss = s[idx]
                entry[sub][name] = {
                    "pooled": 100 * auroc(ss, yy),
                    "within_category": 100 * within_category_auroc(ss, yy, cc),
                    "pooled_delta": scale(cluster_bootstrap(lambda i: auroc(ss[i], yy[i]) - auroc(oo[i], yy[i]), g,
                                                            n=N_BOOT, seed=17)),
                    "within_delta": scale(cluster_bootstrap(
                        lambda i: within_category_auroc(ss[i], yy[i], cc[i]) - within_category_auroc(oo[i], yy[i], cc[i]),
                        g, n=N_BOOT, seed=17))}
            print(f"{model}/{sub}: answer pooled {entry[sub]['answer']['pooled']:.2f} within "
                  f"{entry[sub]['answer']['within_category']:.2f}", flush=True)
            for name in scores:
                e = entry[sub][name]
                p, w = e["pooled_delta"], e["within_delta"]
                print(f"   {name:10} pooled {p['estimate']:+.2f} [{p['lo']:+.2f},{p['hi']:+.2f}]   within-category "
                      f"{w['estimate']:+.2f} [{w['lo']:+.2f},{w['hi']:+.2f}]", flush=True)
        result[model] = entry
    write_json(ROOT / "outputs/omission/prior_check.json", result)
    print("OM_PRIOR_CHECK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
