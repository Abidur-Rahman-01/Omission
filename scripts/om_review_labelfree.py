"""L1-L3 (docs/superpowers/specs/2026-12-28-label-free.md): a presence read-out fitted on the model's own confident
answers, with no human labels, on COCO and on unlabeled AMBER.

    .venv/Scripts/python.exe -u scripts/om_review_labelfree.py

Writes outputs/omission/review/labelfree.json. Needs the feature stores, head.npz, the B4 AMBER pass and the AMBER
final-layer pass of scripts/om_review_gpu2.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from om_baselines_eval import MODELS, boot, holm, load_gpu
from om_prior_check import within_category_auroc
from om_review_eval import FOLDS, Context, group_folds, rms_norm
from om_review_eval2 import load_gpu_review

OUT = ROOT / "outputs/omission/review"
SPEC = "docs/superpowers/specs/2026-12-28-label-free.md"
L2 = 1e-2


def pseudo(margin, confident=True):
    """Rows kept and their pseudo-labels: the answer's own decisions, the confident half of each class."""
    yhat = margin > 0
    keep = np.ones(len(margin), bool)
    if confident:
        for cls in (True, False):
            m = yhat == cls
            if m.sum() == 0:
                raise ValueError("a pseudo-class is empty")
            keep[m] = np.abs(margin[m]) >= np.median(np.abs(margin[m]))
    return keep, yhat


def yes_rate_threshold(score, margin):
    """tau such that the share of score > tau equals the answer's yes-rate on the same (unlabeled) rows."""
    rate = float((margin > 0).mean())
    return float(np.quantile(score, 1.0 - rate))


def fit_sc(Logistic, Z, margin, confident):
    keep, yhat = pseudo(margin, confident)
    return Logistic().fit(Z[keep], yhat[keep], L2)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_metrics import auroc
    amber = read_jsonl(ROOT / "data/fcct/amber_exist.jsonl")
    ya = np.array([r["label"] == "yes" for r in amber]); ga = np.array([str(r["image_id"]) for r in amber])
    ca = np.array([r["object"] for r in amber]); novel = np.array([not r["in_coco"] for r in amber])
    folds = group_folds(ga)
    result, pfam = {"spec": SPEC, "l2": L2}, {k: {} for k in ("L1", "L2", "L3")}

    def within(A, B, y, c, idx):
        return lambda i: (within_category_auroc(A[idx][i], y[idx][i], c[idx][i])
                          - within_category_auroc(B[idx][i], y[idx][i], c[idx][i]))

    def recall_gap(A, ta, B, tb, pos):
        def stat(i):
            p = i[pos[i]]
            if len(p) == 0:
                raise ValueError("no positives")
            return float((A[p] > ta).mean() - (B[p] > tb).mean())
        return stat

    def fpr_gap(A, ta, B, tb, y):
        return lambda i: float((A[i[~y[i]]] > ta).mean() - (B[i[~y[i]]] > tb).mean())

    def amber_test(S, Oa, tau, extra=None):
        fa = float((Oa[~ya] > 0).mean())
        ts = threshold_at_fpr(S, ~ya, fa)
        out = {"fpr_O": 100 * fa, "auroc_O": 100 * auroc(Oa, ya), "auroc_SC": 100 * auroc(S, ya),
               "at_tau": {"recall_SC": 100 * float((S[ya] > tau).mean()), "fpr_SC": 100 * float((S[~ya] > tau).mean()),
                          "recall_O": 100 * float((Oa[ya] > 0).mean()), "fpr_O": 100 * fa,
                          "flip_share": 100 * float(((S > tau) != (Oa > 0)).mean())}}
        for key, mask in (("all", np.ones(len(ya), bool)), ("novel", novel)):
            pos, sub = ya & mask, np.flatnonzero(mask)
            out[key] = {"recall_O": 100 * float((Oa[pos] > 0).mean()), "recall_SC": 100 * float((S[pos] > ts).mean()),
                        "SC_minus_O": boot(recall_gap(S, ts, Oa, 0.0, pos), ga),
                        "within_SC_minus_O": boot(within(S, Oa, ya, ca, sub), ga[sub])}
            if extra is not None:
                tq = threshold_at_fpr(extra, ~ya, fa)
                out[key]["SC_minus_Qin"] = boot(recall_gap(S, ts, extra, tq, pos), ga)
        out["holds"] = out["all"]["SC_minus_O"]["lo"] > 0 and out["all"]["within_SC_minus_O"]["lo"] > -0.5
        return out

    previous = json.loads((OUT / "labelfree.json").read_text(encoding="utf-8")) if (OUT / "labelfree.json").exists() else {}
    for model in MODELS:
        if model not in args.models:
            if model in previous:
                result[model] = previous[model]
                for rule in ("L1", "L2", "L3"):
                    key = "within_small_SC_minus_O" if rule == "L1" else None
                    e = previous[model]["SC"][rule]
                    pfam[rule][model] = e[key]["p"] if key else e["all"]["SC_minus_O"]["p"]
            continue
        ex = load_gpu_review(model, "amber_exist", [r["sample_id"] for r in amber])
        if ex is None:
            print(f"{model}: AMBER final-layer pass incomplete, skipped", flush=True)
            continue
        ctx = Context(model)
        head = dict(np.load(ROOT / "outputs/readback" / model / "head.npz"))
        first = sorted((ROOT / "outputs/readback" / model / "features/fresh").glob("hidden_*.npy"))[0]
        L = int(np.load(first, mmap_mode="r").shape[1] - 1)
        Z = {s: rms_norm(ctx.st[s].load_layer(L), head) for s in ctx.st}
        Za, Oa = rms_norm(ex["hidden"], head), ex["margin"].astype(np.float64)
        b4 = load_gpu(model, "amber", [r["sample_id"] for r in amber])
        Ha = b4["hidden"].astype(np.float32)
        Qin = np.zeros(len(ya))
        for k in range(FOLDS):
            tr, te = folds != k, folds == k
            Qin[te] = ctx.Logistic().fit(Ha[tr], ya[tr], ctx.l2).decision(Ha[te])
        y, c, O, g, s_idx = ctx.y, ctx.category, ctx.O["fresh"], ctx.groups, ctx.idx_small
        entry = {}
        for variant, confident in (("SC", True), ("SC_all", False)):
            sc = fit_sc(ctx.Logistic, Z["probe_train"], ctx.O["probe_train"], confident)
            S_dev, S = sc.decision(Z["dev"]), sc.decision(Z["fresh"])
            tau = yes_rate_threshold(S_dev, ctx.O["dev"])
            sp = ctx.small_pos
            l1 = {"tau": tau, "pseudo_label_accuracy": 100 * float(((ctx.O["probe_train"] > 0) == ctx.Y["probe_train"])[
                      pseudo(ctx.O["probe_train"], confident)[0]].mean()),
                  "within_small_SC_minus_O": boot(within(S, O, y, c, s_idx), g[s_idx]),
                  "within_all_SC_minus_O": boot(within(S, O, y, c, np.arange(len(y))), g),
                  "recall_small_O": 100 * float((O[sp] > 0).mean()), "recall_small_SC": 100 * float((S[sp] > tau).mean()),
                  "recall_small_gap": boot(recall_gap(S, tau, O, 0.0, sp), g),
                  "fpr_O": 100 * float((O[~y] > 0).mean()), "fpr_SC": 100 * float((S[~y] > tau).mean()),
                  "fpr_gap": boot(fpr_gap(S, tau, O, 0.0, y), g),
                  "auroc_O": 100 * auroc(O, y), "auroc_SC": 100 * auroc(S, y)}
            l1["holds"] = (l1["within_small_SC_minus_O"]["lo"] > 0 and l1["recall_small_gap"]["lo"] > 0
                           and l1["fpr_gap"]["estimate"] <= 1.0)
            # L2: COCO read-out and COCO threshold on AMBER.
            l2 = amber_test(sc.decision(Za), Oa, tau)
            # L3: fitted on unlabeled AMBER, cross-fitted by image.
            S3, tau3 = np.zeros(len(ya)), np.zeros(len(ya))
            for k in range(FOLDS):
                tr, te = folds != k, folds == k
                m = fit_sc(ctx.Logistic, Za[tr], Oa[tr], confident)
                S3[te] = m.decision(Za[te])
                tau3[te] = yes_rate_threshold(m.decision(Za[tr]), Oa[tr])
            # Fold thresholds differ, so the deployable decision is S3 > tau3 row by row; express it as S3 - tau3.
            l3 = amber_test(S3 - tau3, Oa, 0.0, extra=Qin)
            entry[variant] = {"L1": l1, "L2": l2, "L3": l3}
            if variant == "SC":
                pfam["L1"][model] = l1["within_small_SC_minus_O"]["p"]
                pfam["L2"][model] = l2["all"]["SC_minus_O"]["p"]
                pfam["L3"][model] = l3["all"]["SC_minus_O"]["p"]
            print(f"{model} {variant}: L1 within-small {l1['within_small_SC_minus_O']['estimate']:+.2f} "
                  f"[{l1['within_small_SC_minus_O']['lo']:+.2f}, {l1['within_small_SC_minus_O']['hi']:+.2f}] recall "
                  f"{l1['recall_small_gap']['estimate']:+.1f} [{l1['recall_small_gap']['lo']:+.1f}] fpr {l1['fpr_gap']['estimate']:+.1f} "
                  f"-> {l1['holds']} | L2 {l2['all']['SC_minus_O']['estimate']:+.1f} [{l2['all']['SC_minus_O']['lo']:+.1f}, "
                  f"{l2['all']['SC_minus_O']['hi']:+.1f}] within {l2['all']['within_SC_minus_O']['estimate']:+.2f} -> {l2['holds']} | "
                  f"L3 {l3['all']['SC_minus_O']['estimate']:+.1f} [{l3['all']['SC_minus_O']['lo']:+.1f}, {l3['all']['SC_minus_O']['hi']:+.1f}] "
                  f"within {l3['all']['within_SC_minus_O']['estimate']:+.2f} vs Qin {l3['all']['SC_minus_Qin']['estimate']:+.1f} "
                  f"-> {l3['holds']} | pseudo acc {l1['pseudo_label_accuracy']:.1f}", flush=True)
        result[model] = entry
    result["holm"] = {k: holm(v) for k, v in pfam.items() if v}
    for rule in ("L1", "L2", "L3"):
        result[f"n_{rule}"] = sum(bool(result[m]["SC"][rule]["holds"]) for m in MODELS if m in result)
    write_json(OUT / "labelfree.json", result)
    print("wrote", OUT / "labelfree.json", flush=True)


if __name__ == "__main__":
    main()
