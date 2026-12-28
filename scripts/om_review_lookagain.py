"""LA1-LA3 (docs/superpowers/specs/2026-12-28-label-free.md, second attempt): a read-out of the default view's
final state taught by the model's own look-again view, with no human labels.

    .venv/Scripts/python.exe -u scripts/om_review_lookagain.py [--parts la3 all]

'la3' needs only AMBER (final states from scripts/om_review_gpu2.py, look-again inventories); 'all' also needs the
fresh2 states (om_review_gpu2.py --sets fresh2). Writes outputs/omission/review/lookagain.json.
"""
from __future__ import annotations

import argparse
import glob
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
from om_review_labelfree import L2, yes_rate_threshold

OUT = ROOT / "outputs/omission/review"
SPEC = "docs/superpowers/specs/2026-12-28-label-free.md"


def inventory(model, images, rich):
    parts = [np.load(p) for p in sorted(glob.glob(str(ROOT / "outputs/omission" / model /
                                                       ("inventory_rich" if rich else "inventory") / images / "shard_*.npz")))]
    if not parts:
        raise FileNotFoundError(f"{model}/{images}: no {'rich' if rich else 'base'} inventory")
    names = [str(n) for n in parts[0]["names"]]
    A = np.concatenate([p["A"] for p in parts]).astype(np.float64)
    ids = np.concatenate([p["image_id"] for p in parts])
    return {int(i): k for k, i in enumerate(ids)}, {n: j for j, n in enumerate(names)}, A


def teacher(model, images, rows, objects):
    """Look-again teacher labels: rich-view answer where routed, base-view answer elsewhere."""
    ib, cb, Ab = inventory(model, images, False)
    ir, cr, Ar = inventory(model, images, True)
    base = np.array([Ab[ib[int(r["image_id"])], cb[o]] for r, o in zip(rows, objects)])
    rich = np.array([Ar[ir[int(r["image_id"])], cr[o]] for r, o in zip(rows, objects)])
    routed = ~np.isnan(rich)
    return np.where(routed, rich > 0, base > 0), routed, base, rich


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default="all", choices=["la3", "all"])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_data import question_object
    from fcct.rb_metrics import auroc
    amber = read_jsonl(ROOT / "data/fcct/amber_exist.jsonl")
    ya = np.array([r["label"] == "yes" for r in amber]); ga = np.array([str(r["image_id"]) for r in amber])
    ca = np.array([r["object"] for r in amber]); novel = np.array([not r["in_coco"] for r in amber])
    folds = group_folds(ga)
    fresh2 = read_jsonl(ROOT / "data/fcct/fresh2.jsonl")
    obj2 = [question_object(r) for r in fresh2]
    result = {"spec": SPEC, "l2": L2}
    pfam = {k: {} for k in ("LA1", "LA2", "LA3")}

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

    def amber_test(S, Oa, tau, Qin):
        fa = float((Oa[~ya] > 0).mean())
        ts, tq = threshold_at_fpr(S, ~ya, fa), threshold_at_fpr(Qin, ~ya, fa)
        out = {"fpr_O": 100 * fa, "auroc_O": 100 * auroc(Oa, ya), "auroc_S": 100 * auroc(S, ya),
               "at_tau": {"recall_S": 100 * float((S[ya] > tau).mean()), "fpr_S": 100 * float((S[~ya] > tau).mean()),
                          "recall_O": 100 * float((Oa[ya] > 0).mean()), "fpr_O": 100 * fa,
                          "flip_share": 100 * float(((S > tau) != (Oa > 0)).mean())}}
        for key, mask in (("all", np.ones(len(ya), bool)), ("novel", novel)):
            pos, sub = ya & mask, np.flatnonzero(mask)
            out[key] = {"recall_O": 100 * float((Oa[pos] > 0).mean()), "recall_S": 100 * float((S[pos] > ts).mean()),
                        "S_minus_O": boot(recall_gap(S, ts, Oa, 0.0, pos), ga),
                        "within_S_minus_O": boot(within(S, Oa, ya, ca, sub), ga[sub]),
                        "S_minus_Qin": boot(recall_gap(S, ts, Qin, tq, pos), ga)}
        out["holds"] = out["all"]["S_minus_O"]["lo"] > 0 and out["all"]["within_S_minus_O"]["lo"] > -0.5
        return out

    name = "lookagain.json" if args.parts == "all" else "lookagain_la3.json"
    previous = json.loads((OUT / name).read_text(encoding="utf-8")) if (OUT / name).exists() else {}
    for model in MODELS:
        if model not in args.models:
            if model in previous:
                result[model] = previous[model]
                for rule, res in previous[model]["LA"].items():
                    pfam[rule][model] = res["within_small_S_minus_O"]["p"] if rule == "LA1" else res["all"]["S_minus_O"]["p"]
            continue
        ex = load_gpu_review(model, "amber_exist", [r["sample_id"] for r in amber])
        f2 = load_gpu_review(model, "fresh2", [r["sample_id"] for r in fresh2]) if args.parts == "all" else None
        if ex is None or (args.parts == "all" and f2 is None):
            print(f"{model}: GPU states incomplete, skipped", flush=True)
            continue
        ctx = Context(model)
        head = dict(np.load(ROOT / "outputs/readback" / model / "head.npz"))
        first = sorted((ROOT / "outputs/readback" / model / "features/fresh").glob("hidden_*.npy"))[0]
        L = int(np.load(first, mmap_mode="r").shape[1] - 1)
        Za, Oa = rms_norm(ex["hidden"], head), ex["margin"].astype(np.float64)
        Ha = load_gpu(model, "amber", [r["sample_id"] for r in amber])["hidden"].astype(np.float32)
        Qin = np.zeros(len(ya))
        for k in range(FOLDS):
            tr, te = folds != k, folds == k
            Qin[te] = ctx.Logistic().fit(Ha[tr], ya[tr], ctx.l2).decision(Ha[te])
        ta, routed_a, base_a, rich_a = teacher(model, "amber", amber, list(ca))
        entry = {"teacher_amber": {"routed_share": 100 * float(routed_a.mean()),
                                   "teacher_recall": 100 * float(ta[ya].mean()), "teacher_fpr": 100 * float(ta[~ya].mean()),
                                   "teacher_agrees_with_answer": 100 * float((ta == (Oa > 0)).mean()),
                                   "base_inventory_vs_pass_max_abs_diff": float(np.abs(base_a - Oa).max())}}
        for variant in ("LA", "LA_routed"):
            # LA3: fitted on unlabeled AMBER with look-again labels, cross-fitted by image.
            S3, tau3 = np.zeros(len(ya)), np.zeros(len(ya))
            for k in range(FOLDS):
                tr, te = folds != k, folds == k
                keep = tr & (routed_a if variant == "LA_routed" else np.ones(len(ya), bool))
                m = ctx.Logistic().fit(Za[keep], ta[keep], L2)
                S3[te] = m.decision(Za[te])
                tau3[te] = yes_rate_threshold(m.decision(Za[tr]), Oa[tr])
            res = {"LA3": amber_test(S3 - tau3, Oa, 0.0, Qin)}
            if f2 is not None:
                t2, routed2, base2, rich2 = teacher(model, "fresh2", fresh2, obj2)
                diff = float(np.abs(base2 - f2["margin"]).max())
                if diff > (2.0 if model in ("qwen7b", "internvl") else 0.5):  # spec amendment: LLM.int8 batches
                    raise ValueError(f"{model}: fresh2 pass margins differ from the inventory's by {diff:.3f}")
                Z2 = rms_norm(f2["hidden"], head)
                keep = routed2 if variant == "LA_routed" else np.ones(len(t2), bool)
                m = ctx.Logistic().fit(Z2[keep], t2[keep], L2)
                Zdev = rms_norm(ctx.st["dev"].load_layer(L), head)
                Zf = rms_norm(ctx.st["fresh"].load_layer(L), head)
                S_dev, S = m.decision(Zdev), m.decision(Zf)
                tau = yes_rate_threshold(S_dev, ctx.O["dev"])
                y, c, O, g, s_idx, sp = ctx.y, ctx.category, ctx.O["fresh"], ctx.groups, ctx.idx_small, ctx.small_pos
                la1 = {"tau": tau, "fresh2_base_max_abs_diff": diff, "routed_share": 100 * float(routed2.mean()),
                       "within_small_S_minus_O": boot(within(S, O, y, c, s_idx), g[s_idx]),
                       "within_all_S_minus_O": boot(within(S, O, y, c, np.arange(len(y))), g),
                       "recall_small_O": 100 * float((O[sp] > 0).mean()), "recall_small_S": 100 * float((S[sp] > tau).mean()),
                       "recall_small_gap": boot(recall_gap(S, tau, O, 0.0, sp), g),
                       "fpr_O": 100 * float((O[~y] > 0).mean()), "fpr_S": 100 * float((S[~y] > tau).mean()),
                       "fpr_gap": boot(fpr_gap(S, tau, O, 0.0, y), g),
                       "Q_within_small_minus_O": None}
                la1["holds"] = (la1["within_small_S_minus_O"]["lo"] > 0 and la1["recall_small_gap"]["lo"] > 0
                                and la1["fpr_gap"]["estimate"] <= 1.0)
                res["LA1"] = la1
                res["LA2"] = amber_test(m.decision(Za), Oa, tau, Qin)
            entry[variant] = res
            if variant == "LA":
                for rule in res:
                    key = res[rule]["within_small_S_minus_O"]["p"] if rule == "LA1" else res[rule]["all"]["S_minus_O"]["p"]
                    pfam[rule][model] = key
            line = f"{model} {variant}: "
            if "LA1" in res:
                a = res["LA1"]
                line += (f"LA1 within-small {a['within_small_S_minus_O']['estimate']:+.2f} [{a['within_small_S_minus_O']['lo']:+.2f}, "
                         f"{a['within_small_S_minus_O']['hi']:+.2f}] recall {a['recall_small_gap']['estimate']:+.1f} "
                         f"[{a['recall_small_gap']['lo']:+.1f}] fpr {a['fpr_gap']['estimate']:+.1f} -> {a['holds']} | ")
                b = res["LA2"]
                line += (f"LA2 {b['all']['S_minus_O']['estimate']:+.1f} [{b['all']['S_minus_O']['lo']:+.1f}, "
                         f"{b['all']['S_minus_O']['hi']:+.1f}] -> {b['holds']} | ")
            b = res["LA3"]
            line += (f"LA3 {b['all']['S_minus_O']['estimate']:+.1f} [{b['all']['S_minus_O']['lo']:+.1f}, {b['all']['S_minus_O']['hi']:+.1f}] "
                     f"within {b['all']['within_S_minus_O']['estimate']:+.2f} vs Qin {b['all']['S_minus_Qin']['estimate']:+.1f} "
                     f"at tau: recall {b['at_tau']['recall_S']:.1f}/{b['at_tau']['recall_O']:.1f} fpr {b['at_tau']['fpr_S']:.1f}/"
                     f"{b['at_tau']['fpr_O']:.1f} -> {b['holds']}")
            print(line, flush=True)
        t = entry["teacher_amber"]
        print(f"{model} teacher on AMBER: routed {t['routed_share']:.0f}% recall {t['teacher_recall']:.1f} fpr "
              f"{t['teacher_fpr']:.1f}; base inventory vs pass {t['base_inventory_vs_pass_max_abs_diff']:.3f}", flush=True)
        result[model] = entry
    result["holm"] = {k: holm(v) for k, v in pfam.items() if v}
    for rule in ("LA1", "LA2", "LA3"):
        result[f"n_{rule}"] = sum(bool(result[m]["LA"][rule]["holds"]) for m in MODELS if m in result and rule in result[m]["LA"])
    write_json(OUT / name, result)
    print("done", flush=True)


if __name__ == "__main__":
    main()
