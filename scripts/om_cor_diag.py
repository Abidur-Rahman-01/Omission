"""Evidence diagnostic for COR (descriptive, post hoc; not a pre-registered test).

    CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -u scripts/om_cor_diag.py --domain coco [--models qwen ...]

How well does each evidence source rank object presence on the test images? For every eligible (image, category)
of the test role, AUROC against the presence label of: the answer margin A, the probe Q, the detector score D, and
the fitted presence heads p_ok of COR (model evidence, with the look-again view at the stored routing threshold),
the detector baseline and COR + detector. Reported over all items and over the items the caption does not mention
(the pool COR must add from), with 95% image-bootstrap CIs; and average precision, which unlike AUROC
depends on how rare present objects are among the candidates. Also the size of that pool: present objects per image
the caption misses. Heads are fitted on the design role exactly as in om_cor2.
Writes outputs/omission/cor_diag_<domain>.json.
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

import om_cor as v1
import om_cor2 as c2

N_BOOT = 500


def auroc(s, y):
    """Mann-Whitney AUROC with average ranks for ties."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg = upper - (counts - 1) / 2  # average 1-based rank of each tie group
    ranks = avg[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(s, y):
    """AP (area under precision-recall, step interpolation); ties broken by stable order of a descending sort."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def boot_metric(f, S, Y, M, rng):
    """S, Y, M: (images, categories) score, label, item mask. Point value of f and image-bootstrap 95% CI."""
    point = f(S[M], Y[M])
    n = len(S)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        m = M[idx]
        vals.append(f(S[idx][m], Y[idx][m]))
    vals = np.array(vals)
    vals = vals[~np.isnan(vals)]
    return {"value": point, "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["coco", "amber"])
    parser.add_argument("--models", nargs="+", default=list(c2.MODELS))
    args = parser.parse_args()
    out_path = ROOT / "outputs/omission" / f"cor_diag_{args.domain}.json"
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    result.update({"note": "descriptive, post hoc", "domain": args.domain})
    result.setdefault("models", {})
    for model in args.models:
        domain = v1.Coco() if args.domain == "coco" else v1.Amber()
        test = "fresh3" if (args.domain == "coco" and model == "qwen") else "fresh2"
        if args.domain == "coco":
            domain.roles = dict(domain.roles, test=test)
        tag = "coco" + ("_fresh3" if test == "fresh3" else "") if args.domain == "coco" else "amber"
        cor_json = ROOT / "outputs/omission" / f"cor2_{tag}.json"
        try:
            stored = json.loads(cor_json.read_text(encoding="utf-8"))["models"][model]["methods"]
            D, C, T = (v1.Role(domain, model, r) for r in ("design", "calibration", "test"))
        except (FileNotFoundError, KeyError) as e:
            print(f"{model}: {e!r}; skipped", flush=True)
            continue
        for x in (D, C, T):
            c2.attach_detector(x)
        elig = domain.eligible
        c2.set_category_prior(D, (D, C, T), elig)
        fus = c2.fit(D, elig)
        Y = T.labels.astype(bool)
        E = np.broadcast_to(elig, Y.shape)
        masks = {"all": E, "unmentioned": E & ~T.mentioned}
        sources = {"A": T.A, "Q": T.Q}
        if T.D is not None:
            sources["D"] = T.D
        for method in ("cor2_b0.5", "det", "cor2det_b0.5"):
            if method in stored:
                g = stored[method].get("g_threshold")
                sources["p_" + method] = c2.posterior(T, fus, method, g, "ok")
        rng = np.random.default_rng(0)
        entry = {"test": test if args.domain == "coco" else "amber", "images": len(T.ids),
                 "present_per_image": float(Y[:, elig].sum(1).mean()),
                 "missed_present_per_image": float((Y & E & ~T.mentioned).sum(1).mean()),
                 # present (not a hallucination) but earns no recall credit, among mentioned / unmentioned items
                 "present_uncredited_share_mentioned": float((~c2.gain_labels(T))[Y & E & T.mentioned].mean()),
                 "present_uncredited_share_unmentioned": float((~c2.gain_labels(T))[Y & E & ~T.mentioned].mean()),
                 "auroc": {}, "ap": {}}
        for mname, M in masks.items():
            entry["auroc"][mname] = {k: boot_metric(auroc, S, Y, M, rng) for k, S in sources.items()}
            entry["ap"][mname] = {k: boot_metric(average_precision, S, Y, M, rng) for k, S in sources.items()}
            entry["prevalence_" + mname] = float(Y[M].mean())
            for metric in ("auroc", "ap"):
                print(f"[{model}/{args.domain}] {mname} {metric}: " + ", ".join(
                    f"{k} {v['value']:.3f}" for k, v in entry[metric][mname].items()), flush=True)
        print(f"[{model}/{args.domain}] " + json.dumps({k: v for k, v in entry.items() if not isinstance(v, dict)}), flush=True)
        result["models"][model] = entry
        out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("OM_COR_DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
