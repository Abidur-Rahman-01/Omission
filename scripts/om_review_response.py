"""Post hoc re-analyses H1-H4 (spec docs/superpowers/specs/2026-12-30-review-response.md). CPU only.

    .venv/Scripts/python.exe -u scripts/om_review_response.py h1|h2|h3|h4 [--model m]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU is in use
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")

import numpy as np

MODELS = ["llava", "qwen", "qwen7b", "internvl"]
OUT = ROOT / "outputs/omission/review/response"
B = 2000
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))
show = lambda e: f"{e['estimate']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}]"


def h1(model):
    from fcct.om_analysis import scale
    from fcct.rb_metrics import auroc, cluster_bootstrap
    from om_prior_check import within_category_auroc
    from om_review_eval import Context, rms_norm
    ctx = Context(model)
    head = dict(np.load(ROOT / "outputs/readback" / model / "head.npz"))
    first = sorted((ROOT / "outputs/readback" / model / "features/fresh").glob("hidden_*.npy"))[0]
    L = int(np.load(first, mmap_mode="r").shape[1] - 1)
    rows = np.concatenate([head["w_yes"], head["w_no"]]).astype(np.float64)
    u, s, vt = np.linalg.svd(rows, full_matrices=False)
    V = vt[s > 1e-8 * s[0]]
    lse = lambda Z, W: np.logaddexp.reduce(Z.astype(np.float64) @ W.astype(np.float64).T, 1)
    margin = lambda Z: lse(Z, head["w_yes"]) - lse(Z, head["w_no"])
    Z = {k: rms_norm(ctx.st[k].load_layer(L), head) for k in ctx.st}
    P = {k: (z - (z.astype(np.float64) @ V.T) @ V).astype(np.float32) for k, z in Z.items()}
    s_, y, c, O, g = ctx.idx_small, ctx.y, ctx.category, ctx.O["fresh"], ctx.groups
    out = {"rows": len(rows), "rank": len(V), "sd_margin_before": float(margin(Z["fresh"]).std()), "sd_margin_after": float(margin(P["fresh"]).std())}
    fits = []
    for l2 in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        m = ctx.Logistic().fit(P["probe_train"], ctx.Y["probe_train"], l2)
        fits.append((auroc(m.decision(P["dev"]), ctx.Y["dev"]), l2, m))
    best = max(fits, key=lambda f: f[0])
    q = best[2].decision(P["fresh"])
    w = lambda A, i: within_category_auroc(A[s_][i], y[s_][i], c[s_][i])
    out |= {"l2": best[1], "within_small_minus_O": scale(cluster_bootstrap(lambda i: w(q, i) - w(O, i), g[s_], n=B, seed=17)),
            "auroc_all": 100 * auroc(q, y)}
    print(f"H1 {model}: rank {len(V)}/{len(rows)}; sd of the margin {out['sd_margin_before']:.2f} -> {out['sd_margin_after']:.1e}; "
          f"{show(out['within_small_minus_O'])}", flush=True)
    return out


def ridge_fit(X, y, penalty, start=None):
    w = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(60):
        p = sig(X @ w)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty + 1e-6), X.T @ (p - y) + penalty * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def h2(_):
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_metrics import cluster_bootstrap
    fresh, rows = read(ROOT / "outputs/omission/fresh_readout.json"), []
    for m in MODELS:
        d = ROOT / "outputs/omission/review/w1" / m
        plan = read(d / "plan.json")
        res = {(r["sample_id"], r["role"], r.get("paired_with")): r for r in map(json.loads, (d / "results.jsonl").read_text(encoding="utf-8").splitlines())}
        qs = plan["questions"]
        iso = np.array([res[q["sample_id"], q["role"], q.get("paired_with")]["iso"] for q in qs], float)
        t = threshold_at_fpr(iso, np.array([q["role"] == "negative" for q in qs]), plan["answer_fpr"])
        saved = np.load(ROOT / "outputs/readback" / m / "test_scores.npz")
        Q = dict(zip(saved["ids"].tolist(), saved["probe_best"].tolist()))
        rows += [(m, q["image_id"], q["question"].split(" in the image")[0].split(" ", 3)[-1], q["saved_margin"], q["k"], iso[i] > t, Q[q["sample_id"]] > fresh[m]["tau_q"])
                 for i, q in enumerate(qs) if q["role"] == "miss"]
    model, cat = np.array([r[0] for r in rows]), np.array([r[2] for r in rows])
    margin, cov = np.array([r[3] for r in rows], float), np.log2(1 + np.array([r[4] for r in rows], float))
    readable, rec = np.array([r[5] for r in rows]), np.array([r[6] for r in rows], float)
    group = np.array([f"{r[0]}/{r[1]}" for r in rows])
    z = np.zeros(len(rows))
    for m in MODELS:
        z[model == m] = (margin[model == m] - margin[model == m].mean()) / margin[model == m].std()
    dm = np.stack([model == m for m in MODELS], 1).astype(float)
    cats = sorted(set(cat))
    dc = np.stack([cat == c for c in cats], 1).astype(float)
    designs = {"model": (dm, 4), "+margin": (np.hstack([dm, dm * z[:, None]]), 8), "+margin+coverage": (np.hstack([dm, dm * z[:, None], cov[:, None]]), 9),
               "+margin+coverage+category": (np.hstack([dm, dm * z[:, None], cov[:, None], dc]), 9)}
    boot = lambda f: cluster_bootstrap(f, group, n=B, seed=17)

    def adjusted(X, free):
        X = np.hstack([X, readable[:, None].astype(float)])
        pen = np.zeros(X.shape[1])
        pen[free:-1] = 1.0
        full = ridge_fit(X, rec, pen)

        def f(i):
            if readable[i].all() or not readable[i].any() or len(set(model[i])) < 4:
                raise ValueError("empty")
            w = ridge_fit(X[i], rec[i], pen, full)
            a, b = X[i].copy(), X[i].copy()
            a[:, -1], b[:, -1] = 1, 0
            return 100 * float((sig(a @ w) - sig(b @ w)).mean())
        return boot(f)

    stratum = np.array([f"{m}{int(a)}{int(b)}" for m, a, b in zip(model, z > np.array([np.median(z[model == m]) for m in model]),
                                                                cov > np.array([np.median(cov[model == m]) for m in model]))])

    def strat(i):
        num = den = 0.0
        for s in set(stratum[i]):
            j = i[stratum[i] == s]
            a, b = rec[j[readable[j]]], rec[j[~readable[j]]]
            if len(a) and len(b):
                w = len(a) * len(b) / (len(a) + len(b))
                num, den = num + w * (a.mean() - b.mean()), den + w
        if not den:
            raise ValueError("empty")
        return 100 * num / den
    out = {"n": len(rows), "categories": len(cats), "raw": boot(lambda i: 100 * float(rec[i[readable[i]]].mean() - rec[i[~readable[i]]].mean())),
           "adjusted": {k: adjusted(*v) for k, v in designs.items()}, "stratified": boot(strat),
           "margin_sd_readable_minus_unreadable": float(z[readable].mean() - z[~readable].mean()),
           "coverage_readable_minus_unreadable": float(cov[readable].mean() - cov[~readable].mean())}
    print(f"H2 n={out['n']} raw {show(out['raw'])}; " + "; ".join(f"{k} {show(v)}" for k, v in out["adjusted"].items())
          + f"; stratified {show(out['stratified'])}; margin gap {out['margin_sd_readable_minus_unreadable']:+.2f} sd, "
          f"coverage gap {out['coverage_readable_minus_unreadable']:+.2f} log2", flush=True)
    return out


def adequacy(tok, la, miss, g):
    """Curvature, calibration and held-out loss of the coverage curve for one configuration."""
    from fcct.om_analysis import coverage_x, logistic_fit
    from fcct.rb_metrics import cluster_bootstrap
    x = coverage_x(tok)
    x0 = x - x.mean()
    one = np.ones_like(x)
    lin, quad, both = np.stack([one, x0], 1), np.stack([one, x0, x0 ** 2], 1), np.stack([one, x0, la - la.mean()], 1)
    curve = cluster_bootstrap(lambda i: logistic_fit(quad[i], miss[i])["coef"][2], g, n=B, seed=17)
    order = np.argsort(x, kind="stable")
    bins = np.array_split(order, 10)
    p = sig(lin @ logistic_fit(lin, miss)["coef"])

    def chi(p, m):
        return sum((m[b].sum() - p[b].sum()) ** 2 / max((p[b] * (1 - p[b])).sum(), 1e-9) for b in bins)
    rng = np.random.default_rng(17)
    sims = []
    for _ in range(B):
        m = (rng.random(len(p)) < p).astype(float)
        sims.append(chi(sig(lin @ logistic_fit(lin, m)["coef"]), m))
    gaps = [100 * abs(miss[b].mean() - p[b].mean()) for b in bins]
    names = np.unique(g)
    fold = dict(zip(rng.permutation(names), np.arange(len(names)) % 5))
    f = np.array([fold[a] for a in g])

    def loss(X):
        total = 0.0
        for k in range(5):
            z = X[f == k] @ logistic_fit(X[f != k], miss[f != k])["coef"]
            total += float(np.sum(np.logaddexp(0, z) - miss[f == k] * z))
        return total / len(miss)
    base = loss(lin)
    return {"n": len(x), "misses": int(miss.sum()), "quadratic": curve, "calibration_max_gap": max(gaps), "calibration_mean_gap": float(np.mean(gaps)),
              "chi2": float(chi(p, miss)), "chi2_p": float((np.array(sims) >= chi(p, miss)).mean()),
              "bins": [{"k": float(np.median(tok[b])), "observed": 100 * float(miss[b].mean()), "predicted": 100 * float(p[b].mean())} for b in bins],
              "cv_logloss": base, "cv_constant": loss(one[:, None]), "cv_linear_minus_quadratic": base - loss(quad), "cv_linear_minus_with_area": base - loss(both)}


def h3(model):
    from fcct.om_analysis import unique_first
    from fcct.om_views import CONFIGS
    from fcct.rb_data import question_object
    from om_analyze import decision_margin, load_rows, margins
    data = load_rows()["test"]
    repope, areas = read(ROOT / "data/fcct/repope_labels.json"), read(ROOT / "data/fcct/object_areas.json")
    ids, group = [r["sample_id"] for r in data], np.array([str(r["image_id"]) for r in data])
    first = unique_first([(r["image_id"], question_object(r), r["label"]) for r in data])
    pos = first & np.array([repope.get(i) == "yes" for i in ids])
    out = {}
    for c in CONFIGS[model]:
        if model == "llava" and c == "tiles":
            continue
        obj = read(ROOT / f"outputs/omission/geometry/{model}_{c}.json")["objects"]
        sel = np.array([bool(p) and i in obj for p, i in zip(pos, ids)])
        tok = np.array([obj[i]["tokens"] for i, s in zip(ids, sel) if s], float)
        la = np.log2(np.array([areas.get(i, np.nan) for i, s in zip(ids, sel) if s], float))
        miss, g = (decision_margin(model, c, margins(model, c, "test", data)) <= 0)[sel].astype(float), group[sel]
        out[c] = adequacy(tok, la, miss, g)
        e = out[c]
        print(f"H3 {model} {c}: curvature {show(e['quadratic'])}; calibration gap mean {e['calibration_mean_gap']:.1f}, max {e['calibration_max_gap']:.1f} points; "
              f"chi2 {e['chi2']:.1f} p={e['chi2_p']:.3f}; cv logloss {e['cv_logloss']:.4f} (constant {e['cv_constant']:.4f}, quadratic saves {e['cv_linear_minus_quadratic']:+.4f}, "
              f"area saves {e['cv_linear_minus_with_area']:+.4f})", flush=True)
    return out


def h4(model):
    from fcct.om_analysis import scale, threshold_at_fpr
    from fcct.rb_metrics import cluster_bootstrap
    from om_review_eval import Context
    ctx = Context(model)
    y, O, Q, g, t = ctx.y, ctx.O["fresh"], ctx.Q, ctx.groups, ctx.tau
    kind = np.array([r["split"] for r in ctx.rows["fresh"]])
    boot = lambda f: scale(cluster_bootstrap(f, g, n=B, seed=17))
    rate = lambda S, t, mask: lambda i: float((S[i][mask[i]] > t).mean())
    diff = lambda mask: lambda i: rate(Q, t, mask)(i) - rate(O, 0, mask)(i)

    def matched(i):
        n, p = ~y[i], ctx.small_pos[i]
        return float((Q[i][p] > threshold_at_fpr(Q[i], n, float((O[i][n] > 0).mean()))).mean() - (O[i][p] > 0).mean())
    out = {"fpr": {k: {"answer": boot(rate(O, 0, m)), "Q": boot(rate(Q, t, m)), "difference": boot(diff(m))}
                   for k, m in {"all": ~y, **{k: ~y & (kind == k) for k in ("random", "popular", "adversarial")}}.items()},
           "recall_small": {"answer": boot(rate(O, 0, ctx.small_pos)), "Q": boot(rate(Q, t, ctx.small_pos)), "dev_threshold": boot(diff(ctx.small_pos)), "test_matched": boot(matched)}}
    print(f"H4 {model}: FPR " + "; ".join(f"{k} {v['answer']['estimate']:.1f}->{v['Q']['estimate']:.1f} ({show(v['difference'])})" for k, v in out["fpr"].items())
          + f" | recall dev-threshold {show(out['recall_small']['dev_threshold'])}, matched on test {show(out['recall_small']['test_matched'])}", flush=True)
    return out


if __name__ == "__main__":
    from fcct.io import write_json
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["h1", "h2", "h3", "h4"])
    parser.add_argument("--model", choices=MODELS)
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if a.part == "h2" else f"_{a.model}"
    write_json(OUT / f"{a.part}{tag}.json", globals()[a.part](a.model))
