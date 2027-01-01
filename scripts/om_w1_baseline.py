"""Post hoc audit of T: how many misses pass T's matched-FPR threshold with NO intervention?

    .venv/Scripts/python.exe scripts/om_w1_baseline.py

T calls a miss readable if its isolated margin exceeds a threshold set at the answer's FPR on the paired absent
questions. Scoring the unmodified forward (base) with the same procedure gives the rate T must beat. Also: the read at
a common FPR for both. Writes outputs/omission/review/w1_baseline.json. Not pre-registered.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from fcct.io import write_json
from fcct.om_analysis import threshold_at_fpr
from fcct.rb_metrics import auroc, cluster_bootstrap

out = {}
for model in ("llava", "qwen", "qwen7b", "internvl"):
    d = ROOT / "outputs/omission/review/w1" / model
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    rows = {}
    for name in ("results.jsonl", "results_b.jsonl"):
        for line in (d / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.setdefault((r["sample_id"], r["role"], r.get("paired_with")), {}).update(r)
    qs = plan["questions"]
    R = [rows[(q["sample_id"], q["role"], q.get("paired_with"))] for q in qs]
    role = np.array([q["role"] for q in qs])
    group = np.array([str(q["image_id"]) for q in qs])
    s = {n: np.array([r.get(n, np.nan) for r in R], float) for n in ("base", "iso", "iso_meannull")}
    f, neg, miss = plan["answer_fpr"], role == "negative", role == "miss"

    def rate(name, i):
        n, m = i[neg[i]], i[miss[i]]
        if not len(n) or not len(m):
            raise ValueError("empty")
        v = s[name]
        return 100 * float((v[m] > threshold_at_fpr(v[n], np.ones(len(n), bool), f)).mean())

    def rate_op(name, i):
        """FPR matched to the unmodified forward's own yes-rate on the same absent questions; base threshold 0."""
        n, m = i[neg[i]], i[miss[i]]
        if not len(n) or not len(m):
            raise ValueError("empty")
        v = s[name]
        t = 0.0 if name == "base" else threshold_at_fpr(v[n], np.ones(len(n), bool), float((s["base"][n] > 0).mean()))
        return 100 * float((v[m] > t).mean())

    def auc(name, i):
        j = i[neg[i] | miss[i]]
        return 100 * auroc(s[name][j], miss[j])

    ci = lambda fn: {k: round(v, 1) for k, v in cluster_bootstrap(fn, group, n=2000, seed=17).items() if k in ("estimate", "lo", "hi")}
    e = {"n_miss": int(miss.sum()), "answer_fpr": 100 * f, "paired_negatives_yes_at_0": 100 * float((s["base"][neg] > 0).mean()),
         "tau_base": threshold_at_fpr(s["base"], neg, f), "tau_iso": threshold_at_fpr(s["iso"], neg, f)}
    for n in s:
        e[n] = ci(lambda i: rate(n, i))
        e[n + "_op"] = ci(lambda i: rate_op(n, i))
        e[n + "_auroc"] = ci(lambda i: auc(n, i))
    e["iso_minus_base"] = ci(lambda i: rate("iso", i) - rate("base", i))
    e["meannull_minus_base"] = ci(lambda i: rate("iso_meannull", i) - rate("base", i))
    e["iso_minus_base_op"] = ci(lambda i: rate_op("iso", i) - rate_op("base", i))
    e["iso_minus_base_auroc"] = ci(lambda i: auc("iso", i) - auc("base", i))
    e["meannull_minus_base_auroc"] = ci(lambda i: auc("iso_meannull", i) - auc("base", i))
    out[model] = e
    print(model, {k: v for k, v in e.items() if "_op" in k or "minus" in k}, flush=True)
write_json(ROOT / "outputs/omission/review/w1_baseline.json", out)
