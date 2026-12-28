"""Scores of the token-sufficiency test, rules T0-T4 and S (spec docs/superpowers/specs/2026-12-29-token-sufficiency.md).

    .venv/Scripts/python.exe -u scripts/om_w1_eval.py

Reads outputs/omission/review/w1/<model>/{plan.json,results.jsonl}; writes outputs/omission/review/w1.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")

import numpy as np

MODELS = ["llava", "qwen", "qwen7b", "internvl"]
N_BOOT, SEED = 2000, 17


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[k]))
        out[k] = running
    return out


def main():
    from fcct.io import write_json
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_metrics import cluster_bootstrap

    def boot(fn, groups):
        return cluster_bootstrap(fn, groups, n=N_BOOT, seed=SEED)

    result, p_t3 = {}, {}
    for model in MODELS:
        base_dir = ROOT / "outputs/omission/review/w1" / model
        plan = json.loads((base_dir / "plan.json").read_text(encoding="utf-8"))
        res_path = base_dir / "results.jsonl"
        if not res_path.exists():
            print(f"{model}: no results", flush=True)
            continue
        got = {}
        for line in res_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            got[(r["sample_id"], r["role"], r.get("paired_with"))] = r
        qs = plan["questions"]
        keys = [(q["sample_id"], q["role"], q.get("paired_with")) for q in qs]
        if any(k not in got for k in keys):
            print(f"{model}: incomplete ({sum(k in got for k in keys)}/{len(keys)})", flush=True)
            continue
        R = [got[k] for k in keys]
        role = np.array([q["role"] for q in qs])
        cls = np.array([q["r4_class"] or "" for q in qs])
        group = np.array([str(q["image_id"]) for q in qs])
        k = np.array([q["k"] for q in qs])
        col = lambda name: np.array([r.get(name, np.nan) for r in R], dtype=float)
        base, iso, enc, abl, abl_r = col("base"), col("iso"), col("iso_enc"), col("abl"), col("abl_rand")
        saved = np.array([q["saved_margin"] for q in qs])
        f = plan["answer_fpr"]
        miss = role == "miss"
        ne, ld = miss & (cls == "not_encoded"), miss & (cls == "lost_downstream")
        neg = role == "negative"
        hit = role == "hit"
        ne_ids = {q["sample_id"] for q, m in zip(qs, ne) if m}
        hit_ne = hit & np.array([q.get("matched_to") in ne_ids for q in qs])
        t1_mask = hit & np.isfinite(abl_r)

        def rate(score, mask, tau_fn):
            def stat(i):
                sub = i[mask[i]]
                if len(sub) == 0 or not neg[i].any():
                    raise ValueError("empty")
                tau = tau_fn(i)
                return 100 * float((score[sub] > tau).mean())
            return stat

        tau_iso = lambda i: threshold_at_fpr(iso[i], neg[i], f)
        tau_enc = lambda i: threshold_at_fpr(enc[i], neg[i], f)
        zero = lambda i: 0.0

        def diff(a, b):
            return lambda i: a(i) - b(i)

        rates = {}
        for name, score, tau in (("iso", iso, tau_iso), ("iso_enc", enc, tau_enc), ("iso@0", iso, zero),
                                 ("iso_enc@0", enc, zero)):
            rates[name] = {sub: boot(rate(score, mask, tau), group) for sub, mask in
                           (("not_encoded", ne), ("lost_downstream", ld), ("inview_misses", miss),
                            ("hits_for_not_encoded", hit_ne), ("hits", hit))}
            rates[name]["neg_yes_rate"] = 100 * float((score[neg] > tau(np.arange(len(qs)))).mean())

        def t1_stat(i):
            sub = i[t1_mask[i]]
            if len(sub) == 0:
                raise ValueError("empty")
            return float(np.mean(base[sub] - abl[sub]) - np.mean(base[sub] - abl_r[sub]))
        t1 = boot(t1_stat, group)
        t2 = boot(diff(rate(iso, hit_ne, tau_iso), rate(iso, ne, tau_iso)), group)
        t4 = boot(diff(rate(iso, ld, tau_iso), rate(iso, ne, tau_iso)), group)
        s_gap = boot(diff(rate(enc, miss, tau_enc), rate(iso, miss, tau_iso)), group)

        # T3 one-sided bootstrap p of R_ne < 50: share of resamples with R_ne >= 50.
        stat_ne = rate(iso, ne, tau_iso)
        uniq = np.unique(group)
        members = {g: np.flatnonzero(group == g) for g in uniq}
        rng = np.random.default_rng(SEED)
        draws = []
        while len(draws) < N_BOOT:
            idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
            try:
                draws.append(stat_ne(idx))
            except ValueError:
                pass
        draws = np.array(draws)
        p_lt50 = float((draws >= 50).mean())
        p_t3[model] = p_lt50
        r_ne = rates["iso"]["not_encoded"]
        t1_holds = bool(t1["lo"] > 0)
        t2_holds = bool(t2["estimate"] >= 10 and t2["lo"] > 0)
        if t1_holds and t2_holds and r_ne["estimate"] < 50 and r_ne["hi"] < 50:
            t3 = "holds"
        elif r_ne["estimate"] > 50 and r_ne["lo"] > 50:
            t3 = "refuted"
        else:
            t3 = "inconclusive"

        # Measured front-end share: (out of view + in-view misses not readable) / true misses. Out-of-view misses
        # carry no tokens and are counted as front end; they enter the bootstrap by image.
        oov_groups = out_of_view_groups(model)
        if len(oov_groups) != plan["n_out_of_view"]:
            raise ValueError(f"{model}: {len(oov_groups)} out-of-view misses vs plan {plan['n_out_of_view']}")
        all_groups = np.concatenate([group, np.array(oov_groups, dtype=group.dtype)])
        n_q = len(qs)
        is_oov = np.concatenate([np.zeros(n_q, bool), np.ones(len(oov_groups), bool)])

        def front(i):
            iq = i[i < n_q]
            oov = int(is_oov[i].sum())
            m = iq[miss[iq]]
            if (len(m) + oov) == 0 or not neg[iq].any():
                raise ValueError("empty")
            tau = tau_iso(iq)
            return 100 * (oov + int((iso[m] <= tau).sum())) / (len(m) + oov)
        front_share = cluster_bootstrap(front, all_groups, n=N_BOOT, seed=SEED)

        entry = {"n": {"inview_misses": int(miss.sum()), "not_encoded": int(ne.sum()), "lost_downstream": int(ld.sum()),
                       "hits": int(hit.sum()), "hits_for_not_encoded": int(hit_ne.sum()), "negatives": int(neg.sum()),
                       "t1_hits": int(t1_mask.sum()), "true_misses": plan["n_true_misses"],
                       "out_of_view": plan["n_out_of_view"]},
                 "answer_fpr": 100 * f, "T0_max_abs_diff": float(np.max(np.abs(base - saved))),
                 "median_k": {"not_encoded": float(np.median(k[ne])) if ne.any() else None,
                              "hits_for_not_encoded": float(np.median(k[hit_ne])) if hit_ne.any() else None},
                 "rates": rates,
                 "T1": {"ablation_drop_minus_random": t1, "holds": t1_holds,
                        "mean_drop_object": float(np.mean((base - abl)[t1_mask])),
                        "mean_drop_random": float(np.mean((base - abl_r)[t1_mask]))},
                 "T2": {"hits_minus_not_encoded": t2, "holds": t2_holds},
                 "T3": {"R_ne": r_ne, "p_R_ne_lt_50": p_lt50, "verdict": t3},
                 "T4": {"lost_downstream_minus_not_encoded": t4, "measured_front_share": front_share,
                        "probe_front_share": 100 * (plan["n_out_of_view"] + int(ne.sum())) / plan["n_true_misses"]},
                 "S": {"iso_enc_minus_iso_inview_misses": s_gap}}
        result[model] = entry
        print(f"{model}: T0 {entry['T0_max_abs_diff']:.3f}; T1 {t1['estimate']:+.2f} [{t1['lo']:+.2f}, {t1['hi']:+.2f}]; "
              f"R_ne {r_ne['estimate']:.1f} [{r_ne['lo']:.1f}, {r_ne['hi']:.1f}], R_ld "
              f"{rates['iso']['lost_downstream']['estimate']:.1f}, R_H(ne) {rates['iso']['hits_for_not_encoded']['estimate']:.1f} "
              f"(T2 {t2['estimate']:+.1f} [{t2['lo']:+.1f}, {t2['hi']:+.1f}]); T3 {t3}; front measured "
              f"{front_share['estimate']:.1f} [{front_share['lo']:.1f}, {front_share['hi']:.1f}] vs probe "
              f"{entry['T4']['probe_front_share']:.1f}; S {s_gap['estimate']:+.1f} [{s_gap['lo']:+.1f}, {s_gap['hi']:+.1f}]",
              flush=True)
    if p_t3:
        hp = holm(p_t3)
        for m in hp:
            result[m]["T3"]["p_holm"] = hp[m]
    result["n_T3_holds"] = sum(1 for m in MODELS if m in result and result[m]["T3"]["verdict"] == "holds")
    result["n_T3_refuted"] = sum(1 for m in MODELS if m in result and result[m]["T3"]["verdict"] == "refuted")
    write_json(ROOT / "outputs/omission/review/w1.json", result)
    print(f"T3 holds {result['n_T3_holds']}, refuted {result['n_T3_refuted']}", flush=True)


def out_of_view_groups(model):
    """Image ids of the out-of-view true misses (as R4: visible < 0.1)."""
    import om_analyze as A
    from fcct.om_analysis import unique_first
    from fcct.om_views import EARLIER
    from fcct.rb_data import question_object
    test = A.load_rows()["test"]
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    ids = [r["sample_id"] for r in test]
    keep = np.array([i in repope for i in ids])
    y = np.array([repope.get(i) == "yes" for i in ids])
    allset = unique_first([(r["image_id"], question_object(r), r["label"]) for r in test]) & keep
    earlier = EARLIER[model]
    geometry = json.loads((ROOT / f"outputs/omission/geometry/{model}_{earlier}.json").read_text(encoding="utf-8"))["objects"]
    sel = np.array([p and (i in geometry) for p, i in zip(allset & y, ids)])
    visible = np.array([geometry[i]["visible"] if s else 0.0 for s, i in zip(sel, ids)])
    d = A.decision_margin(model, earlier, A.margins(model, earlier, "test", test))
    oov = sel & (d <= 0) & (visible < 0.1)
    return [str(test[i]["image_id"]) for i in np.flatnonzero(oov)]


if __name__ == "__main__":
    main()
