"""Scores of C0-C2, C1b, N1 and K1 (spec docs/superpowers/specs/2026-12-29-leakage-link.md, with Amendment 1).

    .venv/Scripts/python.exe -u scripts/om_w1b_eval.py

Reads outputs/omission/review/w1/<model>/{plan.json,plan_other.json,results.jsonl,results_b.jsonl}, the saved POPE
test scores of Q and tau_q; writes outputs/omission/review/w1b.json.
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
POWERED = ["llava", "qwen", "qwen7b"]
N_BOOT, SEED = 2000, 17


from om_w1_eval import out_of_view_groups  # noqa: E402


def main():
    from fcct.io import write_json
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_metrics import cluster_bootstrap

    boot = lambda fn, g: cluster_bootstrap(fn, g, n=N_BOOT, seed=SEED)
    fresh = json.loads((ROOT / "outputs/omission/fresh_readout.json").read_text(encoding="utf-8"))
    out, link_rows, front_share = {}, [], {}
    for model in MODELS:
        d = ROOT / "outputs/omission/review/w1" / model
        plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
        other_plan = {(q["sample_id"], q["role"]): q for q in
                      json.loads((d / "plan_other.json").read_text(encoding="utf-8"))["questions"]}
        load = lambda name: {(r["sample_id"], r["role"], r.get("paired_with")): r for r in
                             map(json.loads, (d / name).read_text(encoding="utf-8").splitlines())}
        a, b = load("results.jsonl"), load("results_b.jsonl")
        qs = plan["questions"]
        keys = [(q["sample_id"], q["role"], q.get("paired_with")) for q in qs]
        missing = [k for k in keys if k not in b and (k[1] == "negative" or (k[0], k[1]) in other_plan)]
        if missing:
            print(f"{model}: results_b incomplete ({len(missing)} missing)", flush=True)
            continue
        role = np.array([q["role"] for q in qs])
        cls = np.array([q["r4_class"] or "" for q in qs])
        group = np.array([str(q["image_id"]) for q in qs])
        get = lambda src, name: np.array([src.get(k, {}).get(name, np.nan) for k in keys], dtype=float)
        iso = get(a, "iso")
        shift, other, meannull = get(b, "iso_shift"), get(b, "iso_other"), get(b, "iso_meannull")
        bin_matched = np.array([bool(other_plan.get((k[0], k[1]), {}).get("bin_matched", False)) for k in keys])
        f = plan["answer_fpr"]
        neg, miss, hit = role == "negative", role == "miss", role == "hit"
        ne = miss & (cls == "not_encoded")
        tau = lambda i: threshold_at_fpr(iso[i], neg[i], f)
        tau_m = lambda i: threshold_at_fpr(meannull[i], neg[i], f)

        def rate(score, mask, tau_fn):
            def stat(i):
                sub = i[mask[i]]
                if len(sub) == 0 or not neg[i].any():
                    raise ValueError("empty")
                return 100 * float((score[sub] > tau_fn(i)).mean())
            return stat

        def gap(s1, s2, mask):
            def stat(i):
                sub = i[mask[i]]
                if len(sub) == 0 or not neg[i].any():
                    raise ValueError("empty")
                t = tau(i)
                return 100 * float((s1[sub] > t).mean() - (s2[sub] > t).mean())
            return stat

        def own_specific(mask, s2):
            def stat(i):
                sub = i[mask[i]]
                if len(sub) == 0 or not neg[i].any():
                    raise ValueError("empty")
                t = tau(i)
                return 100 * float(((iso[sub] > t) & ~(s2[sub] > t)).mean())
            return stat

        m_shift, h_shift = miss & np.isfinite(shift), hit & np.isfinite(shift)
        m_other, h_other = miss & np.isfinite(other), hit & np.isfinite(other)
        c1 = boot(gap(iso, shift, m_shift), group)
        entry = {
            "n": {"misses_shift": int(m_shift.sum()), "hits_shift": int(h_shift.sum()), "misses_other": int(m_other.sum()),
                  "misses_other_bin_matched": int((m_other & bin_matched).sum()), "not_encoded": int(ne.sum())},
            "C1": {"own_minus_shift_misses": c1, "holds": bool(c1["estimate"] >= 10 and c1["lo"] > 0),
                   "R_own": boot(rate(iso, m_shift, tau), group), "R_shift": boot(rate(shift, m_shift, tau), group),
                   "hits_own_minus_shift": boot(gap(iso, shift, h_shift), group),
                   "R_shift_hits": boot(rate(shift, h_shift, tau), group)},
            "C2": {"own_specific_misses": boot(own_specific(m_shift, shift), group)},
            "C1b": {"own_minus_other_misses": boot(gap(iso, other, m_other), group),
                    "R_other": boot(rate(other, m_other, tau), group),
                    "own_minus_other_bin_matched": (boot(gap(iso, other, m_other & bin_matched), group)
                                                    if (m_other & bin_matched).sum() >= 10 else None),
                    "hits_own_minus_other": boot(gap(iso, other, h_other), group)},
        }
        r_ne_m = boot(rate(meannull, ne, tau_m), group)
        t_ci = json.loads((ROOT / "outputs/omission/review/w1.json").read_text(encoding="utf-8"))[model]["rates"]["iso"]["not_encoded"]
        entry["N1"] = {"R_ne_meannull": r_ne_m, "R_ne_blank": t_ci,
                       "inside_T_CI": bool(t_ci["lo"] <= r_ne_m["estimate"] <= t_ci["hi"]),
                       "hits_meannull": boot(rate(meannull, hit, tau_m), group)}

        # Post hoc: om_w1_eval's measured front-end share with the mean null (out of view + not readable, over true misses).
        oov_groups = out_of_view_groups(model)
        n_q, every = len(qs), np.concatenate([group, np.array(oov_groups, dtype=group.dtype)])

        def front(i):
            iq = i[i < n_q]
            oov, m = len(i) - len(iq), iq[miss[iq]]
            if (len(m) + oov) == 0 or not neg[iq].any():
                raise ValueError("empty")
            return 100 * (oov + int((meannull[m] <= tau_m(iq)).sum())) / (len(m) + oov)
        front_share[model] = boot(front, every)

        # K: item-level link to the read-out Q on the POPE test.
        test = json.loads("[" + ",".join((ROOT / "data/fcct/pope.jsonl").read_text(encoding="utf-8").splitlines()) + "]")
        saved = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")
        qscore = dict(zip(saved["ids"].tolist(), saved["probe_best"].tolist()))
        tau_q = fresh[model]["tau_q"]
        t_full = tau(np.arange(len(qs)))
        readable = iso > t_full
        Q = np.array([qscore[q["sample_id"]] for q in qs])
        recovered = Q > tau_q
        spec_mask = readable & np.isfinite(shift) & ~(shift > t_full)
        for i in np.flatnonzero(miss):
            link_rows.append((model, str(qs[i]["image_id"]), bool(readable[i]), bool(recovered[i]), bool(spec_mask[i])))
        entry["K"] = {"tau_q": tau_q,
                      "recovered_readable": 100 * float(recovered[miss & readable].mean()) if (miss & readable).any() else None,
                      "recovered_unreadable": 100 * float(recovered[miss & ~readable].mean()) if (miss & ~readable).any() else None,
                      "recovered_own_specific": 100 * float(recovered[miss & spec_mask].mean()) if (miss & spec_mask).any() else None,
                      "recovered_hits": 100 * float(recovered[hit].mean()),
                      "n_readable": int((miss & readable).sum()), "n_unreadable": int((miss & ~readable).sum())}
        out[model] = entry
        e = entry
        print(f"{model}: C1 own-shift {c1['estimate']:+.1f} [{c1['lo']:+.1f}, {c1['hi']:+.1f}] (own {e['C1']['R_own']['estimate']:.0f}, "
              f"shift {e['C1']['R_shift']['estimate']:.0f}; hits own-shift {e['C1']['hits_own_minus_shift']['estimate']:+.1f}); "
              f"C2 own-specific {e['C2']['own_specific_misses']['estimate']:.0f}; C1b own-other "
              f"{e['C1b']['own_minus_other_misses']['estimate']:+.1f}; N1 R_ne {r_ne_m['estimate']:.0f} vs {t_ci['estimate']:.0f} "
              f"inside={e['N1']['inside_T_CI']}; K rec readable {e['K']['recovered_readable']} unreadable "
              f"{e['K']['recovered_unreadable']}", flush=True)
    if len(out) == len(MODELS):
        rows = link_rows
        groups = np.array([f"{m}/{g}" for m, g, *_ in rows])
        readable = np.array([r[2] for r in rows])
        recovered = np.array([r[3] for r in rows])

        def k1(i):
            r, u = i[readable[i]], i[~readable[i]]
            if len(r) == 0 or len(u) == 0:
                raise ValueError("empty")
            return 100 * float(recovered[r].mean() - recovered[u].mean())
        k = cluster_bootstrap(k1, groups, n=N_BOOT, seed=SEED)
        out["K1"] = {"pooled_readable_minus_unreadable": k, "holds": bool(k["lo"] > 0),
                     "n_misses": len(rows), "per_model": {m: (out[m]["K"]["recovered_readable"] or 0) -
                                                          (out[m]["K"]["recovered_unreadable"] or 0) for m in MODELS}}
        out["n_C1_powered"] = sum(out[m]["C1"]["holds"] for m in POWERED)
        out["C1_outcome"] = "own tokens" if out["n_C1_powered"] >= 2 else "context"
        out["front_share_meannull_posthoc"] = front_share
        out["n_N1_outside"] = sum(not out[m]["N1"]["inside_T_CI"] for m in MODELS)
        print(f"K1 pooled {k['estimate']:+.1f} [{k['lo']:+.1f}, {k['hi']:+.1f}] holds={out['K1']['holds']}; "
              f"C1 holds in {out['n_C1_powered']} of 3 powered models -> {out['C1_outcome']}; N1 outside T CI in "
              f"{out['n_N1_outside']}", flush=True)
    write_json(ROOT / "outputs/omission/review/w1b.json", out)


if __name__ == "__main__":
    main()
