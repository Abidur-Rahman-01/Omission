"""Pre-registered read-out test on the fresh set (docs/superpowers/specs/2026-12-08-readout-fresh-test.md).

    .venv/Scripts/python.exe -u scripts/om_fresh_eval.py

Per model: refit the read-back last-token probe Q at its dev-selected layer and L2 on probe_train, require it to
reproduce the saved POPE test scores, set tau_Q on dev at the answer's dev FPR, then score the fresh set once and
apply rules F1-F3. Writes outputs/omission/fresh_readout.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from om_prior_check import within_category_auroc

N_BOOT = 2000
MODELS = ("llava", "qwen", "qwen7b", "internvl")
REPRODUCE_TOL = 1e-3


def main():
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import scale, threshold_at_fpr
    from fcct.rb_data import question_object
    from fcct.rb_features import ShardStore
    from fcct.rb_methods import Logistic
    from fcct.rb_metrics import auroc, cluster_bootstrap

    rows = {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in
            (("probe_train", "probe_train.jsonl"), ("dev", "val.jsonl"), ("test", "pope.jsonl"), ("fresh", "fresh.jsonl"))}
    areas = json.loads((ROOT / "data/fcct/fresh_areas.json").read_text(encoding="utf-8"))
    fresh = rows["fresh"]
    y = np.array([r["label"] == "yes" for r in fresh])
    groups = np.array([str(r["image_id"]) for r in fresh])
    category = np.array([question_object(r) for r in fresh])
    area = np.array([areas.get(r["sample_id"], np.nan) for r in fresh])
    if np.isnan(area[y]).any():
        raise ValueError("a fresh positive has no area")
    edge = float(np.quantile(area[y], 0.2))
    small_pos = y & (area < edge)
    small = small_pos | ~y
    result = {"spec": "docs/superpowers/specs/2026-12-08-readout-fresh-test.md", "n_boot": N_BOOT,
              "counts": {"questions": int(len(y)), "positives": int(y.sum()), "small_positives": int(small_pos.sum()),
                         "images": int(len(set(groups)))}, "small_area_edge": edge}

    def ci(fn, idx):
        return scale(cluster_bootstrap(lambda i: fn(idx[i]), groups[idx], n=N_BOOT, seed=17))

    for model in MODELS:
        root = ROOT / "outputs/readback" / model
        selection = json.loads((root / "results.json").read_text(encoding="utf-8"))
        layer = int(selection["selection"]["probe_best_layer"])
        l2 = float(selection["layers"]["probe_l2"][layer])

        def store(split):
            meta = json.loads((root / "features" / split / "meta.json").read_text(encoding="utf-8"))
            return ShardStore(root / "features" / split, rows[split], model=meta["model"], shard=meta["shard"])

        train = store("probe_train")
        y_train = np.array([r["label"] == "yes" for r in rows["probe_train"]])
        probe = Logistic().fit(np.asarray(train.load_layer(layer), dtype=np.float32), y_train, l2)
        saved = np.load(root / "test_scores.npz")
        test_q = probe.decision(np.asarray(store("test").load_layer(layer), dtype=np.float32))
        reproduce = float(np.abs(test_q - saved["probe_best"]).max())
        if reproduce > REPRODUCE_TOL:
            raise ValueError(f"{model}: refitted probe differs from the saved test scores by {reproduce}")
        dev = store("dev")
        dev_q = probe.decision(np.asarray(dev.load_layer(layer), dtype=np.float32))
        dev_o = dev.load_margins()
        dev_neg = np.array([r["label"] == "no" for r in rows["dev"]])
        dev_fpr = float((dev_o[dev_neg] > 0).mean())
        tau = threshold_at_fpr(dev_q, dev_neg, dev_fpr)

        fs = store("fresh")
        Q = probe.decision(np.asarray(fs.load_layer(layer), dtype=np.float32))
        O = fs.load_margins()

        def within_delta(i):
            return within_category_auroc(Q[i], y[i], category[i]) - within_category_auroc(O[i], y[i], category[i])

        def pooled_delta(i):
            return auroc(Q[i], y[i]) - auroc(O[i], y[i])

        def recall_delta(i):
            p = i[small_pos[i]]
            return float((Q[p] > tau).mean() - (O[p] > 0).mean())

        def fpr_delta(i):
            n = i[~y[i]]
            return float((Q[n] > tau).mean() - (O[n] > 0).mean())

        idx_small, idx_all = np.flatnonzero(small), np.flatnonzero(np.ones(len(y), bool))
        entry = {"layer": layer, "l2": l2, "reproduce_max_abs_diff": reproduce, "tau_q": tau, "dev_fpr_output": 100 * dev_fpr,
                 "small": {"within_category": {"Q": 100 * within_category_auroc(Q[small], y[small], category[small]),
                                               "O": 100 * within_category_auroc(O[small], y[small], category[small]),
                                               "delta": ci(within_delta, idx_small)},
                           "pooled": {"Q": 100 * auroc(Q[small], y[small]), "O": 100 * auroc(O[small], y[small]),
                                      "delta": ci(pooled_delta, idx_small)}},
                 "all": {"within_category": {"Q": 100 * within_category_auroc(Q, y, category),
                                             "O": 100 * within_category_auroc(O, y, category),
                                             "delta": ci(within_delta, idx_all)},
                         "pooled": {"Q": 100 * auroc(Q, y), "O": 100 * auroc(O, y), "delta": ci(pooled_delta, idx_all)}},
                 "recall_small": {"Q": 100 * float((Q[small_pos] > tau).mean()), "O": 100 * float((O[small_pos] > 0).mean()),
                                  "delta": ci(recall_delta, idx_all)},
                 "fpr": {"Q": 100 * float((Q[~y] > tau).mean()), "O": 100 * float((O[~y] > 0).mean()),
                         "delta": ci(fpr_delta, idx_all)}}
        d1 = entry["small"]["within_category"]["delta"]
        d2, f2 = entry["recall_small"]["delta"], entry["fpr"]["delta"]
        d3 = entry["all"]["within_category"]["delta"]
        entry["F1"] = bool(d1["estimate"] >= 1.0 and d1["lo"] > 0)
        entry["F2"] = bool(d2["estimate"] >= 3.0 and d2["lo"] > 0 and f2["estimate"] <= 1.0)
        entry["F3"] = bool(d3["lo"] > -0.5)
        entry["method_claimed"] = entry["F2"] and entry["F3"]
        # Post hoc (not part of F1-F5): FPR by negative type, to separate visual evidence from scene-context
        # guessing (which would raise false "yes" on adversarial, co-occurring negatives), and recall on all
        # positives.
        kind = np.array([r["split"] for r in fresh])
        entry["post_hoc"] = {"fpr_by_negative_type": {k: {"O": 100 * float((O[(kind == k) & ~y] > 0).mean()),
                                                          "Q": 100 * float((Q[(kind == k) & ~y] > tau).mean())}
                                                      for k in ("random", "popular", "adversarial")},
                             "recall_all": {"O": 100 * float((O[y] > 0).mean()), "Q": 100 * float((Q[y] > tau).mean())}}
        # Addendum F4/F5: the MLP encoder probe, scored on the fresh set from its saved network.
        enc = ROOT / "outputs/omission" / model / "base/probes_mlp/E_mlp_fresh.npz"
        if enc.exists():
            npz = np.load(enc)
            if list(npz["ids"]) != [r["sample_id"] for r in fresh]:
                raise ValueError(f"{model}: E_mlp fresh scores are not aligned with fresh.jsonl")
            E = npz["scores"].astype(np.float64)

            def enc_delta(i, E=E):
                return within_category_auroc(E[i], y[i], category[i]) - within_category_auroc(O[i], y[i], category[i])

            entry["encoder"] = {"reproduce_max_abs_diff": float(npz["reproduce_max_abs_diff"]),
                                "small": {"within_delta": ci(enc_delta, idx_small),
                                          "pooled_delta": ci(lambda i: auroc(E[i], y[i]) - auroc(O[i], y[i]), idx_small)},
                                "all": {"within_delta": ci(enc_delta, idx_all),
                                        "pooled_delta": ci(lambda i: auroc(E[i], y[i]) - auroc(O[i], y[i]), idx_all)}}
            d4, d5 = entry["encoder"]["small"]["within_delta"], entry["encoder"]["all"]["within_delta"]
            entry["F4"] = bool(d4["estimate"] >= 1.0 and d4["lo"] > 0)
            entry["F5"] = bool(d5["estimate"] >= 1.0 and d5["lo"] > 0)
            print(f"{model}: encoder F4 {entry['F4']} small within {d4['estimate']:+.2f} [{d4['lo']:+.2f},{d4['hi']:+.2f}] | "
                  f"F5 {entry['F5']} all within {d5['estimate']:+.2f} [{d5['lo']:+.2f},{d5['hi']:+.2f}]", flush=True)
        result[model] = entry
        print(f"{model}: layer {layer}, reproduce {reproduce:.1e} | F1 {entry['F1']} small within "
              f"{d1['estimate']:+.2f} [{d1['lo']:+.2f},{d1['hi']:+.2f}] pooled "
              f"{entry['small']['pooled']['delta']['estimate']:+.2f} | F2 {entry['F2']} recall {d2['estimate']:+.2f} "
              f"[{d2['lo']:+.2f},{d2['hi']:+.2f}] FPR {f2['estimate']:+.2f} | F3 {entry['F3']} all within "
              f"{d3['estimate']:+.2f} [{d3['lo']:+.2f},{d3['hi']:+.2f}]", flush=True)
    n_f1 = sum(result[m]["F1"] for m in MODELS)
    result["summary"] = {"F1_models": n_f1, "readout_loss_general": n_f1 >= 3,
                         "method_models": [m for m in MODELS if result[m]["method_claimed"]],
                         "encoder_tested": [m for m in MODELS if "F4" in result[m]],
                         "encoder_loss_models": [m for m in MODELS if result[m].get("F4") or result[m].get("F5")]}
    write_json(ROOT / "outputs/omission/fresh_readout.json", result)
    print(json.dumps(result["summary"]), flush=True)
    print("OM_FRESH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
