"""Rules B1-B5 and Holm-adjusted p-values (spec docs/superpowers/specs/2026-12-28-readout-baselines-transfer.md).

    .venv/Scripts/python.exe -u scripts/om_baselines_eval.py

CPU only. Reads the fresh-test features, the GPU scores of scripts/om_baselines_gpu.py (rules whose scores are
missing are skipped and reported as pending) and the rethink study's POPE-test scores. The bootstrap is
fcct.rb_metrics.cluster_bootstrap's algorithm (same seed, same draws), extended to return its resamples for p-values;
the F-rule CIs it recomputes must equal those in outputs/omission/fresh_readout.json.
Writes outputs/omission/baselines.json.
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
BASE = ROOT / "outputs/omission/baselines"


def boot(stat, groups, n=N_BOOT, seed=17):
    """cluster_bootstrap with the resamples kept: estimate, 95% percentile CI, two-sided bootstrap p for zero."""
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        for attempt in range(100):
            chosen = rng.integers(0, len(unique), len(unique))
            idx = np.concatenate([members[g] for g in chosen])
            try:
                values.append(float(stat(idx)))
                break
            except ValueError:
                if attempt == 99:
                    raise
    v = np.asarray(values)
    p = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    return {"estimate": 100 * float(stat(np.arange(len(groups)))), "lo": 100 * float(np.percentile(v, 2.5)),
            "hi": 100 * float(np.percentile(v, 97.5)), "p": p}


def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values over a family {name: p}."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for k, name in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvalues[name]))
        out[name] = running
    return out


def load_gpu(model, name, ids):
    folder = BASE / model / name
    shards = sorted(folder.glob("shard_*.npz")) if folder.exists() else []
    if not shards:
        return None
    parts = [np.load(s) for s in shards]
    got = np.concatenate([p["ids"] for p in parts])
    if len(got) != len(ids):
        return None  # still running
    if list(got) != list(ids):
        raise ValueError(f"{model}/{name}: GPU scores are not aligned with their question file")
    keys = [k for k in parts[0].files if k not in ("ids", "layer", "reproduce_max_abs_diff")]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    if "reproduce_max_abs_diff" in parts[0].files:
        out["reproduce_max_abs_diff"] = float(max(float(p["reproduce_max_abs_diff"]) for p in parts))
    return out


def main():
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import threshold_at_fpr, unique_first
    from fcct.rb_claims import _object_prior
    from fcct.rb_data import question_object
    from fcct.rb_features import ShardStore
    from fcct.rb_methods import Logistic
    from fcct.rb_metrics import auroc

    rows = {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in
            (("probe_train", "probe_train.jsonl"), ("dev", "val.jsonl"), ("test", "pope.jsonl"), ("fresh", "fresh.jsonl"))}
    amber = read_jsonl(ROOT / "data/fcct/amber_exist.jsonl")
    fresh = rows["fresh"]
    areas = json.loads((ROOT / "data/fcct/fresh_areas.json").read_text(encoding="utf-8"))
    y = np.array([r["label"] == "yes" for r in fresh])
    groups = np.array([str(r["image_id"]) for r in fresh])
    category = np.array([question_object(r) for r in fresh])
    area = np.array([areas.get(r["sample_id"], np.nan) for r in fresh])
    small_pos = y & (area < np.quantile(area[y], 0.2))
    small = small_pos | ~y
    idx_all, idx_small = np.arange(len(y)), np.flatnonzero(small)
    saved_fresh = json.loads((ROOT / "outputs/omission/fresh_readout.json").read_text(encoding="utf-8"))

    ya = np.array([r["label"] == "yes" for r in amber])
    ga = np.array([str(r["image_id"]) for r in amber])
    ca = np.array([r["object"] for r in amber])
    novel = np.array([not r["in_coco"] for r in amber])

    def recall_gap(A, ta, B, tb, pos_mask):
        """Recall difference on pos_mask positives: (A > ta) - (B > tb)."""
        def stat(i):
            p = i[pos_mask[i]]
            if len(p) == 0:
                raise ValueError("no positives")
            return float((A[p] > ta).mean() - (B[p] > tb).mean())
        return stat

    def fpr_gap(A, ta, B, tb, yy):
        def stat(i):
            n = i[~yy[i]]
            return float((A[n] > ta).mean() - (B[n] > tb).mean())
        return stat

    def within_gap(A, B, yy, cc):
        return lambda i: (within_category_auroc(A[i], yy[i], cc[i]) - within_category_auroc(B[i], yy[i], cc[i]))

    result = {"spec": "docs/superpowers/specs/2026-12-28-readout-baselines-transfer.md", "n_boot": N_BOOT,
              "amber_counts": {"questions": int(len(ya)), "positives": int(ya.sum()), "novel_share": float(novel.mean()),
                               "images": int(len(set(ga)))}}
    pfam = {k: {} for k in ("F1", "F2", "F5", "B1", "B2", "B3", "B4a", "B4b")}
    for model in MODELS:
        root = ROOT / "outputs/readback" / model
        sel = json.loads((root / "results.json").read_text(encoding="utf-8"))
        layer = int(sel["selection"]["probe_best_layer"])
        l2 = float(sel["layers"]["probe_l2"][layer])

        def store(split):
            meta = json.loads((root / "features" / split / "meta.json").read_text(encoding="utf-8"))
            return ShardStore(root / "features" / split, rows[split], model=meta["model"], shard=meta["shard"])

        st = {s: store(s) for s in ("probe_train", "dev", "fresh")}
        probe = Logistic().fit(np.asarray(st["probe_train"].load_layer(layer), dtype=np.float32),
                               np.array([r["label"] == "yes" for r in rows["probe_train"]]), l2)
        dev_q = probe.decision(np.asarray(st["dev"].load_layer(layer), dtype=np.float32))
        dev_o = st["dev"].load_margins()
        dev_neg = np.array([r["label"] == "no" for r in rows["dev"]])
        dev_fpr = float((dev_o[dev_neg] > 0).mean())
        tau = threshold_at_fpr(dev_q, dev_neg, dev_fpr)
        if abs(tau - saved_fresh[model]["tau_q"]) > 1e-6:
            raise ValueError(f"{model}: tau_Q differs from the fresh test's")
        Q = probe.decision(np.asarray(st["fresh"].load_layer(layer), dtype=np.float32))
        O = st["fresh"].load_margins()
        entry = {"layer": layer}

        # Pre-registered F-rules, recomputed with p-values (CIs must match the fresh test's).
        f1 = boot(lambda i: within_gap(Q[idx_small], O[idx_small], y[idx_small], category[idx_small])(i), groups[idx_small])
        f2 = boot(recall_gap(Q, tau, O, 0.0, small_pos), groups)
        saved = saved_fresh[model]
        for name, mine, ref in (("F1", f1, saved["small"]["within_category"]["delta"]),
                                ("F2", f2, saved["recall_small"]["delta"])):
            if abs(mine["lo"] - ref["lo"]) > 1e-6 or abs(mine["estimate"] - ref["estimate"]) > 1e-6:
                raise ValueError(f"{model} {name}: recomputed CI differs from fresh_readout.json")
        entry["F1"], entry["F2"] = f1, f2
        pfam["F1"][model], pfam["F2"][model] = f1["p"], f2["p"]
        enc = ROOT / "outputs/omission" / model / "base/probes_mlp/E_mlp_fresh.npz"
        if enc.exists():
            E = np.load(enc)["scores"].astype(np.float64)
            entry["F5"] = boot(within_gap(E, O, y, category), groups)
            pfam["F5"][model] = entry["F5"]["p"]

        # B1: output + object prior, thresholded on dev at the answer's dev FPR.
        S = {s: {"margin": st[s].load_margins(), "y": np.array([r["label"] == "yes" for r in rows[s]]),
                 "groups": np.array([str(r["image_id"]) for r in rows[s]])} for s in ("probe_train", "dev", "fresh")}
        stack = _object_prior(rows, S)
        P_dev, P = stack("dev"), stack("fresh")
        tau_p = threshold_at_fpr(P_dev, dev_neg, dev_fpr)
        entry["B1"] = {"recall_small": {"Q": 100 * float((Q[small_pos] > tau).mean()), "O": 100 * float((O[small_pos] > 0).mean()),
                                        "O+prior": 100 * float((P[small_pos] > tau_p).mean())},
                       "fpr": {"Q": 100 * float((Q[~y] > tau).mean()), "O": 100 * float((O[~y] > 0).mean()),
                               "O+prior": 100 * float((P[~y] > tau_p).mean())},
                       "prior_minus_O_recall": boot(recall_gap(P, tau_p, O, 0.0, small_pos), groups),
                       "Q_minus_prior_recall": boot(recall_gap(Q, tau, P, tau_p, small_pos), groups),
                       "Q_minus_prior_within_small": boot(lambda i: within_gap(Q[idx_small], P[idx_small], y[idx_small],
                                                                               category[idx_small])(i), groups[idx_small])}
        entry["B1"]["holds"] = entry["B1"]["Q_minus_prior_recall"]["lo"] > 0
        pfam["B1"][model] = entry["B1"]["Q_minus_prior_recall"]["p"]

        fresh_fpr = float((O[~y] > 0).mean())
        # Descriptive, for the figure: every score at the answer's fresh FPR.
        entry["matched_fresh"] = {"fpr": 100 * fresh_fpr, "O": 100 * float((O[small_pos] > 0).mean()),
                                  "O+prior": 100 * float((P[small_pos] > threshold_at_fpr(P, ~y, fresh_fpr)).mean()),
                                  "Q": 100 * float((Q[small_pos] > threshold_at_fpr(Q, ~y, fresh_fpr)).mean())}
        # B2: VCD on the fresh set.
        v = load_gpu(model, "vcd", [r["sample_id"] for r in fresh])
        if v is not None:
            V = (v["vcd_yes"] - v["vcd_no"]).astype(np.float64)
            tq, tv = threshold_at_fpr(Q, ~y, fresh_fpr), threshold_at_fpr(V, ~y, fresh_fpr)
            entry["B2"] = {"reproduce_max_abs_diff": v["reproduce_max_abs_diff"], "matched_fpr": 100 * fresh_fpr,
                           "native": {"recall_small": 100 * float((V[small_pos] > 0).mean()), "fpr": 100 * float((V[~y] > 0).mean()),
                                      "recall_all": 100 * float((V[y] > 0).mean())},
                           "matched": {"Q": 100 * float((Q[small_pos] > tq).mean()), "VCD": 100 * float((V[small_pos] > tv).mean()),
                                       "O": 100 * float((O[small_pos] > 0).mean())},
                           "native_minus_O_recall": boot(recall_gap(V, 0.0, O, 0.0, small_pos), groups),
                           "native_minus_O_fpr": boot(fpr_gap(V, 0.0, O, 0.0, y), groups),
                           "Q_minus_VCD_matched": boot(recall_gap(Q, tq, V, tv, small_pos), groups),
                           "VCD_minus_O_within_small": boot(lambda i: within_gap(V[idx_small], O[idx_small], y[idx_small],
                                                                                 category[idx_small])(i), groups[idx_small])}
            entry["B2"]["holds"] = entry["B2"]["Q_minus_VCD_matched"]["lo"] > 0
            pfam["B2"][model] = entry["B2"]["Q_minus_VCD_matched"]["p"]

        # B3: template 2, the unchanged probe on the new hidden state.
        t = load_gpu(model, "t2", [r["sample_id"] for r in fresh])
        if t is not None:
            O2 = t["margin"].astype(np.float64)
            Q2 = probe.decision(t["hidden"].astype(np.float32))
            fpr2 = float((O2[~y] > 0).mean())
            t2q = threshold_at_fpr(Q2, ~y, fpr2)
            gap = boot(recall_gap(Q2, t2q, O2, 0.0, small_pos), groups)
            entry["B3"] = {"fpr_O2": 100 * fpr2, "recall_small": {"O2": 100 * float((O2[small_pos] > 0).mean()),
                                                                  "Q2": 100 * float((Q2[small_pos] > t2q).mean()),
                                                                  "O": 100 * float((O[small_pos] > 0).mean())},
                           "Q2_minus_O2": gap,
                           "O2_minus_O_recall": boot(recall_gap(O2, 0.0, O, 0.0, small_pos), groups),
                           "Q2_at_tau": {"recall_small": 100 * float((Q2[small_pos] > tau).mean()), "fpr": 100 * float((Q2[~y] > tau).mean())},
                           "within_small_Q2_minus_O2": boot(lambda i: within_gap(Q2[idx_small], O2[idx_small], y[idx_small],
                                                                                 category[idx_small])(i), groups[idx_small])}
            entry["B3"]["holds"] = gap["estimate"] >= 3.0 and gap["lo"] > 0
            pfam["B3"][model] = gap["p"]

        # B4: AMBER existence questions.
        a = load_gpu(model, "amber", [r["sample_id"] for r in amber])
        if a is not None:
            Oa = a["margin"].astype(np.float64)
            Qa = probe.decision(a["hidden"].astype(np.float32))
            fa = float((Oa[~ya] > 0).mean())
            tqa = threshold_at_fpr(Qa, ~ya, fa)
            b4 = {"fpr_O": 100 * fa, "auroc": {"O": 100 * auroc(Oa, ya), "Q": 100 * auroc(Qa, ya)}}
            for key, mask in (("all", np.ones(len(ya), bool)), ("novel", novel), ("coco", ~novel)):
                sub = np.flatnonzero(mask)
                pos = ya & mask
                b4[key] = {"n_pos": int(pos.sum()), "recall_O": 100 * float((Oa[pos] > 0).mean()),
                           "recall_Q_matched": 100 * float((Qa[pos] > tqa).mean()),
                           "Q_minus_O_matched": boot(recall_gap(Qa, tqa, Oa, 0.0, pos), ga),
                           "within_Q_minus_O": boot(lambda i, s=sub: within_gap(Qa[s], Oa[s], ya[s], ca[s])(i), ga[sub]),
                           "at_tau": {"recall_Q": 100 * float((Qa[pos] > tau).mean()),
                                      "fpr_Q": 100 * float((Qa[mask & ~ya] > tau).mean()),
                                      "fpr_O": 100 * float((Oa[mask & ~ya] > 0).mean())}}
            b4["B4a"] = b4["all"]["Q_minus_O_matched"]["lo"] > 0 and b4["all"]["within_Q_minus_O"]["lo"] > -0.5
            b4["B4b"] = b4["novel"]["Q_minus_O_matched"]["lo"] > 0 and b4["novel"]["within_Q_minus_O"]["lo"] > -0.5
            entry["B4"] = b4
            pfam["B4a"][model] = b4["all"]["Q_minus_O_matched"]["p"]
            pfam["B4b"][model] = b4["novel"]["Q_minus_O_matched"]["p"]
        result[model] = entry
        print(f"{model}: B1 Q-prior {entry['B1']['Q_minus_prior_recall']}  B2 {'B2' in entry}  B3 {'B3' in entry}  "
              f"B4 {'B4' in entry}", flush=True)

    # B5: POPE test, rethink study's scores (descriptive).
    test = rows["test"]
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    pareas = json.loads((ROOT / "data/fcct/object_areas.json").read_text(encoding="utf-8"))
    tid = [r["sample_id"] for r in test]
    tg = np.array([str(r["image_id"]) for r in test])
    ty = np.array([repope.get(i) == "yes" for i in tid])
    keep = unique_first([(r["image_id"], question_object(r), r["label"]) for r in test]) & np.array([i in repope for i in tid])
    tarea = np.array([pareas.get(i, np.nan) for i in tid])
    wa = keep & ty & np.isfinite(tarea)
    tsmall = wa & (tarea < np.quantile(tarea[wa], 0.2))
    b5 = {}
    for model in ("llava", "qwen"):
        z = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")
        scores = {"Q": z["probe_best"], "IRI (paper)": z["iri_paper"], "IRI (uniform)": z["iri_uniform"],
                  "C-IRI": z["c_iri"], "O+prior": z["output_plus_prior"]}
        vcd = ROOT / "outputs/rethink" / model / "scores/vcd.jsonl"
        if vcd.exists():
            d = {r["sample_id"]: r["lp_yes"] - r["lp_no"] for r in read_jsonl(vcd)}
            scores["VCD"] = np.array([d[i] for i in tid])
        O = z["output"]
        neg = keep & ~ty
        f = float((O[neg] > 0).mean())
        idx = np.flatnonzero(keep)
        entry = {"fpr_O": 100 * f, "recall_small_O": 100 * float((O[tsmall] > 0).mean())}
        tq = threshold_at_fpr(scores["Q"], neg, f)
        for name, s in scores.items():
            ts = threshold_at_fpr(s, neg, f)
            entry[name] = {"recall_small_matched": 100 * float((s[tsmall] > ts).mean()),
                           "native_recall_small": 100 * float((s[tsmall] > 0).mean()) if name not in ("Q", "O+prior") else None,
                           "native_fpr": 100 * float((s[neg] > 0).mean()) if name not in ("Q", "O+prior") else None}
            if name != "Q":
                entry[name]["Q_minus"] = boot(lambda i, s=s, ts=ts: float(
                    (scores["Q"][idx[i][tsmall[idx[i]]]] > tq).mean() - (s[idx[i][tsmall[idx[i]]]] > ts).mean()), tg[idx])
        b5[model] = entry
        print(f"B5 {model}: " + ", ".join(f"{k} {v['recall_small_matched']:.1f}" for k, v in entry.items() if isinstance(v, dict)), flush=True)
    result["B5"] = b5
    result["holm"] = {fam: holm(p) for fam, p in pfam.items() if p}
    write_json(ROOT / "outputs/omission/baselines.json", result)
    print(json.dumps(result["holm"], indent=1), flush=True)
    print("OM_BASELINES_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
