"""B9, B10 and M1 (docs/superpowers/specs/2026-12-28-head-edit.md): the answer-head edit's transfer to AMBER, its
side effects on other yes/no questions, and why the answer misses what the edit recovers.

    .venv/Scripts/python.exe -u scripts/om_review_eval2.py [--parts m1 b9b10]

Needs the B8 inputs (feature stores, head.npz, outputs/omission/review/b8.json) and, for B9/B10, the GPU pass of
scripts/om_review_gpu2.py. Writes outputs/omission/review/{m1,b9b10}.json.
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

from om_baselines_eval import MODELS, N_BOOT, boot, holm, load_gpu
from om_prior_check import within_category_auroc
from om_review_eval import Context, head_finetune, rms_norm

OUT = ROOT / "outputs/omission/review"
SPEC = "docs/superpowers/specs/2026-12-28-head-edit.md"
TASK = {"discriminative-attribute-state": "state", "discriminative-attribute-number": "number",
        "discriminative-attribute-action": "action", "discriminative-relation": "relation", "relation": "relation"}


def boot_values(stat, groups, n=N_BOOT, seed=17):
    """The resampled statistics of om_baselines_eval.boot (same resamples)."""
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        for attempt in range(100):
            idx = np.concatenate([members[g] for g in rng.integers(0, len(unique), len(unique))])
            try:
                values.append(float(stat(idx)))
                break
            except ValueError:
                if attempt == 99:
                    raise
    return np.asarray(values)


def noninferior(stat, groups, margin=0.01):
    """Estimate, CI and one-sided p for 'difference <= -margin' (fractions in, points out)."""
    v = boot_values(stat, groups)
    est = float(stat(np.arange(len(groups))))
    return {"estimate": 100 * est, "lo": 100 * float(np.percentile(v, 2.5)), "hi": 100 * float(np.percentile(v, 97.5)),
            "p_inferior": float((v <= -margin).mean())}


def auroc_np(score, y):
    from fcct.rb_metrics import auroc
    if y.all() or not y.any():
        raise ValueError("one class")
    return auroc(score, y)


class Edit:
    """B8's head edit, recomputed, with its development threshold."""

    def __init__(self, ctx):
        b8 = json.loads((OUT / "b8.json").read_text(encoding="utf-8"))[ctx.model]
        self.lam = float(b8["chosen"]["head_ft"])
        self.head = dict(np.load(ROOT / "outputs/readback" / ctx.model / "head.npz"))
        first = sorted((ROOT / "outputs/readback" / ctx.model / "features/fresh").glob("hidden_*.npy"))[0]
        self.L = int(np.load(first, mmap_mode="r").shape[1] - 1)
        self.Z = {s: rms_norm(ctx.st[s].load_layer(self.L), self.head) for s in ctx.st}
        self.f = head_finetune(self.Z["probe_train"], ctx.Y["probe_train"], self.head["w_yes"], self.head["w_no"], self.lam)
        self.F = {s: self.f(self.Z[s]) for s in self.Z}
        self.tau = ctx.dev_threshold(self.F["dev"])
        recall = 100 * float((self.F["fresh"][ctx.small_pos] > self.tau).mean())
        if abs(recall - b8["methods"]["head_ft"]["recall_small_dev"]) > 1e-6:
            raise ValueError(f"{ctx.model}: recomputed head edit does not reproduce B8 ({recall} vs "
                             f"{b8['methods']['head_ft']['recall_small_dev']})")
        self.recall_small = recall


def part_m1(ctx_of):
    from fcct.rb_metrics import auroc
    out = {}
    areas = json.loads((ROOT / "data/fcct/fresh_areas.json").read_text(encoding="utf-8"))
    for model in MODELS:
        ctx = ctx_of(model)
        e = Edit(ctx)
        Wy, Wn, bias = e.f.params
        d = e.head["w_yes"].astype(np.float64).mean(0) - e.head["w_no"].astype(np.float64).mean(0)
        d2 = Wy.astype(np.float64).mean(0) - Wn.astype(np.float64).mean(0)
        delta = d2 - d
        rel_rows = float(np.sqrt(((Wy - e.head["w_yes"]) ** 2).sum() + ((Wn - e.head["w_no"]) ** 2).sum())
                         / np.sqrt((e.head["w_yes"].astype(np.float64) ** 2).sum() + (e.head["w_no"].astype(np.float64) ** 2).sum()))
        entry = {"lambda": e.lam, "bias": bias, "rel_change_d": float(np.linalg.norm(delta) / np.linalg.norm(d)),
                 "rel_change_rows": rel_rows, "cos_d_d2": float(d @ d2 / np.linalg.norm(d) / np.linalg.norm(d2))}
        # Evidence outside the answer's direction.
        u = d / np.linalg.norm(d)
        proj = {s: (e.Z[s] - np.outer(e.Z[s].astype(np.float64) @ u, u)).astype(np.float32) for s in e.Z}
        best = None
        for l2 in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            m = ctx.Logistic().fit(proj["probe_train"], ctx.Y["probe_train"], l2)
            a = auroc(m.decision(proj["dev"]), ctx.Y["dev"])
            if best is None or a > best[0]:
                best = (a, l2, m)
        P = best[2].decision(proj["fresh"])
        along = float(np.abs(np.corrcoef(P, proj["fresh"].astype(np.float64) @ u)[0, 1])) if np.std(proj["fresh"] @ u) > 1e-9 else 0.0
        s = ctx.idx_small
        y, c, O, g = ctx.y, ctx.category, ctx.O["fresh"], ctx.groups
        within = lambda A, B, idx: (lambda i: within_category_auroc(A[idx][i], y[idx][i], c[idx][i])
                                    - within_category_auroc(B[idx][i], y[idx][i], c[idx][i]))
        entry["complement_probe"] = {"l2": best[1], "dev_auroc": 100 * best[0], "corr_with_answer_direction": along,
                                     "within_small_minus_O": boot(within(P, O, s), g[s]),
                                     "auroc_all": 100 * auroc(P, y), "auroc_O_all": 100 * auroc(O, y)}
        # Alignment of the edit with the final-layer probe.
        fl = None
        for l2 in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            m = ctx.Logistic().fit(e.Z["probe_train"], ctx.Y["probe_train"], l2)
            a = auroc(m.decision(e.Z["dev"]), ctx.Y["dev"])
            if fl is None or a > fl[0]:
                fl = (a, m)
        w_raw = (fl[1].w / fl[1].std).cpu().numpy().astype(np.float64)
        entry["cos_delta_final_probe"] = float(delta @ w_raw / np.linalg.norm(delta) / np.linalg.norm(w_raw))
        entry["cos_d_final_probe"] = float(d @ w_raw / np.linalg.norm(d) / np.linalg.norm(w_raw))
        # Gain by area fifth.
        area = np.array([areas.get(r["sample_id"], np.nan) for r in ctx.rows["fresh"]])
        edges = np.quantile(area[y], [0.2, 0.4, 0.6, 0.8])
        fifth = np.where(y, np.searchsorted(edges, area, side="right"), -1)
        entry["by_fifth"] = []
        for k in range(5):
            idx = np.flatnonzero((fifth == k) | ~y)
            entry["by_fifth"].append({"edit_minus_O": boot(within(e.F["fresh"], O, idx), g[idx]),
                                      "recall_O": 100 * float((O[fifth == k] > 0).mean()),
                                      "recall_edit": 100 * float((e.F["fresh"][fifth == k] > e.tau).mean())})
        out[model] = entry
        print(f"M1 {model}: |dd|/|d| {entry['rel_change_d']:.3f} rows {rel_rows:.4f} cos {entry['cos_d_d2']:.3f} | "
              f"complement {entry['complement_probe']['within_small_minus_O']['estimate']:+.2f} "
              f"[{entry['complement_probe']['within_small_minus_O']['lo']:+.2f}, {entry['complement_probe']['within_small_minus_O']['hi']:+.2f}] | "
              f"cos(delta, w_final) {entry['cos_delta_final_probe']:+.3f} | fifths "
              + " ".join(f"{b['edit_minus_O']['estimate']:+.2f}" for b in entry["by_fifth"]), flush=True)
    return out


def part_b9b10(ctx_of):
    from fcct.io import read_jsonl
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_metrics import auroc
    amber = read_jsonl(ROOT / "data/fcct/amber_exist.jsonl")
    disc = read_jsonl(ROOT / "data/fcct/amber_disc.jsonl")
    ya = np.array([r["label"] == "yes" for r in amber]); ga = np.array([str(r["image_id"]) for r in amber])
    ca = np.array([r["object"] for r in amber]); novel = np.array([not r["in_coco"] for r in amber])
    yd = np.array([r["label"] == "yes" for r in disc]); gd = np.array([str(r["image_id"]) for r in disc])
    td = np.array([TASK[r["type"]] for r in disc])
    out, pfam = {}, {"B9": {}, "B10": {}}
    for model in MODELS:
        ex = load_gpu_review(model, "amber_exist", [r["sample_id"] for r in amber])
        di = load_gpu_review(model, "amber_disc", [r["sample_id"] for r in disc])
        if ex is None or di is None:
            print(f"B9/B10 {model}: GPU pass incomplete, skipped", flush=True)
            continue
        ctx = ctx_of(model)
        e = Edit(ctx)
        entry = {"lambda": e.lam, "tau_f": e.tau, "reproduce_max_abs_diff": ex["reproduce_max_abs_diff"]}
        # B9.
        Oa = ex["margin"].astype(np.float64)
        Fa = e.f(rms_norm(ex["hidden"], e.head))
        b4 = load_gpu(model, "amber", [r["sample_id"] for r in amber])
        probe = ctx.Logistic().fit(ctx.H["probe_train"], ctx.Y["probe_train"], ctx.l2)
        Qa = probe.decision(b4["hidden"].astype(np.float32))
        fa = float((Oa[~ya] > 0).mean())
        tfa, tqa = threshold_at_fpr(Fa, ~ya, fa), threshold_at_fpr(Qa, ~ya, fa)

        def recall_gap(A, ta, B, tb, pos):
            def stat(i):
                p = i[pos[i]]
                if len(p) == 0:
                    raise ValueError("no positives")
                return float((A[p] > ta).mean() - (B[p] > tb).mean())
            return stat
        b9 = {"fpr_O": 100 * fa, "auroc": {"O": 100 * auroc(Oa, ya), "edit": 100 * auroc(Fa, ya), "Q": 100 * auroc(Qa, ya)},
              "at_tau_f": {"recall_edit": 100 * float((Fa[ya] > e.tau).mean()), "fpr_edit": 100 * float((Fa[~ya] > e.tau).mean()),
                           "recall_O": 100 * float((Oa[ya] > 0).mean()), "fpr_O": 100 * fa}}
        for key, mask in (("all", np.ones(len(ya), bool)), ("novel", novel)):
            sub = np.flatnonzero(mask)
            pos = ya & mask
            b9[key] = {"recall_O": 100 * float((Oa[pos] > 0).mean()), "recall_edit": 100 * float((Fa[pos] > tfa).mean()),
                       "edit_minus_O": boot(recall_gap(Fa, tfa, Oa, 0.0, pos), ga),
                       "edit_minus_Q": boot(recall_gap(Fa, tfa, Qa, tqa, pos), ga),
                       "within_edit_minus_O": boot(lambda i, s=sub: within_category_auroc(Fa[s][i], ya[s][i], ca[s][i])
                                                   - within_category_auroc(Oa[s][i], ya[s][i], ca[s][i]), ga[sub])}
        b9["B9"] = b9["all"]["edit_minus_O"]["lo"] > 0 and b9["all"]["within_edit_minus_O"]["lo"] > -0.5
        pfam["B9"][model] = b9["all"]["edit_minus_O"]["p"]
        entry["b9"] = b9
        # B10.
        Od = di["margin"].astype(np.float64)
        Fd = e.f(rms_norm(di["hidden"], e.head))
        dec_e, dec_o = Fd > e.tau, Od > 0
        acc = lambda idx: (lambda i: float(((dec_e[idx][i] == yd[idx][i]).mean()) - (dec_o[idx][i] == yd[idx][i]).mean()))
        auc = lambda idx: (lambda i: auroc_np(Fd[idx][i], yd[idx][i]) - auroc_np(Od[idx][i], yd[idx][i]))
        b10 = {}
        for key in ("pooled", "state", "number", "action", "relation"):
            idx = np.arange(len(yd)) if key == "pooled" else np.flatnonzero(td == key)
            b10[key] = {"n": int(len(idx)), "acc_O": 100 * float((dec_o[idx] == yd[idx]).mean()),
                        "acc_edit": 100 * float((dec_e[idx] == yd[idx]).mean()),
                        "auroc_O": 100 * auroc(Od[idx], yd[idx]), "auroc_edit": 100 * auroc(Fd[idx], yd[idx]),
                        "flip_share": 100 * float((dec_e[idx] != dec_o[idx]).mean()),
                        "acc_diff": noninferior(acc(idx), gd[idx]), "auroc_diff": noninferior(auc(idx), gd[idx])}
        b10["B10"] = b10["pooled"]["acc_diff"]["lo"] > -1.0 and b10["pooled"]["auroc_diff"]["lo"] > -1.0
        pfam["B10"][model] = max(b10["pooled"]["acc_diff"]["p_inferior"], b10["pooled"]["auroc_diff"]["p_inferior"])
        ex_dec_e, ex_dec_o = Fa > e.tau, Oa > 0
        b10["amber_existence"] = {"acc_O": 100 * float((ex_dec_o == ya).mean()), "acc_edit": 100 * float((ex_dec_e == ya).mean()),
                                  "acc_diff": noninferior(lambda i: float((ex_dec_e[i] == ya[i]).mean() - (ex_dec_o[i] == ya[i]).mean()), ga)}
        entry["b10"] = b10
        out[model] = entry
        print(f"B9 {model}: edit-O {b9['all']['edit_minus_O']['estimate']:+.1f} [{b9['all']['edit_minus_O']['lo']:+.1f}, "
              f"{b9['all']['edit_minus_O']['hi']:+.1f}] edit-Q {b9['all']['edit_minus_Q']['estimate']:+.1f} within "
              f"{b9['all']['within_edit_minus_O']['estimate']:+.2f} -> {b9['B9']} | B10 acc "
              f"{b10['pooled']['acc_diff']['estimate']:+.1f} [{b10['pooled']['acc_diff']['lo']:+.1f}, {b10['pooled']['acc_diff']['hi']:+.1f}] "
              f"auroc {b10['pooled']['auroc_diff']['estimate']:+.2f} [{b10['pooled']['auroc_diff']['lo']:+.2f}] flips "
              f"{b10['pooled']['flip_share']:.1f}% -> {b10['B10']}", flush=True)
    out["holm"] = {k: holm(v) for k, v in pfam.items() if v}
    out["n_B9"] = sum(bool(out[m]["b9"]["B9"]) for m in MODELS if m in out)
    out["n_B10"] = sum(bool(out[m]["b10"]["B10"]) for m in MODELS if m in out)
    return out


def load_gpu_review(model, name, ids):
    folder = OUT / "gpu2" / model / name
    shards = sorted(folder.glob("shard_*.npz")) if folder.exists() else []
    if not shards:
        return None
    parts = [np.load(s) for s in shards]
    got = np.concatenate([p["ids"] for p in parts])
    if len(got) != len(ids):
        return None
    if list(got) != list(ids):
        raise ValueError(f"{model}/{name}: GPU states are not aligned with their question file")
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("hidden", "margin")}
    out["reproduce_max_abs_diff"] = (float(max(float(p["reproduce_max_abs_diff"]) for p in parts))
                                     if "reproduce_max_abs_diff" in parts[0].files else None)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["m1", "b9b10"], choices=["m1", "b9b10"])
    args = parser.parse_args()
    from fcct.io import write_json
    cache = {}

    def ctx_of(model):
        if model not in cache:
            cache.clear()
            cache[model] = Context(model)
        return cache[model]
    for part in args.parts:
        result = {"m1": part_m1, "b9b10": part_b9b10}[part](ctx_of)
        result["spec"] = SPEC
        write_json(OUT / f"{part}.json", result)
        print(f"wrote {OUT / (part + '.json')}", flush=True)


if __name__ == "__main__":
    main()
