"""Review-response analyses B6, B7, B8 and R4s (spec docs/superpowers/specs/2026-12-28-review-response.md).

    .venv/Scripts/python.exe -u scripts/om_review_eval.py --parts b6 b7 b8 r4s

CPU (the logistic fits use the GPU if one is free). Reuses the fresh-test probe and the bootstrap of
scripts/om_baselines_eval.py. Writes outputs/omission/review/<part>.json; B8's contextual calibration is skipped
for a model until outputs/omission/review/cc_<model>.json exists.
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
import torch

from om_baselines_eval import MODELS, boot, holm, load_gpu
from om_prior_check import within_category_auroc

OUT = ROOT / "outputs/omission/review"
FOLDS, SEED = 5, 17


def recall_gap(A, ta, B, tb, pos):
    def stat(i):
        p = i[pos[i]]
        if len(p) == 0:
            raise ValueError("no positives")
        return float((A[p] > ta).mean() - (B[p] > tb).mean())
    return stat


def within_gap(A, B, y, c):
    return lambda i: within_category_auroc(A[i], y[i], c[i]) - within_category_auroc(B[i], y[i], c[i])


def group_folds(groups, k=FOLDS, seed=SEED):
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {g: int(r % k) for g, r in zip(unique[order], range(len(unique)))}
    return np.array([fold_of[g] for g in groups])


class Context:
    """Rows, fresh-test probe and fresh-set scores of one model (as in om_baselines_eval.py)."""

    def __init__(self, model):
        from fcct.io import read_jsonl
        from fcct.om_analysis import threshold_at_fpr
        from fcct.rb_data import question_object
        from fcct.rb_features import ShardStore
        from fcct.rb_methods import Logistic
        self.model = model
        self.rows = {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in
                     (("probe_train", "probe_train.jsonl"), ("dev", "val.jsonl"), ("fresh", "fresh.jsonl"))}
        fresh = self.rows["fresh"]
        areas = json.loads((ROOT / "data/fcct/fresh_areas.json").read_text(encoding="utf-8"))
        self.y = np.array([r["label"] == "yes" for r in fresh])
        self.groups = np.array([str(r["image_id"]) for r in fresh])
        self.category = np.array([question_object(r) for r in fresh])
        area = np.array([areas.get(r["sample_id"], np.nan) for r in fresh])
        self.small_pos = self.y & (area < np.quantile(area[self.y], 0.2))
        self.idx_small = np.flatnonzero(self.small_pos | ~self.y)
        root = ROOT / "outputs/readback" / model
        sel = json.loads((root / "results.json").read_text(encoding="utf-8"))
        self.layer = int(sel["selection"]["probe_best_layer"])
        self.l2 = float(sel["layers"]["probe_l2"][self.layer])
        self.st = {}
        for s in ("probe_train", "dev", "fresh"):
            meta = json.loads((root / "features" / s / "meta.json").read_text(encoding="utf-8"))
            self.st[s] = ShardStore(root / "features" / s, self.rows[s], model=meta["model"], shard=meta["shard"])
        self.H = {s: np.asarray(self.st[s].load_layer(self.layer), dtype=np.float32) for s in self.st}
        self.O = {s: self.st[s].load_margins() for s in self.st}
        self.Y = {s: np.array([r["label"] == "yes" for r in self.rows[s]]) for s in self.st}
        self.G = {s: np.array([str(r["image_id"]) for r in self.rows[s]]) for s in self.st}
        self.C = {s: np.array([question_object(r) for r in self.rows[s]]) for s in self.st}
        self.dev_neg = ~self.Y["dev"]
        self.dev_fpr = float((self.O["dev"][self.dev_neg] > 0).mean())
        self.fresh_fpr = float((self.O["fresh"][~self.y] > 0).mean())
        self.Logistic, self.thr = Logistic, threshold_at_fpr
        probe = Logistic().fit(self.H["probe_train"], self.Y["probe_train"], self.l2)
        self.tau = threshold_at_fpr(probe.decision(self.H["dev"]), self.dev_neg, self.dev_fpr)
        saved = json.loads((ROOT / "outputs/omission/fresh_readout.json").read_text(encoding="utf-8"))
        if abs(self.tau - saved[model]["tau_q"]) > 1e-6:
            raise ValueError(f"{model}: tau_Q differs from the fresh test's")
        self.Q = probe.decision(self.H["fresh"])

    def dev_threshold(self, dev_scores):
        return self.thr(dev_scores, self.dev_neg, self.dev_fpr)

    def small_recall(self, S, t):
        return 100 * float((S[self.small_pos] > t).mean())


def object_prior_stacker(names_tr, margin_tr, y_tr, groups_tr, Logistic):
    """B1's O+prior construction for an arbitrary vocabulary; returns f(names, margin) -> decision."""
    from fcct.rb_methods import oof_decisions
    vocab = sorted(set(names_tr))
    col = {n: i for i, n in enumerate(vocab)}

    def onehot(names):
        X = np.zeros((len(names), len(vocab)), dtype=np.float32)
        for i, n in enumerate(names):
            j = col.get(n)
            if j is not None:
                X[i, j] = 1.0
        return X
    X = onehot(names_tr)
    prior = Logistic().fit(X, y_tr, 1e-2)
    oof = oof_decisions(X, y_tr, groups_tr, 1e-2)
    stacker = Logistic().fit(np.column_stack([margin_tr, oof]), y_tr, 1e-4)
    return lambda names, margin: stacker.decision(np.column_stack([margin, prior.decision(onehot(names))]))


# ------------------------------------------------------------------------------------------------ B6
def part_b6(ctx_of):
    from fcct.io import read_jsonl
    from fcct.om_analysis import threshold_at_fpr
    from fcct.rb_methods import Logistic
    amber = read_jsonl(ROOT / "data/fcct/amber_exist.jsonl")
    ya = np.array([r["label"] == "yes" for r in amber])
    ga = np.array([str(r["image_id"]) for r in amber])
    ca = np.array([r["object"] for r in amber])
    novel = np.array([not r["in_coco"] for r in amber])
    out, pfam = {}, {"B6a": {}, "B6b": {}}
    for model in MODELS:
        ctx = ctx_of(model)
        a = load_gpu(model, "amber", [r["sample_id"] for r in amber])
        H, O = a["hidden"].astype(np.float32), a["margin"].astype(np.float64)
        fa = float((O[~ya] > 0).mean())
        entry = {"fpr_O": 100 * fa}
        for split_name, folds in (("by_image", group_folds(ga)), ("by_object", group_folds(ca))):
            Qin, Pin = np.zeros(len(ya)), np.zeros(len(ya))
            for k in range(FOLDS):
                tr, te = folds != k, folds == k
                Qin[te] = Logistic().fit(H[tr], ya[tr], ctx.l2).decision(H[te])
                if split_name == "by_image":
                    f = object_prior_stacker(ca[tr], O[tr], ya[tr], ga[tr], Logistic)
                    Pin[te] = f(ca[te], O[te])
            tq = threshold_at_fpr(Qin, ~ya, fa)
            res = {}
            for key, mask in (("all", np.ones(len(ya), bool)), ("novel", novel)):
                pos, sub = ya & mask, np.flatnonzero(mask)
                r = {"recall_O": 100 * float((O[pos] > 0).mean()), "recall_Qin": 100 * float((Qin[pos] > tq).mean()),
                     "Qin_minus_O": boot(recall_gap(Qin, tq, O, 0.0, pos), ga),
                     "within_Qin_minus_O": boot(lambda i, s=sub: within_gap(Qin[s], O[s], ya[s], ca[s])(i), ga[sub])}
                if split_name == "by_image":
                    tp = threshold_at_fpr(Pin, ~ya, fa)
                    r["recall_Pin"] = 100 * float((Pin[pos] > tp).mean())
                    r["Qin_minus_Pin"] = boot(recall_gap(Qin, tq, Pin, tp, pos), ga)
                    r["Pin_minus_O"] = boot(recall_gap(Pin, tp, O, 0.0, pos), ga)
                res[key] = r
            entry[split_name] = res
        alln = entry["by_image"]["all"]
        entry["B6a"] = bool(alln["Qin_minus_O"]["lo"] > 0 and alln["within_Qin_minus_O"]["lo"] > -0.5)
        entry["B6b"] = bool(alln["Qin_minus_Pin"]["lo"] > 0)
        pfam["B6a"][model], pfam["B6b"][model] = alln["Qin_minus_O"]["p"], alln["Qin_minus_Pin"]["p"]
        out[model] = entry
        print(f"B6 {model}: Qin-O {alln['Qin_minus_O']['estimate']:+.1f} [{alln['Qin_minus_O']['lo']:+.1f}, "
              f"{alln['Qin_minus_O']['hi']:+.1f}]  Qin-Pin {alln['Qin_minus_Pin']['estimate']:+.1f} "
              f"[{alln['Qin_minus_Pin']['lo']:+.1f}, {alln['Qin_minus_Pin']['hi']:+.1f}]  "
              f"by_object Qin-O {entry['by_object']['all']['Qin_minus_O']['estimate']:+.1f}", flush=True)
    out["holm"] = {k: holm(v) for k, v in pfam.items()}
    return out


# ------------------------------------------------------------------------------------------------ B7
SIZES = (100, 250, 500, 1000, 2000, 4500, 9000)


def part_b7(ctx_of):
    out = {"sizes": list(SIZES), "seeds": 10}
    for model in MODELS:
        ctx = ctx_of(model)
        G = ctx.G["probe_train"]
        images = np.unique(G)
        base = ctx.small_recall(ctx.O["fresh"], 0.0)
        entry = {}
        for n in SIZES:
            seeds = [0] if n >= len(G) else range(10)
            q_gain, p_gain, f1 = [], [], []
            for seed in seeds:
                if n >= len(G):
                    idx = np.arange(len(G))
                else:
                    chosen, count = [], 0
                    for g in images[np.random.default_rng(1000 + seed).permutation(len(images))]:
                        chosen.append(g)
                        count += int((G == g).sum())
                        if count >= n:
                            break
                    idx = np.flatnonzero(np.isin(G, chosen))
                ytr = ctx.Y["probe_train"][idx]
                if ytr.all() or not ytr.any():
                    continue
                probe = ctx.Logistic().fit(ctx.H["probe_train"][idx], ytr, ctx.l2)
                tau = ctx.dev_threshold(probe.decision(ctx.H["dev"]))
                Q = probe.decision(ctx.H["fresh"])
                q_gain.append(ctx.small_recall(Q, tau) - base)
                s = ctx.idx_small
                f1.append(100 * (within_category_auroc(Q[s], ctx.y[s], ctx.category[s])
                                 - within_category_auroc(ctx.O["fresh"][s], ctx.y[s], ctx.category[s])))
                f = object_prior_stacker(ctx.C["probe_train"][idx], ctx.O["probe_train"][idx], ytr, G[idx], ctx.Logistic)
                tp = ctx.dev_threshold(f(ctx.C["dev"], ctx.O["dev"]))
                p_gain.append(ctx.small_recall(f(ctx.C["fresh"], ctx.O["fresh"]), tp) - base)
            entry[str(n)] = {"Q_gain": [float(np.mean(q_gain)), float(np.min(q_gain)), float(np.max(q_gain))],
                             "prior_gain": [float(np.mean(p_gain)), float(np.min(p_gain)), float(np.max(p_gain))],
                             "F1": [float(np.mean(f1)), float(np.min(f1)), float(np.max(f1))], "runs": len(q_gain)}
            print(f"B7 {model} n={n}: Q {entry[str(n)]['Q_gain'][0]:+.1f}  O+prior {entry[str(n)]['prior_gain'][0]:+.1f}  "
                  f"F1 {entry[str(n)]['F1'][0]:+.2f}", flush=True)
        out[model] = entry
    return out


# ------------------------------------------------------------------------------------------------ B8
def rms_norm(H, head):
    H = np.asarray(H, dtype=np.float64)
    return (H / np.sqrt((H * H).mean(-1, keepdims=True) + head["eps"]) * head["norm_weight"]).astype(np.float32)


def head_finetune(Z, y, w_yes, w_no, lam):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Z = torch.as_tensor(Z, device=device, dtype=torch.float32)
    yt = torch.as_tensor(y, device=device, dtype=torch.float32)
    Y0 = torch.as_tensor(w_yes, device=device, dtype=torch.float32)
    N0 = torch.as_tensor(w_no, device=device, dtype=torch.float32)
    Wy, Wn = Y0.clone().requires_grad_(True), N0.clone().requires_grad_(True)
    b = torch.zeros((), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([Wy, Wn, b], lr=1.0, max_iter=300, tolerance_grad=1e-7, tolerance_change=1e-10,
                            history_size=20, line_search_fn="strong_wolfe")

    def margin(Zx):
        return torch.logsumexp(Zx @ Wy.T, 1) - torch.logsumexp(Zx @ Wn.T, 1) + b

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(margin(Z), yt)
                + lam * (((Wy - Y0) ** 2).sum() + ((Wn - N0) ** 2).sum()))
        loss.backward()
        return loss
    opt.step(closure)

    @torch.no_grad()
    def apply(Zx):
        return margin(torch.as_tensor(Zx, device=device, dtype=torch.float32)).cpu().numpy().astype(np.float64)
    apply.params = (Wy.detach().cpu().numpy(), Wn.detach().cpu().numpy(), float(b.detach()))
    return apply


def part_b8(ctx_of):
    from fcct.rb_metrics import auroc
    out, pfam = {}, {"B8": {}}
    for model in MODELS:
        ctx = ctx_of(model)
        head = dict(np.load(ROOT / "outputs/readback" / model / "head.npz"))
        first = sorted((ROOT / "outputs/readback" / model / "features/fresh").glob("hidden_*.npy"))[0]
        L = int(np.load(first, mmap_mode="r").shape[1] - 1)
        Z = {s: rms_norm(ctx.st[s].load_layer(L), head) for s in ctx.st}
        def lse(x):
            m = x.max(-1, keepdims=True)
            return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]
        lens = lse(Z["fresh"].astype(np.float64) @ head["w_yes"].T.astype(np.float64)) - lse(
            Z["fresh"].astype(np.float64) @ head["w_no"].T.astype(np.float64))
        lens_err = float(np.abs(lens - ctx.O["fresh"]).max())
        lens_corr = float(np.corrcoef(lens, ctx.O["fresh"])[0, 1])
        scores, dev_auc, chosen = {}, {}, {}
        # Per-category Platt.
        cats = sorted(set(ctx.C["probe_train"]))
        col = {c: i for i, c in enumerate(cats)}

        def platt_X(split):
            X = np.zeros((len(ctx.C[split]), 1 + 2 * len(cats)), dtype=np.float32)
            X[:, 0] = ctx.O[split]
            for i, c in enumerate(ctx.C[split]):
                j = col.get(c)
                if j is not None:
                    X[i, 1 + j] = 1.0
                    X[i, 1 + len(cats) + j] = ctx.O[split][i]
            return X
        best = None
        for l2 in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            m = ctx.Logistic().fit(platt_X("probe_train"), ctx.Y["probe_train"], l2)
            a = auroc(m.decision(platt_X("dev")), ctx.Y["dev"])
            if best is None or a > best[0]:
                best = (a, l2, m)
        dev_auc["platt"], chosen["platt"] = 100 * best[0], best[1]
        scores["platt"] = (best[2].decision(platt_X("dev")), best[2].decision(platt_X("fresh")))
        # Contextual calibration.
        cc_path = OUT / f"cc_{model}.json"
        if cc_path.exists():
            cc = json.loads(cc_path.read_text(encoding="utf-8"))["margins"]
            offset = {c: float(np.mean(v)) for c, v in cc.items()}
            sc = {s: ctx.O[s] - np.array([offset[c] for c in ctx.C[s]]) for s in ("dev", "fresh")}
            dev_auc["cc"], chosen["cc"] = 100 * auroc(sc["dev"], ctx.Y["dev"]), None
            scores["cc"] = (sc["dev"], sc["fresh"])
        # Answer-head fine-tuning.
        best = None
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2):
            f = head_finetune(Z["probe_train"], ctx.Y["probe_train"], head["w_yes"], head["w_no"], lam)
            a = auroc(f(Z["dev"]), ctx.Y["dev"])
            if best is None or a > best[0]:
                best = (a, lam, f)
        dev_auc["head_ft"], chosen["head_ft"] = 100 * best[0], best[1]
        scores["head_ft"] = (best[2](Z["dev"]), best[2](Z["fresh"]))
        # Final-layer linear probe.
        best = None
        for l2 in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            m = ctx.Logistic().fit(Z["probe_train"], ctx.Y["probe_train"], l2)
            a = auroc(m.decision(Z["dev"]), ctx.Y["dev"])
            if best is None or a > best[0]:
                best = (a, l2, m)
        dev_auc["final_probe"], chosen["final_probe"] = 100 * best[0], best[1]
        scores["final_probe"] = (best[2].decision(Z["dev"]), best[2].decision(Z["fresh"]))
        dev_auc["Q"] = 100 * auroc(ctx.Logistic().fit(ctx.H["probe_train"], ctx.Y["probe_train"], ctx.l2).decision(ctx.H["dev"]), ctx.Y["dev"])
        dev_auc["O"] = 100 * auroc(ctx.O["dev"], ctx.Y["dev"])

        y, s_idx, Q, O = ctx.y, ctx.idx_small, ctx.Q, ctx.O["fresh"]
        entry = {"final_layer": L, "lens_reproduces_margin": {"max_abs_diff": lens_err, "corr": lens_corr},
                 "dev_auroc": dev_auc, "chosen": chosen, "methods": {},
                 "Q": {"recall_small_dev": ctx.small_recall(Q, ctx.tau), "fpr_dev": 100 * float((Q[~y] > ctx.tau).mean()),
                       "recall_small_matched": ctx.small_recall(Q, ctx.thr(Q, ~y, ctx.fresh_fpr))},
                 "O": {"recall_small": ctx.small_recall(O, 0.0), "fpr": 100 * ctx.fresh_fpr}}
        for name, (sdev, sfr) in scores.items():
            t = ctx.dev_threshold(sdev)
            tm = ctx.thr(sfr, ~y, ctx.fresh_fpr)
            entry["methods"][name] = {
                "recall_small_dev": ctx.small_recall(sfr, t), "fpr_dev": 100 * float((sfr[~y] > t).mean()),
                "recall_small_matched": ctx.small_recall(sfr, tm),
                "minus_O_dev": boot(recall_gap(sfr, t, O, 0.0, ctx.small_pos), ctx.groups),
                "Q_minus_dev": boot(recall_gap(Q, ctx.tau, sfr, t, ctx.small_pos), ctx.groups),
                "Q_minus_matched": boot(recall_gap(Q, ctx.thr(Q, ~y, ctx.fresh_fpr), sfr, tm, ctx.small_pos), ctx.groups),
                "within_small_minus_O": boot(lambda i, A=sfr[s_idx]: within_gap(A, O[s_idx], y[s_idx], ctx.category[s_idx])(i),
                                             ctx.groups[s_idx]),
                "Q_minus_within_small": boot(lambda i, A=sfr[s_idx]: within_gap(Q[s_idx], A, y[s_idx], ctx.category[s_idx])(i),
                                             ctx.groups[s_idx])}
        answer_side = [k for k in ("platt", "cc", "head_ft") if k in scores]
        best_name = max(answer_side, key=lambda k: dev_auc[k])
        entry["best_answer_side"] = best_name
        entry["B8"] = bool(entry["methods"][best_name]["Q_minus_dev"]["lo"] > 0) if "cc" in scores else None
        entry["complete"] = "cc" in scores
        if "cc" in scores:
            pfam["B8"][model] = entry["methods"][best_name]["Q_minus_dev"]["p"]
        out[model] = entry
        print(f"B8 {model}: lens err {lens_err:.3f} corr {lens_corr:.4f}; best answer-side {best_name}; " +
              "; ".join(f"{k} rec {v['recall_small_dev']:.1f} (Q-{k} {v['Q_minus_dev']['estimate']:+.1f} "
                        f"[{v['Q_minus_dev']['lo']:+.1f}, {v['Q_minus_dev']['hi']:+.1f}])" for k, v in entry["methods"].items()),
              flush=True)
    out["holm"] = {k: holm(v) for k, v in pfam.items() if v}
    return out


# ------------------------------------------------------------------------------------------------ R4s
def part_r4s(_ctx_of):
    import om_analyze as A
    from fcct.om_analysis import threshold_at_fpr
    from fcct.om_views import EARLIER
    from fcct.rb_data import question_object
    rows = A.load_rows()
    test = rows["test"]
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    ids = [r["sample_id"] for r in test]
    keep = np.array([i in repope for i in ids])
    y = np.array([repope.get(i) == "yes" for i in ids])
    from fcct.om_analysis import unique_first
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    allset = unique_first(keys) & keep
    positives, negatives = allset & y, allset & ~y
    out = {}
    for model in MODELS:
        earlier = EARLIER[model]
        geometry = json.loads((ROOT / f"outputs/omission/geometry/{model}_{earlier}.json").read_text(encoding="utf-8"))["objects"]
        sel = np.array([p and (i in geometry) for p, i in zip(positives, ids)])
        visible = np.array([geometry[i]["visible"] if s else 0 for s, i in zip(sel, ids)])
        O = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")["output"]
        d = A.decision_margin(model, earlier, A.margins(model, earlier, "test", test))
        true_miss = sel & (d <= 0)
        fpr = float((O[negatives] > 0).mean())
        probes = {"matched": f"{earlier}/probes/E_matched.npz", "full": f"{earlier}/probes/E_full.npz",
                  "4x_data": f"{earlier}/probes_x/E_matched.npz", "4x_data_full": f"{earlier}/probes_x/E_full.npz",
                  "mlp": f"{earlier}/probes_mlp/E_mlp.npz"}
        entry = {"n_true_misses": int(true_miss.sum()), "out_of_view": int((true_miss & (visible < 0.1)).sum()),
                 "answer_fpr": 100 * fpr, "settings": {}}
        for pname, rel in probes.items():
            path = ROOT / "outputs/omission" / model / rel
            if not path.exists():
                continue
            npz = np.load(path)
            if "test_ids" in npz.files and list(npz["test_ids"]) != ids:
                raise ValueError(f"{path} not aligned")
            E = npz["test"] if "test" in npz.files else npz["scores"]
            for scale in (0.5, 1.0, 2.0):
                tE = threshold_at_fpr(E, negatives, min(1.0, scale * fpr))
                inview = true_miss & (visible >= 0.1)
                ne = int((inview & (E <= tE)).sum())
                entry["settings"][f"{pname}@{scale}"] = {
                    "not_encoded": ne, "lost_downstream": int(inview.sum()) - ne,
                    "front_share": 100 * (entry["out_of_view"] + ne) / max(1, entry["n_true_misses"])}
        shares = [v["front_share"] for v in entry["settings"].values()]
        entry["front_share_range"] = [float(min(shares)), float(max(shares))]
        out[model] = entry
        print(f"R4s {model}: primary {entry['settings'].get('matched@1.0')}; front share range "
              f"{entry['front_share_range'][0]:.1f}-{entry['front_share_range'][1]:.1f}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["b6", "b7", "b8", "r4s"], choices=["b6", "b7", "b8", "r4s"])
    args = parser.parse_args()
    from fcct.io import write_json
    cache = {}

    def ctx_of(model):
        if model not in cache:
            cache.clear()
            cache[model] = Context(model)
        return cache[model]
    OUT.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        result = {"b6": part_b6, "b7": part_b7, "b8": part_b8, "r4s": part_r4s}[part](ctx_of)
        result["spec"] = "docs/superpowers/specs/2026-12-28-review-response.md"
        write_json(OUT / f"{part}.json", result)
        print(f"wrote {OUT / (part + '.json')}", flush=True)
    print("OM_REVIEW_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
