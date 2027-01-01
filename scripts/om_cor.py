"""Certified Omission Recovery: evaluation (docs/superpowers/specs/2026-12-10-certified-omission-recovery.md).

    .venv/Scripts/python.exe -u scripts/om_cor.py --domain coco [--models qwen ...]
    .venv/Scripts/python.exe -u scripts/om_cor.py --domain amber

Roles. COCO: design = POPE images, calibration = fresh, test = fresh2. AMBER: data/fcct/amber_split.json.
Methods: caption; certified filter (prune only, A); certified ask (A); COR base (A, Q); COR with look-again at
budgets beta in {0.25, 0.5, 1}; completeness prompt (no edit). For every method, the threshold path is the
recall-optimal frontier on design data, lambda is calibrated by conformal risk control on calibration data, and the
edited test captions are scored exactly (CHAIR protocol for COCO, AMBER's own scorer for AMBER).
Writes outputs/omission/cor_<domain>.json and cor_<domain>_examples.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

MODELS = ("llava", "qwen", "qwen7b", "internvl")
BOUND = 20.0
N_BOOT = 2000
N_SPLITS = 500
BETAS = (0.25, 0.5, 1.0)
PRIMARY = "cor_b0.5"
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
SPEC = "docs/superpowers/specs/2026-12-10-certified-omission-recovery.md"
AMBER_UNROUNDTRIP = {"can", "chopsticks", "hot", "net", "sled", "slippers", "sunglasses", "urinal"}


def article(w: str) -> str:
    return "an" if w[0] in "aeiou" else "a"


def template(w: str) -> str:
    return f"There is also {article(w)} {w} in the image."


# ---------------------------------------------------------------------------------------------- domains

class Coco:
    name = "coco"
    roles = {"design": "pope", "calibration": "fresh", "test": "fresh2"}

    def __init__(self):
        from fcct.om_chair import CHAIR
        from om_cor_inventory import vocabulary
        src = ROOT / "data/fcct/sources"
        self.instances = json.loads((src / "instances_val2014.json").read_text(encoding="utf-8"))
        self.references = json.loads((src / "annotations/captions_val2014.json").read_text(encoding="utf-8"))
        self.chair = CHAIR(src / "chair_dl/synonyms.txt")
        self.names = vocabulary("coco")
        self.nodes = [self.chair.inverse_synonym_dict[n] for n in self.names]
        self.node_index = {n: k for k, n in enumerate(self.nodes)}
        index = {c["id"]: k for k, c in enumerate(sorted(self.instances["categories"], key=lambda c: c["id"]))}
        self.seg = {}
        for a in self.instances["annotations"]:
            if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
                self.seg.setdefault(a["image_id"], set()).add(index[a["category_id"]])
        self.eligible = np.ones(len(self.names), bool)
        self.gt = {}

    def prepare(self, ids):
        self.gt.update(self.chair.ground_truth(self.instances, self.references, list(ids)))

    def mentions(self, text: str) -> set:
        return {self.node_index[n] for n in self.chair.caption_to_words(text)[1]}

    def evaluate(self, text: str, i) -> dict:
        nodes = self.chair.caption_to_words(text)[1]
        men = set(nodes)
        seg = self.seg.get(i, set())
        return {"H": sum(n not in self.gt[i] for n in nodes), "hits": sum(self.nodes[c] in men for c in seg),
                "n_gt": len(seg), "mentions": len(nodes)}

    def label(self, i, j) -> bool:
        return self.nodes[j] in self.gt[i]

    def gain(self, i, j, covered: set) -> int:
        return int(j in self.seg.get(i, set()) and j not in covered)

    def covered(self, text: str, i) -> set:
        return self.mentions(text) & self.seg.get(i, set())


class Amber:
    name = "amber"

    def __init__(self):
        import amber_metric as am
        from om_cor_inventory import vocabulary
        self.am = am
        self.names = vocabulary("amber")
        self.split = json.loads((ROOT / "data/fcct/amber_split.json").read_text(encoding="utf-8"))
        self.roles = {"design": "amber", "calibration": "amber", "test": "amber"}
        self.eligible = np.array([w not in am._global_safe and w not in AMBER_UNROUNDTRIP for w in self.names])
        self.index = {w: k for k, w in enumerate(self.names)}
        self._template = {}

    def prepare(self, ids):
        pass

    def mentions(self, text: str) -> set:
        return {self.index[w] for w in self.am.mentioned(text)}

    def evaluate(self, text: str, i) -> dict:
        s = self.am.score(text, self.am.ground_truth(i))
        return {"H": s["hall"], "hits": s["cover"], "n_gt": s["truth"], "mentions": s["nouns"], "cog": s["cog"],
                "cog_n": s["cog_n"]}

    def _tpl(self, i, j):
        key = (i, j)
        if key not in self._template:
            self._template[key] = self.am.score(template(self.names[j]), self.am.ground_truth(i))
        return self._template[key]

    def label(self, i, j) -> bool:
        return self._tpl(i, j)["hall"] == 0

    def gain(self, i, j, covered: set) -> int:
        return int(bool(self._tpl(i, j)["covered"] - covered))

    def covered(self, text: str, i) -> set:
        return set(self.am.score(text, self.am.ground_truth(i))["covered"])


# ---------------------------------------------------------------------------------------------- data

def load_inventory(model, images, rich=False):
    folder = "inventory_rich" if rich else "inventory"
    shards = sorted((ROOT / "outputs/omission" / model / folder / images).glob("shard_*.npz"))
    if not shards:
        return None
    parts = [np.load(p) for p in shards]
    key = "A" if "A" in parts[0] else "margin"
    return {int(i): (a, q) for p in parts for i, a, q in zip(p["image_id"].tolist(), p[key], p["Q"])}


def role_ids(domain, role, model):
    from om_cor_route import load_captions
    images = domain.roles[role]
    caps = load_captions(model, images)
    if domain.name == "amber":
        ids = [i for i in domain.split[role] if i in caps]
    else:
        ids = sorted(caps)
    return ids, caps


class Role:
    """Everything one role needs for one model: captions, scores, sentences, routes."""

    def __init__(self, domain, model, role):
        from om_cor_route import load_captions
        self.domain, self.role = domain, role
        images = domain.roles[role]
        ids, caps = role_ids(domain, role, model)
        base = load_inventory(model, images)
        rich = load_inventory(model, images, rich=True)
        route_path = ROOT / "outputs/omission" / model / "inventory_rich" / images / "route.json"
        routes = {int(k): set(v) for k, v in json.loads(route_path.read_text(encoding="utf-8")).items()} if route_path.exists() else {}
        if base is None or any(i not in base for i in ids):
            raise FileNotFoundError(f"{model}/{images}: base inventory incomplete")
        self.has_rich = rich is not None and all(i in rich for i in ids)
        self.ids = ids
        domain.prepare(ids)
        V = len(domain.names)
        self.A = np.stack([base[i][0] for i in ids])
        self.Q = np.stack([base[i][1] for i in ids])
        self.Ar = np.stack([rich[i][0] for i in ids]) if self.has_rich else np.full_like(self.A, np.nan)
        self.Qr = np.stack([rich[i][1] for i in ids]) if self.has_rich else np.full_like(self.A, np.nan)
        self.routed = np.zeros((len(ids), V), bool)
        for r, i in enumerate(ids):
            self.routed[r, list(routes.get(i, ()))] = True
        self.captions = [caps[i] for i in ids]
        try:
            every = load_captions(model, images, "every")
            self.every = [every.get(i) for i in ids]
        except FileNotFoundError:
            self.every = None
        self.sentences = [[t.strip() for t in SENTENCE.split(c) if t.strip()] for c in self.captions]
        self.sentence_mentions = [[domain.mentions(t) for t in ss] for ss in self.sentences]
        self.sentence_H = [[domain.evaluate(t, i)["H"] for t in ss] for ss, i in zip(self.sentences, ids)]
        self.base_eval = [domain.evaluate(c, i) for c, i in zip(self.captions, ids)]
        self.labels = np.array([[domain.label(i, j) for j in range(V)] for i in ids])
        # routing value g (spec step 5) from the base answer margins of routed, unmentioned categories
        mentioned = np.zeros_like(self.routed)
        for r, ms in enumerate(self.sentence_mentions):
            for m in ms:
                mentioned[r, list(m)] = True
        self.mentioned = mentioned
        s = 1 / (1 + np.exp(-self.A))
        self.g = np.where(self.routed & ~mentioned, s * (1 - s), 0).sum(1)


# ---------------------------------------------------------------------------------------------- fusion

def fit_logistic(X, y, l2=1e-3, iters=100):
    mean, std = X.mean(0), X.std(0) + 1e-8
    Z = np.c_[(X - mean) / std, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        grad = Z.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0]
        H = (Z * (p * (1 - p))[:, None]).T @ Z / len(y) + l2 * np.diag(np.r_[np.ones(len(w) - 1), 0])
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return {"mean": mean.tolist(), "std": std.tolist(), "w": w.tolist()}


def apply_logistic(m, X):
    Z = np.c_[(X - np.array(m["mean"])) / np.array(m["std"]), np.ones(len(X))]
    return 1 / (1 + np.exp(-Z @ np.array(m["w"])))


def fit_fusions(d: Role):
    y = d.labels.ravel().astype(float)
    fus = {"A": fit_logistic(d.A.reshape(-1, 1), y), "AQ": fit_logistic(np.c_[d.A.ravel(), d.Q.ravel()], y)}
    if d.has_rich:
        m = d.routed.ravel() & ~np.isnan(d.Ar.ravel())
        X = np.c_[d.A.ravel()[m], d.Q.ravel()[m], d.Ar.ravel()[m], d.Qr.ravel()[m]]
        fus["AQR"] = fit_logistic(X, y[m])
    return fus


def posteriors(d: Role, fus, method: str, g_threshold: float | None):
    shape = d.A.shape
    if method in ("filter", "ask"):
        return apply_logistic(fus["A"], d.A.reshape(-1, 1)).reshape(shape)
    P = apply_logistic(fus["AQ"], np.c_[d.A.ravel(), d.Q.ravel()]).reshape(shape)
    if method == "cor_base":
        return P
    escalated = d.g >= g_threshold
    use = d.routed & escalated[:, None] & ~np.isnan(d.Ar)
    if use.any():
        P[use] = apply_logistic(fus["AQR"], np.c_[d.A[use], d.Q[use], d.Ar[use], d.Qr[use]])
    return P


# ---------------------------------------------------------------------------------------------- editing

def edit(d: Role, r: int, P_row, tau_prune: float, tau_add: float, eligible):
    kept = [t for t, ms in zip(d.sentences[r], d.sentence_mentions[r]) if not ms or min(P_row[j] for j in ms) >= tau_prune]
    text = " ".join(kept)
    have = d.domain.mentions(text)
    add = [j for j in np.argsort(-P_row, kind="stable") if P_row[j] > tau_add and eligible[j] and j not in have]
    return (text + " " + " ".join(template(d.domain.names[j]) for j in add)).strip(), add


def frontier(d: Role, P, eligible, prune_only=False, n_budgets=80):
    """Recall-optimal (tau_prune, tau_add) for each hallucination budget on design data (sentence-level bookkeeping),
    ordered loose -> strict and made monotone."""
    dom = d.domain
    mentioned_p = np.concatenate([[P[r, j] for ms in d.sentence_mentions[r] for j in ms] for r in range(len(d.ids))] + [[0.0]])
    grid = [-1.0] + sorted(set(np.quantile(mentioned_p, np.linspace(0.005, 0.6, 40)).tolist())) + [1.01]
    n_gt = sum(e["n_gt"] for e in d.base_eval)
    base_H = np.mean([e["H"] for e in d.base_eval])
    budgets = np.linspace(0, 1.5 * base_H + 1e-9, n_budgets)
    best = [(-1.0, None, None) for _ in budgets]  # (recall, tau_prune, tau_add)
    for tp in grid:
        H_kept = 0.0
        hits = 0
        cand_p, cand_h, cand_g = [], [], []
        for r, i in enumerate(d.ids):
            keep = [k for k, ms in enumerate(d.sentence_mentions[r]) if not ms or min(P[r, j] for j in ms) >= tp]
            H_kept += sum(d.sentence_H[r][k] for k in keep)
            men = set().union(*[d.sentence_mentions[r][k] for k in keep]) if keep else set()
            text = " ".join(d.sentences[r][k] for k in keep)
            cov = dom.covered(text, i) if dom.name == "amber" else men & dom.seg.get(i, set())
            hits += len(cov)
            if prune_only:
                continue
            for j in np.flatnonzero(eligible):
                if j not in men:
                    cand_p.append(P[r, j]); cand_h.append(not d.labels[r, j]); cand_g.append(dom.gain(i, j, cov))
        n = len(d.ids)
        if prune_only:
            curve_H, curve_R, curve_t = np.array([H_kept / n]), np.array([100 * hits / n_gt]), np.array([1.01])
        else:
            cand_p = np.array(cand_p)
            order = np.argsort(-cand_p, kind="stable")
            ps = cand_p[order]
            curve_H = (H_kept + np.r_[0, np.cumsum(np.array(cand_h)[order])]) / n
            curve_R = 100 * (hits + np.r_[0, np.cumsum(np.array(cand_g)[order])]) / n_gt
            curve_t = np.r_[1.01, (ps[:-1] + ps[1:]) / 2 if len(ps) > 1 else [], ps[-1] - 1e-6 if len(ps) else 0][:len(curve_H)]
            valid = np.r_[True, ps[:-1] != ps[1:], True] if len(ps) > 1 else np.ones(len(curve_H), bool)
            curve_H, curve_R, curve_t = curve_H[valid], curve_R[valid], curve_t[valid]
            coherent = curve_t >= tp  # spec step 7: tau_prune <= tau_add
            curve_H, curve_R, curve_t = curve_H[coherent], curve_R[coherent], curve_t[coherent]
        for b, budget in enumerate(budgets):
            ok = curve_H <= budget + 1e-12
            if ok.any():
                k = int(np.flatnonzero(ok)[np.argmax(curve_R[ok])])
                if curve_R[k] > best[b][0] + 1e-12:
                    best[b] = (float(curve_R[k]), float(tp), float(curve_t[k]))
    path = [(tp, ta) for (_, tp, ta) in best[::-1] if tp is not None]  # loose -> strict
    path.append((1.01, 1.01))
    tp_run = np.maximum.accumulate([p[0] for p in path])
    ta_run = np.maximum.accumulate([p[1] for p in path])
    out = []
    for tp, ta in zip(tp_run, ta_run):
        if not out or (tp, ta) != out[-1]:
            out.append((float(tp), float(ta)))
    return out


def losses(d: Role, P, path, eligible):
    """Exact per-image H, hits and mentions of the edited caption at every lambda: arrays [n, len(path)]."""
    n, m = len(d.ids), len(path)
    H = np.zeros((n, m)); hits = np.zeros((n, m)); men = np.zeros((n, m))
    for r, i in enumerate(d.ids):
        cache = {}
        for k, (tp, ta) in enumerate(path):
            text, _ = edit(d, r, P[r], tp, ta, eligible)
            if text not in cache:
                cache[text] = d.domain.evaluate(text, i)
            e = cache[text]
            H[r, k], hits[r, k], men[r, k] = e["H"], e["hits"], e["mentions"]
    return H, hits, men


def crc(L, bound=BOUND):
    """Conformal risk control: least strict lambda index whose bound holds there and at every stricter lambda."""
    n = len(L)
    ok = (n * np.clip(L, -bound, bound).mean(0) + bound) / (n + 1) <= 0
    for k in range(L.shape[1]):
        if ok[k:].all():
            return k
    return L.shape[1] - 1


# ---------------------------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["coco", "amber"])
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--dev", action="store_true", help="code check: COCO test role = fresh; writes cor_<domain>_dev.json")
    args = parser.parse_args()
    from fcct.io import write_json
    from fcct.rb_metrics import cluster_bootstrap

    domain = Coco() if args.domain == "coco" else Amber()
    if args.dev and args.domain == "coco":
        domain.roles = dict(domain.roles, test="fresh")
    result = {"spec": SPEC, "domain": args.domain, "bound": BOUND, "n_boot": N_BOOT, "models": {}}
    examples = {}
    tag = args.domain + ("_dev" if args.dev else "")
    out_path = ROOT / "outputs/omission" / f"cor_{tag}.json"
    if out_path.exists():
        result["models"] = json.loads(out_path.read_text(encoding="utf-8")).get("models", {})
    for model in args.models:
        try:
            D, C, T = (Role(domain, model, r) for r in ("design", "calibration", "test"))
        except FileNotFoundError as e:
            print(f"{model}: {e}; skipped", flush=True)
            continue
        rich_ok = D.has_rich and C.has_rich and T.has_rich
        print(f"[{model}] design {len(D.ids)}, calibration {len(C.ids)}, test {len(T.ids)}, rich {rich_ok}", flush=True)
        fus = fit_fusions(D)
        methods = ["filter", "ask", "cor_base"] + ([f"cor_b{b}" for b in BETAS] if rich_ok else [])
        entry = {"fusion": fus, "methods": {}}
        base_T = {k: np.array([e[k] for e in T.base_eval]) for k in ("H", "hits", "n_gt", "mentions")}
        base_C_H = np.array([e["H"] for e in C.base_eval])
        rows_T = np.arange(len(T.ids))
        n_gt = base_T["n_gt"]

        def summary(H, hits, men, idx=None):
            idx = rows_T if idx is None else idx
            return {"recall": 100 * hits[idx].sum() / max(1, n_gt[idx].sum()), "H_per_caption": float(H[idx].mean()),
                    "CHAIR_i": 100 * H[idx].sum() / max(1, men[idx].sum()), "CHAIR_s": 100 * float((H[idx] > 0).mean())}
        entry["caption"] = summary(base_T["H"], base_T["hits"], base_T["mentions"])
        store = {}
        for method in methods:
            beta = float(method[5:]) if re.fullmatch(r"cor_b[0-9.]+", method) else None
            g_thr = float(np.quantile(D.g, 1 - beta)) if beta is not None else None
            if beta == 1.0:
                g_thr = -1.0  # g >= 0: every image escalates
            elig = domain.eligible
            PD, PC, PT = (posteriors(x, fus, method, g_thr) for x in (D, C, T))
            path = frontier(D, PD, elig, prune_only=(method == "filter"))
            if method == "filter":
                path = [(tp, 1.01) for tp in sorted({p[0] for p in path} | {-1.0, 1.01})]
            HC, _, _ = losses(C, PC, path, elig)
            HT, hitsT, menT = losses(T, PT, path, elig)
            m_entry = {"path": path, "g_threshold": g_thr,
                       "escalated_share_test": float((T.g >= g_thr).mean()) if g_thr is not None else 0.0}
            for op, c in (("equal", 1.0), ("half", 0.5)):
                k = crc(HC - c * base_C_H[:, None])
                H, hits, men = HT[:, k], hitsT[:, k], menT[:, k]
                s = summary(H, hits, men)
                s["lambda_index"], s["thresholds"] = k, path[k]
                s["realised_loss_test"] = float(np.mean(H - c * base_T["H"]))
                s["delta"] = {
                    "recall": cluster_bootstrap(lambda idx: summary(H, hits, men, idx)["recall"]
                                                - summary(base_T["H"], base_T["hits"], base_T["mentions"], idx)["recall"],
                                                rows_T, n=N_BOOT, seed=17),
                    "H_per_caption": cluster_bootstrap(lambda idx: float(H[idx].mean() - base_T["H"][idx].mean()),
                                                       rows_T, n=N_BOOT, seed=17)}
                # certificate validity (G): random half re-splits of calibration + test
                if args.domain == "coco" and method == PRIMARY:
                    L_all = np.r_[HC - c * base_C_H[:, None], HT - c * base_T["H"][:, None]]
                    rng = np.random.default_rng(17)
                    realised = []
                    for _ in range(N_SPLITS):
                        perm = rng.permutation(len(L_all))
                        a, b = perm[:len(perm) // 2], perm[len(perm) // 2:]
                        realised.append(float(np.clip(L_all[b, crc(L_all[a])], -BOUND, BOUND).mean()))
                    s["validity"] = {"mean_realised_loss": float(np.mean(realised)),
                                     "share_splits_loss_le_0": float(np.mean(np.array(realised) <= 0))}
                m_entry[op] = s
                store[(method, op)] = (H, hits, men, k)
            entry["methods"][method] = m_entry
            print(f"[{model}] {method:9} equal: recall {m_entry['equal']['recall']:.1f} "
                  f"({m_entry['equal']['delta']['recall']['estimate']:+.1f}) H/cap {m_entry['equal']['H_per_caption']:.2f} | "
                  f"half: recall {m_entry['half']['recall']:.1f} ({m_entry['half']['delta']['recall']['estimate']:+.1f}) "
                  f"H/cap {m_entry['half']['H_per_caption']:.2f}  (caption recall {entry['caption']['recall']:.1f}, "
                  f"H/cap {entry['caption']['H_per_caption']:.2f})", flush=True)
            if method == (PRIMARY if rich_ok else "cor_base"):
                tp, ta = path[m_entry["equal"]["lambda_index"]]
                examples[model] = [{"image_id": T.ids[r], "caption": T.captions[r],
                                    "edited": edit(T, r, PT[r], tp, ta, elig)[0]} for r in range(0, len(T.ids), max(1, len(T.ids) // 10))]
                # P5: which evidence admitted each recovered (added, present) object
                PA = posteriors(T, fus, "ask", None)
                PB = posteriors(T, fus, "cor_base", None)
                route = {"ask": 0, "probe": 0, "look_again": 0}
                for r in range(len(T.ids)):
                    _, added = edit(T, r, PT[r], tp, ta, elig)
                    for j in added:
                        if not T.labels[r, j]:
                            continue
                        route["ask" if PA[r, j] > ta else "probe" if PB[r, j] > ta else "look_again"] += 1
                entry["P5_route_of_recovered"] = route
        # comparisons
        def paired(m1, m2, op):
            H1, h1, n1, _ = store[(m1, op)]
            H2, h2, n2, _ = store[(m2, op)]
            return cluster_bootstrap(lambda idx: summary(H1, h1, n1, idx)["recall"] - summary(H2, h2, n2, idx)["recall"],
                                     rows_T, n=N_BOOT, seed=17)
        main_m = PRIMARY if rich_ok else "cor_base"
        eq, hf = entry["methods"][main_m]["equal"], entry["methods"][main_m]["half"]
        entry["tests"] = {
            "main_method": main_m,
            "P1": bool(eq["delta"]["recall"]["estimate"] >= 5.0 and eq["delta"]["recall"]["lo"] > 0),
            "P2": bool(hf["delta"]["recall"]["lo"] > 0 and hf["delta"]["H_per_caption"]["hi"] < 0),
            "P3_delta": paired(main_m, "filter", "equal"),
        }
        entry["tests"]["P3"] = bool(entry["tests"]["P3_delta"]["lo"] > 0)
        if rich_ok:
            entry["tests"]["P4_delta"] = paired(PRIMARY, "cor_base", "equal")
            entry["tests"]["P4"] = bool(entry["tests"]["P4_delta"]["lo"] > 0)
        if T.every is not None and all(e is not None for e in T.every):
            ev = [domain.evaluate(t, i) for t, i in zip(T.every, T.ids)]
            He, he, me = (np.array([e[k] for e in ev]) for k in ("H", "hits", "mentions"))
            entry["completeness_prompt"] = summary(He, he, me)
            entry["completeness_prompt"]["delta_recall"] = cluster_bootstrap(
                lambda idx: summary(He, he, me, idx)["recall"] - summary(base_T["H"], base_T["hits"], base_T["mentions"], idx)["recall"],
                rows_T, n=N_BOOT, seed=17)
            entry["completeness_prompt"]["delta_H"] = cluster_bootstrap(
                lambda idx: float(He[idx].mean() - base_T["H"][idx].mean()), rows_T, n=N_BOOT, seed=17)
        result["models"][model] = entry
        print(f"[{model}] tests: " + json.dumps({k: v for k, v in entry["tests"].items() if not k.endswith("delta")}), flush=True)
        write_json(out_path, result)
    tested = [m for m in result["models"] if "tests" in result["models"][m]]
    result["summary"] = {k: [m for m in tested if result["models"][m]["tests"].get(k)] for k in ("P1", "P2", "P3", "P4")}
    write_json(out_path, result)
    if examples:
        prior = ROOT / "outputs/omission" / f"cor_{tag}_examples.json"
        old = json.loads(prior.read_text(encoding="utf-8")) if prior.exists() else {}
        old.update(examples)
        write_json(prior, old)
    print(json.dumps(result["summary"]), flush=True)
    print("OM_COR_DONE", flush=True)


if __name__ == "__main__":
    main()
