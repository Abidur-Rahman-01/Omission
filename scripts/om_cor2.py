"""COR-2: certified object-set selection (Amendment 2 of docs/superpowers/specs/2026-12-10-certified-omission-recovery.md).

    .venv/Scripts/python.exe -u scripts/om_cor2.py --domain coco [--models qwen ...] [--dev]

A caption's object list is a selection from the vocabulary: CHAIR_i is its false-discovery proportion, object
recall its power. With calibrated posteriors p_j, maximising expected true objects subject to an expected
hallucination budget is a fractional knapsack whose solution is one threshold on p over the pooled candidates,
mentioned or not (the caption having said an object is one feature of p, not a separate rule). Hence:
  1. one fused posterior for every (image, category): features A, Q, mentioned, and their interactions; the
     look-again features (rich A, Q) replace nothing and are added where the image is escalated (budget beta);
  2. the selected set S(tau) = {j : p_j >= tau}, nested in tau, so the loss is monotone and conformal risk
     control applies exactly;
  3. object-level realisation: keep a caption sentence only if every object it mentions is in S; append
     "There is also a/an {j} in the image." for every j in S that the kept text does not mention (objects of a
     dropped sentence that are still selected come back), in decreasing p.
tau is calibrated by CRC on the calibration role (losses equal / half as in v1). Same roles, scorer and
bootstrap as om_cor.py, whose v1 methods are recomputed here for paired comparisons.
--dev: development check that touches no test role: COCO calibration = first half of fresh, test = second half.
Writes outputs/omission/cor2_<domain>[_dev].json and the per-image decisions cor2_<domain>_decisions.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import om_cor as v1

MODELS = v1.MODELS
BETAS = (0.25, 0.5, 1.0)
PRIMARY = "cor2_b0.5"
N_TAU = 400


# ---------------------------------------------------------------------------------------------- small objects

def small_pairs(domain, ids):
    """COCO: (image, category) pairs in the bottom 20% of summed box area / image area among present pairs
    (the definition of om_complete.py, per test set). AMBER: none (no boxes)."""
    if domain.name != "coco":
        return {}
    if not hasattr(domain, "_area"):
        size = {im["id"]: im["width"] * im["height"] for im in domain.instances["images"]}
        index = {c["id"]: k for k, c in enumerate(sorted(domain.instances["categories"], key=lambda c: c["id"]))}
        area = defaultdict(float)
        for a in domain.instances["annotations"]:
            if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
                area[(a["image_id"], index[a["category_id"]])] += a["bbox"][2] * a["bbox"][3] / size[a["image_id"]]
        domain._area = area
    pairs = [(i, c) for i in ids for c in domain.seg.get(i, set())]
    edge = float(np.quantile([domain._area[p] for p in pairs], 0.2))
    out = defaultdict(set)
    for i, c in pairs:
        if domain._area[(i, c)] < edge:
            out[i].add(c)
    return out


# ---------------------------------------------------------------------------------------------- posterior

CONTEXT = True  # category prior + mention count/position features (Amendment 2)


def first_position(d):
    """Relative character position (0-1) of each category's first mention in the caption; 1 if unmentioned."""
    if not hasattr(d, "pos"):
        d.pos = np.ones(d.A.shape)
        for r, ss in enumerate(d.sentences):
            total = max(1, sum(len(t) + 1 for t in ss))
            offset = 0
            for t, ms in zip(ss, d.sentence_mentions[r]):
                for j in ms:
                    d.pos[r, j] = min(d.pos[r, j], offset / total)
                offset += len(t) + 1
    return d.pos


def base_features(d, use_q: bool, evidence: str = "model"):
    """evidence: "model" (A, Q; COR-2), "det" (detector logit D in place of A and Q; Amendment 5), "both"."""
    m = d.mentioned.astype(float)
    if evidence == "det":
        cols = [d.D, m, d.D * m]
    else:
        cols = [d.A, m, d.A * m]
        if use_q:
            cols += [d.Q, d.Q * m]
        if evidence == "both":
            cols += [d.D, d.D * m]
    if CONTEXT in (True, "prior"):
        prior = np.broadcast_to(d.category_prior, d.A.shape)
        cols += [prior, prior * m]
    if CONTEXT in (True, "mention"):
        cols += [np.log(multiplicity(d)) * m, first_position(d) * m]
    return np.stack(cols, -1)


def set_category_prior(design, roles, eligible):
    """Smoothed logit of the design-set rate of 'present' per category (shared by every role)."""
    y = design.labels.astype(float)
    rate = (y.sum(0) + 1) / (len(y) + 2)
    prior = np.log(rate / (1 - rate))
    for r in roles:
        r.category_prior = prior


def rich_features(d, use_q: bool, evidence: str = "model"):
    X = base_features(d, use_q, evidence)
    m = d.mentioned.astype(float)
    return np.concatenate([X, np.stack([d.Ar, d.Qr, d.Ar * m], -1)], -1)


def gain_labels(d):
    """Credit label: the object, once mentioned, earns recall (COCO: in the segmentation; AMBER: covers a truth
    object). Differs from d.labels (not hallucinated) mainly for objects only the reference captions name."""
    if not hasattr(d, "gain"):
        d.gain = np.array([[d.domain.gain(i, j, set()) > 0 for j in range(len(d.domain.names))] for i in d.ids])
    return d.gain


def mention_counts(domain, text: str) -> dict:
    """category index -> number of mentions, as the scorer counts them."""
    from collections import Counter
    if domain.name == "coco":
        return Counter(domain.node_index[n] for n in domain.chair.caption_to_words(text)[1])
    am = domain.am
    nouns = [n for n in am._nouns(text) if n in am._hallucination_set]
    return {domain.index[w]: k for w, rel in am._association.items()
            if (k := sum(n == w or n in rel for n in nouns))}


def multiplicity(d):
    """Mentions of each category in the caption (CHAIR and AMBER count every mention); 1 if unmentioned."""
    if not hasattr(d, "mult"):
        d.mult = np.ones(d.A.shape)
        for r, c in enumerate(d.captions):
            counts = mention_counts(d.domain, c)
            for j, k in counts.items():
                d.mult[r, j] = max(1, k)
    return d.mult


def fit(d, eligible):
    mask = np.broadcast_to(eligible, d.A.shape)
    out = {}
    for head, y in (("ok", d.labels), ("credit", gain_labels(d))):
        for name, use_q in (("ask2", False), ("cor2", True)):
            X = base_features(d, use_q)
            out[f"{name}/{head}"] = v1.fit_logistic(X[mask], y[mask].astype(float))
        if d.has_rich:
            R = rich_features(d, True)
            mr = mask & d.routed & ~np.isnan(d.Ar)
            out[f"rich/{head}"] = v1.fit_logistic(R[mr], y[mr].astype(float))
        if getattr(d, "D", None) is not None:
            out[f"det/{head}"] = v1.fit_logistic(base_features(d, False, "det")[mask], y[mask].astype(float))
            out[f"cor2det/{head}"] = v1.fit_logistic(base_features(d, True, "both")[mask], y[mask].astype(float))
            if d.has_rich:
                R = rich_features(d, True, "both")
                out[f"richdet/{head}"] = v1.fit_logistic(R[mr], y[mr].astype(float))
    return out


def posterior(d, fus, method, g_thr, head="ok"):
    use_q = method != "ask2"
    evidence = "det" if method == "det" else ("both" if method.startswith("cor2det") else "model")
    name = {"det": "det", "both": "cor2det"}.get(evidence, "ask2" if not use_q else "cor2")
    X = base_features(d, use_q, evidence)
    P = v1.apply_logistic(fus[name + "/" + head], X.reshape(-1, X.shape[-1])).reshape(d.A.shape)
    if g_thr is None:
        return P
    use = d.routed & (d.g >= g_thr)[:, None] & ~np.isnan(d.Ar)
    if use.any():
        R = rich_features(d, True, evidence)
        P[use] = v1.apply_logistic(fus[("richdet/" if evidence == "both" else "rich/") + head], R[use])
    return P


def score(d, fus, method, g_thr, alpha=None):
    """Lagrangian ratio: credit probability pi over the item's cost. Count budget (alpha None): cost
    eta = (1 - p_ok) x mentions. CHAIR_i budget (Amendment 3): cost eta - alpha x mentions, so E[H - alpha M] is
    what is spent; items of cost <= 0 lower CHAIR_i and get score +inf (always kept). j is selected at multiplier mu
    iff score_j >= mu; the sets are nested in mu."""
    pi = posterior(d, fus, method, g_thr, "credit")
    mult = multiplicity(d)
    eta = (1 - posterior(d, fus, method, g_thr, "ok")) * mult
    if alpha is None:
        return pi / np.maximum(eta, 1e-6)
    cost = eta - alpha * mult
    return np.where(cost > 0, pi / np.maximum(cost, 1e-9), np.inf)


def monotonize(L):
    """Running maximum from the strict end of the path: monotone non-increasing in mu and >= L, so conformal risk
    control on it bounds E[L] (Angelopoulos et al., 2024, non-monotone losses)."""
    return np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1]


# ---------------------------------------------------------------------------------------------- realisation

def realise(d, r, P_row, tau, eligible):
    S = {j for j in np.flatnonzero(eligible) if P_row[j] >= tau or P_row[j] == np.inf}
    kept = [t for t, ms in zip(d.sentences[r], d.sentence_mentions[r]) if all(j in S for j in ms if eligible[j])]
    text = " ".join(kept)
    have = d.domain.mentions(text)
    add = sorted((j for j in S if j not in have), key=lambda j: -P_row[j])
    return (text + " " + " ".join(v1.template(d.domain.names[j]) for j in add)).strip(), add


def tau_path(P_design, eligible):
    p = P_design[:, eligible].ravel()
    p = p[np.isfinite(p) & (p > 0.01)]
    return sorted(set(np.quantile(p, np.linspace(0, 1, N_TAU)).tolist()) | {np.inf})


def losses(d, P, path, eligible, small):
    n, m = len(d.ids), len(path)
    H, hits, men, sh = (np.zeros((n, m)) for _ in range(4))
    for r, i in enumerate(d.ids):
        cache = {}
        for k, tau in enumerate(path):
            text, _ = realise(d, r, P[r], tau, eligible)
            if text not in cache:
                e = d.domain.evaluate(text, i)
                s = small.get(i, set())
                if s:
                    mentioned = d.domain.mentions(text)
                    e = dict(e, small_hits=len(mentioned & s))
                cache[text] = e
            e = cache[text]
            H[r, k], hits[r, k], men[r, k], sh[r, k] = e["H"], e["hits"], e["mentions"], e.get("small_hits", 0)
    return H, hits, men, sh


# ---------------------------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["coco", "amber"])
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--test", default="fresh2", choices=["fresh2", "fresh3"],
                        help="COCO test role (fresh3: Qwen2.5-VL-3B under Amendment 2)")
    args = parser.parse_args()
    from fcct.io import write_json
    from fcct.rb_metrics import cluster_bootstrap

    domain = v1.Coco() if args.domain == "coco" else v1.Amber()
    if args.domain == "coco" and not args.dev:
        domain.roles = dict(domain.roles, test=args.test)
    tag = args.domain + ("_dev" if args.dev else "") + ("_" + args.test if args.domain == "coco" and args.test != "fresh2" else "")
    out_path = ROOT / "outputs/omission" / f"cor2_{tag}.json"
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    result.update({"spec": v1.SPEC + " (Amendment 2)", "domain": args.domain, "bound": v1.BOUND})
    result.setdefault("models", {})
    decisions_path = ROOT / "outputs/omission" / f"cor2_{tag}_decisions.json"
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.exists() else {}
    elig = domain.eligible
    for model in args.models:
        try:
            if args.dev:
                if args.domain != "coco":
                    raise SystemExit("--dev is for COCO")
                domain.roles = {"design": "pope", "calibration": "fresh", "test": "fresh"}
                D = v1.Role(domain, model, "design")
                F = v1.Role(domain, model, "calibration")
                half = len(F.ids) // 2
                C, T = subset(F, slice(0, half)), subset(F, slice(half, None))
            else:
                D, C, T = (v1.Role(domain, model, r) for r in ("design", "calibration", "test"))
        except FileNotFoundError as e:
            print(f"{model}: {e}; skipped", flush=True)
            continue
        for x in (D, C, T):
            attach_detector(x)
        rich_ok = D.has_rich and C.has_rich and T.has_rich
        print(f"[{model}] design {len(D.ids)}, calibration {len(C.ids)}, test {len(T.ids)}, rich {rich_ok}", flush=True)
        small = small_pairs(domain, T.ids)
        set_category_prior(D, (D, C, T), elig)
        fus = fit(D, elig)
        base = {k: np.array([e[k] for e in T.base_eval]) for k in ("H", "hits", "n_gt", "mentions")}
        base["small_hits"] = np.array([len(domain.mentions(c) & small.get(i, set())) for c, i in zip(T.captions, T.ids)])
        n_small = np.array([len(small.get(i, set())) for i in T.ids])
        base_C_H = np.array([e["H"] for e in C.base_eval])
        rows = np.arange(len(T.ids))

        def summary(H, hits, men, sh, idx=rows):
            out = {"recall": 100 * hits[idx].sum() / max(1, base["n_gt"][idx].sum()), "H_per_caption": float(H[idx].mean()),
                   "CHAIR_i": 100 * H[idx].sum() / max(1, men[idx].sum()), "CHAIR_s": 100 * float((H[idx] > 0).mean())}
            if n_small.sum():
                out["small_recall"] = 100 * sh[idx].sum() / max(1, n_small[idx].sum())
            return out

        entry = {"caption": summary(base["H"], base["hits"], base["mentions"], base["small_hits"]), "methods": {},
                 "fusion": fus}
        store = {}
        methods = ["ask2", "cor2_base"] + ([f"cor2_b{b}" for b in BETAS] if rich_ok else [])
        det_ok = all(getattr(x, "D", None) is not None for x in (D, C, T))
        if det_ok:
            methods += ["det"] + (["cor2det_b0.5"] if rich_ok else [])
        for method in methods:
            mb = re.fullmatch(r"cor2(?:det)?_b([0-9.]+)", method)
            beta = float(mb.group(1)) if mb else None
            g_thr = None if beta is None else (-1.0 if beta == 1.0 else float(np.quantile(D.g, 1 - beta)))
            PD, PC, PT = (score(x, fus, method, g_thr) for x in (D, C, T))
            path = tau_path(PD, elig)
            HC, _, mC, _ = losses(C, PC, path, elig, {})
            HT, hT, mT, sT = losses(T, PT, path, elig, small)
            alpha = float(sum(e["H"] for e in C.base_eval) / max(1, sum(e["mentions"] for e in C.base_eval)))
            QD, QC, QT = (score(x, fus, method, g_thr, alpha) for x in (D, C, T))
            qpath = tau_path(QD, elig)
            qHC, _, qmC, _ = losses(C, QC, qpath, elig, {})
            qHT, qhT, qmT, qsT = losses(T, QT, qpath, elig, small)
            m_entry = {"g_threshold": g_thr, "chair_alpha": alpha}
            ops = {"equal": (HC - base_C_H[:, None], lambda H, M: H - base["H"], path, PT, (HT, hT, mT, sT)),
                   "half": (HC - 0.5 * base_C_H[:, None], lambda H, M: H - 0.5 * base["H"], path, PT, (HT, hT, mT, sT)),
                   "chair": (monotonize(qHC - alpha * qmC), lambda H, M: H - alpha * M, qpath, QT, (qHT, qhT, qmT, qsT))}
            for op, (LC, test_loss, op_path, P_test, arrays) in ops.items():
                k = v1.crc(LC)
                H, hits, men, sh = (a_[:, k] for a_ in arrays)
                s = summary(H, hits, men, sh)
                s["mu"], s["mu_index"] = (op_path[k] if np.isfinite(op_path[k]) else "inf"), k
                s["calibration_loss_curve_monotone"] = bool(np.all(np.diff(LC.mean(0)) <= 1e-9))
                s["realised_loss_test"] = float(np.mean(test_loss(H, men)))
                s["delta"] = {key: cluster_bootstrap(
                    lambda idx, key=key: summary(H, hits, men, sh, idx)[key]
                    - summary(base["H"], base["hits"], base["mentions"], base["small_hits"], idx)[key],
                    rows, n=v1.N_BOOT, seed=17) for key in (["recall", "H_per_caption", "CHAIR_i"] + (["small_recall"] if n_small.sum() else []))}
                if method in ((PRIMARY if rich_ok else "cor2_base"), "det", "cor2det_b0.5"):
                    L_test = np.stack([test_loss(arrays[0][:, j], arrays[2][:, j]) for j in range(len(op_path))], 1)
                    L_all = np.r_[LC, monotonize(L_test) if op == "chair" else L_test]
                    rng = np.random.default_rng(17)
                    realised = []
                    for _ in range(v1.N_SPLITS):
                        perm = rng.permutation(len(L_all))
                        a_, b_ = perm[:len(perm) // 2], perm[len(perm) // 2:]
                        realised.append(float(np.clip(L_all[b_, v1.crc(L_all[a_])], -v1.BOUND, v1.BOUND).mean()))
                    s["validity"] = {"mean_realised_loss": float(np.mean(realised)),
                                     "share_splits_loss_le_0": float(np.mean(np.array(realised) <= 0))}
                    if op == "equal" and method == (PRIMARY if rich_ok else "cor2_base"):
                        decisions[model] = {str(i): {"mu": float(op_path[k]) if np.isfinite(op_path[k]) else None,
                                                     "selected": [domain.names[j] for j in np.flatnonzero(elig) if P_test[r, j] >= op_path[k]],
                                                     "edited": realise(T, r, P_test[r], op_path[k], elig)[0]}
                                            for r, i in enumerate(T.ids)}
                m_entry[op] = s
                store[(method, op)] = (H, hits, men, sh)
            entry["methods"][method] = m_entry
            e, h = m_entry["equal"], m_entry["half"]
            print(f"[{model}] {method:10} equal: recall {e['recall']:.1f} ({e['delta']['recall']['estimate']:+.1f}) H/cap {e['H_per_caption']:.2f} | "
                  f"half: recall {h['recall']:.1f} ({h['delta']['recall']['estimate']:+.1f}) H/cap {h['H_per_caption']:.2f} | "
                  f"chair: recall {m_entry['chair']['recall']:.1f} ({m_entry['chair']['delta']['recall']['estimate']:+.1f}) "
                  f"CHAIR_i {m_entry['chair']['CHAIR_i']:.2f} vs {entry['caption']['CHAIR_i']:.2f}"
                  + (f" | small recall eq {e['small_recall']:.1f} half {h['small_recall']:.1f}" if "small_recall" in e else ""), flush=True)

        # v1 on the same split, for paired comparisons
        fus1 = v1.fit_fusions(D)
        v1_methods = ["cor_b0.5"] if rich_ok else ["cor_base"]
        for method in v1_methods:
            g_thr = float(np.quantile(D.g, 0.5)) if method == "cor_b0.5" else None
            PD, PC, PT = (v1.posteriors(x, fus1, method, g_thr) for x in (D, C, T))
            path = v1.frontier(D, PD, elig)
            HC, _, _ = v1.losses(C, PC, path, elig)
            HT, hT, mT = v1.losses(T, PT, path, elig)
            m_entry = {}
            for op, c in (("equal", 1.0), ("half", 0.5)):
                k = v1.crc(HC - c * base_C_H[:, None])
                sh = np.zeros(len(T.ids))
                if n_small.sum():
                    tp, ta = path[k]
                    sh = np.array([len(domain.mentions(v1.edit(T, r, PT[r], tp, ta, elig)[0]) & small.get(i, set()))
                                   for r, i in enumerate(T.ids)])
                store[("v1", op)] = (HT[:, k], hT[:, k], mT[:, k], sh)
                m_entry[op] = summary(*store[("v1", op)])
            entry["v1_" + method] = m_entry

        main2 = PRIMARY if rich_ok else "cor2_base"

        def paired(a, b, op, key="recall"):
            A_, B_ = store[(a, op)], store[(b, op)]
            return cluster_bootstrap(lambda idx: summary(*A_, idx)[key] - summary(*B_, idx)[key], rows, n=v1.N_BOOT, seed=17)

        eq, hf = entry["methods"][main2]["equal"], entry["methods"][main2]["half"]
        tests = {"main_method": main2,
                 "V1_half_recall_vs_v1": paired(main2, "v1", "half"),
                 "V1_equal_recall_vs_v1": paired(main2, "v1", "equal"),
                 "V2_equal": bool(eq["delta"]["recall"]["estimate"] >= 5 and eq["delta"]["recall"]["lo"] > 0),
                 "V2_half": bool(hf["delta"]["recall"]["lo"] > 0 and hf["delta"]["H_per_caption"]["hi"] < 0)}
        tests["V1"] = bool(tests["V1_half_recall_vs_v1"]["lo"] > 0)
        if rich_ok:
            tests["V4_lookagain_equal"] = paired(PRIMARY, "cor2_base", "equal")
            if n_small.sum():
                tests["V4_lookagain_small_equal"] = paired(PRIMARY, "cor2_base", "equal", "small_recall")
        tests["V3_validity"] = bool(eq.get("validity", {}).get("mean_realised_loss", 1) <= 0.02
                                    and hf.get("validity", {}).get("mean_realised_loss", 1) <= 0.02)
        ch = entry["methods"][main2]["chair"]
        tests["V5_chair"] = bool(ch["delta"]["recall"]["estimate"] >= 5 and ch["delta"]["recall"]["lo"] > 0
                                 and ch.get("validity", {}).get("mean_realised_loss", 1) <= 0.02)
        tests["V4"] = bool(tests.get("V4_lookagain_small_equal", {}).get("lo", -1) > 0)
        # component ablation at the CHAIR_i point (descriptive, post hoc; no pass/fail): each step's paired recall gain
        abl = {"A_over_caption": entry["methods"]["ask2"]["chair"]["delta"]["recall"],
               "Q_over_A": paired("cor2_base", "ask2", "chair")}
        if rich_ok:
            abl["look_over_AQ"] = paired(PRIMARY, "cor2_base", "chair")
            if n_small.sum():
                abl["look_over_AQ_small"] = paired(PRIMARY, "cor2_base", "chair", "small_recall")
        tests["ablation_chair"] = abl
        if det_ok:  # Amendment 5
            tests["D1_recall_cor2_minus_det"] = {op: paired(main2, "det", op) for op in ("chair", "half", "equal")}
            if rich_ok:
                tests["D2_recall_cor2det_minus_cor2"] = {op: paired("cor2det_b0.5", main2, op) for op in ("chair", "half", "equal")}
                tests["D2"] = bool(tests["D2_recall_cor2det_minus_cor2"]["chair"]["lo"] > 0)
        entry["tests"] = tests
        rewrite_path = ROOT / "outputs/omission" / model / "base" / f"cor2_rewrite_{tag}.jsonl"
        if rewrite_path.exists() and model in decisions:
            from om_cor_rewrite import verify
            raw = {json.loads(l)["image_id"]: json.loads(l)["rewrite"]
                   for l in rewrite_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            idx = np.array([r for r, i in enumerate(T.ids) if i in raw])
            if len(idx):
                ev, stats, cert_ev, raw_ev = [], [], [], []
                for r in idx:
                    i = T.ids[r]
                    certified = decisions[model][str(i)]["edited"]
                    text, st = verify(domain, raw[i], certified, elig)
                    ev.append(domain.evaluate(text, i)); cert_ev.append(domain.evaluate(certified, i))
                    raw_ev.append(domain.evaluate(raw[i], i)); stats.append(st)
                arr = lambda E, k: np.array([e[k] for e in E])
                sub = lambda E: {"recall": 100 * arr(E, "hits").sum() / max(1, base["n_gt"][idx].sum()),
                                 "H_per_caption": float(arr(E, "H").mean()),
                                 "CHAIR_i": 100 * arr(E, "H").sum() / max(1, arr(E, "mentions").sum())}
                entry["rewrite"] = {"images": int(len(idx)), "certified": sub(cert_ev), "verified_rewrite": sub(ev),
                                    "raw_rewrite": sub(raw_ev),
                                    "share_H_verified_le_certified": float(np.mean(arr(ev, "H") <= arr(cert_ev, "H"))),
                                    "share_hits_verified_ge_certified": float(np.mean(arr(ev, "hits") >= arr(cert_ev, "hits"))),
                                    "share_unchanged_by_verifier": float(np.mean([st["dropped_sentences"] == 0 and st["templates"] == 0 for st in stats])),
                                    "templates_per_caption": float(np.mean([st["templates"] for st in stats])),
                                    "certified_templates_per_caption": float(np.mean([certified_count for certified_count in
                                        (decisions[model][str(T.ids[r])]["edited"].count("There is also") for r in idx)]))}
                print(f"[{model}] rewrite: {json.dumps(entry['rewrite'])}", flush=True)
        f = lambda d: f"{d['estimate']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        wp = woodpecker_texts(model, tag)
        if wp and all(i in wp for i in T.ids):
            wood = {}
            for variant in ("woodpecker", "woodpecker_rule"):
                texts = [wp[i][variant] for i in T.ids]
                E = [domain.evaluate(t, i) for t, i in zip(texts, T.ids)]
                arrays = tuple(np.array([e[k] for e in E]) for k in ("H", "hits", "mentions")) + (
                    np.array([len(domain.mentions(t) & small.get(i, set())) for t, i in zip(texts, T.ids)]),)
                for op in ("equal", "half", "chair"):
                    store[(variant, op)] = arrays
                w = summary(*arrays)
                w["delta_vs_caption"] = {key: cluster_bootstrap(
                    lambda idx, key=key: summary(*arrays, idx)[key]
                    - summary(base["H"], base["hits"], base["mentions"], base["small_hits"], idx)[key],
                    rows, n=v1.N_BOOT, seed=17) for key in ("recall", "H_per_caption", "CHAIR_i")}
                w["cor2_minus"] = {op: {key: paired(main2, variant, op, key) for key in ("recall", "H_per_caption", "CHAIR_i")}
                                   for op in ("half", "chair", "equal")}
                wood[variant] = w
            tests["W1"] = bool(wood["woodpecker"]["cor2_minus"]["half"]["recall"]["lo"] > 0)
            tests["W2"] = bool(wood["woodpecker"]["cor2_minus"]["chair"]["recall"]["lo"] > 0)
            entry["woodpecker"] = wood
            for variant, w in wood.items():
                print(f"[{model}] {variant}: recall {w['recall']:.1f} H/cap {w['H_per_caption']:.2f} CHAIR_i {w['CHAIR_i']:.2f}; "
                      f"COR-2 minus it, recall: half {f(w['cor2_minus']['half']['recall'])}, chair {f(w['cor2_minus']['chair']['recall'])}; "
                      f"CHAIR_i: half {f(w['cor2_minus']['half']['CHAIR_i'])}, chair {f(w['cor2_minus']['chair']['CHAIR_i'])}", flush=True)
        elif wp:
            print(f"[{model}] woodpecker: {sum(i in wp for i in T.ids)}/{len(T.ids)} test images corrected; not scored", flush=True)
        result["models"][model] = entry
        print(f"[{model}] v1 {entry['v1_' + v1_methods[0]]['equal']['recall']:.1f}/{entry['v1_' + v1_methods[0]]['half']['recall']:.1f}; "
              f"COR-2 - v1 recall: equal {f(tests['V1_equal_recall_vs_v1'])}, half {f(tests['V1_half_recall_vs_v1'])}; "
              f"validity eq {eq.get('validity')} half {hf.get('validity')}", flush=True)
        if rich_ok:
            print(f"[{model}] look-again: recall {f(tests['V4_lookagain_equal'])}"
                  + (f", small recall {f(tests['V4_lookagain_small_equal'])}" if "V4_lookagain_small_equal" in tests else ""), flush=True)
        write_json(out_path, result)
        write_json(decisions_path, decisions)
    tested = [m for m in result["models"] if "tests" in result["models"][m]]
    result["summary"] = {k: [m for m in tested if result["models"][m]["tests"].get(k) is True]
                         for k in ("V1", "V2_equal", "V2_half", "V3_validity", "V4", "V5_chair", "W1", "W2", "D2")}
    write_json(out_path, result)
    print(json.dumps(result["summary"]), flush=True)
    print("OM_COR2_DONE", flush=True)


def attach_detector(d):
    """d.D: clipped logit of the open-vocabulary detector's score per (image, category) (Amendment 5); None if the
    detector file for this role's images is missing or incomplete."""
    d.D = None
    path = ROOT / "outputs/omission/detector" / f"{d.domain.roles[d.role]}.npz"
    if not path.exists():
        return
    z = np.load(path)
    if list(z["names"]) != list(d.domain.names):
        raise ValueError(f"{path}: vocabulary mismatch")
    row = {int(i): k for k, i in enumerate(z["image_id"])}
    if not all(i in row for i in d.ids):
        return
    p = np.clip(z["score"][[row[i] for i in d.ids]].astype(float), 1e-4, 1 - 1e-4)
    d.D = np.log(p / (1 - p))


def woodpecker_texts(model, tag, prefix="woodpecker"):
    """image_id -> {"woodpecker": LLM-corrected caption, "woodpecker_rule": caption minus every sentence that names a
    concept the detector did not find} (Amendment 4)."""
    from om_cor import SENTENCE
    path = ROOT / "outputs/omission" / model / "base" / f"{prefix}_{tag}.jsonl"
    if not path.exists():
        return {}
    det_path = path.with_name(path.stem + "_detect.jsonl")
    det = {json.loads(l)["image_id"]: json.loads(l) for l in det_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    from om_cor_route import load_captions
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        i = r["image_id"]
        absent = [c for c, boxes in det[i]["found"].items() if not boxes]
        pattern = re.compile(r"\b(" + "|".join(re.escape(c) for c in absent) + r")(s|es)?\b", re.I) if absent else None
        out[i] = {"woodpecker": r["corrected"], "absent": absent, "pattern": pattern}
    if out:
        images = {"amber": "amber", "coco": "fresh2"}.get(tag) or tag.split("_", 1)[1]
        caps = load_captions(model, images)
        for i, v in out.items():
            sents = [t.strip() for t in SENTENCE.split(caps[i]) if t.strip()]
            v["woodpecker_rule"] = " ".join(t for t in sents if not (v["pattern"] and v["pattern"].search(t)))
    return out


def subset(role, sl):
    """A view of a Role restricted to a slice of its images (for --dev)."""
    import copy
    r = copy.copy(role)
    for name in ("ids", "captions", "sentences", "sentence_mentions", "sentence_H", "base_eval"):
        setattr(r, name, getattr(role, name)[sl])
    for name in ("A", "Q", "Ar", "Qr", "routed", "labels", "mentioned", "g"):
        setattr(r, name, getattr(role, name)[sl])
    if role.every is not None:
        r.every = role.every[sl]
    return r


if __name__ == "__main__":
    main()
