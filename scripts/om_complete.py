"""Probe completion of captions: pre-registered test (docs/superpowers/specs/2026-12-10-caption-completion.md).

    CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -u scripts/om_complete.py [--calibration-only]

Calibration: the 500 POPE images (default-configuration captions, outputs/omission/<m>/base/captions.jsonl).
Test: the 1,000 fresh images (captions_fresh.jsonl). Scorers: Q (read-out probe), A (answer margin) and, as a
secondary, Q+A (two-feature logistic fitted on the dev questions). For each model and scorer, tau maximises
calibration object recall subject to CHAIR_i(completed) <= CHAIR_i(caption). Writes
outputs/omission/completion.json and completion_examples.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")

import numpy as np

MODELS = ("llava", "qwen", "qwen7b", "internvl")
N_BOOT = 2000
import re
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
SPEC = "docs/superpowers/specs/2026-12-10-caption-completion.md"


def article(name: str) -> str:
    return "an" if name[0] in "aeiou" else "a"


def load_inventory(model: str, images: str):
    shards = sorted((ROOT / "outputs/omission" / model / "inventory" / images).glob("shard_*.npz"))
    if not shards:
        return None
    parts = [np.load(p) for p in shards]
    ids = np.concatenate([p["image_id"] for p in parts])
    return {"image_id": ids, "Q": np.concatenate([p["Q"] for p in parts]), "A": np.concatenate([p["margin"] for p in parts])}


def load_captions(model: str, images: str):
    path = ROOT / "outputs/omission" / model / "base" / ("captions.jsonl" if images == "pope" else "captions_fresh.jsonl")
    if not path.exists():
        return None
    return {json.loads(l)["image_id"]: json.loads(l)["caption"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def stack_weights(model: str):
    """Q+A: logistic regression of presence on (Q, A) over the dev questions (read-back dev features)."""
    import torch
    from fcct.io import read_jsonl
    from fcct.rb_features import ShardStore
    from om_inventory import refit_q
    probe, layer = refit_q(model)
    root = ROOT / "outputs/readback" / model / "features" / "dev"
    rows = read_jsonl(ROOT / "data/fcct/val.jsonl")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    store = ShardStore(root, rows, model=meta["model"], shard=meta["shard"])
    q = probe.decision(np.asarray(store.load_layer(layer), dtype=np.float32))
    a = store.load_margins()
    y = np.array([r["label"] == "yes" for r in rows], dtype=np.float32)
    X = np.stack([q, a], 1)
    mean, std = X.mean(0), X.std(0)
    Z = torch.tensor((X - mean) / std, dtype=torch.float64)
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, torch.tensor(y, dtype=torch.float64))
        loss.backward()
        return loss
    opt.step(closure)
    return {"mean": mean.tolist(), "std": std.tolist(), "w": w.detach().numpy().tolist(), "b": float(b.detach())}


def apply_stack(st, Q, A):
    X = (np.stack([Q, A], -1) - np.array(st["mean"])) / np.array(st["std"])
    return X @ np.array(st["w"]) + st["b"]


class Split:
    """Everything needed to score completions on one image set for one model."""

    def __init__(self, chair, names, nodes, gt_chair, seg, small, captions, inventory, stack):
        ids = [i for i in inventory["image_id"].tolist() if i in captions]
        if len(ids) != len(inventory["image_id"]):
            raise ValueError("inventory images without a caption")
        self.ids = np.array(ids)
        self.captions = [captions[i] for i in ids]
        self.names, self.nodes = names, nodes
        scored = chair.score(dict(zip(ids, self.captions)), gt_chair)
        self.base = scored
        self.mentioned = [set(scored["per_image"][i]["mentioned"]) for i in ids]
        self.n_mentions = np.array([len(chair.caption_to_words(c)[1]) for c in self.captions])
        self.n_hall = np.array([len(scored["per_image"][i]["hallucinated"]) for i in ids])
        self.seg = [seg[i] for i in ids]  # set of category indices
        self.small = [small.get(i, set()) for i in ids]
        self.gt_nodes = [gt_chair[i] for i in ids]
        self.chair, self.gt_chair = chair, gt_chair
        self.node_cat = {n: k for k, n in enumerate(nodes)}
        self.sentences = [[t for t in SENTENCE.split(c) if t.strip()] for c in self.captions]
        self.sentence_nodes = [[chair.caption_to_words(t)[1] for t in ss] for ss in self.sentences]
        self.scores = {"Q": inventory["Q"], "A": inventory["A"]}
        if stack is not None:
            self.scores["Q+A"] = apply_stack(stack, inventory["Q"], inventory["A"])
        # candidates: (image row, category) whose node the caption does not mention
        cand = [(r, c) for r in range(len(ids)) for c in range(len(names)) if nodes[c] not in self.mentioned[r]]
        self.cand_row = np.array([r for r, _ in cand])
        self.cand_cat = np.array([c for _, c in cand])
        self.cand_hall = np.array([nodes[c] not in self.gt_nodes[r] for r, c in cand])
        self.cand_hit = np.array([c in self.seg[r] for r, c in cand])
        self.cand_small = np.array([c in self.small[r] for r, c in cand])
        self.base_hit = np.array([sum(nodes[c] in self.mentioned[r] for c in self.seg[r]) for r in range(len(ids))])
        self.n_gt = np.array([len(s) for s in self.seg])
        self.base_small_hit = np.array([sum(nodes[c] in self.mentioned[r] for c in self.small[r]) for r in range(len(ids))])
        self.n_small = np.array([len(s) for s in self.small])

    def cand_score(self, scorer):
        return self.scores[scorer][self.cand_row, self.cand_cat]

    def per_image(self, added):
        """Per-image counts (mentions, hallucinations, recall hits, small hits, additions) for a candidate mask."""
        n = len(self.ids)
        add = np.bincount(self.cand_row[added], minlength=n)
        hall = np.bincount(self.cand_row[added & self.cand_hall], minlength=n)
        hit = np.bincount(self.cand_row[added & self.cand_hit], minlength=n)
        small = np.bincount(self.cand_row[added & self.cand_small], minlength=n)
        return {"mentions": self.n_mentions + add, "hall": self.n_hall + hall, "hit": self.base_hit + hit,
                "small_hit": self.base_small_hit + small, "added": add, "added_hall": hall}

    def metrics(self, counts, rows=None):
        rows = np.arange(len(self.ids)) if rows is None else rows
        c = {k: v[rows] for k, v in counts.items()}
        return {"recall": 100 * c["hit"].sum() / self.n_gt[rows].sum(),
                "CHAIR_i": 100 * c["hall"].sum() / max(1, c["mentions"].sum()),
                "CHAIR_s": 100 * (c["hall"] > 0).mean(),
                "small_recall": 100 * c["small_hit"].sum() / max(1, self.n_small[rows].sum()),
                "hall_per_caption": float(c["hall"].mean()), "added_per_caption": float(c["added"].mean()),
                "added_precision": 100 * (1 - c["added_hall"].sum() / max(1, c["added"].sum()))}

    def base_counts(self):
        return self.per_image(np.zeros(len(self.cand_row), bool))

    def curve(self, scorer):
        """Recall and CHAIR_i when adding the top-k candidates by score, for every k."""
        s = self.cand_score(scorer)
        order = np.argsort(-s, kind="stable")
        k = np.arange(len(order) + 1)
        hall = np.concatenate([[0], np.cumsum(self.cand_hall[order])])
        hit = np.concatenate([[0], np.cumsum(self.cand_hit[order])])
        recall = 100 * (self.base_hit.sum() + hit) / self.n_gt.sum()
        chair_i = 100 * (self.n_hall.sum() + hall) / (self.n_mentions.sum() + k)
        return s[order], recall, chair_i


def edit_texts(split: Split, scorer: str, tau_prune: float, tau_add: float):
    """Drop every sentence that mentions an object scored below tau_prune; then append one sentence per category
    the kept text does not mention and that scores above tau_add (in decreasing order of score)."""
    S = split.scores[scorer]
    texts = []
    for r in range(len(split.ids)):
        kept = [t for t, ns in zip(split.sentences[r], split.sentence_nodes[r])
                if not ns or min(S[r, split.node_cat[n]] for n in ns) >= tau_prune]
        text = " ".join(t.strip() for t in kept)
        mentioned = set(split.chair.caption_to_words(text)[1])
        add = [c for c in np.argsort(-S[r], kind="stable") if S[r, c] > tau_add and split.nodes[c] not in mentioned]
        extra = " ".join(f"There is also {article(split.names[c])} {split.names[c]} in the image." for c in add)
        texts.append((text, extra))
    return texts


def text_counts(split: Split, texts):
    """Exact per-image counts from parsing the edited text with CHAIR."""
    n = len(split.ids)
    out = {k: np.zeros(n) for k in ("mentions", "hall", "hit", "small_hit", "added", "added_hall")}
    for r, (i, (kept, extra)) in enumerate(zip(split.ids.tolist(), texts)):
        t = (kept + " " + extra).strip()
        nodes = split.chair.caption_to_words(t)[1]
        men = set(nodes)
        out["mentions"][r] = len(nodes)
        out["hall"][r] = sum(x not in split.gt_chair[i] for x in nodes)
        out["hit"][r] = sum(split.nodes[c] in men for c in split.seg[r])
        out["small_hit"][r] = sum(split.nodes[c] in men for c in split.small[r])
        added = split.chair.caption_to_words(extra)[1]
        out["added"][r] = len(added)
        out["added_hall"][r] = sum(x not in split.gt_chair[i] for x in added)
    return out


def select_prune_add(split: Split, scorer: str, max_chair_i: float):
    """Joint (tau_prune, tau_add): maximise recall subject to CHAIR_i <= max_chair_i, evaluated per sentence."""
    S = split.scores[scorer]
    mentioned_scores = np.array([S[r, split.node_cat[n]] for r in range(len(split.ids))
                                 for ns in split.sentence_nodes[r] for n in ns])
    grid = [-np.inf] + sorted(set(np.quantile(mentioned_scores, np.linspace(0.0025, 0.5, 120)).tolist()))
    n_gt = split.n_gt.sum()
    best = None
    for tp in grid:
        M = H = hit = 0
        cand_s, cand_h, cand_hit = [], [], []
        for r, i in enumerate(split.ids.tolist()):
            kept = [ns for ns in split.sentence_nodes[r] if not ns or min(S[r, split.node_cat[n]] for n in ns) >= tp]
            flat = [n for ns in kept for n in ns]
            men = set(flat)
            M += len(flat)
            H += sum(n not in split.gt_chair[i] for n in flat)
            hit += sum(split.nodes[c] in men for c in split.seg[r])
            for c in range(len(split.names)):
                if split.nodes[c] not in men:
                    cand_s.append(S[r, c]); cand_h.append(split.nodes[c] not in split.gt_chair[i]); cand_hit.append(c in split.seg[r])
        cand_s = np.array(cand_s)
        order = np.argsort(-cand_s, kind="stable")
        s_sorted = cand_s[order]
        h = np.r_[0, np.cumsum(np.array(cand_h)[order])]
        t = np.r_[0, np.cumsum(np.array(cand_hit)[order])]
        k = np.arange(len(h))
        recall = 100 * (hit + t) / n_gt
        chair_i = 100 * (H + h) / np.maximum(1, M + k)
        valid = np.ones(len(k), bool)
        valid[1:-1] = s_sorted[:-1] != s_sorted[1:]
        ok = (chair_i <= max_chair_i + 1e-12) & valid
        if not ok.any():
            continue
        j = int(np.flatnonzero(ok)[np.argmax(recall[ok])])
        tau_add = (float(s_sorted[0]) + 1e-6 if j == 0 else float(s_sorted[-1]) - 1e-6 if j == len(s_sorted)
                   else float((s_sorted[j - 1] + s_sorted[j]) / 2))
        if best is None or recall[j] > best["recall"] + 1e-12:
            best = {"tau_prune": float(tp), "tau_add": tau_add, "recall": float(recall[j]), "CHAIR_i": float(chair_i[j])}
    return best


def select_tau(split: Split, scorer: str):
    s, recall, chair_i = split.curve(scorer)
    feasible = chair_i <= chair_i[0] + 1e-12
    # ties: only cut between distinct scores
    valid = np.ones(len(recall), bool)
    valid[1:-1] = s[:-1] != s[1:]
    best = int(np.flatnonzero(feasible & valid)[np.argmax(recall[feasible & valid])])
    if best == 0:
        tau = float(s[0]) + 1e-6
    elif best == len(s):
        tau = float(s[-1]) - 1e-6
    else:
        tau = float((s[best - 1] + s[best]) / 2)
    return tau, {"k": best, "recall": float(recall[best]), "CHAIR_i": float(chair_i[best]),
                 "base_recall": float(recall[0]), "base_CHAIR_i": float(chair_i[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    from fcct.om_chair import CHAIR
    from fcct.rb_metrics import cluster_bootstrap
    from fcct.io import write_json

    sources = ROOT / "data/fcct/sources"
    instances = json.loads((sources / "instances_val2014.json").read_text(encoding="utf-8"))
    references = json.loads((sources / "annotations/captions_val2014.json").read_text(encoding="utf-8"))
    chair = CHAIR(sources / "chair_dl/synonyms.txt")
    cats = sorted(instances["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    nodes = [chair.inverse_synonym_dict[n] for n in names]
    for n, node in zip(names, nodes):  # the appended sentence must parse to exactly its category
        if chair.caption_to_words(f"There is also {article(n)} {n} in the image.")[1] != [node]:
            raise ValueError(f"round trip fails for {n}")
    index = {c["id"]: k for k, c in enumerate(cats)}
    size = {im["id"]: im["width"] * im["height"] for im in instances["images"]}
    area = defaultdict(float)
    seg = defaultdict(set)
    for a in instances["annotations"]:
        if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
            seg[a["image_id"]].add(index[a["category_id"]])
            area[(a["image_id"], index[a["category_id"]])] += a["bbox"][2] * a["bbox"][3] / size[a["image_id"]]

    def small_sets(image_ids):
        pairs = [(i, c) for i in image_ids for c in seg[i]]
        edge = float(np.quantile([area[p] for p in pairs], 0.2))
        out = defaultdict(set)
        for i, c in pairs:
            if area[(i, c)] < edge:
                out[i].add(c)
        return out, edge

    result = {"spec": SPEC, "n_boot": N_BOOT, "models": {}}
    examples = {}
    for model in MODELS:
        inv = {s: load_inventory(model, s) for s in ("pope", "fresh")}
        caps = {s: load_captions(model, s) for s in ("pope", "fresh")}
        if inv["pope"] is None or caps["pope"] is None or len(inv["pope"]["image_id"]) < 500:
            print(f"{model}: calibration inventory incomplete, skipped", flush=True)
            continue
        stack = stack_weights(model)
        ids_pope = inv["pope"]["image_id"].tolist()
        small_pope, _ = small_sets(ids_pope)
        cal = Split(chair, names, nodes, chair.ground_truth(instances, references, ids_pope),
                    {i: seg[i] for i in ids_pope}, small_pope, caps["pope"], inv["pope"], stack)
        entry = {"stack": stack, "calibration": {"images": len(ids_pope), "base": cal.metrics(cal.base_counts())},
                 "tau": {}}
        for scorer in ("Q", "A", "Q+A"):
            tau, info = select_tau(cal, scorer)
            entry["tau"][scorer] = tau
            entry["calibration"][scorer] = {**info, **cal.metrics(cal.per_image(cal.cand_score(scorer) > tau))}
        print(f"{model} calibration: base recall {entry['calibration']['base']['recall']:.1f} CHAIR_i "
              f"{entry['calibration']['base']['CHAIR_i']:.2f} | " +
              " | ".join(f"{s}: recall {entry['calibration'][s]['recall']:.1f} CHAIR_i {entry['calibration'][s]['CHAIR_i']:.2f}"
                         for s in ("Q", "A", "Q+A")), flush=True)
        entry["prune_add"] = {}
        base_ci = entry["calibration"]["base"]["CHAIR_i"]
        for scorer in ("A", "Q"):
            for op, cap in (("equal", base_ci), ("half", base_ci / 2)):
                sel = select_prune_add(cal, scorer, cap)
                exact = cal.metrics(text_counts(cal, edit_texts(cal, scorer, sel["tau_prune"], sel["tau_add"])))
                entry["prune_add"][f"{scorer}/{op}"] = {"selection": sel, "calibration": exact}
                print(f"{model} prune+add {scorer}/{op}: recall {exact['recall']:.1f} CHAIR_i {exact['CHAIR_i']:.2f} "
                      f"CHAIR_s {exact['CHAIR_s']:.1f} hall/cap {exact['hall_per_caption']:.2f} "
                      f"added/cap {exact['added_per_caption']:.2f} (base hall/cap "
                      f"{entry['calibration']['base']['hall_per_caption']:.2f}, CHAIR_s {entry['calibration']['base']['CHAIR_s']:.1f})",
                      flush=True)
        ready = (inv["fresh"] is not None and caps["fresh"] is not None and len(inv["fresh"]["image_id"]) == 1000
                 and len(caps["fresh"]) == 1000)
        if args.calibration_only or not ready:
            result["models"][model] = entry
            continue
        ids_fresh = inv["fresh"]["image_id"].tolist()
        small_fresh, edge = small_sets(ids_fresh)
        test = Split(chair, names, nodes, chair.ground_truth(instances, references, ids_fresh),
                     {i: seg[i] for i in ids_fresh}, small_fresh, caps["fresh"], inv["fresh"], stack)
        base = test.base_counts()
        counts = {s: test.per_image(test.cand_score(s) > entry["tau"][s]) for s in ("Q", "A", "Q+A")}
        # the analytic counts must equal CHAIR on the actual completed text
        for s in ("Q", "A"):
            added = test.cand_score(s) > entry["tau"][s]
            texts = {}
            for r, i in enumerate(test.ids.tolist()):
                sel = np.flatnonzero(added & (test.cand_row == r))
                sel = sel[np.argsort(-test.cand_score(s)[sel], kind="stable")]
                extra = " ".join(f"There is also {article(names[c])} {names[c]} in the image."
                                 for c in test.cand_cat[sel])
                texts[i] = (test.captions[r] + " " + extra).strip()
            direct = chair.score(texts, chair.ground_truth(instances, references, ids_fresh))
            analytic = test.metrics(counts[s])
            if abs(direct["CHAIR_i"] - analytic["CHAIR_i"]) > 1e-9 or abs(direct["CHAIR_s"] - analytic["CHAIR_s"]) > 1e-9:
                raise ValueError(f"{model}/{s}: analytic CHAIR differs from the scored text")
            if s == "Q":
                rows = list(range(0, 1000, 100))
                examples[model] = [{"image_id": int(test.ids[r]), "caption": test.captions[r],
                                    "completed": texts[int(test.ids[r])]} for r in rows]
        rows_all = np.arange(len(test.ids))

        def delta(a, b, key):
            return cluster_bootstrap(lambda idx: test.metrics(a, idx)[key] - test.metrics(b, idx)[key],
                                     rows_all, n=N_BOOT, seed=17)
        fresh = {"images": len(ids_fresh), "small_area_edge": edge, "base": test.metrics(base)}
        for s in ("Q", "A", "Q+A"):
            fresh[s] = test.metrics(counts[s])
            fresh[s]["delta"] = {k: delta(counts[s], base, k) for k in ("recall", "CHAIR_i", "CHAIR_s", "small_recall")}
        fresh["Q_minus_A"] = {k: delta(counts["Q"], counts["A"], k) for k in ("recall", "CHAIR_i", "small_recall")}
        # descriptive: recall at the caption's own CHAIR_i along each scorer's curve on the fresh set
        fresh["recall_at_base_CHAIR_i"] = {}
        for s in ("Q", "A", "Q+A"):
            _, recall, chair_i = test.curve(s)
            ok = chair_i <= chair_i[0] + 1e-12
            fresh["recall_at_base_CHAIR_i"][s] = float(recall[ok].max())
        base_text = text_counts(test, [(c, "") for c in test.captions])
        fresh["prune_add"] = {}
        for key, pa in entry["prune_add"].items():
            scorer = key.split("/")[0]
            counts_pa = text_counts(test, edit_texts(test, scorer, pa["selection"]["tau_prune"], pa["selection"]["tau_add"]))
            m = test.metrics(counts_pa)
            m["delta"] = {k: cluster_bootstrap(lambda idx: test.metrics(counts_pa, idx)[k] - test.metrics(base_text, idx)[k],
                                               rows_all, n=N_BOOT, seed=17)
                          for k in ("recall", "CHAIR_i", "CHAIR_s", "small_recall", "hall_per_caption")}
            fresh["prune_add"][key] = m
        pe, ph = fresh["prune_add"]["A/equal"]["delta"], fresh["prune_add"]["A/half"]["delta"]
        fresh["C3"] = bool(pe["recall"]["estimate"] >= 5.0 and pe["recall"]["lo"] > 0
                           and pe["CHAIR_i"]["estimate"] <= 0.5 and pe["CHAIR_i"]["hi"] < 1.0)
        fresh["C4"] = bool(ph["recall"]["lo"] > 0 and ph["CHAIR_i"]["hi"] < 0 and ph["hall_per_caption"]["hi"] < 0)
        dQ = fresh["Q"]["delta"]
        fresh["C1"] = bool(dQ["recall"]["estimate"] >= 2.0 and dQ["recall"]["lo"] > 0
                           and dQ["CHAIR_i"]["estimate"] <= 0.5 and dQ["CHAIR_i"]["hi"] < 1.0)
        fresh["C2"] = bool(fresh["Q_minus_A"]["recall"]["lo"] > 0)
        entry["fresh"] = fresh
        result["models"][model] = entry
        print(f"{model} fresh: base recall {fresh['base']['recall']:.1f} CHAIR_i {fresh['base']['CHAIR_i']:.2f}; "
              f"Q {dQ['recall']['estimate']:+.1f} [{dQ['recall']['lo']:+.1f},{dQ['recall']['hi']:+.1f}] recall, "
              f"{dQ['CHAIR_i']['estimate']:+.2f} [{dQ['CHAIR_i']['lo']:+.2f},{dQ['CHAIR_i']['hi']:+.2f}] CHAIR_i; "
              f"Q-A recall {fresh['Q_minus_A']['recall']['estimate']:+.1f} "
              f"[{fresh['Q_minus_A']['recall']['lo']:+.1f},{fresh['Q_minus_A']['recall']['hi']:+.1f}]; "
              f"C1 {fresh['C1']} C2 {fresh['C2']} C3 {fresh['C3']} C4 {fresh['C4']}", flush=True)
    tested = [m for m, e in result["models"].items() if "fresh" in e]
    result["summary"] = {"tested": tested, "C1_models": [m for m in tested if result["models"][m]["fresh"]["C1"]],
                         "C2_models": [m for m in tested if result["models"][m]["fresh"]["C2"]],
                         "C3_models": [m for m in tested if result["models"][m]["fresh"]["C3"]],
                         "C4_models": [m for m in tested if result["models"][m]["fresh"]["C4"]]}
    if len(tested) == 4:
        result["summary"]["method_claimed"] = len(result["summary"]["C1_models"]) >= 3
        result["summary"]["hidden_state_better_verifier"] = len(result["summary"]["C2_models"]) >= 3
        result["summary"]["prune_add_equal_rate"] = len(result["summary"]["C3_models"]) >= 3
        result["summary"]["prune_add_fewer_omissions_and_hallucinations"] = len(result["summary"]["C4_models"]) >= 3
    name = "completion_calibration.json" if args.calibration_only else "completion.json"
    write_json(ROOT / "outputs/omission" / name, result)
    if examples:
        write_json(ROOT / "outputs/omission/completion_examples.json", examples)
    print(json.dumps(result["summary"]), flush=True)
    print("OM_COMPLETE_DONE", flush=True)


if __name__ == "__main__":
    main()
