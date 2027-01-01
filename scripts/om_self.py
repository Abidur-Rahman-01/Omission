"""Self-located attention boost (spec docs/superpowers/specs/2026-12-29-self-located-boost.md).

    .venv/Scripts/python.exe -u scripts/om_self.py data | plan                          (CPU)
    .venv/Scripts/python.exe -u scripts/om_self.py gpu --model qwen --split dev|test|amber
    .venv/Scripts/python.exe -u scripts/om_self.py choose                               (dev -> settings.json)
    .venv/Scripts/python.exe -u scripts/om_self.py eval
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

MODELS = ("llava", "qwen", "qwen7b", "internvl")
MAPS, SHARES, ALPHAS, UNIFORM, TYPES = ("grad", "lens"), (0.01, 0.04), (4, 16, 64), (2, 4, 16, 64), ("boosted", "mean")
SEED, N_TEST, N_DEV, N_AMBER = 61, 500, 250, 250
TOLERANCE = {"llava": 0.05, "qwen": 0.30, "qwen7b": 1.0, "internvl": 1.0}
DATA, OUT = ROOT / "data/fcct", ROOT / "outputs/omission/self"
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()] if Path(p).exists() else []


def data():
    from fcct.io import read_jsonl, write_json, write_jsonl
    from fcct.rb_data import coco_index, object_area, pope_style_questions
    from readback_data import POSITIVES, fetch_image
    index = coco_index(read(DATA / "sources/instances_val2014.json"))
    used = set()
    for path in DATA.glob("*.jsonl"):
        if path.name != "fresh4.jsonl":
            used |= {r["image_id"] for r in read_jsonl(path) if "COCO_val2014" in str(r.get("image"))}
    vqa, synth = read(ROOT / "outputs/omission/vqa/questions.json"), read(ROOT / "outputs/omission/synth/plan.json")
    used |= {r["image_id"] for s in ("dev", "test") for r in vqa[s]} | {r[k] for s in ("dev", "test") for r in synth[s] for k in ("object_id", "background_id")}
    candidates = sorted(i for i, cats in index["present"].items() if len(cats) >= POSITIVES and i not in used)
    chosen = sorted(random.Random(SEED).sample(candidates, N_TEST))
    with ThreadPoolExecutor(8) as pool:
        meta = {i: (path, digest) for i, path, digest in pool.map(fetch_image, chosen)}
    pope = {r["image_id"] for r in read_jsonl(DATA / "pope.jsonl")}
    rows = pope_style_questions(chosen, index, pope, POSITIVES, SEED, meta, "f4")
    assert not {r["image_id"] for r in rows} & used and len({r["sample_id"] for r in rows}) == len(rows)
    write_jsonl(DATA / "fresh4.jsonl", rows)
    write_json(DATA / "fresh4_areas.json", object_area(rows, index))
    print(len(candidates), "candidates", len(rows), "questions", Counter(r["split"] for r in rows), flush=True)


def plan():
    from fcct.io import sha256, write_json
    from fcct.rb_data import question_object
    for split, file, n in (("dev", "val", N_DEV), ("test", "fresh4", N_TEST), ("amber", "amber_exist", N_AMBER)):
        rows = lines(DATA / f"{file}.jsonl")
        images = sorted({r["image_id"] for r in rows})
        keep = set(random.Random(SEED).sample(images, n))
        groups = {}
        for r in rows:
            if r["image_id"] in keep:
                groups.setdefault(r["image_id"], []).append(
                    {k: r[k] for k in ("sample_id", "image_id", "image", "label", "split", "question")} | {"object": r.get("object") or question_object(r)})
        groups = [g for _, g in sorted(groups.items()) if len(g) > 1]  # swap needs a second question
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / f"{split}_plan.json", groups)
        flat = [q for g in groups for q in g]
        print(split, len(groups), "images", len(flat), "questions", Counter(q["split"] + ":" + q["label"] for q in flat), sha256(OUT / f"{split}_plan.json"), flush=True)


def boxes_on_cells(model):
    """f(question) -> boolean mask of the object's cells (feature order), or None without COCO boxes."""
    from transformers import AutoProcessor
    from fcct.om_views import EARLIER
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes
    from om_w1b_plan import target_grids
    inst = read(DATA / "sources/instances_val2014.json")
    ids = {c["name"]: c["id"] for c in inst["categories"]}
    _, boxes = coco_boxes(inst)
    size = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}
    processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"], local_files_only=True).image_processor

    def f(q):
        b = boxes.get((q["image_id"], ids.get(q["object"]))) if "COCO_val2014" in q["image"] and q["label"] == "yes" else None
        return None if not b else np.concatenate([g.reshape(-1) for g in target_grids(model, EARLIER[model], size[q["image_id"]], b, processor)])
    return f


def gpu(model, split, limit=None):
    import torch
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.om_self import SelfLocator, top_cells, word_ids
    from fcct.vlm import load_backend
    from om_restore_gpu import MAX_TOKENS
    deterministic(17)
    suffix = read(ROOT / "configs/rethink.json")["prompt_suffix"]
    groups, path = read(OUT / f"{split}_plan.json"), OUT / f"{split}_{model}{'_limit' if limit else ''}.jsonl"
    if limit:
        groups = groups[:limit]
        path.unlink(missing_ok=True)
    s = None if split == "dev" else read(OUT / "settings.json")
    done = {r["sample_id"] for r in lines(path)}
    backend, cells_of = load_backend(model, ROOT), boxes_on_cells(model)
    runner, start, n, worst = SelfLocator(backend, MAX_TOKENS[model]), time.time(), 0, 0.0
    with path.open("a", encoding="utf-8") as sink:
        for g in groups:
            if all(q["sample_id"] in done for q in g):
                continue
            with Image.open(DATA / g[0]["image"]) as source:
                image = source.convert("RGB")
            states, maps, plain = [], [], []
            for q in g:
                batch = backend.prepare(image, q["question"] + suffix)
                with torch.inference_mode():
                    z = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                plain.append(float(torch.logsumexp(z[backend.yes_ids], 0) - torch.logsumexp(z[backend.no_ids], 0)))
                states.append(runner.prepare(batch))
                maps.append(runner.locate(states[-1], word_ids(backend.processor.tokenizer, q["object"])))
            for j, q in enumerate(g):
                if q["sample_id"] in done:
                    continue
                total, own = len(maps[j]["grad"]), cells_of(q)
                if own is not None and len(own) != total:
                    raise ValueError(f"{q['sample_id']}: {len(own)} cells, {total} tokens")
                every = list(range(total))
                if s is None:
                    picked = {(m, r): top_cells(maps[j][m], r) for m in MAPS for r in SHARES}
                    jobs = {"sham": (None, None), **{f"self:{m}:{r}:x{a}": (c, a) for (m, r), c in picked.items() for a in ALPHAS},
                            **{f"uniform:x{a}": (every, a) for a in UNIFORM}}
                else:
                    m, r, a = s["map"], s["share"], s["alpha"][model]
                    picked = {(m, r): top_cells(maps[j][m], r)}
                    other = top_cells(maps[(j + 1) % len(g)][m], r)
                    rand = sorted(np.random.default_rng([SEED, int(q["image_id"]), j]).choice(total, len(picked[m, r]), replace=False).tolist())
                    jobs = {"sham": (None, None), "self": (picked[m, r], a), "swap": (other, a), "rand": (rand, a), "uniform": (every, s["uniform"][model]["alpha"])}
                margins = runner.boost(states[j], jobs)
                worst = max(worst, abs(margins["sham"] - plain[j]))
                hit = None if own is None else {f"{m}:{r}": float(own[c].mean()) for (m, r), c in picked.items()} | {"chance": float(own.mean())}
                sink.write(json.dumps({"sample_id": q["sample_id"], "plain": round(plain[j], 4), "margins": {k: round(v, 4) for k, v in margins.items()},
                                       "on_object": hit}) + "\n")
            if limit:  # first-order check of the gradient map on the real model
                step = runner.boost(states[0], {"up": (list(range(len(maps[0]["grad"]))), 1.3), "down": (list(range(len(maps[0]["grad"]))), 1 / 1.3)})
                print(f"gradient predicts {2 * np.log(1.3) * float(maps[0]['grad'].sum()):+.3f}, edit gives {step['up'] - step['down']:+.3f}; "
                      f"locate margin {maps[0]['margin']:+.3f}, plain {plain[0]:+.3f}", flush=True)
            sink.flush()
            n += 1
            if n in (2, 10) or n % 25 == 0:
                print(f"[{model} {split}] {n}/{len(groups)} images in {time.time() - start:.0f}s, sham-plain worst {worst:.3f}, "
                      f"peak {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB", flush=True)
    print("OM_SELF_COMPLETE", flush=True)


def load(model, split):
    """Labels, groups, splits and margins of one split, or None if incomplete."""
    qs = [q for g in read(OUT / f"{split}_plan.json") for q in g]
    got = {r["sample_id"]: r for r in lines(OUT / f"{split}_{model}.jsonl")}
    if any(q["sample_id"] not in got for q in qs):
        print(f"{model} {split}: incomplete ({len(got)}/{len(qs)})", flush=True)
        return None
    rows = [got[q["sample_id"]] for q in qs]
    return {"q": qs, "y": np.array([q["label"] == "yes" for q in qs]), "g": np.array([str(q["image_id"]) for q in qs]),
            "kind": np.array([q["split"] for q in qs]), "plain": np.array([r["plain"] for r in rows]), "on": [r["on_object"] for r in rows],
            "m": {k: np.array([r["margins"][k] for r in rows]) for k in rows[0]["margins"]}}


def score_of(d, name, kind):
    return d["m"][name] if kind == "boosted" else (d["m"][name] + d["m"]["sham"]) / 2


def recall(x, sham, pos, neg):
    """Percent of ``pos`` above the threshold giving ``x`` the unedited model's false-positive rate on ``neg``."""
    from fcct.om_analysis import threshold_at_fpr
    if not pos.any() or not neg.any():
        raise ValueError("empty")
    t = 0.0 if x is sham else threshold_at_fpr(x, neg, float((sham[neg] > 0).mean()))
    return 100 * float((x[pos] > t).mean())


def compare(x, y, sham, pos, neg, group):
    """Recall of x minus recall of y at matched FPR, image-clustered."""
    from fcct.rb_metrics import cluster_bootstrap
    draws = []

    def stat(i):
        s = sham[i]
        a, b = (recall(s if v is sham else v[i], s, pos[i], neg[i]) for v in (x, y))
        draws.append(a - b)
        return a - b
    e = cluster_bootstrap(stat, group, n=2000, seed=17)
    v = np.array(draws[:-1])
    return {k: e[k] for k in ("estimate", "lo", "hi")} | {"p": float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}


def choose():
    from fcct.io import write_json
    D = {m: load(m, "dev") for m in MODELS}
    if any(d is None for d in D.values()):
        sys.exit("SELF_FAIL dev incomplete")
    def gain(m, name, t):
        d = D[m]
        return recall(score_of(d, name, t), d["m"]["sham"], d["y"], ~d["y"]) - recall(d["m"]["sham"], d["m"]["sham"], d["y"], ~d["y"])
    table = {}
    for mp in MAPS:
        for r in SHARES:
            for t in TYPES:
                best = {m: max(ALPHAS, key=lambda a: (gain(m, f"self:{mp}:{r}:x{a}", t), -a)) for m in MODELS}
                table[mp, r, t] = (best, {m: gain(m, f"self:{mp}:{r}:x{best[m]}", t) for m in MODELS})
    key = max(table, key=lambda k: np.mean(list(table[k][1].values())))
    uniform = {m: max(((a, t) for a in UNIFORM for t in TYPES), key=lambda c: gain(m, f"uniform:x{c[0]}", c[1])) for m in MODELS}
    s = {"map": key[0], "share": key[1], "type": key[2], "alpha": table[key][0], "dev_gain": table[key][1],
         "uniform": {m: {"alpha": a, "type": t, "dev_gain": gain(m, f"uniform:x{a}", t)} for m, (a, t) in uniform.items()},
         "all": {f"{a}|{b}|{c}": v[1] for (a, b, c), v in table.items()}}
    s["run_test"] = sum(v > 0 for v in s["dev_gain"].values()) >= 2
    write_json(OUT / "settings.json", s)
    print(json.dumps(s, indent=1), flush=True)


def evaluate():
    from fcct.io import write_json
    from fcct.rb_metrics import auroc
    from om_w1_eval import holm
    s, areas, result = read(OUT / "settings.json"), read(DATA / "fresh4_areas.json"), {}
    for m in MODELS:
        d = load(m, "test")
        if d is None:
            continue
        sham, y, neg = d["m"]["sham"], d["y"], ~d["y"]
        X = {k: score_of(d, k, s["type"]) for k in ("self", "swap", "rand")} | {"uniform": score_of(d, "uniform", s["uniform"][m]["type"])}
        small = np.array([areas.get(q["sample_id"], 1) < 0.05 for q in d["q"]])
        e = {"L0": {"within": float(100 * (abs(sham - d["plain"]) <= TOLERANCE[m]).mean()), "agreement": float(100 * ((sham > 0) == (d["plain"] > 0)).mean())},
             "n": {"present": int(y.sum()), "absent": int(neg.sum())}, "fpr": float(100 * (sham[neg] > 0).mean()),
             "recall": {k: recall(v, sham, y, neg) for k, v in (("unedited", sham), *X.items())},
             "auroc": {k: float(100 * auroc(v, y)) for k, v in (("unedited", sham), *X.items())}}
        for k, ref in (("unedited", sham), ("uniform", X["uniform"]), ("swap", X["swap"]), ("rand", X["rand"])):
            e[f"self_minus_{k}"] = compare(X["self"], ref, sham, y, neg, d["g"])
        hard = d["kind"] == "adversarial"
        e["L3"] = compare(X["self"], sham, sham, y, hard, d["g"])
        e["small"] = compare(X["self"], sham, sham, y & small, neg, d["g"])
        miss = y & (sham <= 0)
        for name, who in (("misses", miss), ("hits", y & (sham > 0))):
            e[f"{name}_read"] = recall(X["self"], sham, who, neg)
            on = [o for o, w in zip(d["on"], who) if w and o and o["chance"] > 0]
            e[f"{name}_on_object"] = {"chosen": 100 * float(np.mean([o[f"{s['map']}:{s['share']}"] for o in on])), "chance": 100 * float(np.mean([o["chance"] for o in on]))}
        a = load(m, "amber")
        if a is not None:
            e["L4"] = compare(score_of(a, "self", s["type"]), a["m"]["sham"], a["m"]["sham"], a["y"], ~a["y"], a["g"])
        e["holds"] = {"L0": min(e["L0"].values()) >= 99, "L1": min(e["self_minus_unedited"]["lo"], e["self_minus_uniform"]["lo"]) > 0,
                      "L2": min(e["self_minus_swap"]["lo"], e["self_minus_rand"]["lo"]) > 0, "L3": e["L3"]["lo"] > 0, "L4": e.get("L4", {"lo": -1})["lo"] > 0}
        result[m] = e
        f = lambda c: f"{c['estimate']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"
        print(m, e["holds"], "recall", {k: round(v, 1) for k, v in e["recall"].items()}, *(f"{k} {f(e[k])}" for k in
              ("self_minus_unedited", "self_minus_uniform", "self_minus_swap", "self_minus_rand", "L3", "small", "L4") if k in e), flush=True)
    for rule, parts in (("L1", ("self_minus_unedited", "self_minus_uniform")), ("L2", ("self_minus_swap", "self_minus_rand")), ("L3", ("L3",)), ("L4", ("L4",))):
        p = {m: max(e[k]["p"] for k in parts) for m, e in result.items() if all(k in e for k in parts)}
        for m, v in holm(p).items():
            result[m].setdefault("p_holm", {})[rule] = v
    write_json(ROOT / "outputs/omission/self.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["data", "plan", "gpu", "choose", "eval"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--split", choices=["dev", "test", "amber"], default="dev")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    {"data": data, "plan": plan, "choose": choose, "eval": evaluate}[a.stage]() if a.stage != "gpu" else gpu(a.model, a.split, a.limit)
