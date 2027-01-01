"""O1/O2 (object removed) and X1/X2 (context added back) on A1's misses. Spec: docs/superpowers/specs/2026-12-30-review-response.md.

    .venv/Scripts/python.exe -u scripts/om_controls.py plan --split dev|test --model m      (CPU)
    .venv/Scripts/python.exe -u scripts/om_controls.py gpu  --split dev|test --model m [--limit n]
    .venv/Scripts/python.exe -u scripts/om_controls.py eval --split dev|test                (-> outputs/omission/controls_<split>.json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MODELS = ("llava", "qwen", "qwen7b", "internvl")
BASE, OUT = ROOT / "outputs/omission/restore", ROOT / "outputs/omission/controls"
SHARES, ORDERS, SEED, B = (25, 50, 75), ("rnd", "near"), 47, 2000
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
key = lambda q: (q["sample_id"], q["role"], q.get("paired_with"))


# --- pictures -------------------------------------------------------------------------------------
def object_mask(size, polygons):
    """Polygons of all instances, widened by 2% of the longer side."""
    m = Image.new("L", size, 0)
    for poly in polygons:
        if len(poly) >= 6:
            ImageDraw.Draw(m).polygon([tuple(p) for p in np.reshape(poly, (-1, 2))], fill=255, outline=255)
    return np.asarray(m.filter(ImageFilter.MaxFilter(2 * round(0.02 * max(size)) + 1))) > 0


def move_mask(mask, rng, tries=2000):
    """(dy, dx) taking the mask to a place inside the picture that does not touch it, or None."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    for _ in range(tries):
        dy, dx = int(rng.integers(-ys.min(), H - ys.max())), int(rng.integers(-xs.min(), W - xs.max()))
        if not mask[ys + dy, xs + dx].any():
            return dy, dx
    return None


def shift(mask, by):
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    out[ys + by[0], xs + by[1]] = True
    return out


def laplace_fill(image, mask, sweeps=60):
    """Smooth fill of ``mask`` from its border: coarse to fine relaxation of Laplace's equation."""
    x = np.asarray(image.convert("RGB"), np.float32)
    levels = [(x, mask)]
    while min(levels[-1][1].shape) > 8 and levels[-1][1].any():
        a, m = levels[-1]
        h, w = (m.shape[0] + 1) // 2 * 2, (m.shape[1] + 1) // 2 * 2
        a = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1]), (0, 0)), "edge")
        k = ~np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])), "edge")
        s = k.reshape(h // 2, 2, w // 2, 2).sum((1, 3))
        v = (a * k[..., None]).reshape(h // 2, 2, w // 2, 2, 3).sum((1, 3)) / np.maximum(s, 1)[..., None]
        levels.append((v, s == 0))
    known = ~levels[-1][1]
    fill = np.where(known[..., None], levels[-1][0], levels[-1][0][known].mean(0) if known.any() else x.mean((0, 1)))
    for a, m in reversed(levels):
        if fill.shape != a.shape:
            fill = np.repeat(np.repeat(fill, 2, 0), 2, 1)[:a.shape[0], :a.shape[1]]
        y = np.where(m[..., None], fill, a)
        for _ in range(sweeps if m.any() else 0):
            p = np.pad(y, ((1, 1), (1, 1), (0, 0)), "edge")
            y = np.where(m[..., None], (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, a)
        fill = y
    return Image.fromarray(np.clip(fill, 0, 255).round().astype(np.uint8))


def pictures(q):
    """{"removed": object gone, "moved": same patch elsewhere}."""
    with Image.open(ROOT / "data/fcct" / q["image"]) as f:
        image = f.convert("RGB")
    m = object_mask(image.size, q["polygons"])
    return {"removed": laplace_fill(image, m), "moved": laplace_fill(image, shift(m, q["patch_shift"]))}


# --- plan -----------------------------------------------------------------------------------------
def near_order(cells, total, reach, rng):
    """All other cells, nearest first: by the first widening of the object's boxes that covers them, then at random."""
    rest = np.setdiff1d(np.arange(total), cells)
    first = np.full(total, len(reach))
    for step in range(len(reach) - 1, -1, -1):
        first[reach[step]] = step
    r = rng.permutation(rest)
    return r[np.argsort(first[r], kind="stable")]


def plan(model, split):
    from transformers import AutoProcessor
    from fcct.io import sha256, write_json
    from fcct.om_views import EARLIER
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes
    from om_w1b_plan import target_grids
    inst = read(ROOT / "data/fcct/sources/instances_val2014.json")
    ids, boxes = coco_boxes(inst)
    size, ann = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}, defaultdict(list)
    for a in inst["annotations"]:
        ann[a["image_id"], a["category_id"]].append(a)
    processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"], local_files_only=True).image_processor
    qs = read(BASE / model / f"{split}_plan.json")["questions"]
    out, dropped = [], {"crowd": 0, "no_room": 0}
    for p, n in zip(qs[::2], qs[1::2]):
        if p["role"] != "miss":
            continue
        assert n["paired_with"] == p["sample_id"] and n["cells"] == p["cells"]
        rng = np.random.default_rng([SEED, p["image_id"], ids[p["object"]]])
        W, H = size[p["image_id"]]
        bs, reach = boxes[p["image_id"], ids[p["object"]]], []
        grid = lambda b: np.flatnonzero(np.concatenate([g.reshape(-1) for g in target_grids(model, EARLIER[model], (W, H), b, processor)]))
        for f in np.geomspace(0.02, 1, 12):
            d = f * max(W, H)
            reach.append(grid([[max(x - d, 0), max(y - d, 0), min(x + w + d, W) - max(x - d, 0), min(y + h + d, H) - max(y - d, 0)] for x, y, w, h in bs]))
        total, cells = p["total_tokens"], np.array(p["cells"])
        orders = {"rnd": rng.permutation(np.setdiff1d(np.arange(total), cells)), "near": near_order(cells, total, reach, rng)}
        extra = {f"{o}{s}_cells": sorted(p["cells"] + v[:round(s / 100 * len(v))].tolist()) for o, v in orders.items() for s in SHARES}
        a, room = ann[p["image_id"], ids[p["object"]]], None
        if any(t["iscrowd"] for t in a):
            dropped["crowd"] += 1
        else:
            polygons = [s for t in a for s in t["segmentation"]]
            room = move_mask(object_mask((W, H), polygons), rng)
            dropped["no_room"] += room is None
        fields = ("sample_id", "question", "role", "object", "saved_margin", "image", "image_id", "total_tokens", "k", "cells")
        out.append({**{f: p[f] for f in fields}, **extra, "polygons": polygons if room else None, "patch_shift": room})
        out.append({**{f: n[f] for f in fields}, **extra, "paired_with": p["sample_id"]})
    (OUT / model).mkdir(parents=True, exist_ok=True)
    path = OUT / model / f"{split}_plan.json"
    write_json(path, {"questions": out, "dropped_from_O1": dropped})
    print(f"{model} {split}: misses {len(out) // 2}, O1 items {sum(bool(q.get('patch_shift')) for q in out)}, dropped {dropped}, sha256 {sha256(path)}", flush=True)


# --- forwards -------------------------------------------------------------------------------------
def gpu(model, split, limit):
    from fcct.experiment import deterministic
    from fcct.om_restore import Restorer
    from fcct.vlm import load_backend
    from om_restore_gpu import MAX_TOKENS
    study = read(ROOT / "configs/rethink.json")
    deterministic(study["seed"])
    alpha = read(BASE / "alpha.json")["alpha"][model]
    qs, path = read(OUT / model / f"{split}_plan.json")["questions"], OUT / model / f"{split}_results{'_limit' if limit else ''}.jsonl"
    if limit:
        qs = qs[:limit]
        path.unlink(missing_ok=True)
    done = {key(json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    runner, start, n, worst = Restorer(load_backend(model, ROOT), MAX_TOKENS[model]), time.time(), 0, 0.0
    context = ["sham", "read_only:own"] + [f"read_only:{o}{s}" for o in ORDERS for s in SHARES]
    with path.open("a", encoding="utf-8") as sink:
        for q in qs:
            if key(q) in done:
                continue
            with Image.open(ROOT / "data/fcct" / q["image"]) as f:
                views = {"original": (f.convert("RGB"), context)}
            if q.get("patch_shift"):
                views |= {k: (v, ["sham", f"boost:own:x{alpha}", "isolate:own"]) for k, v in pictures(q).items()}
            margins = {}
            for view, (image, names) in views.items():
                res = runner.run(runner.backend.prepare(image, q["question"] + study["prompt_suffix"]), q, names)
                margins |= {f"{view}|{name.replace(f':x{alpha}', '')}": round(v[0], 4) for name, v in res.items()}
            worst, n = max(worst, abs(margins["original|sham"] - q["saved_margin"])), n + 1
            sink.write(json.dumps({"sample_id": q["sample_id"], "role": q["role"], "paired_with": q.get("paired_with"), "margins": margins}) + "\n")
            sink.flush()
            if n in (4, 20) or n % 100 == 0:
                print(f"[{model} {split}] {n + len(done)}/{len(qs)} in {time.time() - start:.0f}s, sham-saved worst {worst:.3f}", flush=True)
    print("OM_CONTROLS_COMPLETE", flush=True)


# --- scores ---------------------------------------------------------------------------------------
def share_above(x, neg, sham_neg, unedited):
    """% of x above the threshold that passes no more absent questions than the unedited model does (0 for the unedited pass)."""
    if unedited:
        return 100 * float((x > 0).mean())
    allowed, ranked = int(np.floor((sham_neg > 0).mean() * len(neg) + 1e-9)), np.sort(neg)[::-1]
    return 100 * float((x > (ranked[allowed] if allowed < len(ranked) else -np.inf)).mean())


def score(P, N, a1, usable, image):
    """P, N: {condition: margins} of misses and their absent questions; a1: the same from A1 for the two edits on the original picture."""
    from fcct.rb_metrics import cluster_bootstrap
    alln, o = np.arange(len(image)), np.flatnonzero(usable)
    names = {0: "read_only:own", **{s: f"read_only:rnd{s}" for s in SHARES}, 100: "sham"}
    rec = lambda c, i: share_above(P[f"original|{c}"][i], N[f"original|{c}"][i], N["original|sham"][i], c == "sham")
    obj = lambda view, c, i: share_above(P[f"{view}|{c}"][i], a1[c][i], a1["sham"][i], c == "sham")

    def boot(f, idx):
        draws = []  # the bootstrap draws in order, then the full sample
        e = cluster_bootstrap(lambda i: draws.append(f(idx[i])) or draws[-1], image[idx], n=B, seed=17)
        v = np.array(draws[:-1])
        return e | {"p": float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}
    f = np.array(list(names))

    def slope(i):
        y = np.array([rec(c, i) for c in names.values()])
        return 100 * float(np.polyfit(f, y, 1)[0])  # points per 100% of the context
    out = {"n": len(image), "n_O1": len(o),
           "O1": boot(lambda i: obj("moved", "boost:own", i) - obj("removed", "boost:own", i), o),
           "O2": boot(lambda i: obj("moved", "isolate:own", i) - obj("removed", "isolate:own", i), o),
           "pictures": {f"{v}|{c}": boot(lambda i, v=v, c=c: obj(v, c, i), o) for v in ("moved", "removed") for c in ("sham", "boost:own", "isolate:own")},
           "X1": boot(lambda i: rec(names[0], i) - rec(names[50], i), alln), "X2": boot(slope, alln),
           "context": {c: boot(lambda i, c=c: rec(c, i), alln) for c in [*names.values(), *(f"read_only:near{s}" for s in SHARES)]},
           "near_minus_random": {str(s): boot(lambda i, s=s: rec(f"read_only:near{s}", i) - rec(f"read_only:rnd{s}", i), alln) for s in SHARES}}
    out["O1"]["holds"] = bool(out["O1"]["lo"] > 0 and out["O1"]["estimate"] >= 10)
    out["O2"]["holds"], out["X1"]["holds"], out["X2"]["holds"] = bool(out["O2"]["lo"] > 0), bool(out["X1"]["lo"] > 0), bool(out["X2"]["hi"] < 0)
    return out


def load(model, split):
    qs = read(OUT / model / f"{split}_plan.json")["questions"]
    lines = lambda p: {key(r): r["margins"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    got, old, alpha = lines(OUT / model / f"{split}_results.jsonl"), lines(BASE / model / f"{split}_results.jsonl"), read(BASE / "alpha.json")["alpha"][model]
    if any(key(q) not in got for q in qs):
        return None
    pos, neg = [got[key(q)] for q in qs[::2]], [got[key(q)] for q in qs[1::2]]
    usable = np.array([bool(q["patch_shift"]) for q in qs[::2]])
    P = {c: np.array([r.get(c, np.nan) for r in pos], float) for c in max(pos, key=len)}
    N = {c: np.array([r[c] for r in neg], float) for c in neg[0]}
    a1 = {c: np.array([old[key(q)][c if c != "boost:own" else f"boost:own:x{alpha}"] for q in qs[1::2]], float) for c in ("sham", "boost:own", "isolate:own")}
    return P, N, a1, usable, np.array([str(q["image_id"]) for q in qs[::2]])


def evaluate(split):
    from fcct.io import write_json
    from om_w1_eval import holm
    out = {}
    show = lambda e: f"{e['estimate']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]"
    for m in MODELS:
        d = load(m, split)
        if d is None:
            print(m, "incomplete", flush=True)
            continue
        e = out[m] = score(*d)
        print(m, "n", e["n"], e["n_O1"], *(f"| {r} {show(e[r])} {e[r]['holds']}" for r in ("O1", "O2", "X1", "X2")), flush=True)
        print("   pictures", {k: round(v["estimate"], 1) for k, v in e["pictures"].items()}, "\n   context", {k: round(v["estimate"], 1) for k, v in e["context"].items()}, flush=True)
    for rule in ("O1", "O2", "X1", "X2"):  # Holm over models
        for m, p in holm({m: e[rule]["p"] for m, e in out.items()}).items():
            out[m][rule]["p_holm"] = p
            out[m][rule]["holds"] = out[m][rule]["holds"] and p < 0.05
        print(rule, {m: (round(e[rule]["p_holm"], 4), e[rule]["holds"]) for m, e in out.items()}, flush=True)
    write_json(ROOT / f"outputs/omission/controls_{split}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "gpu", "eval"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    plan(a.model, a.split) if a.stage == "plan" else gpu(a.model, a.split, a.limit) if a.stage == "gpu" else evaluate(a.split)
