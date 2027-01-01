"""Token count, relative size and detail varied separately (spec docs/superpowers/specs/2026-12-29-synthetic-coverage.md).

    .venv/Scripts/python.exe -u scripts/om_synth.py plan                               (CPU; Amendment 1, plan in synth/v2)
    .venv/Scripts/python.exe -u scripts/om_synth.py gpu --model qwen --split dev|test
    .venv/Scripts/python.exe -u scripts/om_synth.py eval --split dev|test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image, ImageDraw

SEED, SPLITS, PER_CATEGORY = 44, {"dev": 80, "test": 300}, 12  # version 1: seed 43, 40 dev items, no filter
CANVAS, SIZES, DETAILS, ZOOMS = 448, (56, 112, 224), (28, 56), (1, 2)
CELLS = [(z, s, d) for z in ZOOMS for s in SIZES for d in DETAILS]
MODELS = ("qwen", "qwen7b", "internvl")
TOKENS = {"qwen": {1: 256, 2: 1024}, "qwen7b": {1: 256, 2: 1024}, "internvl": {1: 256, 2: 1280}}
FIRST = ROOT / "outputs/omission/synth"  # version 1: stopped on dev, its test items never used
OUT = FIRST / "v2"
MIN_FILL, MAX_ASPECT, MIN_SCORE = 0.4, 2.5, 0.5
name_of = lambda c: f"z{c[0]}_s{c[1]}_d{c[2]}"


def cutout(item, image, d):
    """RGBA cut-out whose long side is d pixels; colour is premultiplied so the old background does not bleed in."""
    mask = Image.new("L", image.size, 0)
    for poly in item["segmentation"]:
        ImageDraw.Draw(mask).polygon([tuple(p) for p in np.reshape(poly, (-1, 2))], fill=255)
    x, y, w, h = item["bbox"]
    box = (int(x), int(y), int(np.ceil(x + w)), int(np.ceil(y + h)))
    rgb, a = np.asarray(image.crop(box), np.float32), np.asarray(mask.crop(box), np.float32) / 255
    layers = [Image.fromarray(v) for v in (*np.moveaxis(rgb * a[..., None], -1, 0), a)]
    return resize(layers, scaled(layers[0].size, d))


def scaled(size, long):
    f = long / max(size)
    return max(1, round(size[0] * f)), max(1, round(size[1] * f))


def resize(layers, size):
    return [v.resize(size, Image.Resampling.BICUBIC) for v in layers]


def compose(item, source, background, s, d):
    """(448-px picture, object mask) with the object at size s and detail d."""
    layers = resize(cutout(item, source, d), scaled(cutout(item, source, d)[0].size, s))
    w, h = layers[0].size
    x = min(max(round(item["center"][0] * CANVAS - w / 2), 0), CANVAS - w)
    y = min(max(round(item["center"][1] * CANVAS - h / 2), 0), CANVAS - h)
    canvas = np.asarray(background, np.float32).copy()
    a = np.clip(np.asarray(layers[3]), 0, 1)[..., None]
    canvas[y:y + h, x:x + w] = np.stack([np.asarray(v) for v in layers[:3]], -1) + (1 - a) * canvas[y:y + h, x:x + w]
    mask = np.zeros((CANVAS, CANVAS), bool)
    mask[y:y + h, x:x + w] = a[..., 0] > 0.5
    return Image.fromarray(np.clip(canvas, 0, 255).round().astype(np.uint8)), mask


def views(item):
    """{cell: (picture, tokens on the object)}; the large canvas is the small one enlarged exactly twice."""
    with Image.open(ROOT / "data/fcct" / item["object_image"]) as f:
        source = f.convert("RGB")
    with Image.open(ROOT / "data/fcct" / item["background_image"]) as f:
        b = f.convert("RGB")
    m = min(b.size)
    b = b.crop(((b.width - m) // 2, (b.height - m) // 2, (b.width - m) // 2 + m, (b.height - m) // 2 + m)).resize((CANVAS, CANVAS), Image.Resampling.BICUBIC)
    out = {}
    for s in SIZES:
        for d in DETAILS:
            picture, mask = compose(item, source, b, s, d)
            for z in ZOOMS:
                cell = 28 // z
                k = int(mask.reshape(CANVAS // cell, cell, CANVAS // cell, cell).any((1, 3)).sum())
                out[z, s, d] = (picture if z == 1 else picture.resize((2 * CANVAS,) * 2, Image.Resampling.BICUBIC), k)
    return out


class Detector:
    """Grounding DINO over the 80 COCO names on the cut-out alone, at its native detail, on grey (Amendment 1)."""

    def __init__(self, names):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        torch.set_num_threads(8)
        key = "IDEA-Research/grounding-dino-tiny"
        self.processor, self.model = AutoProcessor.from_pretrained(key), AutoModelForZeroShotObjectDetection.from_pretrained(key).eval()
        self.names, self.text, spans, at = names, " . ".join(names) + " .", [], 0
        for n in names:
            spans.append((at, at + len(n)))
            at += len(n) + 3
        offsets = self.processor.tokenizer(self.text, return_offsets_mapping=True)["offset_mapping"]
        self.pieces = [[i for i, (a, b) in enumerate(offsets) if a >= x and b <= y and b > a] for x, y in spans]
        assert all(self.pieces)

    def __call__(self, item, source):
        """(best name, its score)."""
        import torch
        layers = cutout(item, source, min(round(max(item["bbox"][2:])), CANVAS))
        (w, h), side = layers[0].size, 640
        a, canvas = np.clip(np.asarray(layers[3]), 0, 1)[..., None], np.full((side, side, 3), 127.0, np.float32)
        x, y = (side - w) // 2, (side - h) // 2
        canvas[y:y + h, x:x + w] = np.stack([np.asarray(v) for v in layers[:3]], -1) + (1 - a) * 127
        batch = self.processor(images=Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)), text=self.text, return_tensors="pt")
        with torch.inference_mode():
            q = self.model(**batch).logits[0].sigmoid()
        score = [float(q[:, p].mean(1).max()) for p in self.pieces]
        j = int(np.argmax(score))
        return self.names[j], score[j]


def plan():
    from fcct.io import read_jsonl, sha256, write_json
    from readback_data import fetch_image
    inst = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in inst["categories"]}
    size = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}
    used = set()
    for path in (ROOT / "data/fcct").glob("*.jsonl"):
        used |= {r["image_id"] for r in read_jsonl(path) if "COCO_val2014" in str(r.get("image"))}
    vqa = json.loads((ROOT / "outputs/omission/vqa/questions.json").read_text(encoding="utf-8"))
    used |= {r["image_id"] for s in ("dev", "test") for r in vqa[s]}
    for r in sum((v for k, v in json.loads((FIRST / "plan.json").read_text(encoding="utf-8")).items() if k != "seed"), []):
        used |= {r["object_id"], r["background_id"]}
    present, number = defaultdict(set), Counter()
    for a in inst["annotations"]:
        present[a["image_id"]].add(a["category_id"])
        number[a["image_id"], a["category_id"]] += 1
    pool = []
    for a in inst["annotations"]:
        i, c, (x, y, w, h) = a["image_id"], a["category_id"], a["bbox"]
        W, H = size[i]
        if (i in used or a.get("iscrowd") or names[c] == "person" or number[i, c] != 1 or max(w, h) < 112 or a["area"] < MIN_FILL * w * h or max(w, h) > MAX_ASPECT * min(w, h)
                or min(x, y) < 2 or x + w > W - 2 or y + h > H - 2):
            continue
        pool.append(a)
    rng, taken, per, items = np.random.default_rng(SEED), set(), Counter(), []
    detector, seen = Detector([names[k] for k in sorted(names)]), 0
    images = [i for i in sorted(size) if i not in used and present[i]]
    for j in rng.permutation(len(pool)):
        a = pool[j]
        i, c = a["image_id"], a["category_id"]
        if i in taken or per[c] >= PER_CATEGORY:
            continue
        seen += 1
        with Image.open(ROOT / "data/fcct" / fetch_image(i)[1]) as f:
            label, sure = detector(a, f.convert("RGB"))
        if label != names[c] or sure < MIN_SCORE:
            continue
        while True:
            b = images[rng.integers(len(images))]
            if b not in taken and b != i and c not in present[b]:
                break
        absent = int(rng.choice([k for k in sorted(names) if k not in present[i] | present[b]]))
        taken |= {i, b}
        per[c] += 1
        items.append({"item": len(items), "object_id": i, "background_id": b, "category": names[c], "absent": names[absent],
                      "bbox": a["bbox"], "segmentation": a["segmentation"], "center": rng.uniform(0.25, 0.75, 2).round(4).tolist(), "detector": round(sure, 3)})
        if len(items) % 40 == 0:
            print(f"{len(items)} items from {seen} cut-outs", flush=True)
        if len(items) == sum(SPLITS.values()):
            break
    assert len(items) == sum(SPLITS.values()), len(items)
    with ThreadPoolExecutor(8) as p:
        meta = {i: (path, digest) for i, path, digest in p.map(fetch_image, sorted(taken))}
    for r in items:
        for side in ("object", "background"):
            r[f"{side}_image"], r[f"{side}_sha256"] = meta[r[f"{side}_id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "plan.json", {"seed": SEED, "dev": items[:SPLITS["dev"]], "test": items[SPLITS["dev"]:]})
    print("pool", len(pool), "tried", seen, "items", len(items), "categories", len(per), "sha256", sha256(OUT / "plan.json"), flush=True)


def gpu(model, split):
    from fcct.data import QUESTION
    from fcct.experiment import deterministic
    from fcct.om_capture import Capturer
    from fcct.vlm import load_backend
    deterministic(17)
    items = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))[split]
    path = OUT / f"{split}_{model}.jsonl"
    done = {json.loads(l)["item"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    runner, start, n = Capturer(load_backend(model, ROOT), model), time.time(), 0
    kwargs = {"crop_to_patches": True} if model == "internvl" else {}
    with path.open("a", encoding="utf-8") as sink:
        for item in items:
            if item["item"] in done:
                continue
            row = {"item": item["item"], "cells": {}}
            for cell, (picture, k) in views(item).items():
                r = runner.run_view(picture, kwargs, [QUESTION.format(object=item[c]) for c in ("category", "absent")], capture=False, verify=24, cached=not runner.int8)
                if r["n_image_tokens"] != TOKENS[model][cell[0]]:
                    raise ValueError(f"{model} {cell}: {r['n_image_tokens']} tokens")
                row["cells"][name_of(cell)] = {"k": k, "present": r["margins"][0], "absent": r["margins"][1]}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            n += 1
            if n in (2, 10) or n % 50 == 0:
                print(f"[{model} {split}] {n + len(done)}/{len(items)} in {time.time() - start:.0f}s, cached-full diff {runner.max_abs_diff:.3f}", flush=True)
    print("OM_SYNTH_COMPLETE", flush=True)


def contrasts(M):
    """{name: [(plus cell, minus cell)]}: the difference of miss rates each rule averages."""
    return {"S1": [((1, s, d), (2, s, d)) for s in SIZES for d in DETAILS],
            "S2": [((2, s, d), (1, 2 * s, d)) for s in SIZES[:2] for d in DETAILS],
            "S3": [((z, s, 28), (z, s, 56)) for z in ZOOMS for s in SIZES]}[M]


def misses(P, N, zero=False):
    """Miss rate per cell (columns) at 5% false positives in that cell, or at margin 0."""
    return (P <= (0 if zero else np.percentile(N, 95, axis=0))).mean(0)


def bootstrap(P, N, stat, n=2000, seed=17):
    rng, full = np.random.default_rng(seed), stat(P, N)
    v = np.array([stat(P[i], N[i]) for i in (rng.integers(0, len(P), len(P)) for _ in range(n))])
    return {"estimate": float(full), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
            "p": float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))}


def score(P, N):
    at = {c: j for j, c in enumerate(CELLS)}
    diff = lambda pairs, zero=False: lambda p, q: 100 * np.mean([(lambda m: m[at[a]] - m[at[b]])(misses(p, q, zero)) for a, b in pairs])
    m, z = 100 * misses(P, N), 100 * misses(P, N, True)
    out = {"cells": {name_of(c): {"miss": float(m[j]), "miss_at_zero": float(z[j]), "fpr_at_zero": float(100 * (N[:, j] > 0).mean()),
                                  "auroc": float(((P[:, j, None] > N[:, j]) + 0.5 * (P[:, j, None] == N[:, j])).mean())} for c, j in at.items()},
           "S0": {"easiest": float(m[at[2, 224, 56]]), "mean": float(m.mean()), "valid": bool(m[at[2, 224, 56]] <= 20 and 5 <= m.mean() <= 95)}}
    for rule in ("S1", "S2", "S3"):
        e = bootstrap(P, N, diff(contrasts(rule)))
        out[rule] = dict(e, holds=e["lo"] > 0, at_zero=bootstrap(P, N, diff(contrasts(rule), True)),
                         pairs={f"{name_of(a)}-{name_of(b)}": bootstrap(P, N, diff([(a, b)])) for a, b in contrasts(rule)})
    return out


def evaluate(split):
    from fcct.io import write_json
    from om_w1_eval import holm
    items, result = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))[split], {}
    for model in MODELS:
        path = OUT / f"{split}_{model}.jsonl"
        got = {r["item"]: r["cells"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}
        if any(i["item"] not in got for i in items):
            print(f"{model} {split}: incomplete ({len(got)}/{len(items)})", flush=True)
            continue
        P, N = (np.array([[got[i["item"]][name_of(c)][side] for c in CELLS] for i in items]) for side in ("present", "absent"))
        e = result[model] = score(P, N)
        e["tokens"] = {name_of(c): float(np.median([got[i["item"]][name_of(c)]["k"] for i in items])) for c in CELLS}
        f = lambda s: f"{s['estimate']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]"
        print(model, "S0", e["S0"], *(f"{r} {f(e[r])}" for r in ("S1", "S2", "S3")), flush=True)
        print("  miss", {k: round(v["miss"], 1) for k, v in e["cells"].items()}, flush=True)
    for rule in ("S1", "S2", "S3"):
        for m, p in holm({m: result[m][rule]["p"] for m in result}).items():
            result[m][rule]["p_holm"] = p
    write_json(ROOT / f"outputs/omission/synth_{split}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "gpu", "eval"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--split", choices=list(SPLITS), default="dev")
    a = parser.parse_args()
    plan() if a.stage == "plan" else gpu(a.model, a.split) if a.stage == "gpu" else evaluate(a.split)
