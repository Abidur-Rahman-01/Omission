"""Restoration in SmolVLM and Idefics3-8B (spec docs/superpowers/specs/2026-12-29-restoration-architectures.md).

    om_arch.py check   --model M            CPU: geometry against the real processor
    om_arch.py margins --model M --split S  GPU: unedited margins, seeded image order, stopping on the number of misses
    om_arch.py plan    --model M --split S  CPU: question plan for om_restore_gpu.py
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image, ImageDraw

SEED, STOP = 17, {"dev": 120, "test": 500}
BASE = ROOT / "outputs/omission/restore"


def dataset(split):
    """Rows by image in the seeded order; dev: unique POPE questions with RePOPE labels, as in the token-sufficiency plan."""
    from fcct.io import read_jsonl
    from fcct.rb_data import question_object
    rows, seen = [], set()
    names = ("pope",) if split == "dev" else ("fresh", "fresh2")
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8")) if split == "dev" else None
    for name in names:
        for r in read_jsonl(ROOT / f"data/fcct/{name}.jsonl"):
            obj = question_object(r)
            label = r["label"] if repope is None else repope.get(r["sample_id"])
            if label not in ("yes", "no") or (r["image_id"], obj) in seen:
                continue
            seen.add((r["image_id"], obj))
            rows.append({**r, "object": obj, "label": label, "source": name})
    by = defaultdict(list)
    for r in rows:
        by[r["image_id"]].append(r)
    images = sorted(by)
    return [(i, by[i]) for i in np.random.default_rng(SEED).permutation(images).tolist()]


def coco():
    from om_geometry import coco_boxes
    inst = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    ids, boxes = coco_boxes(inst)
    return ids, boxes, {i["id"]: (i["width"], i["height"]) for i in inst["images"]}


def check(model, n=150):
    from fcct.idefics3 import Geometry, prepare
    g = Geometry(model)
    rng, worst = np.random.default_rng(SEED), 1.0
    images = dataset("dev")[:n // 2] + dataset("test")[:n // 2]
    for _, rows in images:
        with Image.open(ROOT / "data/fcct" / rows[0]["image"]) as im:
            image = im.convert("RGB")
        w, h = image.size
        bw, bh = int(rng.integers(w // 12, w // 2)), int(rng.integers(h // 12, h // 2))
        x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        grids, (cols, r_) = g.grids((w, h), [[x, y, bw, bh]])
        batch = prepare(g.processor, image, "Is there a cat in the image?")
        if int((batch["input_ids"][0] == g.image_token).sum()) != sum(a.size for a in grids):
            raise ValueError(f"{rows[0]['image']}: token count differs")
        paint = Image.new("RGB", (w, h))
        ImageDraw.Draw(paint).rectangle([x, y, x + bw - 1, y + bh - 1], fill="white")
        pixels = prepare(g.processor, paint, "x")["pixel_values"][0].mean(1).numpy()
        k, cell = grids[0].shape[0], g.patch * g.shuffle
        real = np.stack([(p[:k * cell, :k * cell].reshape(k, cell, k, cell) > 0).any((1, 3)) for p in pixels])
        mine = np.stack(grids)
        if real.shape != mine.shape:
            raise ValueError(f"{real.shape} {mine.shape}")
        worst = min(worst, (real & mine).sum() / max(1, (real | mine).sum()))
    print(f"{model}: {len(images)} images, token counts equal, painted-box cell IoU worst {worst:.3f}, cells/frame {k * k}", flush=True)
    if worst < 0.75:
        raise SystemExit("GEOMETRY_FAIL")


def margins(model, split, limit):
    from fcct.experiment import deterministic
    from fcct.idefics3 import Idefics3VLM
    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    path = BASE / model / f"{split}_margins.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    got = {r["sample_id"]: r["margin"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}
    vlm, misses, count, start = Idefics3VLM(model), 0, 0, time.time()
    with path.open("a", encoding="utf-8") as sink:
        for n, (_, rows) in enumerate(dataset(split)):
            if misses >= STOP[split] or (limit and n >= limit):
                break
            with Image.open(ROOT / "data/fcct" / rows[0]["image"]) as im:
                image = im.convert("RGB")
            for r in rows:
                if r["sample_id"] not in got:
                    got[r["sample_id"]] = vlm.margin(vlm.prepare(image, r["question"] + study["prompt_suffix"]))
                    sink.write(json.dumps({"sample_id": r["sample_id"], "margin": got[r["sample_id"]]}) + "\n")
                    count += 1
                misses += r["label"] == "yes" and got[r["sample_id"]] <= 0
            sink.flush()
            if n in (2, 10) or n % 100 == 99:
                print(f"[{model} {split}] {n + 1} images, {misses} misses, {count} forwards in {time.time() - start:.0f}s", flush=True)
    print(f"[{model} {split}] {misses} misses\nOM_ARCH_MARGINS_COMPLETE", flush=True)


def plan(model, split):
    from fcct.idefics3 import Geometry
    from fcct.io import sha256, write_json
    from om_w1_plan import bin_of
    from om_w1b_plan import shifted_cells
    g, (ids, boxes, sizes) = Geometry(model), coco()
    rng = np.random.default_rng(SEED)
    lines = (BASE / model / f"{split}_margins.jsonl").read_text(encoding="utf-8").splitlines()
    d = {r["sample_id"]: r["margin"] for r in map(json.loads, lines)}
    by_image = defaultdict(list)
    for (i, c), b in boxes.items():
        by_image[i].append((c, b))
    flat = lambda grids: np.flatnonzero(np.concatenate([a.reshape(-1) for a in grids]))
    images = [(i, rows) for i, rows in dataset(split) if all(r["sample_id"] in d for r in rows)]
    neg = {i: [r for r in rows if r["label"] == "no"] for i, rows in images}
    used, out, dropped = defaultdict(int), [], {"no_shift": 0, "no_absent": 0, "no_matched_hit": 0, "no_box": 0}
    fpr = float(np.mean([d[r["sample_id"]] > 0 for v in neg.values() for r in v]))
    pos = []
    for i, rows in images:
        for r in rows:
            if r["label"] == "yes":
                if (i, ids[r["object"]]) not in boxes:
                    dropped["no_box"] += 1
                    continue
                grids, layout = g.grids(sizes[i], boxes[(i, ids[r["object"]])])
                pos.append((r, grids, layout))
    pools = defaultdict(list)
    for p in pos:
        if d[p[0]["sample_id"]] > 0:
            pools[bin_of(len(flat(p[1])))].append(p)
    for b in pools:
        rng.shuffle(pools[b])

    def place(p, role, matched=None):
        r, grids, layout = p
        i, own = r["image_id"], flat(grids)
        if not neg[i]:
            dropped["no_absent"] += 1
            return False
        shift = shifted_cells("internvl", grids, rng, layout)
        if shift is None:
            dropped["no_shift"] += 1
            return False
        total, cands = sum(a.size for a in grids), []
        for c, b in by_image[i]:
            cells = sorted(set(flat(g.grids(sizes[i], b)[0]).tolist()) - set(own.tolist())) if c != ids[r["object"]] else []
            if cells:
                cands.append((abs(np.log(len(cells) / len(own))), c, cells))
        best = min(cands) if cands else None
        shared = {"image": r["image"], "image_id": i, "source": r["source"], "total_tokens": total, "k": len(own),
                  "cells": own.tolist(), "shift_cells": shift.tolist(),
                  "rand_cells": np.sort(rng.choice(np.setdiff1d(np.arange(total), own), len(own), replace=False)).tolist(),
                  "other_cells": best[2] if best else None, "other_category": best[1] if best else None}
        n = neg[i][used[i] % len(neg[i])]
        used[i] += 1
        out.append({"sample_id": r["sample_id"], "question": r["question"], "role": role, "object": r["object"],
                    "saved_margin": d[r["sample_id"]], "matched_to": matched, **shared})
        out.append({"sample_id": n["sample_id"], "question": n["question"], "role": "negative", "object": n["object"],
                    "saved_margin": d[n["sample_id"]], "paired_with": r["sample_id"], **shared})
        return True

    for p in pos:
        if d[p[0]["sample_id"]] > 0 or not place(p, "miss"):
            continue
        pool = pools[bin_of(len(flat(p[1])))]
        found = False
        while pool and not found:
            found = place(pool.pop(), "hit", p[0]["sample_id"])
        dropped["no_matched_hit"] += not found
    path = BASE / model / f"{split}_plan.json"
    write_json(path, {"model": model, "split": split, "config": "base", "answer_fpr": fpr, "seed": SEED, "dropped": dropped,
                      "images_scored": len(images), "questions": out})
    print(f"{model} {split}:", {r: sum(q["role"] == r for q in out) for r in ("miss", "hit", "negative")}, f"images scored {len(images)}, "
          f"FPR {100 * fpr:.1f}%, dropped {dropped}, sha256 {sha256(path)}\nOM_ARCH_PLAN_COMPLETE", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["check", "margins", "plan"])
    a.add_argument("--model", required=True, choices=["smolvlm", "idefics3"])
    a.add_argument("--split", choices=["dev", "test"])
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    check(a.model) if a.stage == "check" else margins(a.model, a.split, a.limit) if a.stage == "margins" else plan(a.model, a.split)
