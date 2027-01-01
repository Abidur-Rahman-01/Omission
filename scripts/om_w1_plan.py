"""Question plan for the token-sufficiency test (spec docs/superpowers/specs/2026-12-29-token-sufficiency.md). CPU only.

    .venv/Scripts/python.exe -u scripts/om_w1_plan.py

Reads only data that existed before the test (saved default-configuration margins, the matched encoder probe,
token geometry, COCO boxes). Writes outputs/omission/review/w1/<model>/plan.json with, per question: role (miss /
hit / negative), R4 class, the object's token cells (flat indices over the model's visual tokens, in feature
order), the k random non-object cells for abl_rand, the COCO boxes used for iso_enc, and the pairing.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from PIL import Image

MODELS = ["llava", "qwen", "qwen7b", "internvl"]
SEED = 17
BINS = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 10 ** 9)]


def bin_of(k: int) -> int:
    for b, (lo, hi) in enumerate(BINS):
        if lo <= k < hi:
            return b
    raise ValueError(f"no bin for k={k}")


def object_cells(model, config, size, boxes, processor):
    from fcct.om_views import box_mask, pass_geometry, passes
    mask = box_mask(size, boxes)
    views = passes(model, config, mask)
    if len(views) != 1:
        raise ValueError("default configurations have one pass")
    view, kwargs = views[0]
    geo = pass_geometry(model, view, kwargs, processor)
    flat = np.concatenate([g.reshape(-1) for g in geo["grids"]])
    return np.flatnonzero(flat), int(flat.size)


def main():
    import om_analyze as A
    from transformers import AutoProcessor
    from fcct.io import write_json
    from fcct.om_analysis import threshold_at_fpr, unique_first
    from fcct.om_views import EARLIER
    from fcct.rb_data import question_object
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes

    rows = A.load_rows()
    test = rows["test"]
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    ids = [r["sample_id"] for r in test]
    keep = np.array([i in repope for i in ids])
    y = np.array([repope.get(i) == "yes" for i in ids])
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    allset = unique_first(keys) & keep
    positives, negatives = allset & y, allset & ~y
    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    cat_ids, boxes = coco_boxes(instances)
    sizes = {}
    for r in test:
        if r["image"] not in sizes:
            with Image.open(ROOT / "data/fcct" / r["image"]) as im:
                sizes[r["image"]] = im.size

    for model in MODELS:
        rng = np.random.default_rng(SEED)
        earlier = EARLIER[model]
        processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"],
                                                  local_files_only=True).image_processor
        geometry = json.loads((ROOT / f"outputs/omission/geometry/{model}_{earlier}.json").read_text(encoding="utf-8"))["objects"]
        sel = np.array([p and (i in geometry) for p, i in zip(positives, ids)])
        visible = np.array([geometry[i]["visible"] if s else 0.0 for s, i in zip(sel, ids)])
        tokens = np.array([geometry[i]["tokens"] if s else 0 for s, i in zip(sel, ids)])
        d = A.decision_margin(model, earlier, A.margins(model, earlier, "test", test))
        O = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")["output"]
        fpr = float((O[negatives] > 0).mean())
        npz = np.load(ROOT / "outputs/omission" / model / earlier / "probes/E_matched.npz")
        if list(npz["test_ids"]) != ids:
            raise ValueError("E_matched not aligned")
        E = npz["test"]
        tE = threshold_at_fpr(E, negatives, fpr)
        inview = sel & (visible >= 0.1)
        miss = inview & (d <= 0)
        hit = inview & (d > 0)
        true_miss = sel & (d <= 0)
        r4_class = np.where(E <= tE, "not_encoded", "lost_downstream")

        def cells_for(i):
            r = test[i]
            key = (r["image_id"], cat_ids[question_object(r)])
            b = boxes[key]
            cells, total = object_cells(model, earlier, sizes[r["image"]], b, processor)
            if len(cells) != tokens[i]:
                raise ValueError(f"{model} {ids[i]}: {len(cells)} cells vs geometry {tokens[i]}")
            return cells, total, b

        hits_by_bin = defaultdict(list)
        for i in np.flatnonzero(hit):
            hits_by_bin[bin_of(int(tokens[i]))].append(int(i))
        for b in hits_by_bin:
            rng.shuffle(hits_by_bin[b])
        negs_by_image = defaultdict(list)
        for i in np.flatnonzero(negatives):
            negs_by_image[test[i]["image"]].append(int(i))
        for im in negs_by_image:
            rng.shuffle(negs_by_image[im])
        used_negs = defaultdict(int)

        plan, short = [], 0

        def add_positive(i, role, cls, matched_to=None):
            cells, total, b = cells_for(i)
            others = np.setdiff1d(np.arange(total), cells)
            rand = (np.sort(rng.choice(others, size=len(cells), replace=False))
                    if role == "hit" and len(others) >= len(cells) else None)  # T1 needs k non-object cells
            entry = {"index": int(i), "sample_id": ids[i], "image": test[i]["image"], "image_id": test[i]["image_id"],
                     "question": test[i]["question"], "role": role, "r4_class": cls, "k": int(tokens[i]),
                     "cells": cells.tolist(), "total_tokens": total, "boxes": b, "saved_margin": float(d[i]),
                     "matched_to": matched_to}
            if rand is not None:
                entry["rand_cells"] = rand.tolist()
            plan.append(entry)
            pool = negs_by_image[test[i]["image"]]
            if pool:
                j = pool[used_negs[test[i]["image"]] % len(pool)]
                used_negs[test[i]["image"]] += 1
                plan.append({"index": j, "sample_id": ids[j], "image": test[j]["image"], "image_id": test[j]["image_id"],
                             "question": test[j]["question"], "role": "negative", "r4_class": None, "k": int(tokens[i]),
                             "cells": cells.tolist(), "total_tokens": total, "boxes": b,
                             "saved_margin": float(d[j]), "paired_with": ids[i]})

        for i in np.flatnonzero(miss):
            add_positive(int(i), "miss", str(r4_class[i]))
            pool = hits_by_bin[bin_of(int(tokens[i]))]
            for _ in range(2):
                if not pool:
                    short += 1
                    break
                add_positive(pool.pop(), "hit", None, matched_to=ids[i])
        record = {"model": model, "config": earlier, "answer_fpr": fpr, "E_threshold": float(tE),
                  "n_true_misses": int(true_miss.sum()), "n_out_of_view": int((true_miss & (visible < 0.1)).sum()),
                  "n_inview_misses": int(miss.sum()), "hits_short": short, "seed": SEED, "bins": BINS,
                  "questions": plan}
        out = ROOT / "outputs/omission/review/w1" / model
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "plan.json", record)
        roles = defaultdict(int)
        for q in plan:
            roles[q["role"]] += 1
        print(f"{model}: true misses {record['n_true_misses']} (out of view {record['n_out_of_view']}), in-view "
              f"{record['n_inview_misses']} (not encoded {int((miss & (r4_class == 'not_encoded')).sum())}); "
              f"questions {dict(roles)}; hits short {short}", flush=True)


if __name__ == "__main__":
    main()
