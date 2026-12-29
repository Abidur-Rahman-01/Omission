"""Question plans for in-context evidence restoration (spec docs/superpowers/specs/2026-12-29-context-restoration.md). CPU.

    .venv/Scripts/python.exe -u scripts/om_restore_plan.py --split dev   (POPE targets of the token-sufficiency plan)
    .venv/Scripts/python.exe -u scripts/om_restore_plan.py --split test  (fresh + fresh2 images)

Reads saved default-view margins, COCO boxes and token geometry only. Every positive carries four cell sets of the
same image: its own cells; the same footprint translated elsewhere; as many random cells off the object; another
annotated object's cells (nearest coverage, target cells removed). Each is followed by an absent-object question about
the same image that inherits the positive's cell sets, which sets each condition's threshold.
"""
from __future__ import annotations

import argparse
import glob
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

from om_w1_plan import MODELS, SEED, bin_of
from om_w1b_plan import shifted_cells, target_grids

MAX_MISSES = 500


def test_margins(model):
    """Saved default-view margins of fresh and fresh2, aligned with their rows."""
    from fcct.io import read_jsonl
    rows, margins = [], []
    for name in ("fresh", "fresh2"):
        part = read_jsonl(ROOT / f"data/fcct/{name}.jsonl")
        if name == "fresh":
            files = sorted(glob.glob(str(ROOT / f"outputs/readback/{model}/features/fresh/margins_*.npy")))
            d = np.concatenate([np.load(f) for f in files])
        else:
            shards = [np.load(f) for f in sorted(glob.glob(str(ROOT / f"outputs/omission/review/gpu2/{model}/fresh2/shard_*.npz")))]
            if [i for s in shards for i in s["ids"]] != [r["sample_id"] for r in part]:
                raise ValueError(f"{model}: fresh2 margins are not aligned")
            d = np.concatenate([s["margin"] for s in shards])
        if len(d) != len(part):
            raise ValueError(f"{model} {name}: {len(d)} margins for {len(part)} rows")
        rows += [dict(r, source=name) for r in part]
        margins.append(d)
    return rows, np.concatenate(margins).astype(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    args = parser.parse_args()
    from transformers import AutoProcessor
    from fcct.io import sha256, write_json
    from fcct.om_views import CONFIGS, EARLIER, coverage, internvl_grid
    from fcct.rb_data import question_object
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes

    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    cat_ids, boxes = coco_boxes(instances)
    image_size = {i["id"]: (i["width"], i["height"]) for i in instances["images"]}
    by_image = defaultdict(list)
    for (image_id, cat), b in boxes.items():
        by_image[image_id].append((cat, b))

    for model in MODELS:
        rng = np.random.default_rng(SEED)
        config = EARLIER[model]
        processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"],
                                                  local_files_only=True).image_processor
        cell_cache = {}

        def cells_of(image_id, b, key):
            if key not in cell_cache:
                grids = target_grids(model, config, image_size[image_id], b, processor)
                cell_cache[key] = (grids, np.flatnonzero(np.concatenate([g.reshape(-1) for g in grids])))
            return cell_cache[key]

        def sets(image_id, b, category, total):
            grids, own = cells_of(image_id, b, (image_id, category))
            layout = internvl_grid(image_size[image_id], processor, dict(CONFIGS[model][config])) if model == "internvl" else None
            shift = shifted_cells(model, grids, rng, layout)
            if shift is None:
                return None
            free = np.setdiff1d(np.arange(total), own)
            rand = np.sort(rng.choice(free, len(own), replace=False))
            own_set, cands = set(own.tolist()), []
            for cat, other_box in by_image[image_id]:
                if cat == category:
                    continue
                cells = sorted(set(cells_of(image_id, other_box, (image_id, cat))[1].tolist()) - own_set)
                if cells:
                    cands.append((abs(np.log(len(cells) / len(own))), cat, cells))
            best = min(cands) if cands else None
            return {"k": len(own), "cells": own.tolist(), "shift_cells": shift.tolist(), "rand_cells": rand.tolist(),
                    "other_cells": best[2] if best else None, "other_category": best[1] if best else None,
                    "other_bin_matched": bool(best and bin_of(len(best[2])) == bin_of(len(own)))}

        plan, dropped = [], {"no_shift": 0, "out_of_view": 0, "no_matched_hit": 0}

        def add(row, role, margin, total, geometry, negative, matched_to=None):
            base = {"image": row["image"], "image_id": row["image_id"], "source": row["source"], "total_tokens": total,
                    **geometry}
            plan.append({"sample_id": row["sample_id"], "question": row["question"], "role": role,
                         "object": question_object(row), "saved_margin": margin, "matched_to": matched_to, **base})
            plan.append({"sample_id": negative[0]["sample_id"], "question": negative[0]["question"], "role": "negative",
                         "object": question_object(negative[0]), "saved_margin": negative[1],
                         "paired_with": row["sample_id"], **base})

        if args.split == "dev":
            w1 = json.loads((ROOT / "outputs/omission/review/w1" / model / "plan.json").read_text(encoding="utf-8"))
            fpr, qs = w1["answer_fpr"], w1["questions"]
            negatives = {q["paired_with"]: q for q in qs if q["role"] == "negative"}
            for q in qs:
                if q["role"] == "negative" or q["sample_id"] not in negatives:
                    continue
                geometry = sets(q["image_id"], q["boxes"], cat_ids[question_object(q)], q["total_tokens"])
                if geometry is None:
                    dropped["no_shift"] += 1
                    continue
                if geometry["cells"] != q["cells"]:
                    raise ValueError(f"{model} {q['sample_id']}: cells differ from the token-sufficiency plan")
                n = negatives[q["sample_id"]]
                add(dict(q, source="pope"), q["role"], q["saved_margin"], q["total_tokens"], geometry,
                    (n, n["saved_margin"]), q.get("matched_to"))
        else:
            rows, d = test_margins(model)
            y = np.array([r["label"] == "yes" for r in rows])
            fpr = float((d[~y] > 0).mean())
            cover = {}
            for i in np.flatnonzero(y):
                r = rows[i]
                cover[i] = coverage(model, config, image_size[r["image_id"]], boxes[(r["image_id"], cat_ids[r["object"]])], processor)
            inview = [i for i in cover if cover[i]["visible"] >= 0.1]
            dropped["out_of_view"] = int(sum(d[i] <= 0 for i in cover if cover[i]["visible"] < 0.1))
            misses = [i for i in inview if d[i] <= 0]
            total_misses = len(misses)
            misses = sorted(rng.permutation(misses)[:MAX_MISSES].tolist())
            pools = defaultdict(list)
            for i in inview:
                if d[i] > 0:
                    pools[bin_of(cover[i]["tokens"])].append(i)
            for b in pools:
                rng.shuffle(pools[b])
            negatives = defaultdict(list)
            for i in np.flatnonzero(~y):
                negatives[rows[i]["image_id"]].append(int(i))
            for im in negatives:
                rng.shuffle(negatives[im])
            used = defaultdict(int)

            def place(i, role, matched_to=None):
                r = rows[i]
                category = cat_ids[r["object"]]
                geometry = sets(r["image_id"], boxes[(r["image_id"], category)], category, cover[i]["total_tokens"])
                if geometry is None:
                    dropped["no_shift"] += 1
                    return False
                if geometry["k"] != cover[i]["tokens"]:
                    raise ValueError("cells do not match coverage")
                pool = negatives[r["image_id"]]
                j = pool[used[r["image_id"]] % len(pool)]
                used[r["image_id"]] += 1
                add(r, role, float(d[i]), cover[i]["total_tokens"], geometry, (rows[j], float(d[j])), matched_to)
                return True

            for i in misses:
                if not place(i, "miss"):
                    continue
                pool = pools[bin_of(cover[i]["tokens"])]
                while pool and not place(pool.pop(), "hit", rows[i]["sample_id"]):
                    pass
                dropped["no_matched_hit"] += not pool
        roles = {r: sum(q["role"] == r for q in plan) for r in ("miss", "hit", "negative")}
        record = {"model": model, "split": args.split, "config": config, "answer_fpr": fpr, "seed": SEED,
                  "dropped": dropped, "max_misses": MAX_MISSES, "questions": plan}
        if args.split == "test":
            record["inview_misses_available"] = total_misses
        out = ROOT / "outputs/omission/restore" / model
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / f"{args.split}_plan.json", record)
        print(f"{model} {args.split}: {roles}, images {len({q['image_id'] for q in plan})}, answer FPR {100 * fpr:.2f}%, "
              f"dropped {dropped}, available misses {record.get('inview_misses_available')}, "
              f"sha256 {sha256(out / f'{args.split}_plan.json')}", flush=True)


if __name__ == "__main__":
    main()
