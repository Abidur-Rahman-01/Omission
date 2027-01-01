"""Other-object plan for the context-leakage control C (spec docs/superpowers/specs/2026-12-29-leakage-link.md). CPU only.

    .venv/Scripts/python.exe -u scripts/om_w1b_plan.py

For every miss and hit of outputs/omission/review/w1/<model>/plan.json, one other COCO-annotated object of the same
image whose token cells (minus the target's) fall in the target's coverage bin, k closest on a log scale (seed 17).
Writes outputs/omission/review/w1/<model>/plan_other.json.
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

from om_w1_plan import MODELS, SEED, bin_of, object_cells


def target_grids(model, config, size, boxes, processor):
    """Boolean token grids (feature order) of the target's mask."""
    from fcct.om_views import box_mask, pass_geometry, passes
    view, kwargs = passes(model, config, box_mask(size, boxes))[0]
    return pass_geometry(model, view, kwargs, processor)["grids"]


def shift_grid(grid, forbid, rng, tries=500):
    """Translate True cells of ``grid`` (2-D) to a place with no cell in ``forbid``; None if impossible."""
    rows, cols = np.nonzero(grid)
    h, w = grid.shape
    lo_r, hi_r = -rows.min(), h - 1 - rows.max()
    lo_c, hi_c = -cols.min(), w - 1 - cols.max()
    for _ in range(tries):
        dr, dc = int(rng.integers(lo_r, hi_r + 1)), int(rng.integers(lo_c, hi_c + 1))
        if dr == 0 and dc == 0:
            continue
        new = np.zeros_like(grid)
        new[rows + dr, cols + dc] = True
        if not (new & forbid).any():
            return new
    return None


def shifted_cells(model, grids, rng, layout=None):
    """Flat indices of the shifted footprint, same count per grid; None if no valid translation."""
    if model != "internvl" or len(grids) == 1:
        parts = [shift_grid(g, g, rng) if g.any() else np.zeros_like(g) for g in grids]
    else:
        tiles, thumb = grids[:-1], grids[-1]
        cols, rows = layout  # internvl_grid's (columns, rows); tiles are row-major
        if cols * rows != len(tiles):
            raise ValueError("tile layout does not match the grids")
        side = tiles[0].shape[0]
        canvas = np.block([[tiles[r * cols + c] for c in range(cols)] for r in range(rows)])
        moved = shift_grid(canvas, canvas, rng)
        if moved is None:
            return None
        parts = [moved[r * side:(r + 1) * side, c * side:(c + 1) * side] for r in range(rows) for c in range(cols)]
        parts = parts + [shift_grid(thumb, thumb, rng) if thumb.any() else np.zeros_like(thumb)]
    if any(p is None for p in parts):
        return None
    return np.flatnonzero(np.concatenate([p.reshape(-1) for p in parts]))


def main():
    from transformers import AutoProcessor
    from fcct.io import write_json
    from fcct.om_views import EARLIER
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes

    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    cat_ids, boxes = coco_boxes(instances)
    by_image = defaultdict(list)
    for (image_id, cat), b in boxes.items():
        by_image[image_id].append((cat, b))
    for model in MODELS:
        rng = np.random.default_rng(SEED)
        earlier = EARLIER[model]
        processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"],
                                                  local_files_only=True).image_processor
        plan = json.loads((ROOT / "outputs/omission/review/w1" / model / "plan.json").read_text(encoding="utf-8"))
        sizes, cache, out, skipped, unmatched, no_shift = {}, {}, [], 0, 0, 0
        for q in plan["questions"]:
            if q["role"] not in ("miss", "hit"):
                continue
            if q["image"] not in sizes:
                with Image.open(ROOT / "data/fcct" / q["image"]) as im:
                    sizes[q["image"]] = im.size
            target_cells = set(q["cells"])
            target_box = [list(map(float, b)) for b in q["boxes"]]
            cands = []
            for cat, b in by_image[q["image_id"]]:
                if [list(map(float, x)) for x in b] == target_box:
                    continue  # the target's own category
                key = (q["image_id"], cat)
                if key not in cache:
                    cache[key] = object_cells(model, earlier, sizes[q["image"]], b, processor)[0]
                cells = sorted(set(cache[key].tolist()) - target_cells)
                if cells:
                    cands.append((cat, cells))
            grids = target_grids(model, earlier, sizes[q["image"]], q["boxes"], processor)
            flat = np.flatnonzero(np.concatenate([g.reshape(-1) for g in grids]))
            if flat.tolist() != q["cells"]:
                raise ValueError(f"{model} {q['sample_id']}: grids do not reproduce the plan's cells")
            layout = None
            if model == "internvl":
                from fcct.om_views import internvl_grid
                from fcct.om_views import CONFIGS
                layout = internvl_grid(sizes[q["image"]], processor, dict(CONFIGS[model][earlier]))
            shift = shifted_cells(model, grids, rng, layout)
            if not cands:
                skipped += 1
                cands = None
            entry = {"sample_id": q["sample_id"], "role": q["role"], "image": q["image"], "image_id": q["image_id"],
                     "question": q["question"], "k": q["k"], "cells": q["cells"], "total_tokens": q["total_tokens"],
                     "shift_cells": shift.tolist() if shift is not None else None}
            if shift is not None and (len(shift) != q["k"] or set(shift.tolist()) & set(q["cells"])):
                raise ValueError("shifted footprint must keep k and avoid the target")
            no_shift += shift is None
            if cands:
                b_t = bin_of(q["k"])
                same = [c for c in cands if bin_of(len(c[1])) == b_t]
                pool = same if same else cands
                dist = np.array([abs(np.log(len(c[1]) / q["k"])) for c in pool])
                best = np.flatnonzero(np.isclose(dist, dist.min()))
                cat, cells = pool[int(rng.choice(best))]
                unmatched += 0 if same else 1
                entry.update({"other_category": int(cat), "other_cells": cells, "other_k": len(cells),
                              "bin_matched": bool(same)})
            out.append(entry)
        record = {"model": model, "seed": SEED, "skipped_no_other": skipped, "not_bin_matched": unmatched,
                  "no_shift": no_shift, "questions": out}
        write_json(ROOT / "outputs/omission/review/w1" / model / "plan_other.json", record)
        print(f"{model}: {len(out)} targets ({sum(q['role'] == 'miss' for q in out)} misses), no other object {skipped}, "
              f"not bin-matched {unmatched}; no valid shift {no_shift}", flush=True)


if __name__ == "__main__":
    main()
