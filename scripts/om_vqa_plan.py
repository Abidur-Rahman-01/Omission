"""Question plans for restoration on free-form questions (spec docs/superpowers/specs/2026-12-29-restoration-vqa.md). CPU.

    .venv/Scripts/python.exe -u scripts/om_vqa_plan.py --sample     (fix the questions, fetch their images)
    .venv/Scripts/python.exe -u scripts/om_vqa_plan.py              (token cells per model)

VQA v2 validation questions that name exactly one COCO category annotated in the image: ``open`` (answer type other,
one instance) and ``count`` ("how many ..."). Images are disjoint from every set of this study. No model output is used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

SEED, SMALL = 41, 0.05
SIZES = {"dev": {"open": 150, "count": 100}, "test": {"open": 600, "count": 400}}
OUT = ROOT / "outputs/omission/vqa"


def sample():
    from fcct.io import read_jsonl, write_json
    from readback_data import fetch_image
    load = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
    inst = load("data/fcct/sources/instances_val2014.json")
    names = {c["id"]: c["name"] for c in inst["categories"]}
    size = {i["id"]: i["width"] * i["height"] for i in inst["images"]}
    count, area, crowd, present = Counter(), defaultdict(float), set(), defaultdict(set)
    for a in inst["annotations"]:
        key = (a["image_id"], a["category_id"])
        if a.get("iscrowd"):
            crowd.add(key)
        elif a["bbox"][2] > 0 and a["bbox"][3] > 0:
            count[key] += 1
            area[key] += a["bbox"][2] * a["bbox"][3] / size[a["image_id"]]
            present[a["image_id"]].add(a["category_id"])
    used = set()
    for path in (ROOT / "data/fcct").glob("*.jsonl"):
        used |= {r["image_id"] for r in read_jsonl(path) if "COCO_val2014" in r["image"]}
    pattern = {c: re.compile(r"\b" + re.escape(n) + r"(s|es)?\b") for c, n in names.items()}
    ann = {a["question_id"]: a for a in load("data/vqa2/v2_mscoco_val2014_annotations.json")["annotations"]}
    pools = defaultdict(list)
    for q in load("data/vqa2/v2_OpenEnded_mscoco_val2014_questions.json")["questions"]:
        if q["image_id"] in used:
            continue
        text = q["question"].lower()
        hits = [c for c in present[q["image_id"]] if pattern[c].search(text)]
        if len(hits) != 1 or (q["image_id"], hits[0]) in crowd:
            continue
        a, key = ann[q["question_id"]], (q["image_id"], hits[0])
        answers = [x["answer"] for x in a["answers"]]
        if Counter(answers).most_common(1)[0][1] < 7:  # the annotators must agree
            continue
        if a["answer_type"] == "number" and text.startswith("how many"):
            kind = "count"
        elif a["answer_type"] == "other" and count[key] == 1:
            kind = "open"
        else:
            continue
        pools[kind, area[key] < SMALL].append({"question_id": q["question_id"], "image_id": q["image_id"], "kind": kind,
                                              "question": q["question"], "answers": answers, "category_id": hits[0],
                                              "object": names[hits[0]], "area": min(area[key], 1.0)})
    rng, taken, out = np.random.default_rng(SEED), set(), {"dev": [], "test": []}
    for (kind, small), pool in sorted(pools.items()):  # half small, half larger objects; one question per image
        order = [pool[i] for i in rng.permutation(len(pool))]
        for split in ("dev", "test"):
            need = SIZES[split][kind] // 2
            while need:
                r = order.pop()
                if r["image_id"] not in taken:
                    taken.add(r["image_id"])
                    out[split].append(dict(r, small=small))
                    need -= 1
        print(kind, "small" if small else "larger", "pool", len(pool), flush=True)
    with ThreadPoolExecutor(8) as pool:
        meta = {i: (path, digest) for i, path, digest in pool.map(fetch_image, sorted(taken))}
    for rows in out.values():
        for r in rows:
            r["image"], r["image_sha256"] = meta[r["image_id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "questions.json", dict(out, seed=SEED))
    print({k: len(v) for k, v in out.items()}, len(meta), "images", flush=True)


def cells():
    from transformers import AutoProcessor
    from fcct.io import sha256, write_json
    from fcct.om_views import CONFIGS, EARLIER, internvl_grid
    from fcct.vlm import MODELS as CFG
    from om_geometry import coco_boxes
    from om_w1_plan import MODELS
    from om_w1b_plan import shifted_cells, target_grids
    inst = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    _, boxes = coco_boxes(inst)
    size = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}
    questions = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))
    for model in MODELS:
        rng, config = np.random.default_rng(SEED), EARLIER[model]
        processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"],
                                                  local_files_only=True).image_processor
        for split in ("dev", "test"):
            plan, dropped = [], Counter()
            for r in questions[split]:
                b, wh = boxes[(r["image_id"], r["category_id"])], size[r["image_id"]]
                grids = target_grids(model, config, wh, b, processor)
                own = np.flatnonzero(np.concatenate([g.reshape(-1) for g in grids]))
                total = int(sum(g.size for g in grids))
                layout = internvl_grid(wh, processor, dict(CONFIGS[model][config])) if model == "internvl" else None
                shift = shifted_cells(model, grids, rng, layout) if len(own) else None
                if shift is None:
                    dropped["out_of_view" if not len(own) else "no_shift"] += 1
                    continue
                rand = np.sort(rng.choice(np.setdiff1d(np.arange(total), own), len(own), replace=False))
                plan.append(dict(r, k=len(own), total_tokens=total, cells=own.tolist(), shift_cells=shift.tolist(),
                                 rand_cells=rand.tolist(), other_cells=None))
            path = OUT / model / f"{split}_plan.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"model": model, "split": split, "seed": SEED, "dropped": dropped, "questions": plan})
            print(model, split, dict(Counter(q["kind"] for q in plan)), dict(dropped), sha256(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    sample() if parser.parse_args().sample else cells()
