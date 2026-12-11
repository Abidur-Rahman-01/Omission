"""Third untouched test set (Amendment 2 of docs/superpowers/specs/2026-12-10-certified-omission-recovery.md): the COR-2 test set for Qwen2.5-VL-3B,
whose fresh2 results were seen while COR-2 was designed.

    .venv/Scripts/python.exe -u scripts/om_data_fresh3.py

1,000 new COCO val2014 images (>= 3 categories), disjoint from POPE test, dev, probe_train, probe_train_x,
fresh and fresh2. Writes data/fcct/fresh3.jsonl, data/fcct/fresh3_areas.json and data/fcct/fresh3_card.json.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fcct.io import read_jsonl, sha256, write_json, write_jsonl
from fcct.rb_data import coco_index, object_area, pope_style_questions
from readback_data import POSITIVES, fetch_image

DATA = ROOT / "data/fcct"
SEED, N_IMAGES = 53, 1000


def main():
    index = coco_index(json.loads((DATA / "sources/instances_val2014.json").read_text(encoding="utf-8")))
    used = {name: {r["image_id"] for r in read_jsonl(DATA / f)}
            for name, f in (("pope", "pope.jsonl"), ("dev", "val.jsonl"), ("probe_train", "probe_train.jsonl"),
                            ("probe_train_x", "probe_train_x.jsonl"), ("fresh", "fresh.jsonl"), ("fresh2", "fresh2.jsonl"))}
    excluded = set().union(*used.values())
    candidates = sorted(i for i, cats in index["present"].items() if len(cats) >= POSITIVES and i not in excluded)
    chosen = sorted(random.Random(SEED).sample(candidates, N_IMAGES))
    print(f"{len(candidates)} candidates; downloading {len(chosen)} images", flush=True)
    with ThreadPoolExecutor(8) as pool:
        meta = {i: (path, digest) for i, path, digest in pool.map(fetch_image, chosen)}
    rows = pope_style_questions(chosen, index, used["pope"], POSITIVES, SEED, meta, "f3")
    images = {r["image_id"] for r in rows}
    overlap = {k: len(images & v) for k, v in used.items()}
    if any(overlap.values()):
        raise ValueError(f"Image sets are not disjoint: {overlap}")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate questions")
    write_jsonl(DATA / "fresh3.jsonl", rows)
    write_json(DATA / "fresh3_areas.json", object_area(rows, index))
    card = {"images": len(images), "questions": len(rows), "labels": Counter(r["label"] for r in rows),
            "negatives": Counter(r["split"] for r in rows if r["label"] == "no"), "seed": SEED, "overlap": overlap,
            "sha256": sha256(DATA / "fresh3.jsonl"), "areas_sha256": sha256(DATA / "fresh3_areas.json"),
            "selection": "random.Random(53).sample over val2014 images with >=3 categories, excluding POPE test, dev, fresh, "
                         "fresh2, probe_train and probe_train_x images",
            "image_sha256": {str(i): d for i, (_, d) in sorted(meta.items())}}
    write_json(DATA / "fresh3_card.json", card)
    print(json.dumps({k: v for k, v in card.items() if k != "image_sha256"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
