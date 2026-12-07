"""Extra probe-training data for the data-scaling check (descriptive, post hoc; see the spec's amendment log).

    .venv/Scripts/python.exe -u scripts/om_data_x.py

The learning curve showed that encoder-probe AUROC still rises at the full 1,500 probe-train images. This adds
4,500 new COCO val2014 images (4x the data in total) built exactly like probe_train.jsonl (scripts/readback_data.py):
images with >= 3 categories, disjoint from POPE test, dev and the existing probe-train images, 3 positives per
image with a random / popular / adversarial negative each. val2014 keeps the annotation source, the label space
and the image distribution of the existing probe-train split, so only the amount of data changes.
Writes data/fcct/probe_train_x.jsonl and data/fcct/probe_train_x_card.json.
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
from fcct.rb_data import coco_index, pope_style_questions
from readback_data import POSITIVES, fetch_image

DATA = ROOT / "data/fcct"
SEED, N_IMAGES = 29, 4500


def main():
    index = coco_index(json.loads((DATA / "sources/instances_val2014.json").read_text(encoding="utf-8")))
    used = {name: {r["image_id"] for r in read_jsonl(DATA / f)}
            for name, f in (("pope", "pope.jsonl"), ("dev", "val.jsonl"), ("probe_train", "probe_train.jsonl"))}
    excluded = set().union(*used.values())
    candidates = sorted(i for i, cats in index["present"].items() if len(cats) >= POSITIVES and i not in excluded)
    chosen = sorted(random.Random(SEED).sample(candidates, N_IMAGES))
    print(f"{len(candidates)} candidates; downloading {len(chosen)} images", flush=True)
    with ThreadPoolExecutor(8) as pool:
        meta = {i: (path, digest) for i, path, digest in pool.map(fetch_image, chosen)}
    # Negatives use the same pool as probe_train.jsonl (all val2014 images except POPE test).
    rows = pope_style_questions(chosen, index, used["pope"], POSITIVES, SEED, meta, "px")
    images = {r["image_id"] for r in rows}
    overlap = {k: len(images & v) for k, v in used.items()}
    if any(overlap.values()):
        raise ValueError(f"Image sets are not disjoint: {overlap}")
    write_jsonl(DATA / "probe_train_x.jsonl", rows)
    card = {"images": len(images), "questions": len(rows), "labels": Counter(r["label"] for r in rows),
            "negatives": Counter(r["split"] for r in rows if r["label"] == "no"), "seed": SEED,
            "positives_per_image": POSITIVES, "overlap": overlap, "sha256": sha256(DATA / "probe_train_x.jsonl"),
            "selection": "random.Random(29).sample over val2014 images with >=3 categories, excluding POPE test, "
                         "dev and probe_train images",
            "image_sha256": {str(i): d for i, (_, d) in sorted(meta.items())}}
    write_json(DATA / "probe_train_x_card.json", card)
    print(json.dumps({k: v for k, v in card.items() if k != "image_sha256"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
