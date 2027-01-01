"""AMBER discriminative questions that are not about existence, for B10 (docs/superpowers/specs/2026-12-28-head-edit.md).

    .venv/Scripts/python.exe scripts/om_data_amber_disc.py

Questions from the AMBER repository's data/query/query_discriminative.json (saved as data/amber/dl/), labels from
data/amber/annotations.json; up to 600 per type, seed 17. Writes data/fcct/amber_disc.jsonl.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TYPES = ("discriminative-attribute-state", "discriminative-attribute-number", "discriminative-attribute-action",
         "discriminative-relation", "relation")
PER_TYPE = 600


def main():
    from fcct.io import read_jsonl
    labels = {a["id"]: a for a in json.loads((ROOT / "data/amber/annotations.json").read_text(encoding="utf-8"))}
    queries = json.loads((ROOT / "data/amber/dl/query_discriminative.json").read_text(encoding="utf-8"))
    images = {Path(r["image"]).name: r for r in read_jsonl(ROOT / "data/fcct/amber.jsonl")}
    rng = random.Random(17)
    rows = []
    for kind in TYPES:
        pool = [q for q in queries if labels[q["id"]]["type"] == kind]
        if not pool:
            raise ValueError(f"no questions of type {kind}")
        for q in sorted(rng.sample(pool, min(PER_TYPE, len(pool))), key=lambda q: q["id"]):
            truth = labels[q["id"]]["truth"]
            if truth not in ("yes", "no"):
                raise ValueError(f"question {q['id']}: label {truth!r}")
            image = images[q["image"]]
            rows.append({"sample_id": f"ad-{q['id']}", "image_id": image["image_id"], "image": image["image"],
                         "image_sha256": image["image_sha256"], "type": kind, "label": truth,
                         "question": q["query"].strip()})
    with open(ROOT / "data/fcct/amber_disc.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(rows), Counter((r["type"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
