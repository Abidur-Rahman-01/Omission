"""AMBER generative image list and the COR design/calibration/test split (spec 2026-12-10: Random(41), 250/377/377).

    .venv/Scripts/python.exe scripts/om_data_amber.py

Needs data/amber/ (annotations.json, relation.json, safe_words.txt, query_generative.json, image/ from AMBER's
release). Writes data/fcct/amber.jsonl and data/fcct/amber_split.json.
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    queries = json.loads((ROOT / "data/amber/query_generative.json").read_text(encoding="utf-8"))
    rows = [{"sample_id": f"amber-{q['id']}", "image_id": q["id"], "image": f"../amber/image/{q['image']}",
             "image_sha256": hashlib.sha256((ROOT / "data/amber/image" / q["image"]).read_bytes()).hexdigest()}
            for q in queries]
    with open(ROOT / "data/fcct/amber.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ids = [r["image_id"] for r in rows]
    random.Random(41).shuffle(ids)
    split = {"design": sorted(ids[:250]), "calibration": sorted(ids[250:627]), "test": sorted(ids[627:])}
    (ROOT / "data/fcct/amber_split.json").write_text(json.dumps(split), encoding="utf-8")
    print(len(rows), {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
