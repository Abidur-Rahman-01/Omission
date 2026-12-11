"""AMBER generative image list and the COR design/calibration/test split (spec 2026-12-10: Random(41), 250/377/377).

    .venv/Scripts/python.exe scripts/om_data_amber.py

Images whose longer side exceeds 1,024 px (165 of 1,004, up to 6,240 x 4,160) are resized to 1,024 px (Lanczos) into
data/amber/image_1024/: at native size Qwen2.5-VL spends up to ~16k visual tokens on them. Needs data/amber/ (annotations.json, relation.json, safe_words.txt, query_generative.json, image/ from AMBER's
release). Writes data/fcct/amber.jsonl and data/fcct/amber_split.json.
"""
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LONG_SIDE = 1024


def image_path(name: str) -> str:
    source = ROOT / "data/amber/image" / name
    with Image.open(source) as im:
        if max(im.size) <= LONG_SIDE:
            return f"../amber/image/{name}"
        scale = LONG_SIDE / max(im.size)
        target = ROOT / "data/amber/image_1024" / name
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            im.convert("RGB").resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.Resampling.LANCZOS).save(target, quality=95)
        return f"../amber/image_1024/{name}"


def main():
    queries = json.loads((ROOT / "data/amber/query_generative.json").read_text(encoding="utf-8"))
    rows = []
    for q in queries:
        path = image_path(q["image"])
        rows.append({"sample_id": f"amber-{q['id']}", "image_id": q["id"], "image": path,
                     "image_sha256": hashlib.sha256((ROOT / "data/fcct" / path).read_bytes()).hexdigest()})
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
