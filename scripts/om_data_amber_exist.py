"""AMBER existence questions for the read-out transfer test (spec 2026-12-28, rule B4).

    .venv/Scripts/python.exe scripts/om_data_amber_exist.py

For each AMBER generative image: up to 3 annotated present objects (truth, label yes) and up to 3 annotated absent
hallucination targets (hallu, label no), sampled with Random(2812), asked with the fresh test's template. Images are
the ones COR used (data/fcct/amber.jsonl: longer side <= 1,024 px). Writes data/fcct/amber_exist.jsonl.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PER_SIDE = 3


def main():
    from fcct.io import read_jsonl
    from fcct.rb_data import question_object
    from fcct.study import article

    coco = {question_object(r) for r in read_jsonl(ROOT / "data/fcct/probe_train.jsonl")}
    if len(coco) != 80:
        raise ValueError(f"expected COCO's 80 categories in probe_train, found {len(coco)}")
    annotations = {a["id"]: a for a in json.loads((ROOT / "data/amber/annotations.json").read_text(encoding="utf-8"))
                   if a["type"] == "generative"}
    images = read_jsonl(ROOT / "data/fcct/amber.jsonl")
    rng = random.Random(2812)
    rows = []
    for image in images:
        a = annotations[image["image_id"]]
        truth = sorted(set(a["truth"]))
        hallu = sorted(set(a.get("hallu", [])) - set(truth))
        for label, pool in (("yes", truth), ("no", hallu)):
            for name in rng.sample(pool, min(PER_SIDE, len(pool))):
                rows.append({"sample_id": f"ax-{image['image_id']}-{label}-{name.replace(' ', '_')}",
                             "image_id": image["image_id"], "image": image["image"],
                             "image_sha256": image["image_sha256"], "object": name, "label": label,
                             "split": "amber", "in_coco": name in coco,
                             "question": f"Is there {article(name)} {name} in the image?"})
    with open(ROOT / "data/fcct/amber_exist.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    yes = sum(r["label"] == "yes" for r in rows)
    print(json.dumps({"questions": len(rows), "yes": yes, "no": len(rows) - yes,
                      "in_coco_share": round(sum(r["in_coco"] for r in rows) / len(rows), 3),
                      "objects": len({r["object"] for r in rows})}))


if __name__ == "__main__":
    main()
