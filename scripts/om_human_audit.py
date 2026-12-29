"""Human label audit (spec docs/superpowers/specs/2026-12-29-human-label-audit.md).

    .venv/Scripts/python.exe scripts/om_human_audit.py build   (-> outputs/omission/human_audit/check_objects.html, key.json)
    .venv/Scripts/python.exe scripts/om_human_audit.py score answers_A.json [answers_B.json]
"""
import base64
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from om_luna_audit import MODELS, crop_window, plans  # noqa: E402

OUT = ROOT / "outputs/omission/human_audit"
SIZES = {"miss": 120, "hit": 40, "absent": 40}


def build():
    from PIL import Image
    from om_geometry import coco_boxes
    if (OUT / "key.json").exists():
        sys.exit("already built: delete outputs/omission/human_audit yourself to rebuild (answers refer to this key)")
    cat_ids, boxes = coco_boxes(json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8")))
    roles, path, partner = {}, {}, {}
    for qs in plans().values():
        for p, n in zip(qs[::2], qs[1::2]):
            for q in (p, n):
                roles.setdefault((q["image_id"], q["object"]), set()).add(q["role"])
                path[(q["image_id"], q["object"])] = q["image"]
            partner.setdefault((p["image_id"], p["object"]), p["object"])
            partner.setdefault((n["image_id"], n["object"]), p["object"])
    groups = {"miss": [k for k, r in roles.items() if "miss" in r], "hit": [k for k, r in roles.items() if r == {"hit"}],
              "absent": [k for k, r in roles.items() if r == {"negative"}]}
    rng, chosen = random.Random(17), []
    for g, n in SIZES.items():
        chosen += [(g, *k) for k in rng.sample(sorted(groups[g]), n)]
    rng.shuffle(chosen)
    key, items = {}, []
    for i, (g, image_id, name) in enumerate(chosen, 1):
        file = ROOT / "data/fcct" / path[(image_id, name)]
        with Image.open(file) as im:
            size = im.size
        box = max(boxes[(image_id, cat_ids[partner[(image_id, name)]])], key=lambda b: b[2] * b[3])
        ident = f"q{i:03d}"
        key[ident] = {"group": g, "image_id": image_id, "object": name}
        items.append({"id": ident, "name": name, "crop": crop_window(box, size),
                      "img": "data:image/jpeg;base64," + base64.b64encode(file.read_bytes()).decode()})
    OUT.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "scripts/om_human_audit.html").read_text(encoding="utf-8").replace("/*ITEMS*/[]", json.dumps(items))
    (OUT / "check_objects.html").write_text(page, encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps({"key": key, "pool": {g: len(v) for g, v in groups.items()}}, indent=1), encoding="utf-8")
    print({g: len(v) for g, v in groups.items()}, round((OUT / "check_objects.html").stat().st_size / 1e6, 1), "MB")


def wilson(k, n):
    if not n:
        return None
    z, p = 1.959964, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"n": n, "percent": 100 * p, "lo": 100 * max(0, c - h), "hi": 100 * min(1, c + h)}


def verdicts(sheets):
    out = {}
    for i in sheets[0]:
        a = {s[i] for s in sheets}
        out[i] = "visible" if a == {"yes"} else "not visible" if a == {"no"} else "disputed"
    return out


def score(files):
    import numpy as np
    import om_restore_eval as E
    key = json.loads((OUT / "key.json").read_text(encoding="utf-8"))["key"]
    raw = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    if len({r["annotator"] for r in raw}) != len(raw) or len(raw) > 2:
        sys.exit("need one file, or two from different annotators")
    sheets = [r["answers"] for r in raw]
    if any(set(s) != set(key) for s in sheets):
        sys.exit("every annotator must answer all 200 items")
    v, res = verdicts(sheets), {"annotators": len(sheets)}
    if len(sheets) == 2:
        po = sum(sheets[0][i] == sheets[1][i] for i in key) / len(key)
        pe = sum(sum(s[i] == a for i in key) / len(key) * (sum(t[i] == a for i in key) / len(key))
                 for a in ("yes", "no", "unsure") for s, t in [sheets])
        res["H0"] = {"agreement": 100 * po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None}
    res["H1"] = {g: {x: wilson(sum(v[i] == x for i in key if key[i]["group"] == g), SIZES[g])
                     for x in ("visible", "not visible", "disputed")} for g in SIZES}
    if len(sheets) == 2:
        res["H1"]["labels_adequate"] = res["H1"]["miss"]["visible"]["percent"] >= 90 and res["H1"]["absent"]["visible"]["percent"] <= 10
    alpha = json.loads((E.BASE / "alpha.json").read_text(encoding="utf-8"))["alpha"]
    seen = {(k["image_id"], k["object"]): v[i] for i, k in key.items() if k["group"] == "miss"}
    res["H2"] = {}
    for m, qs in plans().items():
        d, name = E.load(m, "test"), f"boost:own:x{alpha[m]}"
        ok = d["m"][name] > E.threshold(d, name, np.arange(len(qs)))
        rows = [(seen[(q["image_id"], q["object"])], bool(ok[j])) for j, q in enumerate(qs)
                if q["role"] == "miss" and (q["image_id"], q["object"]) in seen]
        res["H2"][m] = {lab: wilson(sum(o for s, o in rows if (s == "visible") == t), sum((s == "visible") == t for s, _ in rows))
                        for lab, t in (("visible", True), ("other", False))}
    (ROOT / "outputs/omission/human_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:2] == ["score"] and len(sys.argv) in (3, 4):
        score(sys.argv[2:])
    else:
        sys.exit(__doc__)
