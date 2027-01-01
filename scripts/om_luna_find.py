"""Can GPT-6 Luna find what the open models omit? (spec docs/superpowers/specs/2026-12-31-luna-find.md)

    .venv/Scripts/python.exe -u scripts/om_luna_find.py dev       (J0: box format, on fresh3)
    .venv/Scripts/python.exe -u scripts/om_luna_find.py run       (J2, J3; API; resumes)
    .venv/Scripts/python.exe -u scripts/om_luna_find.py eval      (-> outputs/omission/luna_find/results.json)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import om_compare as C
from om_luna_cover import encoded

ROOT, OM, DATA, LUNA, SEED, N_BOOT, read, lines = C.ROOT, C.OM, C.DATA, C.LUNA, C.SEED, C.N_BOOT, C.read, C.lines
OUT = OM / "luna_find"
FILES = ("pope", "fresh", "fresh2", "fresh4")
BOX = {"type": "object", "properties": {"found": {"type": "boolean"}, "box": {"type": "array", "items": {"type": "number"}}}, "required": ["found", "box"], "additionalProperties": False}
LIST = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}}}, "required": ["objects"], "additionalProperties": False}
UNIT = {"pixels": "in pixels (the image is {w} pixels wide and {h} pixels high)", "thousand": "on a scale from 0 to 1000 in each direction"}


def find_text(name, size, unit):
    return (f"Find the {name} in the image. If there is one, set found to true and give the box around one {name} as [x_min, y_min, x_max, y_max] "
            f"{UNIT[unit].format(w=size[0], h=size[1])}, measured from the top left corner. If there is none, set found to false and leave the box empty.")


def omit_text(caption):
    return f'Here is a description of the image:\n\n"{caption}"\n\nWhich objects that are visible in the image does this description leave out? List every one of them.'


def table():
    """{sample id: row} with label, object, open-model answers and Luna's saved answer, for POPE and COCO."""
    from fcct.rb_data import question_object
    repope, out = read(DATA / "repope_labels.json"), {}
    for f in FILES:
        margin = {m: C.open_margins(m, f) for m in C.MAIN}
        luna = {r["id"]: r["answer"] for r in lines(C.OUT / f"luna_{f}.jsonl")}
        for r in C.questions(f):
            i = r["sample_id"]
            if f != "pope" or i in repope:
                out[i] = {"id": i, "set": "POPE" if f == "pope" else "COCO", "image": r["image"], "image_id": r["image_id"], "object": question_object(r),
                          "present": (repope[i] if f == "pope" else r["label"]) == "yes", "luna": luna[i] == "yes", **{m: margin[m][i] > 0 for m in C.MAIN}}
    return out


def coco():
    from om_geometry import coco_boxes
    return coco_boxes(read(DATA / "sources/instances_val2014.json"))


def find_plan(T, cat, boxes):
    """[(role, id)]: missed by an open model, its absent partner, found by all four."""
    has = lambda r: (r["image_id"], cat[r["object"]]) in boxes
    missed = sorted(i for i, r in T.items() if r["present"] and has(r) and not all(r[m] for m in C.MAIN))
    hits = sorted(i for i, r in T.items() if r["present"] and has(r) and all(r[m] for m in C.MAIN))
    absent = defaultdict(list)
    for i, r in T.items():
        if not r["present"] and not has(r):
            absent[r["image_id"]].append(i)
    rng, used, partner = random.Random(SEED), set(), []
    for i in missed:
        pool = sorted(absent[T[i]["image_id"]])
        free = [j for j in pool if j not in used]
        if free:
            j = rng.choice(free)
            used.add(j)
            partner.append(("absent", j))
    return [("missed", i) for i in missed] + partner + [("hit", i) for i in rng.sample(hits, 500)]


def call_all(todo, path, cap, workers=64):
    """todo: [(id, image path, text(size), schema)]"""
    import om_frontier as F
    from PIL import Image
    key = F.settings(LUNA)[0]
    files = [*C.OUT.glob("luna_*.jsonl"), *(OM / "luna_cover").glob("*.jsonl"), *OUT.glob("*.jsonl")]
    state = {"usd": F.spent(LUNA) + sum(F.cost(LUNA, lines(p)) for p in files), "n": 0, "invalid": 0}
    have = {json.dumps(r["id"]) for r in lines(path)}
    todo = [t for t in todo if json.dumps(t[0]) not in have]
    random.Random(SEED).shuffle(todo)
    print(f"{path.name}: {len(todo)} calls to run, ${state['usd']:.2f} spent on Luna so far, limit ${cap:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    def parse(response):
        got = [c["text"] for o in response.get("output", []) for c in (o.get("content") or []) if c.get("type") == "output_text"]
        try:
            return json.loads(got[0])
        except (IndexError, ValueError):
            return "invalid"
    F.parse = parse
    lock, why, start = threading.Lock(), [], time.time()

    def one(t):
        if why:
            return
        if state["usd"] >= cap:
            why.append("spending limit reached")
            return
        try:
            with Image.open(DATA / t[1]) as f:
                im = f.convert("RGB")
            text, payload = t[2](im.size), F.body(LUNA, "bench", encoded(im), "x")
            payload["input"][0]["content"][0]["text"] = text
            payload["text"]["format"].update(name="result", schema=t[3])
            r = F.ask(payload, key)
        except Exception as e:
            why.append(str(e) if isinstance(e, F.Stop) else f"{type(e).__name__}: {e}")
            return
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": t[0], "text": text, "size": im.size, **r}) + "\n")
            state["usd"] += F.cost(LUNA, [r])
            state["n"] += 1
            state["invalid"] += r["answer"] == "invalid"
            if state["n"] % 1000 == 0:
                print(f"{path.name} {state['n']}/{len(todo)} ${state['usd']:.2f} {time.time() - start:.0f}s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(path.name, state, f"{time.time() - start:.0f}s", flush=True)
    if why:
        sys.exit(f"LUNA_FIND_STOPPED {why[0]}")


def place(r, unit, own):
    """(centre in one of the boxes, best IoU) of an answer; (False, 0) if nothing was found or the box is not a box."""
    a = r["answer"]
    if a == "invalid" or not a["found"] or len(a["box"]) != 4:
        return False, 0.0
    w, h = r["size"]
    x0, y0, x1, y1 = (v * s for v, s in zip(a["box"], (w / 1000, h / 1000) * 2)) if unit == "thousand" else a["box"]
    cx, cy, best = (x0 + x1) / 2, (y0 + y1) / 2, 0.0
    for x, y, bw, bh in own:
        inter = max(0, min(x1, x + bw) - max(x0, x)) * max(0, min(y1, y + bh) - max(y0, y))
        both = max(0, x1 - x0) * max(0, y1 - y0) + bw * bh - inter
        best = max(best, inter / both if both > 0 else 0)
    return any(x <= cx <= x + bw and y <= cy <= y + bh for x, y, bw, bh in own), best


def dev(cap):
    from fcct.io import write_json
    from fcct.rb_data import question_object
    cat, boxes = coco()
    rows = [r for r in C.lines(DATA / "fresh3.jsonl") if r["label"] == "yes"]
    rows = random.Random(SEED).sample(rows, 200)
    call_all([([u, r["sample_id"]], r["image"], lambda s, o=question_object(r), u=u: find_text(o, s, u), BOX) for r in rows for u in UNIT], OUT / "dev.jsonl", cap)
    by, got = {r["sample_id"]: boxes[r["image_id"], cat[question_object(r)]] for r in rows}, lines(OUT / "dev.jsonl")
    out = {u: {"found": sum(r["answer"] != "invalid" and r["answer"]["found"] for r in got if r["id"][0] == u) / 2,
               "centre": sum(place(r, u, by[r["id"][1]])[0] for r in got if r["id"][0] == u) / 2,
               "iou50": sum(place(r, u, by[r["id"][1]])[1] >= 0.5 for r in got if r["id"][0] == u) / 2} for u in UNIT}
    out["unit"] = max(UNIT, key=lambda u: out[u]["centre"])
    write_json(OUT / "dev.json", out)
    print(out)


def run(cap):
    unit, T = read(OUT / "dev.json")["unit"], table()
    plan = find_plan(T, *coco())
    print({k: sum(r == k for r, _ in plan) for k in ("missed", "absent", "hit")}, "format", unit, flush=True)
    call_all([([role, i], T[i]["image"], lambda s, o=T[i]["object"]: find_text(o, s, unit), BOX) for role, i in plan], OUT / "find.jsonl", cap)
    call_all([([m, r["image_id"]], r["image"], lambda s, c=r["caption"]: omit_text(c), LIST) for m in C.MAIN for r in lines(OM / m / "base/captions.jsonl")], OUT / "omissions.jsonl", cap)
    print("LUNA_FIND_RUN_COMPLETE")


def evaluate():
    import numpy as np
    from fcct.io import write_json
    from fcct.om_chair import CHAIR
    from fcct.rb_metrics import cluster_bootstrap

    def ci(f, g):
        s = cluster_bootstrap(f, np.asarray(g, str), n=N_BOOT, seed=SEED)
        return {k: float(s[k]) for k in ("estimate", "lo", "hi")}

    def share(x, rows):
        x = np.asarray(x, float)
        return {**ci(lambda i: 100 * float(x[i].mean()), [r["image_id"] for r in rows]), "n": len(rows)}
    T, (cat, boxes) = table(), coco()
    rows, out = list(T.values()), {"J1": {}, "J2": {}, "J3": {}}
    for s in ("POPE", "COCO", "both"):
        R = [r for r in rows if s in (r["set"], "both")]
        pick = lambda who, present, said: [r for r in R if r["present"] == present and r[who] == said]
        out["J1"][s] = {m: {"luna_finds": share([r["luna"] for r in pick(m, True, False)], pick(m, True, False)), "luna_yes_absent": share([r["luna"] for r in pick(m, False, False)], pick(m, False, False)),
                            "model_finds_lunas": share([r[m] for r in pick("luna", True, False)], pick("luna", True, False)), "model_yes_absent": share([r[m] for r in pick("luna", False, False)], pick("luna", False, False))} for m in C.MAIN}
        none = [r for r in R if r["present"] and not any(r[m] for m in C.MAIN)]
        out["J1"][s]["all_four"] = {"luna_finds": share([r["luna"] for r in none], none)}

    dev_, got = read(OUT / "dev.json"), {tuple(r["id"]): r for r in lines(OUT / "find.jsonl")}
    plan = find_plan(T, cat, boxes)
    if any(p not in got for p in plan):
        sys.exit("find is incomplete; nothing is scored")
    unit, seen = dev_["unit"], {}
    for p in plan:
        r, t = got[p], T[p[1]]
        own = boxes.get((t["image_id"], cat[t["object"]]), [])
        c, iou = place(r, unit, own)
        w, h = r["size"]
        grid = np.zeros((h, w), bool)
        for x, y, bw, bh in own:
            grid[int(y):int(np.ceil(y + bh)), int(x):int(np.ceil(x + bw))] = True
        seen[p] = {**t, "found": r["answer"] != "invalid" and bool(r["answer"]["found"]), "centre": c, "iou50": iou >= 0.5, "chance": float(grid.mean())}
    out["J0"], out["invalid"] = dev_, {"find": sum(r["answer"] == "invalid" for r in got.values())}

    def located(R):
        gap = np.array([100 * (r["centre"] - r["chance"]) for r in R])
        return {**{k: share([r[k] for r in R], R) for k in ("found", "centre", "iou50", "chance")}, "above_chance": ci(lambda i: float(gap[i].mean()), [r["image_id"] for r in R])}
    missed = [seen[p] for p in plan if p[0] == "missed"]
    for m in C.MAIN:
        e = located([r for r in missed if not r[m]])
        out["J2"][m] = {**e, "holds": e["centre"]["lo"] > 50 and e["above_chance"]["lo"] > 0}
    out["J2"]["all_four"] = located([r for r in missed if not any(r[m] for m in C.MAIN)])
    out["J2"]["any"] = located(missed)
    out["J2"]["hits"] = located([seen[p] for p in plan if p[0] == "hit"])
    ab = [seen[p] for p in plan if p[0] == "absent"]
    out["J2"]["absent"] = share([r["found"] for r in ab], ab)
    out["J2"]["general"] = sum(out["J2"][m]["holds"] for m in C.MAIN) >= 3

    inst, src = read(DATA / "sources/instances_val2014.json"), DATA / "sources"
    names, chair = {c["id"]: c["name"] for c in inst["categories"]}, CHAIR(src / "chair_dl/synonyms.txt")
    lists = {tuple(r["id"]): r["answer"] for r in lines(OUT / "omissions.jsonl")}
    own_cap = {r["id"][1]: r["answer"] for r in lines(OM / "luna_cover/captions.jsonl") if r["id"][0] == "base"}
    images = sorted(own_cap)
    if len(images) != 500 or any((m, i) not in lists for m in C.MAIN for i in images):
        sys.exit("omissions are incomplete; nothing is scored")
    out["invalid"]["omissions"] = sum(a == "invalid" for a in lists.values())
    gt = chair.ground_truth(inst, read(src / "annotations/captions_val2014.json"), images)
    objects = lambda text: set(chair.caption_to_words(text)[1])
    present = defaultdict(set)
    for i, c in boxes:
        present[i].add(chair.inverse_synonym_dict[names[c]])
    luna_own = {i: objects(own_cap[i]) for i in images}
    for m in C.MAIN:
        cap = {r["image_id"]: objects(r["caption"]) for r in lines(OM / m / "base/captions.jsonl")}
        left = [{"image_id": i, "o": o} for i in images for o in sorted(present[i] - cap[i])]
        said = {i: set() if lists[m, i] == "invalid" else set().union(*(objects(f"a {x}.") for x in lists[m, i]["objects"])) for i in images}
        named = [{"image_id": i, "o": o} for i in images for o in sorted(said[i])]
        a, b = (np.array([r["o"] in d[r["image_id"]] for r in left], float) for d in (said, luna_own))
        e = out["J3"][m] = {"recall": share(a, left), "own_description": share(b, left), "gain": ci(lambda i: 100 * float((a[i] - b[i]).mean()), [r["image_id"] for r in left]),
                            "precision": share([r["o"] in gt[r["image_id"]] for r in named], named), "already_described": share([r["o"] in cap[r["image_id"]] for r in named], named),
                            "phrases_per_image": float(np.mean([0 if lists[m, i] == "invalid" else len(lists[m, i]["objects"]) for i in images]))}
        e["holds"] = e["gain"]["lo"] > 0
    write_json(OUT / "results.json", out)
    f = lambda e: f"{e['estimate']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]" + (f" n={e['n']}" if "n" in e else "")

    def show(d, name=""):
        if isinstance(d, dict) and "estimate" in d:
            print(name, f(d))
        elif isinstance(d, dict):
            for k, v in d.items():
                show(v, f"{name} {k}")
        else:
            print(name, d)
    show(out)
    print("LUNA_FIND_EVAL_COMPLETE")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["dev", "run", "eval"])
    a.add_argument("--max-usd", type=float, default=10)
    a = a.parse_args()
    evaluate() if a.step == "eval" else (dev if a.step == "dev" else run)(a.max_usd)
