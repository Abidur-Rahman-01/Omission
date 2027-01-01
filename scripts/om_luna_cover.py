"""GPT-6 Luna in the coverage, resolution, caption and pasted-object tests (spec docs/superpowers/specs/2026-12-31-luna-coverage.md).

    .venv/Scripts/python.exe -u scripts/om_luna_cover.py run [--limit N]     (API; key from .env; resumes)
    .venv/Scripts/python.exe -u scripts/om_luna_cover.py eval                (-> outputs/omission/luna_cover/results.json)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import om_compare as C  # sets the paths and the offline mode

ROOT, OM, DATA, LUNA, SEED, N_BOOT = C.ROOT, C.OM, C.DATA, C.LUNA, C.SEED, C.N_BOOT
read, lines = C.read, C.lines
OUT = OM / "luna_cover"
SCALES = {"half": 0.5, "base": 1.0, "high": 2.0}
CAPTION, CAPTION_TOKENS, CELL = "Please describe this image in detail.", 256, 32
STAGES = ("pope", "captions", "synth")


def resized(image, scale):
    from PIL import Image
    from fcct.om_views import scaled_size
    how = Image.Resampling.NEAREST if image.mode == "L" else Image.Resampling.BICUBIC
    return image if scale == 1 else image.resize(scaled_size(image.size, scale), how)


def patches(size):
    w, h = size
    n = math.ceil(w / CELL) * math.ceil(h / CELL)
    if max(w, h) > 2048 or n > 2500:
        raise ValueError(f"{size} would be resized by the API")
    return n


def covered(mask):
    """Number of 32-px patches that a boolean pixel mask touches; the last row and column may be partial."""
    import numpy as np
    h, w = mask.shape
    full = np.zeros((math.ceil(h / CELL) * CELL, math.ceil(w / CELL) * CELL), bool)
    full[:h, :w] = mask
    return int(full.reshape(full.shape[0] // CELL, CELL, -1, CELL).any((1, 3)).sum())


def encoded(image):
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def pope_rows():
    kept = read(DATA / "repope_labels.json")
    return [r for r in C.questions("pope") if r["sample_id"] in kept]


def units(have):
    """Groups of calls that share pictures: (stage, pictures(), [(id, picture name, text)])."""
    from PIL import Image
    from fcct.data import QUESTION
    suffix, by = read(ROOT / "configs/rethink.json")["prompt_suffix"], defaultdict(list)
    rows = pope_rows()
    for r in rows:
        by[r["image"]].append(r)

    def scaled(path, config):
        def load():
            with Image.open(DATA / path) as f:
                return {config: resized(f.convert("RGB"), SCALES[config])}
        return load

    def pasted(item):
        def load():
            from om_synth import name_of, views
            return {name_of(c): v[0] for c, v in views(item).items()}
        return load

    out = []
    for path, rs in by.items():
        out += [("pope", scaled(path, c), [([c, r["sample_id"]], c, r["question"] + suffix) for r in rs]) for c in ("half", "high")]
        out += [("captions", scaled(path, c), [([c, rs[0]["image_id"]], c, CAPTION)]) for c in ("base", "high")]
    from om_synth import CELLS, name_of
    for item in read(OM / "synth/v2/plan.json")["test"]:
        out.append(("synth", pasted(item), [([item["item"], name_of(c), side], name_of(c), QUESTION.format(object=item[side]))
                                            for c in CELLS for side in ("category", "absent")]))
    out = [(s, p, [q for q in qs if json.dumps(q[0]) not in have[s]]) for s, p, qs in out]
    return [u for u in out if u[2]]


def run(limit, workers, cap):
    import om_frontier as F
    key, records = F.settings(LUNA)[0], {s: lines(OUT / f"{s}.jsonl") for s in STAGES}
    usd = F.spent(LUNA) + sum(F.cost(LUNA, lines(p)) for p in C.OUT.glob("luna_*.jsonl")) + sum(F.cost(LUNA, r) for r in records.values())
    todo = units({s: {json.dumps(r["id"]) for r in rs} for s, rs in records.items()})
    random.Random(SEED).shuffle(todo)
    if limit:  # a pilot: a few groups of every stage, first calls only
        todo = [(s, p, q[:2]) for stage in STAGES for s, p, q in [u for u in todo if u[0] == stage][:limit]]
    total = sum(len(u[2]) for u in todo)
    print(f"{total} calls to run, ${usd:.2f} spent on Luna so far, limit ${cap:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    state, lock, why, start = {"usd": usd, "n": 0, "invalid": 0}, threading.Lock(), [], time.time()

    def text_or_answer(response):
        got = [c["text"] for o in response.get("output", []) for c in (o.get("content") or []) if c.get("type") == "output_text"]
        if not got:
            return "invalid"
        try:
            return json.loads(got[0])["answer"]
        except (ValueError, KeyError, TypeError):
            return got[0]
    F.parse = text_or_answer  # captions are free text; yes/no answers stay restricted by the schema

    def one(unit):
        stage, load, qs = unit
        pictures = {}
        for i, name, text in qs:
            if why:
                return
            if state["usd"] >= cap:
                why.append("spending limit reached")
                return
            try:
                pictures = pictures or load()
                payload = F.body(LUNA, "bench", encoded(pictures[name]), "x")
                payload["input"][0]["content"][0]["text"] = text
                if stage == "captions":
                    del payload["text"]
                r = F.ask(payload, key)
                if stage != "captions" and r["answer"] not in ("yes", "no"):
                    r["answer"] = "invalid"
            except Exception as e:
                why.append(str(e) if isinstance(e, F.Stop) else f"{type(e).__name__}: {e}")
                return
            with lock:
                with (OUT / f"{stage}.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": i, "text": text, "patches": patches(pictures[name].size), **r}) + "\n")
                state["usd"] += F.cost(LUNA, [r])
                state["n"] += 1
                state["invalid"] += r["answer"] == "invalid"
                if state["n"] % 2000 == 0:
                    print(f"{state['n']}/{total} ${state['usd']:.2f} invalid {state['invalid']} {time.time() - start:.0f}s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(state, f"{time.time() - start:.0f}s", flush=True)
    if why:
        sys.exit(f"LUNA_COVER_STOPPED {why[0]}")
    print("LUNA_COVER_RUN_COMPLETE")


def evaluate():
    import numpy as np
    from PIL import Image
    from fcct.io import write_json
    from fcct.om_analysis import coverage_x, law_fit, logistic_predict, universality
    from fcct.om_views import box_mask
    from fcct.rb_data import question_object
    from fcct.rb_metrics import cluster_bootstrap
    from om_geometry import coco_boxes
    from om_review_response import adequacy
    stat = lambda f, g: cluster_bootstrap(f, g, n=N_BOOT, seed=SEED)
    rows, repope, areas = pope_rows(), read(DATA / "repope_labels.json"), read(DATA / "object_areas.json")
    ids, group = [r["sample_id"] for r in rows], np.array([str(r["image_id"]) for r in rows])
    got = {(r["id"][0], r["id"][1]): r for r in lines(OUT / "pope.jsonl")}
    got |= {("base", r["id"]): r for r in lines(C.OUT / "luna_pope.jsonl")}
    if any((c, i) not in got for c in SCALES for i in ids):
        sys.exit("pope is incomplete; nothing is scored")
    out = {"invalid": {c: sum(got[c, i]["answer"] == "invalid" for i in ids) for c in SCALES}, "questions": len(ids)}
    said = {c: np.array([got[c, i]["answer"] == "yes" for i in ids]) for c in SCALES}
    y = np.array([repope[i] == "yes" for i in ids])
    instances = read(DATA / "sources/instances_val2014.json")
    cat, boxes = coco_boxes(instances)
    size = {}
    for r in rows:
        if r["image"] not in size:
            with Image.open(DATA / r["image"]) as f:
                size[r["image"]] = f.size

    def k_of(size_, own, scale):
        return covered(np.asarray(resized(box_mask(size_, own), scale)) > 0)

    # D0: billed tokens against the documented patches
    from fcct.om_views import scaled_size
    grid = {c: np.array([patches(scaled_size(size[r["image"]], s) if s != 1 else size[r["image"]]) for r in rows]) for c, s in SCALES.items()}
    bill = {c: np.array([got[c, i]["usage"]["input_tokens"] for i in ids]) for c in SCALES}
    off = {c: (bill[c] - bill["base"]) - (np.ceil(1.2 * grid[c] - 1e-9) - np.ceil(1.2 * grid["base"] - 1e-9)) for c in ("half", "high")}
    out["D0"] = {c: {"within_1": 100 * float((abs(v) <= 1).mean()), "max_abs": float(abs(v).max())} for c, v in off.items()}
    out["D0"]["holds"] = all(out["D0"][c]["within_1"] >= 99 for c in off)
    out["patches_per_image"] = {c: float(np.median([patches(scaled_size(z, s) if s != 1 else z) for z in size.values()])) for c, s in SCALES.items()}

    # D1 and D5: coverage
    key = [(r["image_id"], cat[question_object(r)]) for r in rows]
    sel = y & np.array([k in boxes for k in key])
    area, idx = np.array([areas.get(i, np.nan) for i in ids]), np.flatnonzero(sel)
    k = {c: np.array([k_of(size[rows[j]["image"]], boxes[key[j]], s) for j in idx]) for c, s in SCALES.items()}
    out["R2"], out["fit"] = {}, {}
    for c in SCALES:
        miss, bins = ~said[c][idx], []
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)):  # as om_analyze.py
            b = (k[c] >= lo) & (k[c] < hi)
            if b.sum() >= 10:
                bins.append({"lo": lo, "hi": hi, "n": int(b.sum()), "miss_rate": 100 * float(miss[b].mean()), "median_tokens": float(np.median(k[c][b]))})
        out["R2"][c] = {"tokens_law": law_fit(coverage_x(k[c]), miss, group[idx], N_BOOT), "area_law": law_fit(np.log2(area[idx]), miss, group[idx], N_BOOT),
                        "bins": bins, "median_tokens": float(np.median(k[c])), "n": len(idx)}
        out["fit"][c] = adequacy(k[c].astype(float), np.log2(area[idx]), miss.astype(float), group[idx])
    base = out["R2"]["base"]["tokens_law"]
    out["out_of_sample"] = {}
    for c in ("half", "high"):
        x, miss = coverage_x(k[c]), ~said[c][idx]
        p = 100 * float(logistic_predict(np.array([base["intercept"], base["slope"]]), np.stack([np.ones_like(x), x], 1)).mean())
        o = stat(lambda i: 100 * float(miss[i].mean()), group[idx])
        out["out_of_sample"][c] = {"predicted_miss_rate": p, "observed": o, "holds": bool(o["lo"] <= p <= o["hi"])}
    out["D1"] = {"holds": all(out["R2"][c]["tokens_law"]["slope_hi"] < 0 for c in SCALES)}
    laws = {m: np.load(OM / m / "law_data.npz") for m in C.MAIN}
    u = universality({**{m: (d["x"], d["miss"]) for m, d in laws.items()}, "luna": (coverage_x(k["base"]), ~said["base"][idx])})
    out["common_slope_five"] = u["lrt_slope_only"]

    # D2: resolution
    q = np.quantile(area[sel & np.isfinite(area)], [0.4])[0]
    small = sel & np.isfinite(area) & (area < q)
    out["R3"] = {}
    for c in ("half", "high"):
        d = said[c].astype(float) - said["base"]
        e = {"recall_q1q2": stat(lambda i: 100 * float(d[i][small[i]].mean()), group), "fpr": stat(lambda i: 100 * float(d[i][~y[i]].mean()), group)}
        e["levels"] = {n: [100 * float(said[a][m].mean()) for a in ("base", c)] for n, m in (("recall", small), ("fpr", ~y))}
        e["repairs_omissions"] = bool(e["recall_q1q2"]["estimate"] >= 5 and e["recall_q1q2"]["lo"] > 0)
        out["R3"][c] = e

    # D3: captions, as om_captions_eval.py
    from transformers import AutoTokenizer
    from fcct.om_chair import CHAIR
    from fcct.vlm import MODELS
    raw = {(r["id"][0], r["id"][1]): r for r in lines(OUT / "captions.jsonl")}
    images = sorted({r["image_id"] for r in rows})
    if len(images) != 500 or any((c, i) not in raw or raw[c, i]["answer"] == "invalid" for c in ("base", "high") for i in images):
        sys.exit("captions are incomplete; nothing is scored")
    tok = AutoTokenizer.from_pretrained(MODELS["qwen"]["repo"], revision=MODELS["qwen"]["revision"], local_files_only=True)
    source, names = DATA / "sources", {c["id"]: c["name"] for c in instances["categories"]}
    chair = CHAIR(source / "chair_dl/synonyms.txt")
    gt = chair.ground_truth(instances, read(source / "annotations/captions_val2014.json"), images)
    size_of, own = {r["image_id"]: size[r["image"]] for r in rows}, defaultdict(dict)
    for (i, c), b in boxes.items():
        own[i][c] = b
    pairs = [(i, c) for i in images for c in sorted(own[i])]
    where = np.array([images.index(i) for i, _ in pairs])
    out["captions"], per = {}, {}
    for c in ("base", "high"):
        cut, long = {}, 0
        for i in images:
            t = tok(raw[c, i]["answer"], add_special_tokens=False)["input_ids"]
            long += len(t) > CAPTION_TOKENS
            cut[i] = tok.decode(t[:CAPTION_TOKENS]) if len(t) > CAPTION_TOKENS else raw[c, i]["answer"]
        s = chair.score(cut, gt)
        omitted = np.array([chair.inverse_synonym_dict[names[g]] not in set(s["per_image"][i]["mentioned"]) for i, g in pairs])
        cov = np.array([k_of(size_of[i], own[i][g], SCALES[c]) for i, g in pairs])
        per[c] = (omitted, np.array([len(s["per_image"][i]["hallucinated"]) for i in images]), np.array([len(chair.caption_to_words(cut[i])[1]) for i in images]))
        out["captions"][c] = {"CHAIR_s": s["CHAIR_s"], "CHAIR_i": s["CHAIR_i"], "object_recall": 100 * float((~omitted).mean()), "cut_captions": int(long),
                              "mean_words": float(np.mean([len(v.split()) for v in cut.values()])), "omission_law": law_fit(coverage_x(cov), omitted, np.array([str(i) for i, _ in pairs]), N_BOOT)}
    (oa, ha, na), (ob, hb, nb) = per["base"], per["high"]

    def recall_change(i):
        w = np.bincount(i, minlength=500)[where]
        return 100 * float(((oa.astype(float) - ob) * w).sum() / w.sum())
    unit = np.arange(500)
    out["captions"]["delta"] = {"object_recall": stat(recall_change, unit), "CHAIR_i": stat(lambda i: 100 * float(hb[i].sum() / nb[i].sum() - ha[i].sum() / na[i].sum()), unit)}

    # D4: pasted objects, at the model's own threshold (a yes is margin 1, a no is margin -1)
    from om_synth import CELLS, SIZES, bootstrap, contrasts, misses, name_of
    ans = {tuple(r["id"]): r["answer"] == "yes" for r in lines(OUT / "synth.jsonl")}
    items = [i["item"] for i in read(OM / "synth/v2/plan.json")["test"]]
    if any((i, name_of(c), s) not in ans for i in items for c in CELLS for s in ("category", "absent")):
        sys.exit("synth is incomplete; nothing is scored")
    P, N = (np.array([[1.0 if ans[i, name_of(c), s] else -1.0 for c in CELLS] for i in items]) for s in ("category", "absent"))
    at, m = {c: j for j, c in enumerate(CELLS)}, 100 * misses(P, N, True)
    diff = lambda ps: lambda p, n: 100 * np.mean([(lambda v: v[at[a]] - v[at[b]])(misses(p, n, True)) for a, b in ps])
    out["synth"] = {"cells": {name_of(c): {"miss": float(m[j]), "false_yes": float(100 * (N[:, j] > 0).mean())} for c, j in at.items()}, "invalid": sum(r["answer"] == "invalid" for r in lines(OUT / "synth.jsonl")),
                    "S0": bool(m[at[2, 224, 56]] <= 20 and 5 <= m.mean() <= 95), **{r: bootstrap(P, N, diff(contrasts(r))) for r in ("S1", "S2", "S3")}}
    out["synth"]["S1_by_size"] = {s: float(np.mean([m[at[1, s, d]] - m[at[2, s, d]] for d in (28, 56)])) for s in SIZES}
    out["synth"]["D4"] = out["synth"]["S0"] and out["synth"]["S1"]["lo"] > 0

    # Saved answers on the first fresh set, for the figure and table that use it
    fr, fa = C.questions("fresh"), read(DATA / "fresh_areas.json")
    fans = {r["id"]: r["answer"] == "yes" for r in lines(C.OUT / "luna_fresh.jsonl")}
    fy, fs = np.array([r["label"] == "yes" for r in fr]), np.array([fans[r["sample_id"]] for r in fr])
    a, sp = np.array([fa.get(r["sample_id"], np.nan) for r in fr]), np.array([r["split"] for r in fr])
    fsmall = fy & (a < np.quantile(a[fy], 0.2))
    out["fresh"] = {"n": len(fr), "small": int(fsmall.sum()), "recall_small": 100 * float(fs[fsmall].mean()), "recall_all": 100 * float(fs[fy].mean()),
                    "fpr": {"all": 100 * float(fs[~fy].mean()), **{t: 100 * float(fs[~fy & (sp == t)].mean()) for t in ("random", "popular", "adversarial")}}}
    write_json(OUT / "results.json", out)
    print(json.dumps({q: v for q, v in out.items() if q != "fit"}, indent=1))
    print("LUNA_COVER_EVAL_COMPLETE")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["run", "eval"])
    a.add_argument("--limit", type=int, help="pilot: this many groups of each stage, two calls each")
    a.add_argument("--workers", type=int, default=64)
    a.add_argument("--max-usd", type=float, default=10)
    a = a.parse_args()
    run(a.limit, a.workers, a.max_usd) if a.step == "run" else evaluate()
