"""Blind label audit of the restoration test by gpt-6-luna (spec docs/superpowers/specs/2026-12-29-luna-label-audit.md).

    OPENAI_API_KEY=... .venv/Scripts/python.exe -u scripts/om_luna_audit.py run [--limit 100]
    .venv/Scripts/python.exe -u scripts/om_luna_audit.py eval     (-> outputs/omission/luna_audit.json)

The key is read from the environment only and is never written. Runs resume; they stop at the first quota error.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL = "gpt-6-luna"
MODELS = ["llava", "qwen", "qwen7b", "internvl"]
RESTORE = ROOT / "outputs/omission/restore"
OUT = ROOT / "outputs/omission/luna/answers.jsonl"
RESULT = ROOT / "outputs/omission/luna_audit.json"  # scripts/om_frontier.py redirects OUT and RESULT
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no", "uncertain"]}},
          "required": ["answer"], "additionalProperties": False}


def plans():
    return {m: json.loads((RESTORE / m / "test_plan.json").read_text(encoding="utf-8"))["questions"] for m in MODELS}


def tasks(plan):
    """Unique blind calls as (kind, image id, object asked, object whose box is cropped or None, image path)."""
    full, crop = {}, {}
    for qs in plan.values():
        first = {}
        for q in qs:
            full[("full", q["image_id"], q["object"], None)] = q["image"]
            if q["role"] != "negative":
                first[q["sample_id"]] = q["object"]
        for q in qs:
            if q["role"] == "negative":
                own = first[q["paired_with"]]
                if ("crop", q["image_id"], own, own) not in crop:
                    crop[("crop", q["image_id"], own, own)] = q["image"]
                    crop[("crop", q["image_id"], q["object"], own)] = q["image"]
    out = [(*k, v) for k, v in sorted({**full, **crop}.items(), key=str)]
    random.Random(17).shuffle(out)
    return out


def crop_window(box, size):
    """Largest box padded by half its size per side, at least 64 px, clipped to the image."""
    x, y, w, h = box
    cx, cy, W, H = x + w / 2, y + h / 2, max(64, 2 * w), max(64, 2 * h)
    return (int(max(0, cx - W / 2)), int(max(0, cy - H / 2)),
            int(min(size[0], cx + W / 2) + 0.999), int(min(size[1], cy + H / 2) + 0.999))


def picture(task, boxes, cat_ids):
    from PIL import Image
    kind, image_id, _, own, path = task
    im = Image.open(ROOT / "data/fcct" / path).convert("RGB")
    if kind == "crop":
        box = max(boxes[(image_id, cat_ids[own])], key=lambda b: b[2] * b[3])
        im = im.crop(crop_window(box, im.size))
        s = 512 / max(im.size)
        if s > 1:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


class Quota(RuntimeError):
    pass


def ask(image, name, key):
    article = "an" if name[0] in "aeiou" else "a"
    text = f"Is there {article} {name} in the image? Answer yes, no, or uncertain if you cannot tell."
    body = {"model": MODEL, "store": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": text},
                       {"type": "input_image", "image_url": "data:image/jpeg;base64," + image, "detail": "high"}]}],
            "text": {"format": {"type": "json_schema", "name": "presence", "strict": True, "schema": SCHEMA}}}
    for attempt in range(6):
        req = urllib.request.Request("https://api.openai.com/v1/responses", json.dumps(body).encode(),
                                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
            texts = [c["text"] for o in r["output"] for c in (o.get("content") or []) if c.get("type") == "output_text"]
            return json.loads(texts[0])["answer"], r["model"], r["usage"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if "insufficient_quota" in detail or e.code in (400, 401, 403, 404):
                raise Quota(f"HTTP {e.code}: {detail[:300]}") from None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("no answer after 6 attempts")


def run(limit):
    from om_geometry import coco_boxes
    key = os.environ["OPENAI_API_KEY"]
    cat_ids, boxes = coco_boxes(json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(json.loads(x)["task"]) for x in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
    every = tasks(plans())
    todo = [t for t in every if t[:4] not in done][:limit]
    print(f"{len(every)} calls, {len(done)} done, {len(todo)} to run", flush=True)
    lock, stop, usage = threading.Lock(), threading.Event(), {"input_tokens": 0, "output_tokens": 0}

    def one(t):
        if stop.is_set():
            return
        try:
            answer, served, used = ask(picture(t, boxes, cat_ids), t[2], key)
        except Exception as e:
            stop.set()
            print(f"STOPPED {e}", flush=True)
            return
        with lock, OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"task": t[:4], "answer": answer, "model": served, "usage": used}) + "\n")
            for k in usage:
                usage[k] += used[k]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, todo))
    print("usage this run", usage, "LUNA_AUDIT_STOPPED" if stop.is_set() else "LUNA_AUDIT_COMPLETE", flush=True)
    sys.exit(1 if stop.is_set() else 0)


def evaluate():
    import numpy as np
    import om_restore_eval as E
    from fcct.io import write_json
    from fcct.rb_metrics import cluster_bootstrap
    plan = plans()
    got = {tuple(r["task"]): r["answer"] for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())}
    missing = [t for t in tasks(plan) if t[:4] not in got]
    if missing:
        sys.exit(f"incomplete: {len(missing)} calls missing; no audit score is computed")
    roles = {}
    for qs in plan.values():
        for q in qs:
            roles.setdefault((q["image_id"], q["object"]), set()).add(q["role"])
    crops = [(k, a) for k, a in got.items() if k[0] == "crop"]
    hit = [a == "yes" for k, a in crops if k[2] == k[3] and roles[(k[1], k[2])] == {"hit"}]
    absent = [a == "yes" for k, a in crops if k[2] != k[3]]
    out = {"L0": {"hit_yes": 100 * float(np.mean(hit)), "absent_yes": 100 * float(np.mean(absent)), "n": [len(hit), len(absent)]}}
    out["L0"]["holds"] = out["L0"]["hit_yes"] >= 90 and out["L0"]["absent_yes"] <= 10
    alpha = json.loads((RESTORE / "alpha.json").read_text(encoding="utf-8"))["alpha"]
    for m in MODELS:
        qs = plan[m]
        ok = np.array([got[("full", q["image_id"], q["object"], None)] == "no" if q["role"] == "negative" else
                       "yes" in (got[("full", q["image_id"], q["object"], None)], got[("crop", q["image_id"], q["object"], q["object"])])
                       for q in qs])
        d = E.load(m, "test")
        # the plan lists every positive directly before its absent question
        if any(b.get("paired_with") != a["sample_id"] for a, b in zip(qs[::2], qs[1::2])):
            raise ValueError("pairs are not adjacent")
        keep = np.repeat(ok[::2] & ok[1::2], 2)
        idx = np.flatnonzero(keep)
        a = alpha[m]
        gaps = {}
        for rule, x, shift in (("A1", f"boost:own:x{a}", f"boost:shift:x{a}"), ("A4", "isolate:own", "isolate:shift")):
            for y in ("sham", shift) + ((f"boost:rand:x{a}",) if rule == "A1" else ()):
                s = cluster_bootstrap(lambda i: E.share(d, x, "miss", idx[i]) - E.share(d, y, "miss", idx[i]),
                                      d["group"][idx], n=E.N_BOOT, seed=E.SEED)
                gaps[f"{rule}:own-{y}"] = {k: s[k] for k in ("estimate", "lo", "hi")}
        holds = {r: all(g["lo"] > 0 and (g["estimate"] >= 10 or "rand" in n) for n, g in gaps.items() if n.startswith(r)) for r in ("A1", "A4")}
        out[m] = {"passed": {r: 100 * float(ok[d["role"] == r].mean()) for r in ("miss", "hit", "negative")},
                  "pairs_kept": int(keep.sum() // 2), "misses_kept": int((d["role"][idx] == "miss").sum()), "gaps": gaps, "holds": holds}
    write_json(RESULT, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["run", "eval"])
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.limit) if a.step == "run" else evaluate()
