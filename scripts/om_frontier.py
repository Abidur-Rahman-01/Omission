"""Frontier model through the OpenAI API (spec docs/superpowers/specs/2026-12-31-frontier-model.md).

    .venv/Scripts/python.exe -u scripts/om_frontier.py status            (no API call)
    .venv/Scripts/python.exe -u scripts/om_frontier.py pilot             (20 random bench calls, shows the real cost)
    .venv/Scripts/python.exe -u scripts/om_frontier.py run               (bench, follow-up, audit; resumes)
    .venv/Scripts/python.exe -u scripts/om_frontier.py eval              (-> outputs/omission/frontier/<model>/results.json)

Key, model and spending limit come from .env. The key is never printed or saved.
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

import om_luna_audit as L  # noqa: E402

# US dollars per million tokens (input, output), developers.openai.com/api/docs/pricing, read 2026-12-31. Cached input
# is counted at the full price, so the spending shown is an upper estimate.
PRICES = {"gpt-6.3-astra": (8.0, 40.0), "gpt-6.2-sol": (2.0, 10.0), "gpt-6.1-terra": (1.0, 5.0), "gpt-6-luna": (0.1, 0.5)}
ARMS = ("repeat", "iso", "isoshift", "zoom", "iso_absent", "zoom_absent")
STAGES = ("bench", "followup", "audit")
SEED, N_BOOT, GRAY = 17, 2000, (127, 127, 127)
WORKERS = 8


class Stop(RuntimeError):
    pass


def settings(model=None, cap=None):
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip("\"'")
    model = model or env.get("OPENAI_MODEL", "")
    if model not in PRICES:
        sys.exit(f"OPENAI_MODEL must be one of {list(PRICES)}")
    return env.get("OPENAI_API_KEY", ""), model, float(env.get("OPENAI_MAX_USD", 0) if cap is None else cap)


def out_dir(model):
    return ROOT / "outputs/omission/frontier" / model


def load(model, stage):
    path = out_dir(model) / f"{stage}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {tuple(r["task"]): r for r in map(json.loads, lines)}


def cost(model, records):
    a, b = PRICES[model]
    return sum(r["usage"].get("input_tokens", 0) * a + r["usage"].get("output_tokens", 0) * b for r in records) / 1e6


def spent(model):
    return sum(cost(model, load(model, s).values()) for s in STAGES)


def overlaps(w, box):
    x, y, bw, bh = box
    return w[0] < x + bw and x < w[2] and w[1] < y + bh and y < w[3]


def shift_window(window, own_boxes, size, key):
    """An equal window touching no box of the object, or None. Deterministic per question."""
    w, h = window[2] - window[0], window[3] - window[1]
    rng = random.Random(f"{SEED}:{key}")
    for _ in range(500):
        x, y = rng.randint(0, size[0] - w), rng.randint(0, size[1] - h)
        new = (x, y, x + w, y + h)
        if not any(overlaps(new, b) for b in own_boxes):
            return new
    return None


class Data:
    def __init__(self):
        from fcct.io import read_jsonl
        from fcct.rb_data import question_object
        from om_geometry import coco_boxes
        self.rows = read_jsonl(ROOT / "data/fcct/fresh4.jsonl")
        self.object = {r["sample_id"]: question_object(r) for r in self.rows}
        self.areas = json.loads((ROOT / "data/fcct/fresh4_areas.json").read_text(encoding="utf-8"))
        self.cat, self.boxes = coco_boxes(json.loads(
            (ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8")))

    def own(self, image_id, name):
        return self.boxes[(image_id, self.cat[name])]

    def bench(self):
        """(arm, question id, object asked, object of the window, image path)"""
        out = [("full", r["sample_id"], self.object[r["sample_id"]], None, r["image"]) for r in self.rows]
        random.Random(SEED).shuffle(out)
        return out

    def windows(self, image_id, name, sid, size):
        own = self.own(image_id, name)
        w = L.crop_window(max(own, key=lambda b: b[2] * b[3]), size)
        return w, shift_window(w, own, size, sid)

    def followup(self, answers):
        from PIL import Image
        said = {k[1]: r["answer"] for k, r in answers.items()}
        rejected = {}
        for r in self.rows:
            if r["label"] == "no" and said[r["sample_id"]] == "no":
                rejected.setdefault(r["image_id"], []).append(self.object[r["sample_id"]])
        out, dropped = [], 0
        for r in self.rows:
            sid, name = r["sample_id"], self.object[r["sample_id"]]
            if r["label"] != "yes" or said[sid] != "no":
                continue
            with Image.open(ROOT / "data/fcct" / r["image"]) as im:
                shift = self.windows(r["image_id"], name, sid, im.size)[1]
            absent = rejected.get(r["image_id"])
            if shift is None or not absent:
                dropped += 1
                continue
            other = random.Random(f"{SEED}:absent:{sid}").choice(absent)
            out += [(arm, sid, other if arm.endswith("absent") else name, name, r["image"]) for arm in ARMS]
        random.Random(SEED).shuffle(out)
        return out, dropped

    def picture(self, stage, task):
        from PIL import Image
        if stage == "audit":
            return L.picture(task, self.boxes, self.cat)
        arm, sid, _, own, path = task
        im = Image.open(ROOT / "data/fcct" / path).convert("RGB")
        if arm not in ("full", "repeat"):
            image_id = int(Path(path).stem.split("_")[-1])
            window, shift = self.windows(image_id, own, sid, im.size)
            w = shift if arm == "isoshift" else window
            part = im.crop(w)
            if arm.startswith("iso"):
                im = Image.new("RGB", im.size, GRAY)
                im.paste(part, w[:2])
            else:
                s = max(1.0, 512 / max(part.size))
                im = part.resize((max(1, round(part.width * s)), max(1, round(part.height * s))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode()


def body(model, stage, image, name):
    article = "an" if name[0] in "aeiou" else "a"
    text = f"Is there {article} {name} in the image? "
    text += "Answer yes, no, or uncertain if you cannot tell." if stage == "audit" else "Answer yes or no."
    allowed = ["yes", "no", "uncertain"] if stage == "audit" else ["yes", "no"]
    schema = {**L.SCHEMA, "properties": {"answer": {"type": "string", "enum": allowed}}}
    return {"model": model, "store": False, "reasoning": {"effort": "low"}, "max_output_tokens": 2000,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": text},
                       {"type": "input_image", "image_url": "data:image/jpeg;base64," + image, "detail": "high"}]}],
            "text": {"format": {"type": "json_schema", "name": "presence", "strict": True, "schema": schema}}}


def parse(response):
    texts = [c["text"] for o in response.get("output", []) for c in (o.get("content") or []) if c.get("type") == "output_text"]
    try:
        return json.loads(texts[0])["answer"]
    except (IndexError, KeyError, ValueError):
        return "invalid"


def ask(payload, key):
    reason = "no connection"
    for attempt in range(7):
        req = urllib.request.Request("https://api.openai.com/v1/responses", json.dumps(payload).encode(),
                                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as f:
                r = json.load(f)
            return {"answer": parse(r), "status": r.get("status"), "model": r.get("model"), "usage": r.get("usage") or {}}
        except urllib.error.HTTPError as e:
            # the server's message can repeat part of the key, so only its code is shown
            try:
                code = json.loads(e.read().decode(errors="replace"))["error"].get("code")
            except (ValueError, KeyError, AttributeError):
                code = None
            reason = f"HTTP {e.code} {code}"
            if code in ("insufficient_quota", "credit_balance_exhausted") or e.code in (400, 401, 403, 404):
                raise Stop(reason) from None
        except OSError as e:  # URLError, timeouts, dropped connections
            reason = type(e).__name__
        time.sleep(2 ** attempt)
    raise Stop(f"no answer after 7 attempts ({reason})")


def tasks(data, model, stage):
    if stage == "bench":
        return data.bench()
    if stage == "audit":
        return L.tasks(L.plans())
    bench = load(model, "bench")
    if len(bench) < len(data.rows):
        return None
    return data.followup(bench)[0]


def call(data, model, key, cap, stage, limit=None, workers=WORKERS):
    every = tasks(data, model, stage)
    if every is None:
        raise Stop("the bench stage must be complete first")
    done = load(model, stage)
    todo = [t for t in every if tuple(t[:4]) not in done][:limit]
    total = [spent(model)]
    print(f"[{stage}] {len(every)} calls, {len(done)} done, {len(todo)} to run, ${total[0]:.2f} spent, limit ${cap:.2f}", flush=True)
    path = out_dir(model) / f"{stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock, why = threading.Lock(), []

    def one(t):
        if why:
            return
        if total[0] >= cap:
            why.append(f"spending limit ${cap:.2f} reached; raise OPENAI_MAX_USD in .env to go on")
            return
        try:
            r = ask(body(model, stage, data.picture(stage, t), t[2]), key)
        except Exception as e:
            why.append(str(e) if isinstance(e, Stop) else f"{type(e).__name__}: {e}")
            return
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"task": t[:4], **r}) + "\n")
            total[0] += cost(model, [r])
            done[tuple(t[:4])] = r
            if len(done) % 250 == 0:
                print(f"[{stage}] {len(done)}/{len(every)}  ${total[0]:.2f}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    if why:
        raise Stop(why[0])
    return done


def evaluate(data, model):
    import numpy as np
    from fcct.io import write_json
    from fcct.rb_metrics import cluster_bootstrap
    for s in STAGES:
        every, got = tasks(data, model, s), load(model, s)
        if every is None or any(tuple(t[:4]) not in got for t in every):
            sys.exit(f"stage {s} is incomplete; nothing is scored")

    def ci(fn, groups):
        s = cluster_bootstrap(fn, groups, n=N_BOOT, seed=SEED)
        return {k: 100 * float(s[k]) for k in ("estimate", "lo", "hi")}

    bench = {k[1]: r["answer"] for k, r in load(model, "bench").items()}
    y = np.array([r["label"] == "yes" for r in data.rows])
    said = np.array([bench[r["sample_id"]] for r in data.rows])
    group = np.array([str(r["image_id"]) for r in data.rows])
    area = np.array([data.areas.get(r["sample_id"], np.nan) for r in data.rows])
    miss, small = (said == "no")[y], area[y] < np.quantile(area[y], 0.2)
    out = {"model": model, "spent_usd": spent(model),
           "served": sorted({str(r["model"]) for s in STAGES for r in load(model, s).values()}),
           "invalid": {s: sum(r["answer"] == "invalid" for r in load(model, s).values()) for s in STAGES},
           "bench": {"n": [int(y.sum()), int((~y).sum())],
                     "accuracy": ci(lambda i: ((said[i] == "yes") & y[i] | (said[i] == "no") & ~y[i]).mean(), group),
                     "miss_rate": ci(lambda i: miss[i].mean(), group[y]),
                     "false_yes": ci(lambda i: (said[~y][i] == "yes").mean(), group[~y]),
                     "miss_small": 100 * float(miss[small].mean()), "miss_rest": 100 * float(miss[~small].mean())}}
    gap = ci(lambda i: miss[i][small[i]].mean() - miss[i][~small[i]].mean(), group[y])
    out["G1"] = {**gap, "holds": gap["lo"] > 0}

    got = load(model, "followup")
    ids = sorted({k[1] for k in got})
    image = {r["sample_id"]: str(r["image_id"]) for r in data.rows}
    g = np.array([image[i] for i in ids])
    by = {(k[0], k[1]): r["answer"] == "yes" for k, r in got.items()}
    x = {a: np.array([by[(a, i)] for i in ids], dtype=float) for a in ARMS}
    out["followup"] = {"misses": int(miss.sum()), "tested": len(ids), "no_control_window": int(miss.sum()) - len(ids),
                       "yes": {a: ci(lambda i, a=a: x[a][i].mean(), g) for a in ARMS} if ids else {}}
    if ids:
        gaps = {b: ci(lambda i, b=b: (x["iso"][i] - x[b][i]).mean(), g) for b in ("repeat", "isoshift")}
        out["G0"] = {"tested": len(ids), "iso_absent": 100 * float(x["iso_absent"].mean())}
        out["G0"]["holds"] = len(ids) >= 50 and out["G0"]["iso_absent"] <= 10
        out["G2"] = {**{f"iso-{b}": v for b, v in gaps.items()},
                     "holds": out["G0"]["holds"] and all(v["lo"] > 0 and v["estimate"] >= 10 for v in gaps.values())}
    audit = {k: r["answer"] for k, r in load(model, "audit").items()}
    out["open_model_questions_full_image_yes"] = {
        m: {role: 100 * float(np.mean([audit[("full", q["image_id"], q["object"], None)] == "yes" for q in qs if q["role"] == role]))
            for role in ("miss", "hit", "negative")} for m, qs in L.plans().items()}
    write_json(out_dir(model) / "results.json", out)
    print(json.dumps(out, indent=1))
    L.OUT, L.RESULT = out_dir(model) / "audit.jsonl", out_dir(model) / "audit.json"
    L.evaluate()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["status", "pilot", "run", "eval"])
    p.add_argument("--model", help="overrides OPENAI_MODEL")
    p.add_argument("--max-usd", type=float, help="overrides OPENAI_MAX_USD")
    p.add_argument("--stage", choices=STAGES, help="run only this stage; bench and audit may run side by side, each with its own limit")
    p.add_argument("--workers", type=int, default=WORKERS)
    a = p.parse_args()
    step, (key, model, cap) = a.step, settings(a.model, a.max_usd)
    data = Data()
    if step == "eval":
        return evaluate(data, model)
    if step == "status":
        print(f"model {model}, key {'present' if key else 'MISSING'}, ${spent(model):.2f} spent, limit ${cap:.2f}")
        for s in STAGES:
            every = tasks(data, model, s)
            print(f"  {s}: {len(load(model, s))}/{'after bench' if every is None else len(every)}")
        return
    if not key:
        sys.exit("OPENAI_API_KEY is empty in .env")
    try:
        if step == "pilot":
            done = call(data, model, key, cap, "bench", 20)
            if sum(r["answer"] == "invalid" for r in done.values()) > 1:
                raise Stop("more than 1 of the pilot answers is invalid")
            print(f"mean cost per call ${cost(model, done.values()) / len(done):.5f} over {len(done)} calls; "
                  f"invalid {sum(r['answer'] == 'invalid' for r in done.values())}; served {sorted({str(r['model']) for r in done.values()})}")
        else:
            for s in [a.stage] if a.stage else STAGES:
                call(data, model, key, cap, s, workers=a.workers)
    except Stop as e:
        sys.exit(f"FRONTIER_STOPPED {e}")
    print("FRONTIER_COMPLETE")


if __name__ == "__main__":
    main()
