"""Does GPT-6 Luna fail to use evidence it has? (spec docs/superpowers/specs/2026-12-31-luna-evidence-use.md)

    .venv/Scripts/python.exe -u scripts/om_luna_use.py dev|run|eval       (API; key from .env; resumes; -> outputs/omission/luna_use/)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import om_compare as C
import om_luna_find as J

ROOT, OM, DATA, LUNA, SEED, N_BOOT, read, lines = C.ROOT, C.OM, C.DATA, C.LUNA, C.SEED, C.N_BOOT, C.read, C.lines
OUT = OM / "luna_use"
SETS = {"COCO": ("fresh", "fresh2"), "POPE": ("pope",)}
CUES = {"look": "Look at the region [{0}, {1}, {2}, {3}], given as [x_min, y_min, x_max, y_max] in pixels from the top left corner (the image is {w} pixels wide and {h} pixels high). ",
        "attend": "Pay close attention to the part of the image from {l}% to {r}% of its width (from the left) and from {t}% to {b}% of its height (from the top). "}
OUTLINE = "Look inside the red outline. "
ARMS = ("again", "cue_own", "cue_else", "line_own", "line_else", "find")
low = lambda a: str(a).strip().lower().rstrip(".")


def cue(kind, box, size):
    w, h = size
    x0, y0, x1, y1 = box
    pc = lambda v, n: f"{100 * v / n:.0f}"
    return CUES[kind].format(*(round(v) for v in box), w=w, h=h, l=pc(x0, w), r=pc(x1, w), t=pc(y0, h), b=pc(y1, h))


def score(answer):
    """logit of P(yes) at the answer token; None if the answer is neither yes nor no."""
    if low(answer["text"]) not in ("yes", "no"):
        return None
    p = {w: sum(math.exp(v) for t, v in answer["top"] if low(t) == w) for w in ("yes", "no")}
    y = p["yes"] / (p["yes"] + p["no"]) if p["yes"] and p["no"] else (p["yes"] or 1 - p["no"])
    y = min(max(y, 1e-7), 1 - 1e-7)
    return math.log(y / (1 - y))


def rows_of(files):
    from fcct.rb_data import question_object
    repope = read(DATA / "repope_labels.json")
    return [{"id": r["sample_id"], "image": r["image"], "image_id": r["image_id"], "object": question_object(r), "question": r["question"] + " Please answer this question with one word.",
             "present": (repope[r["sample_id"]] if f == "pope" else r["label"]) == "yes"} for f in files for r in (lines(DATA / "fresh3.jsonl") if f == "fresh3" else C.questions(f)) if f != "pope" or r["sample_id"] in repope]


def call_all(todo, path, cap, workers=64):
    """todo: [(id, image path, text(size), outline box or None, 'answer' | 'find')]"""
    import om_frontier as F
    from PIL import Image, ImageDraw
    from om_luna_cover import encoded
    key = F.settings(LUNA)[0]
    files = [p for d, g in ((C.OUT, "luna_*.jsonl"), (OM / "luna_cover", "*.jsonl"), (OM / "luna_find", "*.jsonl"), (OUT, "*.jsonl")) for p in d.glob(g)]
    state = {"usd": F.spent(LUNA) + sum(F.cost(LUNA, lines(p)) for p in files), "n": 0, "invalid": 0}
    have = {json.dumps(r["id"]) for r in lines(path)}
    todo = [t for t in todo if json.dumps(t[0]) not in have]
    random.Random(SEED).shuffle(todo)
    print(f"{path.name}: {len(todo)} calls to run, ${state['usd']:.2f} spent on Luna so far, limit ${cap:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    def parse(response):
        got = [c for o in response.get("output", []) for c in (o.get("content") or []) if c.get("type") == "output_text"]
        if not got:
            return "invalid"
        if got[0].get("logprobs"):
            return {"text": got[0]["text"], "top": [[t["token"], t["logprob"]] for t in got[0]["logprobs"][0]["top_logprobs"]]}
        try:
            return json.loads(got[0]["text"])
        except ValueError:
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
            if t[3]:
                x0, y0, x1, y1 = t[3]
                ImageDraw.Draw(im).rectangle((max(0, x0 - 3), max(0, y0 - 3), min(im.width - 1, x1 + 3), min(im.height - 1, y1 + 3)), outline=(255, 0, 0), width=2)
            payload = F.body(LUNA, "bench", encoded(im), "x")
            payload["input"][0]["content"][0]["text"] = text = t[2](im.size)
            payload["reasoning"] = {"effort": "none"}
            if t[4] == "find":
                payload["text"]["format"].update(name="result", schema=J.BOX)
            else:
                del payload["text"]
                payload.update(include=["message.output_text.logprobs"], top_logprobs=20, max_output_tokens=16)
            r = F.ask(payload, key)
            if t[4] == "answer" and (r["answer"] == "invalid" or score(r["answer"]) is None):
                state["invalid"] += 1
        except Exception as e:
            why.append(str(e) if isinstance(e, F.Stop) else f"{type(e).__name__}: {e}")
            return
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": t[0], "text": text, "size": im.size, **r}) + "\n")
            state["usd"] += F.cost(LUNA, [r])
            state["n"] += 1
            if state["n"] % 2000 == 0:
                print(f"{path.name} {state['n']}/{len(todo)} ${state['usd']:.2f} invalid {state['invalid']} {time.time() - start:.0f}s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(path.name, state, f"{time.time() - start:.0f}s", flush=True)
    if why:
        sys.exit(f"LUNA_USE_STOPPED {why[0]}")


def scores(path):
    """{id: score}; an answer that is neither yes nor no counts as a sure no."""
    out = {}
    for r in lines(path):
        s = None if r["answer"] == "invalid" else score(r["answer"]) if "text" in r["answer"] else 0
        out[json.dumps(r["id"])] = math.log(1e-7) if s is None else s
    return out


def plan(rows, first, cat, boxes):
    """[{miss, absent, own box, moved box}], and the misses left out."""
    from PIL import Image
    from om_frontier import shift_window
    absent, pairs, dropped = defaultdict(list), [], 0
    for r in rows:
        if not r["present"] and (r["image_id"], cat[r["object"]]) not in boxes:
            absent[r["image_id"]].append(r)
    for r in sorted((r for r in rows if r["present"] and first[json.dumps(r["id"])] <= 0), key=lambda r: r["id"]):
        own = boxes.get((r["image_id"], cat[r["object"]]))
        with Image.open(DATA / r["image"]) as f:
            w, h = f.size
        x, y, bw, bh = max(own, key=lambda b: b[2] * b[3]) if own else (0, 0, 0, 0)
        box = (max(0, math.floor(x)), max(0, math.floor(y)), min(w, math.ceil(x + bw)), min(h, math.ceil(y + bh)))
        other = shift_window(box, own, (w, h), r["id"]) if own else None
        if other is None or not absent[r["image_id"]]:
            dropped += 1
            continue
        pairs.append({"miss": r, "absent": random.Random(f"{SEED}:{r['id']}").choice(absent[r["image_id"]]), "own": box, "else": other})
    return pairs, dropped


def arms(pairs, kind, names):
    out = []
    for p in pairs:
        for side in ("miss", "absent"):
            r = p[side]
            for a in names:
                box = p["own"] if a.endswith("own") else p["else"]
                text = ((lambda s, r=r: J.find_text(r["object"], s, "pixels")) if a == "find" else (lambda s, r=r: r["question"]) if a == "again" else
                        (lambda s, r=r: OUTLINE + r["question"]) if a.startswith("line") else (lambda s, r=r, b=box: cue(kind, b, s) + r["question"]))
                out.append(([a if a[:3] != "cue" else f"{a}:{kind}", side, p["miss"]["id"]], r["image"], text, box if a.startswith("line") else None, "find" if a == "find" else "answer"))
    return out


def cut(neg, fpr):
    """Threshold above which a share fpr of the absent objects lies (midpoint, as in the paper)."""
    import numpy as np
    s, k = np.sort(neg)[::-1], round(fpr * len(neg))
    return s[0] if k == 0 else s[-1] - 1 if k >= len(s) else (s[k - 1] + s[k]) / 2


def recovered(miss, neg, first_neg):
    return 100 * float((miss > cut(neg, float((first_neg > 0).mean()))).mean())


def dev(cap):
    import numpy as np
    from fcct.io import write_json
    rows = random.Random(SEED).sample(rows_of(("fresh3",)), 3000)
    call_all([(r["id"], r["image"], lambda s, r=r: r["question"], None, "answer") for r in rows], OUT / "dev_first.jsonl", cap)
    first = scores(OUT / "dev_first.jsonl")
    pairs, dropped = plan(rows, first, *J.coco())
    call_all(sum((arms(pairs, k, ("cue_own", "cue_else")) for k in CUES), []) + arms(pairs, "", ("again",)), OUT / "dev_arms.jsonl", cap)
    got = scores(OUT / "dev_arms.jsonl")
    v = lambda a, side: np.array([got[json.dumps([a, side, p["miss"]["id"]])] for p in pairs])
    f0 = np.array([first[json.dumps(p["absent"]["id"])] for p in pairs])
    out = {a: {"recovered": recovered(v(a, "miss"), v(a, "absent"), f0), "yes": 100 * float((v(a, "miss") > 0).mean()), "yes_absent": 100 * float((v(a, "absent") > 0).mean())}
           for a in ("again", *(f"cue_{w}:{k}" for k in CUES for w in ("own", "else")))}
    kind = max(CUES, key=lambda k: out[f"cue_own:{k}"]["recovered"] - out[f"cue_else:{k}"]["recovered"])
    write_json(OUT / "dev.json", {"pairs": len(pairs), "dropped": dropped, "arms": out, "cue": kind})
    print(json.dumps(read(OUT / "dev.json"), indent=1))


def run(cap):
    kind = read(OUT / "dev.json")["cue"]
    for name, files in SETS.items():
        rows = rows_of(files)
        call_all([(r["id"], r["image"], lambda s, r=r: r["question"], None, "answer") for r in rows], OUT / f"{name}_first.jsonl", cap)
        pairs, dropped = plan(rows, scores(OUT / f"{name}_first.jsonl"), *J.coco())
        print(name, len(pairs), "misses,", dropped, "left out", flush=True)
        call_all(arms(pairs, kind, ARMS), OUT / f"{name}_arms.jsonl", cap)
    print("LUNA_USE_RUN_COMPLETE")


def evaluate():
    import numpy as np
    from fcct.io import write_json
    from fcct.rb_metrics import auroc, cluster_bootstrap
    (cat, boxes), dev_, out = J.coco(), read(OUT / "dev.json"), {}
    kind = dev_["cue"]
    for name, files in SETS.items():
        rows, first = rows_of(files), scores(OUT / f"{name}_first.jsonl")
        pairs, dropped = plan(rows, first, cat, boxes)
        got, raw = scores(OUT / f"{name}_arms.jsonl"), {json.dumps(r["id"]): r for r in lines(OUT / f"{name}_arms.jsonl")}
        g = np.array([str(p["miss"]["image_id"]) for p in pairs])
        ci = lambda f: {k: float(v) for k, v in cluster_bootstrap(f, g, n=N_BOOT, seed=SEED).items() if k in ("estimate", "lo", "hi")}
        full = {a: a if a[:3] != "cue" else f"{a}:{kind}" for a in ARMS}
        X = {a: {s: np.array([got[json.dumps([full[a], s, p["miss"]["id"]])] for p in pairs]) for s in ("miss", "absent")} for a in ARMS if a != "find"}
        f0 = np.array([first[json.dumps(p["absent"]["id"])] for p in pairs])
        rec = lambda a: lambda i: recovered(X[a]["miss"][i], X[a]["absent"][i], f0[i])
        au = lambda a, i: 100 * auroc(np.concatenate([X[a]["miss"][i], X[a]["absent"][i]]), np.repeat([True, False], len(i)))
        y, s = np.array([r["present"] for r in rows]), np.array([first[json.dumps(r["id"])] for r in rows])
        e = out[name] = {"questions": len(rows), "accuracy": 100 * float(((s > 0) == y).mean()), "missed": int((y & (s <= 0)).sum()), "present": int(y.sum()), "false_yes": 100 * float((s[~y] > 0).mean()), "auroc": 100 * auroc(s, y),
                         "tested": len(pairs), "left_out": dropped, "fpr": 100 * float((f0 > 0).mean()), "same_decision_absent": 100 * float(((X["again"]["absent"] > 0) == (f0 > 0)).mean()),
                         "arms": {a: {"recovered": ci(rec(a)), "yes": ci(lambda i, a=a: 100 * float((X[a]["miss"][i] > 0).mean())), "yes_absent": ci(lambda i, a=a: 100 * float((X[a]["absent"][i] > 0).mean())), "auroc": au(a, np.arange(len(g)))} for a in X}}
        for w in ("cue", "line"):
            for b in ("again", f"{w}_else"):
                e[f"{w}_own-{b}"] = {"recovered": ci(lambda i: rec(f"{w}_own")(i) - rec(b)(i)), "yes": ci(lambda i: 100 * float((X[f"{w}_own"]["miss"][i] > 0).mean() - (X[b]["miss"][i] > 0).mean())), "auroc": ci(lambda i: au(f"{w}_own", i) - au(b, i))}
        hit, found, absent, chance = [], [], [], []
        for p in pairs:
            r, own = raw[json.dumps(["find", "miss", p["miss"]["id"]])], boxes[p["miss"]["image_id"], cat[p["miss"]["object"]]]
            a, (w, h) = raw[json.dumps(["find", "absent", p["miss"]["id"]])]["answer"], r["size"]
            grid = np.zeros((h, w), bool)
            for x, yy, bw, bh in own:
                grid[int(yy):int(np.ceil(yy + bh)), int(x):int(np.ceil(x + bw))] = True
            hit.append(J.place(r, "pixels", own)[0]); found.append(r["answer"] != "invalid" and r["answer"]["found"]); absent.append(a != "invalid" and a["found"]); chance.append(grid.mean())
        hit, found, absent, chance = (np.array(v, float) for v in (hit, found, absent, chance))
        e["find"] = {**{k: ci(lambda i, v=v: 100 * float(v[i].mean())) for k, v in (("located", hit), ("found", found), ("found_absent", absent), ("chance", chance))}, "above_chance": ci(lambda i: 100 * float((hit - chance)[i].mean()))}
        both = lambda d, k, bar: all(e[f"{d}-{b}"][k]["lo"] > 0 and e[f"{d}-{b}"][k]["estimate"] >= bar for b in ("again", d.split("_")[0] + "_else"))
        e["rules"] = {"U0": e["same_decision_absent"] >= 90, "U1": both("cue_own", "recovered", 10), "U1_outline": both("line_own", "recovered", 10), "U2": e["find"]["above_chance"]["estimate"] >= 10 and e["find"]["above_chance"]["lo"] > 0,
                      "U3": both("cue_own", "auroc", 0)}
    out["dev"] = dev_
    # U4: the paper's read-out against Luna on the same small objects
    from om_review_eval import Context
    luna, out["U4"] = {r["id"]: r["answer"] == "yes" for r in lines(C.OUT / "luna_fresh.jsonl")}, {}
    for m in C.MAIN:
        ctx = Context(m)
        ids = [r["sample_id"] for r in ctx.rows["fresh"]]
        L, Q, O, neg, small = np.array([luna[i] for i in ids]), ctx.Q > ctx.tau, ctx.O["fresh"] > 0, ~ctx.y, ctx.small_pos
        ci = lambda f: {k: float(v) for k, v in cluster_bootstrap(f, ctx.groups, n=N_BOOT, seed=SEED).items() if k in ("estimate", "lo", "hi")}
        rate = lambda S, mask: 100 * float(S[mask].mean())
        out["U4"][m] = {"answer": [rate(O, small), rate(O, neg)], "readout": [rate(Q, small), rate(Q, neg)], "luna": [rate(L, small), rate(L, neg)],
                        **{f"{n}_minus_luna_{k}": ci(lambda i, S=S, mask=mask: 100 * float(S[i][mask[i]].mean() - L[i][mask[i]].mean())) for n, S in (("readout", Q), ("answer", O)) for k, mask in (("recall_small", small), ("false_yes", neg))}}
    write_json(OUT / "results.json", out)
    print(json.dumps(out, indent=1))
    print("LUNA_USE_EVAL_COMPLETE")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["dev", "run", "eval"])
    a.add_argument("--max-usd", type=float, default=10)
    a = a.parse_args()
    evaluate() if a.step == "eval" else (dev if a.step == "dev" else run)(a.max_usd)
