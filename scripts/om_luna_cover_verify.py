"""Second scorer for om_luna_cover.py: raw answers -> point estimates, with separate code (no import from the scorer or fcct).

    .venv/Scripts/python.exe scripts/om_luna_cover_verify.py

Patches are counted from box corners by integer arithmetic, not from pixel masks. Intervals come from an own bootstrap and may differ by 0.6 points.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OM, DATA = ROOT / "outputs/omission", ROOT / "data/fcct"
js = lambda p: json.loads(p.read_text(encoding="utf-8"))
jl = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
R, bad, n = js(OM / "luna_cover/results.json"), [], 0


def same(name, mine, theirs, tol=0.051):
    global n
    n += 1
    if not abs(mine - theirs) <= tol:
        bad.append(name)
        print("DIFFERS", name, mine, theirs)


rep, inst = js(DATA / "repope_labels.json"), js(DATA / "sources/instances_val2014.json")
cat = {c["name"]: c["id"] for c in inst["categories"]}
box = defaultdict(list)
for a in inst["annotations"]:
    if not a.get("iscrowd", 0) and min(a["bbox"][2:]) > 0:
        box[a["image_id"], a["category_id"]].append(a["bbox"])
obj = lambda q: q.split(" in the ")[0].split(" ", 3)[3]
rows = {}
for r in jl(DATA / "pope.jsonl"):
    if r["sample_id"] in rep:
        rows.setdefault((r["image_id"], obj(r["question"])), r)
base = {r["id"]: r for r in jl(OM / "compare/luna_pope.jsonl")}
new = defaultdict(dict)
for r in jl(OM / "luna_cover/pope.jsonl"):
    assert r["id"][1] not in new[r["id"][0]], "asked twice"
    new[r["id"][0]][r["id"][1]] = r
ans = {"base": base, **new}
same("questions", len(rows), R["questions"], 0)
size = {r["image"]: Image.open(DATA / r["image"]).size for r in rows.values()}
SCALE = {"half": 0.5, "base": 1, "high": 2}


def touched(path, boxes, s):
    """Patches overlapped by the scaled boxes. A nearest-neighbour resize keeps the pixels whose centres fall in the box."""
    w, h = size[path]
    W, H = (max(1, round(v * s)) for v in (w, h))
    cells = set()
    for x, y, bw, bh in boxes:
        spans = []
        for lo, hi, old, now in ((math.floor(x), min(math.ceil(x + bw), w), w, W), (math.floor(y), min(math.ceil(y + bh), h), h, H)):
            f = old / now
            px = [p for p in range(now) if lo <= int((p + 0.5) * f) < hi]
            spans.append(sorted({p // 32 for p in px}))
        cells |= {(i, j) for i in spans[0] for j in spans[1]}
    return len(cells)


def fit(x, m):
    """Logistic fit by iteratively reweighted least squares."""
    X, w = np.stack([np.ones_like(x), x], 1), np.zeros(2)
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ w))
        v = np.maximum(p * (1 - p), 1e-12)
        w = np.linalg.lstsq(X * np.sqrt(v)[:, None], (X @ w + (m - p) / v) * np.sqrt(v), rcond=None)[0]
    return w


ids = [r["sample_id"] for r in rows.values()]
y = np.array([rep[i] == "yes" for i in ids])
img = np.array([r["image_id"] for r in rows.values()])
said = {c: np.array([ans[c][i]["answer"] == "yes" for i in ids]) for c in SCALE}
keys = [(i, cat[o]) for i, o in rows]
P = [j for j in range(len(ids)) if y[j] and keys[j] in box]
paths = [r["image"] for r in rows.values()]
K, coef = {}, {}
rng = np.random.default_rng(5)
where = defaultdict(list)
for t, j in enumerate(P):
    where[img[j]].append(t)
clusters = [np.array(v) for v in where.values()]
for c, s in SCALE.items():
    K[c] = np.array([touched(paths[j], box[keys[j]], s) for j in P], float)
    m = (~said[c][P]).astype(float)
    coef[c] = fit(np.log2(1 + K[c]), m)
    e = R["R2"][c]
    same(f"{c} n", len(P), e["n"], 0)
    same(f"{c} miss", 100 * m.mean(), e["tokens_law"]["miss_rate"])
    same(f"{c} median k", np.median(K[c]), e["median_tokens"], 0.51)
    same(f"{c} slope", coef[c][1], e["tokens_law"]["slope"], 0.02)
    draws = []
    for _ in range(300):
        i = np.concatenate([clusters[q] for q in rng.integers(0, len(clusters), len(clusters))])
        draws.append(fit(np.log2(1 + K[c][i]), m[i])[1])
    for q, side in ((2.5, "slope_lo"), (97.5, "slope_hi")):
        same(f"{c} {side}", np.percentile(draws, q), e["tokens_law"][side], 0.06)
    for b in e["bins"]:
        u = (K[c] >= b["lo"]) & (K[c] < b["hi"])
        same(f"{c} bin {b['lo']}", 100 * m[u].mean(), b["miss_rate"], 2.0)
for c in ("half", "high"):
    x = np.log2(1 + K[c])
    same(f"{c} predicted", 100 * np.mean(1 / (1 + np.exp(-(coef["base"][0] + coef["base"][1] * x)))), R["out_of_sample"][c]["predicted_miss_rate"], 0.2)
area = js(DATA / "object_areas.json")
A = np.array([area.get(ids[j], np.nan) for j in P])
small = np.array(P)[A < np.nanquantile(A, 0.4)]
for c in ("half", "high"):
    same(f"{c} recall", 100 * (said[c][small].mean() - said["base"][small].mean()), R["R3"][c]["recall_q1q2"]["estimate"])
    same(f"{c} false yes", 100 * (said[c][~y].mean() - said["base"][~y].mean()), R["R3"][c]["fpr"]["estimate"])
    grid = lambda p, s: math.prod(math.ceil(max(1, round(v * s)) / 32) for v in size[p])
    d = [ans[c][i]["usage"]["input_tokens"] - base[i]["usage"]["input_tokens"] - (math.ceil(round(1.2 * grid(p, SCALE[c]), 6)) - math.ceil(round(1.2 * grid(p, 1), 6))) for i, p in zip(ids, paths)]
    same(f"{c} D0", 100 * np.mean(np.abs(d) <= 1), R["D0"][c]["within_1"])
S = {tuple(r["id"]): r["answer"] == "yes" for r in jl(OM / "luna_cover/synth.jsonl")}
assert len(S) == 7200
items = sorted({k[0] for k in S})
miss = {(z, s, d): 100 * np.mean([not S[i, f"z{z}_s{s}_d{d}", "category"] for i in items]) for z in (1, 2) for s in (56, 112, 224) for d in (28, 56)}
for (z, s, d), v in miss.items():
    same(f"synth {z} {s} {d}", v, R["synth"]["cells"][f"z{z}_s{s}_d{d}"]["miss"])
same("S1", np.mean([miss[1, s, d] - miss[2, s, d] for s in (56, 112, 224) for d in (28, 56)]), R["synth"]["S1"]["estimate"])
same("S2", np.mean([miss[2, s, d] - miss[1, 2 * s, d] for s in (56, 112) for d in (28, 56)]), R["synth"]["S2"]["estimate"])
same("S3", np.mean([miss[z, s, 28] - miss[z, s, 56] for z in (1, 2) for s in (56, 112, 224)]), R["synth"]["S3"]["estimate"])
F, fa = jl(DATA / "fresh.jsonl"), js(DATA / "fresh_areas.json")
fs = {r["id"]: r["answer"] == "yes" for r in jl(OM / "compare/luna_fresh.jsonl")}
pos = sorted((fa[r["sample_id"]], fs[r["sample_id"]]) for r in F if r["label"] == "yes")
same("fresh small recall", 100 * np.mean([v for _, v in pos[:len(pos) // 5]]), R["fresh"]["recall_small"], 0.2)
same("fresh recall", 100 * np.mean([v for _, v in pos]), R["fresh"]["recall_all"])
for t in ("random", "popular", "adversarial"):
    same(f"fresh fpr {t}", 100 * np.mean([fs[r["sample_id"]] for r in F if r["label"] == "no" and r["split"] == t]), R["fresh"]["fpr"][t])
print(f"{n - len(bad)} of {n} agree", "LUNA_COVER_VERIFY_PASSED" if not bad else "LUNA_COVER_VERIFY_FAILED")
