"""Second scorer for om_luna_use.py and om_luna_find.py: raw answers -> point estimates with separate code.

    .venv/Scripts/python.exe scripts/om_luna_use_verify.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OM, DATA = ROOT / "outputs/omission", ROOT / "data/fcct"
js = lambda p: json.loads(p.read_text(encoding="utf-8"))
jl = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
bad, n = [], 0


def same(name, mine, theirs, tol=0.051):
    global n
    n += 1
    if not abs(mine - theirs) <= tol:
        bad.append(name)
        print("DIFFERS", name, round(mine, 3), round(theirs, 3))


mean = lambda v: 100 * sum(v) / len(v)
inst = js(DATA / "sources/instances_val2014.json")
cat, box = {c["name"]: c["id"] for c in inst["categories"]}, defaultdict(list)
for a in inst["annotations"]:
    if not a.get("iscrowd", 0) and min(a["bbox"][2:]) > 0:
        box[a["image_id"], a["category_id"]].append(a["bbox"])
obj = lambda q: q.split(" in the ")[0].split(" ", 3)[3]
rep, Q = js(DATA / "repope_labels.json"), {}
for f in ("pope", "fresh", "fresh2", "fresh4"):
    for r in jl(DATA / f"{f}.jsonl"):
        if f != "pope" or r["sample_id"] in rep:
            Q[r["sample_id"]] = {**r, "o": obj(r["question"]), "y": (rep[r["sample_id"]] if f == "pope" else r["label"]) == "yes"}


def p_yes(a):
    d = {"yes": 0.0, "no": 0.0}
    for t, v in a["top"]:
        w = t.strip().lower().strip(".")
        if w in d:
            d[w] += math.exp(v)
    return d["yes"] / (d["yes"] + d["no"]) if min(d.values()) > 0 else d["yes"] if d["yes"] else 1 - d["no"]


def inside(r, own):
    a = r["answer"]
    if a == "invalid" or not a["found"] or len(a["box"]) != 4:
        return False
    x, y = (a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2
    return any(b[0] <= x <= b[0] + b[2] and b[1] <= y <= b[1] + b[3] for b in own)


R = js(OM / "luna_use/results.json")
for name in ("COCO", "POPE"):
    e = R[name]
    first = {r["id"]: p_yes(r["answer"]) for r in jl(OM / f"luna_use/{name}_first.jsonl")}
    same(f"{name} n", len(first), e["questions"], 0)
    same(f"{name} accuracy", mean([(v > 0.5) == Q[i]["y"] for i, v in first.items()]), e["accuracy"])
    same(f"{name} false yes", mean([v > 0.5 for i, v in first.items() if not Q[i]["y"]]), e["false_yes"])
    arm, raw = defaultdict(dict), {}
    for r in jl(OM / f"luna_use/{name}_arms.jsonl"):
        a, side, i = r["id"]
        if a == "find":
            raw[side, i] = r
        else:
            arm[a.split(":")[0], side][i] = p_yes(r["answer"])
            if side == "absent" and a == "again":
                raw["q", i] = r["text"]
    ids = sorted(arm["again", "miss"])
    same(f"{name} tested", len(ids), e["tested"], 0)
    assert all(Q[i]["y"] and first[i] <= 0.5 for i in ids)
    at = {(r["image_id"], r["o"]): i for i, r in Q.items() if i in first}
    f0 = [first[at[Q[i]["image_id"], obj(raw["q", i])]] for i in ids]
    k = sum(v > 0.5 for v in f0)
    same(f"{name} fpr", 100 * k / len(ids), e["fpr"])
    for a in ("again", "cue_own", "cue_else", "line_own", "line_else"):
        neg = sorted((max(min(arm[a, "absent"][i], 1 - 1e-7), 1e-7) for i in ids), reverse=True)
        L = lambda v: math.log(max(min(v, 1 - 1e-7), 1e-7) / (1 - max(min(v, 1 - 1e-7), 1e-7)))
        t = (L(neg[k - 1]) + L(neg[k])) / 2
        same(f"{name} {a} recovered", mean([L(arm[a, "miss"][i]) > t for i in ids]), e["arms"][a]["recovered"]["estimate"], 0.35)
        same(f"{name} {a} yes", mean([arm[a, "miss"][i] > 0.5 for i in ids]), e["arms"][a]["yes"]["estimate"])
        same(f"{name} {a} yes absent", mean([arm[a, "absent"][i] > 0.5 for i in ids]), e["arms"][a]["yes_absent"]["estimate"])
        m, s = [L(arm[a, "miss"][i]) for i in ids], [L(v) for v in neg]
        same(f"{name} {a} auroc", 100 * sum((x > v) + 0.5 * (x == v) for x in m for v in s) / len(m) / len(s), e["arms"][a]["auroc"], 0.1)
    same(f"{name} located", mean([inside(raw["miss", i], box[Q[i]["image_id"], cat[Q[i]["o"]]]) for i in ids]), e["find"]["located"]["estimate"])
    same(f"{name} found absent", mean([raw["absent", i]["answer"]["found"] for i in ids]), e["find"]["found_absent"]["estimate"])

F, find = js(OM / "luna_find/results.json"), defaultdict(dict)
for r in jl(OM / "luna_find/find.jsonl"):
    find[r["id"][0]][r["id"][1]] = r
same("J2 any located", mean([inside(r, box[Q[i]["image_id"], cat[Q[i]["o"]]]) for i, r in find["missed"].items()]), F["J2"]["any"]["centre"]["estimate"])
same("J2 hits located", mean([inside(r, box[Q[i]["image_id"], cat[Q[i]["o"]]]) for i, r in find["hit"].items()]), F["J2"]["hits"]["centre"]["estimate"])
same("J2 absent found", mean([r["answer"]["found"] for r in find["absent"].values()]), F["J2"]["absent"]["estimate"])
plain = {r["id"]: r["answer"] == "yes" for f in ("pope", "fresh", "fresh2", "fresh4") for r in jl(OM / f"compare/luna_{f}.jsonl")}
for f in ("fresh4",):  # the one set whose open-model answers are plain text
    for m in ("llava", "qwen", "qwen7b", "internvl"):
        said = {r["sample_id"]: r["plain"] > 0 for r in jl(OM / f"self/test_{m}.jsonl")}
        lost = [i for i, v in said.items() if Q[i]["y"] and not v]
        sub = [i for i in lost if i in find["missed"]]
        print(f"{m}: of {len(lost)} misses on {f} Luna says yes to {mean([plain[i] for i in lost]):.1f}% and locates {mean([inside(find['missed'][i], box[Q[i]['image_id'], cat[Q[i]['o']]]) for i in sub]):.1f}%")
# J3 with a different word matcher (one pattern over all synonyms and their plurals, longest first), so agreement within 2 points is asked, not identity
import re
syn = {}
for line in (DATA / "sources/chair_dl/synonyms.txt").read_text(encoding="utf-8").splitlines():
    w = [x.strip() for x in line.split(",") if x.strip()]
    for x in w:
        for form in (x, x + "s", x + "es", x[:-1] + "ies" if x.endswith("y") else x, x[:-3] + "men" if x.endswith("man") else x, x[:-2] + "ves" if x.endswith("fe") else x, x[:-1] + "ves" if x.endswith("f") else x):
            syn.setdefault(form, w[0])
syn.update({"people": "person", "children": "person", "hot dog": "hot dog", "bow tie": "tie", "bow ties": "tie", "toilet seat": "toilet", "stop sign": "stop sign", "mice": "mouse"})
word = re.compile(r"\b(" + "|".join(re.escape(x) for x in sorted(syn, key=len, reverse=True)) + r")\b")
objs = lambda text: {syn[x] for x in word.findall(text.lower())}
names = {v: k for k, v in cat.items()}
own = {r["id"][1]: objs(r["answer"]) for r in jl(OM / "luna_cover/captions.jsonl") if r["id"][0] == "base"}
there = {i: set() for i in own}
for i, c in box:
    if i in there:
        there[i].add(syn[names[c]])
truth = {i: set(v) for i, v in there.items()}
for a in inst["annotations"]:
    if a["image_id"] in truth:
        truth[a["image_id"]].add(syn[names[a["category_id"]]])
for a in js(DATA / "sources/annotations/captions_val2014.json")["annotations"]:
    if a["image_id"] in truth:
        truth[a["image_id"]] |= objs(a["caption"])
listed = {tuple(r["id"]): set() if r["answer"] == "invalid" else set().union(*map(objs, r["answer"]["objects"])) for r in jl(OM / "luna_find/omissions.jsonl")}
for m in ("llava", "qwen", "qwen7b", "internvl"):
    told = {r["image_id"]: objs(r["caption"]) for r in jl(OM / m / "base/captions.jsonl")}
    left = [(i, o) for i in own for o in there[i] - told[i]]
    e, a, b = F["J3"][m], mean([o in listed[m, i] for i, o in left]), mean([o in own[i] for i, o in left])
    same(f"J3 {m} recall", a, e["recall"]["estimate"], 2)
    same(f"J3 {m} own description", b, e["own_description"]["estimate"], 2)
    same(f"J3 {m} gain", a - b, e["gain"]["estimate"], 2)
    same(f"J3 {m} precision", mean([o in truth[i] for i in own for o in listed[m, i]]), e["precision"]["estimate"], 2)
    print(f"J3 {m}: {a:.1f} against {b:.1f} (first scorer {e['recall']['estimate']:.1f} against {e['own_description']['estimate']:.1f})")
print(f"{n - len(bad)} of {n} agree", "LUNA_USE_VERIFY_PASSED" if not bad else "LUNA_USE_VERIFY_FAILED")
