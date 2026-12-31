"""Second scorer for scripts/om_frontier.py, written separately: raw answers -> point estimates and bootstrap intervals.

    .venv/Scripts/python.exe scripts/om_frontier_verify.py      (compares with results.json; exits 1 on any mismatch)

It imports nothing from om_frontier or om_luna_audit. Point estimates must agree to 1e-6 points; intervals use another
random stream, so they must agree to 1.5 points and give the same side of zero.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/omission/frontier/gpt-6-luna"
MODELS = ("llava", "qwen", "qwen7b", "internvl")
jsonl = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
rng = np.random.default_rng(2026)
bad = []


def interval(num, den, images, num2=None, den2=None):
    """Image-clustered interval of sum(num)/sum(den), minus sum(num2)/sum(den2) if given, in points."""
    _, g = np.unique(images, return_inverse=True)
    parts = [np.bincount(g, np.asarray(v, float)) for v in (num, den, num2, den2) if v is not None]
    w = rng.multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=4000)
    s = [w @ p for p in parts]
    r = s[0] / s[1] - (s[2] / s[3] if len(s) == 4 else 0)
    return 100 * np.nanpercentile(r, [2.5, 97.5])


def check(name, value, saved, ci=None):
    est = saved["estimate"] if isinstance(saved, dict) else saved
    ok = abs(value - est) < 1e-6
    text = f"{name:34s} {value:8.3f}  saved {est:8.3f}"
    if ci is not None:
        ok &= abs(ci[0] - saved["lo"]) < 1.5 and abs(ci[1] - saved["hi"]) < 1.5 and (ci[0] > 0) == (saved["lo"] > 0)
        text += f"  [{ci[0]:.2f}, {ci[1]:.2f}] saved [{saved['lo']:.2f}, {saved['hi']:.2f}]"
    print(("ok   " if ok else "DIFF ") + text)
    if not ok:
        bad.append(name)


R = json.loads((D / "results.json").read_text(encoding="utf-8"))
raw = {s: jsonl(D / f"{s}.jsonl") for s in ("bench", "followup", "audit")}
for s, rows in raw.items():
    keys = [tuple(r["task"]) for r in rows]
    print(s, len(rows), "answers,", len(keys) - len(set(keys)), "duplicates,", dict(collections.Counter(r["answer"] for r in rows)),
          dict(collections.Counter(r["status"] for r in rows)), {r["model"] for r in rows})
    if len(keys) != len(set(keys)):
        bad.append(f"duplicates in {s}")

Q = jsonl(ROOT / "data/fcct/fresh4.jsonl")
area = json.loads((ROOT / "data/fcct/fresh4_areas.json").read_text(encoding="utf-8"))
ans = {r["task"][1]: r["answer"] for r in raw["bench"]}
pos, neg = [q for q in Q if q["label"] == "yes"], [q for q in Q if q["label"] == "no"]
if set(ans) != {q["sample_id"] for q in Q} or len(pos) + len(neg) != len(Q):
    bad.append("bench questions")
ones = lambda q: np.ones(len(q))
right = [ans[q["sample_id"]] == q["label"] for q in Q]
miss = np.array([ans[q["sample_id"]] == "no" for q in pos], float)
fy = np.array([ans[q["sample_id"]] == "yes" for q in neg], float)
im = lambda qs: [q["image_id"] for q in qs]
B = R["bench"]
check("accuracy", 100 * np.mean(right), B["accuracy"], interval(right, ones(Q), im(Q)))
check("miss rate", 100 * miss.mean(), B["miss_rate"], interval(miss, ones(pos), im(pos)))
check("false yes", 100 * fy.mean(), B["false_yes"], interval(fy, ones(neg), im(neg)))
a = np.array([area[q["sample_id"]] for q in pos], float)
s = a < np.quantile(a, 0.2)
check("G1 small minus rest", 100 * (miss[s].mean() - miss[~s].mean()), R["G1"], interval(miss * s, s, im(pos), miss * ~s, ~s))

F = {(r["task"][0], r["task"][1]): r["answer"] == "yes" for r in raw["followup"]}
ids = sorted({k[1] for k in F})
missed = {q["sample_id"]: q["image_id"] for q in pos if ans[q["sample_id"]] == "no"}
if not set(ids) <= set(missed) or len(F) != 6 * len(ids):
    bad.append("follow-up questions")
g = [missed[i] for i in ids]
X = {arm: np.array([F[(arm, i)] for i in ids], float) for arm in ("repeat", "iso", "isoshift", "zoom", "iso_absent", "zoom_absent")}
for arm, x in X.items():
    check(f"follow-up {arm}", 100 * x.mean(), R["followup"]["yes"][arm], interval(x, ones(ids), g))
for arm in ("repeat", "isoshift"):
    d = X["iso"] - X[arm]
    check(f"G2 iso-{arm}", 100 * d.mean(), R["G2"][f"iso-{arm}"], interval(d, ones(ids), g))

A = {tuple(r["task"]): r["answer"] for r in raw["audit"]}
J = json.loads((D / "audit.json").read_text(encoding="utf-8"))
role = collections.defaultdict(set)
for m in MODELS:
    P = json.loads((ROOT / f"outputs/omission/restore/{m}/test_plan.json").read_text(encoding="utf-8"))["questions"]
    share = collections.defaultdict(list)
    for q in P:
        role[(q["image_id"], q["object"])].add(q["role"])
        full = A[("full", q["image_id"], q["object"], None)]
        good = full == "no" if q["role"] == "negative" else "yes" in (full, A[("crop", q["image_id"], q["object"], q["object"])])
        share[q["role"]].append((full == "yes", good))
    for r, v in share.items():
        check(f"{m} {r} full-image yes", 100 * np.mean([x[0] for x in v]), R["open_model_questions_full_image_yes"][m][r])
        check(f"{m} {r} passes audit", 100 * np.mean([x[1] for x in v]), J[m]["passed"][r])
hit = [v == "yes" for k, v in A.items() if k[0] == "crop" and k[2] == k[3] and role[(k[1], k[2])] == {"hit"}]
absent = [v == "yes" for k, v in A.items() if k[0] == "crop" and k[2] != k[3]]
check("L0 hits", 100 * np.mean(hit), J["L0"]["hit_yes"])
check("L0 absent", 100 * np.mean(absent), J["L0"]["absent_yes"])
# L2: A1 and A4 on the pairs that pass the audit, thresholds recomputed here (sham: margin 0; other conditions: the
# sham's share of absent questions let through). A cut on the first absent margin kept out, instead of halfway, moves
# the gaps by less than 2 points and changes no verdict.
alpha = json.loads((ROOT / "outputs/omission/restore/alpha.json").read_text(encoding="utf-8"))["alpha"]
for m in MODELS:
    P = json.loads((ROOT / f"outputs/omission/restore/{m}/test_plan.json").read_text(encoding="utf-8"))["questions"]
    M = {(r["sample_id"], r["role"], r["paired_with"]): r["margins"] for r in jsonl(ROOT / f"outputs/omission/restore/{m}/test_results.jsonl")}
    first = {q["sample_id"]: q for q in P if q["role"] != "negative"}
    missq, absq = [], []
    for q in P:
        if q["role"] != "negative":
            continue
        o = first[q["paired_with"]]
        seen = "yes" in (A[("full", o["image_id"], o["object"], None)], A[("crop", o["image_id"], o["object"], o["object"])])
        if seen and A[("full", q["image_id"], q["object"], None)] == "no":
            absq.append(M[(q["sample_id"], "negative", q["paired_with"])])
            if o["role"] == "miss":
                missq.append(M[(o["sample_id"], "miss", None)])
    if (len(absq), len(missq)) != (J[m]["pairs_kept"], J[m]["misses_kept"]):
        bad.append(f"{m} pairs kept")

    def recovered(c):
        x, n = (np.array([r[c] for r in v if c in r], float) for v in (missq, absq))
        if c == "sham":
            return 100 * (x > 0).mean()
        f = np.mean([r["sham"] > 0 for r in absq if c in r])
        top = np.sort(n)[::-1]
        k = round(f * len(n))  # absent questions let through
        # the paper's cut is halfway between the last one let through and the first one kept out
        return 100 * (x > (top[0] if k == 0 else (top[k - 1] + top[k]) / 2)).mean()

    for name, saved in J[m]["gaps"].items():
        a4 = name.startswith("A4")
        own = "isolate:own" if a4 else f"boost:own:x{alpha[m]}"
        check(f"{m} {name}", recovered(own) - recovered(name.split(":own-")[1]), saved["estimate"])
print("MISMATCH " + ", ".join(bad) if bad else "ALL AGREE")
sys.exit(bool(bad))
