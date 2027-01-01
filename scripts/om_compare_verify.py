"""Second scorer for scripts/om_compare.py: accuracy, misses, false yes and Luna-minus-model gaps recounted question by question, with other
random numbers. Only the loaders of the open models' saved margins are shared.    .venv/Scripts/python.exe scripts/om_compare_verify.py"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import om_compare as C  # noqa: E402  (open_margins only)

jsonl = lambda p: [json.loads(x) for x in open(ROOT / p, encoding="utf-8")]
R = json.loads((ROOT / "outputs/omission/compare/results.json").read_text(encoding="utf-8"))["sets"]
repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
rng, bad, n = np.random.default_rng(99), [], 0


def check(name, value, saved):
    global n
    n += 1
    if abs(value - saved) > 1e-6:
        bad.append(f"{name}: {value:.4f} saved {saved:.4f}")


for s, files in C.SETS.items():
    truth, luna, image = {}, {}, {}
    margin = {m: {} for m in C.MAIN}
    for f in files:
        rows = {r["sample_id"]: r for r in jsonl(f"data/fcct/{f}.jsonl")}
        for r in jsonl(f"outputs/omission/compare/luna_{f}.jsonl"):
            label = repope.get(r["id"]) if f == "pope" else rows[r["id"]]["label"]
            if label:
                truth[r["id"]], luna[r["id"]], image[r["id"]] = label, r["answer"], rows[r["id"]]["image_id"]
        for m in margin:
            margin[m].update(C.open_margins(m, f))
    said = {"luna": luna} | {m: {i: "yes" if margin[m][i] > 0 else "no" for i in truth} for m in margin}
    for m, a in said.items():
        e = R[s]["models"][m]
        check(f"{s} {m} accuracy", 100 * sum(a[i] == t for i, t in truth.items()) / len(truth), e["accuracy"]["estimate"])
        for k, t, wrong in (("miss", "yes", "no"), ("false_yes", "no", "yes")):
            of = [i for i in truth if truth[i] == t]
            check(f"{s} {m} {k}", 100 * sum(a[i] == wrong for i in of) / len(of), e[k]["estimate"])
    for m in C.MAIN:
        per = collections.defaultdict(lambda: [0, 0])
        for i, t in truth.items():
            per[image[i]][0] += (luna[i] == t) - (said[m][i] == t)
            per[image[i]][1] += 1
        v = np.array(list(per.values()), float)
        d = [100 * x[0] / x[1] for x in (v[rng.integers(0, len(v), len(v))].sum(0) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5])
        g = R[s]["luna_minus"][m]["accuracy"]
        n += 1
        clear = {"better": lo > 0, "worse": hi < 0, "no clear difference": True}[g["verdict"]]
        if abs(lo - g["lo"]) > 0.4 or abs(hi - g["hi"]) > 0.4 or not clear:
            bad.append(f"{s} {m} interval [{lo:.2f}, {hi:.2f}] saved [{g['lo']:.2f}, {g['hi']:.2f}]")
print(f"{n - len(bad)} of {n} checks agree", *bad, sep="\n")
sys.exit(bool(bad))
