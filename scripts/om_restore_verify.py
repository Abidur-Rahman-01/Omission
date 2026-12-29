"""Independent check of the restoration test: shares no code with om_restore_eval.py.

    .venv/Scripts/python.exe -u scripts/om_restore_verify.py     (-> outputs/omission/restore_verify.json)
    ... --arch   SmolVLM and Idefics3-8B (-> restore_arch_verify.json); their test-plan hashes are looked up in the chain's log,
                 written when each plan was built and before its edited forwards, because the spec predates those plans

Integrity (plan hashes in the committed spec, completeness, duplicates, pairing, cell sets, image disjointness), then the
estimates and intervals of A1 and A4 recomputed from the raw margins, with another bootstrap seed. Extra, post hoc:
Bonferroni-width intervals and yes-rates at margin 0.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/omission/restore"
SPEC = (ROOT / "docs/superpowers/specs/2026-12-29-context-restoration.md").read_text(encoding="utf-8")
B, RNG = 2000, np.random.default_rng(20261229)


def rate(x, neg, sham_neg, unedited):
    """Share of x above the threshold that lets through no more absent questions than the unedited model."""
    if unedited:
        return float(np.mean(x > 0))
    allowed = int(math.floor(np.mean(sham_neg > 0) * len(neg) + 1e-9))
    ranked = np.sort(neg)[::-1]
    t = ranked[allowed] if allowed < len(ranked) else -np.inf
    return float(np.mean(x > t))


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def main():
    arch = "--arch" in sys.argv
    tag = "_arch" if arch else ""
    hashes = (ROOT / "outputs/omission/logs/arch_master.log").read_text(encoding="utf-8", errors="replace") if arch else SPEC
    alpha = json.loads((BASE / f"alpha{tag}.json").read_text(encoding="utf-8"))["alpha"]
    primary = json.loads((ROOT / f"outputs/omission/restore{tag}.json").read_text(encoding="utf-8"))
    out = {}
    for m in ("smolvlm", "idefics3") if arch else ("llava", "qwen", "qwen7b", "internvl"):
        raw = (BASE / m / "test_plan.json").read_bytes()
        qs = json.loads(raw)["questions"]
        dev = json.loads((BASE / m / "dev_plan.json").read_text(encoding="utf-8"))["questions"]
        rows = jsonl(BASE / m / "test_results.jsonl")
        got = {(r["sample_id"], r["role"], r["paired_with"]): r["margins"] for r in rows}
        pairs = list(zip(qs[::2], qs[1::2]))
        checks = {
            "plan_hash_on_record": hashlib.sha256(raw).hexdigest() in hashes,
            "complete": len(got) == len(rows) == len(qs),
            "finite": all(v is not None and math.isfinite(v) for r in rows for v in r["margins"].values()),
            "pairs": all(n["paired_with"] == p["sample_id"] and n["image_id"] == p["image_id"] and n["cells"] == p["cells"]
                         and n["role"] == "negative" and n["object"] != p["object"] for p, n in pairs),
            "cells": all(len(q["cells"]) == len(q["shift_cells"]) == len(q["rand_cells"]) == q["k"]
                         and not set(q["cells"]) & (set(q["shift_cells"]) | set(q["rand_cells"])) for q in qs),
            "roles_match_saved": all((p["saved_margin"] <= 0) == (p["role"] == "miss") for p, _ in pairs),
            "dev_disjoint": not {q["image_id"] for q in qs} & {q["image_id"] for q in dev}}
        M = [(got[(p["sample_id"], p["role"], None)], got[(n["sample_id"], "negative", p["sample_id"])]) for p, n in pairs]
        a = alpha[m]
        names = ["sham", f"boost:own:x{a}", f"boost:shift:x{a}", f"boost:rand:x{a}", "isolate:own", "isolate:shift", "read_only:own", "no_mix:own"]
        P = {n: np.array([x[n] for x, _ in M]) for n in names}
        N = {n: np.array([y[n] for _, y in M]) for n in names}
        miss = np.array([p["role"] == "miss" for p, _ in pairs])
        image = np.array([p["image_id"] for p, _ in pairs])
        where = [np.flatnonzero(image == i) for i in np.unique(image)]

        def gains(i):
            r = {n: 100 * rate(P[n][i][miss[i]], N[n][i], N["sham"][i], n == "sham") for n in names}
            own, iso = names[1], "isolate:own"
            return [r[own] - r["sham"], r[own] - r[names[2]], r[own] - r[names[3]], r[iso] - r["sham"], r[iso] - r["isolate:shift"]]

        est = gains(np.arange(len(pairs)))
        draws = np.array([gains(np.concatenate([where[j] for j in RNG.integers(len(where), size=len(where))])) for _ in range(B)])
        labels = ["A1:own-sham", "A1:own-shift", "A1:own-rand", "A4:own-sham", "A4:own-shift"]
        table = {}
        for k, name in enumerate(labels):
            rule, y = name.split(":")
            ref = primary[m][rule]["own_minus_" + y.split("-")[1]]
            table[name] = {"estimate": est[k], "ci95": np.percentile(draws[:, k], [2.5, 97.5]).tolist(),
                           "ci98.75": np.percentile(draws[:, k], [0.625, 99.375]).tolist(),
                           "primary": ref, "difference": est[k] - ref["estimate"]}
        out[m] = {"checks": checks, "n_miss": int(miss.sum()), "images": len(where), "gains": table}
        print(m, "checks", "PASS" if all(checks.values()) else checks, flush=True)
        for n, t in table.items():
            print(f"   {n:13s} {t['estimate']:6.1f} [{t['ci95'][0]:.1f}, {t['ci95'][1]:.1f}]  primary {t['primary']['estimate']:.1f} "
                  f"[{t['primary']['lo']:.1f}, {t['primary']['hi']:.1f}]  98.75% [{t['ci98.75'][0]:.1f}, {t['ci98.75'][1]:.1f}]", flush=True)
    (ROOT / f"outputs/omission/restore{tag}_verify.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
