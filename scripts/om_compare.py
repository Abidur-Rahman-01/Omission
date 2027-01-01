"""GPT-6 Luna against the open models on every test set (spec docs/superpowers/specs/2026-12-31-luna-comparison.md).

    .venv/Scripts/python.exe -u scripts/om_compare.py run [--limit N]          (API; key from .env; resumes)
    .venv/Scripts/python.exe -u scripts/om_compare.py gpu --model smolvlm      (missing answers of an additional model)
    .venv/Scripts/python.exe -u scripts/om_compare.py eval                     (-> outputs/omission/compare/results.json)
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

LUNA, MAIN, MORE = "gpt-6-luna", ("llava", "qwen", "qwen7b", "internvl"), ("smolvlm", "idefics3")
FILES = {"pope": "pope", "fresh": "fresh", "fresh2": "fresh2", "fresh4": "fresh4", "dashb": "dashb", "amber_exist": "amber_exist",
         "amber_disc": "amber_disc"}
SETS = {"POPE": ("pope",), "COCO": ("fresh", "fresh2", "fresh4"), "DASH-B": ("dashb",), "AMBER-exist": ("amber_exist",),
        "AMBER-attr/rel": ("amber_disc",)}
OUT, DATA, OM = ROOT / "outputs/omission/compare", ROOT / "data/fcct", ROOT / "outputs/omission"
SEED, N_BOOT = 17, 2000
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
lines = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()] if Path(p).exists() else []


def pair(r):
    """What makes a question unique: image and object, as in the paper (POPE writes some objects with both a and an)."""
    from fcct.rb_data import question_object
    return r["image"], (question_object(r) if str(r["sample_id"]).startswith("pope") else r["question"])


def questions(name):
    """Unique image-question pairs of a file, first row kept (POPE repeats its positives; prefer a row RePOPE labels)."""
    rows = lines(DATA / f"{FILES[name]}.jsonl")
    if name == "pope":
        kept = read(DATA / "repope_labels.json")
        rows = sorted(rows, key=lambda r: r["sample_id"] not in kept)  # stable
    seen, out = set(), []
    for r in rows:
        if pair(r) not in seen:
            seen.add(pair(r))
            out.append(r)
    return out


def vqa_questions():
    return read(OM / "vqa/questions.json")["test"]


def run(limit, workers, cap):
    import om_frontier as F
    from PIL import Image
    from om_vqa_gpu import SUFFIX as VQA_SUFFIX
    key = F.settings(LUNA)[0]
    suffix = read(ROOT / "configs/rethink.json")["prompt_suffix"]
    OUT.mkdir(parents=True, exist_ok=True)
    todo, answered, total = [], 0, F.spent(LUNA)
    for name in (*FILES, "vqa"):
        got = lines(OUT / f"luna_{name}.jsonl")
        total += F.cost(LUNA, got)
        have, answered = {r["id"] for r in got}, answered + len(got)
        for r in vqa_questions() if name == "vqa" else questions(name):
            i = r["question_id"] if name == "vqa" else r["sample_id"]
            if i not in have:
                todo.append((name, i, r["image"], r["question"] + (VQA_SUFFIX if name == "vqa" else suffix)))
    random.Random(SEED).shuffle(todo)
    todo = todo[:limit]
    print(f"{answered} answered, {len(todo)} to run, ${total:.2f} spent so far, limit ${cap:.2f}", flush=True)
    state, lock, why, start = {"usd": total, "n": 0, "invalid": 0}, threading.Lock(), [], time.time()

    def one(task):
        if why:
            return
        name, i, path, text = task
        if state["usd"] >= cap:
            why.append("spending limit reached")
            return
        try:
            buf = io.BytesIO()
            with Image.open(DATA / path) as im:
                im.convert("RGB").save(buf, "JPEG", quality=95)
            payload = F.body(LUNA, "bench", base64.b64encode(buf.getvalue()).decode(), "x")
            payload["input"][0]["content"][0]["text"] = text
            if name == "vqa":
                payload["text"]["format"]["schema"] = {**F.L.SCHEMA, "properties": {"answer": {"type": "string"}}}
                payload["text"]["format"]["name"] = "answer"
            r = F.ask(payload, key)
        except Exception as e:
            why.append(str(e) if isinstance(e, F.Stop) else f"{type(e).__name__}: {e}")
            return
        with lock:
            with (OUT / f"luna_{name}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": i, "text": text, **r}) + "\n")
            state["usd"] += F.cost(LUNA, [r])
            state["n"] += 1
            state["invalid"] += r["answer"] == "invalid"
            if state["n"] % 2000 == 0:
                print(f"{state['n']}/{len(todo)} ${state['usd']:.2f} invalid {state['invalid']} {time.time() - start:.0f}s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(state, f"{time.time() - start:.0f}s", flush=True)
    if why:
        sys.exit(f"COMPARE_STOPPED {why[0]}")
    print("COMPARE_RUN_COMPLETE")


def more_answers(model):
    """Saved margins of an additional model, from earlier runs and from this one."""
    paths = [OM / f"restore/{model}/dev_margins.jsonl", OM / f"restore/{model}/test_margins.jsonl", OUT / f"{model}.jsonl"]
    if model == "smolvlm":
        paths.insert(0, OM / "smolvlm/margins_test.jsonl")
    return {r["sample_id"]: r["margin"] for p in paths for r in lines(p)}


def gpu(model, limit):
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.idefics3 import Idefics3VLM
    study = read(ROOT / "configs/rethink.json")
    deterministic(study["seed"])
    have, repope = more_answers(model), read(DATA / "repope_labels.json")
    todo = [r for n in ("dashb", "amber_exist", "amber_disc", "fresh4", "pope", "fresh", "fresh2") for r in questions(n)
            if r["sample_id"] not in have and (n != "pope" or r["sample_id"] in repope)][:limit]
    print(f"{model}: {len(have)} saved, {len(todo)} to run", flush=True)
    vlm, start, last, image = Idefics3VLM(model), time.time(), None, None
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{model}.jsonl").open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            if r["image"] != last:
                with Image.open(DATA / r["image"]) as im:
                    image, last = im.convert("RGB"), r["image"]
            f.write(json.dumps({"sample_id": r["sample_id"], "margin": vlm.margin(vlm.prepare(image, r["question"] + study["prompt_suffix"]))}) + "\n")
            f.flush()
            if n in (20, 100) or n % 1000 == 0:
                print(f"{model} {n}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    print(f"{model} COMPARE_GPU_COMPLETE", flush=True)


def open_margins(model, name):
    """{sample_id: yes-minus-no margin} of an open model on a file, from the stores the paper's results use."""
    import numpy as np
    if model in MORE:
        return more_answers(model)
    rows = lines(DATA / f"{FILES[name]}.jsonl")
    ids = [r["sample_id"] for r in rows]
    if name in ("pope", "dashb"):
        import om_analyze
        m = om_analyze.margins(model, "base", {"pope": "test"}.get(name, name), rows)[:, 0]
    elif name == "fresh":
        from fcct.rb_features import ShardStore
        d = ROOT / "outputs/readback" / model / "features/fresh"
        meta = read(d / "meta.json")
        m = ShardStore(d, rows, model=meta["model"], shard=meta["shard"]).load_margins()
    elif name == "fresh4":
        return {r["sample_id"]: r["plain"] for r in lines(OM / f"self/test_{model}.jsonl")}
    else:
        from om_review_eval2 import load_gpu_review
        m = load_gpu_review(model, name, ids)["margin"]
    return dict(zip(ids, np.asarray(m, float).tolist()))


class Boot:
    """Image-clustered bootstrap by weights: the same resamples for every statistic of a set."""

    def __init__(self, groups):
        import numpy as np
        _, self.g = np.unique(np.asarray(groups, str), return_inverse=True)
        n = self.g.max() + 1
        self.w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.float64)

    def mean(self, x, mask=None):
        """Point estimate and draws of the mean of x over mask."""
        import numpy as np
        mask = np.ones(len(x), bool) if mask is None else mask
        n = self.w.shape[1]
        num, den = np.bincount(self.g, x * mask, n), np.bincount(self.g, mask, n)
        return 100 * float(np.mean(np.asarray(x)[mask])), 100 * (self.w @ num) / (self.w @ den)

    def matched(self, score, y, said_yes):
        """Recall of an open model with its threshold at the other model's false-yes rate, estimate and draws."""
        import numpy as np
        order = np.argsort(-score[~y], kind="stable")
        neg, gn, fy = score[~y][order], self.g[~y][order], said_yes[~y][order].astype(float)
        pos, gp = score[y], self.g[y]

        def recall(wn, wp):
            c = np.cumsum(wn)
            k = round(float(wn @ fy))  # false yes answers of the other model in this resample
            kept = neg[np.searchsorted(c, k, "right")]  # first negative kept out
            cut = kept if k == 0 else (neg[np.searchsorted(c, k, "left")] + kept) / 2
            return 100 * float(wp @ (pos > cut) / wp.sum())

        return recall(np.ones(len(neg)), np.ones(len(pos))), np.array([recall(w[gn], w[gp]) for w in self.w])


def ci(pair, other=None):
    import numpy as np
    e, d = pair if other is None else (pair[0] - other[0], pair[1] - other[1])
    out = {"estimate": float(e), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    if other is not None:
        out["p"] = float(min(1, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))
    return out


def evaluate():
    import numpy as np
    from fcct.io import write_json
    from fcct.om_restore_gen import normalise, vqa_accuracy
    from om_w1_eval import holm
    repope, out, invalid = read(DATA / "repope_labels.json"), {}, {}
    areas = {k: v for f in ("object_areas", "fresh_areas", "fresh2_areas", "fresh4_areas") for k, v in read(DATA / f"{f}.json").items()}
    p = {"main": {}}
    for label, names in SETS.items():
        rows, luna, margins = [], {}, {m: {} for m in MAIN}  # amendment 2: the additional models were dropped
        for n in names:
            answers = {r["id"]: r["answer"] for r in lines(OUT / f"luna_{n}.jsonl")}
            qs = questions(n)
            if any(r["sample_id"] not in answers for r in qs):
                sys.exit(f"{n}: Luna's answers are incomplete; nothing is scored")
            invalid[n] = sum(a == "invalid" for a in answers.values())
            luna.update(answers)
            rows += [r for r in qs if n != "pope" or r["sample_id"] in repope]
            for m in margins:
                margins[m].update(open_margins(m, n))
        ids = [r["sample_id"] for r in rows]
        y = np.array([(repope[i] if label == "POPE" else r["label"]) == "yes" for i, r in zip(ids, rows)])
        boot = Boot([r["image_id"] for r in rows])
        said = np.array([luna[i] == "yes" for i in ids])
        bad = np.array([luna[i] == "invalid" for i in ids])
        area = np.array([areas.get(i, np.nan) if t and label in ("POPE", "COCO") else np.nan for i, t in zip(ids, y)])
        small = np.zeros(len(y), bool)
        if label in ("POPE", "COCO"):
            sized = y & np.isfinite(area)  # as in om_analyze.py: some RePOPE positives have no COCO box
            if label == "COCO" and (sized != y).any():
                sys.exit("COCO: a present object has no area")
            small = sized & (area < np.quantile(area[sized], 0.2))

        def scores(yes, wrong=None):
            right = (yes == y) & (True if wrong is None else ~wrong)
            e = {"accuracy": boot.mean(right.astype(float)), "miss": boot.mean((~yes).astype(float), y), "false_yes": boot.mean(yes.astype(float), ~y)}
            if small.any():
                e["miss_small"] = boot.mean((~yes).astype(float), small)
            return e

        L = scores(said, bad)
        entry = {"n": len(y), "present": int(y.sum()), "images": len(set(boot.g)), "small": int(small.sum()), "models": {"luna": {k: ci(v) for k, v in L.items()}}, "luna_minus": {}}
        for m in margins:
            if any(i not in margins[m] for i in ids):
                print(f"{label}: {m} incomplete ({sum(i in margins[m] for i in ids)}/{len(ids)}), left out", flush=True)
                continue
            s = np.array([margins[m][i] for i in ids], float)
            M = scores(s > 0)
            entry["models"][m] = {k: ci(v) for k, v in M.items()}
            matched = boot.matched(s, y, said)
            entry["models"][m]["recall_at_luna_false_yes"] = ci(matched)
            entry["luna_minus"][m] = {**{k: ci(L[k], M[k]) for k in L}, "recall_matched": ci(boot.mean(said.astype(float), y), matched)}
            p["main"][f"{label}|{m}"] = entry["luna_minus"][m]["accuracy"]["p"]
        out[label] = entry
        if label == "POPE":  # secondary: the benchmark's own 9,000 rows and labels
            every = lines(DATA / "pope.jsonl")
            key = {pair(r): luna[r["sample_id"]] for r in questions("pope")}
            t = np.array([r["label"] == "yes" for r in every])
            answers = {"luna": np.array([key[pair(r)] == "yes" for r in every])}
            answers |= {m: np.array([margins[m][r["sample_id"]] > 0 for r in every]) for m in MAIN}
            f1 = lambda a: 200 * float((a & t).sum()) / float(a.sum() + t.sum())
            out["POPE original labels"] = {m: {"accuracy": 100 * float((a == t).mean()), "f1": f1(a)} for m, a in answers.items()}
        print(label, "scored", flush=True)

    qs = {q["question_id"]: q for q in vqa_questions()}
    luna = {r["id"]: r["answer"] for r in lines(OUT / "luna_vqa.jsonl")}
    if set(qs) - set(luna):
        sys.exit("vqa: Luna's answers are incomplete")
    invalid["vqa"] = sum(a == "invalid" for a in luna.values())
    said = {m: {r["question_id"]: r["answers"]["sham"] for r in lines(OM / f"vqa/{m}/test_results.jsonl")} for m in MAIN}
    ids = sorted(set.intersection(*(set(v) for v in said.values())))
    boot = Boot([qs[i]["image_id"] for i in ids])
    kind = np.array([qs[i]["kind"] for i in ids])
    S = {m: np.array([vqa_accuracy(str(a[i]), qs[i]["answers"]) for i in ids]) for m, a in {"luna": luna, **said}.items()}
    entry = {"n": len(ids), "open": int((kind == "open").sum()), "count": int((kind == "count").sum()), "models": {}, "luna_minus": {},
             "luna_all_1000": 100 * float(np.mean([vqa_accuracy(str(luna[i]), q["answers"]) for i, q in qs.items()]))}
    masks = {"accuracy": None, "open_accuracy": kind == "open", "count_accuracy": kind == "count"}
    for m in S:
        entry["models"][m] = {k: ci(boot.mean(S[m], v)) for k, v in masks.items()}
        if m != "luna":
            entry["luna_minus"][m] = {k: ci(boot.mean(S["luna"], v), boot.mean(S[m], v)) for k, v in masks.items()}
            p["main"][f"VQA v2|{m}"] = entry["luna_minus"][m]["accuracy"]["p"]
    zero = [i for i, s, k in zip(ids, S["luna"], kind) if k == "open" and s == 0]
    words = lambda t: set(normalise(str(t)).split())
    entry["luna_open_zero"] = {"n": len(zero), "shares_a_word": sum(any(words(luna[i]) & words(a) for a in qs[i]["answers"]) for i in zero)}
    out["VQA v2"] = entry
    for family in p.values():
        for k, v in holm(family).items():
            s, m = k.split("|")
            d = out[s]["luna_minus"][m]["accuracy"]
            d["p_holm"], d["verdict"] = float(v), "no clear difference" if v >= 0.05 else "better" if d["estimate"] > 0 else "worse"
    verdict = {s: [e["luna_minus"][m]["accuracy"]["verdict"] for m in MAIN] for s, e in out.items() if "luna_minus" in e}
    wins, losses = sum(set(v) == {"better"} for v in verdict.values()), sum("worse" in v for v in verdict.values())
    old = {r["task"][1]: r["answer"] for r in lines(OM / f"frontier/{LUNA}/bench.jsonl")}
    new = {r["id"]: r["answer"] for r in lines(OUT / "luna_fresh4.jsonl")}
    y4 = {r["sample_id"]: r["label"] for r in questions("fresh4")}
    result = {"sets": out, "invalid": invalid, "family_sizes": {k: len(v) for k, v in p.items()},
              "C2": {"sets_better_than_all_main": wins, "sets_with_a_loss": losses, "holds": wins >= 4 and losses == 0},
              "wording_check_fresh4": {"same_answer": 100 * float(np.mean([old[i] == new[i] for i in new])),
                                       "accuracy_before": 100 * float(np.mean([old[i] == y4[i] for i in new])), "accuracy_now": 100 * float(np.mean([new[i] == y4[i] for i in new]))}}
    write_json(OUT / "results.json", result)
    print("COMPARE_EVAL_COMPLETE")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["run", "gpu", "eval"])
    a.add_argument("--model", choices=MORE)
    a.add_argument("--limit", type=int)
    a.add_argument("--workers", type=int, default=64)
    a.add_argument("--max-usd", type=float, default=10)
    a = a.parse_args()
    run(a.limit, a.workers, a.max_usd) if a.step == "run" else gpu(a.model, a.limit) if a.step == "gpu" else evaluate()
