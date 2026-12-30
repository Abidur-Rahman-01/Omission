"""VPFC baseline for the self-located boost (spec docs/superpowers/specs/2026-12-30-vpfc-baseline.md).

    .venv/Scripts/python.exe -u scripts/om_vpfc.py gpu --model qwen --split dev|test [--limit N]
    .venv/Scripts/python.exe -u scripts/om_vpfc.py choose | eval
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import om_self as S
from om_self import DATA, MODELS, ROOT, TOLERANCE, TYPES, compare, lines, read, recall

OUT = ROOT / "outputs/omission/vpfc"
STEER, REGION, PUBLISHED = (2, 4, 6, 16), (4, 16, 64), 4


def token_centres(model, size, processor):
    """[V, 2] token centres (x, y) in pixels, feature order. LLaVA's crop is in cells, which is the same up to scale."""
    from fcct.om_views import EARLIER, internvl_grid, passes
    from om_w1b_plan import target_grids
    grids = target_grids(model, EARLIER[model], size, [[0, 0, size[0], size[1]]], processor)

    def grid(shape, x0, y0, w, h):
        r, c = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        return np.stack([x0 + (c + .5) * w / shape[1], y0 + (r + .5) * h / shape[0]], -1).reshape(-1, 2)

    if model != "internvl":
        g, = grids
        return grid(g.shape, 0, 0, g.shape[1], g.shape[0])
    w, h = size
    if len(grids) == 1:
        return grid(grids[0].shape, 0, 0, w, h)
    from PIL import Image
    cols, rows = internvl_grid(size, processor, passes(model, EARLIER[model], Image.new("L", size))[0][1])
    if cols * rows != len(grids) - 1:
        raise ValueError("tile layout does not match the grids")
    tiles = [grid(g.shape, (i % cols) * w / cols, (i // cols) * h / rows, w / cols, h / rows) for i, g in enumerate(grids[:-1])]
    return np.concatenate([*tiles, grid(grids[-1].shape, 0, 0, w, h)])


def gpu(model, split, limit=None):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from fcct.experiment import deterministic
    from fcct.om_vpfc import VPFC
    from fcct.vlm import MODELS as CFG, load_backend
    from om_restore_gpu import MAX_TOKENS
    deterministic(17)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = read(ROOT / "configs/rethink.json")["prompt_suffix"]
    groups, path = read(S.OUT / f"{split}_plan.json"), OUT / f"{split}_{model}{'_limit' if limit else ''}.jsonl"
    if limit:
        groups = groups[:limit]
        path.unlink(missing_ok=True)
    s = None if split == "dev" else read(OUT / "settings.json")[model]
    steer = STEER if s is None else sorted({PUBLISHED, s["steer"]["alpha"]})
    region = REGION if s is None else [s["region"]["alpha"]]
    done = {r["sample_id"] for r in lines(path)}
    processor = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"], local_files_only=True).image_processor
    backend, cells_of = load_backend(model, ROOT), S.boxes_on_cells(model)
    runner, start, n, worst = VPFC(backend, MAX_TOKENS[model]), time.time(), 0, 0.0
    with path.open("a", encoding="utf-8") as sink:
        for g in groups:
            if all(q["sample_id"] in done for q in g):
                continue
            with Image.open(DATA / g[0]["image"]) as source:
                image = source.convert("RGB")
            centres = torch.tensor(token_centres(model, image.size, processor), dtype=torch.float32)
            for q in g:
                if q["sample_id"] in done:
                    continue
                batch = backend.prepare(image, q["question"] + suffix)
                with torch.inference_mode():
                    z = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                plain = float(torch.logsumexp(z[backend.yes_ids], 0) - torch.logsumexp(z[backend.no_ids], 0))
                state, own = runner.prepare(batch), cells_of(q)
                if len(centres) != len(state[2]) or (own is not None and len(own) != len(centres)):
                    raise ValueError(f"{q['sample_id']}: {len(centres)} centres, {len(state[2])} tokens")
                heads, cells = runner.plan(state, centres)
                steered = runner.steer(state, heads, cells, steer)
                margins = {"sham": steered.pop(None), **{f"steer:x{a}": v for a, v in steered.items()},
                           **runner.boost(state, {f"region:x{a}": (cells, a) for a in region})}
                if not np.isfinite(list(margins.values())).all():
                    raise ValueError(f"{q['sample_id']}: non-finite margin")
                worst = max(worst, abs(margins["sham"] - plain))
                hit = None if own is None else {"region": float(own[cells].mean()), "chance": float(own.mean())}
                sink.write(json.dumps({"sample_id": q["sample_id"], "plain": round(plain, 4), "margins": {k: round(v, 4) for k, v in margins.items()},
                                       "on_object": hit}) + "\n")
                if limit:
                    print({k: round(v, 2) for k, v in margins.items()}, "plain", round(plain, 2), "heads", int(heads.sum()), "cells", len(cells), hit, flush=True)
            sink.flush()
            n += 1
            if n in (2, 10) or n % 25 == 0:
                print(f"[{model} {split}] {n}/{len(groups)} images in {time.time() - start:.0f}s, sham-plain worst {worst:.3f}, "
                      f"peak {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB", flush=True)
    print("OM_VPFC_COMPLETE", flush=True)


def load(model, split):
    """As om_self.load, with this experiment's margins."""
    qs = [q for g in read(S.OUT / f"{split}_plan.json") for q in g]
    got = {r["sample_id"]: r for r in lines(OUT / f"{split}_{model}.jsonl")}
    if any(q["sample_id"] not in got for q in qs):
        print(f"{model} {split}: incomplete ({len(got)}/{len(qs)})", flush=True)
        return None
    rows = [got[q["sample_id"]] for q in qs]
    return {"q": qs, "y": np.array([q["label"] == "yes" for q in qs]), "g": np.array([str(q["image_id"]) for q in qs]),
            "plain": np.array([r["plain"] for r in rows]), "on": [r["on_object"] for r in rows],
            "m": {k: np.array([r["margins"][k] for r in rows]) for k in rows[0]["margins"]}}


def choose():
    from fcct.io import write_json
    out = {}
    for m in MODELS:
        d = load(m, "dev")
        if d is None:
            sys.exit("VPFC_FAIL dev incomplete")
        sham, y = d["m"]["sham"], d["y"]
        gain = lambda name, t: recall(S.score_of(d, name, t), sham, y, ~y) - recall(sham, sham, y, ~y)
        out[m] = {}
        for kind, alphas in (("steer", STEER), ("region", REGION)):
            table = {(a, t): gain(f"{kind}:x{a}", t) for a in alphas for t in TYPES}
            a, t = max(table, key=lambda c: (table[c], -c[0]))
            out[m][kind] = {"alpha": a, "type": t, "dev_gain": table[a, t], "all": {f"{x}|{z}": v for (x, z), v in table.items()}}
    write_json(OUT / "settings.json", out)
    print(json.dumps(out, indent=1), flush=True)


def evaluate():
    from fcct.io import write_json
    from om_w1_eval import holm
    settings, own, result = read(OUT / "settings.json"), read(S.OUT / "settings.json"), {}
    for m in MODELS:
        d, o = load(m, "test"), S.load(m, "test")
        if d is None or o is None:
            continue
        sham, y, neg, g = o["m"]["sham"], d["y"], ~d["y"], d["g"]
        pick = lambda kind: S.score_of(d, f"{kind}:x{settings[m][kind]['alpha']}", settings[m][kind]["type"])
        X = {"self": S.score_of(o, "self", own["type"]), "tuned": pick("steer"), "published": d["m"][f"steer:x{PUBLISHED}"], "region": pick("region")}
        base, on = d["m"]["sham"], [h for h in d["on"] if h and h["chance"] > 0]
        flip = lambda who: 100 * float((X["published"][who] > 0).mean())
        e = {"V0": {"within": float(100 * (abs(base - d["plain"]) <= TOLERANCE[m]).mean()), "agreement": float(100 * ((base > 0) == (d["plain"] > 0)).mean())},
             "recall": {k: recall(v, sham, y, neg) for k, v in (("unedited", sham), *X.items())},
             "V1": compare(X["self"], X["tuned"], sham, y, neg, g), "V2": compare(X["tuned"], sham, sham, y, neg, g),
             "self_minus_published": compare(X["self"], X["published"], sham, y, neg, g), "self_minus_region": compare(X["self"], X["region"], sham, y, neg, g),
             "V3": {"misses_to_yes": flip(y & (base <= 0)), "correct_no_to_yes": flip(neg & (base <= 0))},
             "V4": {"region": 100 * float(np.mean([h["region"] for h in on])), "chance": 100 * float(np.mean([h["chance"] for h in on]))}}
        e["holds"] = {"V0": min(e["V0"].values()) >= 99, "V1": "better" if e["V1"]["lo"] > 0 else "worse" if e["V1"]["hi"] < 0 else "unclear", "V2": e["V2"]["lo"] > 0}
        result[m] = e
        print(m, json.dumps(e), flush=True)
    for rule in ("V1", "V2"):
        for m, v in holm({m: e[rule]["p"] for m, e in result.items()}).items():
            result[m].setdefault("p_holm", {})[rule] = v
    write_json(ROOT / "outputs/omission/vpfc.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["gpu", "choose", "eval"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    {"choose": choose, "eval": evaluate}[a.stage]() if a.stage != "gpu" else gpu(a.model, a.split, a.limit)
