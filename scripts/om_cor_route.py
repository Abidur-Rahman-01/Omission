"""Routing rule of Certified Omission Recovery (spec 2026-12-10): which categories get the rich view.

    .venv/Scripts/python.exe -u scripts/om_cor_route.py --model qwen --images fresh2

Routed set per image: the categories the caption mentions, plus the 16 unmentioned categories with the highest
answer margin A on the base inventory. Fixed rule, no learning. Writes
outputs/omission/<m>/inventory_rich/<images>/route.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

TOP_UNMENTIONED = 16
CAPTIONS = {"pope": "captions.jsonl", "fresh": "captions_fresh.jsonl", "fresh2": "captions_fresh2.jsonl", "fresh3": "captions_fresh3.jsonl",
            "amber": "captions_amber.jsonl"}


def load_base(model: str, images: str):
    shards = sorted((ROOT / "outputs/omission" / model / "inventory" / images).glob("shard_*.npz"))
    parts = [np.load(p) for p in shards]
    key = "A" if "A" in parts[0] else "margin"
    return {"image_id": np.concatenate([p["image_id"] for p in parts]),
            "A": np.concatenate([p[key] for p in parts]), "Q": np.concatenate([p["Q"] for p in parts])}


def load_captions(model: str, images: str, prompt: str = "detail") -> dict:
    name = CAPTIONS[images]
    if prompt == "every":
        name = name.replace(".jsonl", "_every.jsonl")
    path = ROOT / "outputs/omission" / model / "base" / name
    return {json.loads(l)["image_id"]: json.loads(l)["caption"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def mention_function(images: str):
    """text -> set of vocabulary indices it mentions."""
    from om_cor_inventory import vocabulary
    names = vocabulary(images)
    if images == "amber":
        import amber_metric
        index = {w: k for k, w in enumerate(names)}
        return lambda text: {index[w] for w in amber_metric.mentioned(text)}
    from fcct.om_chair import CHAIR
    chair = CHAIR(ROOT / "data/fcct/sources/chair_dl/synonyms.txt")
    node_index = {chair.inverse_synonym_dict[n]: k for k, n in enumerate(names)}
    return lambda text: {node_index[n] for n in chair.caption_to_words(text)[1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True, choices=list(CAPTIONS))
    args = parser.parse_args()
    base = load_base(args.model, args.images)
    captions = load_captions(args.model, args.images)
    mentions = mention_function(args.images)
    route = {}
    for i, image_id in enumerate(base["image_id"].tolist()):
        m = mentions(captions[image_id])
        order = [c for c in np.argsort(-base["A"][i], kind="stable") if c not in m][:TOP_UNMENTIONED]
        route[str(image_id)] = sorted(int(c) for c in m | set(order))
    out = ROOT / "outputs/omission" / args.model / "inventory_rich" / args.images
    out.mkdir(parents=True, exist_ok=True)
    (out / "route.json").write_text(json.dumps(route), encoding="utf-8")
    sizes = [len(v) for v in route.values()]
    print(f"[{args.model}/{args.images}] routed {np.mean(sizes):.1f} categories per image (max {max(sizes)}), "
          f"{len(route)} images", flush=True)


if __name__ == "__main__":
    main()
