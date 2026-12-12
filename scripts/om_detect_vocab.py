"""Open-vocabulary detector evidence for every image and vocabulary category (spec Amendment 5).

score[i, j] = max over GroundingDINO queries and over category j's prompt tokens of sigmoid(logit), with categories
packed into prompts "a . b . c ." of at most 200 tokens. Captioner-independent.

    .venv/Scripts/python.exe -u scripts/om_detect_vocab.py --images pope fresh fresh2 fresh3 amber
Output: outputs/omission/detector/<images>.npz (image_id, names, score). Resumable per image set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

DETECTOR = "IDEA-Research/grounding-dino-tiny"
MAX_TOKENS = 200
OUT = ROOT / "outputs/omission/detector"


def pack(names, tokenizer):
    """Prompts and, per prompt, [(category index, char start, char end)]."""
    prompts, current, spans = [], "", []
    for j, name in enumerate(names):
        piece = name.lower() + " ."
        trial = (current + " " + piece).strip()
        if current and len(tokenizer(trial).input_ids) > MAX_TOKENS:
            prompts.append((current, spans))
            current, spans, trial = "", [], piece
        start = len(trial) - len(piece)
        spans.append((j, start, start + len(name)))
        current = trial
    prompts.append((current, spans))
    return prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N images, written to <images>_smoke.npz")
    p.add_argument("--memory_fraction", type=float, default=0.25,
                   help="cap on this process's share of GPU memory, so it cannot push the main queue into host memory")
    args = p.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from fcct.io import read_jsonl
    from om_cor_inventory import vocabulary
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    processor = AutoProcessor.from_pretrained(DETECTOR)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR).to("cuda").eval()
    tok = processor.tokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    for images in args.images:
        path = OUT / (f"{images}_smoke.npz" if args.limit else f"{images}.npz")
        if path.exists():
            print(f"[detect] {images}: done", flush=True)
            continue
        names = vocabulary(images)
        prompts = pack(names, tok)
        token_sets = []
        for text, spans in prompts:
            enc = tok(text, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            token_sets.append([(j, [t for t, (a, b) in enumerate(offsets) if b > a and a >= s and b <= e]) for j, s, e in spans])
        rows = list(read_jsonl(ROOT / "data/fcct" / f"{images}.jsonl"))[:args.limit or None]
        print(f"[detect] {images}: {len(rows)} images, {len(names)} categories, {len(prompts)} prompts", flush=True)
        score = np.zeros((len(rows), len(names)), np.float32)
        t0 = time.time()
        for r, row in enumerate(rows):
            with Image.open(ROOT / "data/fcct" / row["image"]) as src:
                image = src.convert("RGB")
            for (text, _), sets in zip(prompts, token_sets):
                inputs = processor(images=image, text=text, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    logits = model(**inputs).logits[0].float().sigmoid()  # queries x text positions
                for j, toks in sets:
                    if toks:
                        score[r, j] = float(logits[:, toks].max())
            if (r + 1) % 200 == 0:
                print(f"[detect] {images} {r + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(path, image_id=np.array([row["image_id"] for row in rows]), names=np.array(names), score=score)
        print(f"[detect] {images}: wrote {path}", flush=True)
    print("OM_DETECT_VOCAB_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
