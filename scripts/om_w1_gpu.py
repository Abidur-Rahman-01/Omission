"""Token-sufficiency forwards (spec docs/superpowers/specs/2026-12-29-token-sufficiency.md).

    .venv/Scripts/python.exe -u scripts/om_w1_gpu.py --model qwen [--limit N]

For every question of outputs/omission/review/w1/<model>/plan.json, the yes/no margin under
  base      no replacement (T0: must reproduce the saved default-configuration margin)
  iso       the object's token cells as encoded in the real image, every other visual token null
  iso_enc   the image with every pixel outside the object's boxes set to the fill colour; its object cells kept,
            every other visual token null
  abl       (hits) the object's cells null, every other token real
  abl_rand  (hits with enough non-object cells) k random non-object cells null
Null tokens: the model's own features at the same positions for a constant image of the same size, filled with the
colour the processor normalises to zero. Replacement is applied to the output of get_image_features, the projector
output that the model scatters into its image-token positions. Results are appended to results.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image, ImageDraw


class Splicer:
    """Wraps model.model.get_image_features; edits the flat [n_tokens, D] feature matrix by row."""

    def __init__(self, backend):
        self.inner = backend.model.model
        self.original = self.inner.get_image_features
        self.mode, self.cells, self.null, self.recorded = None, None, None, None
        self.inner.get_image_features = self._wrapped

    def _wrapped(self, *args, **kwargs):
        feats = self.original(*args, **kwargs)
        if self.mode is None:
            return feats
        parts = list(feats) if isinstance(feats, (list, tuple)) else [feats]
        shapes = [p.shape for p in parts]
        dim = shapes[0][-1]
        flat = torch.cat([p.reshape(-1, dim) for p in parts], 0)
        if self.mode == "record":
            self.recorded = flat.detach().clone()
            return feats
        if self.null is None or self.null.shape != flat.shape:
            raise ValueError(f"null features {None if self.null is None else tuple(self.null.shape)} vs {tuple(flat.shape)}")
        cells = torch.as_tensor(self.cells, device=flat.device, dtype=torch.long)
        if self.mode == "keep":
            new = self.null.to(flat.dtype).clone()
            new[cells] = flat[cells]
        elif self.mode == "drop":
            new = flat.clone()
            new[cells] = self.null.to(flat.dtype)[cells]
        else:
            raise ValueError(self.mode)
        out, start = [], 0
        for shape in shapes:
            n = int(np.prod(shape[:-1]))
            out.append(new[start:start + n].reshape(shape))
            start += n
        if isinstance(feats, tuple):
            return tuple(out)
        if isinstance(feats, list):
            return out
        return out[0]


def fill_colour(backend):
    mean = backend.processor.image_processor.image_mean
    return tuple(int(round(255 * m)) for m in mean)


def masked_image(image, boxes, colour):
    """Every pixel outside the union of the object's COCO boxes set to ``colour`` (box_mask's inclusive rectangles)."""
    import math
    keep = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(keep)
    for x, y, w, h in boxes:
        draw.rectangle((math.floor(x), math.floor(y), math.ceil(x + w) - 1, math.ceil(y + h) - 1), fill=255)
    return Image.composite(image, Image.new("RGB", image.size, colour), keep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    from fcct.experiment import deterministic
    from fcct.vlm import load_backend

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    base_dir = ROOT / "outputs/omission/review/w1" / args.model
    plan = json.loads((base_dir / "plan.json").read_text(encoding="utf-8"))
    questions = plan["questions"][:args.limit] if args.limit else plan["questions"]
    out_path = base_dir / ("results.jsonl" if not args.limit else "results_limit.jsonl")
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            q = json.loads(line)
            done.add((q["sample_id"], q["role"], q.get("paired_with")))
    backend = load_backend(args.model, ROOT)
    splicer = Splicer(backend)
    colour = fill_colour(backend)
    tolerance = 1.0 if args.model in ("qwen7b", "internvl") else (0.30 if backend.dtype == torch.bfloat16 else 0.05)
    print(f"[{args.model}] {len(questions)} questions ({len(done)} done), fill {colour}, tolerance {tolerance}", flush=True)

    @torch.inference_mode()
    def margin(batch, mode=None, cells=None):
        splicer.mode, splicer.cells = mode, cells
        try:
            logits = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            splicer.mode = None
        return float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0))

    @torch.inference_mode()
    def features_of(image, text):
        splicer.mode = "record"
        try:
            backend.model(**backend.prepare(image, text), use_cache=False, logits_to_keep=1)
        finally:
            splicer.mode = None
        return splicer.recorded

    null_cache, start, worst = {}, time.time(), 0.0
    with out_path.open("a", encoding="utf-8") as sink:
        for n, q in enumerate(questions):
            key = (q["sample_id"], q["role"], q.get("paired_with"))
            if key in done:
                continue
            with Image.open(ROOT / "data/fcct" / q["image"]) as source:
                image = source.convert("RGB")
            text = q["question"] + suffix
            if image.size not in null_cache:
                null_cache.clear()
                null_cache[image.size] = features_of(Image.new("RGB", image.size, colour), text)
            null = null_cache[image.size]
            if null.shape[0] != q["total_tokens"]:
                raise ValueError(f"{q['sample_id']}: {null.shape[0]} visual tokens vs plan {q['total_tokens']}")
            splicer.null = null
            batch = backend.prepare(image, text)
            rec = {"sample_id": q["sample_id"], "role": q["role"], "paired_with": q.get("paired_with"),
                   "base": margin(batch), "iso": margin(batch, "keep", q["cells"])}
            diff = abs(rec["base"] - q["saved_margin"])
            worst = max(worst, diff)
            if diff > tolerance:
                raise ValueError(f"T0: {q['sample_id']} base {rec['base']:.3f} vs saved {q['saved_margin']:.3f}")
            masked = backend.prepare(masked_image(image, q["boxes"], colour), text)
            rec["iso_enc"] = margin(masked, "keep", q["cells"])
            if q["role"] == "hit":
                rec["abl"] = margin(batch, "drop", q["cells"])
                if q.get("rand_cells") is not None:
                    rec["abl_rand"] = margin(batch, "drop", q["rand_cells"])
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            if (n + 1) % 50 == 0:
                print(f"[{args.model}] {n + 1}/{len(questions)} ({time.time() - start:.0f}s; T0 worst {worst:.3f})", flush=True)
    print(f"[{args.model}] T0 worst base-vs-saved difference {worst:.4f}", flush=True)
    print("OM_W1_GPU_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
