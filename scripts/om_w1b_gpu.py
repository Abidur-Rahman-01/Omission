"""Context-leakage and second-null forwards (spec docs/superpowers/specs/2026-12-29-leakage-link.md).

    .venv/Scripts/python.exe -u scripts/om_w1b_gpu.py --model qwen

Per target (miss or hit) of outputs/omission/review/w1/<model>/plan_other.json:
  iso_shift     the target's question; its shifted footprint (same k and shape) kept, every other token blank-null
  iso_other     the target's question; another object's cells (target cells removed) kept, the rest blank-null
  iso_meannull  the target's question; its own cells kept, every other token the mean of the image's own tokens
Per absent-object negative of plan.json: iso_meannull with its paired positive's cells (threshold for N1).
C0: for the first 20 targets, iso recomputed with the blank null must reproduce results.jsonl.
Appends to results_b.jsonl (resumable).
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

import torch
from PIL import Image

from om_w1_gpu import Splicer, fill_colour


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    args = parser.parse_args()
    from fcct.experiment import deterministic
    from fcct.vlm import load_backend

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    d = ROOT / "outputs/omission/review/w1" / args.model
    targets = json.loads((d / "plan_other.json").read_text(encoding="utf-8"))["questions"]
    negatives = [q for q in json.loads((d / "plan.json").read_text(encoding="utf-8"))["questions"] if q["role"] == "negative"]
    saved_iso = {}
    for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        saved_iso[(r["sample_id"], r["role"], r.get("paired_with"))] = r["iso"]
    out_path = d / "results_b.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["sample_id"], r["role"], r.get("paired_with")))
    backend = load_backend(args.model, ROOT)
    splicer = Splicer(backend)
    colour = fill_colour(backend)
    tolerance = 1.0 if args.model in ("qwen7b", "internvl") else (0.30 if backend.dtype == torch.bfloat16 else 0.05)

    @torch.inference_mode()
    def run(batch, mode=None, cells=None):
        splicer.mode, splicer.cells = mode, cells
        try:
            logits = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            splicer.mode = None
        return float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0))

    @torch.inference_mode()
    def record(batch):
        splicer.mode = "record"
        try:
            backend.model(**batch, use_cache=False, logits_to_keep=1)
        finally:
            splicer.mode = None
        return splicer.recorded

    items = [("target", q) for q in targets] + [("negative", q) for q in negatives]
    blank_cache, mean_cache, worst, start = {}, {}, 0.0, time.time()
    print(f"[{args.model}] {len(targets)} targets, {len(negatives)} negatives ({len(done)} done)", flush=True)
    with out_path.open("a", encoding="utf-8") as sink:
        for n, (kind, q) in enumerate(items):
            key = (q["sample_id"], q["role"], q.get("paired_with"))
            if key in done:
                continue
            with Image.open(ROOT / "data/fcct" / q["image"]) as source:
                image = source.convert("RGB")
            text = q["question"] + suffix
            batch = backend.prepare(image, text)
            if image.size not in blank_cache:
                blank_cache.clear()
                blank_cache[image.size] = record(backend.prepare(Image.new("RGB", image.size, colour), text))
            if q["image"] not in mean_cache:
                mean_cache.clear()
                real = record(batch)
                mean_cache[q["image"]] = real.mean(0, keepdim=True).expand_as(real).contiguous()
            blank, mean = blank_cache[image.size], mean_cache[q["image"]]
            if blank.shape[0] != q["total_tokens"]:
                raise ValueError(f"{q['sample_id']}: {blank.shape[0]} tokens vs plan {q['total_tokens']}")
            rec = {"sample_id": q["sample_id"], "role": q["role"], "paired_with": q.get("paired_with")}
            splicer.null = mean
            rec["iso_meannull"] = run(batch, "keep", q["cells"])
            splicer.null = blank
            if kind == "target":
                if q.get("shift_cells") is not None:
                    rec["iso_shift"] = run(batch, "keep", q["shift_cells"])
                if q.get("other_cells") is not None:
                    rec["iso_other"] = run(batch, "keep", q["other_cells"])
                if n < 20:
                    iso = run(batch, "keep", q["cells"])
                    diff = abs(iso - saved_iso[key])
                    worst = max(worst, diff)
                    if diff > tolerance:
                        raise ValueError(f"C0: {q['sample_id']} iso {iso:.3f} vs saved {saved_iso[key]:.3f}")
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            if (n + 1) % 100 == 0:
                print(f"[{args.model}] {n + 1}/{len(items)} ({time.time() - start:.0f}s)", flush=True)
    print(f"[{args.model}] C0 worst iso reproduction difference {worst:.4f}", flush=True)
    print("OM_W1B_GPU_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
