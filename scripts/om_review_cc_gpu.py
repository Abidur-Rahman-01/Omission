"""Contextual calibration (spec docs/superpowers/specs/2026-12-28-review-response.md, B8).

    .venv/Scripts/python.exe -u scripts/om_review_cc_gpu.py --model qwen

For every object category of the fresh set, the fresh-test question (same template and suffix) is asked about
three content-free 640x480 images (black, white, mid-grey) under the model's default configuration. Writes
outputs/omission/review/cc_<model>.json: {category: [margin_black, margin_white, margin_grey]}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

COLOURS = {"black": (0, 0, 0), "white": (255, 255, 255), "grey": (128, 128, 128)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    args = parser.parse_args()
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.rb_data import question_object
    from fcct.vlm import load_backend

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    questions = {}
    for row in read_jsonl(ROOT / "data/fcct/fresh.jsonl"):
        questions.setdefault(question_object(row), row["question"])
    backend = load_backend(args.model, ROOT)
    images = {name: Image.new("RGB", (640, 480), rgb) for name, rgb in COLOURS.items()}
    out = {}
    with torch.inference_mode():
        for category, question in sorted(questions.items()):
            margins = []
            for name in ("black", "white", "grey"):
                logits = backend.logits(backend.prepare(images[name], question + suffix)).float()
                margins.append(float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0)))
            out[category] = margins
    path = ROOT / "outputs/omission/review" / f"cc_{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"model": args.model, "questions": questions, "margins": out})
    print(f"{args.model}: {len(out)} categories -> {path}", flush=True)


if __name__ == "__main__":
    main()
