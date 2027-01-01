"""Generation under restoration edits on VQA v2 questions (spec docs/superpowers/specs/2026-12-29-restoration-vqa.md).

    .venv/Scripts/python.exe -u scripts/om_vqa_gpu.py --model qwen --split dev
    .venv/Scripts/python.exe -u scripts/om_vqa_gpu.py --model qwen --split test --alpha 8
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from PIL import Image

from om_restore_gpu import MAX_TOKENS

ALPHAS = (2, 4, 8, 16, 32)
SUFFIX = " Answer the question using a single word or phrase."
DEV = ["sham"] + [f"boost:{c}:x{a}" for a in ALPHAS for c in ("own", "shift")] + ["read_only:own"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MAX_TOKENS))
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--alpha", type=float)
    args = parser.parse_args()
    if args.split == "test" and not args.alpha:
        parser.error("the test split needs the alpha fixed on dev")
    from fcct.experiment import deterministic
    from fcct.om_restore_gen import Generator
    from fcct.vlm import load_backend

    deterministic(17)
    base = ROOT / "outputs/omission/vqa" / args.model
    questions = json.loads((base / f"{args.split}_plan.json").read_text(encoding="utf-8"))["questions"]
    names = DEV if args.split == "dev" else ["sham"] + [f"boost:{c}:x{args.alpha:g}" for c in ("own", "shift", "rand")] + ["read_only:own"]
    path = base / f"{args.split}_results.jsonl"
    done = {json.loads(l)["question_id"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    backend = load_backend(args.model, ROOT)
    runner, start, count, same, checked = Generator(backend, MAX_TOKENS[args.model]), time.time(), 0, 0, 0
    print(f"[{args.model} {args.split}] {len(questions)} questions ({len(done)} done), {names}", flush=True)
    with path.open("a", encoding="utf-8") as sink:
        for n, q in enumerate(questions):
            if q["question_id"] in done:
                continue
            with Image.open(ROOT / "data/fcct" / q["image"]) as source:
                image = source.convert("RGB")
            batch = backend.prepare(image, q["question"] + SUFFIX)
            record = {"question_id": q["question_id"], "answers": runner.generate(batch, q, names)}
            if args.split == "dev" and n < 20:  # G0
                with torch.inference_mode():
                    ids = backend.model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=8, repetition_penalty=1.0,
                                                 temperature=None, top_p=None, top_k=None)
                record["own_generation"] = backend.processor.tokenizer.decode(
                    ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                checked, same = checked + 1, same + (record["own_generation"] == record["answers"]["sham"])
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            count += 1
            if count in (5, 20) or (n + 1) % 100 == 0:
                print(f"[{args.model} {args.split}] {n + 1}/{len(questions)} ({time.time() - start:.0f}s for {count}; G0 "
                      f"{same}/{checked}; peak {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB)", flush=True)
    print("OM_VQA_GPU_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
