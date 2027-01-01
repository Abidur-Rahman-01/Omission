"""Forwards for in-context evidence restoration (spec docs/superpowers/specs/2026-12-29-context-restoration.md).

    .venv/Scripts/python.exe -u scripts/om_restore_gpu.py --model qwen --split dev
    .venv/Scripts/python.exe -u scripts/om_restore_gpu.py --model qwen --split test --alpha 8

Per question of outputs/omission/restore/<model>/<split>_plan.json: the yes/no margin and its logit-lens trace over
layers under every condition. The sham row (same mask path, no edit) must reproduce the saved margin (V0). Appends to
<split>_results.jsonl (resumable).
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

ALPHAS = (2, 4, 8, 16, 32, 64)
FACTORIAL = ["read_only:own", "no_mix:own", "isolate:own", "read_only:shift", "isolate:shift"]
KNOCKOUT = ["knockout:own", "knockout:rand"]
DEV = ["sham"] + [f"boost:{c}:x{a}" for a in ALPHAS for c in ("own", "shift")] + FACTORIAL + KNOCKOUT


def test_conditions(alpha):
    boosts = [f"boost:{c}:x{alpha:g}" for c in ("own", "shift", "rand", "other")]
    windows = [f"boost:own@{w}:x{alpha:g}" for w in ("early", "mid", "late")]
    return ["sham"] + boosts + windows + FACTORIAL + KNOCKOUT


# Rows x sequence length per language-model call; larger batches spill out of 16 GB (LLaVA at 9,000: 15 s/question).
MAX_TOKENS = {"qwen": 9000, "llava": 2600, "qwen7b": 5000, "internvl": 5000, "smolvlm": 9000, "idefics3": 5000}


def key_of(q):
    return q["sample_id"], q["role"], q.get("paired_with")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    if args.split == "test" and not args.alpha:
        parser.error("the test split needs the alpha fixed on dev")

    from fcct.experiment import deterministic
    from fcct.om_capture import tolerance
    from fcct.om_restore import Restorer
    from fcct.idefics3 import EXTRA, Idefics3VLM
    from fcct.vlm import MODELS, load_backend

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    base = ROOT / "outputs/omission/restore" / args.model
    questions = json.loads((base / f"{args.split}_plan.json").read_text(encoding="utf-8"))["questions"]
    names = DEV if args.split == "dev" else test_conditions(args.alpha)
    path = base / f"{args.split}_results.jsonl"
    if args.limit:
        questions, path = questions[:args.limit], base / f"{args.split}_limit.jsonl"
        path.unlink(missing_ok=True)
    done = {key_of(json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    backend = Idefics3VLM(args.model) if args.model in EXTRA else load_backend(args.model, ROOT)
    tol = tolerance(backend.dtype, {**MODELS, **EXTRA}[args.model]["precision"] == "int8")
    runner = Restorer(backend, args.max_tokens or MAX_TOKENS[args.model])
    start, worst, over, count = time.time(), 0.0, 0, 0
    print(f"[{args.model} {args.split}] {len(questions)} questions ({len(done)} done), {len(names)} conditions, "
          f"V0 tolerance {tol}", flush=True)
    with path.open("a", encoding="utf-8") as sink:
        for n, q in enumerate(questions):
            if key_of(q) in done:
                continue
            with Image.open(ROOT / "data/fcct" / q["image"]) as source:
                image = source.convert("RGB")
            res = runner.run(backend.prepare(image, q["question"] + study["prompt_suffix"]), q, names)
            diff = abs(res["sham"][0] - q["saved_margin"])
            worst, over, count = max(worst, diff), over + (diff > tol), count + 1
            sink.write(json.dumps({"sample_id": q["sample_id"], "role": q["role"], "paired_with": q.get("paired_with"),
                                   "margins": {k: round(v[0], 4) for k, v in res.items()},
                                   "lens": {k: [round(x, 2) for x in v[1]] for k, v in res.items()}}) + "\n")
            sink.flush()
            if count in (5, 20) or (n + 1) % 100 == 0:
                print(f"[{args.model} {args.split}] {n + 1}/{len(questions)} ({time.time() - start:.0f}s for {count}; V0 "
                      f"worst {worst:.3f}, {over}/{count} over; peak {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB)",
                      flush=True)
    print(f"[{args.model} {args.split}] V0 worst {worst:.4f}, {over}/{count} over tolerance; "
          f"{time.time() - start:.0f}s", flush=True)
    print("OM_RESTORE_GPU_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
