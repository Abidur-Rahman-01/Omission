"""Final-layer states for the head-edit tests B9/B10 (docs/superpowers/specs/2026-12-28-head-edit.md).

    .venv/Scripts/python.exe -u scripts/om_review_gpu2.py --model qwen [--sets amber_exist amber_disc]

Fresh-test template, one full forward pass per question; stores the last decoder layer's output at the last prompt
token (index L of the feature stores) and the margin, in shards of 250 under outputs/omission/review/gpu2/<model>/<set>/.
The AMBER-existence margins must reproduce the B4 pass (outputs/omission/baselines/<model>/amber).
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

SHARD = 250
FILES = {"amber_exist": "data/fcct/amber_exist.jsonl", "amber_disc": "data/fcct/amber_disc.jsonl",
         "fresh2": "data/fcct/fresh2.jsonl"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--sets", nargs="+", default=["amber_exist", "amber_disc"], choices=list(FILES))
    args = parser.parse_args()

    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl
    from fcct.vlm import load_backend
    from om_baselines_eval import load_gpu
    from om_baselines_gpu import capture

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    backend = load_backend(args.model, ROOT)
    L = len(backend.layers)
    tolerance = 0.30 if backend.dtype == torch.bfloat16 or args.model in ("qwen7b", "internvl") else 0.05
    for name in args.sets:
        rows = read_jsonl(ROOT / FILES[name])
        saved = None
        if name == "amber_exist":
            b4 = load_gpu(args.model, "amber", [r["sample_id"] for r in rows])
            if b4 is None:
                raise ValueError(f"{args.model}: the B4 AMBER pass is missing or incomplete")
            saved = dict(zip([r["sample_id"] for r in rows], b4["margin"]))
        out = ROOT / "outputs/omission/review/gpu2" / args.model / name
        out.mkdir(parents=True, exist_ok=True)
        n_shards = (len(rows) + SHARD - 1) // SHARD
        print(f"[{args.model}] {name}: {len(rows)} rows, {n_shards} shards, final layer index {L}", flush=True)
        for s in range(n_shards):
            path = out / f"shard_{s:03d}.npz"
            if path.exists():
                continue
            start = time.time()
            chunk = rows[s * SHARD:(s + 1) * SHARD]
            hidden, margin = [], []
            for row in chunk:
                with Image.open(ROOT / "data/fcct" / row["image"]) as source:
                    image = source.convert("RGB")
                h, logits = capture(backend, backend.prepare(image, row["question"] + suffix), L)
                hidden.append(h)
                margin.append(float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0)))
            ids = np.array([r["sample_id"] for r in chunk])
            arrays = {"hidden": np.asarray(hidden, dtype=np.float16), "margin": np.asarray(margin, dtype=np.float32)}
            if saved is not None:
                diff = float(np.max(np.abs(arrays["margin"] - np.array([saved[i] for i in ids]))))
                if diff > tolerance:
                    raise ValueError(f"{args.model} {name} shard {s}: margin differs from the B4 pass by {diff:.3f}")
                arrays["reproduce_max_abs_diff"] = np.float32(diff)
            np.savez(path, ids=ids, layer=np.int32(L), **arrays)
            print(f"[{args.model}] {name} shard {s + 1}/{n_shards} ({time.time() - start:.0f}s)", flush=True)
    print("OM_REVIEW_GPU2_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
