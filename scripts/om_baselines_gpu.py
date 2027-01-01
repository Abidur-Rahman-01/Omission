"""GPU scores for the read-out baselines and transfer test (spec docs/superpowers/specs/2026-12-28-readout-baselines-transfer.md).

    .venv/Scripts/python.exe -u scripts/om_baselines_gpu.py --model qwen [--passes vcd t2 amber] [--limit N]

Passes (resumable, shards of 250 rows) under outputs/omission/baselines/<model>/<pass>/:
  vcd    fresh set, fresh-test template: clean and VCD first-token log p(yes), log p(no). The clean margin must
         reproduce the margin saved by the fresh extraction (outputs/readback/<model>/features/fresh).
  t2     fresh set, template 2 ("Does the image contain a/an X? Answer with yes or no."): margin and the residual
         stream at the probe's layer.
  amber  AMBER existence questions (data/fcct/amber_exist.jsonl), fresh-test template: margin and probe-layer state.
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
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

SHARD = 250
FILES = {"vcd": "data/fcct/fresh.jsonl", "t2": "data/fcct/fresh.jsonl", "amber": "data/fcct/amber_exist.jsonl"}


def template2(row) -> str:
    from fcct.study import article
    name = row["object"]
    return f"Does the image contain {article(name)} {name}? Answer with yes or no."


def yes_no(backend, logits):
    logp = torch.log_softmax(logits.float(), dim=-1)
    yes = float(torch.logsumexp(logp[backend.yes_ids], 0))
    no = float(torch.logsumexp(logp[backend.no_ids], 0))
    return max(yes, -1e4), max(no, -1e4)


@torch.inference_mode()
def capture(backend, batch, layer: int):
    """Residual stream at the last prompt token at index ``layer`` (0 = input to layer 0) and the output logits."""
    store = {}
    if layer == 0:
        def pre(module, args, kwargs):
            store["h"] = (args[0] if args else kwargs["hidden_states"])[0, -1].detach().float().cpu()
        handle = backend.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
    else:
        def post(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            store["h"] = out[0, -1].detach().float().cpu()
        handle = backend.layers[layer - 1].register_forward_hook(post)
    try:
        logits = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        handle.remove()
    return store["h"].numpy().astype(np.float16), logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--passes", nargs="+", default=["vcd", "t2", "amber"], choices=list(FILES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-root", default="outputs/omission/baselines")
    args = parser.parse_args()
    if args.limit is not None and args.output_root == "outputs/omission/baselines":
        parser.error("--limit runs must use a separate --output-root")

    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl
    from fcct.study import diffusion_noise, sample_seed, vcd_logits
    from fcct.vlm import load_backend

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix, vcd = study["prompt_suffix"], study["vcd"]
    layer = int(json.loads((ROOT / "outputs/readback" / args.model / "results.json").read_text(encoding="utf-8"))
                ["selection"]["probe_best_layer"])
    saved_fresh = None
    fresh_dir = ROOT / "outputs/readback" / args.model / "features/fresh"
    backend = load_backend(args.model, ROOT)
    tolerance = 0.30 if backend.dtype == torch.bfloat16 else 0.05

    for name in args.passes:
        rows = read_jsonl(ROOT / FILES[name])
        if args.limit is not None:
            rows = rows[:args.limit]
        out = ROOT / args.output_root / args.model / name
        out.mkdir(parents=True, exist_ok=True)
        n_shards = (len(rows) + SHARD - 1) // SHARD
        if name == "vcd" and saved_fresh is None:
            from fcct.rb_features import ShardStore
            meta = json.loads((fresh_dir / "meta.json").read_text(encoding="utf-8"))
            all_fresh = read_jsonl(ROOT / "data/fcct/fresh.jsonl")
            store = ShardStore(fresh_dir, all_fresh, model=meta["model"], shard=meta["shard"])
            saved_fresh = dict(zip([r["sample_id"] for r in all_fresh], store.load_margins()))
        print(f"[{args.model}] {name}: {len(rows)} rows, {n_shards} shards, probe layer {layer}", flush=True)
        for s in range(n_shards):
            path = out / f"shard_{s:03d}.npz"
            if path.exists():
                continue
            start = time.time()
            chunk = rows[s * SHARD:(s + 1) * SHARD]
            rec = {k: [] for k in ("lp_yes", "lp_no", "vcd_yes", "vcd_no", "margin", "hidden")}
            for row in chunk:
                with Image.open(ROOT / "data/fcct" / row["image"]) as source:
                    image = source.convert("RGB")
                if name == "vcd":
                    batch = backend.prepare(image, row["question"] + suffix)
                    clean = backend.logits(batch)
                    noisy_pixels = diffusion_noise(batch["pixel_values"], vcd["noise_step"], sample_seed("vcd", row["sample_id"]))
                    cd = vcd_logits(clean, backend.logits(batch, noisy_pixels), vcd["alpha"], vcd["beta"])
                    y, n = yes_no(backend, clean)
                    vy, vn = yes_no(backend, cd)
                    rec["lp_yes"].append(y); rec["lp_no"].append(n); rec["vcd_yes"].append(vy); rec["vcd_no"].append(vn)
                    rec["margin"].append(float(torch.logsumexp(clean[backend.yes_ids], 0) - torch.logsumexp(clean[backend.no_ids], 0)))
                else:
                    text = template2(row) if name == "t2" else row["question"] + suffix
                    h, logits = capture(backend, backend.prepare(image, text), layer)
                    rec["hidden"].append(h)
                    rec["margin"].append(float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0)))
            ids = np.array([r["sample_id"] for r in chunk])
            arrays = {k: np.asarray(v, dtype=np.float16 if k == "hidden" else np.float32) for k, v in rec.items() if v}
            if name == "vcd":
                diff = float(np.max(np.abs(arrays["margin"] - np.array([saved_fresh[i] for i in ids]))))
                if diff > tolerance:
                    raise ValueError(f"{args.model} vcd shard {s}: clean margin differs from the saved fresh margin by {diff:.3f}")
                arrays["reproduce_max_abs_diff"] = np.float32(diff)
            np.savez(path, ids=ids, layer=np.int32(layer), **arrays)
            print(f"[{args.model}] {name} shard {s + 1}/{n_shards} ({len(chunk)} rows, {time.time() - start:.0f}s)", flush=True)
    print("OM_BASELINES_GPU_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
