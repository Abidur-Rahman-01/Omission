"""Inventories for Certified Omission Recovery (docs/superpowers/specs/2026-12-10-certified-omission-recovery.md).

    .venv/Scripts/python.exe -u scripts/om_cor_inventory.py --model qwen --images fresh2              # base view
    .venv/Scripts/python.exe -u scripts/om_cor_inventory.py --model qwen --images fresh2 --view rich  # look again

Same cached-tail procedure as om_inventory.py (whose helpers it reuses): per image one prefix pass per view, the
question tails on copies of the prefix KV cache. Vocabulary: the 80 COCO categories, or AMBER's 340 objects for
--images amber. The rich view scores only the routed categories of outputs/omission/<m>/inventory_rich/<images>/
route.json (written by om_cor_route.py); LLaVA's rich view is five passes (padded square + four tiles) and its
score is the maximum over them. Writes shard_*.npz with image_id, A (answer margin) and Q (read-out probe), NaN
where a category was not scored, plus check.json (stitched prompts equal the processor's; cached tails versus a
full forward pass on the first image).
"""
from __future__ import annotations

import argparse
import copy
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

from om_inventory import BATCH, common_prefix, question, refit_q

IMAGES = {"pope": "data/fcct/pope.jsonl", "fresh": "data/fcct/fresh.jsonl", "fresh2": "data/fcct/fresh2.jsonl", "fresh3": "data/fcct/fresh3.jsonl",
          "amber": "data/fcct/amber.jsonl"}
SHARD = 50
INTERNVL_RICH = {"upsample": 4, "max_patches": 24}


def vocabulary(images: str) -> list[str]:
    if images == "amber":
        return sorted(json.loads((ROOT / "data/amber/relation.json").read_text(encoding="utf-8")))
    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    return [c["name"] for c in sorted(instances["categories"], key=lambda c: c["id"])]


def views(model: str, kind: str, image):
    """[(view image, processor kwargs)] for the base or rich view."""
    from PIL import Image
    from fcct.om_views import passes
    if kind == "base":
        return [(image, {})]
    if model == "llava":
        return passes("llava", "tiles", image)
    if model in ("qwen", "qwen7b"):
        return passes(model, "high", image)
    up = image.resize((image.size[0] * INTERNVL_RICH["upsample"], image.size[1] * INTERNVL_RICH["upsample"]),
                      Image.Resampling.BICUBIC)
    return [(up, {"max_patches": INTERNVL_RICH["max_patches"]})]


def prepare_view(backend, model: str, view, text: str, kwargs: dict):
    if model == "llava":
        if kwargs:
            raise ValueError("LLaVA views take no processor kwargs")
        return backend.batch(view, text)[0]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = backend.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = backend.processor(text=[prompt], images=[view.convert("RGB")], return_tensors="pt", **kwargs)
    batch = {k: v.to(backend.device) for k, v in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].to(backend.dtype)
    return batch


def prompt_text(backend, model: str, text: str) -> str:
    if model == "llava":
        from fcct.llava import prompt_for
        return prompt_for(text)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return backend.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(BATCH))
    parser.add_argument("--images", required=True, choices=list(IMAGES))
    parser.add_argument("--view", default="base", choices=["base", "rich"])
    parser.add_argument("--batch", type=int)
    parser.add_argument("--limit", type=int, help="first N images (smoke test; writes to *_smoke)")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.rb_features import _tensor, capture_last_token
    from fcct.vlm import load_backend

    deterministic(17)
    rows = read_jsonl(ROOT / IMAGES[args.images])
    images, seen = [], set()
    for r in rows:
        if r["image_id"] not in seen:
            seen.add(r["image_id"])
            images.append(r)
    if args.limit:
        images = images[:args.limit]
    names = vocabulary(args.images)
    folder = ("inventory" if args.view == "base" else "inventory_rich") + ("_smoke" if args.limit else "")
    out = ROOT / "outputs/omission" / args.model / folder / args.images
    out.mkdir(parents=True, exist_ok=True)
    route = None
    if args.view == "rich":
        route_path = ROOT / "outputs/omission" / args.model / ("inventory_rich_smoke" if args.limit else "inventory_rich") / args.images / "route.json"
        route = {int(k): v for k, v in json.loads(route_path.read_text(encoding="utf-8")).items()}

    probe, layer = refit_q(args.model)
    suffix = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))["prompt_suffix"]
    backend = load_backend(args.model, ROOT)
    if args.model == "internvl" and args.view == "rich":
        backend.processor.image_processor.max_patches = INTERNVL_RICH["max_patches"]
    model = backend.model
    tokenizer = backend.processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    batch_size = args.batch or BATCH[args.model]
    if args.model == "internvl" and args.view == "rich" and not args.batch:
        batch_size = 4  # ~6,400-token prefix: 8 KV-cache copies (~2.9 GB) on top of int8 weights spill out of 16 GB
    texts = [question(n) + suffix for n in names]
    raw = [tokenizer(prompt_text(backend, args.model, t), add_special_tokens=False)["input_ids"] for t in texts]
    lcp = common_prefix(raw)
    tails = [r[lcp:] for r in raw]
    yes_ids = torch.tensor(backend.yes_ids, device=backend.device)
    no_ids = torch.tensor(backend.no_ids, device=backend.device)
    lm = getattr(model, "model", model)
    print(f"[{args.model}/{args.images}/{args.view}] {len(images)} images, {len(names)} categories, Q layer {layer}, "
          f"batch {batch_size}", flush=True)

    captured = {}
    if layer == 0:
        handle = backend.layers[0].register_forward_pre_hook(
            lambda m, a, kw: captured.__setitem__("h", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True)
    else:
        handle = backend.layers[layer - 1].register_forward_hook(
            lambda m, a, o: captured.__setitem__("h", _tensor(o).detach()))

    # InternVL's rich view (~6,400 tokens) peaks at ~20 GB in one forward and spills out of 16 GB (~176 s per image).
    # Causal attention makes a chunked prefill (vision tower a few tiles at a time, LLM 1,024 tokens at a time over
    # the KV cache) the same computation: ~2 s and ~9.7 GB peak. Margins differ from one pass only by LLM.int8's
    # per-matrix outlier choice (0.25 on the checked item). Used for every InternVL rich score, so all are alike.
    chunk_prefix = args.model == "internvl" and args.view == "rich"

    def chunked_prefix(prefix, P, tile_chunk=5, tok_chunk=1024):
        from transformers import DynamicCache
        ids = prefix["input_ids"][:, :P]
        emb = lm.get_input_embeddings()(ids)
        pv = prefix["pixel_values"]
        cfg = model.config
        feats = torch.cat([lm.get_image_features(pixel_values=pv[i:i + tile_chunk],
                                                 vision_feature_layer=cfg.vision_feature_layer,
                                                 vision_feature_select_strategy=cfg.vision_feature_select_strategy)
                           for i in range(0, pv.shape[0], tile_chunk)], 0).to(emb.device, emb.dtype)
        emb = emb.masked_scatter(lm.get_placeholder_mask(ids, inputs_embeds=emb, image_features=feats), feats)
        cache = DynamicCache()
        for s in range(0, P, tok_chunk):
            e = min(P, s + tok_chunk)
            pos = torch.arange(s, e, device=emb.device)
            lm.language_model(inputs_embeds=emb[:, s:e], past_key_values=cache, use_cache=True,
                              position_ids=pos.view(1, -1), cache_position=pos)
        return cache

    def tails_scores(batch0, P, cats):
        """A and Q for the categories `cats` on one prepared view (prefix of length P)."""
        A = np.full(len(cats), np.nan, np.float32)
        H = []
        prefix = {key: (v[:, :P] if key in ("input_ids", "attention_mask") else v) for key, v in batch0.items()}
        with torch.inference_mode():
            if chunk_prefix:
                cache = chunked_prefix(prefix, P)
            else:
                cache = model(**prefix, use_cache=True, logits_to_keep=1).past_key_values
            rope_delta = getattr(lm, "rope_deltas", None)
            for start in range(0, len(cats), batch_size):
                sub = cats[start:start + batch_size]
                T, B = max(len(tails[c]) for c in sub), len(sub)
                ids = torch.full((B, T), pad_id, dtype=torch.long, device=backend.device)
                mask = torch.zeros((B, P + T), dtype=torch.long, device=backend.device)
                mask[:, :P] = 1
                last = torch.zeros(B, dtype=torch.long, device=backend.device)
                for b, c in enumerate(sub):
                    ids[b, :len(tails[c])] = torch.tensor(tails[c], device=backend.device)
                    mask[b, P:P + len(tails[c])] = 1
                    last[b] = len(tails[c]) - 1
                cache_b = copy.deepcopy(cache)
                cache_b.batch_repeat_interleave(B)
                positions = torch.arange(P, P + T, device=backend.device)
                if rope_delta is not None:
                    pos = (positions + rope_delta.to(backend.device).view(-1)[0]).view(1, 1, T).expand(3, B, T)
                else:
                    pos = positions.view(1, T).expand(B, T)
                output = model(input_ids=ids, attention_mask=mask, past_key_values=cache_b, cache_position=positions,
                               position_ids=pos, use_cache=True)
                rows_b = torch.arange(B, device=backend.device)
                logits = output.logits[rows_b, last].float()
                A[start:start + B] = (torch.logsumexp(logits[:, yes_ids], 1) - torch.logsumexp(logits[:, no_ids], 1)).cpu().numpy()
                H.append(captured["h"][rows_b, last].float().cpu().numpy().astype(np.float16))
                del cache_b, output
        Q = probe.decision(np.concatenate(H).astype(np.float32))
        return A, Q

    check = {"stitched_prompts_equal_processor": None, "first_image_full_forward": []}
    shards = [images[i:i + SHARD] for i in range(0, len(images), SHARD)]
    for s, chunk in enumerate(shards):
        path = out / f"shard_{s:03d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        A_all = np.full((len(chunk), len(names)), np.nan, np.float32)
        Q_all = np.full((len(chunk), len(names)), np.nan, np.float32)
        for k, row in enumerate(chunk):
            with Image.open(ROOT / "data/fcct" / row["image"]) as source:
                image = source.convert("RGB")
            cats = list(range(len(names))) if route is None else sorted(route.get(int(row["image_id"]), []))
            if not cats:
                continue
            per_view = []
            for view, kwargs in views(args.model, args.view, image):
                batch0 = prepare_view(backend, args.model, view, texts[cats[0]], kwargs)
                ids0 = batch0["input_ids"][0].tolist()
                tail0 = tails[cats[0]]
                if ids0[-len(tail0):] != tail0:
                    raise ValueError("processor tokens do not end with the text tokenizer's tail")
                P = len(ids0) - len(tail0)
                if check["stitched_prompts_equal_processor"] is None:
                    for c in range(len(names)):
                        full = prepare_view(backend, args.model, view, texts[c], kwargs)["input_ids"][0].tolist()
                        if full != ids0[:P] + tails[c]:
                            raise ValueError(f"stitched prompt differs from the processor's for {names[c]}")
                    check["stitched_prompts_equal_processor"] = True
                A, Q = tails_scores(batch0, P, cats)
                if s == 0 and k == 0 and len(check["first_image_full_forward"]) < 6:
                    for j in range(min(2, len(cats))):
                        hidden, margin = capture_last_token(backend, prepare_view(backend, args.model, view, texts[cats[j]], kwargs))
                        q_full = float(probe.decision(hidden[layer:layer + 1].astype(np.float32))[0])
                        check["first_image_full_forward"].append({"category": names[cats[j]], "dA": float(A[j] - margin),
                                                                  "dQ": float(Q[j] - q_full)})
                per_view.append((A, Q))
            A_all[k, cats] = np.max([a for a, _ in per_view], 0)
            Q_all[k, cats] = np.max([q for _, q in per_view], 0)
        np.savez(path, image_id=np.array([r["image_id"] for r in chunk]), A=A_all, Q=Q_all, names=np.array(names))
        print(f"[{args.model}/{args.images}/{args.view}] shard {s + 1}/{len(shards)} ({time.time() - t0:.0f}s)", flush=True)
        if s == 0:
            write_json(out / "check.json", check)
            print(json.dumps(check), flush=True)
    handle.remove()
    print("OM_COR_INVENTORY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
