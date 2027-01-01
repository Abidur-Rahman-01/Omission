"""Object inventory from the hidden state: the read-out probe Q and the answer margin for all 80 COCO categories.

    .venv/Scripts/python.exe -u scripts/om_inventory.py --model qwen --images pope
    .venv/Scripts/python.exe -u scripts/om_inventory.py --model qwen --images fresh

For every image, one prefix pass encodes the image and the prompt head that all 80 questions share
("... Is there"), and the 80 question tails ("a dog in the image? Please answer this question with one word."
plus the assistant turn) run in batches on copies of the prefix KV cache. Each tail yields the residual stream at
Q's layer for its last token, scored by Q, and the yes/no answer margin, exactly as readback_extract.py computes
them in a full forward pass.

Q is refitted exactly as in om_fresh_eval.py (probe_train features, dev-selected layer and l2) and must reproduce
the saved test scores. Every image is validated against the full-forward features that readback_extract.py stored
for the questions its split already asks (POPE: test; fresh: fresh), which use the same template.

Writes outputs/omission/<model>/inventory/<images>/shard_*.npz (image_id, Q, margin, hidden at Q's layer) and
validation.json.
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
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

SPLITS = {"pope": ("data/fcct/pope.jsonl", "test"), "fresh": ("data/fcct/fresh.jsonl", "fresh")}
BATCH = {"llava": 4, "qwen": 16, "qwen7b": 16, "internvl": 8}
REPRODUCE_TOL = 1e-3
SHARD = 50


def question(name: str) -> str:
    return f"Is there {'an' if name[0] in 'aeiou' else 'a'} {name} in the image?"


def refit_q(model: str):
    """Q exactly as om_fresh_eval.py fits it; returns (probe, layer)."""
    from fcct.io import read_jsonl
    from fcct.rb_features import ShardStore
    from fcct.rb_methods import Logistic
    root = ROOT / "outputs/readback" / model
    selection = json.loads((root / "results.json").read_text(encoding="utf-8"))
    layer = int(selection["selection"]["probe_best_layer"])
    l2 = float(selection["layers"]["probe_l2"][layer])
    rows = {s: read_jsonl(ROOT / f) for s, f in (("probe_train", "data/fcct/probe_train.jsonl"), ("test", "data/fcct/pope.jsonl"))}

    def store(split):
        meta = json.loads((root / "features" / split / "meta.json").read_text(encoding="utf-8"))
        return ShardStore(root / "features" / split, rows[split], model=meta["model"], shard=meta["shard"])
    y = np.array([r["label"] == "yes" for r in rows["probe_train"]])
    probe = Logistic().fit(np.asarray(store("probe_train").load_layer(layer), dtype=np.float32), y, l2)
    saved = np.load(root / "test_scores.npz")
    test_q = probe.decision(np.asarray(store("test").load_layer(layer), dtype=np.float32))
    worst = float(np.abs(test_q - saved["probe_best"]).max())
    if worst > REPRODUCE_TOL:
        raise ValueError(f"{model}: refitted Q differs from the saved test scores by {worst}")
    return probe, layer


def prompt_string(backend, model: str, text: str) -> str:
    if model == "llava":
        from fcct.llava import prompt_for
        return prompt_for(text)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return backend.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def common_prefix(seqs) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        if any(s[i] != seqs[0][i] for s in seqs[1:]):
            return i
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(BATCH))
    parser.add_argument("--images", required=True, choices=list(SPLITS))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--limit", type=int, help="first N images (smoke test; writes to inventory_smoke)")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.rb_features import ShardStore, _tensor
    from fcct.vlm import load_backend

    deterministic(17)
    data_file, feature_split = SPLITS[args.images]
    rows = read_jsonl(ROOT / data_file)
    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in sorted(instances["categories"], key=lambda c: c["id"])]
    questions = [question(n) for n in names]
    asked = {r["question"] for r in rows}
    # POPE spells "imange" in its "an" questions; those are not used for validation.
    print(f"validation questions: {len(asked & set(questions))} of {len(asked)} distinct split questions match the template",
          flush=True)
    images, seen = [], set()
    for r in rows:
        if r["image_id"] not in seen:
            seen.add(r["image_id"])
            images.append(r)
    if args.limit:
        images = images[:args.limit]
    out = ROOT / "outputs/omission" / args.model / ("inventory_smoke" if args.limit else "inventory") / args.images
    out.mkdir(parents=True, exist_ok=True)

    probe, layer = refit_q(args.model)
    meta = json.loads((ROOT / "outputs/readback" / args.model / "features" / feature_split / "meta.json").read_text(encoding="utf-8"))
    store = ShardStore(ROOT / "outputs/readback" / args.model / "features" / feature_split, rows,
                       model=meta["model"], shard=meta["shard"])
    stored_q = probe.decision(np.asarray(store.load_layer(layer), dtype=np.float32))
    stored_m = store.load_margins()
    reference = {}  # (image_id, question) -> (Q, margin) from the full forward pass
    for r, q, m in zip(rows, stored_q, stored_m):
        reference[(r["image_id"], r["question"])] = (float(q), float(m))
    suffix = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))["prompt_suffix"]

    backend = load_backend(args.model, ROOT)
    model = backend.model
    tokenizer = backend.processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    batch_size = args.batch or BATCH[args.model]
    texts = [q + suffix for q in questions]
    raw = [tokenizer(prompt_string(backend, args.model, t), add_special_tokens=False)["input_ids"] for t in texts]
    lcp = common_prefix(raw)
    tails = [r[lcp:] for r in raw]
    yes_ids = torch.tensor(backend.yes_ids, device=backend.device)
    no_ids = torch.tensor(backend.no_ids, device=backend.device)
    lm = getattr(model, "model", model)
    print(f"[{args.model}/{args.images}] {len(images)} images, Q layer {layer}, shared head ends {lcp} tokens into "
          f"the text prompt, tails {min(map(len, tails))}-{max(map(len, tails))} tokens, batch {batch_size}", flush=True)

    captured = {}
    if layer == 0:
        def pre_hook(module, a, kw):
            captured["h"] = (a[0] if a else kw["hidden_states"]).detach()
        handle = backend.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    else:
        def hook(module, a, output):
            captured["h"] = _tensor(output).detach()
        handle = backend.layers[layer - 1].register_forward_hook(hook)

    diffs_q, diffs_m, checked_full = [], [], False
    shards = [images[i:i + SHARD] for i in range(0, len(images), SHARD)]
    for s, chunk in enumerate(shards):
        path = out / f"shard_{s:03d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        Q = np.zeros((len(chunk), len(names)), np.float32)
        M = np.zeros((len(chunk), len(names)), np.float32)
        cfg = model.config
        D = getattr(getattr(cfg, "text_config", cfg), "hidden_size")
        H = np.zeros((len(chunk), len(names), D), np.float16)
        for k, row in enumerate(chunk):
            with Image.open(ROOT / "data/fcct" / row["image"]) as source:
                image = source.convert("RGB")
            batch0 = backend.prepare(image, texts[0])
            ids0 = batch0["input_ids"][0].tolist()
            if ids0[-len(tails[0]):] != tails[0]:
                raise ValueError("the processor's tokens do not end with the text tokenizer's tail")
            P = len(ids0) - len(tails[0])
            if not checked_full:  # once: the stitched prompts equal the processor's own for every category
                for c in range(len(names)):
                    full = backend.prepare(image, texts[c])["input_ids"][0].tolist()
                    if full != ids0[:P] + tails[c]:
                        raise ValueError(f"stitched prompt differs from the processor's for {names[c]}")
                checked_full = True
            prefix = {key: (v[:, :P] if key in ("input_ids", "attention_mask") else v) for key, v in batch0.items()}
            with torch.inference_mode():
                prefix_out = model(**prefix, use_cache=True, logits_to_keep=1)
                cache = prefix_out.past_key_values
                rope_delta = getattr(lm, "rope_deltas", None)
                for start in range(0, len(names), batch_size):
                    cats = list(range(start, min(start + batch_size, len(names))))
                    T = max(len(tails[c]) for c in cats)
                    B = len(cats)
                    ids = torch.full((B, T), pad_id, dtype=torch.long, device=backend.device)
                    mask = torch.zeros((B, P + T), dtype=torch.long, device=backend.device)
                    mask[:, :P] = 1
                    last = torch.zeros(B, dtype=torch.long, device=backend.device)
                    for b, c in enumerate(cats):
                        ids[b, :len(tails[c])] = torch.tensor(tails[c], device=backend.device)
                        mask[b, P:P + len(tails[c])] = 1
                        last[b] = len(tails[c]) - 1
                    cache_b = copy.deepcopy(cache)
                    cache_b.batch_repeat_interleave(B)
                    positions = torch.arange(P, P + T, device=backend.device)
                    kwargs = {}
                    if rope_delta is not None:  # Qwen2.5-VL: text positions continue after the image's 3-D positions
                        pos = (positions + rope_delta.to(backend.device).view(-1)[0]).view(1, 1, T).expand(3, B, T)
                        kwargs["position_ids"] = pos
                    else:
                        kwargs["position_ids"] = positions.view(1, T).expand(B, T)
                    output = model(input_ids=ids, attention_mask=mask, past_key_values=cache_b,
                                   cache_position=positions, use_cache=True, **kwargs)
                    rows_b = torch.arange(B, device=backend.device)
                    logits = output.logits[rows_b, last].float()
                    hidden = captured["h"][rows_b, last].float().cpu().numpy().astype(np.float16)
                    margin = (torch.logsumexp(logits[:, yes_ids], 1) - torch.logsumexp(logits[:, no_ids], 1)).cpu().numpy()
                    H[k, cats] = hidden
                    M[k, cats] = margin
                    del cache_b, output
            Q[k] = probe.decision(H[k].astype(np.float32))
            for c, q in enumerate(questions):
                ref = reference.get((row["image_id"], q))
                if ref is not None:
                    diffs_q.append(Q[k, c] - ref[0])
                    diffs_m.append(M[k, c] - ref[1])
            if s == 0 and k == 0:
                worst = max(np.abs(diffs_q).max(), np.abs(diffs_m).max())
                print(f"[{args.model}/{args.images}] first image: max |dQ|, |dmargin| vs full forward = "
                      f"{np.abs(diffs_q).max():.4f}, {np.abs(diffs_m).max():.4f}", flush=True)
                if worst > 1.0:
                    raise ValueError("cached tails disagree with the full forward pass")
        np.savez(path, image_id=np.array([r["image_id"] for r in chunk]), Q=Q, margin=M, hidden=H)
        dq = np.abs(np.asarray(diffs_q))
        print(f"[{args.model}/{args.images}] shard {s + 1}/{len(shards)} ({time.time() - t0:.0f}s); |dQ| median "
              f"{np.median(dq):.4f} p99 {np.quantile(dq, 0.99):.4f}", flush=True)
    handle.remove()
    if diffs_q:
        dq, dm = np.abs(np.asarray(diffs_q)), np.abs(np.asarray(diffs_m))
        report = {"layer": layer, "n_checked": int(len(dq)), "Q_abs_diff": {"median": float(np.median(dq)),
                  "p99": float(np.quantile(dq, 0.99)), "max": float(dq.max())},
                  "margin_abs_diff": {"median": float(np.median(dm)), "p99": float(np.quantile(dm, 0.99)),
                                      "max": float(dm.max())}}
        prior = out / "validation.json"
        if prior.exists():
            report = {"this_run": report, "previous": json.loads(prior.read_text(encoding="utf-8"))}
        write_json(prior, report)
        print(json.dumps(report), flush=True)
    print("OM_INVENTORY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
