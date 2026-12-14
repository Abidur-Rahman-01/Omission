"""Fluent realisation of COR-2 edits (Amendment 2): the model rewrites its certified caption, a verifier keeps the
certificate.

    .venv/Scripts/python.exe -u scripts/om_cor_rewrite.py --model qwen --domain coco --test fresh3
    .venv/Scripts/python.exe -u scripts/om_cor_rewrite.py --model qwen --domain amber

Reads the equal-point certified captions of outputs/omission/cor2_<tag>_decisions.json and asks the same model, with
the image, to rewrite each as fluent prose mentioning exactly its objects (greedy, 320 new tokens). Writes
outputs/omission/<m>/base/cor2_rewrite_<tag>.jsonl. verify() (used by om_cor2.py --rewrites) keeps a rewrite
sentence only if it mentions no category outside the certified caption and no category more often than the
certified caption does, then appends the template sentence for every certified category still missing: per
category the verified text mentions it at most as often as the certified text and at least once if the certified
text does, so its hallucination count is at most the certified one and its object recall equal or higher.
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

MAX_NEW_TOKENS = 320
PROMPT = ("Here is a description of this image:\n\n{text}\n\nRewrite the description as fluent prose. Mention every "
          "object it mentions, and do not mention any object it does not mention.")


def _units(domain, text: str) -> dict:
    from collections import Counter
    if domain.name == "coco":
        import om_cor2
        return dict(om_cor2.mention_counts(domain, text))
    am = domain.am
    return dict(Counter(n for n in am._nouns(text) if n in am._hallucination_set))


def verify(domain, rewrite: str, certified: str, eligible) -> tuple[str, dict]:
    import om_cor2
    from om_cor import SENTENCE, template
    # Units are what the scorer counts: COCO -> category of each CHAIR node word; AMBER -> each vocabulary
    # noun occurrence (AMBER flags every noun occurrence on its own, and one noun can belong to several
    # AMBER categories through relation.json, so category counts do not bound AMBER's hallucination count).
    # Every unit is checked, routed or not (the spec: "no category exceeds its certified mention count").
    # Deviation 2 (logged in the spec): v1 of this function counted eligible categories only.
    units = lambda t: _units(domain, t)
    cert = units(certified)
    used = {}
    kept, dropped = [], 0
    for sentence in (t.strip() for t in SENTENCE.split(rewrite) if t.strip()):
        counts = units(sentence)
        if all(u in cert and used.get(u, 0) + k <= cert[u] for u, k in counts.items()):
            kept.append(sentence)
            for u, k in counts.items():
                used[u] = used.get(u, 0) + k
        else:
            dropped += 1
    missing = [u for u in cert if used.get(u, 0) == 0]
    name = (lambda u: domain.names[u]) if domain.name == "coco" else (lambda u: u)
    text = " ".join(kept + [template(name(u)) for u in missing])
    return text, {"dropped_sentences": dropped, "templates": len(missing), "kept_sentences": len(kept)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--domain", required=True, choices=["coco", "amber"])
    parser.add_argument("--test", default="fresh2")
    parser.add_argument("--batch", type=int, default=None, help="default 8; 4 for InternVL (batch 8 overflows 16 GB and spills to host memory; batch 4: ~8 s per caption vs ~22 s at batch 1)")
    args = parser.parse_args()
    if args.batch is None:
        args.batch = 4 if args.model == "internvl" else 8
    import torch
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl
    from fcct.llava import prompt_for
    from fcct.vlm import load_backend

    deterministic(17)
    tag = args.domain + ("_" + args.test if args.domain == "coco" and args.test != "fresh2" else "")
    decisions = json.loads((ROOT / "outputs/omission" / f"cor2_{tag}_decisions.json").read_text(encoding="utf-8"))[args.model]
    images = "amber" if args.domain == "amber" else args.test
    rows = {r["image_id"]: r for r in read_jsonl(ROOT / "data/fcct" / f"{images}.jsonl")}
    path = ROOT / "outputs/omission" / args.model / "base" / f"cor2_rewrite_{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["image_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [int(i) for i in decisions if int(i) not in done]
    print(f"[{args.model}/{tag}] rewrites: {len(todo)}/{len(decisions)} to do", flush=True)
    backend = load_backend(args.model, ROOT)
    processor = backend.processor
    processor.tokenizer.padding_side = "left"
    for start in range(0, len(todo), args.batch):
        t0 = time.time()
        chunk = todo[start:start + args.batch]
        views, texts = [], []
        for i in chunk:
            with Image.open(ROOT / "data/fcct" / rows[i]["image"]) as source:
                views.append(source.convert("RGB"))
            prompt = PROMPT.format(text=decisions[str(i)]["edited"])
            if args.model == "llava":
                texts.append(prompt_for(prompt))
            else:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                texts.append(processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
        if args.model == "llava":
            batch = processor(images=views, text=texts, padding=True, return_tensors="pt")
        else:
            batch = processor(text=texts, images=views, padding=True, return_tensors="pt")
        batch = {k: v.to(backend.device) for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(backend.dtype)
        with torch.inference_mode():
            output = backend.model.generate(**batch, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                            repetition_penalty=1.0, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                                            pad_token_id=processor.tokenizer.pad_token_id)
        length = batch["input_ids"].shape[1]
        with open(path, "a", encoding="utf-8") as handle:
            for i, ids in zip(chunk, output[:, length:]):
                handle.write(json.dumps({"image_id": i, "rewrite": processor.tokenizer.decode(ids, skip_special_tokens=True).strip()}) + "\n")
        print(f"[{args.model}/{tag}] {start + len(chunk)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("OM_COR_REWRITE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
