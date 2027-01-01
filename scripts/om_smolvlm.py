"""R2b: the coverage law in a fifth model (spec docs/superpowers/specs/2026-12-28-review-response.md).

    .venv/Scripts/python.exe -u scripts/om_smolvlm.py --stage geometry   # CPU; checks the real processor
    .venv/Scripts/python.exe -u scripts/om_smolvlm.py --stage margins    # GPU; POPE test, unique RePOPE questions
    .venv/Scripts/python.exe -u scripts/om_smolvlm.py --stage law        # CPU; R2 fit and five-model universality

SmolVLM-Instruct (Idefics3 architecture) under its Hugging Face default processor: the image's longest edge is
resized to size["longest_edge"], both sides are rounded up to multiples of the 384-px tile, the canvas is split into
rows x cols tiles and a 384x384 global view is appended. Each 384-px frame gives 27x27 SigLIP patches of 14 px
(the last 6 px are not covered), pixel-shuffled 3x3 into 9x9 = 81 LLM tokens; a token's cell is 42 px.
Outputs under outputs/omission/smolvlm/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from PIL import Image

REPO = "HuggingFaceTB/SmolVLM-Instruct"
OUT = ROOT / "outputs/omission/smolvlm"


def revision():
    refs = ROOT / ".venv/hf_home/hub/models--HuggingFaceTB--SmolVLM-Instruct/refs/main"
    snaps = sorted((ROOT / ".venv/hf_home/hub/models--HuggingFaceTB--SmolVLM-Instruct/snapshots").iterdir())
    return refs.read_text().strip() if refs.exists() else snaps[-1].name


def load_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(REPO, revision=revision(), local_files_only=True)


def canvas_size(size, ip):
    """(width, height) after the longest-edge resize and the round-up to tile multiples (Idefics3 processor)."""
    from transformers.models.idefics3.image_processing_idefics3 import (MAX_IMAGE_SIZE,
                                                                         _resize_output_size_rescale_to_max_len,
                                                                         _resize_output_size_scale_below_upper_bound)
    width, height = size
    h, w = _resize_output_size_rescale_to_max_len(height, width, max_len=ip.size["longest_edge"])
    h, w = _resize_output_size_scale_below_upper_bound(h, w, max_len=MAX_IMAGE_SIZE)
    tile = ip.max_image_size["longest_edge"]
    aspect = w / h
    if w >= h:
        W = math.ceil(w / tile) * tile
        H = math.ceil(int(W / aspect) / tile) * tile
    else:
        H = math.ceil(h / tile) * tile
        W = math.ceil(int(H * aspect) / tile) * tile
    return (w, h), (W, H)


def frames_of(mask: Image.Image, ip):
    """The mask pushed through the processor's resizes: list of 384x384 'L' frames (tiles then global)."""
    (w, h), (W, H) = canvas_size(mask.size, ip)
    tile = ip.max_image_size["longest_edge"]
    nearest = Image.Resampling.NEAREST
    first = mask.resize((w, h), nearest)
    canvas = first.resize((W, H), nearest)
    rows, cols = H // tile, W // tile
    frames = []
    if rows * cols > 1 or W > tile or H > tile:
        for r in range(rows):
            for c in range(cols):
                frames.append(canvas.crop((c * tile, r * tile, (c + 1) * tile, (r + 1) * tile)))
        frames.append(canvas.resize((tile, tile), nearest))
    else:
        frames.append(canvas.resize((tile, tile), nearest))
    return frames, rows, cols


def frame_tokens(frame: Image.Image, patch: int, shuffle: int) -> np.ndarray:
    a = np.asarray(frame) > 0
    n = frame.size[0] // patch
    cell = patch * shuffle
    k = n // shuffle
    a = a[:k * cell, :k * cell]
    return a.reshape(k, cell, k, cell).max(axis=(1, 3))


def stage_geometry(args):
    from fcct.io import read_jsonl, write_json
    from fcct.om_views import box_mask
    from fcct.rb_data import question_object
    from om_geometry import coco_boxes
    proc = load_processor()
    ip = proc.image_processor
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(REPO, revision=revision(), local_files_only=True)
    patch, shuffle, vsize = cfg.vision_config.patch_size, cfg.scale_factor, cfg.vision_config.image_size
    if vsize != ip.max_image_size["longest_edge"]:
        raise ValueError(f"vision image size {vsize} != tile {ip.max_image_size}")
    per_frame = (vsize // patch // shuffle) ** 2
    data = ROOT / "data/fcct"
    instances = json.loads((data / "sources/instances_val2014.json").read_text(encoding="utf-8"))
    ids, boxes = coco_boxes(instances)
    test = read_jsonl(data / "pope.jsonl")
    # Check the geometry against the real processor on every test image: frame count and token count.
    checked = 0
    for image_path in sorted({r["image"] for r in test}):
        with Image.open(data / image_path) as im:
            image = im.convert("RGB")
        frames, rows, cols = frames_of(Image.new("L", image.size, 0), ip)
        got = ip(images=[[image]], return_tensors="np", return_row_col_info=True)
        n_real = int(got["pixel_values"].shape[1])
        r_real, c_real = int(np.asarray(got["rows"]).ravel()[0]), int(np.asarray(got["cols"]).ravel()[0])
        if (n_real, r_real, c_real) != (len(frames), rows, cols):
            raise ValueError(f"{image_path}: geometry {len(frames)} frames {rows}x{cols}, processor {n_real} {r_real}x{c_real}")
        checked += 1
    objects = {}
    sizes = {}
    for r in test:
        key = (r["image_id"], ids[question_object(r)])
        if key not in boxes:
            continue
        if r["image"] not in sizes:
            with Image.open(data / r["image"]) as im:
                sizes[r["image"]] = im.size
        mask = box_mask(sizes[r["image"]], boxes[key])
        frames, rows, cols = frames_of(mask, ip)
        grids = [frame_tokens(f, patch, shuffle) for f in frames]
        objects[r["sample_id"]] = {"tokens": int(sum(g.sum() for g in grids)), "total_tokens": per_frame * len(frames),
                                   "visible": 1.0, "rows": rows, "cols": cols}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "geometry_base.json", {"repo": REPO, "revision": revision(), "patch": patch, "shuffle": shuffle,
                                            "tokens_per_frame": per_frame, "checked_images": checked, "objects": objects})
    print(f"geometry: {len(objects)} objects, processor check passed on {checked} images, {per_frame} tokens/frame", flush=True)


def stage_margins(args):
    import torch
    from transformers import AutoModelForImageTextToText
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl
    from fcct.om_analysis import unique_first
    from fcct.rb_data import question_object
    from fcct.vlm import answer_id_lists
    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    data = ROOT / "data/fcct"
    test = read_jsonl(data / "pope.jsonl")
    repope = json.loads((data / "repope_labels.json").read_text(encoding="utf-8"))
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    keep = unique_first(keys) & np.array([r["sample_id"] in repope for r in test])
    rows = [r for r, k in zip(test, keep) if k]
    test_by_id = {r["sample_id"]: r for r in test}
    proc = load_processor()
    model = AutoModelForImageTextToText.from_pretrained(REPO, revision=revision(), local_files_only=True,
                                                        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    yes_ids, no_ids = answer_id_lists(proc.tokenizer)
    image_token = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
    geom = json.loads((OUT / "geometry_base.json").read_text(encoding="utf-8"))["objects"]
    expected = {test_by_id[i]["image"]: g["total_tokens"] for i, g in geom.items()}
    seen = set()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "margins_test.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["sample_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    with open(path, "a", encoding="utf-8") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            if r["sample_id"] in done:
                continue
            with Image.open(data / r["image"]) as im:
                image = im.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"] + suffix}]}]
            prompt = proc.apply_chat_template(messages, add_generation_prompt=True)
            batch = proc(text=[prompt], images=[[image]], return_tensors="pt").to("cuda")
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            if r["image"] not in seen:
                n_img = int((batch["input_ids"][0] == image_token).sum())
                expect = expected.get(r["image"])
                if expect is not None and n_img != expect:
                    raise ValueError(f"{r['image']}: {n_img} image tokens in the prompt, geometry says {expect}")
                seen.add(r["image"])
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            m = float(torch.logsumexp(logits[yes_ids], 0) - torch.logsumexp(logits[no_ids], 0))
            f.write(json.dumps({"sample_id": r["sample_id"], "margin": m}) + "\n")
            if i % 250 == 0:
                f.flush()
                print(f"margins {i}/{len(rows)}", flush=True)
    print(f"margins: {len(rows)} questions; yes ids {yes_ids}, no ids {no_ids}", flush=True)


def stage_law(args):
    from fcct.io import read_jsonl, write_json
    from fcct.om_analysis import coverage_x, law_fit, universality
    from fcct.rb_metrics import auroc
    data = ROOT / "data/fcct"
    test = {r["sample_id"]: r for r in read_jsonl(data / "pope.jsonl")}
    repope = json.loads((data / "repope_labels.json").read_text(encoding="utf-8"))
    geom = json.loads((OUT / "geometry_base.json").read_text(encoding="utf-8"))["objects"]
    rows = [json.loads(l) for l in (OUT / "margins_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    margin = {r["sample_id"]: r["margin"] for r in rows}
    y = np.array([repope[i] == "yes" for i in margin])
    m = np.array(list(margin.values()))
    fpr = 100 * float((m[~y] > 0).mean())
    pos = [i for i in margin if repope[i] == "yes" and i in geom]
    reference = np.load(ROOT / "outputs/omission/qwen/law_data.npz")
    tokens = np.array([geom[i]["tokens"] for i in pos])
    miss = np.array([margin[i] <= 0 for i in pos])
    groups = np.array([str(test[i]["image_id"]) for i in pos])
    fit = law_fit(coverage_x(tokens), miss, groups, 2000)
    areas = json.loads((data / "object_areas.json").read_text(encoding="utf-8"))
    area = np.array([areas.get(i, np.nan) for i in pos])
    np.savez(OUT / "law_data.npz", x=coverage_x(tokens), miss=miss, tokens=tokens, groups=groups, area=area)
    laws = {mname: np.load(ROOT / "outputs/omission" / mname / "law_data.npz") for mname in ("llava", "qwen", "qwen7b", "internvl")}
    laws["smolvlm"] = np.load(OUT / "law_data.npz")
    uni5 = universality({k: (d["x"], d["miss"]) for k, d in laws.items()})
    uni4 = universality({k: (d["x"], d["miss"]) for k, d in laws.items() if k != "smolvlm"})
    uni5["area_lrt_vs_shared"] = universality({k: (np.log2(d["area"]), d["miss"]) for k, d in laws.items()})["lrt_vs_shared"]
    uni5["per_model_slopes"] = {k: law_fit(d["x"], d["miss"], d["groups"], 200)["slope"] for k, d in laws.items()}
    bins = []
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 10 ** 9)):
        b = (tokens >= lo) & (tokens < hi)
        if b.sum() >= 10:
            bins.append({"lo": lo, "hi": hi, "n": int(b.sum()), "miss_rate": 100 * float(miss[b].mean())})
    result = {"spec": "docs/superpowers/specs/2026-12-28-review-response.md", "repo": REPO, "revision": revision(),
              "n_questions": len(m), "auroc": 100 * auroc(m, y), "fpr": fpr, "n_positives_with_boxes": len(pos),
              "miss_rate": 100 * float(miss.mean()), "median_tokens": float(np.median(tokens)), "law": fit, "bins": bins,
              "R2b": bool(fit["holds"]), "universality_5": uni5, "universality_4_recomputed": uni4,
              "common_slope_holds": bool(uni5["lrt_slope_only"]["p"] > 0.05),
              "same_positive_set_as_qwen": bool(len(pos) == len(reference["x"]))}
    write_json(OUT / "r2b.json", result)
    print(json.dumps({k: result[k] for k in ("auroc", "fpr", "miss_rate", "median_tokens", "R2b", "common_slope_holds")}), flush=True)
    print("slope", fit["slope"], fit["slope_lo"], fit["slope_hi"], "| uni5 slope-only", uni5["lrt_slope_only"],
          "| uni5 shared", uni5["lrt_vs_shared"], "| common slope", uni5["common_slope"], "| uni4", uni4["lrt_slope_only"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["geometry", "margins", "law"])
    a = p.parse_args()
    {"geometry": stage_geometry, "margins": stage_margins, "law": stage_law}[a.stage](a)
