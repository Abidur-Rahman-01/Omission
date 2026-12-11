"""Woodpecker baseline (Yin et al., 2024), object-level local re-implementation (spec Amendment 4).

Stages, each cached to disk and resumable:
  extract  LLM key-concept extraction from the caption (Woodpecker's extraction instruction and examples)
  detect   GroundingDINO Swin-T per concept (box 0.35, text 0.25), NMS at IoU 0.5 -> counts and boxes
  correct  LLM correction from the count claims (Woodpecker's correction instruction, no boxed-output rule)

The LLM is Qwen2.5-VL-7B-Instruct (int8, text-only), one fixed corrector for every captioner.
A job is captioner:domain[:coco test images], e.g. qwen:coco:fresh3, llava:coco:fresh2, internvl:amber.
Output: outputs/omission/<captioner>/base/woodpecker_<tag>.jsonl (image_id, concepts, claims, corrected).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DETECTOR = "IDEA-Research/grounding-dino-tiny"
BOX_THRESHOLD, TEXT_THRESHOLD, NMS_IOU = 0.35, 0.25, 0.5
MAX_CONCEPTS = 12
SUFFIX = ""  # "_smoke" for smoke tests, kept apart from the real cache

EXTRACT = """Given a passage, extract the existent entities within the passage for me.
Extract the common objects and summarize them as general categories without repetition, merge essentially similar objects.
Avoid extracting abstract or non-specific entities. Only extract concrete, certainly existent objects that fall in general categories and are described in a certain tone in the passage.
Extract entity in the singular form. Output all the extracted types of items in one line and separate each object type with a period. If there is nothing to output, then output a single "None".

Examples:
Passage: The image depicts a man laying on the ground next to a motorcycle, which appears to have been involved in a crash.
Output: man.motorcycle

Passage: There are a few people around, including one person standing close to the motorcyclist and another person further away.
Output: person.motorcyclist

Passage: No, there is no car in the image.
Output: car

Passage: The image depicts a group of animals, with a black dog, a white kitten, and a gray cat, sitting on a bed.
Output: dog.cat.bed

Passage: {text}
Output:"""

CORRECT = """Given a passage and some supplementary information, you are required to correct and output the refined passage in a fluent and natural style, following these rules:
1. The supplementary information is "Count" information that specifies how many instances of a certain kind of entity exist, and their associated bounding boxes (normalised [x1, y1, x2, y2]); "There is no X." means that no X exists in the image.
2. Try to retain the original sentences with minimal changes.
3. The number of entity instances should match the number in "Count" information. Also correct the number counts if the number stated in the original passage does not match the counting information. Remove or rewrite descriptions of entities that do not exist.
4. If the original sentence is already correct, then just keep it. If you need to rewrite the original sentence, when rewriting, try to modify the original sentence as little as possible based on the provided information.
5. Output only the refined passage.

Supplementary information:
{claims}

Passage:
{text}

Refined passage:"""


def tag_of(domain: str, test: str) -> str:
    return "amber" if domain == "amber" else ("coco" if test == "fresh2" else f"coco_{test}")  # om_cor2's tags


def parse_job(job: str):
    parts = job.split(":")
    model, domain = parts[0], parts[1]
    test = parts[2] if len(parts) > 2 else "fresh2"
    return model, domain, test


def captions_and_ids(model, domain, test):
    from om_cor_route import load_captions
    if domain == "amber":
        caps = load_captions(model, "amber")
        split = json.loads((ROOT / "data/fcct/amber_split.json").read_text(encoding="utf-8"))
        ids = [i for i in split["test"] if i in caps]
    else:
        caps = load_captions(model, test)
        ids = sorted(caps)
    return ids, caps


def image_path(domain, test):
    from fcct.io import read_jsonl
    images = "amber" if domain == "amber" else test
    return {r["image_id"]: ROOT / "data/fcct" / r["image"] for r in read_jsonl(ROOT / "data/fcct" / f"{images}.jsonl")}


def stage_file(model, domain, test, stage):
    suffix = "" if stage == "correct" else f"_{stage}"
    return ROOT / "outputs/omission" / model / "base" / f"woodpecker{SUFFIX}_{tag_of(domain, test)}{suffix}.jsonl"


def read_stage(path):
    if not path.exists():
        return {}
    return {json.loads(l)["image_id"]: json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def parse_concepts(text: str) -> list[str]:
    line = text.strip().splitlines()[0] if text.strip() else ""
    out = []
    for c in re.split(r"[.;,]", line):
        c = c.strip().strip('"').lower()
        if c and c != "none" and c not in out and len(c) < 40:
            out.append(c)
    return out[:MAX_CONCEPTS]


def claims_text(found: dict) -> str:
    lines = []
    for concept, boxes in found.items():
        if not boxes:
            lines.append(f"There is no {concept}.")
        else:
            verb = "is" if len(boxes) == 1 else "are"
            box = "; ".join("[" + ", ".join(f"{v:.2f}" for v in b) + "]" for b in boxes)
            lines.append(f"There {verb} {len(boxes)} {concept}. ({concept}: {box})")
    return "Count:\n" + ("\n".join(lines) if lines else "None")


BOX_TEXT = re.compile(r"\s*\(\s*\[[0-9.,;\s\[\]]*\]\s*\)|\s*\[[0-9.]+(?:,\s*[0-9.]+){3}\]")


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(refined passage:\s*)", "", text, flags=re.I)
    return BOX_TEXT.sub("", text).strip()


class LLM:
    def __init__(self, key: str, cpu: bool):
        import torch
        self.torch = torch
        if cpu:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            from fcct.vlm import MODELS
            cfg = MODELS[key]
            self.processor = AutoProcessor.from_pretrained(cfg["repo"], revision=cfg["revision"], local_files_only=True)
            self.model = AutoModelForImageTextToText.from_pretrained(cfg["repo"], revision=cfg["revision"],
                                                                     local_files_only=True, dtype=torch.float32).eval()
            self.device = torch.device("cpu")
        else:
            from fcct.vlm import load_backend
            backend = load_backend(key, ROOT)
            self.processor, self.model, self.device = backend.processor, backend.model, backend.device
        self.processor.tokenizer.padding_side = "left"

    def __call__(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        texts = [self.processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": p}]}],
                                                    add_generation_prompt=True, tokenize=False) for p in prompts]
        batch = self.processor(text=texts, padding=True, return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.torch.inference_mode():
            out = self.model.generate(**batch, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
                                      pad_token_id=self.processor.tokenizer.pad_token_id)
        n = batch["input_ids"].shape[1]
        return [self.processor.tokenizer.decode(o, skip_special_tokens=True).strip() for o in out[:, n:]]


def run_llm_stage(stage, jobs, llm, batch, limit):
    for job in jobs:
        model, domain, test = parse_job(job)
        ids, caps = captions_and_ids(model, domain, test)
        ids = ids[:limit] if limit else ids
        path = stage_file(model, domain, test, stage)
        done = read_stage(path)
        if stage == "correct":
            det = read_stage(stage_file(model, domain, test, "detect"))
            ids = [i for i in ids if i in det]
        todo = [i for i in ids if i not in done]
        print(f"[woodpecker/{stage}] {job}: {len(todo)}/{len(ids)} to do", flush=True)
        for s in range(0, len(todo), batch):
            t0 = time.time()
            chunk = todo[s:s + batch]
            if stage == "extract":
                outs = llm([EXTRACT.format(text=caps[i]) for i in chunk], 64)
                rows = [{"image_id": i, "raw": o, "concepts": parse_concepts(o)} for i, o in zip(chunk, outs)]
            else:
                outs = llm([CORRECT.format(claims=det[i]["claims"], text=caps[i]) for i in chunk], 448)
                rows = [{"image_id": i, "concepts": det[i]["concepts"], "claims": det[i]["claims"], "raw": o,
                         "corrected": clean(o) or caps[i]} for i, o in zip(chunk, outs)]
            with open(path, "a", encoding="utf-8") as h:
                for r in rows:
                    h.write(json.dumps(r) + "\n")
            print(f"[woodpecker/{stage}] {job} {s + len(chunk)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def run_detect(jobs, cpu, limit):
    import torch
    from PIL import Image
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    device = "cpu" if cpu else "cuda"
    processor = AutoProcessor.from_pretrained(DETECTOR)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR).to(device).eval()
    for job in jobs:
        model_name, domain, test = parse_job(job)
        ext = read_stage(stage_file(model_name, domain, test, "extract"))
        ids, _ = captions_and_ids(model_name, domain, test)
        ids = [i for i in (ids[:limit] if limit else ids) if i in ext]
        path = stage_file(model_name, domain, test, "detect")
        done = read_stage(path)
        paths = image_path(domain, test)
        todo = [i for i in ids if i not in done]
        print(f"[woodpecker/detect] {job}: {len(todo)}/{len(ids)} to do", flush=True)
        t0 = time.time()
        for n, i in enumerate(todo):
            concepts = ext[i]["concepts"]
            found = {}
            if concepts:
                with Image.open(paths[i]) as src:
                    image = src.convert("RGB")
                w, h = image.size
                inputs = processor(images=[image] * len(concepts), text=[c + "." for c in concepts],
                                   padding=True, return_tensors="pt").to(device)
                with torch.inference_mode():
                    outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs, inputs["input_ids"], threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
                    target_sizes=[(h, w)] * len(concepts))
                for c, r in zip(concepts, results):
                    boxes, scores = r["boxes"].float().cpu(), r["scores"].float().cpu()
                    keep = nms(boxes, scores, NMS_IOU) if len(boxes) else []
                    found[c] = [[float(b[0] / w), float(b[1] / h), float(b[2] / w), float(b[3] / h)] for b in boxes[keep]]
            with open(path, "a", encoding="utf-8") as hdl:
                hdl.write(json.dumps({"image_id": i, "concepts": concepts, "found": found,
                                      "claims": claims_text(found)}) + "\n")
            if (n + 1) % 100 == 0:
                print(f"[woodpecker/detect] {job} {n + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["extract", "detect", "correct"])
    p.add_argument("--jobs", nargs="+", required=True)
    p.add_argument("--llm", default="qwen7b")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N images per job")
    args = p.parse_args()
    global SUFFIX
    SUFFIX = "_smoke" if args.limit else ""
    from fcct.experiment import deterministic
    deterministic(17)
    if args.stage == "detect":
        run_detect(args.jobs, args.cpu, args.limit)
    else:
        run_llm_stage(args.stage, args.jobs, LLM(args.llm, args.cpu), args.batch, args.limit)
    print("OM_WOODPECKER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
