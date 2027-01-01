"""Idefics3-family backends (SmolVLM, Idefics3-8B) and their token geometry, for the restoration test.

The longest edge is resized, both sides are rounded up to multiples of the tile, the canvas is cut into rows x cols tiles
(row-major) and a global view is appended. A frame gives (tile // patch // shuffle)^2 visual tokens, row-major.
"""
from __future__ import annotations

import torch

EXTRA = {
    "smolvlm": {"repo": "HuggingFaceTB/SmolVLM-Instruct", "revision": None, "precision": "bf16"},
    "idefics3": {"repo": "HuggingFaceM4/Idefics3-8B-Llama3", "revision": "fddb4ff79181e55a994674777e06cd5456ce3dc3",
                 "precision": "int8", "skip_int8": ["lm_head", "vision_model", "connector"]},
}


def revision_of(key: str) -> str:
    if EXTRA[key]["revision"]:
        return EXTRA[key]["revision"]
    from om_smolvlm import revision
    return revision()


def processor_of(key: str):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(EXTRA[key]["repo"], revision=revision_of(key), local_files_only=True)


class Idefics3VLM:
    """The interface of fcct.vlm.GenericVLM that Restorer needs."""

    def __init__(self, key: str):
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
        from .vlm import answer_id_lists
        cfg = EXTRA[key]
        kwargs = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        if cfg["precision"] == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=cfg["skip_int8"])
            kwargs["device_map"] = {"": 0}
        self.processor = processor_of(key)
        self.model = AutoModelForImageTextToText.from_pretrained(cfg["repo"], revision=revision_of(key),
                                                                 local_files_only=True, **kwargs).eval()
        if cfg["precision"] != "int8":
            self.model.to("cuda")
        core = self.model.model
        object.__setattr__(core, "language_model", core.text_model)  # the name Restorer uses; not a second submodule
        self.layers = core.text_model.layers
        self.device, self.dtype, self.name = torch.device("cuda"), torch.bfloat16, key
        if not torch.is_floating_point(self.model.lm_head.weight):
            raise ValueError("lm_head is quantized")
        self.yes_ids, self.no_ids = answer_id_lists(self.processor.tokenizer)

    def prepare(self, image, text):
        return prepare(self.processor, image, text, self.device, self.dtype)

    @torch.inference_mode()
    def margin(self, batch) -> float:
        z = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return float(torch.logsumexp(z[self.yes_ids], 0) - torch.logsumexp(z[self.no_ids], 0))


def prepare(processor, image, text, device="cpu", dtype=torch.float32):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = processor(text=[prompt], images=[[image.convert("RGB")]], return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["pixel_values"] = batch["pixel_values"].to(dtype)
    return batch


class Geometry:
    def __init__(self, key: str, processor=None):
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(EXTRA[key]["repo"], revision=revision_of(key), local_files_only=True)
        self.processor = processor or processor_of(key)
        self.ip = self.processor.image_processor
        self.patch, self.shuffle = cfg.vision_config.patch_size, cfg.scale_factor
        self.image_token = cfg.image_token_id
        if cfg.vision_config.image_size != self.ip.max_image_size["longest_edge"]:
            raise ValueError("vision image size differs from the tile")

    def grids(self, size, boxes):
        """Token grids of the boxes' mask (tiles row-major, then global) and the layout (cols, rows)."""
        from om_smolvlm import frame_tokens, frames_of
        from .om_views import box_mask
        frames, rows, cols = frames_of(box_mask(size, boxes), self.ip)
        return [frame_tokens(f, self.patch, self.shuffle) for f in frames], (cols, rows)
