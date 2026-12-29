"""Greedy generation under the attention edits of ``fcct.om_restore``, and VQA scoring.

Every generated token joins the ``text`` group, so an edit applies to it as it does to the question. Each step is a full
forward without a cache: answers are a few tokens long and no cached state can carry an unedited step.
"""
from __future__ import annotations

import re

import torch

from .om_restore import Restorer, build_mask, condition_edits, token_positions, window_layers

NUMBERS = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11)))) | {"none": "0"}


def normalise(answer: str) -> str:
    """Official VQA answer processing, reduced to what short answers need: case, punctuation, articles, number words."""
    text = answer.lower().strip().split("\n")[0]
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[^\w\s:.']", " ", text)
    text = re.sub(r"\.(?!\d)", " ", text)
    return " ".join(NUMBERS.get(w, w) for w in text.split() if w not in ("a", "an", "the"))


def vqa_accuracy(answer: str, references) -> float:
    """VQA accuracy: mean over leave-one-out annotator sets of min(matches / 3, 1)."""
    given, refs = normalise(answer), [normalise(r) for r in references]
    total = sum(r == given for r in refs)
    return sum(min((total - (r == given)) / 3, 1.0) for r in refs) / len(refs)


class Generator(Restorer):
    @torch.inference_mode()
    def generate(self, batch, q: dict, names, alpha=None, max_new: int = 8) -> dict:
        """{condition: answer text} by greedy decoding; conditions without cells are skipped."""
        inputs = self.lm_inputs(batch)
        embeds, positions = inputs["inputs_embeds"], inputs["position_ids"]
        length, full = embeds.shape[1], embeds.shape[1] + max_new
        if positions is None:
            positions = torch.arange(length, device=embeds.device)[None]
        visual, _ = token_positions(batch["input_ids"][0], self.image_token, q["total_tokens"])
        text = torch.arange(int(visual[-1]) + 1, full, device=visual.device)
        plain = build_mask(full, [], embeds.dtype, embeds.device)
        jobs = []
        for name in names:
            edits, window = condition_edits(name, q, visual, text, alpha)
            if edits is not None:
                jobs.append((name, build_mask(full, edits, embeds.dtype, embeds.device) if edits else plain, window))
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        out, rows = {}, max(1, self.max_tokens // full)
        for start in range(0, len(jobs), rows):
            chunk = jobs[start:start + rows]
            for (name, _, _), ids in zip(chunk, self._decode(embeds, positions, chunk, plain, max_new, eos)):
                out[name] = self.backend.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        return out

    def _decode(self, embeds, positions, chunk, plain, max_new, eos):
        size, n = len(chunk), len(self.layers)
        member = [[layer in window_layers(w, n) for layer in range(n)] for _, _, w in chunk]
        embeds = embeds.expand(size, -1, -1)
        positions = positions.expand(*((size, -1) if positions.dim() == 2 else (-1, size, -1)))
        state = {}

        def hook_for(layer):
            def hook(module, args, kwargs):
                key = (state["length"], tuple(m[layer] for m in member))
                if state.get("key") != key:
                    L = key[0]
                    state["mask"] = torch.stack([(m if on else plain)[:L, :L] for (_, m, _), on in zip(chunk, key[1])])[:, None]
                    state["key"] = key
                kwargs["attention_mask"] = state["mask"]
                return args, kwargs
            return hook

        handles = [l.register_forward_pre_hook(hook_for(i), with_kwargs=True) for i, l in enumerate(self.layers)]
        answers, active = [[] for _ in range(size)], [True] * size
        try:
            for _ in range(max_new):
                state["length"] = embeds.shape[1]
                last = self.lm(inputs_embeds=embeds, position_ids=positions, use_cache=False).last_hidden_state[:, -1]
                token = self.model.lm_head(last).float().argmax(-1)
                for r, t in enumerate(token.tolist()):
                    if active[r] and t in eos:
                        active[r] = False
                    elif active[r]:
                        answers[r].append(t)
                if not any(active):
                    break
                embeds = torch.cat([embeds, self.lm.get_input_embeddings()(token)[:, None].to(embeds.dtype)], 1)
                positions = torch.cat([positions, positions[..., -1:] + 1], -1)
        finally:
            for h in handles:
                h.remove()
        return answers
