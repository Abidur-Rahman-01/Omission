"""Self-located attention boost (spec docs/superpowers/specs/2026-12-29-self-located-boost.md).

``locate`` scores every visual token from the model's own computation; ``boost`` runs the edited passes of fcct.om_restore.
"""
from __future__ import annotations

import math

import torch
from transformers import DynamicCache

from .om_restore import Restorer, build_mask, token_positions


class SelfLocator(Restorer):
    def __init__(self, backend, max_tokens: int = 9000):
        super().__init__(backend, max_tokens)
        self.model.requires_grad_(False)
        n = len(self.layers)
        self.lens_layers = sorted({n // 2 + round(j * (n - 1 - n // 2) / 4) for j in range(4)})

    def prepare(self, batch):
        """Language-model inputs of one question as ordinary tensors: (embeds, positions, visual, text)."""
        inputs = self.lm_inputs(batch)
        embeds, positions = inputs["inputs_embeds"].clone(), inputs["position_ids"]
        positions = torch.arange(embeds.shape[1], device=embeds.device)[None] if positions is None else positions.clone()
        ids = batch["input_ids"][0].clone()
        visual, text = token_positions(ids, self.image_token, int((ids == self.image_token).sum()))
        return embeds, positions, visual, text

    def locate(self, state, word_ids) -> dict:
        """{"margin", "grad": [V], "lens": [V]}. The image precedes the question, so the bias changes no state before the text: that part
        runs once without a graph into a cache, and only the text tokens are differentiated."""
        embeds, positions, visual, text = state
        length, k, store = embeds.shape[1], int(text[0]), {}
        cache = DynamicCache()

        def capture(layer):
            def hook(module, args, output):
                store[layer] = (output[0] if isinstance(output, tuple) else output)[0, visual]
            return hook

        handles = [self.layers[j].register_forward_hook(capture(j)) for j in self.lens_layers]
        try:
            with torch.no_grad():
                self.lm(inputs_embeds=embeds[:, :k], position_ids=positions[..., :k], past_key_values=cache, use_cache=True,
                        cache_position=torch.arange(k, device=embeds.device))
        finally:
            for h in handles:
                h.remove()
        with torch.enable_grad():
            bias = torch.zeros(len(visual), dtype=torch.float32, device=embeds.device, requires_grad=True)
            plain = build_mask(length, [], embeds.dtype, embeds.device)[k:]
            mask = plain.index_put((text[:, None] - k, visual[None, :]), bias.to(plain.dtype).expand(len(text), -1), accumulate=True)[None, None]

            def mask_hook(module, args, kwargs):
                kwargs["attention_mask"] = mask
                return args, kwargs

            handles = [l.register_forward_pre_hook(mask_hook, with_kwargs=True) for l in self.layers]
            try:
                # torch 2.7's memory-efficient kernel fails ("LSE is not correctly aligned") if the mask needs a gradient and the queries
                # do not, as in the first layer; letting the embeddings require one avoids it and changes no value.
                last = self.lm(inputs_embeds=embeds[:, k:].detach().requires_grad_(), position_ids=positions[..., k:], past_key_values=cache,
                               use_cache=True, cache_position=torch.arange(k, length, device=embeds.device)).last_hidden_state[:, -1]
                logits = self.model.lm_head(last)[0].float()
                margin = torch.logsumexp(logits[self.backend.yes_ids], 0) - torch.logsumexp(logits[self.backend.no_ids], 0)
                grad, = torch.autograd.grad(margin, bias)
            finally:
                for h in handles:
                    h.remove()
        if not torch.isfinite(grad).all():
            raise ValueError("non-finite gradient")
        with torch.no_grad():
            lens = torch.stack([self._word_logprob(store[j], word_ids) for j in self.lens_layers]).mean(0)
        return {"margin": float(margin.detach()), "grad": grad.cpu(), "lens": lens.cpu()}

    def _word_logprob(self, hidden, word_ids):
        out = []
        for part in hidden.split(256):
            logp = torch.log_softmax(self.model.lm_head(self.lm.norm(part)).float(), -1)
            out.append(torch.logsumexp(logp[:, word_ids], -1))
        return torch.cat(out)

    @torch.inference_mode()
    def boost(self, state, jobs) -> dict:
        """{name: margin} for jobs {name: (cells or None, alpha)}; None is the unedited pass."""
        embeds, positions, visual, text = state
        rows = [(name, [] if cells is None else [(text, visual[torch.as_tensor(cells, device=visual.device)], math.log(alpha))], "all")
                for name, (cells, alpha) in jobs.items()]
        out, size = {}, max(1, self.max_tokens // embeds.shape[1])
        for start in range(0, len(rows), size):
            chunk = rows[start:start + size]
            margins, _ = self._forward(embeds, positions, chunk, embeds.shape[1])
            out.update(zip((n for n, _, _ in chunk), margins))
        return out


def top_cells(scores, share: float) -> list[int]:
    """Indices of the highest ``share`` of the scores (at least one), ascending."""
    return sorted(torch.topk(scores, max(1, round(share * len(scores)))).indices.tolist())


def word_ids(tokenizer, name: str) -> list[int]:
    """First word piece of the object's name, with and without a leading space."""
    ids = set()
    for text in (" " + name, name):
        pieces = [i for i in tokenizer.encode(text, add_special_tokens=False) if tokenizer.decode([i]).strip()]
        ids.add(pieces[0])
    return sorted(ids)
