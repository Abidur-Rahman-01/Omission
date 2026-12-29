"""Self-located attention boost (spec docs/superpowers/specs/2026-12-29-self-located-boost.md).

``locate`` scores every visual token from the model's own computation; ``boost`` runs the edited passes of fcct.om_restore.
"""
from __future__ import annotations

import contextlib
import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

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

    @contextlib.contextmanager
    def _checkpointed(self):
        """Recompute each decoder layer in the backward pass, so that 8B models fit."""
        saved = [l.forward for l in self.layers]
        for layer, forward in zip(self.layers, saved):
            layer.forward = lambda *a, _f=forward, **k: checkpoint(_f, *a, use_reentrant=False, **k)
        try:
            yield
        finally:
            for layer in self.layers:
                del layer.forward  # restores the class method (or accelerate's wrapper, reinstated below)
            for layer, forward in zip(self.layers, saved):
                if getattr(layer.forward, "__func__", layer.forward) is not getattr(forward, "__func__", forward):
                    layer.forward = forward

    def locate(self, state, word_ids) -> dict:
        """{"margin", "grad": [V], "lens": [V]} from one forward and one backward pass."""
        embeds, positions, visual, text = state
        length, store = embeds.shape[1], {}
        plain = build_mask(length, [], embeds.dtype, embeds.device)
        # The memory-efficient kernel cannot backpropagate into a mask whose length is not a multiple of 16; the math kernel can.
        # Only this pass uses it: every scored margin comes from ``boost`` with the usual kernel.
        with torch.enable_grad(), self._checkpointed(), sdpa_kernel(SDPBackend.MATH):
            bias = torch.zeros(len(visual), dtype=torch.float32, device=embeds.device, requires_grad=True)
            mask = plain.index_put((text[:, None], visual[None, :]), bias.to(plain.dtype).expand(len(text), -1), accumulate=True)[None, None]

            def mask_hook(module, args, kwargs):
                kwargs["attention_mask"] = mask
                return args, kwargs

            def capture(layer):
                def hook(module, args, output):
                    store[layer] = (output[0] if isinstance(output, tuple) else output)[0, visual].detach()
                return hook

            handles = [l.register_forward_pre_hook(mask_hook, with_kwargs=True) for l in self.layers]
            handles += [self.layers[j].register_forward_hook(capture(j)) for j in self.lens_layers]
            try:
                last = self.lm(inputs_embeds=embeds, position_ids=positions, use_cache=False).last_hidden_state[:, -1]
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
