"""Restoring or removing an object's visual evidence inside the original forward pass.

Every intervention is an additive edit of the decoder's self-attention logits. The image, the visual tokens, their
positions, the sequence length and the question are those of the unmodified run; no token is replaced, so no null
token has to be chosen. Four token groups of one sequence:

    prefix   everything before the first visual token
    object   the visual tokens whose cells overlap the object
    rest     every other visual token
    text     everything after the last visual token (question, chat suffix, last prompt token)

An edit is (queries, keys, value, window): ``value`` is added to the attention logits from ``queries`` to ``keys`` in
the decoder layers of ``window``. value = log(alpha) multiplies the unnormalised attention weight by alpha (a boost);
value = -inf removes the edge. Because the image precedes the question, an edit whose queries are ``text`` leaves every
visual token's state at every layer exactly as in the original run.

Conditions (``CONDITIONS`` below): boosts of the object, of its footprint moved elsewhere, of random cells and of
another object's cells; ``read_only`` (text reads the object's contextual states and no other visual token);
``no_mix`` (the object's tokens cannot read other visual tokens, the text reads everything); ``isolate`` (both: isolation
without null tokens); and knockouts.
"""
from __future__ import annotations

import math

import torch

BLOCK = -math.inf
WINDOWS = ("all", "early", "mid", "late")


def window_layers(window: str, n_layers: int) -> range:
    """Decoder layers of a window; early/mid/late are thirds of the depth."""
    a, b = n_layers // 3, (2 * n_layers) // 3
    return {"all": range(n_layers), "early": range(0, a), "mid": range(a, b), "late": range(b, n_layers)}[window]


def token_positions(input_ids, image_token: int, total_tokens: int):
    """Sequence positions of the visual tokens (feature order) and of the text after them."""
    visual = (input_ids == image_token).nonzero()[:, 0]
    if len(visual) != total_tokens:
        raise ValueError(f"{len(visual)} visual tokens in the prompt, plan says {total_tokens}")
    text = torch.arange(int(visual[-1]) + 1, len(input_ids), device=input_ids.device)
    if len(text) == 0:
        raise ValueError("no text after the image")
    return visual, text


def build_mask(length: int, edits, dtype, device) -> torch.Tensor:
    """[length, length] additive causal mask with ``edits`` = [(queries, keys, value)] applied."""
    mask = torch.full((length, length), BLOCK, dtype=dtype, device=device).triu(1)
    for queries, keys, value in edits:
        if len(keys) == 0:
            continue
        block = mask[queries[:, None], keys[None, :]]
        mask[queries[:, None], keys[None, :]] = block + value
    if torch.isnan(mask).any():
        raise ValueError("invalid mask")
    return mask


def condition_edits(name: str, q: dict, visual, text, alpha: float | None = None):
    """[(queries, keys, value)] and the layer window for a condition name.

    Names: sham; boost|read_only|no_mix|isolate|knockout + ":" + cell set (own, shift, rand, other), optionally
    "@" + window and, for boost, "x" + alpha (e.g. ``boost:own@mid x8`` is written ``boost:own@mid:x8``).
    """
    if name == "sham":
        return [], "all"
    parts = name.split(":")
    kind = parts[0]
    target, _, window = parts[1].partition("@")
    window = window or "all"
    cells = q[{"own": "cells", "shift": "shift_cells", "rand": "rand_cells", "other": "other_cells"}.get(target, target + "_cells")]
    if cells is None:
        return None, window
    index = torch.as_tensor(cells, device=visual.device, dtype=torch.long)
    keep = torch.zeros(len(visual), dtype=torch.bool, device=visual.device)
    keep[index] = True
    obj, rest = visual[keep], visual[~keep]
    if kind == "boost":
        factor = float(parts[2][1:]) if len(parts) > 2 else alpha
        if not factor or factor <= 0:
            raise ValueError("boost needs alpha > 0")
        return [(text, obj, math.log(factor))], window
    if kind == "read_only":
        return [(text, rest, BLOCK)], window
    if kind == "no_mix":
        return [(obj, rest, BLOCK)], window
    if kind == "isolate":
        return [(text, rest, BLOCK), (obj, rest, BLOCK)], window
    if kind == "knockout":
        return [(text, obj, BLOCK)], window
    raise ValueError(name)


class _Stop(Exception):
    pass


class Restorer:
    """Runs many conditions of one question as rows of a single language-model batch."""

    def __init__(self, backend, max_tokens: int = 9000):
        from .om_capture import image_token_id
        self.backend, self.model = backend, backend.model
        self.lm = backend.model.model.language_model
        self.image_token = image_token_id(backend.model)
        self.layers = backend.layers
        self.max_tokens = max_tokens  # rows x length per language-model call

    @torch.inference_mode()
    def lm_inputs(self, batch) -> dict:
        """The keyword arguments the VLM passes to its language model (vision encoder run once)."""
        saved = {}

        def hook(module, args, kwargs):
            saved.update(kwargs)
            raise _Stop

        handle = self.lm.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            self.model(**batch, use_cache=False, logits_to_keep=1)
        except _Stop:
            pass
        finally:
            handle.remove()
        if saved.get("inputs_embeds") is None:
            raise RuntimeError("language model inputs not captured")
        return saved

    @torch.inference_mode()
    def run(self, batch, q: dict, names, alpha=None) -> dict:
        """{condition: (margin, [margin of the logit lens after each layer])}; conditions without cells are skipped."""
        inputs = self.lm_inputs(batch)
        embeds, positions = inputs["inputs_embeds"], inputs["position_ids"]
        length = embeds.shape[1]
        if positions is None:
            positions = torch.arange(length, device=embeds.device)[None]
        visual, text = token_positions(batch["input_ids"][0], self.image_token, q["total_tokens"])
        jobs = []
        for name in names:
            edits, window = condition_edits(name, q, visual, text, alpha)
            if edits is not None:
                jobs.append((name, edits, window))
        out, rows = {}, max(1, self.max_tokens // length)
        for start in range(0, len(jobs), rows):
            chunk = jobs[start:start + rows]
            margins, lens = self._forward(embeds, positions, chunk, length)
            for (name, _, _), m, trace in zip(chunk, margins, lens):
                out[name] = (m, trace)
        return out

    def _forward(self, embeds, positions, chunk, length):
        n, size = len(self.layers), len(chunk)
        plain = build_mask(length, [], embeds.dtype, embeds.device)
        edited = [build_mask(length, e, embeds.dtype, embeds.device) if e else plain for _, e, _ in chunk]
        member = [[layer in window_layers(w, n) for layer in range(n)] for _, _, w in chunk]
        cache, last = {}, []

        def mask_hook(layer):
            def hook(module, args, kwargs):
                key = tuple(m[layer] for m in member)
                if key not in cache:
                    cache.clear()
                    cache[key] = torch.stack([e if on else plain for e, on in zip(edited, key)])[:, None]
                kwargs["attention_mask"] = cache[key]
                return args, kwargs
            return hook

        def capture(module, args, output):
            last.append((output[0] if isinstance(output, tuple) else output)[:, -1].detach())

        handles = [l.register_forward_pre_hook(mask_hook(i), with_kwargs=True) for i, l in enumerate(self.layers)]
        handles += [l.register_forward_hook(capture) for l in self.layers]
        try:
            shape = (size, -1) if positions.dim() == 2 else (-1, size, -1)
            state = self.lm(inputs_embeds=embeds.expand(size, -1, -1), position_ids=positions.expand(*shape),
                            use_cache=False).last_hidden_state[:, -1]
        finally:
            for h in handles:
                h.remove()
        yes, no = self.backend.yes_ids, self.backend.no_ids
        weight = self.model.lm_head.weight

        def margin(x):
            z_yes = (x.to(weight.dtype) @ weight[yes].T).float()
            z_no = (x.to(weight.dtype) @ weight[no].T).float()
            return torch.logsumexp(z_yes, -1) - torch.logsumexp(z_no, -1)

        logits = self.model.lm_head(state).float()
        final = torch.logsumexp(logits[:, yes], -1) - torch.logsumexp(logits[:, no], -1)
        lens = torch.stack([margin(self.lm.norm(h)) for h in last], 1)
        return final.tolist(), lens.tolist()
