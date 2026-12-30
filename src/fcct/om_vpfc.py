"""Reimplementation of VPFC (Si et al., arXiv 2509.00371); spec docs/superpowers/specs/2026-12-30-vpfc-baseline.md."""
from __future__ import annotations

import math

import torch
from transformers import DynamicCache

from .om_restore import build_mask
from .om_self import SelfLocator

HEADS = REGION = 0.25
MILD = 1.05


def pick_heads(attention, share: float = HEADS):
    """[N] boolean over heads from [N, V] attention: most focused (lowest entropy) among the half that attends most to the image."""
    n = len(attention)
    mass = attention.sum(1)
    p = attention / mass.clamp_min(1e-12)[:, None]
    entropy = -(p * p.clamp_min(1e-12).log()).sum(1)
    pool = torch.topk(mass, n // 2).indices
    keep = torch.zeros(n, dtype=torch.bool)
    keep[pool[torch.topk(-entropy[pool], max(1, min(len(pool), round(share * n)))).indices]] = True
    return keep


def square_region(scores, centres, share: float = REGION) -> list[int]:
    """As many tokens as the top ``share``, nearest to their centroid. ``centres`` is [V, 2] in pixels."""
    k = max(1, round(share * len(scores)))
    centre = centres[torch.topk(scores, k).indices].mean(0)
    return sorted(torch.topk(-(centres - centre).abs().amax(1), k).indices.tolist())


class VPFC(SelfLocator):
    @torch.inference_mode()
    def attention(self, state):
        """[layers, heads, V] attention of the last prompt token to the visual tokens, float32 on the CPU."""
        embeds, positions, visual, text = state
        length, k, store = embeds.shape[1], int(text[0]), {}
        cache = DynamicCache()
        self.lm(inputs_embeds=embeds[:, :k], position_ids=positions[..., :k], past_key_values=cache, use_cache=True,
                cache_position=torch.arange(k, device=embeds.device))
        mask = build_mask(length, [], embeds.dtype, embeds.device)[k:][None, None]

        def mask_hook(module, args, kwargs):
            kwargs["attention_mask"] = mask
            return args, kwargs

        def keep(layer):
            def hook(module, args, output):
                store[layer] = output[1][0, :, -1, visual].float().cpu()
            return hook

        configs = {id(l.self_attn.config): l.self_attn.config for l in self.layers}.values()
        before = [c._attn_implementation for c in configs]
        handles = [l.register_forward_pre_hook(mask_hook, with_kwargs=True) for l in self.layers]
        handles += [l.self_attn.register_forward_hook(keep(i)) for i, l in enumerate(self.layers)]
        try:
            for c in configs:
                c._attn_implementation = "eager"  # the only kernel that returns the weights
            self.lm(inputs_embeds=embeds[:, k:], position_ids=positions[..., k:], past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(k, length, device=embeds.device))
        finally:
            for c, b in zip(configs, before):
                c._attn_implementation = b
            for h in handles:
                h.remove()
        out = torch.stack([store[i] for i in range(len(self.layers))])
        if not torch.isfinite(out).all():
            raise ValueError("non-finite attention")
        return out

    def plan(self, state, centres):
        """(heads [layers, heads] boolean, region token indices)."""
        attention = self.attention(state)
        flat = attention.flatten(0, 1)
        heads = pick_heads(flat)
        return heads.view(attention.shape[:2]), square_region(flat[heads].mean(0), centres)

    @torch.inference_mode()
    def steer(self, state, heads, cells, alphas) -> dict:
        """{alpha: margin}, plus the unedited margin under None."""
        embeds, positions, visual, text = state
        length, delta = embeds.shape[1], {}
        region = visual[torch.as_tensor(cells, device=visual.device)]

        def capture(layer):
            def hook(module, args):
                x = args[0][:, text].float()
                delta[layer] = x[1] - x[0]
            return hook

        def add(layer, weights):
            keep = heads[layer]
            def hook(module, args):
                x = args[0].clone()
                step = delta[layer].view(len(text), len(keep), -1) * keep.to(x.device)[None, :, None]
                x[:, text] = (x[:, text].float() + weights[:, None, None] * step.flatten(1)[None]).to(x.dtype)
                return (x, *args[1:])
            return hook

        def run(rows, hooks):
            handles = [l.self_attn.o_proj.register_forward_pre_hook(h) for l, h in zip(self.layers, hooks)]
            try:
                return self._forward(embeds, positions, rows, length)[0]
            finally:
                for h in handles:
                    h.remove()

        n = range(len(self.layers))
        plain, _ = run([("plain", [], "all"), ("mild", [(text, region, math.log(MILD))], "all")], [capture(i) for i in n])
        out, size = {None: plain}, max(1, self.max_tokens // length)
        for s in range(0, len(alphas), size):
            part = list(alphas[s:s + size])
            weights = torch.tensor(part, dtype=torch.float32, device=embeds.device)
            out.update(zip(part, run([(str(a), [], "all") for a in part], [add(i, weights) for i in n])))
        return out
