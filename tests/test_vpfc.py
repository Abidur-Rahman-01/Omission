"""VPFC baseline: region, heads and steering. .venv/Scripts/python.exe -m unittest tests.test_vpfc"""
import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

os.environ["HF_HOME"], os.environ["HF_HUB_OFFLINE"] = str(ROOT / ".venv/hf_home"), "1"

import torch

from fcct.om_vpfc import MILD, VPFC, pick_heads, square_region
from test_restore import IDS, tiny


class Pieces(unittest.TestCase):
    def test_square_region(self):
        c = torch.stack(torch.meshgrid(torch.arange(12.), torch.arange(12.), indexing="xy"), -1).reshape(-1, 2)
        s = torch.zeros(144)
        block = [r * 12 + k for r in range(2, 8) for k in range(3, 9)]
        s[block] = 1
        self.assertEqual(square_region(s, c), block)

    def test_focused_heads_with_image_mass_are_kept(self):
        a = torch.full((8, 10), .05)
        a[0] = torch.eye(10)[3] * .6
        a[1] = torch.eye(10)[4] * .7
        a[2] = torch.eye(10)[5] * .001  # focused, but ignores the image
        self.assertEqual(pick_heads(a).nonzero()[:, 0].tolist(), [0, 1])


class Steering(unittest.TestCase):
    def setUp(self):
        self.r = VPFC(tiny())
        self.state = self.r.prepare({"input_ids": IDS})

    def test_attention_matches_the_model_and_restores_the_kernel(self):
        before = self.r.layers[0].self_attn.config._attn_implementation
        a = self.r.attention(self.state)
        self.assertEqual(self.r.layers[0].self_attn.config._attn_implementation, before)
        self.assertEqual(a.shape[0], len(self.r.layers))
        self.assertEqual(a.shape[2], len(self.state[2]))
        self.assertTrue(((a.sum(-1) > 0) & (a.sum(-1) <= 1 + 1e-5)).all())

    def test_steering(self):
        heads = torch.ones(self.r.attention(self.state).shape[:2], dtype=torch.bool)
        got = self.r.steer(self.state, heads, [1, 2], (0, 1, 4))
        sham = self.r.boost(self.state, {"s": (None, None)})["s"]
        self.assertAlmostEqual(got[None], sham, places=5)
        self.assertAlmostEqual(got[0], sham, places=5)
        self.assertNotAlmostEqual(got[4], sham, places=5)
        none = self.r.steer(self.state, ~heads, [1, 2], (4,))
        self.assertAlmostEqual(none[4], sham, places=5)
        for layer in self.r.layers:
            self.assertEqual(len(layer._forward_pre_hooks) + len(layer.self_attn._forward_hooks) + len(layer.self_attn.o_proj._forward_pre_hooks), 0)

    def test_last_layer_step_is_the_mild_boost(self):
        """With only the last layer steered and alpha 1 the head outputs there become those of the mild boost."""
        heads = torch.zeros(self.r.attention(self.state).shape[:2], dtype=torch.bool)
        heads[-1] = True
        got, seen = self.r.steer(self.state, heads, [1, 2], (1,)), []
        self.assertTrue(math.isfinite(got[1]))
        mild = self.r.boost(self.state, {"m": ([1, 2], MILD)})["m"]
        self.assertLess(abs(got[1] - mild), .5)


class Geometry(unittest.TestCase):
    def test_centres_agree_with_boxes(self):
        """The object's cells, taken from the boxes, must have centres inside the box."""
        from transformers import AutoProcessor
        from fcct.om_views import EARLIER
        from fcct.vlm import MODELS as CFG
        from om_vpfc import token_centres
        from om_w1b_plan import target_grids
        import numpy as np
        for model in ("qwen", "llava", "internvl"):
            p = AutoProcessor.from_pretrained(CFG[model]["repo"], revision=CFG[model]["revision"], local_files_only=True).image_processor
            for size in ((640, 480), (427, 640)):
                w, h = size
                c = token_centres(model, size, p)
                left = np.concatenate([g.reshape(-1) for g in target_grids(model, EARLIER[model], size, [[0, 0, w / 2, h]], p)])
                top = np.concatenate([g.reshape(-1) for g in target_grids(model, EARLIER[model], size, [[0, 0, w, h / 2]], p)])
                self.assertEqual(len(c), len(left))
                self.assertLess(c[left, 0].mean(), c[~left, 0].mean())
                self.assertLess(c[left, 0].max(), c[~left, 0].max())
                self.assertGreater(np.mean((c[:, 0] < np.ptp(c[:, 0]) / 2 + c[:, 0].min()) == left), .9, (model, size))
                self.assertGreater(np.mean((c[:, 1] < np.ptp(c[:, 1]) / 2 + c[:, 1].min()) == top), .9, (model, size))


if __name__ == "__main__":
    unittest.main()
