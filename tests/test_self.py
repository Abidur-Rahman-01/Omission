"""Self-located boost: the gradient map linearises the edit, and nothing leaks. .venv/Scripts/python.exe -m unittest tests.test_self"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import numpy as np
import torch

from fcct.om_self import SelfLocator, top_cells
from test_restore import IDS, Q, tiny


class Locate(unittest.TestCase):
    def setUp(self):
        self.runner = SelfLocator(tiny())
        self.state = self.runner.prepare({"input_ids": IDS})
        self.got = self.runner.locate(self.state, [7])

    def test_gradient_predicts_a_small_boost(self):
        step = 0.02
        for j in range(8):
            r = self.runner.boost(self.state, {"up": ([j], math.exp(step)), "down": ([j], math.exp(-step))})
            self.assertAlmostEqual((r["up"] - r["down"]) / (2 * step), float(self.got["grad"][j]), delta=2e-3)

    def test_unedited_margin_and_clean_model(self):
        sham = self.runner.boost(self.state, {"sham": (None, None)})["sham"]
        self.assertAlmostEqual(sham, self.got["margin"], places=5)
        self.assertAlmostEqual(sham, self.runner.run({"input_ids": IDS}, Q, ["sham"])["sham"][0], places=5)
        for layer in self.runner.layers:
            self.assertEqual(len(layer._forward_pre_hooks) + len(layer._forward_hooks), 0)
            self.assertNotIn("forward", vars(layer))
        self.assertEqual(self.got["lens"].shape, (8,))
        self.assertTrue((self.got["lens"] < 0).all())

    def test_top_cells(self):
        self.assertEqual(top_cells(torch.tensor([0., 5., 1., 4.]), 0.5), [1, 3])
        self.assertEqual(top_cells(torch.arange(100.), 0.001), [99])


class Scoring(unittest.TestCase):
    def data(self, gain_yes, gain_no):
        import om_self as S
        rng = np.random.default_rng(0)
        y, g = np.tile([True, False], 1500), np.repeat(np.arange(500), 6)
        sham = rng.normal(0, 1, 3000) + np.where(y, 2.5, -1.5)
        return S, y, g, sham, sham + np.where(y, gain_yes, gain_no) + rng.normal(0, .2, 3000)

    def test_a_yes_bias_is_no_gain_and_a_real_gain_is_found(self):
        S, y, g, sham, biased = self.data(2, 2)
        self.assertLess(abs(S.compare(biased, sham, sham, y, ~y, g)["estimate"]), 2)
        S, y, g, sham, better = self.data(1, 0)
        self.assertGreater(S.compare(better, sham, sham, y, ~y, g)["lo"], 0)


if __name__ == "__main__":
    unittest.main()
