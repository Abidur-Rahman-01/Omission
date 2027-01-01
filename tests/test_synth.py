"""The synthetic test's pictures and scoring do what the spec says."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import om_synth as S


class Pictures(unittest.TestCase):
    item = {"segmentation": [[20, 20, 180, 20, 180, 100, 20, 100]], "bbox": [20, 20, 160, 80], "center": [0.5, 0.4]}

    def test_size_and_background(self):
        red, grey = Image.new("RGB", (200, 200), (255, 0, 0)), Image.new("RGB", (448, 448), (90, 90, 90))
        for s in S.SIZES:
            for d in S.DETAILS:
                picture, mask = S.compose(self.item, red, grey, s, d)
                ys, xs = np.nonzero(mask)
                self.assertLessEqual(abs(xs.max() - xs.min() + 1 - s), 4)
                a = np.asarray(picture).astype(int)
                self.assertEqual(a[0, 0].tolist(), [90, 90, 90])
                self.assertTrue((abs(a[int(ys.mean()), int(xs.mean())] - [255, 0, 0]) <= 2).all())

    def test_contrasts_vary_one_factor(self):
        for a, b in S.contrasts("S1"):
            self.assertEqual(a[1:], b[1:])
        for a, b in S.contrasts("S2"):
            self.assertEqual((a[0] * a[1], a[2]), (b[0] * b[1], b[2]))  # pixels, hence tokens, on the object
            self.assertEqual((a[1] / b[1]) ** 2, 0.25)
        for a, b in S.contrasts("S3"):
            self.assertEqual(a[:2], b[:2])
        self.assertEqual([len(S.contrasts(r)) for r in ("S1", "S2", "S3")], [6, 4, 6])


class Scoring(unittest.TestCase):
    def simulate(self, token, area, detail):
        rng = np.random.default_rng(0)
        shift = np.array([token * np.log2(z) + area * np.log2(s / 56) + detail * np.log2(d / 28) for z, s, d in S.CELLS])
        return rng.normal(1, 1, (300, 1)) + shift + rng.normal(0, .5, (300, 12)), rng.normal(0, 1, (300, 12))

    def test_only_tokens(self):
        P, N = self.simulate(1, 1, 0)  # tokens matter through pixels on the object only: z and s count alike
        r = S.score(P, N)
        self.assertTrue(r["S1"]["holds"])
        self.assertFalse(r["S2"]["holds"])
        self.assertFalse(r["S3"]["holds"])

    def test_only_relative_size(self):
        r = S.score(*self.simulate(0, 1, 0))
        self.assertFalse(r["S1"]["holds"])
        self.assertTrue(r["S2"]["holds"])

    def test_yes_bias_is_not_a_gain(self):
        P, N = self.simulate(0, 0, 0)
        big = np.array([z == 2 for z, _, _ in S.CELLS]) * 5.0
        self.assertFalse(S.score(P + big, N + big)["S1"]["holds"])


if __name__ == "__main__":
    unittest.main()
