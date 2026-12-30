"""The object-removal and context controls do what the spec says."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import om_controls as C


class Pictures(unittest.TestCase):
    def test_fill_only_changes_the_mask_and_reproduces_a_ramp(self):
        ramp = np.repeat(np.linspace(0, 255, 200)[None], 160, 0)
        image = Image.fromarray(np.stack([ramp] * 3, -1).round().astype(np.uint8))
        mask = np.zeros((160, 200), bool)
        mask[50:100, 60:130] = True
        dirty = np.asarray(image).copy()
        dirty[mask] = 255
        out = np.asarray(C.laplace_fill(Image.fromarray(dirty), mask)).astype(int)
        self.assertTrue((out[~mask] == np.asarray(image)[~mask]).all())
        self.assertLess(np.abs(out - np.asarray(image).astype(int)).max(), 25)

    def test_moved_patch_has_the_same_shape_and_misses_the_object(self):
        mask = C.object_mask((200, 160), [[20, 20, 60, 20, 60, 70, 20, 70]])
        by = C.move_mask(mask, np.random.default_rng(0))
        moved = C.shift(mask, by)
        self.assertEqual(moved.sum(), mask.sum())
        self.assertFalse((moved & mask).any())


class Plans(unittest.TestCase):
    def test_context_sets_are_nested_and_equal_in_size(self):
        for m in C.MODELS:
            qs = C.read(C.OUT / m / "dev_plan.json")["questions"]
            for q in qs:
                sets = {o: [set(q["cells"])] + [set(q[f"{o}{s}_cells"]) for s in C.SHARES] for o in C.ORDERS}
                for o in C.ORDERS:
                    self.assertTrue(all(a <= b for a, b in zip(sets[o], sets[o][1:])))
                    self.assertEqual([len(s) for s in sets[o]][1:], [len(s) for s in sets["rnd"]][1:])
                self.assertLess(max(sets["rnd"][-1]), q["total_tokens"])
            for p, n in zip(qs[::2], qs[1::2]):
                self.assertEqual((n["paired_with"], n["rnd50_cells"], n["near25_cells"]), (p["sample_id"], p["rnd50_cells"], p["near25_cells"]))


class Scores(unittest.TestCase):
    def test_known_effects_are_recovered(self):
        rng, n = np.random.default_rng(0), 400
        noise = lambda mean: rng.normal(mean, 1, n)
        cond = [f"original|{c}" for c in ["sham", "read_only:own"] + [f"read_only:{o}{s}" for o in C.ORDERS for s in C.SHARES]]
        N = {c: noise(-3) for c in cond}
        P = {c: noise(-3) for c in cond}
        P["original|read_only:own"] = noise(1)
        for s, v in zip(C.SHARES, (0, -1, -2)):
            P[f"original|read_only:rnd{s}"] = P[f"original|read_only:near{s}"] = noise(v)
        a1 = {c: noise(-3) for c in ("sham", "boost:own", "isolate:own")}
        for v in ("moved", "removed"):
            for c in a1:
                P[f"{v}|{c}"] = noise(1 if v == "moved" and c != "sham" else -3)
        C.B, old = 200, C.B
        e = C.score(P, N, a1, np.ones(n, bool), np.arange(n).astype(str))
        P["moved|boost:own"] = P["removed|boost:own"]
        f = C.score(P, N, a1, np.ones(n, bool), np.arange(n).astype(str))
        C.B = old
        self.assertTrue(all(e[r]["holds"] for r in ("O1", "O2", "X1", "X2")))
        self.assertFalse(f["O1"]["holds"])


if __name__ == "__main__":
    unittest.main()
