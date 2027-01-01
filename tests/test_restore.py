"""Tests for the in-context restoration masks (fcct.om_restore): .venv/Scripts/python.exe -m unittest tests.test_restore"""
from __future__ import annotations

import json
import math
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from fcct import om_restore as R

IMAGE = 9


def tiny(layers=6):
    """A tiny random Llama wrapped like a Hugging Face VLM; visual embeddings are looked up from input_ids."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=layers,
                                      num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")).eval()

    class VLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = lm.model
            self.lm_head = lm.lm_head
            self.config = types.SimpleNamespace(image_token_id=IMAGE)

        def forward(self, input_ids, use_cache=False, logits_to_keep=1):
            embeds = lm.model.embed_tokens(input_ids)
            where = input_ids[0] == IMAGE
            embeds[0, where] += torch.linspace(-1, 1, int(where.sum()) * 32).reshape(-1, 32)
            position_ids = torch.arange(input_ids.shape[1])[None]
            state = lm.model(inputs_embeds=embeds, position_ids=position_ids, use_cache=False).last_hidden_state
            return types.SimpleNamespace(logits=lm.lm_head(state[:, -1:]))

    model = VLM()
    return types.SimpleNamespace(model=model, layers=model.model.language_model.layers, yes_ids=[1, 2], no_ids=[3, 4])


IDS = torch.tensor([[5, 6] + [IMAGE] * 8 + [10, 11, 12]])
Q = {"total_tokens": 8, "cells": [2, 3], "shift_cells": [5, 6], "rand_cells": [0, 7], "other_cells": None}


class RestoreTest(unittest.TestCase):
    def test_positions(self):
        visual, text = R.token_positions(IDS[0], IMAGE, 8)
        self.assertEqual(visual.tolist(), list(range(2, 10)))
        self.assertEqual(text.tolist(), [10, 11, 12])
        with self.assertRaises(ValueError):
            R.token_positions(IDS[0], IMAGE, 7)

    def test_windows_partition_the_decoder(self):
        for n in (28, 32, 36):
            parts = [l for w in ("early", "mid", "late") for l in R.window_layers(w, n)]
            self.assertEqual(parts, list(range(n)))

    def test_masks_touch_only_the_named_edges(self):
        visual, text = R.token_positions(IDS[0], IMAGE, 8)
        plain = R.build_mask(13, [], torch.float32, "cpu")
        self.assertTrue(torch.equal(torch.isinf(plain), torch.ones(13, 13).triu(1).bool()))
        edits, _ = R.condition_edits("boost:own:x8", Q, visual, text)
        diff = R.build_mask(13, edits, torch.float32, "cpu")
        changed = (diff != plain).nonzero().tolist()
        self.assertEqual(sorted(map(tuple, changed)), [(t, v) for t in (10, 11, 12) for v in (4, 5)])
        self.assertAlmostEqual(float(diff[10, 4]), math.log(8), places=5)
        edits, _ = R.condition_edits("isolate:own", Q, visual, text)
        iso = R.build_mask(13, edits, torch.float32, "cpu")
        self.assertTrue(torch.isinf(iso[12, 2]) and torch.isinf(iso[5, 3]) and iso[5, 4] == 0 and iso[12, 4] == 0)
        self.assertTrue((iso[:, :2][2:] == 0).all())  # prefix stays readable
        self.assertTrue(torch.isfinite(iso.diagonal()).all())  # every token can read itself

    def test_missing_cells_are_skipped(self):
        visual, text = R.token_positions(IDS[0], IMAGE, 8)
        self.assertIsNone(R.condition_edits("boost:other:x8", Q, visual, text)[0])

    def test_sham_equals_the_unmodified_model(self):
        backend = tiny()
        z = backend.model(IDS).logits[0, -1]
        want = float(torch.logsumexp(z[[1, 2]], 0) - torch.logsumexp(z[[3, 4]], 0))
        got = R.Restorer(backend).run({"input_ids": IDS}, Q, ["sham", "boost:own:x1", "boost:own:x8", "boost:other:x8"])
        self.assertNotIn("boost:other:x8", got)
        self.assertAlmostEqual(got["sham"][0], want, places=5)
        self.assertAlmostEqual(got["boost:own:x1"][0], want, places=5)
        self.assertNotAlmostEqual(got["boost:own:x8"][0], want, places=5)
        self.assertAlmostEqual(got["sham"][1][-1], want, places=4)  # the last lens entry is the answer
        self.assertEqual(len(backend.layers[0]._forward_pre_hooks), 0)

    def test_rows_do_not_interact_and_windows_are_respected(self):
        backend = tiny()
        names = ["sham", "boost:own@late:x8", "read_only:own", "no_mix:own", "isolate:own", "knockout:own"]
        joint = R.Restorer(backend).run({"input_ids": IDS}, Q, names)
        alone = R.Restorer(backend, max_tokens=1)
        for name in names:
            self.assertAlmostEqual(joint[name][0], alone.run({"input_ids": IDS}, Q, [name])[name][0], places=4)
        late = R.window_layers("late", 6).start
        self.assertEqual([round(x, 4) for x in joint["boost:own@late:x8"][1][:late]],
                         [round(x, 4) for x in joint["sham"][1][:late]])

    def test_isolation_ignores_the_other_visual_tokens(self):
        """Under ``isolate`` the answer must not depend on the content of any non-object visual token."""
        backend = tiny()
        runner = R.Restorer(backend)
        original = runner.lm_inputs

        def altered(batch):
            inputs = original(batch)
            embeds = inputs["inputs_embeds"].clone()
            embeds[0, [2, 3, 6, 7, 8, 9]] += 3.0  # every visual token except the object's (positions 4, 5)
            return {**inputs, "inputs_embeds": embeds}

        before = runner.run({"input_ids": IDS}, Q, ["sham", "read_only:own", "isolate:own"])
        runner.lm_inputs = altered
        after = runner.run({"input_ids": IDS}, Q, ["sham", "read_only:own", "isolate:own"])
        self.assertAlmostEqual(before["isolate:own"][0], after["isolate:own"][0], places=5)
        self.assertNotAlmostEqual(before["sham"][0], after["sham"][0], places=4)
        self.assertNotAlmostEqual(before["read_only:own"][0], after["read_only:own"][0], places=5)


class GenerationTest(unittest.TestCase):
    def test_vqa_scoring(self):
        from fcct.om_restore_gen import normalise, vqa_accuracy
        self.assertEqual(normalise("The Red."), "red")
        self.assertEqual(normalise("Two"), "2")
        self.assertEqual(normalise("11:10"), "11:10")
        self.assertEqual(vqa_accuracy("2", ["two"] * 10), 1.0)
        self.assertAlmostEqual(vqa_accuracy("red", ["red"] * 3 + ["blue"] * 7), 0.9)
        self.assertEqual(vqa_accuracy("green", ["red"] * 10), 0.0)

    def test_sham_generation_is_plain_greedy_decoding(self):
        from fcct.om_restore_gen import Generator
        backend = tiny()
        backend.model.generation_config = types.SimpleNamespace(eos_token_id=31)
        backend.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens: " ".join(map(str, ids))))
        lm = backend.model.model.language_model
        lm.get_input_embeddings = lambda: lm.embed_tokens
        ids, want = IDS.clone(), []
        with torch.no_grad():
            for _ in range(4):
                token = int(backend.model(ids).logits[0, -1].argmax())
                if token == 31:
                    break
                want.append(token)
                ids = torch.cat([ids, torch.tensor([[token]])], 1)
        self.assertNotIn(IMAGE, want)
        got = Generator(backend).generate({"input_ids": IDS}, Q, ["sham", "boost:own:x1", "isolate:own"], max_new=4)
        self.assertEqual(got["sham"], " ".join(map(str, want)))
        self.assertEqual(got["boost:own:x1"], got["sham"])


class ScoringTest(unittest.TestCase):
    def data(self):
        import numpy as np
        rng = np.random.default_rng(0)
        role = np.array(["miss"] * 100 + ["negative"] * 400)
        sham = np.concatenate([-rng.random(100) - 0.01, rng.normal(-3, 1.5, 400)])
        return {"f": 0.10, "role": role, "m": {"sham": sham, "shifted": sham + 5.0, "useful": sham + 5.0 * (role == "miss")}}

    def test_only_a_specific_gain_counts(self):
        """The unedited model recovers nothing; a bias toward "yes" recovers (almost) nothing; a real gain does."""
        import numpy as np
        sys.path.insert(0, str(ROOT / "scripts"))
        import om_restore_eval as E
        d, every = self.data(), np.arange(500)
        self.assertEqual(E.share(d, "sham", "miss", every), 0.0)
        self.assertLess(E.share(d, "shifted", "miss", every), 25.0)
        self.assertEqual(E.share(d, "useful", "miss", every), 100.0)
        self.assertAlmostEqual(E.ranking(d, "shifted", every), E.ranking(d, "sham", every), places=9)
        self.assertGreater(E.share(d, "sham", "miss", every, overall=True), 0.0)  # the flaw amendment 1 removes


class PlanTest(unittest.TestCase):
    def test_plans_are_consistent_and_disjoint(self):
        images = {}
        for path in sorted((ROOT / "outputs/omission/restore").glob("*/*_plan.json")):
            plan = json.loads(path.read_text(encoding="utf-8"))
            images.setdefault(plan["split"], set()).update(q["image_id"] for q in plan["questions"])
            for q in plan["questions"]:
                own = set(q["cells"])
                self.assertTrue(own and max(own) < q["total_tokens"])
                for name in ("shift_cells", "rand_cells"):
                    self.assertEqual(len(q[name]), len(own))
                    self.assertFalse(own & set(q[name]))
                self.assertFalse(own & set(q["other_cells"] or []))
                self.assertEqual(q["role"] == "miss", q["role"] != "negative" and q["saved_margin"] <= 0)
        if len(images) == 2:
            self.assertFalse(images["dev"] & images["test"])


class Idefics3Tests(unittest.TestCase):
    """The restoration path on a tiny random model of the Idefics3 family (CPU)."""

    def setUp(self):
        from types import SimpleNamespace
        from transformers import Idefics3Config, Idefics3ForConditionalGeneration
        torch.manual_seed(0)
        cfg = Idefics3Config(image_token_id=7, scale_factor=2, vision_config={
            "hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 56, "patch_size": 14},
            text_config={"model_type": "llama", "hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2,
                         "num_key_value_heads": 2, "vocab_size": 40, "pad_token_id": 0})
        model = Idefics3ForConditionalGeneration(cfg).eval()
        object.__setattr__(model.model, "language_model", model.model.text_model)
        self.backend = SimpleNamespace(model=model, layers=model.model.text_model.layers, yes_ids=[3], no_ids=[4])
        ids = [1, 9] + [7] * 4 + [9] + [7] * 4 + [9, 5, 6, 8]  # two frames of 4 tokens, text markers between them
        self.batch = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                      "pixel_values": torch.randn(1, 2, 3, 56, 56)}
        self.q = {"total_tokens": 8, "cells": [1, 5], "shift_cells": [2, 6], "rand_cells": [0, 7], "other_cells": None}

    def test_sham_is_the_plain_forward_and_boost_is_local(self):
        from fcct.om_restore import Restorer
        runner = Restorer(self.backend, 60)
        with torch.inference_mode():
            z = self.backend.model(**self.batch, use_cache=False).logits[0, -1]
        got = runner.run(self.batch, self.q, ["sham", "boost:own:x32", "boost:shift:x32", "boost:own:x1", "knockout:own", "boost:other:x2"])
        self.assertNotIn("boost:other:x2", got)
        self.assertAlmostEqual(got["sham"][0], float(z[3] - z[4]), places=4)
        self.assertAlmostEqual(got["boost:own:x1"][0], got["sham"][0], places=5)
        for name in ("boost:own:x32", "boost:shift:x32", "knockout:own"):
            self.assertGreater(abs(got[name][0] - got["sham"][0]), 1e-6)
        self.assertEqual(len(got["sham"][1]), 3)


if __name__ == "__main__":
    unittest.main()
