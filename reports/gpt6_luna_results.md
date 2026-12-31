# GPT-6 Luna: results (31 December 2026)

All numbers come from the saved answers of `gpt-6-luna` (OpenAI API, reasoning effort `low`). Nothing was estimated or filled in.
The scoring rules were committed to git before the first answer (`4a1bce1`, `da554d6`).

## In short

| Question | Answer | Rule |
|---|---|---|
| Does Luna miss small objects more often? | **Yes** | G1 holds |
| Does the surrounding image hide objects from Luna? | **No claim possible: a control failed** | G0 fails, so G2 fails |
| Is Luna good enough to check our labels? | **Yes, narrowly** | L0 holds |
| Do our main results survive when only labels Luna confirms are kept? | **Yes, in 4 of 4 models** | L2: A1 and A4 unchanged |

## What was run

| Stage | Answers | Invalid |
|---|---|---|
| Main questions (500 COCO images) | 3,000 of 3,000 | 0 |
| Follow-up on missed objects | 954 of 954 | 0 |
| Label check | 9,098 of 9,098 | 0 |

Cost: $0.57 at list prices. Every answer came from `gpt-6-luna`.

## 1. How well Luna answers "Is there a X in the image?"

| Measure | % [95% CI] |
|---|---|
| Accuracy | 88.4 [87.2, 89.5] |
| Present objects missed | 12.4 [10.8, 14.0] |
| Absent objects answered "yes" | 10.9 [9.3, 12.5] |

It misses 22.7% of the smallest fifth of objects and 9.8% of the rest: a gap of +12.8 points [+7.8, +18.1]. **G1 holds.**

## 2. Does the rest of the image hide the object?

Luna missed 186 objects. We could test 159; the other 27 are too large to place an equal window elsewhere in the image.

| Picture shown | "Yes" for the missed object | "Yes" for an absent object |
|---|---|---|
| Same image again | 14.5 [9.1, 20.1] | not asked |
| Rest of the image gray | 60.4 [52.3, 67.9] | **17.0 [11.3, 22.8]** |
| Gray, window elsewhere | 7.5 [3.8, 11.9] | not asked |
| Object window cut out and enlarged | 71.7 [64.5, 78.1] | 9.4 [5.0, 14.2] |

The gain from graying the rest is large: +45.9 points [+36.9, +54.6] over the same image again, and +52.8 [+43.9, +61.1] over a
window elsewhere. **But the rule fixed in advance allows at most 10% "yes" for absent objects, and Luna gave 17.0%.** The control
(G0) fails, so G2 fails, and the paper makes no claim from this test. The limit must not be changed now that the result is known.

## 3. Label check

Luna was asked about the objects of our main test without being told the label, the models or their answers.

**Is the checker good enough?** On crops it says "yes" to 94.5% of objects that are always hits (at least 90% needed) and to 9.3% of absent
objects (at most 10% allowed). It passes, but the second figure is close to the limit.

| Model | Misses confirmed | Hits confirmed | Absent confirmed | Misses kept |
|---|---|---|---|---|
| LLaVA-1.5-7B | 84.8% | 96.5% | 87.0% | 337 of 460 |
| Qwen2.5-VL-3B | 82.7% | 97.3% | 89.3% | 359 of 485 |
| Qwen2.5-VL-7B | 84.3% | 98.3% | 87.5% | 350 of 483 |
| InternVL3-8B | 60.8% | 96.2% | 89.0% | 111 of 209 |

A label that is not confirmed can be a COCO error **or** a Luna error. We cannot tell which, so these are not label-error rates.

**Main results on the confirmed pairs only** (gain in points over the same edit applied elsewhere in the image):

| Model | A1, all pairs | A1, confirmed | A4, all pairs | A4, confirmed |
|---|---|---|---|---|
| LLaVA-1.5-7B | +39.1 [+30.6, +44.2] | +38.0 [+25.8, +44.4] | +22.6 [+17.1, +27.5] | +21.4 [+13.9, +27.4] |
| Qwen2.5-VL-3B | +38.8 [+28.1, +45.3] | +45.4 [+32.8, +52.9] | +37.1 [+27.9, +42.2] | +36.5 [+29.3, +47.0] |
| Qwen2.5-VL-7B | +40.4 [+31.4, +53.8] | +43.1 [+32.2, +63.2] | +39.8 [+26.2, +48.2] | +39.1 [+15.8, +51.4] |
| InternVL3-8B | +46.4 [+31.5, +59.3] | +62.2 [+43.0, +72.7] | +46.4 [+37.3, +56.7] | +63.1 [+50.0, +74.4] |

A1 (boosting attention to the object) and A4 (isolating it) hold in 4 of 4 models, as before. The scores on all pairs stay the primary ones.

**Does Luna see what the open models missed?** In the full image it says "yes" to 57.2% (LLaVA-1.5), 50.3% (Qwen 3B), 53.8% (Qwen 7B) and 22.0%
(InternVL3) of their misses.

## Limits

- The API shows only answers. These tests say nothing about what Luna encodes internally.
- Luna is OpenAI's low-cost model, not its strongest.
- COCO images may be in Luna's training data.
- The label check ran after the restoration scores were known, though its rules were committed before them.
- InternVL3-8B still narrowly fails our fidelity rule (V0), so its results are supportive only.

## How it was checked

- `scripts/om_frontier_verify.py`, a second scorer that shares no code with the first, reproduces the scores: 58 of 58 checks agree. Its intervals
  for A1 and A4 on confirmed pairs were not recomputed, only the gains.
- On a first pass 9 of the 20 confirmed-pair gains differed, all by less than 2 points. The cause was where the cut-off sits between two neighbouring
  scores. With the paper's convention they agree exactly; no verdict depends on it.
- Not part of the results: 8 timing calls whose answers were discarded unread, and calls refused before credit was added.

## Files

- Answers and scores: `outputs/omission/frontier/gpt-6-luna/` (**not in git**; keep a backup)
- Rules: `docs/superpowers/specs/2026-12-31-frontier-model.md`, `2026-12-29-luna-label-audit.md`
- Paper: appendix "A closed model, and a blind check of the labels", with one sentence in Section 4, two in Limitations, and the AI disclosure
