# GPT-6 Luna against the open models on every test set (rules C0–C4)

Written on 2026-12-31, before any answer of this run. Requested by the authors. Already known: Luna's results on `fresh4`, its
label audit on part of `fresh`/`fresh2` (`2026-12-31-frontier-model.md`), and the open models' scores on all sets.

**Sets** (every test set of the paper; probe-training, development and swapped-image sets are left out)

| Name | Questions | Labels |
|---|---|---|
| POPE | unique image-question pairs | RePOPE (primary); original labels on all 9,000 rows (secondary) |
| COCO | `fresh` + `fresh2` + `fresh4`, 15,000 on 2,500 images | COCO |
| DASH-B | 2,682 | DASH-B |
| AMBER-exist | 5,966 | AMBER annotations |
| AMBER-attr/rel | 3,000 attribute, number, action and relation questions | AMBER |
| VQA v2 | 1,000 open and counting questions, scored on those all four main models answered | ten annotators |

**Models.** Main: LLaVA-1.5-7B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-8B, default configuration, saved answers, not rerun. Additional:
SmolVLM and Idefics3-8B on the five yes/no sets; their missing answers are computed locally with the existing runner.

**Prompt.** Luna gets the text the open models got: the question plus " Please answer this question with one word." (VQA: " Answer the
question using a single word or phrase."). Effort `low`, detail `high`. Yes/no answers are restricted to yes or no, as the open models are scored on
yes against no (margin > 0 is yes); VQA answers are free text. `fresh4` is asked again with this wording; the earlier run keeps its own rules and
serves as a wording check.

**Rules** (paired, image-clustered bootstrap, 2,000 draws, seed 17)
- **C0** a set is scored only when complete; an invalid answer counts as wrong and is reported.
- **C1 (primary)** accuracy of Luna minus each model on the same questions. "Better" or "worse" needs Holm-adjusted p < 0.05, else "no clear
  difference". Holm over the 24 main comparisons, and separately over the 10 additional ones.
- **C2 (general wording)** "more accurate than the open models" only if Luna is better than all four main models on at least 4 of 6 sets and worse
  than none of them on any. Otherwise results are given per set.
- **C3** miss rate of the smallest fifth of present objects, on POPE and COCO: Luna minus each model.
- **C4** recall at equal false-yes rate: each open model's threshold is moved to Luna's false-yes rate on that set, inside every resample.
C3 and C4 are descriptive. All results are reported whichever way they fall.

**Limits known now.** COCO and VQA images may be in any model's training data. Luna's size, resolution handling and training are not public, so
a difference has no known cause. Luna is not OpenAI's strongest model. The main models of 7–8B run in int8.

## Amendment 1 (2026-12-31, after Luna's answers; total accuracy, miss and false-yes rates per set had been seen, no comparison and no C3 value)

74 of the 1,203 RePOPE positives have no COCO box and so no size. For C3 the smallest fifth on POPE is taken over the 1,129 with a box, as in
the paper's own analysis (`om_analyze.py`). C1, C2 and C4 are unchanged.

## Amendment 2 (2026-12-31, after the main comparison had been seen)

At the authors' request the two additional models, SmolVLM and Idefics3-8B, are dropped; their local runs were stopped. Known at that point:
Luna against the four main models on every set, and against the two additional models on POPE only, the one set they had completed (accuracy
92.5% for SmolVLM and 93.2% for Idefics3-8B against Luna's 92.5%, no clear difference). No other result of theirs was computed. The 24 main
comparisons and their Holm correction are a separate family and do not change.
Added after the scores, descriptive: how many open VQA answers of Luna that score zero share a word with an annotator's answer.
