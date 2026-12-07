# Pre-registration: read-out loss on small objects, tested on fresh data

Date: 2026-12-08. Branch `omission`. Written and committed before any score on the fresh set exists.

## Why

On POPE (RePOPE labels), a post-hoc analysis found that the read-back last-token probe Q beats the model's own
yes/no answer O when only the smallest objects count as positives (Q − O, smallest area fifth vs all negatives:
LLaVA +1.87, Qwen2.5-VL-3B +2.02, Qwen2.5-VL-7B +1.50, InternVL3-8B +0.03 AUROC points). For LLaVA the gain
survives a within-category comparison (+2.91 [+0.59, +5.72]), so it is not only a category prior. This was found
after looking at the test set. It is therefore a hypothesis, and this document fixes how it is tested on data no
analysis has touched.

Hypothesis: for small objects, evidence reaches the last token's hidden state but the answer reads it out badly
("read-out loss"). If so, Q used as the answer ("probe read-out") should recover small objects at no cost in
false "yes" answers.

## Fresh data (scripts/om_data_fresh.py)

- 1,000 COCO val2014 images with ≥ 3 annotated categories, drawn with `random.Random(31)`, disjoint from POPE
  test, dev, probe_train and probe_train_x.
- POPE-style questions as for probe_train (`pope_style_questions`, 3 positives per image, each with a random,
  popular or adversarial negative): 6,000 questions, all unique.
- Labels: COCO annotations (RePOPE does not cover these images). Label noise affects O and Q alike.
- Object area: the sum of the category's non-crowd box areas over the image area (as `object_areas.json`).

## Scores (no refitting, no new hyperparameters)

- O: the answer margin, logit(yes) − logit(no) of the first answer token (uncached forward, `readback_extract.py`).
- Q: the read-back linear probe on the last token's hidden state at the dev-selected layer, trained on probe_train
  with the dev-selected L2. It is refitted from the saved probe_train features with the same code, and the refit
  must reproduce the saved POPE test scores (`test_scores.npz`, max |Δ| ≤ 1e-3) before the fresh set is scored.
- Models: LLaVA-1.5-7B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-8B, in their read-back configurations.

## Subsets

- small: positives in the smallest area fifth of the fresh positives (edges from the fresh positives), against all
  negatives.
- all: every fresh question.

All CIs: 95% percentile, image-clustered bootstrap, 2,000 resamples, seed 17.
Within-category AUROC: counts only (positive, negative) pairs that ask about the same category
(`scripts/om_prior_check.py`).

## Rules (per model)

- **F1, read-out loss on small objects.** Within-category AUROC(Q) − AUROC(O) on *small* ≥ 1.0 point and CI lower
  bound > 0. The pooled AUROC difference is reported next to it.
- **F2, probe read-out recovers small objects.** τ_Q is set on dev so that Q's dev false-positive rate equals O's
  dev false-positive rate at O > 0. On the fresh set: recall of small positives under Q > τ_Q minus recall under
  O > 0 ≥ 3.0 points with CI lower bound > 0, and the false-positive rate (all negatives) rises by at most 1.0 point
  (point estimate).
- **F3, no overall harm.** Within-category AUROC(Q) − AUROC(O) on *all*: CI lower bound > −0.5.

Claims in the paper:
- "Read-out loss on small objects" is claimed for each model where F1 holds, and as a general finding only if F1
  holds in at least 3 of 4 models.
- The probe read-out is claimed as a method for each model where F2 and F3 both hold.
- Expected from POPE: F1 for LLaVA, Qwen-3B and Qwen-7B, not for InternVL. Any other outcome is reported as it
  falls.

No rule, subset, threshold or model is changed after the fresh scores exist. Further analyses of the fresh set are
labelled post hoc.

## Addendum (2026-12-08, before any fresh score exists): the encoder test

Written after the post-hoc POPE result that a non-linear encoder probe beats LLaVA-1.5's answer. At that time
the fresh-set last-token features of LLaVA-1.5 (and part of Qwen2.5-VL-3B's) had been extracted to disk by the
queued pipeline, including the answer margins, but no score, AUROC or other statistic had been computed from them
or inspected.

- **Score E_mlp:** the non-linear multi-instance encoder probe of `scripts/om_mlp_probe.py`, exactly as selected on
  dev (80-label supervision, 6,000 probe-train images), for LLaVA-1.5-7B, Qwen2.5-VL-3B and Qwen2.5-VL-7B. Its
  network is saved at selection and applied unchanged to the fresh set's encoder tokens (E captured with
  `om_run.py --splits fresh --stages E`). Its test scores must be reproduced from the saved network before
  the fresh set is scored.
- **F4, encoder evidence the answer loses on small objects.** Within-category AUROC(E_mlp) − AUROC(O) on *small*
  ≥ 1.0 point with CI lower bound > 0.
- **F5, the same over all questions.** Within-category AUROC(E_mlp) − AUROC(O) on *all* ≥ 1.0 with CI lower bound
  > 0 (the R1 margin).
- Expected from POPE: F4 for LLaVA-1.5; F5 for none. Qwen results were not known when this was written.

F1–F3 and their claims are unchanged. A claim that a model's encoder holds presence evidence its answer loses is
made for each model where F4 (small objects) or F5 (all) holds.
