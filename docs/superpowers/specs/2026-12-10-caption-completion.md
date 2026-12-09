# Pre-registration: reducing omission in free captions with the hidden-state read-out

Date: 2026-12-10. Branch `omission`. Written and committed before any completed caption, on any image set, has
been scored. At the time of writing, the 80-category inventories for the POPE images were being computed and no
fresh caption existed.

## Why

The paper answers why VLMs omit objects (Problem A) and reduces omission for yes/no presence questions with the
probe read-out (Problem B, pre-registered test of 2026-12-08). Most omission happens in free generation, where no
object is named, and there we have no tested remedy. This document fixes how the read-out is tested there.

Hypothesis: objects a caption leaves out are often present in the model's hidden state. A caption completed with
the categories that the read-out probe Q finds, at a threshold chosen so that the caption's object hallucination
rate does not rise, mentions more of the annotated objects. And Q, which recovers what the read-out drops, does so
better than asking the model itself (its yes/no answer).

## Method: probe completion

For each image and model (default configuration):

1. Caption: greedy, "Please describe this image in detail.", 256 new tokens (`om_captions.py`, unchanged).
2. Inventory (`om_inventory.py`): for each of the 80 COCO categories, the question
   "Is there a/an {category} in the image? Please answer this question with one word." is run on the image. The
   image and the shared prompt head are encoded once; the 80 question tails run on copies of the prefix KV cache.
   Per category this gives
   - Q: the read-back linear probe at its dev-selected layer, refitted exactly as in the 2026-12-08 test (must
     reproduce the saved POPE test scores, max |Δ| ≤ 1e-3);
   - A: the answer margin, logit-sum-exp(yes) − logit-sum-exp(no) at the last prompt token.
   The cached pass is validated against the full-forward features stored for the questions each split already asks.
3. Candidates: the categories whose CHAIR node the caption does not mention (CHAIR parser of `fcct/om_chair.py`).
4. Completion with scorer S ∈ {Q, A}: append one sentence "There is also a/an {category} in the image." per
   candidate with S > τ_S, in decreasing order of S. (All 80 sentences round-trip through the CHAIR parser to
   exactly their category.)

Threshold τ_S (one per model and scorer, no other free parameter): on the calibration set, the value that maximises
object recall subject to CHAIR_i(completed) ≤ CHAIR_i(caption). Rationale: adding an object that is present with
probability p leaves CHAIR_i unchanged or lower exactly when p ≥ 1 − CHAIR_i, so ranking candidates by S and
adding down to the lowest feasible threshold is the recall-maximising policy under this constraint. τ_S is placed
halfway between the last added and the first rejected calibration score.

Calibration set: the 500 POPE test images, whose default-configuration captions already exist. No completion has
been scored on them. Q was trained on probe_train and selected on dev; neither overlaps the calibration or test
images.

Secondary scorer (reported, not claimed): S = Q+A, a two-feature logistic regression of presence on (Q, A) fitted
on the dev questions (`val.jsonl`, read-back dev features), thresholded by the same rule.

## Test set

The 1,000 fresh images of 2026-12-08 (`data/fcct/fresh.jsonl`, seed 31), disjoint from POPE, dev, probe_train and
probe_train_x. Captions for them are generated after this document is committed.

## Metrics (CHAIR protocol of `om_captions_eval.py`)

- Object recall: share of (image, segmentation category) pairs whose CHAIR node the caption mentions.
- CHAIR_i: hallucinated object mentions / all object mentions; CHAIR_s: share of captions with a hallucination.
  Ground truth: segmentation categories plus objects named in the five reference captions.
- Reported in addition: hallucinated objects per caption, objects added per caption, precision of added objects,
  recall of small objects (smallest area fifth of the fresh (image, category) pairs, area as in 2026-12-08).
- CIs: 95% percentile bootstrap over images, 2,000 resamples, seed 17, paired.

## Decision rules (fresh set, per model)

- **C1 (omission reduced without more hallucination).** Q-completion minus caption: object recall ≥ +2.0 points with
  CI lower bound > 0, and CHAIR_i change ≤ +0.5 points with CI upper bound < +1.0.
  We claim that probe completion reduces caption omission if C1 holds in at least 3 of the 4 models.
- **C2 (the hidden state beats the model's own answer).** Object recall of Q-completion minus A-completion > 0 with
  CI lower bound > 0. We claim that the hidden state is the better verifier if C2 holds in at least 3 of 4 models.
  Because the two can end at different CHAIR_i on the fresh set, we also report, descriptively, recall at the
  caption's own CHAIR_i along each scorer's threshold curve on the fresh set.

If C1 fails, the paper says that probe completion does not reduce omission in captions under this protocol, and
Problem B stays open for free generation.

## Expected outcome (stated before running)

Uncertain. On fresh yes/no questions Q recovered 5–24 points of small-object recall at the answer's false-positive
rate, so we expect C1 in the models where captions omit many annotated objects. We do not have a prediction for C2:
in captions most omitted objects are not small, and the answer may verify large objects as well as Q.

## Limitations fixed in advance

- The completion is a templated sentence, not a fluent rewrite. It measures whether the missing objects can be
  recovered at no hallucination cost, not caption fluency.
- Only the 80 COCO categories can be recovered, and the 80 inventory questions cost one image pass plus 80 short
  cached tails per image.
- Labels are COCO's; missing annotations count Q's correct additions as hallucinations, which works against C1.
- For the int8 models (Qwen2.5-VL-7B, InternVL3-8B) the cached tails differ from a full forward pass by int8
  rounding (median |ΔQ| ≈ 0.1–0.2 on the first images); calibration and test use the same cached procedure.
