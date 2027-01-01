# VPFC as a baseline for the self-located boost (rules V0-V4)

Written on 2026-12-30 while the self-located boost was still running on its test set. Its per-question margins for three models are on disk;
no test score of it has been computed or read. VPFC: Si et al., "Two Causes, Not One", arXiv 2509.00371 (preprint).

## Question

VPFC also raises attention to a region found without a box, to reduce omissions. On the same images and at the same false-positive rate, does the
self-located boost recover more missed objects than VPFC does?

## Reimplementation (from the text; we found no code)

1. Attention of the last prompt token to every visual token, per layer and head, on the unedited input.
2. Heads: the paper builds on localization heads and selects 25%, without a formula. **Our choice:** among the half of all heads with the most
   attention to the image, those with the lowest entropy of attention over visual tokens, as many as 25% of all heads. Chosen per question.
3. Map = mean over these heads. High-attention tokens = top 25%. Region = as many tokens, nearest (Chebyshev distance in pixels, hence a square) to
   their centroid. InternVL's tiles and thumbnail share one image frame.
4. Steering (eq. 4-5): delta = head outputs with attention to the region raised by the factor 1.05, minus the unedited ones; then alpha x delta is added to the
   selected heads. **Our choice:** the raised attention and the steering act on all text tokens after the image, as in our boost.

Variants: `steer` (steps 1-4), alpha in {2, 4, 6, 16}, 4 being the published value; `region` (our direct boost on VPFC's region), alpha in {4, 16, 64}.

## Data and choice

Dev and test questions, plans and hashes of `2026-12-29-self-located-boost.md`. On dev, each model gets its own best `steer` alpha and score type
(boosted, or mean with the unedited margin) at matched FPR: **tuned VPFC**. The self-located boost had to share its map, share and score type over models, so this
favours VPFC. **Published VPFC** (alpha 4, boosted) is reported beside it. `region` is tuned the same way and is descriptive.

## Rules (paired, image-clustered bootstrap, 2,000 resamples, seed 17, thresholds recomputed; Holm over models)

- **V0**: sham reproduces the plain margin as in L0.
- **V1 (primary)**: recall at the unedited model's FPR, self-located boost minus tuned VPFC. Better: CI > 0. Worse: CI < 0.
- **V2**: tuned VPFC minus unedited, CI > 0.
- **V3 (descriptive)**: at margin 0, share of misses turned to "yes" by published VPFC and share of correct "no" turned to "yes".
- **V4 (descriptive)**: share of VPFC's region on the object, against chance.

## Wording fixed now

- V1 better in at least 3 of 4: "recovers more than our reimplementation of VPFC at equal false-positive rate". Worse in at least 3: the paper says VPFC is
  better. Anything else: "no clear difference in general", with the numbers per model.
- Always "our reimplementation". The run is made and reported whatever the result of L1.
- This does not bear on A1, which uses the box and tests where evidence is, not a method.
