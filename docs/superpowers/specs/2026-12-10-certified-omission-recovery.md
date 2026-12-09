# Certified Omission Recovery (COR): pipeline and pre-registration

Date: 2026-12-10. Branch `omission`. Written and committed before any caption, inventory or score exists for the
test sets named here (`fresh2`, AMBER). Problem A (why VLMs omit objects) is settled by the existing paper; this
document is Problem B (how to reduce omission) in its final form.

## Claim to be tested

Omission is not one problem. Problem A identified three mechanisms with measurable signatures:

| Mechanism | Signature | Evidence that can recover it |
|---|---|---|
| known but not said | the model answers "yes" when asked, but the caption does not mention the object | ask: the answer margin A |
| seen but lost at read-out | the hidden-state probe Q fires, the answer does not (small objects) | probe: Q |
| never encoded | too few visual tokens on the object (coverage law; LLaVA's centre crop) | look again: inventory on a richer view |

COR edits a model's own caption so that it recovers as many omitted objects as possible while the expected
number of hallucinated objects per caption is **provably** bounded (finite-sample, distribution-free), routing
each candidate object to the evidence its mechanism needs, under a compute budget. Prior certified methods for
VLMs (ConfLVLM; BCEA) bound hallucination by removing or abstaining, which lowers recall. COR is, to our
knowledge, the first to maximise recall under such a certificate.

## Pipeline (per image, per model, default configuration)

1. **Caption** `c`: greedy, "Please describe this image in detail.", 256 new tokens (`om_captions.py`).
2. **Base inventory** (`om_inventory.py`): for every category `j` of the vocabulary (COCO: 80; AMBER: its 340
   objects), the question "Is there a/an {j} in the image? Please answer this question with one word." on a copy
   of the image's prefix KV cache: answer margin `A_j` and read-out probe score `Q_j` (Q as refitted in the
   2026-12-08 test; it is applied unchanged to the AMBER vocabulary).
3. **Routing** (fixed rule, no learning): the categories mentioned by the caption, plus the 16 unmentioned
   categories with the highest `A_j`, form the routed set `R`.
4. **Look again** (`om_inventory.py --view rich`, for `R` only): the same questions on the model's rich view,
   the one Problem A showed adds tokens per object: LLaVA-1.5 padded square plus its four quadrant tiles (score =
   max over the five views; this also restores objects the centre crop removes); Qwen2.5-VL at 2× resolution;
   InternVL3-8B with the image upsampled 4× and its tile cap raised from 12 to 24 (24 tiles plus thumbnail,
   ~6,400 visual tokens instead of ~1,800; checked before any run: 2× resolution alone leaves InternVL's tiling of
   COCO-sized images unchanged). Gives `A^r_j`, `Q^r_j`.
5. **Image-level compute budget**: an image is escalated (its rich scores used) if its routing value
   `g = Σ_{j∈R, unmentioned} σ(A_j)(1 − σ(A_j))` is in the top `β` fraction (calibrated on design data as a
   quantile; `β ∈ {0, 0.25, 0.5, 1}`, primary `β = 0.5`). Rich inventories are computed for all images so that
   every budget is evaluated on the same data; cost is reported in visual tokens.
6. **Fusion** (fitted once on the design set, then frozen): logistic regression of presence on `(A, Q)` for
   non-escalated categories and on `(A, Q, A^r, Q^r)` for escalated ones, giving a posterior `p_j`.
7. **Edit** with one parameter `λ` along a path of thresholds `(τ_prune(λ), τ_add(λ))`, both non-decreasing in
   `λ` with `τ_prune ≤ τ_add`: drop every caption sentence (split at `.`, `!`, `?` + whitespace and at line breaks)
   that mentions an object with `p < τ_prune`; append "There is also a/an {j} in the image." for every category
   the kept text does not mention with `p > τ_add`, in decreasing `p`. The path is the recall-optimal frontier on
   the design set (for each hallucination budget on a fine grid, the pair maximising recall), made monotone by a
   running maximum. Raising `λ` can only remove mentions, so every loss below is non-increasing in `λ`.
8. **Certificate** (conformal risk control, Angelopoulos et al. 2024): on the calibration set (n images),
   `λ̂ = inf{λ : (n·R̂_n(λ) + B)/(n + 1) ≤ 0}` for the bounded loss of each operating point
   (B = 20 = its upper bound; losses clipped to [−20, 20]):
   - **equal**: `L = H(edited) − H(caption)`, where H counts hallucinated object mentions. Certificate:
     E[H(edited)] ≤ E[H(caption)], no more hallucinated objects than the model's own caption.
   - **half**: `L = H(edited) − ½·H(caption)`. Certificate: E[H(edited)] ≤ ½·E[H(caption)].
   The guarantee holds in expectation over exchangeable calibration and test images.

## Data

| Role | COCO | AMBER (open vocabulary, 340 objects) |
|---|---|---|
| design (path, fusion, routing quantile) | 500 POPE test images | 250 images |
| calibration (λ̂) | 1,000 `fresh` images (seed 31) | 377 images |
| test | **1,000 `fresh2` images** (seed 37, `om_data_fresh2.py`), disjoint from all other sets | **377 images** |

AMBER generative images are split by `random.Random(41)` into the three roles before anything is run on them.
COCO ground truth: CHAIR protocol of `om_captions_eval.py` (hallucination: segmentation categories plus reference
captions; recall: segmentation categories). AMBER ground truth and metrics: AMBER's own scorer, ported unchanged
(`truth`, `hallu`, association and safe words, spaCy similarity 0.8): CHAIR, Cover (recall), Hal, Cog.

## Methods compared on the test sets (all from the same captions; certified ones at the same λ̂ rule)

- Caption (no edit).
- **Certified filter** (ConfLVLM-style): prune only (`τ_add = ∞`), certified with the same loss.
- **Certified ask** (Amendment 1 of 2026-12-10): add and prune with `(A)` only, no Q, no rich view.
- **COR, base**: `(A, Q)` fusion, `β = 0`.
- **COR**: `(A, Q)` + look again, `β = 0.5` (primary); `β ∈ {0.25, 1}` reported.
- **Completeness prompt**: caption with "Describe every object you can see in this image in detail." (no
  certificate; shows what prompting alone does).
- Reported, not claimed: a fluent rewrite of COR's output by the model itself on 300 test images, re-filtered.

## Decision rules (test sets, per model; image-clustered bootstrap, 2,000 resamples, seed 17)

- **G (certificate valid).** Over 500 random re-splits of calibration ∪ test (COCO) into equal halves, the mean
  realised test loss of COR at each operating point is ≤ 0 + 0.02. Reported with the single fresh2 realisation.
- **P1 (recovery under the certificate).** COR (equal) object recall − caption recall ≥ +5.0 points, CI lower
  bound > 0. Claimed if in ≥ 3 of 4 models on fresh2, and separately on AMBER (Cover).
- **P2 (fewer omissions and fewer hallucinations).** COR (half): recall change CI lower bound > 0 and
  hallucinated objects per caption change CI upper bound < 0. Claimed if in ≥ 3 of 4 models.
- **P3 (recovery, not filtering).** COR recall − certified-filter recall > 0 (CI lower bound > 0) at the equal
  operating point, ≥ 3 of 4 models.
- **P4 (looking again recovers what asking cannot).** COR (β = 0.5) recall − COR base recall > 0 (CI lower bound
  > 0) at the equal operating point. Claimed if in ≥ 2 of 4 models.
- **P5 (the diagnosis predicts the route; descriptive).** Each recovered object is attributed to the evidence
  that admitted it (ask: σ-fusion of A alone exceeds τ_add; probe: only with Q; look again: only with rich
  scores). Prediction: the look-again share is largest for LLaVA-1.5 (centre crop and fixed 336 px input), and the
  ask share is largest for Qwen2.5-VL and InternVL3-8B (Amendment 1 calibration).

## Expected outcome (stated before running)

P1 and P2 in the two Qwen models and InternVL3-8B (calibration of 2026-12-10: +15 to +19 recall at equal
CHAIR_i), with LLaVA-1.5 likely failing P1 without looking again. P3 in all four. P4 is uncertain: our earlier
uncertainty-gated escalation (EBR) failed because more pixels also add false "yes" answers; here each addition must
pass the certified threshold, so we predict P4 for LLaVA-1.5 (padded view restores cropped objects) and possibly
InternVL3-8B, not for Qwen2.5-VL. On AMBER, whose vocabulary includes stuff classes (sky, grass, wall) that the
probe never saw, gains may be smaller.

## Limitations fixed in advance

- Added sentences are templated; the fluent rewrite is reported on a subset only.
- The certificate bounds the expected number of hallucinated objects, not a per-image probability.
- COCO hallucination labels miss real objects; a correct addition of an unannotated object counts as a
  hallucination, which works against COR.
- Q was trained on COCO questions; on AMBER it is used out of distribution.
- Decoding baselines (e.g., VCD, OPERA) and external-tool correctors (Woodpecker, ScaleCap) are not reproduced;
  they are discussed, and the certified filter stands in for certified post-hoc correction.

## Deviation log

1. **2026-12-10, implementation bug fixed after a first test-set look (Qwen2.5-VL-3B only, methods without the
   rich view).** `om_cor.py`'s frontier did not enforce step 7's `τ_prune ≤ τ_add`: the first run chose
   `(τ_prune, τ_add) = (0.975, 0.309)` for certified ask, deleting most caption sentences. The constraint is now
   enforced (each prune threshold only pairs with add thresholds at or above it); nothing else changed. The first
   run's numbers (ask/equal recall 83.2, H/caption 0.88 vs 0.72) are recorded here and superseded. The same run
   showed the equal-point test loss above zero (+0.15 to +0.18 H/caption); diagnosis before any change: fresh2's
   captions hallucinate less than fresh's (0.72 vs 0.81 H/caption) and fresh2 has more high-posterior unmentioned
   categories (1.64 vs 1.49 per image above p = 0.35) at the same precision per posterior bin; the two inventory
   scripts build identical inputs. Reported as is; validity is judged by G as pre-registered.
