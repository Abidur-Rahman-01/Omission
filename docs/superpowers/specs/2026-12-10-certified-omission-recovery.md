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

## Amendment 2 (2026-12-11): COR-2, certified object-set selection

**Written after** v1's results on Qwen2.5-VL-3B / fresh2 (all v1 methods) and development runs on design data
(POPE) and on fresh split into halves (calibration = first 500, test = last 500). **Written before** any COR-2 output
on a test role, any AMBER result, any fresh2 result for Qwen2.5-VL-7B, InternVL3-8B or LLaVA-1.5, and any fresh3
output. v1 and its tests P1-P5/G stay as pre-registered and are reported as such.

**Idea.** A caption's object list is a selection from the vocabulary: CHAIR_i is its false-discovery proportion, object
recall its power. Two events matter per category j: *credit* (mentioning j earns recall: COCO segmentation; AMBER
covers a truth object) and *hallucination* (j absent from the CHAIR / AMBER ground truth). They differ for objects the
caption already mentions (development: mentioned objects with p(not hallucinated) 0.1-0.35 earn credit 4% of the
time), and the scorers count every mention. With credit probability pi_j and expected hallucination cost
eta_j = (1 - p_ok,j) x (mentions of j, 1 if unmentioned), maximising expected credit under an expected-hallucination
budget is a fractional knapsack whose Lagrangian solution is one threshold on pi_j / eta_j over all categories,
mentioned or not. The selected sets are nested in the multiplier, so the conformal-risk-control loss is monotone.

**Method (`scripts/om_cor2.py`).**
1. Two logistic heads (credit, ok) fitted on design data over eligible (image, category) pairs. Features: A,
   mentioned m, A*m, Q, Q*m, the category's smoothed design logit-rate and its product with m, log mention count * m,
   relative position of the first mention * m. A rich head adds rich A, Q and rich A * m, fitted on routed pairs;
   it replaces the base heads' output for routed pairs of escalated images (beta as in v1; primary beta = 0.5).
   Methods: `ask2` (no Q, no rich), `cor2_base` (no rich), `cor2_b{0.25,0.5,1}`.
2. Score s_j = pi_j / max(eta_j, 1e-6); path = 400 quantiles of design scores above 0.01, plus infinity.
3. Object-level realisation at multiplier mu: S = {j eligible : s_j >= mu}; keep a caption sentence iff every
   eligible category it mentions is in S; append "There is also a/an {j} in the image." for every j in S the kept
   text does not mention, in decreasing s.
4. CRC on the calibration role, losses equal and half as in v1, B = 20.
5. Fluent realisation (`scripts/om_cor_rewrite.py`, reported, no test): the model rewrites the equal-point certified
   caption; the verifier keeps a rewrite sentence only if no category exceeds its certified mention count or lies
   outside the certified set, then appends templates for missing certified categories.

**Test roles.** COCO: fresh2 for Qwen2.5-VL-7B, InternVL3-8B, LLaVA-1.5; **fresh3** (`scripts/om_data_fresh3.py`,
Random(53), 1,000 images disjoint from POPE, dev, fresh, fresh2, probe sets) for Qwen2.5-VL-3B, whose fresh2 numbers
are reported as secondary. AMBER: the test split of Amendment-free v1 (Random(41), 377 images).

**Tests** (COCO; repeated on AMBER with Cover as recall and AMBER's hallucination count, reported separately):
- **V1** COR-2 (beta 0.5) minus v1 COR (beta 0.5), recall at the half point: bootstrap CI lower bound > 0 in >= 3/4 models.
- **V2** COR-2 equal point: recall gain >= +5 with CI lo > 0; half point: recall CI lo > 0 and H/caption CI hi < 0;
  each in >= 3/4 models.
- **V3** validity: mean realised loss over 500 random halvings of calibration + test <= 0.02 at both points, >= 3/4.
- **V4** look-again where Problem A predicts it: small-object recall (COCO, bottom-20% box area per test set),
  cor2_b0.5 minus cor2_base at the equal point, CI lo > 0 in >= 2/4 models.

**Development record (Qwen2.5-VL-3B, fresh halves; not a test).** Recall at matched H/caption, v1 frontier vs COR-2:
without the context features equal within 0.5 points at every budget; with them +1.8 to +3.5. Ablation: category
prior alone +1.4 to +1.8, mention count/position alone -0.3 to +0.5. Certified: COR-2 minus v1 +2.0 [+1.2, +2.9] equal,
+3.0 [+2.0, +4.0] half; look-again small-object recall +3.5 [+1.6, +5.7]; validity -0.046 / -0.045.

## Amendment 3 (2026-12-12): certified CHAIR_i operating point

**Motivation and what had been seen.** Written after COR-2's AMBER result for Qwen2.5-VL-3B (equal and half points
only): at equal hallucination *count* AMBER's CHAIR rose from 6.9 to 10.2, because pruning long sentences removes
many mentions while templates add few; v1 on COCO fresh2 showed the same (CHAIR_i 7.3 to 8.4). The standard metrics
are ratios, so the certificate should bound the ratio. Written **before** any COR-2 output on fresh3, on fresh2 for
the other three models, on AMBER for the other three models, and before any CHAIR_i-point output on AMBER. Qwen's
AMBER CHAIR_i-point result is reported but flagged as the motivating data, not a test.

**Method** (`scripts/om_cor2.py`, operating point `chair`). alpha = corpus CHAIR_i of the calibration captions
(sum of hallucinated mentions / sum of mentions). Corpus CHAIR_i <= alpha in the population is E[H - alpha M] <= 0.
Item cost becomes eta_j - alpha n_j (n_j = mentions the item contributes); items of cost <= 0 are always kept, the
rest are selected by pi_j / cost >= mu, so the sets stay nested. The per-image loss H - alpha M is not monotone in
mu; CRC is applied to its running maximum from the strict end of the path (monotone, and an upper bound), B = 20.
Validity re-splits use the same monotonised loss.

**Test V5** (COCO; AMBER reported separately, Qwen's AMBER excluded): at the CHAIR_i point of COR-2 (beta 0.5),
recall gain >= +5 with CI lo > 0 and mean realised (monotonised) loss over 500 re-splits <= 0.02, in >= 3/4 models.
CHAIR_i change and its CI are reported.

**Development record (Qwen2.5-VL-3B, fresh halves).** CHAIR_i point: recall +22.2 [+20.2, +24.1], CHAIR_i 6.60 vs
7.83 (-1.22 [-2.18, -0.28]), validity -0.047.

**Deviation 2 (2026-12-12, after the Qwen-3B AMBER rewrite output was seen).** The rewrite verifier
(`om_cor_rewrite.verify`) counted only routed (eligible) categories, and on AMBER it counted categories rather than
the noun occurrences that AMBER scores. One AMBER noun maps to several categories through relation.json, so the
verifier appended templates for categories the certified caption never named. On Qwen-3B AMBER, the verified
rewrite had H/caption 4.94 against 0.95 certified (H <= certified on 29% of images). That breaks the stated guarantee,
and the spec text ("no category exceeds its certified mention count") never restricted the check to eligible
categories. Fix: count the scorer's own units (COCO: the category of every CHAIR node word; AMBER: every vocabulary
noun occurrence) and check all of them; templates name the missing unit. The fluent rewrite carries no
pre-registered test. Qwen-3B after the fix: COCO fresh3 is unchanged (recall 86.57, H 0.865, H <= certified on
100%). AMBER: recall 76.72 vs 76.77 certified, H 0.947 vs 0.947, H <= certified on 100% of images, hits >= certified
on 99.7% (POS-tagging context), 11% of rewrites unchanged, 3.24 templates/caption.

## Amendment 4 (2026-12-12): Woodpecker baseline

Written before any Woodpecker output exists for any model, image or domain. COR-2 test results so far exist only for
Qwen-3B (COCO fresh3, AMBER), as reported above.

**Baseline.** Woodpecker (Yin et al., 2024) corrects hallucinations after generation, without training. It has five
stages: key-concept extraction, question formulation, visual knowledge validation, visual claim generation and
hallucination correction. Re-implemented locally (`scripts/om_woodpecker.py`) with these changes:
- LLM (GPT-3.5-turbo in the paper): Qwen2.5-VL-7B-Instruct (int8, the same weights as the `qwen7b` model) used
  text-only, as one fixed corrector for all four captioners. Greedy decoding.
- Detector: GroundingDINO Swin-T (`IDEA-Research/grounding-dino-tiny`, the paper's detector), box threshold 0.35,
  text threshold 0.25 (the Woodpecker repository's values). Each concept is queried separately; boxes are merged by
  NMS at IoU 0.5, and the count is the number of surviving boxes.
- Concept extraction runs once per caption (Woodpecker runs it per sentence). The prompt is the paper's
  extraction instruction.
- The attribute questions of stage 2 (answered by BLIP-2 in the paper) are dropped, because every metric here is
  object-level. Stage 4 claims are "There are N X." / "There is no X." with boxes. Stage 5 is the paper's correction
  instruction without the boxed-output rule; any box text left in the output is stripped before scoring.
- Applied to the same test captions COR-2 edits: COCO fresh3 (Qwen-3B), COCO fresh2 (Qwen-7B, InternVL, LLaVA), and
  the AMBER test split (all four).

**Tests (COCO; image-clustered bootstrap, 2,000 resamples, seed 17; primary COR-2 method as in Amendment 2):**
- W1 (primary): recall(COR-2, half point) - recall(Woodpecker) has CI lo > 0, in >= 3/4 models.
- W2: recall(COR-2, CHAIR_i point) - recall(Woodpecker) has CI lo > 0, in >= 3/4 models.
- Reported, no pass/fail: the paired differences in H/caption and CHAIR_i at both points; the same comparisons on
  AMBER; Woodpecker's change from the original caption in recall, H/caption and CHAIR_i.

**Expected outcome (stated before running).** Woodpecker removes hallucinated objects but does not add omitted ones.
It should lower H and CHAIR_i and leave recall about the same as the caption, or slightly lower. COR-2 should win on
recall at both points. At the half point, Woodpecker may reach a lower CHAIR_i than COR-2; that will be reported as is.

**Amendment 4 addendum (2026-12-12; written after a 3-image CPU smoke test of the pipeline that used Qwen-3B as the
LLM, and before any output from the real corrector).** A second, deterministic variant, `woodpecker_rule`, is
reported next to the LLM variant. It drops every caption sentence that names (by word match, with plural s/es) a
concept the detector found zero instances of. It is the removal half of Woodpecker without an LLM, so the comparison
does not rest on how strong the local corrector is. W1 and W2 are computed against both variants. Pass/fail is
defined against the LLM variant only; the rule-variant numbers are reported alongside. In the smoke test, the small
CPU LLM left a sentence about a non-detected "phone" in place, which is why this variant was added.

## Amendment 5 (2026-12-13): detector baseline and detector-augmented COR

Written before any detector score has been computed for any image. Only Qwen-3B has COR-2 test results so far
(reported above). No Woodpecker output exists.

**Why.** An obvious alternative to COR's self-evidence is an open-vocabulary detector: append what it finds and drop
what it does not. This tests whether COR's evidence adds anything over an external detector, and whether the two
combine.

**Detector evidence** (`scripts/om_detect_vocab.py`). GroundingDINO Swin-T (`IDEA-Research/grounding-dino-tiny`)
gives each image and vocabulary category (COCO: 80; AMBER: the full relation.json vocabulary) the score
max over queries and over the category's tokens of sigmoid(logit). Categories are packed into multi-class prompts
"a . b . c ." of at most 200 tokens, the detector's standard open-set usage. The scores are captioner-independent,
cover the design, calibration and test images of both domains, and enter as the clipped logit.

**Methods** (both in om_cor2, with the same design fit, nested path, CRC operating points and realisation as COR-2):
- `det`: the two Lagrangian heads with the detector logit D in place of A and Q (features D, m, D·m, plus the same
  category-prior and mention-context features). This is the detector given the whole COR machinery, its strongest form.
- `cor2det_b0.5`: COR-2's primary method with D and D·m added to the base and rich heads.

**Tests (COCO; image-clustered bootstrap, 2,000 resamples, seed 17):**
- D1 (reported, no pass/fail): recall(COR-2) - recall(det) at the CHAIR_i and half points. A detector trained with
  box supervision on categories that overlap COCO's may well win here; the paper will report this as is.
- D2 (complementarity): recall(cor2det_b0.5) - recall(COR-2) at the CHAIR_i point has CI lo > 0, in >= 3/4 models.
- Reported: the same on AMBER, and certificate validity (500 re-splits) for both new methods.

**Expected outcome (stated before running).** On COCO categories the detector is strong, and `det` may match or beat
COR-2. If so, COR's case rests on needing no external model, and on D2. On AMBER's broader vocabulary the detector
should be weaker. D2 should pass, because the detector and the model's own evidence fail on different objects.
