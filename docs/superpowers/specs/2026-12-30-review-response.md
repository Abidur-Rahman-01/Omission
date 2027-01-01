# Response to a review: re-analyses (H1-H4) and two in-context controls (O1, X1)

Written on 2026-12-30, before any of the scores below. H1-H4 reuse data already analysed and are **post hoc**. O1 and X1 need new forwards.

## H1. M1 without any access to the answer's score
M1 removed the direction d = mean yes row - mean no row. With several rows per group the log-sum-exp margin also depends on differences
between rows of one group. H1 removes the **span of all yes and no rows** from the final state (normalised, after RMSNorm). The margin is then
the same constant for every question. Probe, penalty grid, dev selection and statistic (within-category AUROC on fresh small objects, minus the
answer's) as in M1. LLaVA-1.5 has one row per group, so M1 was already exact for scoring there, and H1 removes one more direction.
**Reading:** CI > 0 in a model supports "evidence outside what the answer can read" there; otherwise the claim is withdrawn for that model.

## H2. K1 adjusted for difficulty
K1's misses, all models. Logistic model: Q recovers the miss ~ readable + model + original margin (standardised in each model, one slope
per model) + log2(1+k) + category (ridge-penalised effects, penalty 1). Statistic: average difference in predicted recovery with readable
set to 1 and to 0, in points; 2,000 image-clustered resamples, refitted each time. Also a model-free version: the difference within model x
margin-half x coverage-half strata, each weighted by n_r n_u / (n_r + n_u).
**Reading:** adjusted CI > 0: "the link remains after adjusting for ..."; otherwise "K1 is explained by shared difficulty as far as we can tell".

## H3. Is the coverage model adequate?
For each of the 10 configurations: (a) a quadratic term in log2(1+k), image-clustered CI; (b) calibration over ten equal-count bins: largest and
mean absolute gap between predicted and observed miss rate, and a parametric bootstrap test: chi-square over bins against data simulated from, and refitted to, the
fit; (c) 5-fold image-disjoint log-loss of the linear model, minus the quadratic one and minus the one with log2(area) added.
**Reading:** "law" is dropped from the paper's own claims in any case, for "log-linear trend"; lack of fit is reported per configuration.

## H4. F2 with realised false-positive rates
On the fresh test at the development thresholds: realised FPR of the answer and Q with paired CIs, overall and per type of absent object; and the
recall difference with Q re-thresholded to the answer's **realised** FPR inside each resample. The paper then uses "development threshold" and
"matched on the test set" for the two different things.

## O1. Object removed (new forwards)
Does the boost read the object, or context stored at its location? A1's test misses, same cells, same alpha, four models. For each miss whose
category has polygon annotations only (no crowd region), **all** instances of that category are removed from the pixels: their polygons, widened
by 2% of the image's longer side, are filled by solving Laplace's equation from the surrounding pixels (no generative model, so nothing new
is painted; the smooth patch may still betray an outline, which works against us). Control: the same patch moved to another place that does not
touch the object (as in `shift`), so the object stays and the damage is the same. Items without room for the moved patch are dropped from both.
Conditions: sham, boost-own and isolate-own (A4, no null token) on both pictures. Thresholds: A1's, from the absent questions under the same edit on the original picture.
- **O1 (primary):** boost-own on the control picture minus boost-own on the object-removed picture, CI > 0 and at least 10 points; Holm over models.
- **O2 (secondary):** the same contrast for isolate-own, which answers the same doubt about reading an object in isolation.
- Descriptive: the share still "recovered" after removal, beside A1's shifted footprint; sham on both.
- **Wording:** holds in at least 3: "the recovered evidence comes from the object's pixels, not from context at its place". Recovery left after
  removal is reported as an upper bound of the context's part. Fails: the claim is limited to "evidence at the object's location".

## X1. Context added back in steps (new forwards)
Does the evidence disappear gradually as the question may read more of the image? Same misses and their absent questions, A1 set. The question
reads the object's tokens plus a share f of all other visual tokens, f = 0, 25, 50, 75, 100% (0 is `read_only:own`, 100 is `sham`, both already
run). Two nested orders: **random** (seeded) and **near** (cells of the object's boxes widened step by step). Threshold per condition from the
absent questions under the same edit.
- **X1 (primary):** recovery at f = 0 minus recovery at f = 50% random, CI > 0; Holm over models.
- **X2 (secondary):** the slope of recovery on f over the five random steps is below zero, CI.
- Descriptive: near minus random at equal f: does it matter *which* context is read?
- **Wording:** X1 and X2 in at least 3: "misses return as more of the image is read". Otherwise the word competition is limited to A3's contrast.

New conditions on A1's misses, not new images: O1 and X1 explain A1's effect and do not replicate it.

## Plans (recorded before any forward of O1 or X1)

Dev items (POPE misses) only check the pipeline. COCO leaves some instances unlabelled, so evidence of the category can survive removal; this
makes the share left after removal an upper bound, as stated above.

- llava test: misses 460, O1 items 449, dropped {'crowd': 7, 'no_room': 4}, sha256 5b2faff90b21945efa6e326a3d3168cdbfdef760e19a7e40e1f1536546e3af0c
- qwen test: misses 485, O1 items 482, dropped {'crowd': 3, 'no_room': 0}, sha256 9900dfdde1fdc8b883321ea206002c633477ac13b4a6f9dc9448a6eb8fa8c36f
- qwen7b test: misses 483, O1 items 483, dropped {'crowd': 0, 'no_room': 0}, sha256 59192c06b4081f89b284d98cdb5f0ad4d67c65e71c00e224d0b5453e9d012e59
- internvl test: misses 209, O1 items 209, dropped {'crowd': 0, 'no_room': 0}, sha256 860eeb0b1678242f3d9c65f53ae467234af94c811205a8c9b3165cbcd550b71c
