# In-context evidence restoration (rules V0, A1–A6)

Written on 2026-12-29. At the time of writing the dev forwards were running and **no margin of any condition had been
read**; no forward of the test split had been run. SHA-256 of the test plans are at the end. This file is not
committed yet: the "Pre" column of the paper may be ticked for these rules only if it is committed before the test
forwards; otherwise they are listed as "spec first, committed with the results".

## Question

The token-sufficiency test (T) shows that many missed objects are readable from their own visual tokens. It changes
the language model's input: every other token becomes a null token, and the result depends on the null (N1). It cannot
say whether the evidence is recoverable *within* the original computation, nor what in the context hides it.

## Intervention

Additive edits of the decoder's self-attention logits (`src/fcct/om_restore.py`). Image, visual tokens, positions,
sequence length and question are those of the original run. Token groups: prefix, object (cells overlapping the COCO
boxes, as in T), rest (other visual tokens), text (everything after the image). Because the image precedes the
question, edits on text queries leave every visual token's state unchanged at every layer.

| Condition | Edit | Tests |
|---|---|---|
| sham | same mask path, no edit | V0 |
| boost:own | text→object weights × α, all layers | restoration, full context present |
| boost:shift / rand / other | the same boost on the footprint moved elsewhere / as many random cells / another annotated object | specificity |
| boost:own@early/mid/late | boost in one third of the depth | where |
| read_only:own (and :shift) | text cannot read the rest | competition at reading |
| no_mix:own | object tokens cannot read the rest | interference among visual tokens |
| isolate:own (and :shift) | both | isolation with no null token |
| knockout:own / rand | text cannot read those cells | necessity, on hits |

**Oracle.** The cells come from ground-truth boxes. This is a causal test, not a deployable method. It uses no answer
label: every absent-object question is asked with the cells of its paired present object, so a boost that only
produced "yes" would raise the threshold and recover nothing.

## Data

- **Dev** (choice of α only): the targets of T's plan (POPE), those with a valid shifted footprint.
- **Test**: `fresh` + `fresh2`, 2,000 COCO val2014 images disjoint from POPE, probe training and dev. Up to 500 in-view
  misses per model (seed 17; InternVL3-8B: all), one hit per miss from the same coverage bin, one absent-object
  question per positive. Labels are COCO's, not RePOPE's. An object annotated in COCO but not really visible counts as an
  unrecoverable miss, so label noise in positives lowers recovery. `fresh` was used for F1–F5 and `fresh2` for captions
  and unlabelled LA fitting; no token-level intervention has been run on either.

## Scores

f: the answer's FPR on all absent questions of the split. For each condition c, τ_c is the threshold at FPR f on the
absent questions *under c* (`threshold_at_fpr`). **Recovery** R(c): share of misses with margin > τ_c. **Retention**
H(c): the same for hits. CIs: 2,000 image-clustered paired bootstraps, seed 17, τ_c re-estimated in each. Secondary
read at margin > 0, with the absent questions' yes-rate.

**α** is chosen per model on dev from {2, 4, 8, 16, 32, 64}: the value maximising R(boost:own) − R(boost:shift), the
smaller on ties. InternVL3-8B has 18 dev misses, so its α is the median of the other three models' (rounded down to
the grid).

## Rules

- **V0** sham reproduces the saved margin within the model's tolerance (0.05 fp16, 0.30 bf16, 1.0 int8) for ≥ 99% of
  questions, with ≥ 99% decision agreement.
- **A1 (restoration in context)**: R(boost:own) − R(boost:shift) ≥ 10 points with CI > 0, and R(boost:own) −
  R(boost:rand) CI > 0. The comparison with boost:other is reported.
- **A2 (harm, descriptive)**: H(boost:own), H(boost:shift), H(boost:other) against H(sham); yes-rate on absent
  questions at margin > 0.
- **A3 (what hides the evidence)**: D = R(read_only:own) − R(no_mix:own). CI > 0: competition at reading; CI < 0:
  interference among visual tokens; otherwise unresolved.
- **A4 (isolation without a null)**: R(isolate:own) − R(isolate:shift) ≥ 10 with CI > 0.
- **A5 (depth, descriptive)**: R of the three windowed boosts, with pairwise CIs; lens traces.
- **A6 (necessity)**: on hits, margin drop of knockout:own minus knockout:rand, CI > 0.
- Descriptive: P(recovered by boost:own | recovered by isolate:own) against P(· | not).

Holm over the four models for A1, A3, A4, A6. General claim: at least 3 of 4 models.

## What the paper says for each outcome (fixed now)

- **A1 ≥ 3 of 4**: "raising the weight of the object's tokens inside the unmodified context recovers X% of misses".
  The title's "lose … in context" stands for that share only.
- **A1 fails while A4 holds**: sufficiency is confirmed without a null, but the evidence is not restorable by attention
  in context. The abstract must say so, and "lose in context" is weakened to "do not use in context".
- **A1 and A4 fail**: T's result depended on the null tokens. The title and Claim 1 are withdrawn or rewritten.
- **A3** decides whether the text names competition at reading, interference, or neither.
- Attention weights are never cited as evidence of information flow; only the effect of editing them is.

## Test plans (SHA-256, before any test forward)

- llava `ddfaea675429d180d96e54d540a75cc5cd88605d87c86dfe19851983a8c97a22`
- qwen `34f9e84ae135f3cb5f8ff4d4847ffa9abcc88dbb6f11d1df5e58ce2b391d4afd`
- qwen7b `b1d37e6d9fe62609f578d7ae33aaf6f60ce664c6be2f3e7366b3d0d6cc9a40b9`
- internvl `984d25e020e6f43710f08726baccb4b865454667ecc6e967611c365db23325cf`

## Amendment 1 (2026-12-29, after reading Qwen2.5-VL-3B's dev scores, before any test forward)

**What was seen.** On dev the *sham* row "recovers" 28.4% of Qwen2.5-VL-3B's misses. The misses are selected by
margin <= 0, but the threshold at the answer's overall FPR f, set on the paired absent questions, fell below 0, so some
misses pass with no edit. Boosting the shifted footprint falls below the sham (1.8% at alpha = 32). So own - shift adds the
harm of a misplaced boost to the gain of the right one. The rules as first written could pass without any gain
over the unedited model.

**Changes, both stricter or neutral.**
1. The FPR is matched to the sham's own yes-rate (margin > 0) on the same absent questions, re-estimated in every
   resample, and no condition's comparison uses f. The sham threshold is then the answer's own operating point and is set
   to 0 for the sham, so R(sham) counts only misses that the mask path itself flips. Scores at f are kept as a sensitivity.
2. A1 also requires R(boost:own) - R(sham) >= 10 points with CI > 0. A4 also requires R(isolate:own) - R(sham) >= 10
   with CI > 0. **The headline number for each is the gain over the sham**, not the gap to the shifted footprint.
3. Threshold-free check, reported for every condition: AUROC of misses against absent questions, minus the sham's.

The alpha rule is unchanged. The sham is the same for every alpha, so for Qwen2.5-VL-3B it picks the same alpha (32) as
the largest gain over the sham would.

**Consequence for T (already in the paper).** T used f on paired absent questions and never scored the unmodified
image by the same procedure. `scripts/om_w1_baseline.py` does (post hoc): the unmodified forward passes 0.0, 20.5, 19.5
and 0.0% of misses (LLaVA-1.5, Qwen2.5-VL-3B, -7B, InternVL3-8B). T's readable shares must be reported with this
baseline.
