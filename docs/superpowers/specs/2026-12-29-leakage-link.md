# Context leakage (C0–C2), a second null (N1) and the item-level link to the read-out (K1), for review weaknesses W2, W3

Written on 2026-12-29, after the token-sufficiency test (spec 2026-12-29-token-sufficiency.md) was scored and before
any forward pass or score of the tests below exists. The questions are the in-view misses, hits and absent-object
negatives of that test's plans (`outputs/omission/review/w1/<model>/plan.json`, SHA-256 pinned in its spec).

## Why

- **W2, context leakage.** The isolated tokens were encoded with the whole image in view (the vision encoders attend
  globally), so they may carry scene gist. A miss read as present from its own tokens might be inferred from context
  rather than from the object.
- **W3, no item-level link.** The paper says part of the evidence lost in context "survives to the last prompt
  token", but T runs on POPE misses and the read-out tests (F1, M1) on fresh images. Whether the read-out Q recovers
  the misses whose tokens suffice has not been checked.
- **Reviewer question 3.** Does T's readable rate depend on the null token?

## C: another object's tokens (GPU)

For every in-view miss and hit of the T plan (target object t), `scripts/om_w1b_plan.py` picks one *other* object o
from the same image: a COCO-annotated category other than t's, whose token cells, after removing any cell that
overlaps t's cells, fall in the same coverage bin as t's k (bins as in T). Among candidates in the bin, the one with
the k closest to t's on a log scale, ties broken at random (seed 17). If no candidate is in the bin, the one with the
nearest k (recorded as not bin-matched). A target whose image has no other annotated category is left out of C
(recorded).

**iso_other**: the question about t, with o's cells (t's cells removed) kept from the real image and every other
visual token null, the same null as T. A target is **readable from context** if its iso_other margin exceeds T's
threshold τ_iso (set at the answer's FPR on absent objects asked about a present object's isolated tokens; the
same threshold, unchanged).

- **C0 (plumbing)**: for the first 20 questions of each model, recomputing T's iso margin in this pass reproduces the
  saved one within T0's tolerance (0.05 LLaVA-1.5, 0.30 Qwen2.5-VL-3B, 1.0 int8 models).
- **C1 (own tokens beyond context)**: per model, among in-view misses with an other object, R_own − R_other ≥ 10
  points with CI > 0 (paired, image-clustered bootstrap, 2,000 resamples, seed 17; τ_iso re-estimated in every
  resample from T's negatives). The same difference for hits is reported (descriptive).
- **C2 (descriptive)**: the share of in-view misses that are **own-specific**: readable from their own tokens and
  not from the other object's. This is the paper's lower bound on misses whose own evidence reaches the language
  model and is lost in context.

## N: a second null (GPU, descriptive)

**iso_meannull**: as iso, but each null token is the mean of the real image's own visual tokens (one vector, repeated),
for misses, hits and T's negatives, with its own threshold set on those negatives at the answer's FPR. **N1**:
readable rate of not-encoded misses under this null, and whether it lies inside T's CI for R_ne.

## K: the item-level link to the read-out (CPU)

Q: the saved last-token probe score on the POPE test (`outputs/readback/<model>/test_scores.npz`, `probe_best`), with
its development threshold τ_Q (`outputs/omission/fresh_readout.json`, `tau_q`, set at the answer's development FPR,
as in F2). A miss is **recovered by the read-out** if Q > τ_Q. Readable: T's iso > τ_iso at the full-sample τ_iso
(fixed for K).

- **K1**: pooled over the four models, P(recovered | readable miss) − P(recovered | unreadable miss) > 0 with CI > 0
  (bootstrap clustered by model and image). Per-model differences are reported (descriptive).
- Descriptive: recovery rate among own-specific misses (C2), among unreadable misses, and among hits.

## What the paper says for each outcome (fixed now)

- C1 holds in at least 2 of the 3 models with more than 90 in-view misses (LLaVA-1.5, Qwen2.5-VL-3B, Qwen2.5-VL-7B):
  the paper keeps "the evidence is in the object's own tokens", reports R_other as the share readable from context,
  and quotes the own-specific share (C2) as the lower bound. Otherwise: the paper says the isolated tokens carry the
  object's context, that readability is partly context, and gives the own-specific share as the only bound on
  misses lost in context.
- K1 holds: the abstract may say that the read-out recovers mainly the misses whose own tokens suffice. K1 fails:
  the abstract does not link the two results, and the text says the read-out's gain is not concentrated on those
  misses.
- N1 is reported in the appendix either way; if it falls outside T's CI in two or more models, the limitations say
  that T's readable rate depends on the null.

## W5 (wording, no score)

Section 5's "The language model does not discard this evidence" becomes a statement about the evidence that reaches
the last prompt token, so that it no longer reads as contradicting T.

## Amendment 1 (2026-12-29, after building the other-object plan, before any forward pass of C)

The other-object plan matches the target's coverage bin for only 35% of targets (LLaVA-1.5 92/272, Qwen2.5-VL-3B
105/297, Qwen2.5-VL-7B 123/334, InternVL3-8B 17/56): most images have few other annotated categories. An unmatched
control is not a size-matched control, so the primary control becomes the **shifted footprint**: the target's own
cell set translated to another place in the same image, with exactly the same number of cells and the same shape,
and no cell overlapping the target's. One random translation per grid (seed 17, up to 500 draws; LLaVA-1.5 and
Qwen2.5-VL have one grid; for InternVL3-8B the tiles are translated together on the tile canvas and the thumbnail
separately). A target with no valid translation is left out of C (recorded). **iso_shift** keeps the shifted cells
from the real image and nulls the rest. C1 and C2 are scored with iso_shift in place of iso_other; iso_other is run
as well and reported as **C1b** (descriptive), with its bin-matched subset.

## Plan files (SHA-256, written by scripts/om_w1b_plan.py before any forward of C, N or K)

- `outputs/omission/review/w1/llava/plan_other.json`: `2ec2a3828d88f872effeb61b7144889b63362399087be2a66f899720465cecdd`
- `outputs/omission/review/w1/qwen/plan_other.json`: `ddb88dd5e90176decfcace1706b9be37cc9b788d1a0c73b6b84c2e03597d6390`
- `outputs/omission/review/w1/qwen7b/plan_other.json`: `28134a8c5e3db575a9ee9df6231de2a58d123ab2e192d7b41722a27688a4229e`
- `outputs/omission/review/w1/internvl/plan_other.json`: `ef461e7e4839b234be376338a39ea89346069e6ca68f92570c9bbbc646359c83`
