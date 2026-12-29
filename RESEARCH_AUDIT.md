# Research audit — "Missed but Still Readable" (2026-12-29)

Numbers come from saved results in `outputs/omission/`, not from the manuscript text.

## Status

| Block | State | Verdict in the data |
|---|---|---|
| R1–R5, F1–F5 (4 models) | complete, pre-registered | No general stage gap; coverage predicts misses; Q beats the answer on small objects in 3 of 4 |
| B1–B10, M1, L, LA | complete | The repair is supervised and in-domain; no transfer; weight edit and label-free versions fail |
| T0–T4, S; C, N, K | complete, pre-registered | 46–64% of in-view misses readable alone (blank null); 0–3% from the shifted footprint; lower with a mean null |
| SmolVLM (R2b) | complete | Coverage slope only; no sufficiency test |
| Caption editor (COR) | unfinished | Cut from this paper; Woodpecker never run |
| In-context restoration (A1–A6) | **complete** | A1, A3, A4, A6 hold in 4 of 4; InternVL3-8B fails V0 |

## Confirmed strengths

- The model's own decoder is the reader, with size-matched hits (95–100% readable) and a shifted-footprint control.
- Exact token geometry, tested against the real processors.
- Matched-FPR scoring on absent objects asked about the same cells, and image-clustered intervals throughout.
- Negative results are reported (T3, B4, B8–B10, L, LA, N1).

## Weaknesses

| | Weakness | Already addressed | Still missing |
|---|---|---|---|
| A | Coverage may be a proxy | R3 changes resolution within an image, which moves tokens *and* pixel detail | Tokens varied with pixels fixed; occlusion, contrast, clutter, position |
| B | Sufficiency is not suppression | T, C1 | **Any intervention inside the original context** |
| C | Yes/no presence only | Coverage law on captions | Any other task |
| D | 3–8B, similar designs | SmolVLM for the law | Sufficiency and restoration on a fifth and sixth design |
| E | Mechanism | R1 stage probes, M1 | Which edges, at which depth, by intervention |
| F | Depends on the null | N1 (two nulls) | A test needing **no** null; matched-distribution nulls |
| G | Power | Bootstrap, Holm | InternVL3-8B has **19** misses; T's intervals are up to 70 points wide |
| H | Repair is narrow | B, L, LA | A label-free, in-context correction |
| I | Novelty | Related work | See the gap below |
| J | Downstream value | — | Everything |

## Findings of this audit

1. **A close paper is not cited.** Liu et al., "Seeing but Not Believing" (arXiv 2510.17771; Consensus lists it as
   ICLR 2026, still to be confirmed on OpenReview) reports that VLMs attend to the right evidence while answering
   wrongly. We read the arXiv main text; the appendix was only summarised. It decides that evidence was perceived from
   attention maps alone. Its fix darkens low-attention *pixels* and re-runs the image, on four text-reading QA sets.
   We found no isolated-token test, no attention intervention, no absent-object or moved-region control and no
   false-positive rate. Our difference is therefore causal and controlled, but the paper must be cited and the
   "seeing without using" idea credited to it.
2. **"To our knowledge, this is the first test of whether the visual tokens of missed objects suffice"** needs
   re-checking against that paper and against attention-reweighting methods (PAI, AvisC, CAI).
3. **Zhang et al. (TMLR 2026)** already vary object size, quality, distractors and location in controlled studies.
   Weakness A is new only if *token count* is separated from size.
4. **InternVL3-8B can be fixed at no data cost**: the two fresh sets hold 213 in-view misses.
5. **"Omission is … a failure to use visual evidence that the model already has"** (abstract) is a causal reading of a
   sufficiency test. A1 tests it directly.
6. The `icml.tex` in the repo is a *named preprint* build with author e-mails. Only the packaged source is anonymous.
7. **T was never scored against the unmodified image** (found 2026-12-29; `scripts/om_w1_baseline.py`, post hoc). With
   T's own threshold, the original forward already passes 20.5% (Qwen2.5-VL-3B) and 19.5% (Qwen2.5-VL-7B) of misses, and
   0% in the other two. With the FPR matched to the answer's own yes-rate on the same absent questions, the gain of
   isolation over the original image (blank null) is:

   | Model | Gain in misses read, points | Change in AUROC, misses against absent |
   |---|---|---|
   | LLaVA-1.5 | +74.2 [54.7, 83.2] | +8.2 [4.4, 12.2] |
   | Qwen2.5-VL-3B | +49.1 [37.3, 61.2] | -4.6 [-9.1, -0.0] |
   | Qwen2.5-VL-7B | +22.0 [0.8, 48.0] | +0.9 [-1.8, 3.6] |
   | InternVL3-8B (19 misses) | +78.9 [33.3, 94.7] | +6.4 [-7.0, 18.7] |

   The gain is above zero in every model, but the abstract's 46-64% does not hold under this scoring (23.6-89.5%), and
   isolation ranks misses above absent objects better than the original image only in LLaVA-1.5. Misses are selected
   for low original margins, which holds the original AUROC down, so the Qwen2.5-VL result is a real caution. The abstract, Claim 1,
   Table 2 and the front-end shares need revising with the restoration results.
