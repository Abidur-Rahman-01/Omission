# Experiment roadmap (2026-12-29)

Deadlines: abstract 14 January, paper 22 January 2027 (AoE). Hardware: one RTX 5080 (16 GB), 6.7 TB free on F:.
Order follows the mission's priorities. A negative result at one step is analysed before the next step starts.

| # | Experiment | Weakness | Hypothesis | GPU cost | State |
|---|---|---|---|---|---|
| 1 | In-context restoration, null-free isolation, read/mix factorial | B, E, F, G | Boosting an object's tokens in context recovers misses; the same boost elsewhere does not | ~20 min for Qwen-3B; others to be measured on dev; ~12 GB; <100 MB | **done**: holds in 4 of 4 (InternVL3-8B fails V0) |
| 2 | Other tasks | C, J | Restoration corrects wrong answers to questions about a localised object | set after 1 | running |
| 3 | Other architectures | D | 1 and T replicate | download + as 1 | next |
| 4 | Synthetic token coverage | A | Fewer tokens cause misses with the object's pixels fixed | small (short prompts) | planned |
| 5 | Matched-distribution nulls | F | T's range is explained by the null's distribution | small (T's plan) | planned; reduced if A4 holds |
| 6 | Label-free correction | H | Boosting cells the model selects itself recovers misses at matched FPR | as 1 | **only if A1 holds** |

## Designs and controls

1. `docs/superpowers/specs/2026-12-29-context-restoration.md`.
2. **GQA** validation questions, whose scene graphs tie each question to object boxes; **counting** on COCO images
   (TallyQA or COCO instance counts). Free-form greedy answers scored by exact match. Conditions: sham, boost on the
   referred object, boost on the shifted footprint. Correct answers are included to measure damage. No POPE templates.
3. Needs a spatial token grid. Candidates: Idefics3-8B (SigLIP, pixel-shuffle connector, Llama-3 decoder) and
   InternVL3-14B in 4-bit for scale. Llama-3.2-Vision reads the image through cross-attention, so the masks would have
   to be redefined. Each new model needs its token geometry tested against its processor first.
4. COCO object cut-outs on controlled backgrounds. Factors: token count (upsampling the canvas at fixed source detail),
   object size, occlusion, contrast, clutter, position. Factorial logistic model with interactions, image-clustered.
5. T's plan with nulls drawn from other images' tokens at the same positions, and Gaussian tokens with matched mean
   and covariance. Every null is reported.
6. Baselines: the answer, per-category recalibration, VCD, a uniform boost of all image tokens, and Liu et al.
   (ICLR 2026) if it can be reproduced fairly.

## Risks and fallbacks

- **A1 fails**: the claim narrows as fixed in the spec, and step 6 is dropped.
- **Boxes over-cover objects**: use COCO masks as a sensitivity check.
- **LLM.int8 mixes batch rows slightly**: every comparison is against the sham row of the same batch size; V0 bounds it.
- **14B does not fit with 2,000 visual tokens**: use one tile, or report the blocker.
- **Time**: steps 1–3 come before any of 4–6. The main text holds eight pages, so new results replace the read-out
  detail rather than adding to it.
