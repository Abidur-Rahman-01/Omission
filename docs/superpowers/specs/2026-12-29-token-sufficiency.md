# W1: token sufficiency test (rules T0–T4), and the revisions for review weaknesses W2–W6

Written on 2026-12-29, before any isolation, ablation or masked-encoding forward pass has been run and before
any score of this test exists. The question plan (`outputs/omission/review/w1/<model>/plan.json`) is built by
`scripts/om_w1_plan.py` from data that already existed (R4 classes, saved margins, token geometry); it reads no
output of this test.

## Why

R4 calls a miss *not encoded* when the matched encoder probe E falls below its threshold at the answer's FPR.
That probe ranks presence worse than the answer (R1), and across probe families the front-end share ranges from
34 to 95% (R4s). So "most omission is decided before the language model" is inferred from a weak reader. The
coverage law cannot by itself separate *the visual tokens do not carry the object* from *the language model does
not use evidence spread over few tokens among many others*.

## Design

The reader is the model itself. Hold the object's visual tokens fixed (same count, same encoding, same positions)
and change only what else the language model sees.

For each question, image features are replaced at the output of `get_image_features` (the projector output
that the model scatters into the image-token positions), by row, in the order the geometry code
(`fcct.om_views.pass_geometry`, default configuration) lists token cells: LLaVA-1.5 one 24×24 grid; Qwen2.5-VL
one merged grid; InternVL3 the tiles row-major, then the thumbnail. The object's cells are those whose token
overlaps its COCO boxes, exactly the cells counted as its coverage k.

The *null* token at a position is the token the same model produces at that position for a constant image of
the same size, filled with the colour that the processor normalises to zero (its image mean). Conditions:

- **base**: no replacement. Reproduces the saved default-configuration margin (T0).
- **iso**: the object's k tokens as encoded in the real image; every other visual token null.
- **iso_enc** (descriptive): the image with every pixel outside the object's boxes set to the fill colour, then
  iso on that encoding (only the object's k tokens kept). Same token count, but the encoder no longer sees the
  object's context.
- **abl** (hits only): the object's k tokens null; every other token real.
- **abl_rand** (hits only): k tokens drawn uniformly (seed 17) from the cells that do not overlap the object, null;
  every other token real. A hit covering more than half the visual tokens has fewer than k non-object
  cells and gets no abl_rand; it is left out of T1 only.

Prompt: the POPE-style question with the study suffix, as in the default configuration's capture. Margin: log
mass of the yes forms minus the no forms at the first answer token.

## Question plan (fixed by `om_w1_plan.py`, seed 17)

POPE test, RePOPE labels, unique questions (*all*), default configuration, as R4.

- **Misses**: every in-view true miss (R4: RePOPE-confirmed positive with COCO boxes, saved default margin ≤ 0,
  visible ≥ 0.1), with its R4 class under the pre-registered probe (E_matched at the answer's FPR): *not encoded*
  or *lost downstream*.
- **Hits**: for each miss, two hits (in-view positives with saved margin > 0) from the same coverage bin,
  bins of k: {1}, {2–3}, {4–7}, {8–15}, {16–31}, {32–63}, {≥64}, drawn without replacement; if a bin runs out,
  fewer (reported). Each hit records the miss it was drawn for.
- **Negatives**: for each selected positive, one RePOPE-confirmed unique negative question about the same image,
  drawn without replacement within the image when possible. It is run under iso and iso_enc with the paired
  positive's object tokens, so that the threshold below is set on inputs with the same kept tokens.

## Scores

Answer FPR f: share of all unique RePOPE negatives with saved default margin > 0 (as R4). Threshold τ_iso: the
`threshold_at_fpr` threshold on the negatives' iso margins at f; τ_enc likewise on iso_enc. A positive is
**readable from its own tokens** if its iso margin exceeds τ_iso. Rates R_ne (not-encoded misses), R_ld
(lost-downstream misses), R_H(ne) (hits drawn for not-encoded misses). Bootstrap: 2,000 image-clustered resamples,
seed 17, with τ re-estimated in every resample. A secondary read at the model's own threshold (margin > 0) is
reported for every rate.

## Rules

- **T0 (plumbing)**: base margins reproduce the saved default-configuration margins within 0.05 (LLaVA-1.5, fp16)
  or 0.30 (others), as in the B9/B10 pass. A failure is a bug, fixed before any score is read.
- **T1 (token map)**: on hits, mean(base − abl) − mean(base − abl_rand) > 0 with CI > 0. A model that fails T1 is
  not interpreted under T2–T3.
- **T2 (the reader can read objects of this size)**: R_H(ne) − R_ne ≥ 10 points with CI > 0.
- **T3 (front end, measured)**: holds for a model if T1 and T2 hold and R_ne < 50% with CI upper bound < 50%:
  most misses the probe calls not encoded are not readable even when they are all the language model sees.
  **Refuted** for a model if R_ne > 50% with CI lower bound > 50%. Otherwise **inconclusive**. Holm over the four
  models on the one-sided bootstrap p of R_ne < 50%. InternVL3-8B has 19 true misses; it is expected to be
  inconclusive, and that is reported, not remedied.
- **T4 (descriptive)**: R_ld − R_ne, whether the probe taxonomy agrees with the model's own reader; and the
  measured front-end share, (out-of-view + in-view misses not readable) / true misses, with CI.
- **S (descriptive)**: readable rate of in-view misses under iso_enc at τ_enc, against iso: does removing the
  encoder's view of the context, at the same token count, make a miss readable?

## What the paper says for each outcome (fixed now)

- T3 holds in ≥ 3 of 4 models: the abstract keeps "most omission is decided before the language model" and says
  it is measured with the model's own language model as the reader.
- T3 refuted in ≥ 2 models: the abstract drops that sentence and says that misses the encoder probe calls not
  encoded are readable from their own tokens, i.e. lost to context inside the language model.
- Otherwise: the abstract says "most misses concern objects with few tokens", reports the measured share, and
  does not claim where they are decided.

## W2–W6: revisions that need no new score

- **W2** (small effect; most recall is recalibration): the abstract states the within-category gain in AUROC points
  and that per-category recalibration recovers most of the operating-point recall.
- **W3** (novelty): related work states, per prior paper, what this paper adds.
- **W4** (rule count, verifiability): the main text groups the rules under three claims; the rules table gains a
  column saying whether the rule's spec has a git commit dated before its scores (R, F, and T: yes; B6–B10, M1,
  L, LA: written first but committed with their results; B1–B5: committed with the build that reports them).
- **W5** (scope): "law" is used only for the per-model log-linear fit; the five-model rejection is stated where the
  law is introduced. Generation and models above 8B stay out of scope (no new runs; 16 GB GPU).
- **W6**: Method states the layer of Q (LLaVA-1.5 15 of 32, Qwen2.5-VL-3B 27 of 36, Qwen2.5-VL-7B 20 of 28,
  InternVL3-8B 19 of 28; chosen on development AUROC).

## Amendment 1 (2026-12-29, before any score of this test; plumbing smoke runs only, iso margins not read)

T0's tolerance for the two LLM.int8 models (Qwen2.5-VL-7B, InternVL3-8B) is 1.0, the tolerance the default-
configuration capture itself used for its int8 cross-check (`outputs/omission/<model>/base/run.json`). That run
recorded cached-prefix vs full-forward differences of 0.375 (InternVL3-8B) and 0.524 (Qwen2.5-VL-7B); a smoke run
of InternVL3-8B here differed from its saved margin by 0.375. fp16/bf16 tolerances are unchanged (smoke runs:
Qwen2.5-VL-3B 0.000, LLaVA-1.5 0.016). Miss and hit membership stays as fixed by the plan from the saved margins;
T1 uses this pass's own base margin.

## Plan files (SHA-256, written by scripts/om_w1_plan.py before any forward of this test)

- `outputs/omission/review/w1/llava/plan.json`: `f058f0271a41d488748a27359a272585360744c3edb4d321b63fad652f382a25`
- `outputs/omission/review/w1/qwen/plan.json`: `db5714f8d9e18031f15c88a3cf65b32c7b632ba51feb0a3e3ff9479cd7c30501`
- `outputs/omission/review/w1/qwen7b/plan.json`: `3a230a8e21c610a6cc94ad39e679f2e00e111c9b8ad70be987f619e58c30a2a5`
- `outputs/omission/review/w1/internvl/plan.json`: `2594c230775193753c2e3c7421a9be48982b4c8b887e494ca03e6ddf302f6480`
