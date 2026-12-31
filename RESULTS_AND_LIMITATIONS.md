# Results and limitations (2026-12-29)

Every number is read from the saved results named in each section.

## 1. In-context restoration (`outputs/omission/restore.json`; spec `2026-12-29-context-restoration.md`)

Confirmatory. Rules, plans and alpha were committed or fixed before any test forward. Percent of in-view misses recovered:

| Model | n | unedited | boost object | boost shifted | gain over unedited (A1) | V0 agreement |
|---|---|---|---|---|---|---|
| LLaVA-1.5-7B | 460 | 0.4 | 42.4 | 3.3 | +42.0 [36.8, 47.3] | 99.8 pass |
| Qwen2.5-VL-3B | 485 | 0.8 | 43.5 | 4.7 | +42.7 [31.5, 49.3] | 99.7 pass |
| Qwen2.5-VL-7B | 483 | 1.4 | 43.1 | 2.7 | +41.6 [32.5, 55.4] | 99.2 pass |
| InternVL3-8B | 209 | 2.9 | 57.4 | 11.0 | +54.5 [40.9, 66.8] | **98.7 fail** (rule: 99) |

Two further models of another family (`restore_arch.json`; spec `2026-12-29-restoration-architectures.md`; one design at two sizes):

| Model | n | unedited | boost object | boost shifted | gain over unedited (A1) | V0 agreement |
|---|---|---|---|---|---|---|
| SmolVLM 2.2B | 463 | 2.4 | 39.7 | 8.0 | +37.4 [28.2, 45.9] | 99.1 pass |
| Idefics3-8B | 484 | 1.9 | 40.3 | 3.9 | +38.4 [23.9, 46.7] | 99.1 pass |

A1 and A6 hold in both; A3 and A4 are descriptive there. The boost keeps 86 and 90% of hits, fewer than in the first four (97-100%).

- In the first four models, A1, A3 (competition at reading), A4 and A6 hold in 4 of 4, and in the 3 of 3 that pass V0. Holm p < 0.001 (0 of 2,000 resamples).
- "Yes" on absent objects at margin 0: 6.1 / 3.8 / 3.1 / 13.9% boosted against 7.2 / 3.8 / 2.8 / 14.1% unedited.
- An independent scorer (`scripts/om_restore_verify.py`) passes all integrity checks and matches within 0.5 points.
- **Against us**: null-free isolation lowers LLaVA-1.5's AUROC by 9.1 points and recovers only 29% there.

## 2. Correction to T (`outputs/omission/review/w1_baseline.json`, post hoc)

T's 46-64% was never compared with the unmodified image, which passes 0 / 20.5 / 19.5 / 0% at the same threshold. With a matched
false-positive rate isolation reads 24-90% against 0-10%. It improves AUROC only in LLaVA-1.5.

## 3. What each question can claim

| Question | Answer | Evidence | Limit |
|---|---|---|---|
| Existence | Many missed objects are encoded in usable form | A1, A4 | A lower bound; the rest may be unencoded or out of reach |
| Localization | Mainly where the question reads the image; mid layers suffice for most of it | A3; A5 (descriptive) | Mixing inside the vision encoder is not tested |
| Causality | Raising attention to the object's tokens changes the answer; elsewhere it does not | A1, A6 | Oracle boxes; large alpha |
| Generality | Six VLMs, 2-8B, presence questions | A1 | InternVL3-8B fails V0; does not extend to open or counting questions; nothing above 8B |

## 4. Open and counting questions (`outputs/omission/vqa.json`; spec `2026-12-29-restoration-vqa.md`): negative

VQA v2 accuracy, boost minus unedited, points. G0 (fidelity) 20 of 20 in every model.

| Model | alpha | open n | open: unedited | open: gain | counting n | counting: gain |
|---|---|---|---|---|---|---|
| LLaVA-1.5-7B | 4 | 403 | 89.4 | +0.3 [-1.3, +1.9] | 250 | +0.9 [-2.0, +3.8] |
| Qwen2.5-VL-3B | 2 | 421 | 92.3 | -0.7 [-1.9, +0.4] | 260 | +1.2 [-1.8, +4.3] |
| Qwen2.5-VL-7B | 2 | 421 | 92.7 | +0.4 [-0.3, +1.2] | 260 | -0.8 [-3.6, +1.8] |
| InternVL3-8B | 4 | 422 | 94.1 | -0.2 [-0.8, +0.5] | 265 | **-4.8 [-8.0, -1.7]** |

- **G1 (open) and G2 (counting) hold in 0 of 4.** The effect is specific to presence questions as far as we tested.
- Weak spot of the test: only 16-33 open questions per model are entirely wrong, so it excludes a large average gain, not a gain on
  the questions a model gets wrong. A harder question set would need a new spec.
- 313-347 of 1,000 questions per model were dropped, nearly all because the footprint could not be moved (large objects).
- A second scorer, written separately, reproduces all eight gains; test plans match the recorded hashes; dev and test share no image.

## 5. Not done

- GPT-6 Luna label audit: **run on 31 December 2026**, see `reports/gpt6_luna_results.md`. Its context test failed its control and supports no claim. Against the four main models on every test set it wins 8, loses 10 and ties 6 of 24 comparisons (same report, section 4).
- New architectures: running. Synthetic token coverage, matched nulls, label-free correction: not run.
- `tests/test_readback.py::test_registry_keys_and_windows` fails: its expected model list predates `qwen3b_int8`. No result depends on it.

## 5. Re-analyses after a review (`outputs/omission/review/response/`; spec `2026-12-30-review-response.md`): post hoc

| Point | Result | Effect on the paper |
|---|---|---|
| H1: probe with every yes/no row's direction removed | +2.97 [1.11, 4.83], +2.43 [1.13, 3.74], **+1.08 [-0.06, 2.15]**, +0.73 [0.11, 1.40] | Claim kept in 3 of 4; Qwen2.5-VL-7B no longer clear |
| H2: K1 given original margin, coverage, category | +31.0 falls to +1.9 [-8.4, 13.0] (margin, coverage) and +8.7 [-0.9, 18.4] (with category) | **K1's interpretation withdrawn**: shared difficulty explains most of it |
| H3: adequacy of the coverage curve | 0 of 10 curved, 0 of 10 rejected (smallest p 0.07); largest bin gap 5.8 points | "Law" became "trend"; fit reported |
| H4: realised false positives of Q | no higher overall; **+1.4 to +5.1 on random absent objects**, -1.9 to -4.9 on adversarial | "Without raising the FPR" corrected |

Order of models: LLaVA-1.5, Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-8B. O1/O2 (object removed) and X1/X2 (context added back): section 8.

## 6. A boost that finds the object by itself (`outputs/omission/self.json`; spec `2026-12-29-self-located-boost.md`): NEGATIVE

| Model | Recall unedited | Recall self-located | Difference at matched FPR | On AMBER |
|---|---|---|---|---|
| LLaVA-1.5-7B | 82.7 | 81.8 | -0.9 [-2.1, 0.5] | +0.8 [-1.1, 2.7] |
| Qwen2.5-VL-3B | 85.2 | 84.0 | -1.2 [-2.2, -0.1] | +0.3 [-0.8, 1.2] |
| Qwen2.5-VL-7B | 81.9 | 81.9 | +0.0 [-1.7, 2.1] | +0.1 [-3.0, 1.9] |
| InternVL3-8B | 96.8 | 96.9 | +0.1 [-0.5, 0.4] | -0.9 [-1.8, -0.1] |

L0 passes in all four; L1-L4 hold in none. For misses, 14-26% of the chosen tokens lie on the object (chance 5-7%). The small development gains did not
replicate. The boost remains a test of where evidence is, with the box given; it is not a repair.

## 7. Tokens, relative size and detail varied separately (`outputs/omission/synth_test.json`; spec `2026-12-29-synthetic-coverage.md`, Amendment 1)

| Model | S1: 4x tokens | S2: 4x relative area | S3: 4x detail |
|---|---|---|---|
| Qwen2.5-VL-3B | **+5.7 [1.7, 10.0]** | -2.0 [-7.0, 2.6] | **+24.7 [20.2, 28.9]** |
| Qwen2.5-VL-7B | **+6.2 [3.8, 9.7]** | -3.0 [-7.3, 0.2] | **+23.2 [19.3, 27.4]** |
| InternVL3-8B | **+7.3 [5.2, 10.3]** | +2.1 [-1.0, 5.1] | **+22.8 [18.7, 27.7]** |

Points fewer misses at 5% false positives. S0 passes in all three; S1 and S3 hold in all three, S2 in none. The token effect is concentrated in small objects and
is not clear at margin 0 for Qwen2.5-VL-7B (+1.1 [-0.9, 3.2]). Version 1 failed its dev gate and its test was never run.

## 8. Object erased, and context added back (`outputs/omission/controls_test.json`; spec `2026-12-30-review-response.md`)

| Model | O1: boost, control minus erased | O2: isolation, same contrast | X1: recovery at 0% minus 50% context | X2: slope per 100% |
|---|---|---|---|---|
| LLaVA-1.5-7B | **+37.0 [30.7, 42.5]** | **+23.6 [17.8, 28.8]** | +8.3 [-5.1, 19.0] | **-39.2 [-45.5, -29.7]** |
| Qwen2.5-VL-3B | **+35.5 [27.1, 45.0]** | **+34.6 [28.1, 41.9]** | **+15.7 [4.5, 22.2]** | **-33.7 [-41.8, -25.9]** |
| Qwen2.5-VL-7B | **+44.9 [33.1, 53.1]** | **+38.7 [26.9, 47.0]** | **+29.6 [14.3, 43.3]** | **-39.9 [-51.5, -25.7]** |
| InternVL3-8B | **+40.2 [31.0, 49.3]** | **+32.5 [23.8, 41.2]** | **+34.0 [12.6, 46.8]** | **-51.9 [-61.7, -33.0]** |

O1, O2, X2 hold in 4 of 4, X1 in 3 of 4 (Holm). With the object erased the boost still recovers 5.1, 5.6, 6.0 and 11.5%: an upper bound of the context's part.
Weak spots: in InternVL3-8B isolation "recovers" 31.1% with the object erased; the fall with context is not monotone (LLaVA-1.5 and Qwen2.5-VL-3B peak at 25%);
same misses as A1, so this explains A1 and does not replicate it. Deviation: the first scoring omitted the Holm correction the spec requires; added afterwards, no verdict changed.

## 9. VPFC, our reimplementation (`outputs/omission/vpfc.json`; spec `2026-12-30-vpfc-baseline.md`): no clear difference

| Model | Recall unedited | Self-located | VPFC tuned | V1: self minus VPFC | V2: VPFC minus unedited |
|---|---|---|---|---|---|
| LLaVA-1.5-7B | 82.7 | 81.8 | 83.0 | -1.2 [-2.3, 0.2] | +0.3 [-0.4, 0.8] |
| Qwen2.5-VL-3B | 85.2 | 84.0 | 84.4 | -0.4 [-1.4, 2.1] | -0.8 [-3.7, 0.3] |
| Qwen2.5-VL-7B | 81.9 | 81.9 | 81.5 | +0.5 [-1.2, 3.3] | -0.5 [-2.8, 0.9] |
| InternVL3-8B | 96.8 | 96.9 | 96.9 | +0.0 [-0.5, 0.4] | +0.1 [-0.3, 0.3] |

V0 passes in 4 of 4; V1 is unclear in 4 of 4; V2 holds in 0 of 4. Neither box-free method raises recall at matched FPR. No public code: head choice and steering
on all text tokens are ours. A separate scorer agrees on tuned VPFC exactly and on published VPFC within 0.3 points (it puts the cutoff at the edge, not the middle, of the same gap).
