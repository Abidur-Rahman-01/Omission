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

- A1, A3 (competition at reading), A4 and A6 hold in 4 of 4, and in the 3 of 3 that pass V0. Holm p < 0.001 (0 of 2,000 resamples).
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
| Generality | Four VLMs, 3-8B, presence questions | A1 | InternVL3-8B fails V0; other tasks and designs pending |

## 4. Not done

- **GPT-6 Luna label audit**: rules and code committed, zero answers obtained (no API credits). Nothing may cite it.
- Free-form VQA (G0-G3): running. New architectures, synthetic token coverage, matched nulls, label-free correction: not run.
- `tests/test_readback.py::test_registry_keys_and_windows` fails: its expected model list predates `qwen3b_int8`. No result depends on it.
