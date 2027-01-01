# Where omission is born: stage-wise evidence flow in LVLMs

For the current manuscript, caption evaluation and code map, see [the architecture guide](architecture_bn.md) and [paper](../paper/icml.tex). This record covers the earlier phases.

Branch `omission`. Spec and pre-registered rules R1–R5:
`docs/superpowers/specs/2026-11-28-omission-flow-design.md`. Everything below is the reproduction path; numbers
live in generated files only (`outputs/omission/summary.md`, `paper/tables/*.tex`).

## Question

When a vision-language model says "no" to an object that is in the image, at which stage does the evidence go
missing? The stages are the vision encoder (E), the projector (P), the decoder at the image positions (I at L/4,
L/2, 3L/4), the last token (Q) and the output (O). And is the visual token budget the cause?

| Rule | Claim it tests |
|---|---|
| R1 | Can a stage probe outperform the output margin? |
| R2 | Coverage law: P(miss) falls with log2(1 + visual tokens covering the object), on every model |
| R3 | What changes when the same images are processed with different views? |
| R4 | Taxonomy of misses: out of view / visible with E at or below threshold / visible with E above threshold |
| R5 | EBR (evidence-budgeted re-reading): escalate uncertain items to the rich configuration at ≤ 1.5× cost |

## Models and configurations

| Model | Precision | Earlier config | Interventions |
|---|---|---|---|
| LLaVA-1.5-7B | fp16 | `base` (HF centre crop) | `pad` (original LLaVA pad), `tiles` (pad view + 2×2, 5 passes) |
| Qwen2.5-VL-3B | bf16 | `base` | `half`, `high` (×0.5 / ×2 pixels) |
| Qwen2.5-VL-7B | LLM.int8 | `base` | `half`, `high` |
| InternVL3-8B | LLM.int8 | `base` (tiled, processor default) | `low` (one tile) |
| Qwen2.5-VL-3B | LLM.int8 | `base`, margins only | quantisation control for the 7–8B models |

## Pipeline

```bash
# 1. token geometry (CPU)
.venv/Scripts/python.exe -u scripts/om_geometry.py
# 2. capture (GPU, resumable; prefix-cached; earlier configs are cross-checked against outputs/readback)
bash scripts/om_queue.sh                     # every model:config, sequential
# 3. probes, the int8 control, captions (GPU; two lanes)
bash scripts/om_queue2.sh
# 4. analysis (CPU)
.venv/Scripts/python.exe -u scripts/om_captions_eval.py
for m in llava qwen qwen7b internvl; do .venv/Scripts/python.exe -u scripts/om_analyze.py --model $m; done
for m in llava qwen qwen7b internvl; do .venv/Scripts/python.exe -u scripts/om_sensitivity.py --model $m; done
.venv/Scripts/python.exe -u scripts/om_followups.py
.venv/Scripts/python.exe -u scripts/om_report.py      # summary.md, figures, int8_control.json
.venv/Scripts/python.exe -u scripts/om_tables.py      # paper/tables/*.tex
```

Tests: `.venv/Scripts/python.exe -m unittest tests.test_omission`.

Final pass: `bash scripts/om_finalize.sh` runs on the CPU and regenerates everything that step 4 produces, from the
saved stores. It first runs the tests and `om_geometry.py --check`, which recomputes the token geometry of every
configuration and requires it to equal the saved files exactly.

### Implementation checks (recorded in each `run.json`)

- **Prefix caching.** The image prefix is run once and every question reuses its KV cache. Eight full uncached
  forwards per split are compared with the cached margins (Table `checks_cached`).
- **Read-back cross-check.** In each model's earlier configuration, every cached margin is compared with the
  uncached feature stores of the read-back study. fp16/bf16 must have ≥ 99.9% of items within tolerance. int8
  must have decision agreement ≥ 99%, mean |Δ| ≤ 0.3 and |ΔAUROC| ≤ 0.2. For int8 models, DASH-B (one question per image)
  is scored with uncached forwards in every configuration. The cached int8 path drifted from the uncached one there
  by up to 2.25 in margin. That was diagnosed on 151 items as int8 numerics, not a capture error; see the spec's
  amendment log.
- **int8.** LLM.int8 picks outlier columns from the whole call's activations, so cached and uncached int8 forwards
  differ slightly. Every configuration of a model therefore uses the same cached path.

### Probes

The MIL probes use log-sum-exp pooling over the object's tokens. They are fitted at full dimensionality with
L-BFGS. τ ∈ {mean, 4, 1, 0.25, 0.1, 0.05} and λ ∈ {1e-4, 1e-3, 1e-2} are selected on dev, warm-started along the
λ path. Supervision is "matched" (the POPE question's object). "Full" (all 80 labels) is fitted for E and P only,
as an upper estimate. `om_sensitivity.py` refits every probe whose λ falls at the grid edge on a grid extended to
1e-6 and reruns the analysis into `analysis_l2ext.json`. That run is descriptive; the pre-registered grid stays
primary.

`TokenSet` holds the token stores on the GPU when they fit (`--resident-gib`). Otherwise it streams pinned chunks
(`--chunk-tokens`). With 4096-d stores, streaming is I/O-bound, so fit P/I probes while the GPU is otherwise
free.

## Outputs

| Path | Content |
|---|---|
| `outputs/omission/<model>/<config>/<split>/` | ragged token stores and margins |
| `outputs/omission/<model>/<config>/probes/` | probe weights and dev selection (`*.json`, `*.npz`) |
| `outputs/omission/<model>/analysis.json` | R1–R5 with image-clustered bootstrap CIs (2000) |
| `outputs/omission/captions.json` | CHAIR, recall and the coverage law in captions |
| `outputs/omission/summary.md`, `figures/` | cross-model summary, figures |
| `paper/tables/*.tex` | every number the paper prints |
| `release/icml2027_paper.zip` | self-contained ICML paper package: source, tables, figures, `.bbl`, PDF (`scripts/om_package_icml.py`) |

## Results

Full numbers with CIs: `outputs/omission/summary.md`, `paper/tables/*.tex`, the paper (`paper/icml.pdf`). The
verdicts under the pre-registered rules:

| Rule | Verdict | Key evidence |
|---|---|---|
| R1 | **No matched reader meets the R1 ranking criterion in any model** | Every token stage ranks presence below the answer (E, matched supervision: −1.8 to −3.2 AUROC points). The last-token probe Q matches the answer within 0.5 points. Qwen2.5-VL-7B's Q beats the answer on small objects (+8.8 [+2.1, +14.0]); this is reported separately and is not part of the verdict. |
| R2 | **Coverage law holds, 10 of 10 configurations** | Slopes are negative with CI < 0 everywhere. Across the four models, one common slope fits (slope-only LRT p = 0.34) but intercepts differ, so a fully shared curve is rejected (p < 0.001). On area the models lie much further apart. Across views on the same images, coverage predicts the intervention's miss rate in 3 of 6 cases; it over-predicts the ×2 benefit and InternVL's one-tile cost. |
| R3 | **Lower resolution reduces recall in the Qwen comparisons** | Halving Qwen's resolution: recall −15.3 (3B) and −14.6 (7B), FPR unchanged. InternVL with one tile: −3.8 [−6.0, −1.7]. LLaVA `tiles`: recall +21.0 but FPR +7.7. `pad` and ×2 give small gains that miss the pre-registered bar. |
| R4 | **"Visible with E at or below threshold" is the largest class in every model** | 45% for LLaVA, which also has 37% out of view through the HF centre crop; 65% / 78% for Qwen 3B / 7B; 74% for InternVL, but of only 19 misses. |
| R5 | **EBR does not work, 0 of 4 models (not claimed)** | Repaired misses and new false "yes" answers fall into the uncertainty band in similar shares. For InternVL none of the flips fall inside the band. |

Additional analyses:

- **Sensitivity.** With the L2 grid extended to 1e-6, no R1 verdict changes, and the largest change in any stage's ΔAUROC is 0.98 points (`analysis_l2ext.json`, sensitivity table).
- **int8 control.** Qwen2.5-VL-3B in int8 vs bf16: RePOPE +0.01, DASH-B −0.07 AUROC.
- **Captions.** The coverage law carries over to free generation: in all 8 of 8 captioned configurations the
  omission slope is negative with its CI below 0, ranging from −0.41 to −0.60. Recall changes with the richer view
  are LLaVA pad +1.4, Qwen-3B ×2 +2.1, Qwen-7B ×2 +0.9 and InternVL tiled +3.2. Only Qwen-3B's and InternVL's are
  above 0. No model shows a CHAIR_i change distinguishable from 0. InternVL's tiled view was captioned partly at
  batch 4 (see the spec's amendment log).
- **Reproducibility.** `om_finalize.sh` regenerated every number from the saved stores on 2026-12-07. The token
  geometry of all 12 configurations, recomputed from scratch, equals the saved files exactly.

## Review follow-ups (2026-12-08)

An external review asked whether R1 is an artefact of the answer's AUROC ceiling or of weak probes. Everything
below was added after evaluation. None of it changes a pre-registered rule or verdict, and the read-out and
encoder tests on fresh data have their own pre-registration
(`docs/superpowers/specs/2026-12-08-readout-fresh-test.md`).

| Analysis | Script, output |
|---|---|
| Small-object headroom: stage vs answer AUROC with the smallest fifth of positives | `om_analyze.py` (`small_auroc`) |
| Object-prior control: pooled vs within-category AUROC | `om_prior_check.py`, `prior_check.json` |
| Probe learning curve (375, 750 images) | `om_probes.py --train-fraction`, `analysis_lc*.json` |
| 6,000 probe-train images (4,500 new, disjoint) | `om_data_x.py`, `om_run.py --splits probe_train_x --stages E P`, `om_probes.py --extra-train`, `analysis_x.json` |
| Non-linear (token-MLP) encoder probe | `om_mlp_probe.py`, `analysis_mlp.json` |
| R4 with the 80-label encoder probe | `om_analyze.py --r4-probe E_full`, `analysis_r4full.json` |
| Fresh 1,000-image test (read-out F1–F3, encoder F4–F5) | `om_data_fresh.py`, `readback_extract.py --splits fresh`, `om_fresh_eval.py`, `fresh_readout.json` |

Run order: `scripts/om_review_queue.sh` (`scripts/om_resume.sh` resumes it after an interruption), which ends with
`scripts/om_scale_queue.sh`. The queues run with the Hugging Face hub offline.

Findings so far (POPE test, RePOPE labels):

- **The matched probes are short of training data.** Encoder AUROC minus answer AUROC rises from −4.6 to −7.3
  points at 375 images to −1.8 to −2.5 at 1,500 and −0.6 to −1.9 at 6,000. The 80-label probe is within −0.2 to −0.5
  points of the answer at 1,500 images. At 6,000 it rises above LLaVA-1.5's answer (+0.79 [+0.14, +1.48], below the
  1-point margin) and stays level for Qwen2.5-VL-3B/7B (−0.04, −0.22). R1's verdict is unchanged in all three models.
- **Small objects.** With only the smallest fifth of objects as positives, the answer drops to 91.5–98.1 AUROC. No
  linear token-stage probe beats it there. The last-token probe Q does (+1.5 to +2.0 points in three models), but
  within category, Qwen's gain shrinks to about +0.5 to +0.7 points; LLaVA's survives (+2.9).
- **R4 with the 80-label encoder probe.** "Visible with E at or below threshold" stays the largest class in every model; Qwen2.5-VL-7B
  moves from 78% to 64%.
- **The non-linear encoder probe** (6,000 images) beats LLaVA-1.5's answer: +1.03 [+0.40, +1.68] on all questions,
  +2.83 on the smallest objects (within category +0.66 and +3.04). For Qwen2.5-VL-3B it does not (−0.43 and
  +0.20). The fresh-data test (F4/F5) decides whether this holds out of sample.
