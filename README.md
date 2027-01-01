# Omission

**Missed but Still Readable: Vision-Language Models Lose Encoded Objects in Context**

This repository holds the code, pre-registration specs and LaTeX source for a study of *object omission*: a
vision-language model (VLM) answers "no" although the object is visible in the image.

## The question

When a VLM denies a visible object, was the object never encoded, or was it encoded and then not used? The two cases
need different fixes: more or better pixels in the first, a better way of reading the image in the second. An encoder
probe cannot settle this, because a probe that fails may simply be a weak reader. So we test the model itself.

We keep the image, every visual token and the question unchanged, and raise **only the attention that the question
pays to the missed object's visual tokens**. The tokens are located with ground-truth COCO boxes.

## Main findings

1. **Many missed objects are still readable.** The attention boost recovers 42–44% of in-view misses in the three
   open models that pass the fidelity check (57% in InternVL3-8B, which narrowly fails it), against 0–3% without the
   edit. The same boost on a same-shaped footprint elsewhere recovers 3–11%.
2. **The rest of the image competes with the object.** Letting the question read only the object's tokens recovers
   31–61% of misses. Stopping those tokens from reading the other visual tokens recovers only 1–5%.
3. **Token coverage predicts misses.** The more visual tokens an object covers, the less likely it is to be missed, in
   all 10 image configurations.
4. **Part of the evidence reaches the last prompt token but is not read.** A linear probe there recovers small objects,
   but it needs labels from the target domain, and per-category recalibration gets much of the same gain.

This is a causal finding about yes/no presence questions. It is **not a repair**: the boost needs ground-truth boxes,
and it does not carry over to open or counting VQA questions.

### Misses recovered at a matched false-positive rate

| Model | Misses | No edit | Boost elsewhere | Boost on the object |
|---|---:|---:|---:|---:|
| LLaVA-1.5-7B | 460 | 0% | 3% | **42%** |
| Qwen2.5-VL-3B | 485 | 1% | 5% | **44%** |
| Qwen2.5-VL-7B | 483 | 1% | 3% | **43%** |
| InternVL3-8B (fails fidelity check) | 209 | 3% | 11% | **57%** |

SmolVLM and Idefics3-8B pass the fidelity check and each recover 40%.

GPT-6 Luna, a closed model, can only be directed from outside. Stating the object's coordinates recovers 30% of its
misses against 23% for another object's coordinates, below the 10-point gap set in advance, so the primary test fails.
A red outline (secondary test) recovers 57% against 23%, but it changes the image, so it is only suggestive.

## Methodology

```mermaid
flowchart LR
    V["V: image after<br>resize / crop / tile"] --> E["E: vision<br>encoder"]
    E --> P["P: projector"]
    P --> I["I: LLM image<br>tokens"]
    I --> Q["Q: last prompt<br>token"]
    Q --> O["O: yes / no<br>answer"]
```

### Models

| Model | Image front end |
|---|---|
| LLaVA-1.5-7B | CLIP encoder, fixed 336×336 input, 576 tokens |
| Qwen2.5-VL-3B and 7B | Native resolution, one token per 28×28 pixels |
| InternVL3-8B | Dynamic 448×448 tiles plus a thumbnail, 256 tokens per tile |

The 7–8B models run in LLM.int8, with a bf16 control on Qwen2.5-VL-3B.

### Data

| Split | Content | Use |
|---|---|---|
| Probe training | 9,000 presence questions, 1,500 COCO val2014 images | Fit probes |
| Development | 2,252 questions, 500 images | Select settings and thresholds |
| POPE test, RePOPE labels | 500 images, 4,779 unique questions | Main test |
| Fresh COCO | 1,000 new images (restoration uses 2,000 held-out images) | Pre-specified confirmation |
| DASH-B | 2,682 verified questions | Transfer check |

### Steps

1. **Measure each miss.** The answer margin is the log-sum of the "yes" token logits minus that of the "no" tokens.
2. **Token coverage `k`.** Push each object's box mask through the configuration's exact resize, crop and tiling, and
   count the visual tokens it touches.
3. **Stage probes.** Linear probes read presence at E, P, I and Q. Token stages use multi-instance pooling, so one
   token can carry a small object. A probe only gives a lower bound on the evidence present.
4. **Attention restoration (main test).** In every decoder layer, multiply the text-to-object attention weights by
   α (16–64, fixed on separate images) before normalisation. A miss is recovered if its margin passes a threshold set
   on absent objects that receive the same edit, at the unedited model's false-positive rate.
5. **Controls.** The same footprint moved elsewhere, as many random tokens, another object's tokens, the object
   erased from the image, and an unedited rerun that must repeat the saved answers (at least 99%).
6. **Isolation.** Keep the object's tokens and replace all other visual tokens with those of a blank image. This shows
   whether the object's tokens can support the answer on their own.
7. **Read-out test.** A probe on the last prompt token is compared with the answer on small objects, within category,
   on fresh images.

Confidence intervals are 95% image-clustered paired bootstraps (2,000 resamples). Decision rules were committed
before their tests were scored, and amendments are listed in the paper's appendix. Git commit order is the only
evidence of timing; no external registry was used. The specs are in
[docs/superpowers/specs](docs/superpowers/specs/).

### Code for the main tests

| Test | Scripts |
|---|---|
| Token geometry | `om_geometry.py` |
| Attention restoration | `om_restore_plan.py`, `om_restore_gpu.py`, `om_restore_eval.py`, `om_restore_verify.py` |
| Isolation | `om_w1_plan.py`, `om_w1_gpu.py`, `om_w1_eval.py` |
| Read-out on fresh images | `om_data_fresh.py`, `om_fresh_eval.py` |
| Read-out baselines and transfer | `om_baselines_gpu.py`, `om_baselines_eval.py` |
| GPT-6 Luna evidence use | `om_luna_use.py` |

All are in [scripts/](scripts/). Each file's header gives its command and the spec it follows.

## Limitations

- The restoration test uses ground-truth boxes, so it shows cause and gives no deployable gain.
- Results cover yes/no presence questions; the coverage trend is measured on COCO only.
- InternVL3-8B narrowly misses the fidelity rule (98.7% agreement), so its result is supportive only.
- The read-out repair needs about a thousand labelled questions from the target domain.

The full list is in the paper's limitations section. The manuscript is [paper/icml.tex](paper/icml.tex).

## Earlier studies in this repository

The omission study grew out of two earlier ones:

- **FCCT / IRI reproduction** on LLaVA-1.5-7B ([docs/fcct_reproduction.md](docs/fcct_reproduction.md)). The causal
  tracing reproduces qualitatively and the POPE baseline is within 1 point, but the mitigation gain does not
  reproduce (+0.1 to +1.8 points against about +6 reported).
- **Evidence read-back and latent-knowledge audit** ([docs/readback.md](docs/readback.md)). The pre-registered verdict
  is NO-GO on both models, and fewer than half of POPE's "missed objects" are real misses under RePOPE labels.

The first omission analyses (R1–R5) are described in [docs/omission.md](docs/omission.md). The
[Bangla code guide](docs/architecture_bn.md) follows the code from data preparation through caption evaluation.

## FCCT evaluation matrix

[fcct_matrix/](fcct_matrix/) holds a second, separate FCCT / IRI implementation with an evaluation matrix of the FCCT
paper's tables (`bench.py`) and the `rfcct` package. It was developed on `main` before the omission work was merged, and
it is kept whole: it has its own `src/`, `configs/`, `tests/` and [README](fcct_matrix/README.md). Run its commands from
inside that folder.

## Installation

Python 3.12. Install the PyTorch CUDA build for your GPU first, then the pinned requirements. The tested build is
Windows, PyTorch 2.7.0 with CUDA 12.8 (needed for RTX 50-series GPUs) on one 16 GB RTX 5080.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_fcct.py --paper --pope --annotations-fast --model
.\.venv\Scripts\python.exe fcct.py prepare --download-images
```

Asset checksums are recorded in `docs/fcct_*lock.json`. The extended experiments require additional model checkpoints, benchmark data and dependencies. See the [architecture guide](docs/architecture_bn.md) for the prerequisites.

## Running the studies

### 1. FCCT / IRI

```powershell
.\.venv\Scripts\python.exe fcct.py check            # needs >= 14 GiB free GPU memory
.\.venv\Scripts\python.exe -u fcct.py run           # trace, fit recovery rates, POPE regular + IRI, report
.\.venv\Scripts\python.exe -u fcct.py ablate --rr-weighting uniform --protocol vcd_sampling
```

`run` peaks at 13.8 GiB in FP16 and resumes after an interruption. Code, configuration, package or dataset changes
refuse resume. On one RTX 5080, tracing takes 3.5 h and each POPE protocol about 55 min. The dataset has 500
tracing images (1,371 object questions) and 500 disjoint POPE images (9,000 questions). Results go to
`outputs/fcct/report/` and `outputs/fcct/ablations/summary.json`.

### 2. Evidence read-back and audit

```powershell
.\.venv\Scripts\python.exe -u scripts/readback_data.py                      # requires val.jsonl from study.build_valset
.\.venv\Scripts\python.exe -u scripts/readback_extract.py --model llava     # also --model qwen
.\.venv\Scripts\python.exe -u scripts/readback_analysis.py --model llava    # dev selection + one test evaluation
.\.venv\Scripts\python.exe -u scripts/readback_diagnosis.py --model llava   # RePOPE audit, size, yes-shift
.\.venv\Scripts\python.exe -u scripts/readback_generate.py --model llava    # live generation check
.\.venv\Scripts\python.exe scripts/readback_report.py                       # outputs/readback/summary.md
```

The audit extension (`readback_claims.py`, `readback_dashb.py`, `readback_swaps.py`, `readback_eas.py`) and the
decoding comparison (`rethink.py`) are described in `docs/readback.md`.

### 3. Omission

These are the original R1–R5 stages. For the fresh test and caption editor, follow the [code guide](docs/architecture_bn.md).

```bash
.venv/Scripts/python.exe -u scripts/om_geometry.py      # 1. token geometry (CPU)
bash scripts/om_queue.sh                                 # 2. stage capture, every model:config (GPU, resumable)
bash scripts/om_queue2.sh                                # 3. probes, int8 control, captions (GPU)
bash scripts/om_finalize.sh                              # 4. all analyses, report, tables, figures (CPU)
```

`om_finalize.sh` runs the unit tests and recomputes the token geometry of every configuration, which must equal
the saved files exactly. It then regenerates R1–R5, the caption metrics, `outputs/omission/summary.md`, the figures
and the tables supported by the available saved stores. Later GPU queues (`om_queue3.sh`, `om_queue4.sh`,
`om_queue_int8_dashb.sh`) add the 7–8B models and the int8 DASH-B scoring. See `docs/omission.md` for the per-step
commands, implementation checks and probe settings.

## Paper

```bash
cd paper && latexmk -pdf icml.tex                         # paper/icml.pdf
cd .. && .venv/Scripts/python.exe scripts/om_package_icml.py
```

The manuscript is the ICML 2027 paper, [paper/icml.tex](paper/icml.tex), with its text in
[paper/icml_sections](paper/icml_sections/) and its bibliography in [paper/refs.bib](paper/refs.bib). The tables and
the numbers in the text come from the generated files in [paper/tables](paper/tables/). It also builds with Tectonic
(`tectonic --keep-intermediates icml.tex`, which keeps the `.bbl` that packaging needs).

The packaging script writes two archives under release/.

- icml2027_paper.zip includes the anonymized source, bibliography, style files, tables and figures.
- icml2027_supplement.zip includes the anonymized code, tests, settings, pre-registration specs and derived results.

`icml.tex` currently builds the anonymous review version. The built PDF is [paper/icml.pdf](paper/icml.pdf).

Page breaks depend on the TeX engine and fonts. Check the page limit in the final build.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- `tests/test_fcct.py` covers numerical recovery, IRI normalisation and caching, real tiny-Transformer decoder
  integration, dataset isolation, download integrity and reporting.
- `tests/test_readback.py` covers metrics, bootstrap and stacking, split disjointness and the exact reproduction
  of the dev set, residual capture, the RePOPE label audit, the EAS test, DASH-B and image swaps.
- `tests/test_omission.py` covers token geometry, prefix-cached capture, the multi-instance probes and the analyses.

Engineering checks do not establish the reproduction of benchmark results. The trained 7B checkpoint check is
saved in `outputs/fcct_engineering_smoke.json`.

## Project layout

```text
fcct.py                       FCCT command line
src/fcct/                     Library code
  core.py, experiment.py,       FCCT tracing, IRI, provenance, reporting
  llava.py, report.py, ...
  vlm.py, qwen.py               Model backends (fp16/bf16 and LLM.int8)
  study.py                      Multi-model "rethink" stages (decoding comparison)
  rb_*.py                       Read-back study and audit
  om_*.py                       Omission study: views, capture, probes, analysis, CHAIR
scripts/                      Entry points: setup_fcct, readback_*, rethink*, om_*
configs/                      Frozen settings and published comparison values
tests/                        Unit tests for all three studies
docs/                         Per-study results and protocols; asset locks
docs/superpowers/specs/       Pre-registered designs, with amendment logs
docs/superpowers/plans/       Implementation plans
paper/                        LaTeX source, result tables and publication figures
release/                      Packaged paper (zip)
fcct_matrix/                  Separate FCCT evaluation matrix, with its own code and tests
reports/, research_notes/     Novelty audit and related-work notes
FCCT_IRI_paper.md             Reference text of the reproduced paper
```
