# Review response: in-domain transfer, label cost, answer-head baselines, taxonomy sensitivity, fifth model

Written 2026-12-28, after B1–B5 and before any score below was computed. Nothing here changes a rule or verdict of
R1–R5, F1–F5 or B1–B5. Every analysis reuses the fresh-test probe Q (layer, ℓ2, development threshold τ_Q), the
fresh set, the AMBER existence set and the bootstrap of `scripts/om_baselines_eval.py` (2,000 image-clustered
resamples, seed 17, two-sided p, Holm over models per rule). "Matched FPR" thresholds a score at the answer's FPR on
the evaluation set; "development thresholds" are set on the COCO development set at the answer's development FPR.

## B6 — in-domain AMBER probe (reviewer Q2)

Question: does the hidden state hold presence evidence the answer misses on AMBER, given AMBER labels?
- 5-fold cross-fitting on AMBER, folds by image (seed 17). In each fold a linear probe on the saved AMBER hidden
  state (the fresh-test probe's layer and ℓ2) is fitted on four folds and scores the fifth: Q_in.
- Competitor fitted on the same folds: O+prior_in, a logistic stacker on [answer margin, out-of-fold object prior]
  (the B1 construction with AMBER objects as the vocabulary).
- **B6a** holds for a model if Q_in − O recall at matched FPR has CI > 0 and Q_in − O within-category AUROC has CI
  lower bound > −0.5. **B6b**: Q_in − O+prior_in recall at matched FPR, CI > 0.
- Reported, not ruled: the same on non-COCO objects; held-out-category variant (folds by object name) for B6a.

## B7 — label efficiency (reviewer Q3), descriptive

- Probe-training subsets of n ∈ {100, 250, 500, 1000, 2000, 4500, 9000} questions, sampled by image (whole images
  until n is reached), 10 seeds each (9000: the full set, one seed). Same layer and ℓ2; τ_Q on the full development
  set at the answer's development FPR (the development set is labelled too, and the paper says so).
- Report, per n: mean and range over seeds of the F2 statistic (small-object recall of Q minus the answer on fresh
  images) and of the same statistic for O+prior fitted on the same subset.

## B8 — answer-side baselines (reviewer Q1, W3)

Fitted on the probe-training questions, thresholded at development thresholds, evaluated on the fresh set:
- **Per-category Platt**: logistic regression on the margin with a per-category intercept and slope (ℓ2 on the
  per-category deviations from a shared slope/intercept, weight chosen on development AUROC from {1e-4 … 1}).
- **Contextual calibration** (Zhao et al., 2021): the margin minus the margin of the same question asked about a
  content-free image (mean over a black, a white and a mid-grey 640×480 image, the COCO median size, processed by the model's default configuration). Needs the GPU.
- **Answer-head fine-tuning**: the yes/no rows of the unembedding (all surface forms) and a bias, fitted on the
  final-layer state (after the final RMSNorm) with binary cross-entropy, initialised at the pretrained rows and
  ℓ2-penalised toward them (sum of squared deviations; weight on development AUROC from {1e-4 … 1e2}, wider than the probes' grid because the penalty is summed over every hidden dimension and up to 1 cannot hold the rows near the pretrained head). Because the yes/no margin depends only on
  those rows, this is the strongest head-only fine-tune for this task (cf. Li et al., 2026, who tune the LM head).
- **Final-layer probe**: an unconstrained linear probe on the same final-layer state (ℓ2 on development AUROC).
- **B8** holds for a model if Q − (best of Platt, contextual calibration, head fine-tune by development AUROC)
  small-object recall at development thresholds has CI > 0. Reported: every score at matched fresh FPR, and F1's
  within-category AUROC on small objects for each.
- Interpretation fixed in advance: if the head fine-tune or the final-layer probe matches Q, the lost evidence is
  still present after the last layer and only the unembedding read-out is at fault; if Q beats both, evidence is
  lost in the layers between Q's layer and the last.

## R4s — taxonomy sensitivity (reviewer Q5), descriptive

- R4 shares (out of view / not encoded / lost downstream) with the encoder threshold set at 0.5×, 1× and 2× the
  answer's FPR, for every saved encoder probe (matched, full-label, 4× data, MLP where saved).
- The paper's headline range becomes the range over these settings, with the primary setting named.

## R2b — fifth model (reviewer Q4)

- HuggingFaceTB/SmolVLM-Instruct (SigLIP encoder, image splitting into 384-px tiles plus a global view, ×9 pixel
  shuffle to 81 tokens per tile, SmolLM2 language model, bf16), its Hugging Face default configuration, the POPE
  test with RePOPE labels and the R2 definitions unchanged; coverage through its real processor, verified as for the
  other models.
- **R2b** holds if the slope b of log2(1+k) has CI < 0. **Common slope**: with the five default configurations, a
  model-specific slope does not improve on one common slope (likelihood-ratio p > 0.05). Prediction: both hold.
- It is a fifth developer, encoder, language model and token compression, still a tiling front end; the paper says
  so.
