# Probe read-out: baselines, template robustness, transfer to AMBER (spec, 2026-12-28)

Written before any of the scores below exist. It adds controls to the pre-registered read-out test
(`2026-12-08-readout-fresh-test.md`, rules F1-F5) and does not change F1-F5 or their verdicts.

## Scores

Per model (LLaVA-1.5-7B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-8B), with the probe Q and threshold tau_Q of the
fresh test, unchanged (same layer, L2 and probe-train fit):

- **O**: the answer margin LSE(z_yes) - LSE(z_no) (already saved for the fresh set).
- **O+prior**: logistic stacker on [O, out-of-fold object-identity prior], fitted on probe_train only
  (`fcct.rb_claims._object_prior`). A per-category recalibration of the answer with the probe's own labels.
- **VCD** (Leng et al. 2024): first-token contrast (1+a) z(v) - a z(v') with the adaptive plausibility constraint,
  a = 1, b = 0.1, v' = forward-diffusion noise at step 500 (`configs/rethink.json`), seed per sample id. Margin
  as for O.
- **Template 2**: every fresh question rephrased as "Does the image contain a/an {object}? Answer with yes or no."
  O2 is the answer margin under it; Q2 is the *unchanged* probe Q applied to the template-2 hidden state.
- **AMBER existence**: for each of AMBER's 1,004 generative images, up to 3 annotated present objects (`truth`)
  and up to 3 annotated absent hallucination targets (`hallu`), sampled with Random(2812), asked with the fresh
  test's template. Each object is marked in-COCO if its name is one of COCO's 80 category names.

## Rules (per model; "small" = smallest area fifth of fresh positives, as in F2)

- **B1 (not recalibration).** At the answer's dev FPR (thresholds set on dev for Q and O+prior), Q's small-object
  recall on the fresh set exceeds O+prior's: paired image-clustered bootstrap CI of the difference > 0.
- **B2 (beats VCD).** At matched FPR on the fresh set (each score thresholded so its fresh FPR equals O's),
  Q's small-object recall exceeds VCD's: CI > 0. VCD at its native threshold (margin > 0) is reported too.
- **B3 (template).** Under template 2, at matched fresh FPR (Q2 thresholded at O2's fresh FPR), Q2 recalls
  >= 3 points more small objects than O2 with CI > 0.
- **B4 (transfer).** On AMBER existence questions, at matched FPR (Q at O's AMBER FPR), Q's recall exceeds O's
  with CI > 0 (B4a: all objects; B4b: objects outside COCO's 80 categories), and Q's within-category AUROC is not
  worse than O's by more than 0.5 (CI lower bound > -0.5). Q's recall and FPR at the COCO-dev threshold tau_Q are
  reported descriptively (no box areas exist for AMBER, so there is no small-object subset).
- **B5 (descriptive).** On the POPE test set (RePOPE labels, unique questions), small-object recall at matched FPR
  of Q against the IRI variants and VCD scores saved by the earlier rethink study (LLaVA-1.5; Qwen2.5-VL-3B has
  IRI only).

Bootstrap: 2,000 image-clustered resamples, seed 17. Multiplicity: Holm at family-wise 0.05 over the four models
within each rule, using bootstrap two-sided p-values (2 x the share of resamples on the wrong side of zero),
reported next to the CI verdicts; the pre-registered F-rules are also reported with Holm-adjusted p-values.

## Claims

The probe read-out is claimed "not a recalibration" where B1 holds, "stronger than VCD" where B2 holds,
"template-robust" where B3 holds and "transfers beyond COCO's vocabulary" where B4a and B4b hold. Each failure is
reported as such.
