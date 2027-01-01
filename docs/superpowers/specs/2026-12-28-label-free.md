# A label-free presence read-out (L1–L3)

Written 2026-12-28, after B9/B10 (docs/superpowers/specs/2026-12-28-head-edit.md: the COCO-fitted refit does not
transfer to AMBER and harms other yes/no questions as a weight edit) and before any score below was computed.
Nothing here changes an earlier rule or verdict.

## Motivation

M1 found the small-object evidence in the final hidden state, outside the direction the yes/no answer reads. The
supervised read-outs need labels from the target domain (B4, B6, B9). If a read-out can learn a better direction from
the model's own confident answers, it needs no labels and can be fitted on unlabeled questions of any dataset.

## The read-out (SC: self-confident pseudo-labels)

- **State.** The final post-RMSNorm last-token state z (B8's construction; index L of the feature stores, AMBER from
  `scripts/om_review_gpu2.py`). Chosen without labels: it is the state the answer itself reads.
- **Pseudo-labels.** On a pool of unlabeled questions, ŷ = 1[margin > 0]. Within each pseudo-class keep the questions
  whose |margin| is at least that class's median |margin| (the confident half of each class).
- **Fit.** `Logistic` (ℓ2 on standardised features) with ℓ2 = 1e-2, fixed in advance, no tuning.
- **Threshold (deployable, label-free).** τ_SC is set so that SC's yes-rate on an unlabeled calibration pool equals
  the answer's yes-rate (margin > 0) on that pool.
- **Variant (reported, not ruled):** SC-all, every pseudo-label kept.

No human label is used for the state, the pseudo-labels, the fit, the penalty or the threshold. Labels are used only
to evaluate.

## Rules

Bootstrap: 2,000 image-clustered resamples, seed 17; Holm over the four models per rule. A rule is a general
finding if it holds in ≥ 3 of 4 models.

**L1 (COCO, in domain).** Pool: probe-training questions (labels ignored); calibration pool: development questions
(labels ignored). On the fresh set, small objects: within-category AUROC SC − answer has CI > 0, **and**
small-object recall SC − answer at τ_SC has CI > 0 while the FPR change at τ_SC is ≤ +1.0 point (estimate).

**L2 (transfer, COCO → AMBER, no AMBER data in the fit).** The L1 read-out and τ_SC applied to AMBER existence
questions. Recall of present objects SC − answer at the answer's AMBER FPR (B4's construction) has CI > 0 and the
within-category AUROC difference has lower bound > −0.5.

**L3 (fitted on unlabeled AMBER).** 5-fold cross-fitting by image (seed 17; B6's folds): SC fitted on the pseudo-
labels of four folds scores the fifth; τ_SC from the answer's yes-rate on the four training folds. Same test as L2.
Also reported: non-COCO objects, recall and FPR at τ_SC, and SC against the supervised AMBER probe Q_in of B6.

## Also reported

L1–L3 for SC-all; SC on AMBER's other yes/no questions is not needed (SC is a separate read-out for presence
questions, not a weight edit), but its agreement with the answer on presence questions (flip share) is reported.

## Second attempt: the model's own look-again view as teacher (LA1–LA3)

Added 2026-12-28 after SC's results (L1 0/3, L2 1/3 with +0.4 points, L3 0/3 of the three models then scored;
SC agrees with 98–99% of its confident pseudo-labels and relearns the answer), before any LA score was computed.
This is the last label-free method this paper tries; whatever its outcome, both attempts are reported.

Rationale: SC's teacher has the answer's own blind spot. The coverage law says small objects lack visual tokens; the
model's own look-again view (R3's richer view: LLaVA-1.5 tiles, Qwen2.5-VL higher resolution, InternVL3 upsampled
tiles; scores from `scripts/om_cor_inventory.py --view rich`) gives them more. Its routing is label-free (caption
mentions plus the 16 highest-margin other categories, `scripts/om_cor_route.py`).

- **Teacher.** ŷ = 1[A_rich > 0] where the (image, category) pair was routed, else ŷ = 1[A_base > 0] (inventory
  margins). No confidence filter. Variant (reported, not ruled): routed pairs only.
- **Student.** As SC: final post-RMSNorm state of the default view, `Logistic` with ℓ2 = 1e-2, threshold τ matched to
  the answer's yes-rate on an unlabeled calibration pool. One default-view forward pass at inference.
- **COCO pool.** The 6,000 fresh2 questions (`data/fcct/fresh2.jsonl`, images disjoint from the fresh test set; labels
  ignored), states from `scripts/om_review_gpu2.py --sets fresh2`; the pass's margins must agree with the inventory's
  base margins (max |difference| reported; fail above 0.5). Calibration pool: development questions (labels ignored).
- **LA1, LA2, LA3** are L1, L2, L3 with this student (LA3: teacher labels on the AMBER existence questions,
  cross-fitted by image, τ from the answer's yes-rate on the training folds). Same thresholds for "holds", same
  Holm families, general if ≥ 3 of 4.
- **Disclosed:** the fresh2 and AMBER question pools were sampled from their annotations (balanced present/absent),
  as for every test in this paper; the student never sees a label, but the pools' class balance is label-informed.
- **Also reported:** the teacher itself (recall and FPR of A_rich > 0 on routed pairs) and its inference cost.

Amendment (before any LA1/LA2 score, after LA3): on AMBER the inventory's base margins differ from the single-question
pass by at most 0.03 (LLaVA-1.5, fp16) and 0.25 (Qwen2.5-VL-3B, bf16) but 1.38 and 1.50 for the LLM.int8 models
(Qwen2.5-VL-7B, InternVL3-8B), whose outlier decomposition depends on the batch the inventory's cached tails share.
The fresh2 consistency check therefore fails above 0.5 for fp16/bf16 models and above 2.0 for int8 models. The
student always uses the single-question pass's states; only the teacher's fallback label (non-routed pairs) uses
inventory margins. LA3 result: 0 of 4 (no model's CI excludes zero).
