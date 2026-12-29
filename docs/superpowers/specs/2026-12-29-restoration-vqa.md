# Restoration beyond yes/no presence questions (rules G0–G3)

Written on 2026-12-29, before any forward on these questions and before any test forward of the presence experiment
(`2026-12-29-context-restoration.md`).

## Question

Does raising the weight of an object's tokens inside the unmodified context also correct *generated answers* to
questions that are not about presence? This is a test of generalisation and of downstream value.

## Data (`scripts/om_vqa_plan.py`, seed 41)

VQA v2 validation questions that name exactly one COCO category annotated in the image, on which at least 7 of 10
annotators agree. **open**: answer type "other", one instance. **count**: "how many ...", number answer. One question
per image, half on objects under 5% of the image area. Images are disjoint from every other set. Dev 250, test 1,000
questions, fixed without any model output. Questions whose footprint cannot be moved are dropped per model.

## Conditions and score

Greedy generation, up to 8 tokens, prompt suffix "Answer the question using a single word or phrase." Conditions: sham,
boost:own, boost:shift, boost:rand, read_only:own, as in the presence spec; generated tokens are treated as text.
Score: VQA accuracy against the ten annotators.

**α** per model: on dev, from {2, 4, 8, 16, 32}, the largest accuracy(boost:own) − accuracy(boost:shift) over all dev
questions, the smaller on ties. It is not carried over from the presence task.

**Oracle.** Cells come from ground-truth boxes. For open questions they reveal where the object is, not the answer.
For count questions they cover all instances and so could reveal how many regions there are; the moved footprint has the
same shape and controls for part of that. Count is therefore secondary.

## Rules (all questions in the plan, not only those answered wrongly)

- **G0** the sham's answers equal the model's own greedy generation on the first 20 dev questions (≥ 19 of 20).
- **G1 (primary)** open: accuracy(boost:own) − accuracy(sham) > 0 with CI > 0, **and** accuracy(boost:own) −
  accuracy(boost:shift) > 0 with CI > 0.
- **G2 (secondary)** the same for count.
- **G3 (descriptive)** small and larger objects separately; among questions the sham gets wrong (score 0) and fully
  right (score 1), the share that become right or wrong under each condition; the share of answers changed.

Paired image-clustered bootstrap, 2,000 resamples, seed 17; Holm over models within each rule.

## Wording fixed now

- G1 in ≥ 3 of 4 models: "restoration also corrects answers to open questions".
- G1 in 1–2: reported per model, with no general claim.
- G1 in none: "the effect is specific to presence questions as far as we tested", in the abstract's scope sentence and
  in the limitations. A gain confined to initially wrong questions and cancelled by new errors counts as no gain.
