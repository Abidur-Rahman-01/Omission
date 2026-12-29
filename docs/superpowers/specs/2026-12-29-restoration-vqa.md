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
## Plans (recorded 2026-12-29 14:21, after dev forwards began, before any test forward)

- llava dev `4087fba1569e47fa324bbfd2a86a9fee82d8c47f97d08b386aa69cf487f98429`, dropped {'no_shift': 81, 'out_of_view': 3}
- llava test `5c768be4e1e0b56bd047415b8ca5600865616c7e922b5e2fab6f93acbcb9b4ea`, dropped {'no_shift': 325, 'out_of_view': 22}
- qwen dev `46027271c55506549c3c313c57931acdc7f769a03e7683003ddfa044b1d342ca`, dropped {'no_shift': 79}
- qwen test `f8e955a10967a86e406a88b3192e232b2323f835a43414c2e07df757daab76c2`, dropped {'no_shift': 319}
- qwen7b dev `405e8d958c64f5961534dd778176d777e664b0e2ccf6c934aae3df729f6218b0`, dropped {'no_shift': 79}
- qwen7b test `bc1bd3a5a3923ae7f85ed2e0060e02bb6814b8690eb8c9a6ad70fe7ea0485ae1`, dropped {'no_shift': 319}
- internvl dev `1df6fb7c4618389d78da703be35e7b4fece4ffa34a24c84834e37975dd56e580`, dropped {'no_shift': 82}
- internvl test `02a9818b490eb41407904f7729e47b9c3676bdf64822333793449219e1dcf111`, dropped {'no_shift': 313}
