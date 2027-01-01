# A boost that finds the object by itself (rules L0–L6)

Written on 2026-12-29, after A1 was scored in four models and before any forward with self-chosen cells.

## Question

A1 needs the object's box. Can the model choose the tokens itself, for objects that are present **and** absent, and answer
presence questions better than it does unedited? No label of the test image, box, detector, training or extra pixels is used.

## Method

For a question about object *o* on an image, two passes over the same tokens:

1. **Locate.** Score every visual token, by one of two maps:
   - **grad**: the derivative of the margin (yes minus no) with respect to a bias added to the attention logits from the question to
     that token, in all layers. It is the first-order answer to "which token, if attended to more, would make the model say yes?",
     hence the linearisation of the edit itself;
   - **lens**: the log-probability of the object's first word piece when the token's hidden state is read through the final norm and
     the output matrix, averaged over four layers of the second half.
2. **Boost.** Multiply the attention weight from the question to the top share rho of the tokens by alpha, as in A1, and read the margin.

The score is the boosted margin, or the mean of the unedited and boosted margins. The method looks for a reason to say yes also when the
object is absent, so its false positives are the central risk; every comparison is therefore at equal false-positive rate.

**Closest methods.** Raising attention to all image tokens (PAI, Liu et al., ECCV 2024) is the **uniform** baseline here, attention part
only. ViCrop (Zhang et al., ICLR 2025) finds the region from attention or gradients and feeds a crop, i.e. new visual tokens; Liu et al.
(ICLR 2026) highlight the region in the input. Ours adds no token and changes no pixel. The claim of novelty is limited to that and to
the test on omissions at matched false positives. A crop baseline is a follow-up, not part of these rules.

## Data (`scripts/om_self.py data`, then `plan`)

- **dev**: 250 images of the existing dev set (`val.jsonl`), all their questions, seeded choice.
- **test**: `fresh4`: 500 new COCO val2014 images with at least 3 categories, seed 61, disjoint from every image used in the study
  (including the VQA and synthetic sets), 6 POPE-style questions each (3 present; random, popular, adversarial absent).
- **amber**: 250 AMBER images, all their existence questions, seeded choice. No setting is chosen on AMBER.

## Choice on dev

Gain = recall of the score minus recall of the unedited margin, both at the unedited model's own false-positive rate on the split.
One setting (map, rho in {1%, 4%}, score type) is **shared by all four models**: the largest mean gain, with alpha in {4, 16, 64} the best per
model for that setting. The uniform baseline gets alpha in {2, 4, 16, 64} and the score type, best **per model**, which favours it.
Everything is then fixed. **Stop rule:** if the chosen setting's dev gain is above 0 in fewer than two models, the test is not run and the dev
result is reported as negative. One amendment of the method is allowed before the test, on dev only, and recorded.

## Conditions on test and amber

sham; self (own map); **swap** (same boost on the tokens chosen for the next question of the same image); **rand** (as many random tokens); uniform.

## Rules (paired, image-clustered bootstrap, 2,000 resamples, seed 17, thresholds recomputed; Holm over models)

- **L0**: sham reproduces the plain margin (0.05 fp16, 0.30 bf16, 1.0 int8) and decision for at least 99% of questions.
- **L1 (primary)**: on test, recall at matched FPR: self − unedited, and self − uniform, both CI > 0.
- **L2**: self − swap and self − rand, both CI > 0. If L1 holds and L2 fails, the gain is not evidence of localisation.
- **L3**: self − unedited with the threshold matched on the **adversarial** absent questions only, CI > 0.
- **L4**: self − unedited on AMBER at matched FPR, CI > 0 (transfer without labels; the trained read-out failed this).
- **L5 (descriptive)**: AUROC; small objects (under 5% of the image); share of unedited misses recovered and of hits lost; share of chosen tokens on the
  object (COCO boxes) for misses and hits, against chance; accuracy at margin 0; time per question.
- General: at least 3 of 4 models.

## Wording fixed now

- L1–L3 in at least 3: "the model can find the evidence itself; a label-free boost recovers part of the gain". "Repair" only if L4 holds too.
- L1 in 1–2: reported per model, no general claim, not in the abstract's findings.
- L1 in none, or the stop rule: "choosing the tokens without the box does not work with the two maps we tried", in the limitations.
- The size of the gain is always given with the oracle gain beside it. Settings use dev labels, and the text says so.

## Plans (recorded before any forward)

- dev: 250 images, 1,106 questions, sha256 `bd68d605958f2c686f79e6917e84f0d469c85cd7989827d79889cfe542e641dd`
- test: 500 images, 3,000 questions, sha256 `d49dc681877c4678f8224419b99172e6ff52a6b811bcd9378bdda0a89eb451cf`
- amber: 250 images, 1,489 questions, sha256 `2eaa77353840d3d87b333ab0cefba6cb03baa2f406623aaaa694645c30df2265`

## Implementation note (2026-12-30, before any development score)

The first 3-image trial stopped in the backward pass ("LSE is not correctly aligned"). In torch 2.7 the memory-efficient attention kernel
fails when the mask needs a gradient and the queries do not, which is the case in the first decoder layer. The locate pass now lets the
input embeddings require a gradient too, which changes no value. (A first fix used the math kernel, for a wrongly diagnosed cause; its
memory use stalled InternVL3-8B on the trial images, and it was dropped.) Rules, data, settings and plans are unchanged, and only the
3 trial images per model had been run.

InternVL3-8B's larger pictures (3,355 tokens) did not fit in memory with a backward pass over the whole sequence. The bias acts only on what
the text reads, so the prefix and image are now run once without a graph into a cache and only the text tokens are differentiated; the maps
are the same in exact arithmetic. Against the full version on dev images: cosine of the gradient maps 1.000 (LLaVA-1.5, 5 questions) and at
least 0.999 (Qwen2.5-VL-3B, 5); InternVL3-8B 0.97 and 0.78 (2 questions; LLM.int8 rounds the shorter input differently), with 82-85% of the
top 4% of tokens shared. Scored margins come from `boost`, which is unchanged.
