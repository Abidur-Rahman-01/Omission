# Token count, relative size and detail, varied separately (rules S0–S4)

Written on 2026-12-29, before any forward on these images.

## Question

In natural images an object with more visual tokens is also larger in the picture and shows more detail. The coverage law
cannot tell these apart, and changing the resolution (R3) changes tokens and detail together. Which of the three causes misses?

## Images (`scripts/om_synth.py plan`, seed 43)

Object cut-outs from COCO val2014 polygons, each pasted on another photograph. Both photographs are unused elsewhere in the study,
and each is used once. Object: only instance of its category, not crowd, not touching the border, box long side at least 112 px,
mask filling at least 30% of its box, at most 12 per category, no person. Background: central square, at 448 px, of an
image without an annotated instance of the asked category. 40 dev and 300 test items, chosen without any model output.

Each item has 12 views, at one relative position:

- **detail d**: the cut-out is first reduced to d = 28 or 56 px (long side);
- **size s**: it is then enlarged to s = 56, 112 or 224 px and pasted on the 448-px background (**small canvas**);
- **canvas**: the same finished picture, or that picture enlarged exactly 2x to 896 px (**large canvas**).

Enlarging adds no information. One visual token covers 28 x 28 px, so the large canvas gives the same picture four
times the tokens. Every view gets the question about the pasted category and one about a category annotated in neither photograph.

Models: Qwen2.5-VL-3B, Qwen2.5-VL-7B and InternVL3-8B (small canvas: one tile; large: four tiles plus the thumbnail, which
is the small canvas itself). LLaVA-1.5, SmolVLM and Idefics3 resize every image to a fixed size, so tokens and relative
size cannot be separated there; they are left out for that reason.

## Score

A miss: the margin does not exceed the 95th percentile of the absent-question margins **of the same view type**
(5% false positives in every cell). Bootstrap over items, 2,000 resamples, seed 17, thresholds recomputed each time.

## Rules

- **S0 (validity)**: on the easiest cell (s = 224, d = 56, large canvas) the miss rate is at most 20%, and the mean over all cells is between
  5% and 95%. Token counts must be exactly 256 / 1,024 (Qwen) and 256 / 1,280 (InternVL). A model failing S0 is reported and not counted.
- **S1 (primary, tokens)**: miss(small canvas) − miss(large canvas), same s and d, mean over the six pairs; CI > 0. Same picture, relative
  size and detail; four times the tokens.
- **S2 (secondary, relative size)**: at equal tokens on the object and equal d, miss(large canvas, object 112 or 224 px) − miss(small canvas,
  object 112 or 224 px), mean over four pairs; CI > 0. A quarter of the relative area; the context has more tokens.
- **S3 (secondary, detail)**: miss(d = 28) − miss(d = 56), mean over six pairs; CI > 0.
- **S4 (descriptive)**: each contrast per s and d; the same at margin 0, with the false-positive rate; AUROC per cell.

Holm over the three models within each rule. General: 3 of 3 models that pass S0; with fewer valid models, no general claim.

## Wording fixed now

- S1 in 3 of 3: "more tokens on the same picture reduce misses, with relative size and detail held fixed".
- S1 in 1–2: named per model; the law is called predictive, and causal only there.
- S1 in none: "token count alone does not reduce misses; coverage stands for relative size or detail", in the abstract, and "strong and
  causal" is removed from the coverage section.
- S2 or S3 holding is reported beside S1 whatever S1 gives: coverage is then not the only cause.

## Limits

Cut-outs on foreign backgrounds are unnatural, and enlarged pictures are blurred. The encoder also sees the object at another
scale on the large canvas, so S1 is the effect of spending more tokens by enlarging, not of token count in the abstract.

## Development gate and plan (recorded before any forward)

The dev split only checks the pipeline and S0's first condition. If a model misses more than 20% of the easiest dev cell, the run stops
before the test, and only the choice of cut-outs may be tightened (with new test items), recorded as an amendment. S1–S3 on dev
change nothing. Checked on CPU: token counts exact for all three models; 680 different photographs.

Plan `outputs/omission/synth/plan.json`: sha256 `2ca34b312d6a8b6d510cb31ce1ea7077d78566cd81daa183a873e737a2bfad07`.

## Amendment 1 (2026-12-30): dev gate failed; clearer cut-outs, new items (written before any forward on the new items)

**What happened.** On the first 40 dev items Qwen2.5-VL-3B missed 30% of the easiest cell (limit 20%) and Qwen2.5-VL-7B 17.5%. The dev
gate therefore stops version 1. InternVL3-8B stopped earlier: its cached and full passes differed by 1.0 logit, just above the LLM.int8
bound of 1.0. **No test item was run.** Version 1's plan and dev results stay in `outputs/omission/synth/`.

**Changes.**
1. Cut-outs, the only part the gate allows to change: the mask fills at least 40% of its box (was 30%), the box is at most 2.5 times longer
   than wide, and an independent detector (Grounding DINO tiny, not one of the tested models) gives the cut-out alone, on grey, the right
   name among the 80 COCO names with a score of at least 0.5. The detector sees the cut-out at its **native** detail, so the filter does
   not favour one of the compared views.
2. New items (seed 44): 80 dev (was 40, for a less noisy gate) and 300 test, on photographs used neither in version 1 nor elsewhere.
3. The two LLM.int8 models score every question by a full forward without a cache, as in our DASH-B runs, because quantisation depends on
   the length of the input. The bf16 model keeps the cache and its check.

**Known before this change:** the three cut-out thresholds were chosen after seeing which version-1 dev items were missed. On those items
the detector alone does not separate misses from hits (31% missed among cut-outs it names correctly, 25% among the others, for
Qwen2.5-VL-3B), so the gate may fail again. The miss rates of the other dev cells were printed too; they changed nothing here.

**This is the only amendment.** If a model again misses more than 20% of the easiest dev cell, the test is not run, and the paper says that
token count and size could not be separated because pasted objects are missed for other reasons; "strong and causal" then goes, since the
separation it needs is missing. S0–S4, the score and the wording are otherwise unchanged. Results describe clear, compact objects only.

Plan of Amendment 1, `outputs/omission/synth/v2/plan.json` (380 items from 634 cut-outs tried, 63 categories, 760 different photographs,
none in version 1 or in the self-located test): sha256 `2ef9e70a75cd8c9703a3c653dbebd459fb4a5ebbd6bb27bcabc62dba362be47b`.
