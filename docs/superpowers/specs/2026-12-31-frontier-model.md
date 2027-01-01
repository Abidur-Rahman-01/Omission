# Frontier model through the API (rules G0–G3, and the L0–L2 audit)

Written on 2026-12-31, before any answer of the model was obtained. Requested by the authors. Model: `gpt-6.3-astra`
(OpenAI Responses API), reasoning effort `low` (the lowest it accepts), image detail `high`, one question per call.
The served model name and token usage are saved with every answer.

**What cannot be run.** The API gives no hidden states, attention or image tokens. The read-out probes, the attention
boost, token isolation, VPFC and the coverage law in tokens cannot be tested on this model. Nothing here shows that it
encodes an object it misses. The tests below are about behaviour only.

**Stage 1, bench.** All 3,000 questions of `fresh4.jsonl` (500 COCO val2014 images, 1,500 present, 1,500 absent).
"Is there a X in the image?", answer yes or no. A *miss* is a present object answered no.

**Stage 2, follow-up.** Every miss of stage 1 for which a control window exists. The object window is its largest COCO
box padded by half its size per side (at least 64 px). Arms, all with the same question:
- `repeat`: the unchanged image again (answers are sampled, so some misses flip by chance);
- `iso`: everything outside the object window is gray; size and position are unchanged;
- `isoshift`: the same, with an equal window elsewhere that touches no box of the object;
- `zoom`: the object window cut out and enlarged (to 512 px on the long side);
- `iso_absent`, `zoom_absent`: the object window, asked for an absent object of the same image that was answered no.

**Stage 3, audit.** The calls of `2026-12-29-luna-label-audit.md` with this model in place of `gpt-6-luna`, which never
gave an answer. Rules L0–L2 are unchanged. Unlike when that spec was written, the restoration scores are now known.

**Rules** (95% image-clustered paired bootstrap, 2,000 draws, seed 17)
- **G0 (adequate)**: at least 50 misses in stage 2, and `iso_absent` yes ≤ 10%. Otherwise G2 supports no claim.
- **G1 (small objects are missed more)**: miss rate in the smallest fifth of present objects minus the rest, interval
  above 0.
- **G2 (context)**: `iso` minus `repeat` and `iso` minus `isoshift` are both at least 10 points with intervals above 0.
- **G3 (descriptive)**: accuracy, miss rate and false-yes rate; `zoom` arms; share of each open model's misses
  that this model sees in the full image, from stage 3.

An answer that is empty, refused or cut off is saved as `invalid`, counted as not yes, and its number is reported.
Results are reported whichever way they fall. No rule is scored on an incomplete stage. COCO images may be in the
model's training data; COCO labels contain errors, which stage 3 only partly measures.

## Amendment 1 (2026-12-31, before any answer of any model)

The authors chose `gpt-6-luna`, OpenAI's low-cost model, in place of `gpt-6.3-astra`, with a spending limit of $10.
Everything else is unchanged, including reasoning effort `low`. Luna is not OpenAI's flagship, so its results must not be
described as those of the strongest available model. The name of this file is kept.
