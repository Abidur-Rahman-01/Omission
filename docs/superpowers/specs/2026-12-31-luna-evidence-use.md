# Does GPT-6 Luna fail to use evidence it has? (rules U0–U4)

Written on 2026-12-31, before any answer of this run. Requested by the authors. The question is the paper's main one, asked of Luna's own misses.

**What cannot be tested.** The API returns no attention and no hidden states. The attention boost (A1), the probes (R1, Q) and token isolation cannot be run on Luna, and nothing here is
a measurement of its attention or its representations. **What can be observed:** with reasoning effort `none` the API returns the log-probability of the answer token, i.e. the decision step. (It is refused at effort `low`, so
this run uses `none`; the earlier runs used `low`.) Only tokens above roughly 2% are listed, so P(yes) is the listed probability, or 1 - P(no) if only "no" is listed; score = logit of P(yes), clipped at 1e-7. Repeated calls differ slightly.
150 development questions (`fresh3`) were used to check this format; nothing else is known.

**Sets.** COCO: `fresh` + `fresh2`, 2,000 images, 12,000 questions, the images of A1's test (primary). POPE with RePOPE labels (secondary, reported separately). Luna answers every question once, worded as before.
A *miss* is a present object with score <= 0 that has a COCO box and room for an equal box elsewhere that touches no box of the object. Each miss gets one absent object of the same image, drawn with seed 17 **whatever Luna answered**.

**Arms**, for the missed and for the absent object:
- *again*: the same call repeated (the baseline, because misses were selected on a noisy first answer);
- *cue on the object*: one sentence that directs the model to the object's box, then the unchanged question. The image, and so its tokens, are unchanged. This is the closest external counterpart of the attention boost;
- *cue elsewhere*: the same sentence with the equal box moved;
- *outline on the object* / *outline elsewhere*: a thin red outline drawn on the image instead of coordinates (secondary, because it changes pixels);
- *find*: "Find the X", one box in pixels (as J2).

**Scoring**, as A1: in every arm the threshold is set on the absent objects *in that arm*, at the false-positive rate of the first answers on those same absent objects; recovered = share of misses above it. Bootstrap over images (2,000 draws, seed 17),
threshold inside every resample. At the model's own threshold (score > 0) the same shares are reported next to it.

**Rules**
- **U0** the plain question's decision repeats for at least 90% of the absent objects; otherwise the results are called supportive only.
- **U1 (primary)** *evidence unused*: cue on the object recovers at least 10 points more than *again* and at least 10 points more than *cue elsewhere*, both CIs above 0.
- **U2** *evidence available*: in *find*, the centre of the box lies in a box of the missed object in at least 10 points more cases than chance (area share), CI above 0. False finds on the absent objects are reported next to it.
- **U3** *decision step*: AUROC of misses against absent objects is higher with the cue on the object than *again* and than the cue elsewhere, CIs above 0.
- The paper says that Luna shows the failure only if U1 holds on COCO. If U1 fails, it says so.
- **U4** *how the paper's read-out compares* (post hoc choice of comparison, saved answers): small-object recall and false-yes rate on `fresh` of each open model's probe read-out Q at its development threshold, minus Luna's (its earlier run, effort `low`), paired by image.
  Q was trained on 9,000 labelled questions of this kind; Luna had none. This is reported with the numbers.

**Development** (`fresh3`, not used for any result): Luna answers 3,000 questions; two wordings of the cue are compared on its misses, and the one with the larger recovery over its moved version is kept.
The $10 limit over all Luna runs stays. All results are reported whichever way they fall.

**Limit known now.** The cue gives the location from ground truth: like A1 this is a test of cause, not a method. A cue that works shows that the image as given sufficed; it does not show which internal step failed.
