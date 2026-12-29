# Human label audit of the restoration test (rules H0-H3)

Written on 2026-12-29, after the restoration test was scored and before any human answer. The scores are known, so
this is a check of COCO's labels, not a pre-registered test of the models.

**Sample** (seed 17, from the four test plans, unique image-object pairs): 120 objects missed by at least one model, 40
objects that are hits and never misses, 40 absent objects. Simple random within each group.

**Page.** One image and one question, "Can you see a X anywhere in this picture?": yes, no, can't tell. A zoom is shown for
every item; for an absent object it shows the region of the object it was paired with. The page holds neither the group,
the COCO label nor any model answer. Two annotators answer all 200 independently, in different orders, without discussion.

**Rules**
- **H0**: agreement and Cohen's kappa over the three answers. Reported whatever it is.
- **H1**: an object counts as visible if both say yes, as not visible if both say no, otherwise as disputed. Shares with 95% Wilson intervals.
  COCO's labels are called adequate if at least 90% of missed objects are visible and at most 10% of absent objects are.
  Otherwise the paper states the measured rates as a limitation in the main text.
- **H2** (descriptive): share recovered by the boost (A1's threshold on the full test) among visible and among other missed objects, per model.
- **H3**: with one annotator the shares are reported as single-annotator and H1's verdict is not given.
