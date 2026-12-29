# External label audit of the restoration test (rules L0–L3)

Written on 2026-12-29, before any test score of `2026-12-29-context-restoration.md` was computed. No answer of the
auditing model had been obtained: its first call was refused (no API credits). Requested by the authors: `gpt-6-luna`
(OpenAI) checks the experiment.

**What it can show.** The test takes COCO's labels as true. A "miss" of an object nobody can see, or an "absent" object
that is in fact there, is a label error. A second model can flag such cases. It cannot certify the experiment: it is a
VLM and misses small objects too, so its "no" is not proof of a wrong label. Its error rate is estimated on the same crops.

**Blinding.** Each call holds one image or crop and one question. The auditor is never told the label, the role
(miss, hit, absent), the studied models or their answers. Only public COCO pixels and an object name are sent.

**Calls** (order shuffled, seed 17, so an interrupted run is a random sample):
- *full*: the whole image, "Is there a X in the image?", for every unique (image, object) of the four test plans.
- *crop*: the object's largest COCO box, padded by half its size on each side (at least 64 px), asked for the object and, as a control,
  for the absent object paired with it in the first plan that contains it.
Answers: yes, no, uncertain.

**Rules**
- **L0 (auditor usable)**: on crops, "yes" for ≥ 90% of objects that are hits and never misses, and for ≤ 10% of the
  absent controls. If L0 fails, L1–L2 are reported but support no claim.
- **L1 (labels, descriptive)**: a present object is *supported* if either call says yes. An absent object is *clean* if
  the full image gets no. Shares are given by role and model.
- **L2 (robustness)**: A1 and A4 are rescored without unsupported positives and without unclean absent questions (a
  pair is dropped if either side fails). A verdict is robust if it does not change. The original scores stay primary.
- **L3 (method review)**: the auditor also reads the specs, the scoring code and the results and lists objections. Each
  is checked by hand against code and data. Its opinion is never cited as evidence.
