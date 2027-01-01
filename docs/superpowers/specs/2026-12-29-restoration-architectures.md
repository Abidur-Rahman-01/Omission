# In-context restoration in two further models (rules V0, A1, A6)

Written on 2026-12-29, after the four-model test was scored (A1 held in 4 of 4) and before any forward of either model
under any edit. SmolVLM's unedited POPE margins exist from the coverage study; Idefics3-8B has never been run here.

**Why.** The first four models share LLaVA-style or Qwen-style designs. SmolVLM-Instruct (2.2B, SigLIP, SmolLM2 decoder, 81
tokens per 384-px tile, bf16) and Idefics3-8B-Llama3 (SigLIP, Llama-3 decoder, 169 tokens per 364-px tile, LLM.int8) come from
another developer and compress differently. They share one architecture family with each other, so they count as **one new
design at two sizes**, not as two independent designs. They add no scale above 8B.

**Conditions, scores, alpha grid** as in `2026-12-29-context-restoration.md` with Amendment 1.

**Data.** Same image sets. Unedited margins are computed first by a plain forward, over images in a seeded order (17), all their
questions, stopping after the image that brings the in-view misses to 500 (test: fresh + fresh2) or 120 (dev: POPE), or when
the images run out. Stopping depends on the number of misses only, never on an edited forward. One hit per miss from the same
coverage bin among the scored images, one absent question of the same image per positive. A footprint moves with its tile canvas,
the global view separately. Alpha is chosen on dev by the same rule; with fewer than 30 dev misses it is 32, the median of the
first three models' values.

**Rules.**
- **V0**: the masked path without edit reproduces the plain margin (0.30 bf16, 1.0 int8) and decision for at least 99% of questions.
- **A1** (primary) and **A6** (secondary): unchanged; Holm over these two models.
- **A3, A4 are descriptive here.** This family puts text markers between tiles. They follow some visual tokens and can carry their
  content to the question, so "the question reads only the object" is not guaranteed. A boost is not affected by this.

**What the paper says.** Both hold: "A1 holds in a fifth and a sixth model from another family". One: name it and the failure. None:
the general claim is restricted in the abstract to the first four models' designs. V0 failures are named next to the result.
