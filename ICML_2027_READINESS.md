# ICML 2027 readiness (2026-12-29)

Deadlines: abstract 14 January 2027, paper 22 January 2027 (AoE). **Verdict: not ready to submit; the central claim is now sound.**

| Item | State |
|---|---|
| Central claim tested causally in the original context | Done; holds in 3 of 3 models that pass fidelity, and in the fourth |
| Closest prior work cited and distinguished (Liu et al., ICLR 2026) | Done |
| Body within 8 pages, no broken references | Done |
| Beyond yes/no | Done, **negative**: no gain on open or counting questions in any of 4 models; the claim is limited to presence questions |
| Architecture diversity and scale above 8B | **Missing** |
| Token count separated from object size | **Missing**; Zhang et al. (TMLR 2026) already vary size |
| Label validity of misses and absent objects | **Blocked**: OpenAI credits |
| Label-free use of the finding | Not started; now justified, since A1 holds |
| Anonymous PDF | Must be compiled from the packaged source; `paper/icml.pdf` shows the authors |
| AI disclosure | Must add GPT-6 Luna if its audit is ever run and reported |

Likely objections: (1) the boost needs ground-truth boxes; (2) attention-boosting methods exist, so novelty rests on the
controls and the misses, not on the edit; (3) COCO labels; (4) four models of similar size;
(5) the effect is shown for presence questions only.
