# ICML 2027 readiness (2026-12-29)

Deadlines: abstract 14 January 2027, paper 22 January 2027 (AoE). **Verdict: not ready to submit; the central claim is now sound.**

| Item | State |
|---|---|
| Central claim tested causally in the original context | Done; holds in all 5 models that pass fidelity, and in the sixth |
| Closest prior work cited and distinguished (Liu et al., ICLR 2026) | Done |
| Body within 8 pages, no broken references | Done |
| Beyond yes/no | Done, **negative**: no gain on open or counting questions in any of 4 models; the claim is limited to presence questions |
| Architecture diversity | Done: A1 holds in SmolVLM and Idefics3-8B (one new design, two sizes); 5 of 6 models pass fidelity |
| Scale above 8B | **Missing** (16 GB GPU) |
| Token count separated from object size | Running (synthetic test S0-S4); Zhang et al. (TMLR 2026) already vary size |
| Object-removal and graded-context controls (O1, X1) | Queued after the synthetic test |
| Closest prior work, 2026 | ICML 2026 route gating added; "Arbitration Failure, Not Perceptual Blindness" (arXiv 2604.09364) has a near-identical message, venue unconfirmed, cited as a preprint (user-approved exception) |
| **VPFC (arXiv 2509.00371)**: encoded-but-unsure omissions and an attention boost | Closest prior to A1; cited as a preprint (user-approved exception); baseline written, queued after the controls (`2026-12-30-vpfc-baseline.md`) (`2026-12-30-related-work-check.md`) |
| Label validity of misses and absent objects | **Blocked**: OpenAI credits |
| Label-free use of the finding | Rules fixed, run queued (self-located boost L0-L5) |
| Anonymous PDF | Must be compiled from the packaged source; `paper/icml.pdf` shows the authors |
| AI disclosure | Must add GPT-6 Luna if its audit is ever run and reported |

Likely objections: (1) the boost needs ground-truth boxes; (2) attention-boosting methods exist, so novelty rests on the
controls and the misses, not on the edit; (3) COCO labels; (4) six models, none above 8B;
(5) the effect is shown for presence questions only.
