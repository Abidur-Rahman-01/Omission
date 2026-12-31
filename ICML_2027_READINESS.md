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
| Token count separated from object size | Done: more tokens help in 3 of 3 testable models, detail helps 3-4 times as much, relative size does not; Zhang et al. (TMLR 2026) already vary size |
| Object-removal and graded-context controls (O1, X1) | Done: O1 holds in 4 of 4, X1 with X2 in 3 of 4 (not LLaVA-1.5) |
| Closest prior work, 2026 | ICML 2026 route gating added; "Arbitration Failure, Not Perceptual Blindness" (arXiv 2604.09364) has a near-identical message, on the official COLM 2026 accepted list (checked 2026-12-31); Salazar et al. is a NeurIPS 2026 poster; only VPFC and VELens are still cited as preprints |
| **VPFC (arXiv 2509.00371)**: encoded-but-unsure omissions and an attention boost | Closest prior to A1; cited as a preprint (user-approved exception); baseline done: no clear difference from our self-located boost, and no gain over the unedited model in 4 of 4 (`2026-12-30-vpfc-baseline.md`) (`2026-12-30-related-work-check.md`) |
| Label validity of misses and absent objects | Done with GPT-6 Luna (31 Dec): A1 and A4 hold in 4 of 4 on confirmed pairs; 15-39% of misses are not confirmed, by label or by checker error. No human check |
| Closed model | Done, behaviour only: small objects missed more (G1 holds); the context test **failed its control** (17.0% "yes" on absent objects, limit 10%), so no claim (`reports/gpt6_luna_results.md`) |
| Label-free use of the finding | Done, **negative**: the self-located boost helps in 0 of 4 models |
| Anonymous PDF | Build of 2026-12-31 (with the GPT-6 Luna results) passes: compiled from the packaged source, no names, dates, time zones or file paths. Rebuild after the last paper change; `paper/icml.pdf` shows the authors |
| AI disclosure | GPT-6 Luna added |

Likely objections: (1) the boost needs ground-truth boxes; (2) attention-boosting methods exist, so novelty rests on the
controls and the misses, not on the edit; (3) COCO labels; (4) six models, none above 8B;
(5) the effect is shown for presence questions only.
