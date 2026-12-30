# Related-work check, 30 December 2026

A reviewer's note compared the paper with ten papers. Each arXiv record was opened. Depth of reading: "text" = the relevant sections;
"abstract" = abstract only. "Venue" = what arXiv, Consensus or our verified references show; "none found" is not proof that there is none.

| Paper | Venue | Read | What it shows | Difference from ours |
|---|---|---|---|---|
| Neo et al., 2410.07149 | ICLR 2025, **cited** | text | Ablating object tokens; keeps only images whose object is identified, and not identified once masked | We study misses, and sufficiency rather than necessity |
| Li et al. (POPEv2/Obliviate), 2508.04567 | AAAI 2026, **cited** | abstract | Training bias in the LM head; mostly false "yes" on masked objects | We measure misses |
| **Si et al. (VPFC), 2509.00371** | none found ("under review") | text | Says omissions are often encoded but held with low confidence. Boosting high-attention regions raises "yes", whether or not the object is there. Method: top 25% attention region, centroid, steering | **Closest to A1 and the self-located boost.** Section 3 shows examples, not a rate over misses; no shifted-location control seen; reports accuracy/F1, no matched FPR seen. We use the annotated location, a shifted control, absent objects under the same edit, and CIs |
| Nooralahzadeh et al., 2604.09364 | Consensus: COLM 2026; not confirmed | abstract | Attributes are encoded as strongly in failures as in successes; conflict with prior knowledge | Natural presence misses, no conflict; per-miss test in the full image |
| Veikherman et al. (VELens), 2610.29241 | none found | abstract | Probe-based bounds: 84.4% (LLaVA-1.6) and 70.0% (Qwen2.5-VL-7B) of errors are use failures | The model itself is the reader, not a probe |
| Salazar et al., 2607.03358 | none found | text | Under ablation models can fall back on another route: ablations show what a model *could* do | Applies to T and also to A1: both show that evidence is usable, not the normal route |
| Kumar et al., 2608.10758 | none found | text | High-effect tokens often lie outside the target box; outcome is global image-text similarity | Supports not reading T's failures as "not encoded" |
| DO-Bench, 2604.22822 | none found | text | Full, cluster and crop views of one scene | Crops re-encode the object; T and X1 keep its embeddings fixed. That crops change scale is likely but was not confirmed in the text |
| Shi et al., 2610.09313 | none found | text | Varies tokens per target side (S) and search/report load (L) separately | One yes/no question, exact token overlap; we do not vary load |
| Lens, 2606.30168 | none found | abstract | Trained token scorer adds noise to irrelevant tokens | Ours is a test without training; possible baseline for a repair |

Consequences: (1) "encoded but unused" and "an attention boost reduces omissions" must not be presented as new by themselves; what is new is the
controlled per-miss test and its rate. (2) VPFC is the natural baseline for the self-located boost, at matched FPR. (3) Under the project's
rule (peer-reviewed citations only) preprints are not cited, except four that the user approved on 30 December 2026: VPFC, Salazar et al.,
VELens and Nooralahzadeh et al., each labelled as a preprint.
