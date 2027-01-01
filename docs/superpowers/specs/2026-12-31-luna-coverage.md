# GPT-6 Luna in the coverage, resolution, caption and pasted-object tests (rules D0–D5)

Written on 2026-12-31, before any answer of this run. Requested by the authors: Luna should appear in every table and figure whose test it can take.
Already known: Luna's answers at native resolution on all test sets (`2026-12-31-luna-comparison.md`), including its miss rate on the smallest
fifth of objects. Not looked at: its misses against token coverage, or anything at another resolution, in captions or on pasted objects.

**Which tests.** The API returns no hidden states, attention, image tokens or answer scores. Every test that needs one of them (probes, attention
edits, token isolation, AUROC, matched false-positive rates, thresholds) cannot be run and is marked so; no value is estimated for it.

**Token coverage of Luna.** OpenAI documents 32x32-pixel patches, ceil(w/32) x ceil(h/32), without enlarging, at most 2,500 patches and 2,048 pixels per side
at detail `high`, billed at 1.2 tokens per patch (developers.openai.com/api/docs/guides/images-vision, read 2026-12-31). The page lists this for the
model family, not for `gpt-6-luna` by name. k is the number of these patches that an object's COCO boxes overlap. How the model uses them inside is unknown.

**Runs** (effort `low`, detail `high`, JPEG quality 95, limit $10 in total over all Luna runs)
- POPE, all 4,779 unique RePOPE questions, picture resized x0.5 and x2 exactly as for Qwen2.5-VL; native resolution is the saved run.
- Captions of the 500 POPE images at native resolution and x2, prompt "Please describe this image in detail.", cut to the first 256 tokens of the
  Qwen2.5 tokenizer, because the open models stopped at 256 tokens.
- The 300 pasted-object test items, 12 pictures each, present and absent question, worded as for the open models.

**Rules** (image- or item-clustered bootstrap, 2,000 draws, seed 17; same code as for the open models)
- **D0** patch map: for the same question, the difference in billed input tokens between two resolutions equals the difference of
  ceil(1.2 x patches) within 1 token for at least 99% of questions. If it fails, D1 and Luna's part of the coverage figure are withdrawn.
- **D1** (R2's rule) in each of the three configurations the slope of misses on log2(1+k) has a CI below zero.
- **D2** (R3's rule) a configuration repairs omissions if recall of the two smallest area fifths rises by >= 5 points with CI > 0; the change in false-yes rate is reported.
- **D3** (descriptive) CHAIR, object recall and the omission slope of the captions.
- **D4** (S1 at the model's own threshold) pasted objects: miss rate at 4x tokens lower with CI > 0. Valid only if the easiest picture is missed at most 20% (S0). S2, S3 reported the same way.
- **D5** (descriptive) adequacy of the curve as in the paper's appendix; predicted miss rates at x0.5 and x2 from the native fit; common slope with the four open models.
All results are reported whichever way they fall. An invalid yes/no answer counts as "no" on the coverage tests and is reported.
