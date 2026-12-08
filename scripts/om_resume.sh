#!/usr/bin/env bash
# Resume the review queue after the 2026-12-08 06:00 network outage stopped it at InternVL's fresh extraction.
# Every model is in the local Hugging Face cache, so the hub is not contacted.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
echo "=== $(date '+%F %T') fresh extract internvl"
$PY -u scripts/readback_extract.py --model internvl --splits fresh > $L/extract_fresh_internvl.log 2>&1 \
  || { echo "FAILED extract internvl"; tail -5 $L/extract_fresh_internvl.log; exit 1; }
echo "=== $(date '+%F %T') fresh evaluation"
$PY -u scripts/om_fresh_eval.py > $L/fresh_eval.log 2>&1 || { echo "FAILED fresh eval"; tail -5 $L/fresh_eval.log; exit 1; }
grep -E "^(llava|qwen|qwen7b|internvl):|F1_models" $L/fresh_eval.log
bash scripts/om_scale_queue.sh || exit 1
echo RESUME_COMPLETE
