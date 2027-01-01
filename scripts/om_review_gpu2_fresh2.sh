#!/usr/bin/env bash
# fresh2 final-layer states for the look-again student (LA1-LA3), every model in turn; waits for the B9/B10 queue.
cd "$(dirname "$0")/.."
until grep -q OM_REVIEW_GPU2_COMPLETE outputs/omission/logs/review_gpu2_internvl.log 2>/dev/null; do sleep 60; done
for m in qwen llava qwen7b internvl; do
  .venv/Scripts/python.exe -u scripts/om_review_gpu2.py --model "$m" --sets fresh2 2>&1 | grep --line-buffered -v -i "warn\|MatMul" >> "outputs/omission/logs/review_gpu2_fresh2_$m.log"
done
echo FRESH2_DONE
