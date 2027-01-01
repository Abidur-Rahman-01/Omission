#!/usr/bin/env bash
# Runs the B9/B10 GPU pass for every model, one after the other (resumable).
set -e
cd "$(dirname "$0")/.."
for m in qwen llava qwen7b internvl; do
  .venv/Scripts/python.exe -u scripts/om_review_gpu2.py --model "$m" 2>&1 | grep -v -i "warn" >> "outputs/omission/logs/review_gpu2_$m.log"
done
echo QUEUE_DONE
