#!/usr/bin/env bash
# Token-sufficiency GPU pass for every model (spec docs/superpowers/specs/2026-12-29-token-sufficiency.md).
set -e
cd "$(dirname "$0")/.."
for m in llava qwen qwen7b internvl; do
  .venv/Scripts/python.exe -u scripts/om_w1_gpu.py --model $m > outputs/omission/logs/w1_$m.log 2>&1
done
echo OM_W1_QUEUE_COMPLETE
