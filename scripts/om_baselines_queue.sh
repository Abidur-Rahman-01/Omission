#!/usr/bin/env bash
# Read-out baselines and transfer (spec 2026-12-28): GPU passes for every model, fastest first.
cd "$(dirname "$0")/.."
for m in qwen qwen7b llava internvl; do
  echo "=== $(date '+%F %T') $m" >> outputs/omission/logs/baselines_queue.log
  .venv/Scripts/python.exe -u scripts/om_baselines_gpu.py --model "$m" 2>&1 | grep -v MatMul8bitLt > "outputs/omission/logs/baselines_$m.log" || exit 1
  grep -q OM_BASELINES_GPU_COMPLETE "outputs/omission/logs/baselines_$m.log" || exit 1
done
echo "=== $(date '+%F %T') done" >> outputs/omission/logs/baselines_queue.log
