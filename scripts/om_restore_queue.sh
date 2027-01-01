#!/usr/bin/env bash
# In-context restoration forwards, one model at a time (16 GB GPU). Usage: om_restore_queue.sh dev | test <model>=<alpha> ...
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/omission/logs
split=$1; shift
if [ "$split" = dev ]; then
  for m in "${@:-qwen llava qwen7b internvl}"; do for model in $m; do
    .venv/Scripts/python.exe -u scripts/om_restore_gpu.py --model "$model" --split dev > "outputs/omission/logs/restore_dev_$model.log" 2>&1 || echo "FAILED dev $model"
  done; done
else
  for pair in "$@"; do
    model=${pair%%=*}; alpha=${pair##*=}
    .venv/Scripts/python.exe -u scripts/om_restore_gpu.py --model "$model" --split test --alpha "$alpha" > "outputs/omission/logs/restore_test_$model.log" 2>&1 || echo "FAILED test $model"
  done
fi
echo RESTORE_QUEUE_DONE
