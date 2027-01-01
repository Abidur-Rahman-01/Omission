#!/usr/bin/env bash
# Review follow-ups, GPU queue (run after scripts/om_data_x.py has finished):
#  1. fresh test set (scripts/om_data_fresh.py)
#  2. capture E and P on probe_train_x (3 models)
#  3. last-token features on the fresh set (4 models) and the pre-registered read-out test (om_fresh_eval.py)
#  4. data-scaling probe refits on 6,000 images and their analysis (om_scale_queue.sh skips the finished capture)
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
echo "=== $(date '+%F %T') fresh data"
$PY -u scripts/om_data_fresh.py > $L/data_fresh.log 2>&1 || { echo "FAILED fresh data"; tail -5 $L/data_fresh.log; exit 1; }
for m in llava qwen qwen7b; do
  echo "=== $(date '+%F %T') capture $m"
  $PY -u scripts/om_run.py --model $m --config base --splits probe_train_x --stages E P > $L/capture_x_$m.log 2>&1 \
    || { echo "FAILED capture $m"; tail -5 $L/capture_x_$m.log; exit 1; }
done
for m in llava qwen qwen7b internvl; do
  echo "=== $(date '+%F %T') fresh extract $m"
  $PY -u scripts/readback_extract.py --model $m --splits fresh > $L/extract_fresh_$m.log 2>&1 \
    || { echo "FAILED extract $m"; tail -5 $L/extract_fresh_$m.log; exit 1; }
done
echo "=== $(date '+%F %T') fresh evaluation"
$PY -u scripts/om_fresh_eval.py > $L/fresh_eval.log 2>&1 || { echo "FAILED fresh eval"; tail -5 $L/fresh_eval.log; exit 1; }
grep -E "^(llava|qwen|qwen7b|internvl):|F1_models" $L/fresh_eval.log
bash scripts/om_scale_queue.sh || exit 1
echo REVIEW_QUEUE_COMPLETE
