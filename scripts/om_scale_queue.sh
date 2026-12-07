#!/usr/bin/env bash
# Data-scaling check (post hoc, descriptive): capture E and P on the 4,500 extra probe-train images
# (scripts/om_data_x.py), then refit the encoder and projector probes on all 6,000 images into
# outputs/omission/<model>/base/probes_x/ and score them with om_analyze.py into analysis_x.json.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
MODELS="llava qwen qwen7b"
for m in $MODELS; do
  echo "=== $(date '+%F %T') capture $m"
  $PY -u scripts/om_run.py --model $m --config base --splits probe_train_x --stages E P > $L/capture_x_$m.log 2>&1 \
    || { echo "FAILED capture $m"; tail -5 $L/capture_x_$m.log; exit 1; }
done
for stage in E P; do
  for m in $MODELS; do
    echo "=== $(date '+%F %T') probes $m $stage"
    $PY -u scripts/om_probes.py --model $m --config base --stages $stage --extra-train probe_train_x \
      --out-name probes_x > $L/probes_x_${m}_$stage.log 2>&1 || { echo "FAILED probes $m $stage"; tail -5 $L/probes_x_${m}_$stage.log; exit 1; }
  done
done
echo "=== $(date '+%F %T') analysis"
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES= $PY -u scripts/om_analyze.py --model $m --probe-dir probes_x --out outputs/omission/$m/analysis_x.json \
    > $L/analyze_x_$m.log 2>&1 || { echo "FAILED analysis $m"; exit 1; }
done
echo SCALE_COMPLETE
