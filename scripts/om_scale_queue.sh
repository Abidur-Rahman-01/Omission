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
# Encoder tokens of the fresh set, the MLP probes (refit with their networks saved) and their fresh scores
# (pre-registration addendum F4/F5).
for m in $MODELS; do
  echo "=== $(date '+%F %T') capture fresh E $m"
  $PY -u scripts/om_run.py --model $m --config base --splits fresh --stages E > $L/capture_fresh_$m.log 2>&1     || { echo "FAILED fresh capture $m"; tail -5 $L/capture_fresh_$m.log; exit 1; }
done
MODELS="$MODELS" bash scripts/om_mlp_queue.sh || exit 1
for m in $MODELS; do
  echo "=== $(date '+%F %T') mlp fresh scores $m"
  $PY -u scripts/om_mlp_probe.py --model $m --score-split fresh > $L/mlp_fresh_$m.log 2>&1     || { echo "FAILED mlp fresh $m"; tail -5 $L/mlp_fresh_$m.log; exit 1; }
  grep "reproduced" $L/mlp_fresh_$m.log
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
echo "=== $(date '+%F %T') fresh evaluation with the encoder test (F1-F5)"
$PY -u scripts/om_fresh_eval.py > $L/fresh_eval_final.log 2>&1 || { echo "FAILED fresh eval"; tail -5 $L/fresh_eval_final.log; exit 1; }
grep -E "^(llava|qwen|qwen7b|internvl):|F1_models" $L/fresh_eval_final.log
echo "=== $(date '+%F %T') object-prior control"
CUDA_VISIBLE_DEVICES= $PY -u scripts/om_prior_check.py > $L/prior_check.log 2>&1 || { echo "FAILED prior check"; exit 1; }
$PY -u scripts/om_tables.py > $L/tables.log 2>&1 || { echo "FAILED tables"; exit 1; }
echo SCALE_COMPLETE
