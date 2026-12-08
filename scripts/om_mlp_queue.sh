#!/usr/bin/env bash
# Non-linear encoder probes (post hoc, descriptive): fit per model, then score R1 into analysis_mlp.json.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
for m in ${MODELS:-llava qwen}; do
  if [ ! -f outputs/omission/$m/base/probes_mlp/E_mlp.json ]; then
    echo "=== $(date '+%F %T') mlp $m"
    $PY -u scripts/om_mlp_probe.py --model $m > $L/mlp_$m.log 2>&1 || { echo "FAILED mlp $m"; tail -5 $L/mlp_$m.log; exit 1; }
  fi
  grep -E "grid edge|selected" $L/mlp_$m.log
  CUDA_VISIBLE_DEVICES= $PY -u scripts/om_analyze.py --model $m --probe-dir probes_mlp --out outputs/omission/$m/analysis_mlp.json \
    > $L/analyze_mlp_$m.log 2>&1 || { echo "FAILED analysis $m"; tail -5 $L/analyze_mlp_$m.log; exit 1; }
done
echo MLP_QUEUE_COMPLETE
