#!/usr/bin/env bash
# Resume the 6,000-image projector refits (resumable per stage x supervision), then rescore analysis_x.json.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
for m in llava qwen qwen7b; do
  echo "=== $(date '+%F %T') probes $m P"
  $PY -u scripts/om_probes.py --model $m --config base --stages P --extra-train probe_train_x --out-name probes_x \
    >> $L/probes_x_${m}_P.log 2>&1 || { echo "FAILED probes $m P"; tail -5 $L/probes_x_${m}_P.log; exit 1; }
done
for m in llava qwen qwen7b; do
  CUDA_VISIBLE_DEVICES= $PY -u scripts/om_analyze.py --model $m --probe-dir probes_x --out outputs/omission/$m/analysis_x.json \
    > $L/analyze_x_$m.log 2>&1 || { echo "FAILED analysis $m"; exit 1; }
done
echo P_COMPLETE
