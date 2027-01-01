#!/usr/bin/env bash
# Caption completion study: 80-category inventories (POPE calibration images, fresh test images) and fresh captions.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
for m in qwen qwen7b internvl llava; do
  echo "=== $(date '+%F %T') inventory pope $m"
  $PY -u scripts/om_inventory.py --model $m --images pope > $L/inventory_pope_$m.log 2>&1 || { echo "FAILED inventory pope $m"; exit 1; }
done
echo POPE_INVENTORY_COMPLETE
for m in qwen qwen7b internvl llava; do
  echo "=== $(date '+%F %T') captions fresh $m"
  $PY -u scripts/om_captions.py --model $m --config base --images fresh > $L/captions_fresh_$m.log 2>&1 || { echo "FAILED captions fresh $m"; exit 1; }
  echo "=== $(date '+%F %T') inventory fresh $m"
  $PY -u scripts/om_inventory.py --model $m --images fresh > $L/inventory_fresh_$m.log 2>&1 || { echo "FAILED inventory fresh $m"; exit 1; }
done
echo COMPLETE_QUEUE_DONE
