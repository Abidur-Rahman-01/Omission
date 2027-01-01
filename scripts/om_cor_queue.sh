#!/usr/bin/env bash
# GPU queue for Certified Omission Recovery (spec 2026-12-10). Resumable: every step skips finished work.
# Waits for om_complete_queue.sh (fresh captions + inventories) to finish first.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
LOG=outputs/omission/logs
[ -n "${NOWAIT:-}" ] || until grep -qE "COMPLETE_QUEUE_DONE|FAILED" $LOG/complete_queue.log 2>/dev/null; do sleep 60; done
step() {  # name, command...
  local name=$1; shift
  echo "=== $(date '+%F %T') $name"
  "$@" > "$LOG/cor_$name.log" 2>&1 || { echo "FAILED $name"; return 1; }
}
for m in ${MODELS:-qwen qwen7b internvl llava}; do
  step "captions_fresh2_$m" $PY -u scripts/om_captions.py --model $m --config base --images fresh2 || continue
  step "inventory_fresh2_$m" $PY -u scripts/om_cor_inventory.py --model $m --images fresh2 || continue
  for s in pope fresh fresh2; do
    step "route_${s}_$m" $PY -u scripts/om_cor_route.py --model $m --images $s || continue
    step "rich_${s}_$m" $PY -u scripts/om_cor_inventory.py --model $m --images $s --view rich
  done
  step "captions_fresh2_every_$m" $PY -u scripts/om_captions.py --model $m --config base --images fresh2 --prompt every
  step "captions_amber_$m" $PY -u scripts/om_captions.py --model $m --config base --images amber || continue
  step "inventory_amber_$m" $PY -u scripts/om_cor_inventory.py --model $m --images amber || continue
  step "route_amber_$m" $PY -u scripts/om_cor_route.py --model $m --images amber || continue
  step "rich_amber_$m" $PY -u scripts/om_cor_inventory.py --model $m --images amber --view rich
  step "captions_amber_every_$m" $PY -u scripts/om_captions.py --model $m --config base --images amber --prompt every
  echo "=== $(date '+%F %T') MODEL_DONE $m"
done
echo "COR_QUEUE_DONE"
