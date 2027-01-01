#!/usr/bin/env bash
# Woodpecker baseline (spec Amendment 4). Waits for the COR master queue (GPU), then extract -> detect -> correct
# for every captioner and domain, then rescores COR-2 so the W1/W2 comparisons are written. Resumable.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
until grep -q MASTER2_DONE $L/cor_queue.log 2>/dev/null; do sleep 300; done
JOBS="qwen:coco:fresh3 qwen:amber qwen7b:coco:fresh2 qwen7b:amber internvl:coco:fresh2 internvl:amber llava:coco:fresh2 llava:amber"
step() { local name=$1; shift; echo "=== $(date '+%F %T') $name" >> $L/woodpecker_queue.log
         "$@" > "$L/woodpecker_$name.log" 2>&1 || echo "FAILED $name" >> $L/woodpecker_queue.log; }
step extract $PY -u scripts/om_woodpecker.py --stage extract --jobs $JOBS --batch 16
step detect  $PY -u scripts/om_woodpecker.py --stage detect --jobs $JOBS
step correct $PY -u scripts/om_woodpecker.py --stage correct --jobs $JOBS --batch 8
step score_coco_qwen  env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models qwen --test fresh3
step score_coco_other env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models qwen7b internvl llava
step score_amber      env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain amber --models qwen qwen7b internvl llava
echo "WOODPECKER_DONE" >> $L/woodpecker_queue.log
