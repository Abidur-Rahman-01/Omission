#!/usr/bin/env bash
# Continuation of om_cor2_master.sh after Qwen-3B finished (2026-12-13). InternVL captions now use batch 1 (batch 8
# overflowed 16 GB and spilled to host memory, ~8x slower). Faster models first. Resumable; finished work is skipped.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
step() { local name=$1; shift; echo "=== $(date '+%F %T') $name" >> $L/cor_queue.log
         "$@" > "$L/cor_$name.log" 2>&1 || echo "FAILED $name" >> $L/cor_queue.log; }
cor2() {  # model, coco test images
  local m=$1 t=$2
  step "cor2_coco_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models $m --test $t
  step "rewrite_coco_$m" $PY -u scripts/om_cor_rewrite.py --model $m --domain coco --test $t
  step "cor2_amber_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain amber --models $m
  step "rewrite_amber_$m" $PY -u scripts/om_cor_rewrite.py --model $m --domain amber
  step "cor2_coco_score_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models $m --test $t
  step "cor2_amber_score_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain amber --models $m
  echo "=== $(date '+%F %T') COR2_DONE $m" >> $L/cor_queue.log
}
for m in qwen7b llava internvl; do
  step "captions_fresh_$m" $PY -u scripts/om_captions.py --model $m --config base --images fresh
  step "inventory_fresh_$m" $PY -u scripts/om_inventory.py --model $m --images fresh
  NOWAIT=1 MODELS=$m bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
  cor2 $m fresh2
done
step cor_coco_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain coco
step cor_amber_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain amber
step complete_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_complete.py
echo "MASTER2_DONE" >> $L/cor_queue.log
