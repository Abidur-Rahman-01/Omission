#!/usr/bin/env bash
# Full order for COR v1 + COR-2 (Amendment 2). Resumable; each step skips finished work.
#  1. Qwen-3B: rest of the v1 queue, the fresh3 chain, COR-2 evaluation and rewrites (COCO fresh3, AMBER)
#  2. fresh captions + inventories of the caption-completion study (other models)
#  3. each other model: v1 queue, COR-2 evaluation and rewrites
#  4. final CPU evaluations (v1, COR-2, caption completion)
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
NOWAIT=1 MODELS=qwen bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
step captions_fresh3_qwen $PY -u scripts/om_captions.py --model qwen --config base --images fresh3
step inventory_fresh3_qwen $PY -u scripts/om_cor_inventory.py --model qwen --images fresh3
step route_fresh3_qwen $PY -u scripts/om_cor_route.py --model qwen --images fresh3
step rich_fresh3_qwen $PY -u scripts/om_cor_inventory.py --model qwen --images fresh3 --view rich
cor2 qwen fresh3
bash scripts/om_complete_queue.sh > $L/complete_queue.log 2>&1
for m in qwen7b internvl llava; do
  NOWAIT=1 MODELS=$m bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
  cor2 $m fresh2
done
step cor_coco_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain coco
step cor_amber_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain amber
step complete_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_complete.py
echo "MASTER2_DONE" >> $L/cor_queue.log
