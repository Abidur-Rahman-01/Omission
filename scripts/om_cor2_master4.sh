#!/usr/bin/env bash
# Continuation of om_cor2_master3.sh (stopped 2026-12-14 during rich_pope_internvl, whose one-pass ~6,400-token
# prefill spilled out of 16 GB at ~92 s per image). om_cor_inventory.py now prefills InternVL's rich view in
# chunks. Remaining: InternVL's COR queue and scoring, then the all-model steps. Resumable; finished work is skipped.
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
step() { local name=$1; shift; echo "=== $(date '+%F %T') $name" >> $L/cor_queue.log
         "$@" > "$L/cor_$name.log" 2>&1 || echo "FAILED $name" >> $L/cor_queue.log; }
m=internvl t=fresh2
echo "=== $(date '+%F %T') MASTER4_START (master3 stopped; InternVL rich view now chunked)" >> $L/cor_queue.log
NOWAIT=1 MODELS=$m bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
step "cor2_coco_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models $m --test $t
step "rewrite_coco_$m" $PY -u scripts/om_cor_rewrite.py --model $m --domain coco --test $t
step "cor2_amber_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain amber --models $m
step "rewrite_amber_$m" $PY -u scripts/om_cor_rewrite.py --model $m --domain amber
step "cor2_coco_score_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain coco --models $m --test $t
step "cor2_amber_score_$m" env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor2.py --domain amber --models $m
echo "=== $(date '+%F %T') COR2_DONE $m" >> $L/cor_queue.log
step cor_coco_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain coco
step cor_amber_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_cor.py --domain amber
step complete_all env CUDA_VISIBLE_DEVICES= $PY -u scripts/om_complete.py
echo "MASTER2_DONE" >> $L/cor_queue.log
