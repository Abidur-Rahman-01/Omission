#!/usr/bin/env bash
# Order for the COR runs: Qwen-3B end to end first (fastest model), then the remaining fresh captions/inventories
# of the caption-completion study, then COR for the other three models.
cd "$(dirname "$0")/.."
L=outputs/omission/logs
NOWAIT=1 MODELS=qwen bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
bash scripts/om_complete_queue.sh > $L/complete_queue.log 2>&1
NOWAIT=1 MODELS="qwen7b internvl llava" bash scripts/om_cor_queue.sh >> $L/cor_queue.log 2>&1
echo MASTER_DONE >> $L/cor_queue.log
