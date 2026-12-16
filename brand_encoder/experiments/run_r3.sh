#!/bin/bash
cd "$(dirname "$0")/.."
while pgrep -f run_r2.sh >/dev/null; do sleep 20; done
echo "=== $(date +%T) TTA eval siglip2_ft12"
venv/bin/python scripts/train.py siglip2_ft12 siglip2_so --blocks 12 --eval_only --tta --tag _tta > /dev/null 2>&1
echo "=== $(date +%T) hard-type continuation"
venv/bin/python scripts/train.py siglip2_ft12_hard siglip2_so --blocks 12 --epochs 1 --lr 1e-5 --hard_type 0.75 --init runs/siglip2_ft12/best.pt > /dev/null 2>&1
echo "=== $(date +%T) ALL DONE"
