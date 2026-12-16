#!/bin/bash
cd "$(dirname "$0")/.."
echo "=== $(date +%T) eval siglip2_ft4"
venv/bin/python scripts/train.py siglip2_ft4 siglip2_so --blocks 4 --eval_only > /dev/null 2>&1
echo "=== $(date +%T) siglip2_ft12"
venv/bin/python scripts/train.py siglip2_ft12 siglip2_so --blocks 12 --epochs 2 --lr 2e-5 > /dev/null 2>&1
echo "=== $(date +%T) ALL DONE"
