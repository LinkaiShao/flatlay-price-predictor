#!/bin/bash
cd "$(dirname "$0")/.."; export HF_HOME=$PWD/hf_cache; T="venv/bin/python scripts/train.py"
echo "=== $(date +%T) views (tight crop + close-ups) on siglip2_ft12" > logs_next.txt
$T siglip2_ft12 siglip2_so --blocks 12 --eval_only --views tight+close --tag _views 2>&1 | grep -E "FINAL|Error|error" | cut -c1-300 >> logs_next.txt
echo "=== $(date +%T) text-anchored ft12" >> logs_next.txt
$T v4_ft12_text siglip2_so --blocks 12 --epochs 2 --text_anchor data/brand_text_train.npz --anchor_lr 1e-4 2>&1 | grep -E "text-anchored|EPOCH|FINAL|Error|error" | cut -c1-300 >> logs_next.txt
echo "=== $(date +%T) ALL DONE" >> logs_next.txt
