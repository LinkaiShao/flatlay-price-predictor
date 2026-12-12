#!/bin/bash
# after the v3b queue: WiSE-FT eval on the final-split best model, then 3-fold brand CV (baseline vs sub-centers)
cd "$(dirname "$0")/.."; export HF_HOME=$PWD/hf_cache; T="venv/bin/python scripts/train.py"
until grep -q "ALL DONE" logs_v3b.txt; do sleep 60; done
for a in 0.5 0.7; do
  echo "=== $(date +%T) wise $a" >> logs_cv.txt
  $T siglip2_ft12 siglip2_so --blocks 12 --eval_only --wise $a --tag _wise$a 2>&1 | grep -E "FINAL|Error" | cut -c1-400 >> logs_cv.txt
done
for k in 0 1 2; do for spec in "base:" "sub3:--subK 3"; do
  n=${spec%%:*}; f=${spec#*:}
  echo "=== $(date +%T) cv_${n}_$k $f" >> logs_cv.txt
  $T cv_${n}_$k siglip2_so --blocks 4 --epochs 2 --skip_final --train_split cv${k}_train --val_split cv${k}_eval $f 2>&1 | grep -E "EPOCH|SKIP_FINAL|Error" | cut -c1-200 >> logs_cv.txt
done; done
echo "=== $(date +%T) ALL DONE" >> logs_cv.txt
