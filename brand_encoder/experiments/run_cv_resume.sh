#!/bin/bash
cd "$(dirname "$0")/.."; export HF_HOME=$PWD/hf_cache; T="venv/bin/python scripts/train.py"
for job in "sub3 0 --subK 3" "base 1" "sub3 1 --subK 3" "base 2" "sub3 2 --subK 3"; do
  set -- $job; n=$1; k=$2; shift 2
  echo "=== $(date +%T) cv_${n}_$k $*" >> logs_cv.txt
  $T cv_${n}_$k siglip2_so --blocks 4 --epochs 2 --skip_final --train_split cv${k}_train --val_split cv${k}_eval "$@" 2>&1 | grep -E "EPOCH|SKIP_FINAL|Error" | cut -c1-200 >> logs_cv.txt
done
echo "=== $(date +%T) ALL DONE" >> logs_cv.txt
