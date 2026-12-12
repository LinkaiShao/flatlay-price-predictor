#!/bin/bash
cd "$(dirname "$0")/.."
while pgrep -f run_r3.sh >/dev/null; do sleep 20; done
for f in 0.25 0.5; do
  echo "=== $(date +%T) scaling brand_frac $f"
  venv/bin/python scripts/train.py scale_ft4_$f siglip2_so --blocks 4 --epochs 2 --lr 2e-5 --brand_frac $f --skip_final > /dev/null 2>&1
done
echo "=== $(date +%T) ALL DONE"
