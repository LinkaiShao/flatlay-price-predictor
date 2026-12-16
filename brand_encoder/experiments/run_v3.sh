#!/bin/bash
# v3 ablations on SigLIP2, 4 trainable blocks, 2 epochs, val-only selection
cd "$(dirname "$0")/.."; export HF_HOME=$PWD/hf_cache
T="venv/bin/python scripts/train.py"; C="siglip2_so --blocks 4 --epochs 2 --skip_final"
for spec in "v3_base:" "v3_sub3:--subK 3" "v3_xbm:--xbm 4096 --type_w 0.5" "v3_reg:--drop_path 0.1 --ema 0.999 --erase 0.25"; do
  name=${spec%%:*}; flags=${spec#*:}
  echo "=== $(date +%T) $name $flags"
  $T $name $C $flags 2>&1 | grep -E "EPOCH|SKIP_FINAL|Error|error" | cut -c1-200
done
echo "=== $(date +%T) ALL DONE"
