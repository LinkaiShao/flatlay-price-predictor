#!/bin/bash
cd "$(dirname "$0")/.."; export HF_HOME=$PWD/hf_cache
VARIANTS=with_logo BS=64 venv/bin/python scripts/embed.py siglip2_so train 2>&1 | grep -v -i warn
venv/bin/python scripts/train.py siglip2_ft12 siglip2_so --blocks 12 --eval_only --embed_train --workers 8 2>&1 | grep -E "embedded|Error"
echo DONE
