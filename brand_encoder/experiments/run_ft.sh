#!/bin/bash
cd "$(dirname "$0")/.."
echo "=== $(date +%T) fsiglip_ft6"
venv/bin/python scripts/train.py fsiglip_ft6 fsiglip --blocks 6 --epochs 10 --lr 3e-5 2>&1 | grep -vi warn
echo "=== $(date +%T) siglip2_ft4"
venv/bin/python scripts/train.py siglip2_ft4 siglip2_so --blocks 4 --epochs 4 --lr 2e-5 2>&1 | grep -vi warn
echo "=== $(date +%T) ALL DONE"
