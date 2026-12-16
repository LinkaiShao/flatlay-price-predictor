#!/bin/bash
cd "$(dirname "$0")/.."
for k in fclip fsiglip clip_l dinov2_b dinov3_b dinov2_l dinov3_l siglip2_so; do
  echo "=== $(date +%T) $k"
  venv/bin/python scripts/embed.py $k val test 2>&1 | grep -vi warn
  for s in val test; do venv/bin/python scripts/evaluate.py feats/$k $s 2>&1 | grep -vi warn; done
done
echo "=== $(date +%T) ALL DONE"
