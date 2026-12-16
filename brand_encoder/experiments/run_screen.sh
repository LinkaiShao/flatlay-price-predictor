#!/bin/bash
cd "$(dirname "$0")/.."
for k in pe_l336 siglip2_so512 dfn_h378 siglip2_g384 pe_g448 mc2_g378; do
  echo "=== $(date +%T) $k"
  VARIANTS=no_logo BS=32 venv/bin/python scripts/embed.py $k val 2>&1 | grep -vi warn
  venv/bin/python -c "
import sys,json; sys.path.insert(0,'scripts'); from fewshot2 import *
F,sk=load('feats/$k','val','no_logo'); idx={s:i for i,s in enumerate(sk)}
r={'5shot_macro':score(F,None or ['x']*len(sk),'val',idx,5,'mean'),'1shot_macro':score(F,['x']*len(sk),'val',idx,1,'mean')}
i=json.load(open('feats/$k/info.json')); print('RESULT $k', r, i, flush=True)" 2>&1 | grep RESULT
done
echo "=== $(date +%T) ALL DONE"
