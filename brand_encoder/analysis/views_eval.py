"""Tight crop + close-ups: z = normalize(tight + w * mean(close-ups)); w picked on val (5-shot no_logo)."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, os, json, shutil, numpy as np
sys.path.insert(0, ROOT + '/scripts')
from fewshot2 import load, episodes, l2
R = ROOT; SRC = f'{R}/runs/siglip2_ft12/feats_views'
def acc(F, idx, split, k=5):
    a = []
    for brands, P in episodes(split, idx, 5):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        hit = (F[qi] @ l2(np.stack([F[P[b][:k]].mean(0) for b in brands])).T).argmax(1) == qy
        a.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return np.mean(a) * 100
res = {}
for w in (0, 0.25, 0.5, 1.0, 2.0):
    out = f'{R}/runs/siglip2_ft12/feats_views_w{w}'; os.makedirs(out, exist_ok=True)
    for split in ('val', 'test'):
        for v in ('no_logo', 'with_logo'):
            Z = np.load(f'{SRC}/{split}_{v}_views.npy').astype(np.float32)
            np.save(f'{out}/{split}_{v}.npy', l2(Z[:, 0] + w * Z[:, 1:].mean(1)).astype(np.float16))
            shutil.copy(f'{SRC}/{split}_{v}.json', f'{out}/{split}_{v}.json')
    F, sk = load(out, 'val', 'no_logo'); res[w] = acc(F, {s: i for i, s in enumerate(sk)}, 'val')
    print(f'w={w}: val 5-shot {res[w]:.2f}' + ('   (w=0 = tight crop alone)' if w == 0 else ''), flush=True)
best = max(res, key=res.get); print('chosen w', best)
for w in sorted({0, best}):
    d = f'{R}/runs/siglip2_ft12/feats_views_w{w}'; F, sk = load(d, 'test', 'no_logo'); idx = {s: i for i, s in enumerate(sk)}
    Fw, skw = load(d, 'test', 'with_logo')
    print(f'TEST w={w}: 1-shot {acc(F, idx, "test", 1):.1f}  5-shot {acc(F, idx, "test"):.1f}  5-shot logo {acc(Fw, {s: i for i, s in enumerate(skw)}, "test"):.1f}')
