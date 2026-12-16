"""Test-time per-type centering: subtract each garment type's mean embedding, renormalize, then 5-shot mean-prototype.
Type means come from TRAIN items when available (inductive), else from the eval split's own pool (label-free)."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, os, json, collections, numpy as np
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
fdir, split = sys.argv[1], sys.argv[2]
ty = {}
for s in ('train', split):
    for r in load_rows(s): ty[r['source'] + '_' + r['sku']] = r['type']
def acc(F, idx):
    out = []
    for brands, P in episodes(split, idx, 5):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        hit = (F[qi] @ l2(np.stack([F[P[b][:5]].mean(0) for b in brands])).T).argmax(1) == qy
        out.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return np.mean(out) * 100
for variant in ('no_logo',):
    F, sk = load(fdir, split, variant); idx = {s: i for i, s in enumerate(sk)}; t = np.array([ty[s] for s in sk])
    src = 'split pool'; M = {u: F[t == u].mean(0) for u in set(t)}
    if os.path.exists(f'{fdir}/train_with_logo.npy'):
        Ft, skt = load(fdir, 'train', 'with_logo'); tt = np.array([ty[s] for s in skt]); M = {u: Ft[tt == u].mean(0) for u in set(t)}; src = 'train'
    print(fdir.split('/')[-2], split, f'mean-proto {acc(F, idx):.2f}', end='')
    for a in (0.5, 1.0):
        G = l2(F - a * np.stack([M[u] for u in t])); print(f' | type-centered a={a} ({src}) {acc(G, idx):.2f}', end='')
    G = l2(F - F.mean(0)); print(f' | global-centered {acc(G, idx):.2f}')
