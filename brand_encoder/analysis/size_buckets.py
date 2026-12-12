import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, numpy as np
sys.argv = [sys.argv[0], ROOT + '/runs/siglip2_ft12/feats_views_w0.25']
exec(open(ROOT + '/analysis/fusion.py').read().split('grid = [')[0])
from fewshot2 import score
def per_brand_plain(fdir):
    F, sk = load(fdir, 'test', 'no_logo'); idx = {s: i for i, s in enumerate(sk)}; a = []
    for brands, P in episodes('test', idx, 5):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        hit = (F[qi] @ l2(np.stack([F[P[b][:5]].mean(0) for b in brands])).T).argmax(1) == qy
        a.append([hit[qy == j].mean() for j in range(len(brands))])
    size = np.array([len(P[b]) for b in brands]); return np.mean(a, 0) * 100, size
R_ = ROOT + '/runs/'
rows = [('baseline ft12', per_brand_plain(R_ + 'siglip2_ft12/feats')[0]),
        ('+ sub-centers (k=3)', per_brand_plain(R_ + 'v3_ft12_sub3/feats')[0]),
        ('+ sub-centers + anti-overfit', per_brand_plain(R_ + 'v3_ft12_sub3_reg/feats')[0])]
_, size = per_brand_plain(R_ + 'siglip2_ft12/feats')
T = scores('test', 'no_logo', 5)
def pb(w):
    a = []
    for qy, S in T:
        hit = sum(w.get(n, 0) * S[n] for n in S).argmax(1) == qy; a.append([hit[qy == j].mean() for j in range(qy.max()+1)])
    return np.mean(a, 0) * 100
rows += [('best photo-only (step 3)', pb({'ft': 1, 'fz': .25})), ('best overall (step 5)', pb({'ft': 1, 'nm': .5, 'tt': .25}))]
bk = [(10, 20), (20, 50), (50, 150), (150, 10**6)]
print('n brands per bucket', [int(((size >= lo) & (size < hi)).sum()) for lo, hi in bk])
for n, a in rows: print(f'{n:32s}', ' '.join(f'{a[(size>=lo)&(size<hi)].mean():6.1f}' for lo, hi in bk), f'| all {a.mean():.1f}')
