import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, numpy as np
sys.argv = [sys.argv[0], ROOT + '/runs/siglip2_ft12/feats_views_w0.25']
exec(open(ROOT + '/analysis/fusion.py').read().split('grid = [')[0])
Fe, ske = load(FT, 'test', 'no_logo'); idx = {s: i for i, s in enumerate(ske)}
brands = next(episodes('test', idx, 1))[0]; T = scores('test', 'no_logo', 5)
def pb(w):
    a = []
    for qy, S in T:
        hit = sum(w.get(n, 0) * S[n] for n in S).argmax(1) == qy; a.append([hit[qy == j].mean() for j in range(len(brands))])
    return np.mean(a, 0) * 100
B0 = pb({'ft': 1}); B3 = pb({'ft': 1, 'fz': .25}); B5 = pb({'ft': 1, 'nm': .5, 'tt': .25})
o = np.argsort(B5)
print('mean', B0.mean().round(1), B3.mean().round(1), B5.mean().round(1))
for nm, B in (('views', B0), ('photo-only', B3), ('best', B5)):
    s = np.sort(B); print(f'{nm:10s} min {s[0]:.1f}  worst10% {s[:13].mean():.1f}  worst25% {s[:32].mean():.1f}  <10%: {(B<10).sum()}  <20%: {(B<20).sum()}')
print('worst 10 under best config: brand | views-only | photo-only | best')
for i in o[:10]: print(f'  {disp[brands[i]]:25s} {B0[i]:5.1f} {B3[i]:5.1f} {B5[i]:5.1f}')
