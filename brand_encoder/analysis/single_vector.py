"""Can the name-text fusion be folded into ONE embedding + ONE cosine?
query vector  q = [ft_q ; a * frozen_q]                      (image only)
brand vector  p = [ft_proto ; a * ((1-b) * frozen_proto + b * name_text)]   (support images + brand name)
score = q . p  (no per-query z-scoring). a, b picked on val."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, itertools, numpy as np
sys.argv = [sys.argv[0], ROOT + '/runs/siglip2_ft12/feats_views_w0.25']
exec(open(ROOT + '/analysis/fusion.py').read().split('def scores(')[0])
def run(split, a, b, k=5, variant='no_logo'):
    Fe, ske = load(FT, split, variant); Ff, skf = load(f'{R}/feats/siglip2_so', split, variant)
    pos = {s: i for i, s in enumerate(skf)}; Ff = Ff[[pos[s] for s in ske]]; idx = {s: i for i, s in enumerate(ske)}; acc = []
    for brands, P in episodes(split, idx, 5):
        qi = np.array([i for b_ in brands for i in P[b_][5:]]); qy = np.array([j for j, b_ in enumerate(brands) for _ in P[b_][5:]])
        pe = l2(np.stack([Fe[P[x][:k]].mean(0) for x in brands])); pf = l2(np.stack([Ff[P[x][:k]].mean(0) for x in brands]))
        nm = np.stack([NM[x] for x in brands]); pz = l2((1 - b) * pf + b * nm)
        S = Fe[qi] @ pe.T + a * a * (Ff[qi] @ pz.T)
        hit = S.argmax(1) == qy; acc.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return np.mean(acc) * 100
grid = [(a, b) for a in (1.5, 2, 2.5, 3, 4) for b in (0, 0.25, 0.5, 0.75, 1)]
V = {g: run('val', *g) for g in grid}; best = max(V, key=V.get)
print('best on val a=%s b=%s val %.1f' % (best[0], best[1], V[best]))
for name, g in [('image only (a=0)', (0, 0)), ('single vector, best', best)]:
    print(f'{name:22s} test 1-shot {run("test", *g, k=1):.1f}  5-shot {run("test", *g):.1f}  5-shot logo {run("test", *g, variant="with_logo"):.1f}')
# photo-only single vector (no name): b = 0
V0 = {a: run('val', a, 0) for a in (0.25, 0.5, 0.75, 1, 1.5, 2)}; a0 = max(V0, key=V0.get)
print(f'photo-only single vector a={a0} val {V0[a0]:.1f} | test 1-shot {run("test", a0, 0, k=1):.1f}  5-shot {run("test", a0, 0):.1f}  5-shot logo {run("test", a0, 0, variant="with_logo"):.1f}')
