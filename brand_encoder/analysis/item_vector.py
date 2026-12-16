"""Item encoder: ONE vector per item from photo (+ description) (+ brand name when known).
item  = [ft ; A*frozen_img ; C*desc_text]            (query: brand unknown, description = title with brand words stripped)
brand = [ft proto ; A*l2((1-B)*frozen proto + B*name) ; C*mean desc_text of its supports]
Matching = dot product. A, B, C picked on val; test scored once."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, itertools, numpy as np
sys.argv = [sys.argv[0], ROOT + '/runs/siglip2_ft12/feats_views_w0.25']
exec(open(ROOT + '/analysis/fusion.py').read().split('def scores(')[0])
def run(split, a, b, c, k=5, variant='no_logo'):
    Fe, ske = load(FT, split, variant); Ff, skf = load(f'{R}/feats/siglip2_so', split, variant)
    pos = {s: i for i, s in enumerate(skf)}; Ff = Ff[[pos[s] for s in ske]]; idx = {s: i for i, s in enumerate(ske)}
    Tt = np.stack([TI[s] for s in ske]); acc = []
    for brands, P in episodes(split, idx, 5):
        qi = np.array([i for x in brands for i in P[x][5:]]); qy = np.array([j for j, x in enumerate(brands) for _ in P[x][5:]])
        pr = lambda F: l2(np.stack([F[P[x][:k]].mean(0) for x in brands]))
        nm = np.stack([NM[x] for x in brands])
        S = Fe[qi] @ pr(Fe).T + a * a * (Ff[qi] @ l2((1 - b) * pr(Ff) + b * nm).T) + c * c * (Tt[qi] @ pr(Tt).T)
        hit = S.argmax(1) == qy; acc.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return np.mean(acc) * 100
grid = [(2, 0.75, c) for c in (0, 0.5, 0.75, 1, 1.25, 1.5)] + [(a, b, c) for a in (1.5, 2.5) for b in (0.5, 0.75) for c in (0.75, 1, 1.25)]
V = {g: run('val', *g) for g in grid}; best = max(V, key=V.get); print('val best', best, round(V[best], 1))
bp = max((g for g in [(a, 0, c) for a in (0.5, 1, 1.5) for c in (0, 0.5, 0.75, 1, 1.25)]), key=lambda g: run('val', *g))
for name, g in [('photo + name (current release)', (2, 0.75, 0)), ('photo + name + description', best),
                ('photo + description, no name', bp)]:
    print(f'{name:34s} {g}  test 1-shot {run("test", *g, k=1):.1f}  5-shot {run("test", *g):.1f}  5-shot logo {run("test", *g, variant="with_logo"):.1f}', flush=True)
