"""Text-anchored model: does brand-name matching work better from its fine-tuned features (same joint space)?"""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, numpy as np
sys.argv = [sys.argv[0], ROOT + '/runs/v4_ft12_text/feats']
exec(open(ROOT + '/analysis/fusion.py').read().split('grid = [')[0])
def sc2(split, k=5):
    Fe, ske = load(FT, split, 'no_logo'); idx = {s: i for i, s in enumerate(ske)}; out = []
    base = scores(split, 'no_logo', k)
    for (qy, S), (brands, P) in zip(base, episodes(split, idx, 5)):
        qi = np.array([i for b in brands for i in P[b][5:]])
        S['nmft'] = zs(Fe[qi] @ np.stack([NM[b] for b in brands]).T); out.append((qy, S))
    return out
V, T = sc2('val'), sc2('test')
for name, w in [('ft only', {'ft': 1}), ('name text, frozen img (zero-shot)', {'nm': 1}), ('name text, ft img (zero-shot)', {'nmft': 1})]:
    print(f'{name:40s} val {acc(V, w):.1f} test {acc(T, w):.1f}')
for keys in (['ft', 'nm'], ['ft', 'nmft'], ['ft', 'nm', 'nmft', 'tt']):
    best = max((acc(V, dict(zip(keys, (1,) + c))), c) for c in itertools.product(grid, repeat=len(keys) - 1))
    w = dict(zip(keys, (1,) + best[1])); print(f'{"+".join(keys):40s} val {best[0]:.1f} test {acc(T, w):.1f}  w={w}')
