"""Per-brand accuracy distribution + bootstrap CI over brands + paired comparison + colorway (same product) check."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, csv, collections, re, numpy as np
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
R = ROOT
def per_brand(fdir, split, drop_same_product=False, meta=None):
    F, sk = load(fdir, split, 'no_logo'); idx = {s: i for i, s in enumerate(sk)}; inv = {i: s for s, i in idx.items()}
    acc = []
    for brands, P in episodes(split, idx, 5):
        protos = l2(np.stack([F[P[b][:5]].mean(0) for b in brands])); a = []
        for j, b in enumerate(brands):
            q = P[b][5:]
            if drop_same_product:   # drop queries whose product (same title) is among this brand's supports
                st = {meta[inv[i]]['title'].lower() for i in P[b][:5]}; q = [i for i in q if meta[inv[i]]['title'].lower() not in st]
            a.append(np.mean((F[q] @ protos.T).argmax(1) == j) if q else np.nan)
        acc.append(a)
    return brands, np.nanmean(np.array(acc, float), 0) * 100
split = sys.argv[1]; dirs = sys.argv[2:]
meta = {r['source'] + '_' + r['sku']: r for r in load_rows(split)}
res = {}
for d in dirs:
    b, a = per_brand(d, split); res[d] = a; name = d.split('/')[-2]
    boot = [np.mean(np.random.default_rng(s).choice(a, len(a))) for s in range(2000)]
    print(f'{name:22s} mean {a.mean():.1f}  95% CI [{np.percentile(boot,2.5):.1f}, {np.percentile(boot,97.5):.1f}]  median {np.median(a):.1f}  '
          f'brands >=50%: {np.mean(a>=50)*100:.0f}%  >=30%: {np.mean(a>=30)*100:.0f}%  <10%: {np.mean(a<10)*100:.0f}%  min {a.min():.1f}')
if len(dirs) >= 2:
    a0, a1 = res[dirs[0]], res[dirs[1]]; dlt = a1 - a0
    boot = [np.mean(np.random.default_rng(s).choice(dlt, len(dlt))) for s in range(2000)]
    print(f'paired diff ({dirs[1].split("/")[-2]} - {dirs[0].split("/")[-2]}): {dlt.mean():+.2f}  95% CI [{np.percentile(boot,2.5):+.2f}, {np.percentile(boot,97.5):+.2f}]  brands better {np.mean(dlt>0)*100:.0f}%')
# colorway check on first dir
qry = load_rows(f'{split}_query'); sup = load_rows(f'{split}_support_5shot')
st = collections.defaultdict(set)
for r in sup: st[r['brand_norm']].add(r['title'].lower())
dup = np.mean([r['title'].lower() in st[r['brand_norm']] for r in qry]) * 100
b, a2 = per_brand(dirs[0], split, True, meta)
print(f'colorway check ({dirs[0].split("/")[-2]}): {dup:.1f}% of queries share a title with a support of their brand (rep 0); '
      f'accuracy with those queries removed: {np.nanmean(a2):.1f} (vs {res[dirs[0]].mean():.1f})')
order = np.argsort(res[dirs[0]])
print('worst 8:', ', '.join(f'{b[i]} {res[dirs[0]][i]:.0f}' for i in order[:8]))
print('best 8:', ', '.join(f'{b[i]} {res[dirs[0]][i]:.0f}' for i in order[::-1][:8]))
