"""Check reviewer claims on a feature dir: (1) big-brand drop and mean-vs-max prototypes, (2) type-driven errors."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, collections, numpy as np
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
fdir = sys.argv[1]
F, sk = load(fdir, 'test', 'no_logo'); idx = {s: i for i, s in enumerate(sk)}
ty = {}
for s in ('test_support_5shot', 'test_query'):
    for r in load_rows(s): ty[r['source'] + '_' + r['sku']] = r['type']
types = np.array([ty.get(s, '?') for s in sk])
res = collections.defaultdict(list); bias = collections.Counter()
for brands, P in episodes('test', idx, 5):
    qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
    Q = F[qi]; sup = np.stack([F[P[b][:5]] for b in brands])            # B x 5 x d
    Smean = Q @ l2(sup.mean(1)).T; Smax = np.einsum('qd,bkd->qbk', Q, sup).max(2)
    stypes = np.array([[types[i] for i in P[b][:5]] for b in brands])    # B x 5
    has = (stypes[None] == types[qi][:, None, None]).any(2)              # q x B: brand's supports contain query type
    for name, S in (('mean', Smean), ('max', Smax)):
        hit = S.argmax(1) == qy
        res[name].append([hit[qy == j].mean() for j in range(len(brands))])
    pred = Smean.argmax(1); err = pred != qy; r = np.arange(len(qi))
    bias['queries'] += len(qi); bias['errors'] += err.sum()
    bias['true_has_type'] += has[r, qy].sum(); bias['err_true_lacks_type'] += (err & ~has[r, qy]).sum()
    bias['err_pred_has_type'] += (err & has[r, pred]).sum()
    bias['frac_brands_with_type'] += has.mean() * len(qi)
size = np.array([len(P[b]) for b in brands])
for name in res:
    a = np.mean(res[name], 0) * 100
    print(name, 'all %.1f' % a.mean(), ' '.join(f'[{lo},{hi}) n={((size>=lo)&(size<hi)).sum()} {a[(size>=lo)&(size<hi)].mean():.1f}' for lo, hi in ((10, 20), (20, 50), (50, 150), (150, 9999))))
b = bias; print(f"queries whose true brand's 5 supports contain their type: {b['true_has_type']/b['queries']*100:.1f}%")
print(f"accuracy when true supports contain type vs not: see errors -> errors where true lacks type: {b['err_true_lacks_type']/b['errors']*100:.1f}% of errors")
print(f"errors where predicted brand's supports contain query type: {b['err_pred_has_type']/b['errors']*100:.1f}%  (base rate: avg brand has type {b['frac_brands_with_type']/b['queries']*100:.1f}%)")
