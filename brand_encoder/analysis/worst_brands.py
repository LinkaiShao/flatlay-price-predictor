"""Why do the worst brands fail? Bottom-quartile test brands (by 5-shot acc) vs the rest, under support policies:
 random k (k=5,10,20), type-covering 5 (one per garment type the brand sells, round-robin), and k=20 with 3 k-means
 prototypes (max). Queries are always items not used as supports; all 128 other brands keep their standard 5 random supports."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, collections, numpy as np
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
from sklearn.cluster import KMeans
fdir = sys.argv[1]
F, sk = load(fdir, 'test', 'no_logo'); idx = {s: i for i, s in enumerate(sk)}
ty = {r['source'] + '_' + r['sku']: r['type'] for s in ('test_support_5shot', 'test_query') for r in load_rows(s)}
T = np.array([ty[s] for s in sk])
pool = next(episodes('test', idx, 1))[1]; brands = sorted(pool); B = len(brands)
def protos_for(sup, nproto=1):
    if nproto == 1 or len(sup) < nproto * 2: return l2(F[sup].mean(0))[None]
    km = KMeans(nproto, n_init=5, random_state=0).fit(F[sup]); return l2(km.cluster_centers_)
def evaluate(policy, reps=5):
    accs = np.zeros((reps, B)); conf = collections.Counter()
    for rep in range(reps):
        rng = np.random.default_rng(rep); P = {b: list(rng.permutation(pool[b])) for b in brands}
        base = [l2(F[P[b][:5]].mean(0))[None] for b in brands]
        for j, b in enumerate(brands):
            sup, qry, protos = policy(P[b], rng)
            if not qry: accs[rep, j] = np.nan; continue
            pr = [protos if jj == j else base[jj] for jj in range(B)]
            S = np.stack([(F[qry] @ p.T).max(1) for p in pr], 1); pred = S.argmax(1)
            accs[rep, j] = (pred == j).mean()
            if rep == 0:
                for p in pred[pred != j]: conf[(b, brands[p])] += 1
    return np.nanmean(accs, 0) * 100, conf
# policies: (items) -> supports, queries, prototypes. Queries fixed as items[20:] so every policy scores the same queries.
def rand_k(k, npr=1): return lambda it, rng: (it[:k], it[20:], protos_for(it[:k], npr))
def type_cover(it, rng):
    byt = collections.defaultdict(list)
    for i in it[:20]: byt[T[i]].append(i)
    sup, ts = [], sorted(byt, key=lambda t: -len(byt[t]))
    while len(sup) < 5:
        for t in ts:
            if byt[t] and len(sup) < 5: sup.append(byt[t].pop(0))
    return sup, it[20:], protos_for(sup)
big = [b for b in brands if len(pool[b]) >= 30]   # need >= 30 items so 20 candidate supports + >=10 queries
res = {}
for name, pol in (('random 5', rand_k(5)), ('type-cover 5', type_cover), ('random 10', rand_k(10)), ('random 20', rand_k(20)), ('random 20, 3 protos', rand_k(20, 3))):
    a, conf = evaluate(pol); res[name] = a
    if name == 'random 5': conf5 = conf
mask = np.array([b in big for b in brands]); a5 = res['random 5']
worst = mask & (a5 <= np.percentile(a5[mask], 25)); rest = mask & ~worst
print(f'brands with >=30 items: {mask.sum()}  (worst quartile {worst.sum()}, rest {rest.sum()}); queries = items beyond the first 20')
for n, a in res.items(): print(f'{n:22s} worst-quartile {np.nanmean(a[worst]):5.1f}   rest {np.nanmean(a[rest]):5.1f}   all {np.nanmean(a[mask]):5.1f}')
wb = [brands[i] for i in np.where(worst)[0]]
print('worst-quartile brands:', ', '.join(f'{b} ({len(pool[b])} items, {len(set(T[pool[b]]))} types)' for b in wb))
print('top confusions of worst brands (true -> predicted, #queries):')
for (t, p), c in sorted(((k, v) for k, v in conf5.items() if k[0] in wb), key=lambda x: -x[1])[:12]: print(f'   {t} -> {p}: {c}')
# spread: mean cosine of items to own centroid
for g, m in (('worst', worst), ('rest', rest)):
    sp = [np.mean(F[pool[b]] @ l2(F[pool[b]].mean(0))) for b, mm in zip(brands, m) if mm]
    print(f'{g}: mean cosine to own brand centroid {np.mean(sp):.3f}')
