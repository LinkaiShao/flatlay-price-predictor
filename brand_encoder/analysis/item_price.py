"""Item encoder for PRICE: one vector per item = [fine-tuned photo ; frozen photo ; brand-name text ; description text].
Ridge on log list price. Scored on the 18.7k val+test items (213 brands our encoder never saw).
 U = unseen brands: price model trained on the 1,927 train brands only.
 K = known brands, new products: 5-fold over val+test grouped by product (brand+title), train items always in training."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json, csv, re, collections, numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
R = ROOT
rows = {r['source'] + '_' + r['sku']: (r, s) for s in ('train', 'val', 'test') for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv'))}
def feats(d):
    out = {}
    for s in ('train', 'val', 'test'):
        F = np.load(f'{d}/{s}_with_logo.npy').astype(np.float32); out.update(zip(json.load(open(f'{d}/{s}_with_logo.json'))['skus'], F))
    return out
FT, FZ = feats(f'{R}/runs/siglip2_ft12/feats'), feats(f'{R}/feats/siglip2_so')
TA = np.load(f'{R}/analysis/title_all.npz'); DS = dict(zip(TA['keys'], TA['emb'].astype(np.float32)))
T = np.load(f'{R}/data/brand_text_train.npz'); C = np.load(f'{R}/analysis/text_cache.npz'); NM = dict(zip(T['brands'], T['emb'])) | dict(zip(C['bnames'], C['name']))
keys = [k for k in rows if k in FT and k in FZ and k in DS and float(rows[k][0]['original_usd'] or 0) > 0]
r_ = [rows[k][0] for k in keys]; split = np.array([rows[k][1] for k in keys])
y = np.log([float(r['original_usd']) for r in r_]); brand = np.array([r['brand_norm'] for r in r_])
TY = sorted({r['type'] for r in r_}); typ = np.array([[r['type'] == t for t in TY] for r in r_], np.float32)
prod = np.array([r['brand_norm'] + '|' + re.sub(r'\W+', ' ', r['title'].lower()).strip() for r in r_])
B = {'photo (frozen SigLIP2)': np.stack([FZ[k] for k in keys]), 'photo (our fine-tuned)': np.stack([FT[k] for k in keys]),
     'brand name': np.stack([NM[b] for b in brand]), 'description': np.stack([DS[k] for k in keys])}
def fit(tr, te, names, alpha):
    A = np.hstack([B[n] for n in names] + [typ]); mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6; A = (A - mu) / sd
    return np.abs(Ridge(alpha).fit(A[tr], y[tr]).predict(A[te]) - y[te])
def pick_alpha(tr, names):
    g = brand[tr]; a, b = next(GroupKFold(5).split(tr, tr, g)); best = None
    for al in (30, 100, 300, 1000, 3000):
        e = np.median(fit(tr[a], tr[b], names, al)); best = min(best or (e, al), (e, al))
    return best[1]
CONF = [('photo only, frozen SigLIP2 (baseline)', ['photo (frozen SigLIP2)']),
        ('photo, frozen + our fine-tuned', ['photo (frozen SigLIP2)', 'photo (our fine-tuned)']),
        ('photo + description', ['photo (frozen SigLIP2)', 'photo (our fine-tuned)', 'description']),
        ('photo + brand name', ['photo (frozen SigLIP2)', 'photo (our fine-tuned)', 'brand name']),
        ('ITEM ENCODER: photo + brand name + description', ['photo (frozen SigLIP2)', 'photo (our fine-tuned)', 'brand name', 'description'])]
def report(tag, errs):
    b0 = errs[CONF[0][0]]; rng = np.random.default_rng(0)
    print(f'\n{tag}  ({len(b0)} scored items)')
    for n, _ in CONF:
        e = errs[n]; d = [np.median(e[i]) - np.median(b0[i]) for i in (rng.integers(0, len(e), len(e)) for _ in range(200))]
        lo, hi = np.exp(np.percentile(d, [2.5, 97.5]))
        print(f'  {n:48s} MdSA {(np.exp(np.median(e)) - 1) * 100:5.1f}%  within±20% {np.mean(np.exp(e) <= 1.2) * 100:5.1f}%  within 2x {np.mean(e <= np.log(2)) * 100:5.1f}%', flush=True)
tr = np.flatnonzero(split == 'train'); te = np.flatnonzero(split != 'train')
report('U: UNSEEN brands (trained on train brands only)', {n: fit(tr, te, c, pick_alpha(tr, c)) for n, c in CONF})
errs = collections.defaultdict(list); gte = prod[te]
for a, b in GroupKFold(5).split(te, te, gte):
    trk = np.r_[tr, te[a]]
    for n, c in CONF: errs[n].append(fit(trk, te[b], c, 300))
report('K: KNOWN brands, new products', {n: np.concatenate(v) for n, v in errs.items()})
