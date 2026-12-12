"""Does the combined encoder (image + brand name) improve price prediction for UNSEEN brands?
Fit on train brands (1,927), predict list price for val+test brands (213, never seen by encoder or regressor).
Each unseen brand: first 5 items = supports (photos + name known), remaining items = scored queries.
Brand price prior = similarity-weighted mean price of the nearest TRAIN brands, found with a brand vector:
  frozen-image | name-text | combined (fine-tuned + frozen image + name, the released embed_brand recipe)."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, json, csv, collections, numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
R = ROOT
meta = {}
for s in ('train', 'val', 'test'):
    for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv')): meta[r['source'] + '_' + r['sku']] = r
def feats(d, splits):
    out = {}
    for s in splits:
        F = np.load(f'{d}/{s}_with_logo.npy').astype(np.float32); sk = json.load(open(f'{d}/{s}_with_logo.json'))['skus']; out.update(zip(sk, F))
    return out
l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
FZ = feats(f'{R}/feats/siglip2_so', ['train', 'val', 'test']); FT = feats(f'{R}/runs/siglip2_ft12/feats', ['train', 'val', 'test'])
T = np.load(f'{R}/data/brand_text_train.npz'); C = np.load(f'{R}/analysis/text_cache.npz')
NM = dict(zip(T['brands'], T['emb'])) | dict(zip(C['bnames'], C['name']))
price = lambda k: float(meta[k]['original_usd'] or 0)
split_of = {k: ('train' if k in set() else None) for k in []}
groups = collections.defaultdict(list)
for k, r in meta.items():
    if k in FZ and k in FT and price(k) > 0: groups[(r['brand_norm'], r['source'] if False else '')].append(k)
tr_split = {r['source'] + '_' + r['sku'] for r in csv.DictReader(open(f'{R}/data/splits/train.csv'))}
brands = collections.defaultdict(list)
for (b, _), ks in groups.items(): brands[b] = sorted(ks)
trB = sorted(b for b, ks in brands.items() if ks[0] in tr_split); teB = sorted(b for b in brands if b not in set(trB))
SV_A, SV_B = 2.0, 0.75
def bvec(ks, b, kind):
    fz = l2(np.mean([FZ[k] for k in ks], 0)); ft = l2(np.mean([FT[k] for k in ks], 0))
    if kind == 'frozen image': return fz
    if kind == 'name text': return NM[b]
    if kind == 'combined': return np.concatenate([ft, SV_A * l2((1 - SV_B) * fz + SV_B * NM[b])])
    if kind == 'combined, no name': return np.concatenate([ft, 0.5 * fz])
bp = {b: np.median(np.log([price(k) for k in brands[b]])) for b in trB}      # train brand price level
ytrB = np.array([bp[b] for b in trB])
def prior(qv, Bm, exclude=None, k=10, temp=20):
    S = qv @ Bm.T
    if exclude is not None: S[exclude] = -1e9
    nn = np.argsort(-S)[:k]; w = np.exp((S[nn] - S[nn].max()) * temp); return (w * ytrB[nn]).sum() / w.sum()
TY = sorted({meta[k]['type'] for k in meta})
def x_item(k): return np.concatenate([FZ[k], [meta[k]['type'] == t for t in TY]])
# rows
ktr = [k for b in trB for k in brands[b]]; gtr = np.array([meta[k]['brand_norm'] for k in ktr]); ytr = np.log([price(k) for k in ktr])
kte = [k for b in teB for k in brands[b][5:]]; yte = np.log([price(k) for k in kte])
Xtr = np.stack([x_item(k) for k in ktr]); Xte = np.stack([x_item(k) for k in kte])
def priors(kind):
    Bm = np.stack([bvec(brands[b], b, kind) for b in trB])
    # train rows: each train brand described by 5 of its items (+name), own brand excluded -> mimics the unseen setting
    ptr = {b: prior(bvec(brands[b][:5], b, kind), Bm, exclude=i) for i, b in enumerate(trB)}
    pte = {b: prior(bvec(brands[b][:5], b, kind), Bm) for b in teB}
    return np.array([ptr[meta[k]['brand_norm']] for k in ktr]), np.array([pte[meta[k]['brand_norm']] for k in kte])
def run(label, extra=None, sup_price=False):
    A, B = [Xtr], [Xte]
    if extra is not None: A.append(extra[0][:, None]); B.append(extra[1][:, None])
    A, B = np.hstack(A), np.hstack(B); mu, sd = A.mean(0), A.std(0) + 1e-6
    best = None
    for alpha in (10, 100, 1000):
        tr_i, va_i = next(GroupKFold(5).split(A, ytr, gtr))
        m = Ridge(alpha).fit((A[tr_i] - mu) / sd, ytr[tr_i]); e = np.median(np.abs(m.predict((A[va_i] - mu) / sd) - ytr[va_i]))
        if best is None or e < best[0]: best = (e, alpha)
    m = Ridge(best[1]).fit((A - mu) / sd, ytr); e = np.abs(m.predict((B - mu) / sd) - yte)
    print(f'{label:58s} MdSA {(np.exp(np.median(e))-1)*100:5.1f}%  within±20% {np.mean(np.exp(e)<=1.2)*100:5.1f}%  within 2x {np.mean(e<=np.log(2))*100:5.1f}%', flush=True)
print(f'train {len(ktr)} items / {len(trB)} brands -> {len(kte)} query items of {len(teB)} unseen brands')
run('photo only (frozen SigLIP2 + type)')
for kind in ('frozen image', 'combined, no name', 'name text', 'combined'):
    run(f'+ nearest-train-brand price prior via {kind}', priors(kind))
# reference: if the 5 supports' own prices were known
sp = {b: np.median(np.log([price(k) for k in brands[b][:5]])) for b in teB}
spt = {b: np.median(np.log([price(k) for k in brands[b][:5]])) for b in trB}
run('reference: + median price of the 5 supports (prices known)', (np.array([spt[meta[k]['brand_norm']] for k in ktr]), np.array([sp[meta[k]['brand_norm']] for k in kte])))
