"""Proxy for 'does the brand encoder help the appraiser on unseen brands?'
Items: val+test (brands never seen by the encoders' brand training). 5-fold CV grouped by BRAND, so every
prediction is for a brand absent from the regressor's training folds. Target: log list price (original_usd)."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, json, csv, numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
R = ROOT
meta = {}
for s in ('val', 'test'):
    for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv')): meta[r['source'] + '_' + r['sku']] = r
def feats(d, variant='with_logo'):
    out = {}
    for s in ('val', 'test'):
        F = np.load(f'{d}/{s}_{variant}.npy').astype(np.float32); sk = json.load(open(f'{d}/{s}_{variant}.json'))['skus']
        out.update(zip(sk, F))
    return out
enc = {n: feats(d) for n, d in (('frozen', f'{R}/feats/siglip2_so'), ('fsig', f'{R}/feats/fsiglip'), ('ours', sys.argv[1] if len(sys.argv) > 1 else f'{R}/runs/siglip2_ft12/feats'))}
keys = [k for k in enc['ours'] if k in enc['frozen'] and k in enc['fsig'] and float(meta[k]['original_usd'] or 0) > 0]
y = np.log(np.array([float(meta[k]['original_usd']) for k in keys])); g = np.array([meta[k]['brand_norm'] for k in keys])
typ = np.array([meta[k]['type'] for k in keys]); T1 = (typ[:, None] == np.unique(typ)[None]).astype(np.float32)
X = {n: np.stack([enc[n][k] for k in keys]) for n in enc}
def knn_price(Z, tr, te, k=20):
    # mean log price of the k most similar items from OTHER brands (training folds only): "what do look-alikes cost"
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); S = Zn[te] @ Zn[tr].T
    nn = np.argpartition(-S, k, 1)[:, :k]; w = np.take_along_axis(S, nn, 1); w = np.exp(w * 10); w /= w.sum(1, keepdims=True)
    return (y[tr][nn] * w).sum(1)
def run(name, build):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(y, y, g):
        Xtr, Xte = build(tr, te)
        m = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
    e = np.abs(pred - y); mdsa = (np.exp(np.median(e)) - 1) * 100
    print(f'{name:48s} MdSA {mdsa:5.1f}%  within±20% {np.mean(np.exp(e) <= 1.2)*100:5.1f}%  within2x {np.mean(e <= np.log(2))*100:5.1f}%', flush=True)
def lin(*names, knn=None):
    def b(tr, te):
        parts_tr, parts_te = [X[n][tr] for n in names] + [T1[tr]], [X[n][te] for n in names] + [T1[te]]
        if knn:
            # inner OOF for the training rows so the regressor sees honest knn features
            ktr = np.zeros(len(tr))
            for a, bb in GroupKFold(5).split(tr, tr, g[tr]): ktr[bb] = knn_price(X[knn], tr[a], tr[bb])
            parts_tr.append(ktr[:, None]); parts_te.append(knn_price(X[knn], tr, te)[:, None])
        return np.hstack(parts_tr), np.hstack(parts_te)
    return b
print(f'items {len(y)}  brands {len(set(g))}  (5-fold grouped by brand -> all predictions are unseen-brand)')
run('type only (mean price per type)', lambda tr, te: (T1[tr], T1[te]))
run('frozen SigLIP2', lin('frozen'))
run('frozen SigLIP2 + FashionSigLIP', lin('frozen', 'fsig'))
run('frozen SigLIP2 + brand encoder', lin('frozen', 'ours'))
run('frozen SigLIP2 + knn price (frozen space)', lin('frozen', knn='frozen'))
run('frozen SigLIP2 + knn price (brand-encoder space)', lin('frozen', knn='ours'))
run('frozen SigLIP2 + brand encoder + knn price (enc)', lin('frozen', 'ours', knn='ours'))
