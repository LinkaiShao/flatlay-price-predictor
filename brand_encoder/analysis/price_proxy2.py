"""Fair proxy for the appraiser's unseen-brand regime: fit on TRAIN brands (54k items, 1,927 brands),
predict list price for val+test brands (213 brands the encoder and the regressor never saw).
Usage: price_proxy2.py <our_feat_dir> [<our_feat_dir2> ...]"""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, json, csv, numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
R = ROOT
meta = {}
for s in ('train', 'val', 'test'):
    for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv')): meta[r['source'] + '_' + r['sku']] = r
def feats(d, splits):
    out = {}
    for s in splits:
        F = np.load(f'{d}/{s}_with_logo.npy').astype(np.float32); sk = json.load(open(f'{d}/{s}_with_logo.json'))['skus']
        out.update(zip(sk, F))
    return out
dirs = {'frozen': f'{R}/feats/siglip2_so'}
for d in sys.argv[1:]: dirs[d.rstrip('/').split('/')[-2]] = d
tr_f = {n: feats(d, ['train']) for n, d in dirs.items()}; te_f = {n: feats(d, ['val', 'test']) for n, d in dirs.items()}
def ok(k): return float(meta[k]['original_usd'] or 0) > 0
ktr = [k for k in tr_f['frozen'] if all(k in tr_f[n] for n in dirs) and ok(k)]
kte = [k for k in te_f['frozen'] if all(k in te_f[n] for n in dirs) and ok(k)]
ytr = np.log([float(meta[k]['original_usd']) for k in ktr]); yte = np.log([float(meta[k]['original_usd']) for k in kte])
gtr = np.array([meta[k]['brand_norm'] for k in ktr])
TY = sorted({meta[k]['type'] for k in ktr})
def onehot(ks): return np.array([[meta[k]['type'] == t for t in TY] for k in ks], np.float32)
Xtr = {n: np.stack([tr_f[n][k] for k in ktr]) for n in dirs}; Xte = {n: np.stack([te_f[n][k] for k in kte]) for n in dirs}
def knn(Zq, Zb, yb, k=20, temp=10):
    Zq = Zq / np.linalg.norm(Zq, axis=1, keepdims=True); Zb = Zb / np.linalg.norm(Zb, axis=1, keepdims=True); out = []
    for i in range(0, len(Zq), 4096):
        S = Zq[i:i+4096] @ Zb.T; nn = np.argpartition(-S, k, 1)[:, :k]
        w = np.exp(np.take_along_axis(S, nn, 1) * temp); w /= w.sum(1, keepdims=True); out.append((yb[nn] * w).sum(1))
    return np.concatenate(out)
KNN = {}
def knn_feats(n):
    if n not in KNN:
        oof = np.zeros(len(ytr))          # train rows: neighbours from other brands only (grouped OOF), like test
        for a, b in GroupKFold(5).split(ytr, ytr, gtr): oof[b] = knn(Xtr[n][b], Xtr[n][a], ytr[a])
        KNN[n] = (oof, knn(Xte[n], Xtr[n], ytr))
    return KNN[n]
def run(label, names, knn_from=()):
    A = [Xtr[n] for n in names] + [onehot(ktr)]; B = [Xte[n] for n in names] + [onehot(kte)]
    for n in knn_from: o, t = knn_feats(n); A.append(o[:, None]); B.append(t[:, None])
    A, B = np.hstack(A), np.hstack(B); mu, sd = A.mean(0), A.std(0) + 1e-6
    best = None
    for alpha in (1, 10, 100, 1000):      # alpha picked on a brand-grouped hold-out inside train
        tr_i, va_i = next(GroupKFold(5).split(A, ytr, gtr))
        m = Ridge(alpha).fit((A[tr_i] - mu) / sd, ytr[tr_i]); e = np.median(np.abs(m.predict((A[va_i] - mu) / sd) - ytr[va_i]))
        if best is None or e < best[0]: best = (e, alpha)
    m = Ridge(best[1]).fit((A - mu) / sd, ytr); e = np.abs(m.predict((B - mu) / sd) - yte)
    print(f'{label:50s} MdSA {(np.exp(np.median(e))-1)*100:5.1f}%  within±20% {np.mean(np.exp(e)<=1.2)*100:5.1f}%  within2x {np.mean(e<=np.log(2))*100:5.1f}%  (alpha {best[1]})', flush=True)
print(f'train {len(ytr)} items / {len(set(gtr))} brands -> test {len(yte)} items of unseen brands')
run('frozen SigLIP2', ['frozen'])
run('frozen + knn price (frozen space)', ['frozen'], ['frozen'])
for n in list(dirs)[1:]:
    run(f'frozen + {n}', ['frozen', n])
    run(f'frozen + knn price ({n} space)', ['frozen'], [n])
    run(f'frozen + {n} + knn price ({n} space)', ['frozen', n], [n])
