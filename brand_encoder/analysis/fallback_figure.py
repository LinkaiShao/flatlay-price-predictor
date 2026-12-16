"""Example figure for the report: an unseen brand outside the catalogs -> nearest known brands (photo + name vector, 5 photos)
-> their typical price for the type -> price, vs photo only. Honest setting: price model and reference brands = train
split only; queries = val+test brands outside Wai Han's catalogs (encoder never saw them). The example is the clean item
whose fallback error is closest to the clean-set median (a typical case, not a best case)."""
import sys, os, json, csv, collections, numpy as np
from sklearn.linear_model import Ridge
R = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
SGN = os.environ.get('SGN_PREDICTOR', f'{R}/price_predictor_v2')   # snapshot of huggingface.co/linsha1/flatlay-price-predictor
sys.path.insert(0, SGN)
import joblib, sgnprice as sp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
meta = {r['source'] + '_' + r['sku']: (r, s) for s in ('train', 'val', 'test') for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv'))}
def load_feats(d):
    out = {}
    for s in ('train', 'val', 'test'):
        F = np.load(f'{d}/{s}_with_logo.npy').astype(np.float32); out.update(zip(json.load(open(f'{d}/{s}_with_logo.json'))['skus'], F))
    return out
FTd, FZd = load_feats(f'{R}/runs/siglip2_ft12/feats'), load_feats(f'{R}/feats/siglip2_so')
keys = [k for k in meta if k in FTd and k in FZd and float(meta[k][0]['original_usd'] or 0) > 0]
rows = [meta[k][0] for k in keys]; split = np.array([meta[k][1] for k in keys])
FT = l2(np.stack([FTd[k] for k in keys])); FZ = l2(np.stack([FZd[k] for k in keys]))
y = np.log([float(r['original_usd']) for r in rows]); brand = np.array([r['brand_norm'] for r in rows])
TY = sorted({r['type'] for r in rows}); ti = np.array([TY.index(r['type']) for r in rows]); typ = np.eye(len(TY))[ti]
T = np.load(f'{R}/data/brand_text_train.npz'); C = np.load(f'{R}/analysis/text_cache.npz')
NMd = dict(zip(T['brands'], T['emb'])) | dict(zip(C['bnames'], C['name']))
ext = set(joblib.load(f'{SGN}/state/ext.joblib')['keys']); disp = {r['brand_norm']: r['brand'] for r in rows}
nocat = np.array([not (sp.ext_key(disp[b], ext) or sp.ext_key(b, ext)) for b in brand])
tr = np.flatnonzero(split == 'train'); q = np.flatnonzero(nocat & (split != 'train'))
vec = lambda ft, fz, nm: np.concatenate([l2(ft), 2 * l2(0.25 * l2(fz) + 0.75 * l2(nm))])
bs = sorted(set(brand[tr])); idx = collections.defaultdict(list)
for i in tr: idx[brand[i]].append(i)
Vr = np.stack([vec(FT[idx[b]].mean(0), FZ[idx[b]].mean(0), NMd[b]) for b in bs])
L = np.array([[np.median(y[[i for i in idx[b] if ti[i] == t]]) if any(ti[i] == t for i in idx[b]) else np.median(y[idx[b]])
               for t in range(len(TY))] for b in bs]); S = np.array([y[idx[b]].std() if len(idx[b]) > 1 else .5 for b in bs])
bi = {b: j for j, b in enumerate(bs)}
def nbr(V, t, excl=None, k=10, temp=20):
    s = Vr @ V
    if excl is not None: s[excl] = -9
    nn = np.argsort(-s)[:k]; w = np.exp((s[nn] - s[nn[0]]) * temp); w /= w.sum()
    return nn, s[nn], np.array([(w * L[nn, t]).sum(), (w * S[nn]).sum(), s[nn[0]], s[nn[0]] - s[nn[1]]])
# training rows: own brand excluded; 1 photo + name per item (cheap, as the model input distribution)
Ctr = np.stack([nbr(vec(FT[i], FZ[i], NMd[brand[i]]), ti[i], bi[brand[i]])[2] for i in tr])
A0 = np.hstack([FZ[tr], typ[tr]]); A1 = np.hstack([A0, Ctr])
def fit(A):
    mu, sd = A.mean(0), A.std(0) + 1e-6; return Ridge(100).fit((A - mu) / sd, y[tr]), mu, sd
m0, m1 = fit(A0), fit(A1)
pred = lambda m, A: m[0].predict((A - m[1]) / m[2])
rng = np.random.default_rng(0); qb = collections.defaultdict(list)
for i in q: qb[brand[i]].append(i)
out = []
for i in q:
    ii = np.array(qb[brand[i]]); s = np.r_[i, rng.choice(ii[ii != i], min(4, len(ii) - 1), replace=False)]
    nn, sims, c = nbr(vec(FT[s].mean(0), FZ[s].mean(0), NMd[brand[i]]), ti[i])
    p0 = pred(m0, np.hstack([FZ[i], typ[i]])[None])[0]; p1 = pred(m1, np.hstack([FZ[i], typ[i], c])[None])[0]
    out.append((i, p0, p1, nn, sims, s))
e0 = np.array([abs(o[1] - y[o[0]]) for o in out]); e1 = np.array([abs(o[2] - y[o[0]]) for o in out])
md = lambda e: (np.exp(np.median(e)) - 1) * 100
print(f'clean {len(q)} items: photo only {md(e0):.1f}%  fallback (photo+name, 5 photos) {md(e1):.1f}%')
def nice(n):
    if not n.isupper(): return n
    return ' '.join(w.lower() if w in ('OF', 'THE', 'AND') else w if len(w) <= 3 else w.title() for w in n.split())
img = lambda k: Image.open(os.path.join(R, 'data/cache576', os.path.splitext(meta[k][0]['no_logo'] or meta[k][0]['with_logo'])[0] + '.jpg')).convert('RGB')
# hand-picked by rule: success = largest improvement among items the fallback prices within 20%;
# still fails = largest fallback miss, from a different brand
ok = np.flatnonzero(e1 <= np.log(1.2)); js = int(ok[np.argmax((e0 - e1)[ok])])
jf = max((j for j in range(len(out)) if brand[out[j][0]] != brand[out[js][0]]), key=lambda j: e1[j])
fig = plt.figure(figsize=(10, 6.6)); gs = fig.add_gridspec(2, 5, width_ratios=[1.4, .2, 1, 1, 1], hspace=.55, wspace=.1)
picked = []
for row, (j, tag) in enumerate(((js, 'success'), (jf, 'still fails'))):
    i, p0, p1, nn, sims, sup = out[j]; r = rows[i]
    ax = fig.add_subplot(gs[row, 0]); ax.imshow(img(keys[i])); ax.axis('off')
    bname = nice(r['brand'])
    ax.set_title(f'({"ab"[row]}) {tag}\n{bname} {r["type"]}\nbrand never seen, in no catalog', fontsize=9, wrap=True)
    ax.text(.5, -.04, f'true ${float(r["original_usd"]):,.0f}\nphoto only ${np.exp(p0):,.0f}\n+ similar brands ${np.exp(p1):,.0f}',
            transform=ax.transAxes, ha='center', va='top', fontsize=9)
    nb = []
    for n in range(3):
        b = bs[nn[n]]; ex = [k for k in idx[b] if ti[k] == ti[i]] or idx[b]
        a = fig.add_subplot(gs[row, 2 + n]); a.imshow(img(keys[ex[0]])); a.axis('off')
        a.set_title(f'#{n + 1} {nice(disp[b])}\ntypical {TY[ti[i]]} ${np.exp(L[nn[n], ti[i]]):,.0f}', fontsize=8)
        nb.append((disp[b], float(sims[n]), float(np.exp(L[nn[n], ti[i]]))))
    picked.append(dict(tag=tag, item=keys[i], brand=r['brand'], type=r['type'], true=float(r['original_usd']),
                       photo_only=float(np.exp(p0)), fallback=float(np.exp(p1)), neighbours=nb))
os.makedirs(f'{R}/price_runs', exist_ok=True)
fig.savefig(f'{R}/price_runs/daixuan_fallback.pdf', bbox_inches='tight'); fig.savefig(f'{R}/price_runs/daixuan_fallback.png', dpi=110, bbox_inches='tight')
json.dump(dict(picked=picked, clean_photo_only=md(e0), clean_fallback=md(e1), n=len(q)), open(f'{R}/price_runs/daixuan_fallback.json', 'w'), indent=1)
print(json.load(open(f'{R}/price_runs/daixuan_fallback.json')))
