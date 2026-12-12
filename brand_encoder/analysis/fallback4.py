"""The ~4% case: a named brand that v1.1 has no price data for (not one of its brand families, not in Wai Han's catalogs).
v1.1 today prices it from the photo alone. Fallback: find the nearest KNOWN brands with our encoder
(brand vector = photo(s) + name) and use their price level for the garment type.

Protocol: 5 folds grouped by brand over all 72.8k items; in each fold the price model and the neighbour price table see
only the other folds' brands, so every scored brand is unseen (no price history). Scored items: brands outside the
catalogs. Two groups:  clean = val+test brands (our encoder never saw them either), all = + train brands (encoder saw
their photos with brand labels, never their prices).
Price model = ridge on log list price over [photo features + type (+ fallback columns)].
  photo base: 'standin' = frozen SigLIP2-SO400M (ours, now) | 'appraiser' = v1.1's own frozen features (PCA 256 / file)
usage: python analysis/fallback4.py [standin|appraiser]"""
import sys, os, json, csv, glob, collections, numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
R = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
SGN = os.environ.get('SGN_PREDICTOR', f'{R}/price_predictor_v2')   # snapshot of huggingface.co/linsha1/flatlay-price-predictor
sys.path.insert(0, SGN)
import joblib, sgnprice as sp
BASE = (sys.argv[1:] or ['standin'])[0]
l2 = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
meta = {r['source'] + '_' + r['sku']: (r, s) for s in ('train', 'val', 'test') for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv'))}
def load_feats(d):
    out = {}
    for s in ('train', 'val', 'test'):
        F = np.load(f'{d}/{s}_with_logo.npy').astype(np.float32); out.update(zip(json.load(open(f'{d}/{s}_with_logo.json'))['skus'], F))
    return out
FTd, FZd = load_feats(f'{R}/runs/siglip2_ft12/feats'), load_feats(f'{R}/feats/siglip2_so')
if BASE == 'appraiser':
    A = f'{R}/price_runs/afeats'; ak = json.load(open(f'{A}/keys.json')); ch = sorted(glob.glob(f'{A}/chunk*.npz'))
    files = list(np.load(ch[0]).keys()); X = {f: np.concatenate([np.load(c)[f] for c in ch]).astype(np.float32) for f in files}
    ak = ak[:len(X[files[0]])]
    Pm = np.hstack([PCA(256, random_state=0).fit_transform((X[f] - X[f].mean(0)) / (X[f].std(0) + 1e-6)) for f in files]); del X
    Pd = dict(zip(ak, Pm))
else:
    Pd = FZd
keys = [k for k in meta if k in FTd and k in FZd and k in Pd and float(meta[k][0]['original_usd'] or 0) > 0]
rows = [meta[k][0] for k in keys]; split = np.array([meta[k][1] for k in keys])
FT = l2(np.stack([FTd[k] for k in keys])); FZ = l2(np.stack([FZd[k] for k in keys])); P = np.stack([Pd[k] for k in keys])
y = np.log([float(r['original_usd']) for r in rows]); brand = np.array([r['brand_norm'] for r in rows])
typ_s = np.array([r['type'] for r in rows]); TY = sorted(set(typ_s)); ti = np.array([TY.index(t) for t in typ_s])
typ = np.eye(len(TY), dtype=np.float32)[ti]
T = np.load(f'{R}/data/brand_text_train.npz'); C = np.load(f'{R}/analysis/text_cache.npz')
NMd = dict(zip(T['brands'], T['emb'])) | dict(zip(C['bnames'], C['name'])); NM = l2(np.stack([NMd[b] for b in brand]))
TA = np.load(f'{R}/analysis/title_all.npz'); TAe = TA['emb'].astype(np.float32); DSd = dict(zip(TA['keys'], TAe)); z0 = np.zeros(TAe.shape[1], np.float32)
DS = np.stack([DSd.get(k, z0) for k in keys])    # description text, brand words stripped
ext = set(joblib.load(f'{SGN}/state/ext.joblib')['keys'])
disp = {r['brand_norm']: r['brand'] for r in rows}
in_cat = {b: bool(sp.ext_key(disp[b], ext) or sp.ext_key(b, ext)) for b in set(brand)}
nocat = np.array([not in_cat[b] for b in brand]); clean = nocat & (split != 'train')
print(f'base={BASE}  items {len(keys)}  not-in-catalog items {nocat.sum()} ({len(set(brand[nocat]))} brands), clean {clean.sum()} ({len(set(brand[clean]))} brands)', flush=True)

PARTS = {  # name -> list of (block weight, component); components: ft fine-tuned photo, fz frozen photo, nm name text, ds description
    'name': [(1, 'nm')], 'desc': [(1, 'ds')], 'frozen photo': [(1, 'fz')], 'ours photo': [(1, 'ft'), (.5, 'fz')],
    'ours photo+name': [(1, 'ft'), (2, 'fz.25+nm.75')], 'ours photo+desc': [(1, 'ft'), (.5, 'fz'), (1, 'ds')],
    'name+desc': [(1, 'nm'), (1, 'ds')], 'ours photo+name+desc': [(1, 'ft'), (2, 'fz.25+nm.75'), (1, 'ds')]}
def build(kind, ft, fz, nm, ds):
    c = dict(ft=ft, fz=fz, nm=nm, ds=l2(ds + 1e-9), **{'fz.25+nm.75': l2(0.25 * fz + 0.75 * nm)})
    return np.hstack([w * c[n] for w, n in PARTS[kind]])
def qvecs(kind, k):
    """query-brand vector per item from k photos of its brand (the item itself + k-1 others, photos only) + name"""
    rng = np.random.default_rng(0); idx = collections.defaultdict(list)
    for i, b in enumerate(brand): idx[b].append(i)
    ft, fz, ds = FT.copy(), FZ.copy(), DS.copy()
    if k > 1:
        for b, ii in idx.items():
            ii = np.array(ii)
            for i in ii:
                s = np.r_[i, rng.choice(ii[ii != i], min(k - 1, len(ii) - 1), replace=False)]
                ft[i] = FT[s].mean(0); fz[i] = FZ[s].mean(0); ds[i] = DS[s].mean(0)
        ft, fz = l2(ft), l2(fz)
    return build(kind, ft, fz, NM, ds)
def rvecs(kind, bs, ix):
    """reference (known) brand vectors from all their training-fold photos + name"""
    out = []
    for b in bs:
        s = ix[brand[ix] == b]
        out.append(build(kind, l2(FT[s].mean(0))[None], l2(FZ[s].mean(0))[None], l2(NMd[b])[None], DS[s].mean(0)[None])[0])
    return np.stack(out)
def levels(bs, ix, kk=4):
    """brand x type level (median, shrunk toward the brand median) and spread, from training-fold prices only"""
    L = np.zeros((len(bs), len(TY))); S = np.zeros(len(bs))
    for j, b in enumerate(bs):
        s = ix[brand[ix] == b]; mb = np.median(y[s]); S[j] = y[s].std() if len(s) > 1 else 0.5
        for t in range(len(TY)):
            st = s[ti[s] == t]; n = len(st)
            L[j, t] = (n * np.median(y[st]) + kk * mb) / (n + kk) if n else mb
    return L, S
def nbr_cols(Q, items, Vr, L, S, own=None, k=10, temp=20):
    Sim = Q[items] @ Vr.T
    if own is not None: Sim[own >= 0, own[own >= 0]] = -9          # a training-fold brand never sees itself
    nn = np.argsort(-Sim, 1)[:, :k]; s = np.take_along_axis(Sim, nn, 1); w = np.exp((s - s[:, :1]) * temp); w /= w.sum(1, keepdims=True)
    lv = (w * L[nn, ti[items][:, None]]).sum(1); sd = (w * S[nn]).sum(1)
    return np.column_stack([lv, sd, s[:, 0], s[:, 0] - s[:, 1]]), lv

configs = [('photo only (= v1.1 today)', None, 1)] + [(f'+ fallback: {kd} ({k} photo{"s" if k > 1 else ""})', kd, k)
           for kd in PARTS for k in (1, 5)] + [('+ fallback: ALL neighbour sets together (5 photos)', 'ALL', 5)]
configs = [c for c in configs if not (c[1] in ('name',) and c[2] == 5)]       # name-only does not depend on photos
Q = {(kind, k): qvecs(kind, k) for _, kind, k in configs if kind and kind != 'ALL'}
err = collections.defaultdict(lambda: np.full(len(y), np.nan)); lv_err = collections.defaultdict(lambda: np.full(len(y), np.nan))
for f, (tr, te) in enumerate(GroupKFold(5).split(P, y, brand)):
    bs = sorted(set(brand[tr])); bi = {b: j for j, b in enumerate(bs)}; L, S = levels(bs, tr)
    own = np.array([bi[b] for b in brand[tr]])
    Vr = {kind: rvecs(kind, bs, tr) for kind in PARTS}
    for name, kind, k in configs:
        Atr, Ate = [P[tr], typ[tr]], [P[te], typ[te]]
        if kind == 'ALL':
            for kd in PARTS:
                kq = 1 if kd == 'name' else 5
                Atr.append(nbr_cols(Q[(kd, kq)], tr, Vr[kd], L, S, own)[0]); Ate.append(nbr_cols(Q[(kd, kq)], te, Vr[kd], L, S)[0])
        elif kind:
            ctr, _ = nbr_cols(Q[(kind, k)], tr, Vr[kind], L, S, own); cte, lv = nbr_cols(Q[(kind, k)], te, Vr[kind], L, S)
            Atr.append(ctr); Ate.append(cte); lv_err[name][te] = np.abs(lv - y[te])
        Atr, Ate = np.hstack(Atr), np.hstack(Ate); mu, sd = Atr.mean(0), Atr.std(0) + 1e-6
        m = Ridge(100).fit((Atr - mu) / sd, y[tr]); err[name][te] = np.abs(m.predict((Ate - mu) / sd) - y[te])
    print(f'  fold {f} done', flush=True)

md = lambda e: (np.exp(np.median(e)) - 1) * 100
res = {}
for grp, mask in (('clean: val+test brands outside the catalogs', clean), ('all brands outside the catalogs', nocat)):
    bl = brand[mask]; ub = np.array(sorted(set(bl))); rng = np.random.default_rng(0); b0 = err[configs[0][0]][mask]
    print(f'\n== {grp}: {mask.sum()} items, {len(ub)} brands   (MdSA, lower is better; 95% CI by resampling brands)')
    for name, kind, k in configs:
        e = err[name][mask]; d = []
        for _ in range(500):
            pick = rng.choice(ub, len(ub)); ii = np.concatenate([np.flatnonzero(bl == b) for b in pick])
            d.append(md(e[ii]) - md(b0[ii]))
        lo, hi = np.percentile(d, [2.5, 97.5]); extra = '' if kind in (None, 'ALL') else f'   neighbour level alone {md(lv_err[name][mask]):5.1f}%'
        print(f'  {name:52s} {md(e):5.1f}%   within 2x {np.mean(e <= np.log(2)) * 100:5.1f}%' +
              ('' if not kind else f'   vs photo only {md(e) - md(b0):+5.1f} [{lo:+.1f}, {hi:+.1f}]') + extra, flush=True)
        res[f'{grp} | {name}'] = round(md(e), 2)
json.dump(res, open(f'{R}/price_runs/fallback4_{BASE}.json', 'w'), indent=1)
