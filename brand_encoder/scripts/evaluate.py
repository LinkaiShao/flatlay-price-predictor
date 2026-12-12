"""Evaluate embeddings on unseen brands. Usage: python evaluate.py <feat_dir> [split]"""
import sys, os, json, collections, numpy as np, faiss
sys.path.insert(0, os.path.dirname(__file__)); from common import *
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI, roc_auc_score

def load(fdir, split, variant):
    F = np.load(f'{fdir}/{split}_{variant}.npy').astype(np.float32)
    sk = json.load(open(f'{fdir}/{split}_{variant}.json'))['skus']
    return F, {s: i for i, s in enumerate(sk)}

def fewshot(F, idx, split, variant, ks=(1, 5), reps=5):
    sup = load_rows(f'{split}_support_5shot'); qry = load_rows(f'{split}_query')
    pool = collections.defaultdict(list)
    for r in sorted(sup, key=lambda r: int(r['shot_rank'])) + qry:
        k = r['source'] + '_' + r['sku']
        if k in idx: pool[r['brand_norm']].append(idx[k])
    brands = sorted(pool); res = {}
    for rep in range(reps):
        rng = np.random.default_rng(rep)
        P = {b: (pool[b] if rep == 0 else list(rng.permutation(pool[b]))) for b in brands}
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        for k in ks:
            protos = np.stack([F[P[b][:k]].mean(0) for b in brands]); protos /= np.linalg.norm(protos, axis=1, keepdims=True)
            S = F[qi] @ protos.T; top = np.argsort(-S, 1)[:, :5]
            hit1 = top[:, 0] == qy; hit5 = (top == qy[:, None]).any(1)
            macro = np.mean([hit1[qy == j].mean() for j in range(len(brands))])
            for name, v in ((f'{k}shot_top1', hit1.mean()), (f'{k}shot_top5', hit5.mean()), (f'{k}shot_top1_macro', macro)):
                res.setdefault(name, []).append(v)
    return {k: round(float(np.mean(v)) * 100, 2) for k, v in res.items()}, len(brands)

def cluster_retrieval(F, labels, types, seed=0):
    y = np.unique(labels, return_inverse=True)[1]; K = y.max() + 1
    km = faiss.Kmeans(F.shape[1], int(K), niter=50, seed=seed, spherical=True, gpu=False); km.train(F)
    pred = km.index.search(F, 1)[1][:, 0]
    # retrieval mAP@R (R = #other items of same brand), capped at 1000 neighbours
    index = faiss.IndexFlatIP(F.shape[1]); index.add(F)
    _, nn = index.search(F, 1001); nn = nn[:, 1:]
    cnt = np.bincount(y); maps = []; r1 = []
    for i in range(len(F)):
        R = min(cnt[y[i]] - 1, 1000)
        if R == 0: continue
        rel = (y[nn[i, :R]] == y[i]); r1.append(rel[0])
        maps.append((np.cumsum(rel) / np.arange(1, R + 1) * rel).sum() / R)
    # pair verification with same-type negatives
    rng = np.random.default_rng(seed); n = 20000
    # positives: same brand AND same type; negatives: different brand, same type -> isolates brand
    byb = collections.defaultdict(list); byt = collections.defaultdict(list)
    for i, (b, t) in enumerate(zip(y, types)): byb[(b, t)].append(i); byt[t].append(i)
    bs = [b for b in byb if len(byb[b]) > 1]; pos = []; neg = []
    while len(pos) < n:
        b = bs[rng.integers(len(bs))]; i, j = rng.choice(byb[b], 2, replace=False); pos.append((i, j))
    while len(neg) < n:
        i = rng.integers(len(F)); j = byt[types[i]][rng.integers(len(byt[types[i]]))]
        if y[i] != y[j]: neg.append((i, j))
    P_ = np.array(pos + neg); s = (F[P_[:, 0]] * F[P_[:, 1]]).sum(1)
    auc = roc_auc_score(np.r_[np.ones(n), np.zeros(n)], s)
    return dict(NMI=round(NMI(y, pred) * 100, 2), ARI=round(ARI(y, pred) * 100, 2),
                R1=round(float(np.mean(r1)) * 100, 2), mAP_R=round(float(np.mean(maps)) * 100, 2), pairAUC=round(auc * 100, 2))

def evaluate(fdir, split='test'):
    out = {}
    rows = {r['source'] + '_' + r['sku']: r for r in load_rows(split)}
    for variant in ('no_logo', 'with_logo'):
        F, idx = load(fdir, split, variant)
        fs, nb = fewshot(F, idx, split, variant)
        inv = sorted(idx, key=idx.get)
        cr = cluster_retrieval(F, np.array([rows[s]['brand_norm'] for s in inv]), [rows[s]['type'] for s in inv])
        out[variant] = {**fs, **cr, 'n_items': len(F), 'n_brands': nb}
    return out

if __name__ == '__main__':
    fdir = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else 'test'
    r = evaluate(fdir, split)
    json.dump(r, open(f'{fdir}/eval_{split}.json', 'w'), indent=1)
    for v, d in r.items(): print(os.path.basename(fdir), split, v, json.dumps(d))
