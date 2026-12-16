"""Flexible few-shot scorer for analysis: prototype variants, type-awareness, centering."""
import sys, os, json, collections, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from common import *

def load(fdir, split, variant):
    F = np.load(f'{fdir}/{split}_{variant}.npy').astype(np.float32)
    sk = json.load(open(f'{fdir}/{split}_{variant}.json'))['skus']
    return F, sk

def episodes(split, idx, reps=5):
    sup = load_rows(f'{split}_support_5shot'); qry = load_rows(f'{split}_query')
    pool = collections.defaultdict(list)
    for r in sorted(sup, key=lambda r: int(r['shot_rank'])) + qry:
        k = r['source'] + '_' + r['sku']
        if k in idx: pool[r['brand_norm']].append(idx[k])
    brands = sorted(pool)
    for rep in range(reps):
        rng = np.random.default_rng(rep)
        yield brands, {b: (pool[b] if rep == 0 else list(rng.permutation(pool[b]))) for b in brands}

def l2(x): return x / np.linalg.norm(x, axis=-1, keepdims=True)

def score(F, types, split, idx, k=5, mode='mean', reps=5, return_preds=False):
    """mode: mean | max | mix | type"""
    accs, preds = [], []
    types = np.asarray(types)
    for brands, P in episodes(split, idx, reps):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        Q = F[qi]; S = np.zeros((len(qi), len(brands)), np.float32)
        for j, b in enumerate(brands):
            sidx = P[b][:k]; Sup = F[sidx]
            if mode == 'mean': S[:, j] = Q @ l2(Sup.mean(0))
            elif mode == 'max': S[:, j] = (Q @ Sup.T).max(1)
            elif mode == 'mix': S[:, j] = 0.5 * (Q @ l2(Sup.mean(0))) + 0.5 * (Q @ Sup.T).max(1)
            elif mode == 'type':
                st = types[sidx]; base = Q @ l2(Sup.mean(0)); sims = Q @ Sup.T
                same = (types[qi][:, None] == st[None])
                tm = np.where(same, sims, np.nan); has = same.any(1)
                with np.errstate(all='ignore'): tmean = np.nanmean(tm, 1)
                S[:, j] = np.where(has, 0.5 * base + 0.5 * tmean, base)
        pred = S.argmax(1); hit = pred == qy
        accs.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
        if return_preds and not preds: preds = (qi, qy, pred, brands, S)
    out = round(float(np.mean(accs)) * 100, 2)
    return (out, preds) if return_preds else out

def score_lp(F, split, idx, k=5, knn=10, alpha=0.8, gamma=3, reps=5, iters=30):
    """Transductive label propagation (Zhou et al. 2004) over the kNN graph of supports + all queries."""
    import faiss
    accs = []
    for brands, P in episodes(split, idx, reps):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        si = np.array([i for b in brands for i in P[b][:k]]); sy = np.array([j for j, b in enumerate(brands) for _ in P[b][:k]])
        nodes = np.r_[si, qi]; X = F[nodes]; n = len(X)
        ind = faiss.IndexFlatIP(X.shape[1]); ind.add(X); D, I = ind.search(X, knn + 1)
        D, I = D[:, 1:], I[:, 1:]
        import scipy.sparse as sp
        W = sp.csr_matrix((np.clip(D, 0, None).ravel() ** gamma, (np.repeat(np.arange(n), knn), I.ravel())), shape=(n, n))
        W = W + W.T; d = np.asarray(W.sum(1)).ravel() + 1e-8; Dm = sp.diags(1 / np.sqrt(d)); Sn = Dm @ W @ Dm
        Y0 = np.zeros((n, len(brands)), np.float32); Y0[np.arange(len(si)), sy] = 1
        # also seed with prototype similarity (soft) so isolated queries still get a label
        protos = l2(np.stack([F[P[b][:k]].mean(0) for b in brands]))
        Ys = Y0.copy(); Z = Y0.copy()
        for _ in range(iters): Z = alpha * (Sn @ Z) + (1 - alpha) * Ys
        Zq = Z[len(si):]; Zq = Zq / (Zq.sum(1, keepdims=True) + 1e-8)
        Pq = np.exp((F[qi] @ protos.T) * 20); Pq /= Pq.sum(1, keepdims=True)
        pred = (0.5 * Zq + 0.5 * Pq).argmax(1); hit = pred == qy
        accs.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return round(float(np.mean(accs)) * 100, 2)

def score_csls(F, split, idx, k=5, kn=10, beta=1.0, reps=5, Fref=None):
    """CSLS hub correction: s(q,b) = 2cos - r_q - beta*r_b, r_b = mean top-kn sim of prototype to reference items."""
    accs = []
    for brands, P in episodes(split, idx, reps):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        protos = l2(np.stack([F[P[b][:k]].mean(0) for b in brands]))
        S = F[qi] @ protos.T
        R = (Fref if Fref is not None else F[qi]) @ protos.T
        rb = -np.sort(-R, 0)[:kn].mean(0)
        pred = (2 * S - beta * rb[None]).argmax(1); hit = pred == qy
        accs.append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return round(float(np.mean(accs)) * 100, 2)

def score_nway(F, split, idx, n_way=5, k=5, n_ep=2000, q_per=10, seed=0):
    """Standard N-way K-shot episodes: sample N brands, K supports + up to q_per queries each."""
    rng = np.random.default_rng(seed)
    pool = next(episodes(split, idx, 1))[1]
    bs = [b for b in pool if len(pool[b]) >= k + 1]; acc = []
    for _ in range(n_ep):
        ch = rng.choice(len(bs), n_way, replace=False); protos = []; Q = []; Y = []
        for j, c in enumerate(ch):
            ii = rng.permutation(pool[bs[c]]); protos.append(F[ii[:k]].mean(0))
            q = ii[k:k + q_per]; Q += list(q); Y += [j] * len(q)
        pred = (F[Q] @ l2(np.stack(protos)).T).argmax(1); acc.append((pred == np.array(Y)).mean())
    return round(float(np.mean(acc)) * 100, 2)
