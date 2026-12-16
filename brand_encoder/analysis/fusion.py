"""Score-fusion ablation (all weights picked on VAL by grid search, TEST scored once).
Scores (each standardized per query): ft = fine-tuned image prototype; fz = frozen SigLIP2 image prototype;
nm = frozen image vs brand-NAME text; tt = query TITLE text vs brand's support titles (brand words stripped)."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, os, re, json, itertools, collections, numpy as np, torch, open_clip
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
R = ROOT; FT = sys.argv[1] if len(sys.argv) > 1 else f'{R}/runs/siglip2_ft12/feats'
CACHE = f'{R}/analysis/text_cache.npz'
meta = {r['source'] + '_' + r['sku']: r for s in ('val', 'test') for r in load_rows(s)}
names = collections.defaultdict(collections.Counter)
for r in meta.values(): names[r['brand_norm']][r['brand']] += 1
disp = {b: c.most_common(1)[0][0] for b, c in names.items()}
def strip(title, brand):
    t = title
    for w in set(re.findall(r'[\w\'&\.]+', brand.lower())) | set(re.findall(r'[\w\'&\.]+', disp[brand].lower())):
        if len(w) > 1: t = re.sub(r'(?i)\b' + re.escape(w) + r'\b', ' ', t)
    return re.sub(r'\s+', ' ', t).strip() or 'garment'
if not os.path.exists(CACHE):
    model, _, _ = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP2-378', pretrained='webli', device='cuda'); model.eval()
    tok = open_clip.get_tokenizer('ViT-SO400M-14-SigLIP2-378'); pass
    TEMPL = ['a photo of a garment by {}.', 'clothing from {}.', 'a {} product photo.', 'a flat-lay photo of {} clothing.', '{} fashion.']
    keys = sorted(meta); titles = [strip(meta[k]['title'], meta[k]['brand_norm']) for k in keys]; te = []
    with torch.no_grad():
        for i in range(0, len(titles), 256): te.append(torch.nn.functional.normalize(model.encode_text(tok(titles[i:i+256]).cuda()), dim=-1).cpu().numpy())
        bn = sorted(disp); ne = []
        for b in bn:
            t = torch.nn.functional.normalize(model.encode_text(tok([x.format(disp[b]) for x in TEMPL]).cuda()), dim=-1).mean(0)
            ne.append(torch.nn.functional.normalize(t, dim=0).cpu().numpy())
    np.savez(CACHE, keys=np.array(keys), title=np.concatenate(te), bnames=np.array(bn), name=np.stack(ne))
C = np.load(CACHE); TI = dict(zip(C['keys'], C['title'])); NM = dict(zip(C['bnames'], C['name']))
def zs(S): return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
def scores(split, variant, k):
    Fe, ske = load(FT, split, variant); Ff, skf = load(f'{R}/feats/siglip2_so', split, variant)
    pos = {s: i for i, s in enumerate(skf)}; Ff = Ff[[pos[s] for s in ske]]; idx = {s: i for i, s in enumerate(ske)}
    Tt = np.stack([TI[s] for s in ske]); out = []
    for brands, P in episodes(split, idx, 5):
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        pr = lambda F: l2(np.stack([F[P[b][:k]].mean(0) for b in brands]))
        out.append((qy, {'ft': zs(Fe[qi] @ pr(Fe).T), 'fz': zs(Ff[qi] @ pr(Ff).T),
                         'nm': zs(Ff[qi] @ np.stack([NM[b] for b in brands]).T), 'tt': zs(Tt[qi] @ pr(Tt).T)}))
    return out
def acc(eps, w):
    a = []
    for qy, S in eps:
        hit = sum(w.get(n, 0) * S[n] for n in S).argmax(1) == qy; a.append(np.mean([hit[qy == j].mean() for j in range(qy.max() + 1)]))
    return np.mean(a) * 100
grid = [0, 0.25, 0.5, 0.75, 1.0]
configs = [('A  fine-tuned image (baseline)', ['ft']), ('B  + brand-name text', ['ft', 'nm']),
           ('C  + frozen image', ['ft', 'fz']), ('D  + brand-name text + frozen image', ['ft', 'nm', 'fz']),
           ('E  + product title (brand words stripped)', ['ft', 'tt']), ('F  all four', ['ft', 'nm', 'fz', 'tt'])]
V = {k: scores('val', 'no_logo', k) for k in (1, 5)}; T = {(v, k): scores('test', v, k) for v in ('no_logo', 'with_logo') for k in (1, 5)}
print(f'{"config":45s} {"weights (val-picked)":28s} val5  | test1  test5  test5_logo')
for name, parts in configs:
    best = None
    for ws in itertools.product(grid, repeat=len(parts) - 1):
        w = dict(zip(parts, (1.0,) + ws)); s = acc(V[5], w)
        if best is None or s > best[0]: best = (s, w)
    w = best[1]
    print(f'{name:45s} {json.dumps({k: v for k, v in w.items() if k != "ft"}):28s} {best[0]:5.1f} | {acc(T[("no_logo", 1)], w):5.1f}  {acc(T[("no_logo", 5)], w):5.1f}  {acc(T[("with_logo", 5)], w):5.1f}', flush=True)
