"""Add the brand NAME as a prototype: SigLIP2 text embedding of prompts like 'a garment by {brand}'.
Score = fine-tuned image-prototype cosine + lam * zero-shot cosine(frozen image, brand text). lam picked on val."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, json, collections, numpy as np, torch, open_clip
sys.path.insert(0, ROOT + '/scripts')
from common import load_rows
from fewshot2 import load, episodes, l2
R = ROOT
FT = sys.argv[1] if len(sys.argv) > 1 else f'{R}/runs/siglip2_ft12/feats'
names = collections.defaultdict(collections.Counter)
for s in ('val', 'test'):
    for r in load_rows(s): names[r['brand_norm']][r['brand']] += 1
disp = {b: c.most_common(1)[0][0] for b, c in names.items()}
TEMPL = ['a photo of a garment by {}.', 'clothing from {}.', 'a {} product photo.', 'a flat-lay photo of {} clothing.', '{} fashion.']
model, _, _ = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP2-378', pretrained='webli', device='cpu')
tok = open_clip.get_tokenizer('ViT-SO400M-14-SigLIP2-378'); model.eval()
@torch.no_grad()
def text_emb(bs):
    out = []
    for b in bs:
        t = model.encode_text(tok([x.format(disp[b]) for x in TEMPL])); t = torch.nn.functional.normalize(t, dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(t, dim=0).numpy())
    return np.stack(out)
def run(split, variant, lams):
    Ff, skf = load(f'{R}/feats/siglip2_so', split, variant); Fe, ske = load(FT, split, variant)
    idx = {s: i for i, s in enumerate(ske)}; fmap = np.array([skf.index(s) for s in ske]); Ff = Ff[fmap]
    out = collections.defaultdict(list)
    for brands, P in episodes(split, idx, 5):
        Tx = text_emb(brands) if not out else Tx
        qi = np.array([i for b in brands for i in P[b][5:]]); qy = np.array([j for j, b in enumerate(brands) for _ in P[b][5:]])
        z = Ff[qi] @ Tx.T; z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)           # zero-shot, per-query standardized
        for k in (1, 5):
            S = Fe[qi] @ l2(np.stack([Fe[P[b][:k]].mean(0) for b in brands])).T
            S = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
            for lam in lams:
                hit = (S + lam * z).argmax(1) == qy
                out[(k, lam)].append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
        hit = z.argmax(1) == qy; out[('text only', 0)].append(np.mean([hit[qy == j].mean() for j in range(len(brands))]))
    return {k: np.mean(v) * 100 for k, v in out.items()}
lams = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
v = run('val', 'no_logo', lams)
print('VAL no_logo: text-only (no image examples) %.1f' % v[('text only', 0)])
for k in (1, 5): print(f'  {k}-shot  ' + '  '.join(f'lam {l}: {v[(k, l)]:.1f}' for l in lams))
best = max(lams, key=lambda l: v[(5, l)]); print('chosen lam (val, 5-shot):', best)
for variant in ('no_logo', 'with_logo'):
    t = run('test', variant, [0, best])
    print(f'TEST {variant}: text-only {t[("text only", 0)]:.1f} | 1-shot {t[(1, 0)]:.1f} -> {t[(1, best)]:.1f} | 5-shot {t[(5, 0)]:.1f} -> {t[(5, best)]:.1f}')
