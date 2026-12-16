"""SigLIP2 text embeddings of every item's description (title, brand words stripped) -> analysis/title_all.npz"""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import csv, re, collections, numpy as np, torch, open_clip
R = ROOT
rows = [r for s in ('train', 'val', 'test') for r in csv.DictReader(open(f'{R}/data/splits/{s}.csv'))]
names = collections.defaultdict(set)
for r in rows: names[r['brand_norm']].add(r['brand'])
def strip(t, b):
    for w in {w for n in names[b] | {b} for w in re.findall(r"[\w'&\.]+", n.lower())}:
        if len(w) > 1: t = re.sub(r'(?i)\b' + re.escape(w) + r'\b', ' ', t)
    return re.sub(r'\s+', ' ', t).strip() or 'garment'
m, _, _ = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP2-378', pretrained='webli', device='cuda'); m = m.half().eval()
tok = open_clip.get_tokenizer('ViT-SO400M-14-SigLIP2-378'); txt = [strip(r['title'], r['brand_norm']) for r in rows]; out = []
with torch.no_grad():
    for i in range(0, len(txt), 512): out.append(torch.nn.functional.normalize(m.encode_text(tok(txt[i:i+512]).cuda()).float(), dim=-1).cpu().numpy())
np.savez(f'{R}/analysis/title_all.npz', keys=np.array([r['source'] + '_' + r['sku'] for r in rows]), emb=np.concatenate(out).astype(np.float16), text=np.array(txt))
print('done', len(txt), txt[:3])
