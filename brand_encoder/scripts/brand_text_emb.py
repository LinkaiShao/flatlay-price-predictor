"""SigLIP2 text embeddings of brand names (5 prompt templates averaged) for a split -> data/brand_text_<split>.npz"""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, csv, collections, numpy as np, torch, open_clip
S = ROOT + '/data'; split = sys.argv[1]
names = collections.defaultdict(collections.Counter)
for r in csv.DictReader(open(f'{S}/splits/{split}.csv')): names[r['brand_norm']][r['brand']] += 1
bn = sorted(names); disp = [names[b].most_common(1)[0][0] for b in bn]
TEMPL = ['a photo of a garment by {}.', 'clothing from {}.', 'a {} product photo.', 'a flat-lay photo of {} clothing.', '{} fashion.']
m, _, _ = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP2-378', pretrained='webli', device='cuda'); m.eval()
tok = open_clip.get_tokenizer('ViT-SO400M-14-SigLIP2-378'); pass; out = []
with torch.no_grad():
    for i in range(0, len(bn), 50):
        t = m.encode_text(tok([x.format(d) for d in disp[i:i+50] for x in TEMPL]).cuda()); t = torch.nn.functional.normalize(t, dim=-1).view(-1, len(TEMPL), t.shape[-1]).mean(1)
        out.append(torch.nn.functional.normalize(t, dim=-1).cpu().numpy())
np.savez(f'{S}/brand_text_{split}.npz', brands=np.array(bn), emb=np.concatenate(out)); print(split, len(bn))
