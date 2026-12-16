"""Check the released matcher reproduces the evaluated features, then time it end to end."""
import os; ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import sys, time, json, numpy as np, torch
sys.path.insert(0, ROOT + '/scripts'); sys.path.insert(0, ROOT + '/hf')
from common import items
from fewshot2 import load
from PIL import Image
t0 = time.time()
from flatlay_matcher import BrandMatcher, strip_brand
m = BrandMatcher(); torch.cuda.synchronize()
load_s = time.time() - t0
R = ROOT
it = items('test', 'no_logo'); rng = np.random.default_rng(0); sel = [it[i] for i in rng.choice(len(it), 48, replace=False)]
ims = [Image.open(r['path']).convert('RGB') for r in sel]; keys = [r['source'] + '_' + r['sku'] for r in sel]
def cached(d):
    Fc, sk = load(d, 'test', 'no_logo'); pos = {s: i for i, s in enumerate(sk)}; return Fc[[pos[k] for k in keys]]
ft = m.embed_ft(ims); fz = m.embed_frozen(ims)
C = np.load(f'{R}/analysis/text_cache.npz'); TI = dict(zip(C['keys'], C['title']))
tt = m.embed_text([strip_brand(r['title'], r['brand_norm']) for r in sel])
cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
chk = {'ft (views)': cos(ft, cached(f'{R}/runs/siglip2_ft12/feats_views_w0.25')), 'frozen image': cos(fz, cached(f'{R}/feats/siglip2_so')),
       'title text': cos(tt, np.stack([TI[k] for k in keys]))}
for k, v in chk.items(): print(f'match vs evaluated features [{k}]: mean cos {v.mean():.4f}  min {v.min():.4f}')
# ---- latency: 128 candidate brands with 5 supports each (supports = repeated test images, timing only)
pool = [Image.open(r['path']).convert('RGB') for r in it[:640]]
torch.cuda.synchronize(); t = time.time()
for b in range(128): m.add_brand(f'brand {b}', pool[b * 5:(b + 1) * 5], titles=['wool jacket'] * 5)
torch.cuda.synchronize(); gallery_s = time.time() - t
q = pool[:64]; qt = ['wool jacket'] * 64
for _ in range(3): m.match(q[:1], titles=qt[:1])
def timeit(fn, n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    return np.median(ts)
torch.cuda.reset_peak_memory_stats()
res = {
 'load_models_s': load_s, 'build_128_brands_x5_s': gallery_s,
 'query_b1_full_ms': 1000 * timeit(lambda: m.match(q[:1], titles=qt[:1]), 30),
 'query_b1_photo_only_ms': 1000 * timeit(lambda: m.match(q[:1], use_names=False), 30),
 'query_b1_ft_single_view_ms': 1000 * timeit(lambda: m.enc.embed(q[:1]), 30),
 'query_b32_full_per_img_ms': 1000 * timeit(lambda: m.match(q[:32], titles=qt[:32]), 5) / 32,
 'query_b32_ft_single_view_per_img_ms': 1000 * timeit(lambda: m.enc.embed(q[:32]), 5) / 32,
 'peak_gpu_GB': torch.cuda.max_memory_allocated() / 1e9}
for k, v in res.items(): print(f'{k:40s} {v:8.2f}')
json.dump({k: round(v, 3) for k, v in res.items()} | {'gpu': torch.cuda.get_device_name()}, open(f'{R}/results/latency.json', 'w'), indent=1)
