"""Extract frozen embeddings. Usage: python embed.py <model_key> [splits...]"""
import sys, time, json, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); from common import *
key = sys.argv[1]; splits = sys.argv[2:] or ['val', 'test']
m, tf, fn, info = build(key); m = m.cuda().eval().half()
os.makedirs(f'{ROOT}/feats/{key}', exist_ok=True)
for split in splits:
    for variant in os.environ.get('VARIANTS', 'no_logo,with_logo').split(','):
        out = f'{ROOT}/feats/{key}/{split}_{variant}.npy'
        if os.path.exists(out): continue
        it = items(split, variant)
        dl = torch.utils.data.DataLoader(DS([r['path'] for r in it], tf), batch_size=int(os.environ.get("BS", 64)), num_workers=12, pin_memory=True)
        fs = []; t = time.time()
        with torch.no_grad():
            for x in dl: fs.append(fn(m, x.cuda(non_blocking=True).half()).float().cpu())
        F = torch.nn.functional.normalize(torch.cat(fs), dim=-1).numpy().astype(np.float16)
        dt = time.time() - t
        np.save(out, F); json.dump({'skus': [r['source'] + '_' + r['sku'] for r in it]}, open(out.replace('.npy', '.json'), 'w'))
        info.setdefault('img_per_s', []).append(round(len(it) / dt, 1)); info['dim'] = F.shape[1]
        print(key, split, variant, F.shape, f'{len(it)/dt:.0f} img/s', flush=True)
info['gpu_mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(info, open(f'{ROOT}/feats/{key}/info.json', 'w'))
