"""Export a training checkpoint to a compact HF folder: visual tower (fp16) + projection head, as safetensors."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(__file__)); from common import ZOO, build
from safetensors.torch import save_file
run, key, out = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(run, map_location='cpu', weights_only=False)
m, tf, fn, info = build(key)
if ck['bb'] is not None: m.load_state_dict(ck['bb'])
vis = {('visual.' + k): v.half().contiguous() for k, v in m.visual.state_dict().items()}
head = {('head.' + k): v.float().contiguous() for k, v in ck['head'].items()}
os.makedirs(out, exist_ok=True)
save_file({**vis, **head}, f'{out}/model.safetensors')
arch, pre = ZOO[key][1]
cfg = {'base_model_open_clip': arch, 'base_pretrained': pre, 'input_size': list(ZOO[key][2]), 'preprocess': 'pad-to-square (white) + open_clip eval transform',
       'head': 'Linear(d_in,1024)-GELU-Linear(1024,%d)' % ck['args']['dim'], 'embed_dim': ck['args']['dim'], 'train_args': ck['args'], 'best_epoch': ck['ep']}
json.dump(cfg, open(f'{out}/config.json', 'w'), indent=1)
print(out, round(os.path.getsize(f'{out}/model.safetensors') / 1e9, 2), 'GB')
