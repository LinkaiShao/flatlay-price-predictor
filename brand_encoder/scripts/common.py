import os, csv, collections
import numpy as np, torch
from PIL import Image
ROOT = os.environ.get('FLATLAY_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
os.environ.setdefault('HF_HOME', f'{ROOT}/hf_cache')
CACHE = f'{ROOT}/data/cache576'
SPLITS = f'{ROOT}/data/splits'

def cache_path(rel): return os.path.join(CACHE, os.path.splitext(rel)[0] + '.jpg')

def load_rows(split):
    return list(csv.DictReader(open(f'{SPLITS}/{split}.csv')))

def items(split, variant):
    """rows having this variant, with 'path' set to the cached image"""
    out = []
    for r in load_rows(split):
        if r[variant]:
            r = dict(r); r['path'] = cache_path(r[variant]); out.append(r)
    return out

class PadSquare:
    def __init__(self, fill=(255, 255, 255)): self.fill = fill
    def __call__(self, im):
        w, h = im.size; s = max(w, h)
        c = Image.new('RGB', (s, s), self.fill); c.paste(im, ((s - w) // 2, (s - h) // 2)); return c

# ---------------- model zoo ----------------
# kind, name, input (H, W), notes
ZOO = {
  'dinov2_b':   ('timm', 'vit_base_patch14_reg4_dinov2.lvd142m', (448, 336)),
  'dinov2_l':   ('timm', 'vit_large_patch14_reg4_dinov2.lvd142m', (448, 336)),
  'dinov3_l':   ('timm', 'vit_large_patch16_dinov3.lvd1689m', (512, 384)),
  'dinov3_b':   ('timm', 'vit_base_patch16_dinov3.lvd1689m', (512, 384)),
  'clip_l':     ('oclip', ('ViT-L-14', 'openai'), (224, 224)),
  'siglip2_so': ('oclip', ('ViT-SO400M-14-SigLIP2-378', 'webli'), (378, 378)),
  'fsiglip':    ('oclip', ('hf-hub:Marqo/marqo-fashionSigLIP', None), (224, 224)),
  'fclip':      ('oclip', ('hf-hub:Marqo/marqo-fashionCLIP', None), (224, 224)),
  'siglip2_so512': ('oclip', ('ViT-SO400M-16-SigLIP2-512', 'webli'), (512, 512)),
  'siglip2_g384': ('oclip', ('ViT-gopt-16-SigLIP2-384', 'webli'), (384, 384)),
  'pe_g448':    ('oclip', ('PE-Core-bigG-14-448', 'meta'), (448, 448)),
  'pe_l336':    ('oclip', ('PE-Core-L-14-336', 'meta'), (336, 336)),
  'dfn_h378':   ('oclip', ('ViT-H-14-378-quickgelu', 'dfn5b'), (378, 378)),
  'mc2_g378':   ('oclip', ('ViT-bigG-14-worldwide-378', 'metaclip2_worldwide'), (378, 378)),
}

def build(key, res=None):
    """returns (model, transform, embed_fn(model, x)->feat, info)"""
    import torchvision.transforms as T
    kind, name, size = ZOO[key]
    if res: size = res
    if kind == 'timm':
        import timm
        m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
        cfg = m.pretrained_cfg
        tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                        T.Normalize(cfg['mean'], cfg['std'])])
        fn = lambda mm, x: mm(x)
    else:
        import open_clip
        arch, pre = name
        if pre is None: m, _, pp = open_clip.create_model_and_transforms(arch)
        else: m, _, pp = open_clip.create_model_and_transforms(arch, pretrained=pre)
        tf = T.Compose([PadSquare(), pp])
        fn = lambda mm, x: mm.encode_image(x)
    nparam = sum(p.numel() for p in (m.visual.parameters() if kind == 'oclip' else m.parameters()))
    return m, tf, fn, dict(kind=kind, name=str(name), size=size, params_M=round(nparam / 1e6, 1))

class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf): self.p, self.tf = paths, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert('RGB'))
