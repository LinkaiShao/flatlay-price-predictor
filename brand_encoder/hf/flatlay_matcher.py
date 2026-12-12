"""Few-shot brand matcher for flat-lay garments (best pipeline, test 5-shot 128-way: 48.2 no-logo / 57.1 with logo).

    from flatlay_matcher import BrandMatcher
    m = BrandMatcher()                                    # fine-tuned encoder + frozen SigLIP2 (image and text towers)
    m.add_brand("Jil Sander", support_images, titles=support_titles)   # 1-5 PIL images per brand; titles optional
    ...
    m.match(query_images, titles=query_titles)            # -> list of [(brand, score), ...] best first

Scores (each z-scored over the candidate brands, per query) and weights (picked on val):
  ft  fine-tuned image: tight crop + 0.25 * mean(3 close-ups), cosine to the brand prototype     weight 1
  nm  frozen SigLIP2 image vs the brand NAME text (5 prompt templates)                          weight 0.5
  tt  query title vs the brand's support titles, brand words stripped (SigLIP2 text tower)      weight 0.25
  fz  frozen SigLIP2 image prototype (photo-only mode, use_names=False)                         weight 0.25
use_names=False gives the photo-only pipeline (44.1 no-logo); use it when brands are anonymous.

Brand matching, photo + brand name (the name is encoded together with the brand's photos; plain dot product):
    q = m.embed_query(images)                    # (N, 1664) = [ft ; 2 * frozen image]
    p = m.embed_brand(images, name="Jil Sander") # (1664,)   = [ft proto ; 2 * l2(0.25 * frozen proto + 0.75 * name text)]
    scores = q @ np.stack(brand_vectors).T       # test 5-shot 48.4 no-logo / 58.1 with logo (1-shot 33.0)
    embed_brand(images) without a name           # photo-only: [ft proto ; 0.5 * frozen proto] -> 44.0 / 50.5
Vectors are stored, indexed and compared like any embedding (e.g. in a vector DB with inner-product search).
"""
import os, re, importlib.util
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

REPO = "radagon213/flatlay-brand-encoder"
TEMPL = ['a photo of a garment by {}.', 'clothing from {}.', 'a {} product photo.', 'a flat-lay photo of {} clothing.', '{} fashion.']
W_NAMES = dict(ft=1.0, nm=0.5, tt=0.25)
W_PHOTO = dict(ft=1.0, fz=0.25)
CLOSE_W = 0.25
SV_A, SV_B, SV_A_PHOTO = 2.0, 0.75, 1.0   # single-vector weights, picked on val

def tight_crop(im, thr=18, margin=0.03):
    """Crop to the garment: pixels that differ from the median border colour."""
    a = np.asarray(im).astype(np.int16); bg = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), 0)
    ys, xs = np.where(np.abs(a - bg).max(2) > thr)
    if len(ys) < 100: return im
    h, w = a.shape[:2]; my, mx = int(h * margin), int(w * margin)
    return im.crop((max(0, xs.min() - mx), max(0, ys.min() - my), min(w, xs.max() + mx), min(h, ys.max() + my)))

def views(im):
    """Tight crop + close-ups: top 40% (collar/waistband), centre 50%, bottom 40% (hem)."""
    im = tight_crop(im); w, h = im.size
    return [im, im.crop((0, 0, w, int(h * .4))), im.crop((int(w * .25), int(h * .25), int(w * .75), int(h * .75))),
            im.crop((0, int(h * .6), w, h))]

def strip_brand(title, brand):
    t = title or ''
    for word in set(re.findall(r"[\w'&\.]+", brand.lower())):
        if len(word) > 1: t = re.sub(r'(?i)\b' + re.escape(word) + r'\b', ' ', t)
    return re.sub(r'\s+', ' ', t).strip() or 'garment'

def _zs(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-8)
def _l2(x): return x / np.linalg.norm(x, axis=-1, keepdims=True)

class BrandMatcher:
    def __init__(self, encoder="siglip2-so400m-ft12", device=None, use_frozen=True):
        import open_clip
        if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flatlay_encoder.py")):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flatlay_encoder.py")
        else:
            from huggingface_hub import hf_hub_download; path = hf_hub_download(REPO, "flatlay_encoder.py")
        spec = importlib.util.spec_from_file_location("flatlay_encoder", path); fe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fe)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enc = fe.load(encoder, self.device)
        self.frozen = None
        if use_frozen:
            clip, _, pp = open_clip.create_model_and_transforms('ViT-SO400M-14-SigLIP2-378', pretrained='webli', device=self.device)
            if self.device == "cuda": clip = clip.half()
            self.frozen, self.tok = clip.eval(), open_clip.get_tokenizer('ViT-SO400M-14-SigLIP2-378')
            import torchvision.transforms as T
            self.ftf = T.Compose([fe._PadSquare(), pp])
        self.brands, self.P = [], {k: [] for k in ('ft', 'fz', 'nm', 'tt')}

    # ---------- embeddings ----------
    def embed_ft(self, images, batch_size=16):
        out = []
        for i in range(0, len(images), batch_size):
            vs = [v for im in images[i:i + batch_size] for v in views(im.convert('RGB'))]
            z = self.enc.embed(vs, batch_size=64).numpy().reshape(-1, 4, self.enc.head[-1].out_features)
            out.append(_l2(z[:, 0] + CLOSE_W * z[:, 1:].mean(1)))
        return np.concatenate(out)

    @torch.no_grad()
    def embed_frozen(self, images, batch_size=64):
        out = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self.ftf(im.convert('RGB')) for im in images[i:i + batch_size]]).to(self.device)
            x = x.half() if self.device == "cuda" else x
            out.append(F.normalize(self.frozen.encode_image(x).float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def embed_text(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            out.append(F.normalize(self.frozen.encode_text(self.tok(texts[i:i + 256]).to(self.device)).float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    # ---------- brands ----------
    def add_brand(self, name, images, titles=None):
        self.brands.append(name)
        self.P['ft'].append(_l2(self.embed_ft(images).mean(0)))
        if self.frozen is not None:
            self.P['fz'].append(_l2(self.embed_frozen(images).mean(0)))
            self.P['nm'].append(_l2(self.embed_text([t.format(name) for t in TEMPL]).mean(0)))
            self.P['tt'].append(_l2(self.embed_text([strip_brand(t, name) for t in titles]).mean(0)) if titles else None)

    def match(self, images, titles=None, use_names=True, topk=5, return_scores=False):
        S = {'ft': _zs(self.embed_ft(images) @ np.stack(self.P['ft']).T)}
        if self.frozen is not None:
            fq = self.embed_frozen(images)
            if use_names: S['nm'] = _zs(fq @ np.stack(self.P['nm']).T)
            else: S['fz'] = _zs(fq @ np.stack(self.P['fz']).T)
            if use_names and titles and all(t is not None for t in self.P['tt']):
                tq = self.embed_text([strip_brand(t, ' '.join(self.brands)) for t in titles])
                S['tt'] = _zs(tq @ np.stack(self.P['tt']).T)
        w = W_NAMES if use_names else W_PHOTO
        tot = sum(w[k] * S[k] for k in S if k in w)
        if return_scores: return tot
        order = np.argsort(-tot, 1)[:, :topk]
        return [[(self.brands[j], float(tot[i, j])) for j in row] for i, row in enumerate(order)]

    # ---------- single-vector encoder API ----------
    def embed_query(self, images):
        """One vector per garment photo: [fine-tuned (512) ; SV_A * frozen SigLIP2 image (1152)]."""
        return np.concatenate([self.embed_ft(images), SV_A * self.embed_frozen(images)], 1).astype(np.float32)

    def embed_brand(self, images, name=None):
        """One vector per brand from its 1-5 support photos and (optionally) its name. Score = embed_query(x) @ this."""
        ft = _l2(self.embed_ft(images).mean(0)); fz = _l2(self.embed_frozen(images).mean(0))
        if name:
            nm = _l2(self.embed_text([t.format(name) for t in TEMPL]).mean(0))
            return np.concatenate([ft, SV_A * _l2((1 - SV_B) * fz + SV_B * nm)]).astype(np.float32)
        return np.concatenate([ft, (SV_A_PHOTO ** 2 / SV_A) * fz]).astype(np.float32)

    # ---------- item encoder (for price models and other downstream predictors) ----------
    def embed_item(self, images, brands=None, descriptions=None):
        """One vector per item from its photo + brand name (optional) + description (optional), for price models.
        Blocks, each L2-normalised; a missing name or description is a zero block:
          [fine-tuned photo (512) | frozen SigLIP2 photo (1152) | brand-name text (1152) | description text (1152)] -> 3968-d
        Use it as input features to a regressor (e.g. ridge / boosted trees on log price); it is not a matching vector."""
        n = len(images); brands = list(brands) if brands is not None else [None] * n
        descriptions = list(descriptions) if descriptions is not None else [None] * n
        ft, fz = self.enc.embed(images).numpy(), self.embed_frozen(images)   # single full view, as evaluated
        d = fz.shape[1]; nm = np.zeros((n, d), np.float32); ds = np.zeros((n, d), np.float32)
        for i, b in enumerate(brands):
            if b: nm[i] = _l2(self.embed_text([t.format(b) for t in TEMPL]).mean(0))
        idx = [i for i, t in enumerate(descriptions) if t]
        if idx: ds[idx] = self.embed_text([strip_brand(descriptions[i], brands[i] or '') for i in idx])
        return np.concatenate([ft, fz, nm, ds], 1).astype(np.float32)
