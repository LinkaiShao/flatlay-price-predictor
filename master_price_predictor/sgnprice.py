"""sgnprice: price a garment from one front flat-lay photo, optionally with its brand name.

The deployable form of the SGN-017 stack (s1: frozen CLIP-H / C-RADIOv3-H / SigLIP 2 Giant features -> expert
heads, brand recognisers, brand-context, listed-line and E2 heads -> a boosted combiner per input setting, with
conformal 80% ranges). This one file is both the inference package and the apply-side code that `deploy.py`
uses to make the out-of-fold rows its combiners are trained on, so training and inference run the same code.

    from sgnprice import Predictor
    p = Predictor("linsha1/flatlay-price-predictor")          # or a local folder
    p.predict(["coat.jpg"], ["jacket"], brands=["Prada"])    # brands optional, per item

Garment types: jacket, shirt, pants, shorts, dress. Photos: one garment, front view, laid flat on a plain
background (the photo is cropped to the garment and re-framed here, as in training).
"""
from __future__ import annotations

import io
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageCms

__version__ = "1.1.0"

TYPES = ("jacket", "shirt", "pants", "shorts", "dress")
Z_LO, Z_HI, K_BINS = 3.5, 10.0, 100                    # ln USD support of the price heads: $33 .. $22,026
BIN_W = (Z_HI - Z_LO) / K_BINS
EDGES = torch.linspace(Z_LO, Z_HI, K_BINS + 1)
CANVAS, FILL, FG_DIFF = (900, 1200), 0.84, 10          # harmonize.py
RES576 = (576, 768)
CROP_SIDE, SIDE_FRAC, NORM_W = 448, 0.4, 1000          # crops.py
JPEG_Q = WEBP_Q = 90
S0 = 0.45                                              # typical within-brand sd of ln price (experts3.S0)
QS = (0.1, 0.25, 0.5, 0.75, 0.9)

# feature files of the `sg` set, in the stack's column order (experts3.FSETS["sg"])
SG_FILES = ["dfn_clip_h_harm_576_all", "radio_h_harm_576_all", "dfn_clip_h_crop_top_448_all",
            "dfn_clip_h_crop_mid_448_all", "siglip2_g_harm_576_all", "siglip2_g_crop_top_448_all",
            "siglip2_g_crop_mid_448_all"]
READER_FILES = ["siglip2_g_harm_576_all", "siglip2_g_crop_top_448_all", "siglip2_g_crop_mid_448_all"]
READER_DIM = 1536                                      # SigLIP 2 vectors: [normalised embedding (1536) | mean patch]
FRONT_FILES = ["dfn_clip_h_harm_576_all", "radio_h_harm_576_all", "siglip2_g_harm_576_all"]   # e2 heads
VIEW_OF = {"dfn_clip_h_harm_576_all": ("dfn_clip_h", "harm"), "radio_h_harm_576_all": ("radio_h", "harm"),
           "dfn_clip_h_crop_top_448_all": ("dfn_clip_h", "crop_top"), "dfn_clip_h_crop_mid_448_all": ("dfn_clip_h", "crop_mid"),
           "siglip2_g_harm_576_all": ("siglip2_g", "harm"), "siglip2_g_crop_top_448_all": ("siglip2_g", "crop_top"),
           "siglip2_g_crop_mid_448_all": ("siglip2_g", "crop_mid")}
BACKBONES = {   # the snapshots the training features were extracted with
    "dfn_clip_h": dict(repo="apple/DFN5B-CLIP-ViT-H-14-378", revision="01b771ed0d1395ca5ffdd279897d665ebe00dfd2"),
    "siglip2_g": dict(repo="timm/ViT-gopt-16-SigLIP2-384", revision="ad3410bee2c3373be5ed01e7c4e7fcd2bf95a183"),
    "radio_h": dict(repo="nvidia/C-RADIOv3-H", revision="d7fd0e2b0a1761f1af150582e06c41e9a99b0bf8"),
}


def clipz(z):
    return np.clip(z, Z_LO, Z_HI)


def norm(s) -> str:
    """brand-name normalisation of the training manifest (prep_manifest.norm)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s.replace("&", " ").replace("+", " "))
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------------------------------- photo preparation
_SRGB = ImageCms.createProfile("sRGB")


def load_rgb(src) -> Image.Image:
    """path, bytes or PIL image -> RGB in sRGB (ICC profile applied), as harmonize.load_rgb."""
    if isinstance(src, Image.Image):
        im = src
    elif isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    else:
        im = Image.open(src)
    icc = im.info.get("icc_profile")
    if icc:
        try:
            p = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im.convert("RGB"), p, _SRGB, outputMode="RGB")
        except Exception:
            pass
    return im.convert("RGB")


def garment_box(a: np.ndarray):
    """HxWx3 uint8 -> (background rgb, (x0, y0, x1, y1) exclusive): pixels unlike the 2-px border's median colour."""
    h, w, _ = a.shape
    border = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3), a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    fg = (np.abs(a.astype(np.int16) - bg.astype(np.int16)).max(2) > FG_DIFF)
    rows = np.flatnonzero(fg.sum(1) > max(2, 0.002 * w))
    cols = np.flatnonzero(fg.sum(0) > max(2, 0.002 * h))
    if len(rows) == 0 or len(cols) == 0:
        return tuple(int(round(v)) for v in bg), (0, 0, w, h)
    return tuple(int(round(v)) for v in bg), (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def _place(im, box, size, fill, resample):
    cw, ch = CANVAS
    canvas = Image.new(im.mode, (cw, ch), fill)
    g = im.crop(box).resize(size, resample)
    canvas.paste(g, ((cw - size[0]) // 2, (ch - size[1]) // 2))
    return canvas


def codec(im: Image.Image) -> Image.Image:
    """JPEG q90 4:2:0 then WebP q90: one shared compression history for every photo."""
    b = io.BytesIO()
    im.save(b, "JPEG", quality=JPEG_Q, subsampling=2)
    b2 = io.BytesIO()
    Image.open(io.BytesIO(b.getvalue())).convert("RGB").save(b2, "WEBP", quality=WEBP_Q)
    return Image.open(io.BytesIO(b2.getvalue())).convert("RGB")


def _cut(im, scale, box, bg):
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = box
    canvas = Image.new("RGB", (x1 - x0, y1 - y0), bg)
    region = im.crop((max(x0, 0), max(y0, 0), min(x1, im.width), min(y1, im.height)))
    canvas.paste(region, (max(x0, 0) - x0, max(y0, 0) - y0))
    return codec(canvas.resize((CROP_SIDE, CROP_SIDE), Image.Resampling.LANCZOS))


def prepare(src, ref: dict | None = None) -> dict:
    """one photo -> the three views the features are taken from (harmonize.py + crops.py, in memory):
    harm = garment cropped and centred at 84% fill on a 900x1200 canvas of its border colour, codec, 576x768;
    crop_top / crop_mid = 448 px squares of side 0.4 x garment width at the top edge and the centre.
    ref: the prepare() result of the original photo, for an edited copy of it (e.g. logos grayed out): its background
    and garment box are reused, as harmonize.py does for no_logo files, so the edit never moves the crop."""
    im = load_rgb(src)
    a = np.asarray(im)
    h, w = a.shape[:2]
    if ref is not None:
        assert ref["size"] == (w, h), "the edited copy must have the original photo's size"
        bg, box = ref["bg"], ref["box"]
    else:
        bg, box = garment_box(a)
    bw, bh = box[2] - box[0], box[3] - box[1]
    cw, ch = CANVAS
    s = FILL * min(cw / bw, ch / bh)
    size = (max(1, round(bw * s)), max(1, round(bh * s)))
    harm = codec(_place(im, box, size, bg, Image.Resampling.LANCZOS)).resize(RES576, Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = box[0] / w, box[1] / h, box[2] / w, box[3] / h          # as stored in harmonize.parquet
    gx0, gx1, gy0, gy1 = x0 * w, x1 * w, y0 * h, y1 * h
    sc = min(1.0, NORM_W / max(gx1 - gx0, 1))
    gx0, gx1, gy0, gy1 = gx0 * sc, gx1 * sc, gy0 * sc, gy1 * sc
    side = SIDE_FRAC * (gx1 - gx0)
    cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    bx = {"crop_top": (cx - side / 2, gy0, cx + side / 2, gy0 + side),
          "crop_mid": (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)}
    out = dict(harm=harm, bg=bg, box=box, size=(w, h))
    for k, b in bx.items():
        out[k] = _cut(im, sc, tuple(int(round(v)) for v in b), bg)
    return out


# ------------------------------------------------------------------------------------------- frozen backbones
class Backbones:
    """The three frozen backbones, loaded one at a time at the pinned revisions (features.py)."""

    BATCH = {"dfn_clip_h": 64, "siglip2_g": 32, "radio_h": 16}

    def __init__(self, device=None, cache_dir=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir

    def _load(self, name):
        from huggingface_hub import hf_hub_download, snapshot_download
        spec = BACKBONES[name]
        if name == "radio_h":
            from transformers import AutoModel
            m = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"], trust_remote_code=True,
                                          cache_dir=self.cache_dir).to(self.device).eval()

            def fwd(x):
                summary, spatial = m(x)
                return torch.cat([summary.float(), spatial.float().mean(1)], -1)
            return fwd, dict(mean=None, std=None, square=False, size=None, patch=16), m
        import open_clip
        if name == "dfn_clip_h":
            path = hf_hub_download(spec["repo"], "open_clip_pytorch_model.bin", revision=spec["revision"], cache_dir=self.cache_dir)
            m, _, _ = open_clip.create_model_and_transforms("ViT-H-14-378-quickgelu", pretrained=path)
        else:
            # only the config and the safetensors weights: the repo also holds a 7.5 GB .bin copy of the same weights
            d = snapshot_download(spec["repo"], revision=spec["revision"], cache_dir=self.cache_dir,
                                  allow_patterns=["*.json", "open_clip_model.safetensors"])
            m, _, _ = open_clip.create_model_and_transforms(f"local-dir:{d}")
        v = m.visual.to(self.device).eval()
        del m
        cfg = v.preprocess_cfg
        size = cfg["size"] if isinstance(cfg["size"], (tuple, list)) else (cfg["size"], cfg["size"])

        def fwd(x):
            if name == "dfn_clip_h" or not hasattr(v, "trunk"):
                v.output_tokens = True
                emb, tok = v(x)
            else:
                tok = v.trunk.forward_features(x)
                emb = v.head(v.trunk.forward_head(tok))
                tok = tok[:, getattr(v.trunk, "num_prefix_tokens", 0):]
            return torch.cat([F.normalize(emb.float(), dim=-1), tok.float().mean(1)], -1)
        return fwd, dict(mean=tuple(cfg["mean"]), std=tuple(cfg["std"]), square=True, size=tuple(size), patch=16), v

    @staticmethod
    def _pixels(im, bg, spec):
        if spec["square"] and im.width != im.height:
            side = max(im.size)
            sq = Image.new("RGB", (side, side), tuple(int(v) for v in bg))
            sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
            im = sq
        size = spec["size"] or (im.width // spec["patch"] * spec["patch"], im.height // spec["patch"] * spec["patch"])
        if im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.array(im, np.uint8)).permute(2, 0, 1)

    @torch.no_grad()
    def features(self, prepared, files=None) -> dict:
        """prepared: list of prepare() dicts -> {feature file stem: (N, dim) float16}, as the training cache."""
        files = files or SG_FILES
        out = {}
        for name in dict.fromkeys(VIEW_OF[f][0] for f in files):
            fwd, spec, model = self._load(name)
            mean = std = None
            if spec["mean"] is not None:
                mean = torch.tensor(spec["mean"], device=self.device).view(1, 3, 1, 1)
                std = torch.tensor(spec["std"], device=self.device).view(1, 3, 1, 1)
            for f in files:
                if VIEW_OF[f][0] != name:
                    continue
                view = VIEW_OF[f][1]
                rows = []
                for i in range(0, len(prepared), self.BATCH[name]):
                    x = torch.stack([self._pixels(p[view], p["bg"], spec) for p in prepared[i:i + self.BATCH[name]]])
                    x = x.to(self.device).float() / 255
                    if mean is not None:
                        x = (x - mean) / std
                    # bfloat16 autocast on CPU too: the training features were computed under bf16 autocast on GPU,
                    # and SigLIP 2 giant in plain fp32 drifts from them (cosine 0.95-0.98 instead of 0.999)
                    with torch.autocast("cuda" if str(self.device).startswith("cuda") else "cpu", dtype=torch.bfloat16):
                        rows.append(fwd(x).float().cpu())
                out[f] = torch.cat(rows).numpy().astype(np.float16)
            del fwd, model
            if self.device != "cpu":
                torch.cuda.empty_cache()
        return out


# ------------------------------------------------------------------------------------------- priors
def _mi(*cols):
    return pd.MultiIndex.from_arrays([np.asarray(c) for c in cols])


class Prior:
    """Shrunk hierarchical ln-price prior (experts.Prior): base = class median; then brand and brand x class
    effects, each the shrunk mean sum(residual) / (n + k) of the residual left by the level above."""

    def __init__(self, ref: pd.DataFrame | None = None, k: float = 3, market: bool = False):
        if ref is None:
            return
        ref = ref.copy()
        self.market, self.k = market, k
        self.cls_med = ref.groupby("cls").l.median()
        ref["r"] = ref.l - ref.cls.map(self.cls_med)
        if market:
            self.src = ref.groupby(["cls", "source"]).r.median()
            ref["r"] -= self.src.reindex(_mi(ref.cls, ref.source)).values
        g = ref.groupby("brand_family").r
        self.b, self.bn = g.sum() / (g.size() + k), g.size()
        self.bsd = g.std().fillna(0)
        ref["r"] -= ref.brand_family.map(self.b)
        g = ref.groupby(["brand_family", "cls"]).r
        self.bt, self.btn = g.sum() / (g.size() + k), g.size()
        if market:
            ref["r"] -= self.bt.reindex(_mi(ref.brand_family, ref.cls)).values
            g = ref.groupby(["brand_family", "cls", "source"]).r
            self.bts, self.btsn = g.sum() / (g.size() + k), g.size()

    def features(self, q: pd.DataFrame) -> pd.DataFrame:
        cls = q.type.values
        f = pd.DataFrame(index=q.index)
        f["base"] = self.cls_med.reindex(cls).values
        if self.market:
            f["base"] += self.src.reindex(_mi(cls, q.source)).fillna(0).values
        f["b"] = self.b.reindex(q.brand_family).fillna(0).values
        f["bt"] = self.bt.reindex(_mi(q.brand_family, cls)).fillna(0).values
        f["bts"] = (self.bts.reindex(_mi(q.brand_family, cls, q.source)).fillna(0).values if self.market else 0.0)
        f["est"] = f.base + f.b + f.bt + f.bts
        f["ln_bn"] = np.log1p(self.bn.reindex(q.brand_family).fillna(0).values)
        f["ln_btn"] = np.log1p(self.btn.reindex(_mi(q.brand_family, cls)).fillna(0).values)
        f["b_sd"] = self.bsd.reindex(q.brand_family).fillna(0).values
        return f

    def predict(self, q):
        return self.features(q).est.values

    def state(self) -> dict:
        assert not self.market
        return dict(k=self.k, cls_med=self.cls_med, b=self.b, bn=self.bn, bsd=self.bsd, bt=self.bt, btn=self.btn)

    @classmethod
    def from_state(cls, d):
        p = cls()
        p.market, p.k = False, d["k"]
        for a in ("cls_med", "b", "bn", "bsd", "bt", "btn"):
            setattr(p, a, d[a])
        return p


def level(P, brand, typ):
    return P.predict(pd.DataFrame(dict(brand_family=np.asarray(brand), type=np.asarray(typ), source="sg2023")))


def brand_matrix(P, brands):
    """(brands x types) point prior."""
    E = np.zeros((len(brands), len(TYPES)), np.float32)
    for j, ty in enumerate(TYPES):
        E[:, j] = P.predict(pd.DataFrame(dict(brand_family=brands, type=ty, source="sg2023")))
    return E


def shrunk_sd(sd, n, k=10):
    return np.sqrt((n * sd ** 2 + k * S0 ** 2) / (n + k))


# ------------------------------------------------------------------------------------------- heads
def quantile(p: torch.Tensor, q: float) -> torch.Tensor:
    """(B, K) bin probabilities -> (B,) ln-price quantile, linear within the bin (hlgauss.quantile)."""
    e = EDGES.to(p.device, torch.float32)
    cdf = p.float().cumsum(-1)
    k = (cdf < q).sum(-1).clamp(max=K_BINS - 1)
    c_prev = torch.where(k > 0, cdf.gather(1, (k - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(k, dtype=torch.float32))
    pk = p.float().gather(1, k[:, None])[:, 0]
    return e[k] + BIN_W * ((q - c_prev) / (pk + 1e-8)).clamp(0, 1)


def quantiles(p, qs=(0.25, 0.5, 0.75)):
    return {q: quantile(p, q).cpu().numpy() for q in qs}


@torch.no_grad()
def heads_forward(H: dict, X: np.ndarray, device) -> dict:
    """seed-averaged bin probabilities of a batched set of HL-Gauss MLP heads (fastheads.multi_head's forward).
    H: names, n_seeds, g, be (M, 1, d), W1 (M, d, h), b1 (M, 1, h), W2 (M, h, K), b2 (M, 1, K)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    p = {k: H[k].to(device).float() for k in ("g", "be", "W1", "b1", "W2", "b2")}
    M, _, d = p["g"].shape
    S_ = int(H["n_seeds"])
    Xq = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    chunk = max(64, int(2 ** 31 // (4 * M * d)))
    outs = []
    for i in range(0, len(Xq), chunk):
        x = Xq[i:i + chunk].expand(M, -1, -1)
        x = F.layer_norm(x, (d,)) * p["g"] + p["be"]
        y = F.gelu(torch.baddbmm(p["b1"], x, p["W1"]))
        outs.append(torch.baddbmm(p["b2"], y, p["W2"]).float().softmax(-1))
    P = torch.cat(outs, 1)
    return {nm: P[a * S_:(a + 1) * S_].mean(0) for a, nm in enumerate(H["names"])}


def classifier(sd: dict, device):
    """experts.fit_cls_la's network: LayerNorm -> Linear -> GELU -> Dropout -> Linear."""
    d, h = sd["1.weight"].shape[1], sd["1.weight"].shape[0]
    n = sd["4.weight"].shape[0]
    net = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(h, n))
    net.load_state_dict({k: v.float() for k, v in sd.items()})
    return net.to(device).eval()


def _zs(a):
    return (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-6)


# ------------------------------------------------------------------------------------------- the columns
def standardise(feats: dict, files, mu: dict, sd: dict) -> np.ndarray:
    return np.hstack([(feats[f].astype(np.float32) - mu[f]) / sd[f] for f in files])


def reader_views(feats: dict) -> list:
    out = []
    for f in READER_FILES:
        e = feats[f][:, :READER_DIM].astype(np.float32)
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return out


def name_cols(st, items):
    """nm / tb / tbs / ft / fts brand priors and the CLIP-H text prior tx (the `sgc` columns)."""
    f = pd.DataFrame(index=items.index)
    for pre in ("nm", "tb", "tbs", "ft", "fts"):
        f = f.join(st.priors[pre].features(items)[["base", "b", "bt", "est", "ln_bn", "ln_btn", "b_sd"]].add_prefix(pre + "_"))
    f["tx_b"] = items.brand_family.map(st.tx_clip).fillna(0).values
    f["tx_est"] = f.nm_base.values + f.tx_b.values
    f["fts_est"] = f.fts_est.values + np.where(f.fts_ln_bn.values == 0, f.tx_b.values, 0.0)
    return f


def core_cols(st, X, nf, device):
    Pr = heads_forward(st.heads["core"], X, device)
    out = pd.DataFrame(index=nf.index)
    for k, v in quantiles(Pr["im"], QS).items():
        out[f"im_q{int(k * 100)}"] = v
    for h in ("rs", "lt", "lp"):
        q = quantiles(Pr[h])
        out[f"{h}_q50"], out[f"{h}_iqr"] = q[0.5] - st.shift["core"], q[0.75] - q[0.25]
    out["lp_x_sd"] = out.lp_q50.values * shrunk_sd(nf.ft_b_sd.values, np.expm1(nf.ft_ln_bn.values)) / S0
    out["lp_x_sds"] = out.lp_q50.values * shrunk_sd(nf.fts_b_sd.values, np.expm1(nf.fts_ln_bn.values)) / S0
    return out


@torch.no_grad()
def recog_cols(st, X, V, items, device):
    """bv / bb brand recognisers and zo / zos open-vocabulary name reading (experts3.recognise, no novelty signals)."""
    brands, allb = st.brands, st.allb
    fit_in_all = torch.from_numpy(st.fit_in_all).to(device)
    Em = torch.from_numpy(st.Em).to(device)
    lncnt = torch.from_numpy(st.lncnt).float().to(device)
    tix = torch.from_numpy(pd.Series(items.type.values).map({t: i for i, t in enumerate(TYPES)}).values).to(device)[:, None]
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    Tt = torch.from_numpy(st.T_all).to(device)
    sim = torch.stack([torch.from_numpy(v).to(device) @ Tt.T for v in V]).max(0).values
    out, top1 = {}, {}
    for pre in ("bv", "bb"):
        net = classifier(st.cls[pre], device)
        lp = torch.cat([net(Xt[i:i + 4096]).float().log_softmax(-1) for i in range(0, len(Xt), 4096)])
        del net
        p = lp.exp() if pre == "bv" else (_zs(lp) + 0.5 * _zs(sim[:, fit_in_all])).softmax(-1)
        top = p.topk(5, 1)
        top1[pre] = top.indices[:, 0]
        out[f"{pre}_p1"], out[f"{pre}_top5"] = top.values[:, 0], top.values.sum(1)
        out[f"{pre}_ent"] = -(p * p.clamp_min(1e-12).log()).sum(1)
        out[f"{pre}_exp_est"] = (p @ Em).gather(1, tix)[:, 0]
        out[f"{pre}_top1_est"] = Em[top1[pre]].gather(1, tix)[:, 0]
        out[f"{pre}_top1_lnn"] = lncnt[top1[pre]]
    out["bb_agree"] = (top1["bb"] == top1["bv"]).float()
    t5 = sim.topk(5, 1)
    seen_all = torch.zeros(len(allb), dtype=torch.bool, device=device)
    seen_all[fit_in_all] = True
    common = dict(s1=t5.values[:, 0], gap=t5.values[:, 0] - t5.values[:, 1], seen=seen_all[t5.indices[:, 0]].float(),
                  agree=(fit_in_all[top1["bv"]] == t5.indices[:, 0]).float())
    df = pd.DataFrame({k: v.cpu().numpy() for k, v in out.items()}, index=items.index)
    w = (100 * (t5.values - t5.values[:, :1])).softmax(-1).cpu().numpy()
    cand = np.asarray(allb)[t5.indices.cpu().numpy()]
    in_fit = np.isin(cand, brands)
    for pre, lev in (("zo", lambda b, t: level(st.priors["tb"], b, t)),
                     ("zos", lambda b, t, j=None: level(st.priors["fts"], b, t))):
        L = np.stack([lev(cand[:, j], items.type.values) for j in range(5)], 1)
        if pre == "zos":
            L = L + np.where(in_fit, 0.0, st.tx_sig.reindex(cand.ravel()).fillna(0).values.reshape(cand.shape))
        for k, v in common.items():
            df[f"{pre}_{k}"] = v.cpu().numpy()
        df[f"{pre}_est"], df[f"{pre}_exp"] = L[:, 0], (w * L).sum(1)
    df["zo_lnn"] = np.log1p(st.priors["tb"].bn.reindex(cand[:, 0]).fillna(0).values)
    df["guess_family"] = np.asarray(brands)[top1["bv"].cpu().numpy()]          # bookkeeping, not a model input
    return df


def bc_cols(st, X, nf, items, device):
    """brand-context heads: features + the brand's centroid (all training items), log(1 + n), has-items, levels."""
    B = st.bc
    idx = items.brand_family.map(B["brand_index"]).fillna(-1).astype(int).values
    has = idx >= 0
    k = B["centroids"].shape[1]
    Cp = np.zeros((len(items), k))
    npp = np.zeros(len(items))
    Cp[has], npp[has] = B["centroids"][idx[has]], B["counts"][idx[has]]
    Cp = Cp * (npp > 0)[:, None]
    L_p = np.column_stack([nf.nm_est.values, nf.tb_est.values, nf.ft_est.values])
    side = np.column_stack([np.log1p(npp), (npp > 0).astype(float), (L_p - B["mu_l"]) / B["sd_l"]])
    cp = np.hstack([Cp, side])
    Xc = np.hstack([X, ((cp - B["m_"]) / B["s_"]).astype(np.float32)])
    Pr = heads_forward(st.heads["bc"], Xc, device)
    out = pd.DataFrame(index=items.index)
    for h in ("im", "rs", "lt", "lp"):
        q = quantiles(Pr[h])
        out[f"bc_{h}_q50"] = q[0.5] - (st.shift["bc"] if h != "im" else 0.0)
        out[f"bc_{h}_iqr"] = q[0.75] - q[0.25]
    out["bc_lp_x_sd"] = out.bc_lp_q50.values * shrunk_sd(nf.ft_b_sd.values, np.expm1(nf.ft_ln_bn.values)) / S0
    return out


def ln_cols(st, items, k=5.0):
    """listed line: shrunk median of the line x type, then family x type, then type (design2.line_prior)."""
    L = st.ln
    pl = (items.brand_norm.astype(str) + "|" + items.type).values
    pf = (items.brand_family.astype(str) + "|" + items.type).values
    mt_p = pd.Series(items.type.values).map(L["Mt"]).values
    nf_p = pd.Series(pf).map(L["Nf"]).fillna(0).values
    mf_p = pd.Series(pf).map(L["Mf"]).values
    up_p = np.where(nf_p > 0, (nf_p * np.nan_to_num(mf_p) + k * mt_p) / (nf_p + k), mt_p)
    nl_p = pd.Series(pl).map(L["Nl"]).fillna(0).values
    ml_p = pd.Series(pl).map(L["Ml"]).values
    m_pred = np.where(nl_p > 0, (nl_p * np.nan_to_num(ml_p) + k * up_p) / (nl_p + k), up_p)
    o = pd.DataFrame(index=items.index)
    o["ln_est"] = m_pred
    o["ln_lnn"] = np.log1p(pd.Series(pl).map(L["line_counts"]).fillna(0).values)
    o["ln_main"] = (items.brand_norm.values == items.brand_family.map(L["main"]).values).astype(float)
    return o


def e2_cols(st, feats, nf, device):
    E = st.e2
    Xb = np.hstack([(feats[f].astype(np.float32) - E["mu"][f]) / E["sd"][f] for f in FRONT_FILES])
    Xb = np.hstack([Xb, np.ones((len(Xb), 32), np.float32)])
    Pr = heads_forward(st.heads["e2"], Xb, device)
    o = pd.DataFrame(index=nf.index)
    for h in ("im", "rs", "lt", "lp"):
        q = quantiles(Pr[h])
        o[f"e2_{h}_q50"] = q[0.5] - (st.shift["e2"] if h != "im" else 0.0)
        o[f"e2_{h}_iqr"] = q[0.75] - q[0.25]
    o["e2_lp_x_sd"] = o.e2_lp_q50.values * shrunk_sd(nf.ft_b_sd.values, np.expm1(nf.ft_ln_bn.values)) / S0
    return o


def columns(st, feats: dict, items: pd.DataFrame, device=None) -> pd.DataFrame:
    """every stack column for items (type, brand_family, brand_norm; brand columns may be NaN) from their features."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    items = items.reset_index(drop=True)
    X = standardise(feats, SG_FILES, st.mu, st.sd)
    nf = name_cols(st, items)
    parts = [nf, core_cols(st, X, nf, device), recog_cols(st, X, reader_views(feats), items, device),
             bc_cols(st, X, nf, items, device), ln_cols(st, items), e2_cols(st, feats, nf, device)]
    T = pd.concat(parts, axis=1)
    T["ln_dev"] = T.ln_est - T.nm_est
    if device != "cpu":
        torch.cuda.empty_cache()
    return T


# ------------------------------------------------------------------------------------------- other shops' prices (Wai Han)
# A brand the user names that is not one of the 1,977 families is priced with Wai Han's external price catalogs
# (huggingface.co/waihan/garment-pricing-artifacts @ 2846663; github.com/waihankan/garment-pricing-engine @ e7b0b26):
#   xk_*: 5.21's external level of the brand x type (E1 = five other retailers, E2 = extra Farfetch rows, E1+E2), keyed
#         by his canonical brand key: type median here + his brand x type residual, shrunk (k 4) toward the brand's;
#   wq_*: his calibrated catalog quantiles p10..p90 of the brand x type (garment_upgrade.catalog.Catalog.grouped_quant).
WQ_LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
NAMED = "photo + named brand, other shops' prices"


def ext_key(name, keys) -> str:
    """a brand name -> Wai Han's canonical brand key ('' if not in his catalogs); his keys are lowercase ASCII
    alphanumerics (extmodels._norm, with '&' read as 'and' or dropped)."""
    if name is None or not str(name).strip():
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    for k in (re.sub(r"[^a-z0-9]+", "", s.replace("&", " and ")), re.sub(r"[^a-z0-9]+", "", s)):
        if k in keys:
            return k
    return ""


def ext_cols(st, keys, types, tmed) -> pd.DataFrame:
    """xk_* and wq_* for brand keys x types; tmed: the type's median ln price here (nm_base)."""
    E = st.ext
    keys, types = np.asarray(keys, object), np.asarray(types, object)
    o = {}
    for s in ("e1", "e2", "all"):
        t = E[f"xk_{s}"]                                    # rows: (key, type) -> res, nft, sd; brand level: key -> res_b, nf
        ix = pd.MultiIndex.from_arrays([keys, types])
        res = t["res_bt"].reindex(ix).values
        res = np.where(np.isfinite(res), res, t["res_b"].reindex(keys).values)
        o[f"xk_{s}_lv"] = res + tmed
        o[f"xk_{s}_nf"] = t["nf"].reindex(keys).fillna(0).values
        o[f"xk_{s}_nft"] = t["nft"].reindex(ix).fillna(0).values
        o[f"xk_{s}_sd"] = t["sd"].reindex(ix).values
    o["xk_est"] = np.where(np.isfinite(o["xk_all_lv"]), o["xk_all_lv"], tmed)
    for s in ("all", "e1"):
        c = E[f"wq_{s}"]
        idx = np.array([c["index"].get(k, 0) for k in keys])
        col = np.array([TYPES_WQ.index(t) for t in types])
        q = c["knots"][idx, col]
        med = q[:, 50:51]
        q = med + c["scale"][idx, col][:, None] * (q - med)
        qq = np.stack([np.interp(WQ_LEVELS, c["levels"], row) for row in q])
        for j, lv in enumerate(("p10", "p25", "p50", "p75", "p90")):
            o[f"wq_{s}_{lv}"] = qq[:, j]
        o[f"wq_{s}_in"] = (idx > 0).astype(float)
        o[f"wq_{s}_iqr"] = qq[:, 3] - qq[:, 1]
    return pd.DataFrame(o)


TYPES_WQ = ("dress", "jacket", "pants", "shirt", "shorts")   # his catalog's category order (garment_upgrade.common)


# ------------------------------------------------------------------------------------------- state
class State:
    """Everything fitted on the training items. Saved as arrays (safetensors), tables (parquet / json) and the
    scikit-learn combiners (joblib)."""

    HEADS = ("core", "bc", "e2")

    def save(self, root, head_dtype=torch.float16):
        from safetensors.torch import save_file
        os.makedirs(root, exist_ok=True)
        for h in self.HEADS:
            H = self.heads[h]
            save_file({k: (H[k].to(head_dtype) if k == "W1" else H[k].float()).contiguous() for k in ("g", "be", "W1", "b1", "W2", "b2")},
                      os.path.join(root, f"heads_{h}.safetensors"),
                      metadata=dict(names=json.dumps(H["names"]), n_seeds=str(H["n_seeds"])))
        for c in ("bv", "bb"):
            save_file({k: (v.to(head_dtype) if k == "1.weight" else v.float()).contiguous() for k, v in self.cls[c].items()},
                      os.path.join(root, f"cls_{c}.safetensors"))
        arrays = {"T_all": self.T_all, "Em": self.Em, "lncnt": self.lncnt.astype(np.float64), "fit_in_all": self.fit_in_all,
                  "bc_centroids": self.bc["centroids"], "bc_counts": self.bc["counts"], "bc_mu_l": self.bc["mu_l"],
                  "bc_sd_l": self.bc["sd_l"], "bc_m_": self.bc["m_"], "bc_s_": self.bc["s_"]}
        for f in SG_FILES:
            arrays[f"mu__{f}"], arrays[f"sd__{f}"] = self.mu[f], self.sd[f]
        for f in FRONT_FILES:
            arrays[f"e2mu__{f}"], arrays[f"e2sd__{f}"] = self.e2["mu"][f], self.e2["sd"][f]
        np.savez(os.path.join(root, "arrays.npz"), **{k: np.asarray(v) for k, v in arrays.items()})
        import joblib
        tables = dict(priors={k: p.state() for k, p in self.priors.items()}, tx_clip=self.tx_clip, tx_sig=self.tx_sig,
                      ln=self.ln, shift=self.shift, brands=list(self.brands), allb=list(self.allb),
                      bc_brands=list(self.bc["brands"]), brand_map=self.brand_map)
        joblib.dump(tables, os.path.join(root, "tables.joblib"), compress=3)

    @classmethod
    def load(cls, root):
        import joblib
        from safetensors import safe_open
        st = cls()
        st.heads = {}
        for h in cls.HEADS:
            with safe_open(os.path.join(root, f"heads_{h}.safetensors"), "pt") as f:
                md = f.metadata()
                st.heads[h] = {k: f.get_tensor(k).float() for k in f.keys()}
                st.heads[h]["names"], st.heads[h]["n_seeds"] = json.loads(md["names"]), int(md["n_seeds"])
        st.cls = {}
        for c in ("bv", "bb"):
            with safe_open(os.path.join(root, f"cls_{c}.safetensors"), "pt") as f:
                st.cls[c] = {k: f.get_tensor(k).float() for k in f.keys()}
        a = np.load(os.path.join(root, "arrays.npz"))
        st.T_all, st.Em, st.lncnt, st.fit_in_all = a["T_all"], a["Em"], a["lncnt"], a["fit_in_all"]
        st.mu = {f: a[f"mu__{f}"] for f in SG_FILES}
        st.sd = {f: a[f"sd__{f}"] for f in SG_FILES}
        t = joblib.load(os.path.join(root, "tables.joblib"))
        st.priors = {k: Prior.from_state(v) for k, v in t["priors"].items()}
        st.tx_clip, st.tx_sig, st.ln, st.shift = t["tx_clip"], t["tx_sig"], t["ln"], t["shift"]
        st.brands, st.allb, st.brand_map = np.array(t["brands"]), np.array(t["allb"]), t["brand_map"]
        st.bc = dict(brands=t["bc_brands"], brand_index={b: i for i, b in enumerate(t["bc_brands"])},
                     centroids=a["bc_centroids"], counts=a["bc_counts"], mu_l=a["bc_mu_l"], sd_l=a["bc_sd_l"],
                     m_=a["bc_m_"], s_=a["bc_s_"])
        st.e2 = dict(mu={f: a[f"e2mu__{f}"] for f in FRONT_FILES}, sd={f: a[f"e2sd__{f}"] for f in FRONT_FILES})
        c = os.path.join(root, "combine.joblib")             # combiners and ranges, fitted after the state (deploy.py combine)
        st.combine = joblib.load(c) if os.path.exists(c) else None
        e = os.path.join(root, "ext.joblib")                 # Wai Han's external price catalogs (named_brand.py extstate)
        st.ext = joblib.load(e) if os.path.exists(e) else None
        i = os.path.join(root, "info.json")
        st.info = json.load(open(i)) if os.path.exists(i) else {}
        return st


# ------------------------------------------------------------------------------------------- combiners
REGIMES = ("photo", "photo + brand", NAMED)


def combine_predict(st, T: pd.DataFrame, regime: str):
    """-> (ln price, ln low, ln high) of the 80% range, from the regime's combiner and conformal quantile models."""
    c = st.combine[regime]
    Xc = T[c["cols"]].values
    base = sum(T[b].values for b in c["base"].split("+"))
    z = base + c["point"].predict(Xc)
    lo, hi = base + c["q10"].predict(Xc), base + c["q90"].predict(Xc)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    w = np.maximum(hi - lo, 1e-3)
    return z, lo - c["tau"] * w, hi + c["tau"] * w


class Predictor:
    def __init__(self, path_or_repo="linsha1/flatlay-price-predictor", device=None, revision=None, cache_dir=None):
        if os.path.isdir(path_or_repo):
            root = path_or_repo
        else:
            from huggingface_hub import snapshot_download
            root = snapshot_download(path_or_repo, revision=revision, cache_dir=cache_dir)
        self.root = root
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.st = State.load(os.path.join(root, "state") if os.path.isdir(os.path.join(root, "state")) else root)
        self.backbones = Backbones(self.device, cache_dir)

    def resolve_brand(self, brand):
        """brand text -> (family, listed line) if it is one of the 1,977 families the model was trained on."""
        if brand is None or (isinstance(brand, float) and np.isnan(brand)) or not str(brand).strip():
            return None, None
        b = norm(brand)
        m = self.st.brand_map
        if b in m["line_to_family"]:
            return m["line_to_family"][b], b
        if b in m["families"]:
            return b, b
        return None, None

    def predict(self, images, garment_types, brands=None):
        n = len(images)
        brands = list(brands) if brands is not None else [None] * n
        if isinstance(garment_types, str):
            garment_types = [garment_types] * n
        assert len(garment_types) == n and len(brands) == n
        for t in garment_types:
            if t not in TYPES:
                raise ValueError(f"garment type must be one of {TYPES}, got {t!r}")
        prepared = [prepare(im) for im in images]
        feats = self.backbones.features(prepared)
        res = [self.resolve_brand(b) for b in brands]
        items = pd.DataFrame(dict(type=list(garment_types), brand_family=[r[0] for r in res],
                                  brand_norm=[r[1] for r in res], source="sg2023"))
        items["brand_family"] = items.brand_family.astype(object)
        T = columns(self.st, feats, items, self.device)
        regs = self.regimes(T, brands, items)
        out = []
        Z = {}
        for reg in REGIMES:
            m = regs == reg
            if m.any():
                Z[reg] = (m, combine_predict(self.st, T[m].reset_index(drop=True), reg))
        rows = {}
        for reg, (m, (z, L, H)) in Z.items():
            for j, i in enumerate(np.flatnonzero(m)):
                rows[i] = (reg, z[j], L[j], H[j])
        for i in range(n):
            reg, z, L, H = rows[i]
            out.append(dict(price_usd=round(float(np.exp(clipz(z))), 2),
                            range_80_usd=[round(float(np.exp(L)), 2), round(float(np.exp(H)), 2)],
                            regime=reg, garment_type=garment_types[i], brand_input=brands[i],
                            brand_family=res[i][0], listed_line=res[i][1],
                            other_shops_brand_key=T.ext_key[i] or None,
                            photo_brand_guess=T.guess_family[i], photo_brand_guess_p=round(float(T.bv_p1[i]), 3),
                            notes=self.notes(brands[i], reg)))
        return out

    def regimes(self, T, brands, items):
        """photo + brand: a brand among the 1,977 families; photo + named brand, other shops' prices: any other brand
        name found in Wai Han's external catalogs (adds the xk_ / wq_ columns to T and its ext_key); photo: the rest.
        Without the external data (ext.joblib), a brand outside the families falls back to the photo regime."""
        known = items.brand_family.notna().values
        T["ext_key"] = ""
        if self.st.ext is not None and NAMED in (self.st.combine or {}):
            keys = set(self.st.ext["keys"])
            T["ext_key"] = [ext_key(b, keys) if not k else "" for b, k in zip(brands, known)]
            X = ext_cols(self.st, T.ext_key.values, items.type.values, T.nm_base.values)
            import warnings
            with warnings.catch_warnings():          # T is extended in place (callers keep using it); pandas warns
                warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                T[list(X.columns)] = X.to_numpy()
        return np.where(known, "photo + brand", np.where(T.ext_key.values != "", NAMED, "photo"))

    @staticmethod
    def notes(brand, reg):
        if brand is None or (isinstance(brand, float) and np.isnan(brand)) or not str(brand).strip() or reg == "photo + brand":
            return []
        if reg == NAMED:
            return ["brand not among the 1,977 brand families the model was trained on; priced from the photo and other "
                    "shops' prices for the brand (Wai Han's external catalogs)"]
        return ["brand not among the 1,977 brand families the model was trained on, nor in the external catalogs; priced "
                "from the photo alone"]
