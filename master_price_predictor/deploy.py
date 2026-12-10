"""Fits the published predictor. Every part is refitted on all 71,515 items and saved; the apply side is
`sgnprice.py`, which is also the inference package, so the out-of-fold rows the combiners learn from come from the
same code that prices a new photo.

    python deploy.py part0 .. part4   GPU: fit on the other four A folds (product-grouped), columns for fold k
    python deploy.py parity           CPU: part0 (fit rows = A0_with's) vs the A0_with s1 table; A0's combiners on part0
    python deploy.py full             GPU: fit on every item -> state/ (+ in-memory columns of 256 items for e2e)
    python deploy.py combine          CPU: per regime, point / q10 / q90 combiners on the oof rows + conformal tau;
                                           5-fold cross-fitted accuracy and nested range coverage -> state/combine.joblib
    python deploy.py e2e              GPU: the Predictor from the raw source photos of 256 items vs cached features
    python deploy.py export           the Hugging Face folder (hf/)

Regimes (base and grid chosen on the development fold):
  photo           base e2_im_q50, grid 2; no column built from the brand (lp_x_sd / lp_x_sds / e2_lp_x_sd are
                  scaled by the true brand's price spread, so they are excluded here)
  photo + brand   base bc_im_q50, grid 2; brand-built columns allowed (the brand is given)
  photo + named brand, other shops' prices: a brand outside the 1,977 families; fitted by named_brand.py
SMOKE=1: 6,000 items, 2 epochs, one seed -> $SGN017_OUT/deploy_smoke

Runs inside the research pipeline: it imports config, experts, experts3, extras and search (data loading, the
Farfetch price table, priors, folds), which are not part of this repository; see README.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

if sys.argv[1:2] == ["upload"]:  # features.py sets HF_HUB_OFFLINE=1 by default on import; uploading needs the network
    os.environ["HF_HUB_OFFLINE"] = "0"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

import config as C
import experts as X
import experts3 as E
import extras as XT
import hlgauss as HL
import search as S
import sgnprice as SP

SMOKE = E.SMOKE
OUT = Path(os.environ.get("SGN017_OUT", "/mnt/nvme0/sgn017_price")) / ("deploy_smoke" if SMOKE else "deploy")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "parts").mkdir(exist_ok=True)
HEAD60 = dict(hidden=2048, drop=0.1, epochs=2 if SMOKE else 60)      # sgc rs / lt / lp heads and sgb bc heads
HEAD120 = dict(hidden=2048, drop=0.1, epochs=2 if SMOKE else 120)    # 5.17 e2 heads
SEEDS = (0,) if SMOKE else (0, 1, 2)
PCA_K = 32 if SMOKE else 256
FOLDS = (0, 1, 2, 3, 4)
COLS4 = ["brand_family", "cls", "source", "l"]

COLS_PB = ['im_q10', 'im_q25', 'im_q50', 'im_q75', 'im_q90', 'rs_q50', 'rs_iqr', 'lt_q50', 'lt_iqr', 'lp_q50', 'lp_iqr',
           'nm_base', 'nm_b', 'nm_bt', 'nm_est', 'nm_ln_bn', 'nm_ln_btn', 'nm_b_sd', 'tb_base', 'tb_b', 'tb_bt', 'tb_est',
           'tb_ln_bn', 'tb_ln_btn', 'tb_b_sd', 'ft_base', 'ft_b', 'ft_bt', 'ft_est', 'ft_ln_bn', 'ft_ln_btn', 'ft_b_sd', 'tx_b',
           'tx_est', 'lp_x_sd', 'lp_x_sds', 'bv_p1', 'bv_top5', 'bv_ent', 'bv_exp_est', 'bv_top1_est', 'bv_top1_lnn', 'bb_p1',
           'bb_top5', 'bb_ent', 'bb_exp_est', 'bb_top1_est', 'bb_top1_lnn', 'bb_agree', 'zo_s1', 'zo_gap', 'zo_seen', 'zo_agree',
           'zo_est', 'zo_exp', 'zo_lnn', 'bc_im_q50', 'bc_im_iqr', 'bc_rs_q50', 'bc_rs_iqr', 'bc_lt_q50', 'bc_lt_iqr',
           'bc_lp_q50', 'bc_lp_iqr', 'bc_lp_x_sd', 'ln_est', 'ln_lnn', 'ln_main', 'e2_im_q50', 'e2_im_iqr', 'e2_rs_q50',
           'e2_rs_iqr', 'e2_lt_q50', 'e2_lt_iqr', 'e2_lp_q50', 'e2_lp_iqr', 'e2_lp_x_sd', 'ln_dev']
COLS_PHOTO_517 = ['im_q10', 'im_q25', 'im_q50', 'im_q75', 'im_q90', 'rs_q50', 'rs_iqr', 'lt_q50', 'lt_iqr', 'lp_q50', 'lp_iqr',
                  'lp_x_sd', 'lp_x_sds', 'bv_p1', 'bv_top5', 'bv_ent', 'bv_exp_est', 'bv_top1_est', 'bv_top1_lnn', 'bb_p1',
                  'bb_top5', 'bb_ent', 'bb_exp_est', 'bb_top1_est', 'bb_top1_lnn', 'bb_agree', 'zos_s1', 'zos_gap', 'zos_seen',
                  'zos_agree', 'zos_est', 'zos_exp', 'e2_im_q50', 'e2_im_iqr', 'e2_rs_q50', 'e2_rs_iqr', 'e2_lt_q50',
                  'e2_lt_iqr', 'e2_lp_q50', 'e2_lp_iqr', 'e2_lp_x_sd']
BRAND_SPREAD = ("lp_x_sd", "lp_x_sds", "e2_lp_x_sd")
COLS_PHOTO = [c for c in COLS_PHOTO_517 if c not in BRAND_SPREAD]
REG = {"photo": dict(cols=COLS_PHOTO, base="e2_im_q50", grid=2),
       "photo + brand": dict(cols=COLS_PB, base="bc_im_q50", grid=2)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------- data
def rows():
    tr, _ = S.fold_sets("A", FOLDS, -1)            # every item, in the manifest order the cells use
    sj = json.load(open(C.SPLITS))
    fa, fb = dict(zip(sj["keys"], sj["A"])), dict(zip(sj["keys"], sj["B"]))
    tr = tr.assign(fa=tr.key.map(fa).values, fb=tr.key.map(fb).values)
    assert (tr.fa == tr.fold).all() and len(tr) == (71515 if not SMOKE else len(tr))
    if SMOKE:
        tr = tr.sample(6000, random_state=0).reset_index(drop=True)
    return tr


def feats_of(keys, files):
    store = S.Store()
    out = {}
    for f in files:
        kk, Xr = store.file(f, "with")
        pos = {k: i for i, k in enumerate(kk)}
        out[f] = Xr[[pos[k] for k in keys]]
    return out


def texts():
    out = {}
    for name in ("siglip2_g", "dfn_clip_h"):
        t = np.load(C.DATA / "feats" / f"{name}_text.npz", allow_pickle=True)
        out[name] = {b: (e / np.linalg.norm(e)).astype(np.float32) for b, e in zip(t["brand_family"], t["brand_emb"])}
    return out


def extras_data():
    Mx = pd.read_parquet(XT.MAN).merge(pd.read_parquet(XT.HARMX)[["xkey", "ok"]], on="xkey")
    Mx = Mx[Mx.ok].reset_index(drop=True)
    if SMOKE:
        Mx = Mx.sample(4000, random_state=0).reset_index(drop=True)
    Xx = {}
    for name in XT.FRONT_FILES:
        f = np.load(XT.FEATS / f"extras_{name}_harm_576.npz", allow_pickle=True)
        pos = {k: i for i, k in enumerate(f["keys"])}
        Xx[name] = f["with_"][[pos[k] for k in Mx.xkey]]
    return Mx, Xx


def _unit(a):
    a = a.astype(np.float32)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


# ------------------------------------------------------------------------------------------- fitting
def train_heads(Xf, targets, head, seeds):
    """fastheads.multi_head's training loop, unchanged, returning the parameters instead of predictions."""
    torch.backends.cuda.matmul.allow_tf32 = True
    names = list(targets)
    S_, M = len(seeds), len(targets) * len(seeds)
    d, h, K, dev = Xf.shape[1], head["hidden"], C.K_BINS, "cuda"
    torch.manual_seed(1000 + 7 * seeds[0] + len(seeds))
    Xt = torch.from_numpy(np.ascontiguousarray(Xf)).to(dev)
    Z = torch.stack([torch.from_numpy(np.asarray(targets[n], np.float32)) for n in names for _ in seeds]).to(dev)
    assert Z.shape == (M, len(Xt)) and float(Z.min()) >= C.Z_LO - 1e-4 and float(Z.max()) <= C.Z_HI + 1e-4

    def lin(i, o):
        b = 1 / i ** 0.5
        return (torch.empty(M, i, o, device=dev).uniform_(-b, b).requires_grad_(),
                torch.empty(M, 1, o, device=dev).uniform_(-b, b).requires_grad_())
    W1, b1 = lin(d, h)
    W2, b2 = lin(h, K)
    g = torch.ones(M, 1, d, device=dev, requires_grad=True)
    be = torch.zeros(M, 1, d, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([g, be, W1, b1, W2, b2], lr=1e-3, weight_decay=0.05)
    n, bs = len(Xt), 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=head["epochs"] * (n // bs), pct_start=0.05)

    def fwd(x):
        x = F.layer_norm(x, (d,)) * g + be
        y = F.gelu(torch.baddbmm(b1, x, W1))
        if head["drop"] > 0:
            y = F.dropout(y, head["drop"])
        return torch.baddbmm(b2, y, W2).float()

    ar = torch.arange(M, device=dev)[:, None]
    for ep in range(head["epochs"]):
        perm = torch.rand(M, n, device=dev).argsort(1)
        for i in range(n // bs):
            j = perm[:, i * bs:(i + 1) * bs]
            lg = fwd(Xt[j])
            q = HL.targets(Z[ar, j].reshape(-1))
            loss = -(q * lg.reshape(-1, K).float().log_softmax(-1)).sum(-1).view(M, bs).mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 20 == 0:
            log(f"    epoch {ep + 1}/{head['epochs']} loss/model {loss.item() / M:.4f}")
    out = dict(names=names, n_seeds=S_, **{k: v.detach().cpu() for k, v in dict(g=g, be=be, W1=W1, b1=b1, W2=W2, b2=b2).items()})
    del Xt, Z, W1, W2, opt
    torch.cuda.empty_cache()
    return out


def standardise_fit(feats, files):
    """experts3.matrices with k = 0 (fastheads.pca_blocks): per file, mean / sd (torch, unbiased) on the fit rows."""
    mu, sd, blocks = {}, {}, []
    for f in files:
        a = torch.from_numpy(feats[f].astype(np.float32)).cuda()
        m, s = a.mean(0), a.std(0) + 1e-6
        blocks.append(((a - m) / s).cpu().numpy())
        mu[f], sd[f] = m.cpu().numpy(), s.cpu().numpy()
        del a
    torch.cuda.empty_cache()
    return np.hstack(blocks), mu, sd


def ridge_tx(nm, E_text):
    """experts3.name_feats' text prior: ridge from the name's text embedding to the brand's level among the items."""
    brands = [b for b in nm.b.index if b in E_text]
    r = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(np.stack([E_text[b] for b in brands]), nm.b[brands].values,
                                                    sample_weight=(nm.bn[brands] / (nm.bn[brands] + 3)).values)
    allb = sorted(E_text)
    return pd.Series(r.predict(np.stack([E_text[b] for b in allb])), index=allb)


def fit_state(fit, guard, feats_fit, tab, TX, Mx, Xx):
    """every fitted part of the stack, from the fit rows only. guard: the rows to be scored (the E2 leak guard)."""
    t0 = time.time()
    st = SP.State()
    tabs = tab[tab.brand_family.isin(set(fit.brand_family))]
    st.priors = dict(nm=SP.Prior(X.ref_rows(fit), k=1), tb=SP.Prior(tab[COLS4], k=1), tbs=SP.Prior(tabs[COLS4], k=1),
                     ft=SP.Prior(X.ref_rows(fit, tab), k=1), fts=SP.Prior(X.ref_rows(fit, tabs), k=1))
    st.tx_sig, st.tx_clip = ridge_tx(st.priors["nm"], TX["siglip2_g"]), ridge_tx(st.priors["nm"], TX["dfn_clip_h"])
    zf = fit.z_clip.values
    shift = float(np.median(zf))
    st.shift = dict(core=shift, bc=shift, e2=shift)
    ref_i, _, _ = E.nested(fit)
    ref_f, sd_f, n_f = E.nested(fit, tab)
    ref_t = st.priors["tb"].predict(fit)
    tg = {"im": zf, "rs": E.clipz(zf - ref_i + shift), "lt": E.clipz(zf - ref_t + shift),
          "lp": E.clipz((zf - ref_f) * E.S0 / E.shrunk_sd(sd_f, n_f) + shift)}
    Xf, st.mu, st.sd = standardise_fit(feats_fit, SP.SG_FILES)
    log(f"  fit rows {len(fit)}, dims {Xf.shape[1]}, {time.time() - t0:.0f}s")
    st.heads = {"core": train_heads(Xf, tg, HEAD60, SEEDS)}
    log(f"  core heads {time.time() - t0:.0f}s")

    # recognisers (experts3.recognise): plain and logit-adjusted brand classifiers over the fit brands
    brands = np.array(sorted(fit.brand_family.unique()))
    yf = fit.brand_family.map({b: i for i, b in enumerate(brands)}).values.astype(int)
    st.cls = {}
    for tau, pre in ((0.0, "bv"), (1.0, "bb")):
        net = X.fit_cls_la(Xf, yf, len(brands), tau=tau)
        st.cls[pre] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        del net
        torch.cuda.empty_cache()
    st.brands = brands
    st.allb = np.array(sorted(TX["siglip2_g"]))
    st.T_all = np.stack([TX["siglip2_g"][b] for b in st.allb])
    ai = {b: i for i, b in enumerate(st.allb)}
    st.fit_in_all = np.array([ai[b] for b in brands])
    st.Em = SP.brand_matrix(st.priors["nm"], brands)
    st.lncnt = np.log1p(fit.brand_family.value_counts().reindex(brands).values).astype(np.float64)
    log(f"  recognisers {time.time() - t0:.0f}s")

    # brand-context heads (experts4._brand_ctx / _bc_heads)
    Xt = torch.from_numpy(np.ascontiguousarray(Xf)).cuda()
    mu = Xt.mean(0)
    torch.manual_seed(0)
    _, sv, V = torch.pca_lowrank(Xt - mu, q=PCA_K, center=False, niter=4)
    W = V / (sv / (len(Xt) - 1) ** 0.5)
    Zf = ((Xt - mu) @ W).double().cpu().numpy()
    del Xt, mu, V, W
    torch.cuda.empty_cache()
    bf, uniq = pd.factorize(fit.brand_family)
    nb = len(uniq)

    def sums(m):
        s = np.zeros((nb, PCA_K))
        np.add.at(s, bf[m], Zf[m])
        return s, np.bincount(bf[m], minlength=nb)
    Cf, nfc = np.zeros((len(fit), PCA_K)), np.zeros(len(fit))
    for gk in sorted(fit.fa.unique()):
        m = (fit.fa == gk).values
        s, n = sums(~m)
        Cf[m], nfc[m] = s[bf[m]] / np.maximum(n[bf[m]], 1)[:, None], n[bf[m]]
    s, n = sums(np.ones(len(fit), bool))
    keep = np.random.default_rng(0).random(len(fit)) >= 0.2
    nfc = np.where(keep, nfc, 0)
    Cf = Cf * (nfc > 0)[:, None]
    L_f = np.column_stack([ref_i, ref_t, ref_f])
    mu_l, sd_l = L_f.mean(0), L_f.std(0) + 1e-6
    side = lambda nn, L: np.column_stack([np.log1p(nn), (nn > 0).astype(float), (L - mu_l) / sd_l])   # noqa: E731
    cf = np.hstack([Cf, side(nfc, L_f)])
    m_, s_ = cf.mean(0), cf.std(0) + 1e-6
    st.bc = dict(brands=list(uniq), brand_index={b: i for i, b in enumerate(uniq)}, centroids=s / np.maximum(n, 1)[:, None],
                 counts=n.astype(np.float64), mu_l=mu_l, sd_l=sd_l, m_=m_, s_=s_)
    Xc = np.hstack([Xf, ((cf - m_) / s_).astype(np.float32)])
    del Zf, Cf, cf
    st.heads["bc"] = train_heads(Xc, tg, HEAD60, SEEDS)
    del Xc, Xf
    log(f"  bc heads {time.time() - t0:.0f}s")

    # listed line (design2.line_prior, paradigms._ln_cols)
    lz = np.log(fit.original_usd.values)
    g = pd.DataFrame(dict(line=(fit.brand_norm.astype(str) + "|" + fit.type).values,
                          fam=(fit.brand_family.astype(str) + "|" + fit.type).values, typ=fit.type.values, lz=lz))
    st.ln = dict(Ml=g.groupby("line").lz.median(), Nl=g.groupby("line").size(), Mf=g.groupby("fam").lz.median(),
                 Nf=g.groupby("fam").size(), Mt=g.groupby("typ").lz.median(),
                 main=fit.groupby("brand_family").brand_norm.agg(lambda s_: s_.value_counts().index[0]),
                 line_counts=(fit.brand_norm.astype(str) + "|" + fit.type).value_counts())

    # E2 heads (paradigms._e2_cols): fit rows + eligible E2 products, photo-only features
    sig_x = _unit(Xx["siglip2_g"][:, :XT.SIG_EMB])
    sig_g = _unit(guard["sig"]) if len(guard["rows"]) else np.zeros((0, XT.SIG_EMB), np.float32)
    _, e2m, info = XT._eligible(Mx, fit, guard["rows"], "A", sig_x, sig_g)
    del sig_x
    e2m = e2m & (Mx.type.values != "other")
    ix = np.flatnonzero(e2m)
    xe = Mx.iloc[ix].assign(source="sg2023").reset_index(drop=True)
    ze = xe.z_clip.values.astype(np.float32)
    ref_i2 = X.Prior(X.ref_rows(fit), k=1).predict(xe)
    pf = X.Prior(X.ref_rows(fit, tab), k=1).features(xe)
    ref_t2 = X.Prior(tab[COLS4], k=1).predict(xe)
    tge = {"im": ze, "rs": E.clipz(ze - ref_i2 + shift), "lt": E.clipz(ze - ref_t2 + shift),
           "lp": E.clipz((ze - pf.est.values) * E.S0 / E.shrunk_sd(pf.b_sd.values, np.expm1(pf.ln_bn.values)) + shift)}
    st.e2 = dict(mu={}, sd={})
    blocks = []
    for f, name in zip(SP.FRONT_FILES, XT.FRONT_FILES):
        assert XT.FRONT_FILES[name] == f
        a = np.vstack([feats_fit[f], Xx[name][ix]]).astype(np.float32)
        m, s2 = a.mean(0), a.std(0) + 1e-6
        blocks.append((a - m) / s2)
        st.e2["mu"][f], st.e2["sd"][f] = m, s2
        del a
    Xa = np.hstack(blocks)
    del blocks
    Xa = np.hstack([Xa, np.vstack([np.ones((len(fit), 32), np.float32), -np.ones((len(ix), 32), np.float32)])])
    tg2 = {k: np.concatenate([tg[k], tge[k]]).astype(np.float32) for k in tg}
    log(f"  e2 rows {len(ix)} ({info.get('E2 products kept')} products)")
    st.heads["e2"] = train_heads(Xa, tg2, HEAD120, SEEDS)
    del Xa
    log(f"  e2 heads {time.time() - t0:.0f}s")
    st.brand_map = dict(line_to_family=dict(zip(fit.brand_norm, fit.brand_family)), families=set(fit.brand_family))
    return st


def part(k):
    tr = rows()
    m = (tr.fa != k).values
    fit, pred = tr[m].reset_index(drop=True), tr[~m].reset_index(drop=True)
    log(f"part {k}: fit {len(fit)}, predict {len(pred)}")
    feats = feats_of(tr.key, SP.SG_FILES)
    feats_fit = {f: v[m] for f, v in feats.items()}
    feats_pred = {f: v[~m] for f, v in feats.items()}
    del feats
    tab, _ = X.price_table(pd.read_parquet(C.ITEMS), log=lambda *a: None)
    Mx, Xx = extras_data()
    guard = dict(rows=pred, sig=feats_pred["siglip2_g_harm_576_all"][:, :XT.SIG_EMB])
    st = fit_state(fit, guard, feats_fit, tab, texts(), Mx, Xx)
    T = SP.columns(st, feats_pred, pred[["type", "brand_family", "brand_norm", "source"]], "cuda")
    T.insert(0, "key", pred.key.values)
    for c in ("fold", "fa", "fb", "type", "brand_family", "brand_norm", "source", "original_usd", "z_clip"):
        T[c] = pred[c].values
    T["z"] = np.log(pred.original_usd.values)
    T.to_parquet(OUT / "parts" / f"oof{k}.parquet")
    y = pred.original_usd.values
    log(f"part {k} done: {len(T)} rows; im {E.mdsa(y, np.exp(T.im_q50))}  e2_im {E.mdsa(y, np.exp(T.e2_im_q50))}  "
        f"bc_im {E.mdsa(y, np.exp(T.bc_im_q50))}  ft+lp {E.mdsa(y, np.exp(E.clipz(T.ft_est + T.lp_x_sd)))}  "
        f"bv top1 {float((T.guess_family.values == pred.brand_family.values).mean()):.3f}")


def full():
    tr = rows()
    log(f"full: fit {len(tr)}")
    feats = feats_of(tr.key, SP.SG_FILES)
    tab, _ = X.price_table(pd.read_parquet(C.ITEMS), log=lambda *a: None)
    Mx, Xx = extras_data()
    empty = tr.iloc[:0]
    st = fit_state(tr, dict(rows=empty, sig=None), feats, tab, texts(), Mx, Xx)
    st.save(OUT / "state")
    # the same state in memory (float32 heads) on 256 items, for the e2e check of the saved (float16) state
    s = tr.sample(256, random_state=1).reset_index(drop=True)
    pos = {k_: i for i, k_ in enumerate(tr.key)}
    ii = np.array([pos[k_] for k_ in s.key])
    T = SP.columns(st, {f: v[ii] for f, v in feats.items()}, s[["type", "brand_family", "brand_norm", "source"]], "cuda")
    T.insert(0, "key", s.key.values)
    T.to_parquet(OUT / "e2e_inmemory.parquet")
    info = dict(n_items=len(tr), n_brand_families=int(tr.brand_family.nunique()), n_listed_lines=int(tr.brand_norm.nunique()),
                head_epochs=dict(core=HEAD60["epochs"], bc=HEAD60["epochs"], e2=HEAD120["epochs"]), seeds=list(SEEDS),
                pca_k=PCA_K, built=time.strftime("%Y-%m-%d %H:%M"), smoke=SMOKE)
    json.dump(info, open(OUT / "state" / "info.json", "w"), indent=1)
    log("full done ->", OUT / "state")


# ------------------------------------------------------------------------------------------- checks and combiners
def oof_rows():
    T = pd.concat([pd.read_parquet(OUT / "parts" / f"oof{k}.parquet") for k in FOLDS], ignore_index=True)
    assert T.key.is_unique and (SMOKE or len(T) == 71515)
    return T


def _hgb(loss, grid, **kw):
    return HistGradientBoostingRegressor(loss=loss, random_state=0, **E.GRID[grid], **kw)


def _fit_point(T, r, m):
    base = sum(T.loc[m, b].values for b in r["base"].split("+"))
    return _hgb("absolute_error", r["grid"]).fit(T.loc[m, r["cols"]].values, T.z.values[m] - base)


def _fit_q(T, r, m, q):
    base = sum(T.loc[m, b].values for b in r["base"].split("+"))
    return _hgb("quantile", r["grid"], quantile=q).fit(T.loc[m, r["cols"]].values, T.z.values[m] - base)


def _pred(model, T, r, m):
    return sum(T.loc[m, b].values for b in r["base"].split("+")) + model.predict(T.loc[m, r["cols"]].values)


def _tau(s, alpha=0.8):
    s = np.sort(np.asarray(s, float))
    k = int(np.ceil((len(s) + 1) * alpha))
    return float(s[min(k, len(s)) - 1]) if k <= len(s) else float("inf")


def _scores(T, r, rows_m):
    """normalised conformal scores of rows_m, each from q10 / q90 models refitted without that row's fold."""
    sc = np.full(len(T), np.nan)
    for f in sorted(set(T.fold.values[rows_m])):
        mt = rows_m & (T.fold.values != f)
        mp = rows_m & (T.fold.values == f)
        lo, hi = _pred(_fit_q(T, r, mt, 0.1), T, r, mp), _pred(_fit_q(T, r, mt, 0.9), T, r, mp)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        z = T.z.values[mp]
        sc[mp] = np.maximum(lo - z, z - hi) / np.maximum(hi - lo, 1e-3)
    return sc[rows_m]


def combine():
    import joblib
    T = oof_rows()
    y = T.original_usd.values
    res, models = {}, {}
    for reg, r in REG.items():
        t0 = time.time()
        allm = np.ones(len(T), bool)
        zcv = np.zeros(len(T))
        cover = np.zeros(len(T), bool)
        width = np.zeros(len(T))
        for k in FOLDS:
            mt, mp = T.fold.values != k, T.fold.values == k
            zcv[mp] = _pred(_fit_point(T, r, mt), T, r, mp)
            tau_k = _tau(_scores(T, r, mt))                 # nested: tau from the other four folds only
            lo, hi = _pred(_fit_q(T, r, mt, 0.1), T, r, mp), _pred(_fit_q(T, r, mt, 0.9), T, r, mp)
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            w = np.maximum(hi - lo, 1e-3)
            L, H = lo - tau_k * w, hi + tau_k * w
            cover[mp] = (T.z.values[mp] >= L) & (T.z.values[mp] <= H)
            width[mp] = H - L
            log(f"  [{reg}] fold {k}: MdSA {E.mdsa(y[mp], np.exp(E.clipz(zcv[mp])))}  coverage {100 * cover[mp].mean():.1f}%")
        tau = _tau(_scores(T, r, allm))
        models[reg] = dict(cols=r["cols"], base=r["base"], grid=r["grid"], point=_fit_point(T, r, allm),
                           q10=_fit_q(T, r, allm, 0.1), q90=_fit_q(T, r, allm, 0.9), tau=tau)
        per = {f"fold {k}": E.mdsa(y[T.fold.values == k], np.exp(E.clipz(zcv[T.fold.values == k]))) for k in FOLDS}
        ar = np.abs(np.log(np.exp(E.clipz(zcv)) / y))
        res[reg] = dict(mdsa_pooled=E.mdsa(y, np.exp(E.clipz(zcv))), **per,
                        within_20=round(100 * float((ar <= np.log(1.2)).mean()), 1),
                        within_50=round(100 * float((ar <= np.log(1.5)).mean()), 1),
                        within_2x=round(100 * float((ar <= np.log(2)).mean()), 1),
                        coverage_80=round(100 * float(cover.mean()), 1), width_x=round(float(np.exp(np.median(width))), 2),
                        tau=round(tau, 4), n=len(T), sec=round(time.time() - t0))
        log(reg, res[reg])
    joblib.dump(models, OUT / "state" / "combine.joblib", compress=3)
    info = json.load(open(OUT / "state" / "info.json"))
    info["cv"] = res
    json.dump(info, open(OUT / "state" / "info.json", "w"), indent=1)
    lines = ["# Deployable predictor: 5-fold cross-fitted accuracy (product-grouped A folds; every item scored once)", "",
             "Experts of fold k fitted on the other four folds; the combiner and the range models of fold k fitted on the other "
             "four folds' out-of-fold rows; tau of fold k from those rows alone (nested).", "",
             "| regime | pooled MdSA | " + " | ".join(f"fold {k}" for k in FOLDS) + " | within ±20% | ±50% | 2× | 80% range coverage | width (hi ÷ lo) |",
             "|---|---:|" + "---:|" * len(FOLDS) + "---:|---:|---:|---:|---:|"]
    for reg, d in res.items():
        lines.append(f"| {reg} | {d['mdsa_pooled']} | " + " | ".join(str(d[f'fold {k}']) for k in FOLDS)
                     + f" | {d['within_20']} | {d['within_50']} | {d['within_2x']} | {d['coverage_80']} | {d['width_x']} |")
    lines += ["", "References (shipped stack, final cells): photo A0 22.4 / A4 22.6 with the brand-spread columns, 22.6 / 22.8 "
              "without; photo + brand A0 16.4 / A4 16.5."]
    (OUT / "cv.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def parity():
    """part0's experts are fitted on exactly A0_with's training rows: its columns should match the A0_with s1 table's
    test rows (deterministic ones exactly, heads up to retraining noise), and A0's own combiners should score the
    same on them."""
    sys.argv = [sys.argv[0], "parity"]
    import proposal2 as Q
    A = Q.s1_table("A0_with")
    D = pd.read_parquet(OUT / "parts" / "oof0.parquet")
    te = A[A.part == "test"].set_index("key")
    common = [k for k in D.key if k in te.index]
    te = te.loc[common]
    Dk = D.set_index("key").loc[common]
    lines = ["# part0 vs the A0_with s1 table (test rows; the same fit rows)", "", f"{len(common)} items in both", "",
             "| column | corr | max abs diff | median abs diff |", "|---|---:|---:|---:|"]
    rows_ = []
    for c in COLS_PB + [c for c in COLS_PHOTO_517 if c not in COLS_PB]:
        a, b = te[c].values.astype(float), Dk[c].values.astype(float)
        r = dict(col=c, corr=round(float(np.corrcoef(a, b)[0, 1]), 4) if a.std() > 0 and b.std() > 0 else None,
                 maxd=round(float(np.abs(a - b).max()), 5), medd=round(float(np.median(np.abs(a - b))), 5))
        rows_.append(r)
        lines.append(f"| {c} | {r['corr']} | {r['maxd']} | {r['medd']} |")
    # A0's own combiners (trained on A0's oof rows) on (a) A0's test rows, (b) part0's columns for the same items
    y = te.original_usd.values
    lines += ["", "| regime | columns | A0 combiner on A0 test rows | same combiner on part0 columns |", "|---|---|---:|---:|"]
    To = A[A.part == "oof"]
    for reg, cols, base, grid in (("photo", COLS_PHOTO_517, "e2_im_q50", 2), ("photo", COLS_PHOTO, "e2_im_q50", 2),
                                  ("photo + brand", COLS_PB, "bc_im_q50", 2)):
        g = HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **E.GRID[grid])
        g.fit(To[cols].values, To.z.values - To[base].values)
        za = te[base].values + g.predict(te[cols].values)
        zb = Dk[base].values + g.predict(Dk[cols].values)
        lines.append(f"| {reg} | {len(cols)} | {E.mdsa(y, np.exp(E.clipz(za)))} | {E.mdsa(y, np.exp(E.clipz(zb)))} |")
    (OUT / "parity.md").write_text("\n".join(lines) + "\n")
    json.dump(rows_, open(OUT / "parity.json", "w"), indent=1)
    print("\n".join(lines), flush=True)


def e2e(n=256):
    """the Predictor's whole path (source photo -> harmonise / crops -> backbones -> saved state) on 256 items whose
    cached features and in-memory columns exist: features vs the cache, columns vs the in-memory state."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tr = rows()
    M = pd.read_parquet(OUT / "e2e_inmemory.parquet")
    s = tr.set_index("key").loc[M.key].reset_index()
    st = SP.State.load(OUT / "state")
    t0 = time.time()
    prepared = [SP.prepare(p) for p in s.src_with]
    log(f"prepared {len(prepared)} photos {time.time() - t0:.0f}s")
    feats_new = SP.Backbones("cuda").features(prepared)
    log(f"backbones {time.time() - t0:.0f}s")
    feats_old = feats_of(s.key, SP.SG_FILES)
    lines = ["# End to end: source photos through the Predictor's path vs the training cache", "",
             f"{len(s)} items (random training items; the point is the code path, not accuracy)", "",
             "| feature file | median cosine | 1st percentile cosine |", "|---|---:|---:|"]
    for f in SP.SG_FILES:
        a, b = feats_new[f].astype(np.float32), feats_old[f].astype(np.float32)
        cs = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        lines.append(f"| {f} | {np.median(cs):.4f} | {np.percentile(cs, 1):.4f} |")
    items = s[["type", "brand_family", "brand_norm", "source"]]
    Tc = SP.columns(st, feats_old, items, "cuda")          # saved state, cached features
    Tn = SP.columns(st, feats_new, items, "cuda")          # saved state, recomputed features
    lines += ["", "| column | saved (fp16) vs in-memory, max abs | recomputed features vs cache, median abs | p99 abs |",
              "|---|---:|---:|---:|"]
    for c in ("im_q50", "rs_q50", "lp_q50", "bc_im_q50", "e2_im_q50", "bv_p1", "zo_est", "ln_est", "nm_est"):
        lines.append(f"| {c} | {np.abs(Tc[c].values - M[c].values).max():.5f} | {np.median(np.abs(Tn[c].values - Tc[c].values)):.5f} | "
                     f"{np.percentile(np.abs(Tn[c].values - Tc[c].values), 99):.5f} |")
    if st.combine is not None:
        lines += ["", "| regime | price: recomputed vs cache, median abs ln | p99 |", "|---|---:|---:|"]
        for reg in SP.REGIMES:
            if reg == SP.NAMED:          # needs a brand outside the families
                continue
            za, _, _ = SP.combine_predict(st, Tc, reg)
            zb, _, _ = SP.combine_predict(st, Tn, reg)
            lines.append(f"| {reg} | {np.median(np.abs(za - zb)):.4f} | {np.percentile(np.abs(za - zb), 99):.4f} |")
    # the public entry point on a few photos, brand given / not given / unknown
    p = SP.Predictor(str(OUT / "state"), device="cuda")
    p.backbones = SP.Backbones("cuda")
    demo = p.predict(list(s.src_with[:3]), list(s.type[:3]), brands=[s.brand[0], None, "Some Unknown Label"])
    lines += ["", "Predictor.predict on three photos (brand given / none / not a known family):", "", "```",
              json.dumps(demo, indent=1, default=str), "```", "", f"true prices: {list(s.original_usd[:3])}"]
    (OUT / "e2e.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def export():
    import shutil
    hf = OUT / "hf"
    if hf.exists():
        shutil.rmtree(hf)
    (hf / "state").mkdir(parents=True)
    for f in (OUT / "state").iterdir():
        shutil.copy2(f, hf / "state" / f.name)
    for f in ("sgnprice.py", "receipt.py", "narrate.py"):     # 5.24: + receipts and Jintong Hou's narrator
        shutil.copy2(C.HERE / f, hf / f)
    shutil.copytree(C.HERE / "narrator", hf / "narrator", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(C.HERE / "hf_README.md", hf / "README.md")
    # 5.24: the clean environment the merged package was tested in. torch / transformers / pillow / huggingface_hub are
    # Jintong's narrator pins, under which her narrator reproduces her published benchmark exactly (the predictor alone
    # also ran under transformers 5.25 in 5.22)
    (hf / "requirements.txt").write_text("\n".join([
        "torch==2.15.0", "numpy==2.4.6", "pandas==3.1.2", "pillow==12.3.0", "scikit-learn==1.9.0", "scipy==1.17.1",
        "safetensors==0.8.0", "huggingface_hub==0.36.2", "open_clip_torch==4.3.0", "timm==1.0.32", "transformers==4.57.6",
        "joblib==1.6.0", "einops==0.8.2", "shap==0.51.0"]) + "\n")
    log("exported ->", hf, sum(f.stat().st_size for f in hf.rglob("*") if f.is_file()) / 1e9, "GB")


HF_REPO = "linsha1/flatlay-price-predictor"


def upload():
    """model repo on the logged-in account (created private; made public at the user's request on 2026-12-03, and
    an existing repo keeps its visibility). The token is read by huggingface_hub, never printed."""
    from huggingface_hub import HfApi
    assert not SMOKE
    api = HfApi()
    api.create_repo(HF_REPO, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(HF_REPO)
    log("repo visibility:", "private" if info.private else "public")
    c = api.upload_folder(repo_id=HF_REPO, folder_path=str(OUT / "hf"), repo_type="model",
                          commit_message=os.environ.get("HF_COMMIT_MSG", "Flat-lay price predictor v1 (SGN-017 s1 stack, all 71,515 items)"))
    log("uploaded", c.oid if hasattr(c, "oid") else c)


STEPS = {**{f"part{k}": (lambda k=k: part(k)) for k in FOLDS}, "full": full, "parity": parity, "combine": combine,
         "e2e": e2e, "export": export, "upload": upload}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
