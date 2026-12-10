"""Held-out evaluation and the report's figures. Every number and picture comes from predictions by models that never
saw the item (cross-fitting).

    python report_figs.py xfit             cross-fitted price + nested 80% range for every item: photo and photo + brand
                                           (5 product-grouped folds), and the named-brand regime (4 brand-grouped folds)
    python report_figs.py numbers          the accuracy table: typical miss (MdSA), within 1.2x / 2x, range coverage
    python report_figs.py pairs            look-alike pairs: same type, similar image features, >= 6x apart in price
    python report_figs.py receipt_heldout  a math receipt for one item from models fitted without its fold
    python report_figs.py heatstate        the predictor refitted without one fold, saved (for held-out heatmaps)
    python report_figs.py heatmaps         occlusion maps: blur each region of a held-out photo and re-price it
    python report_figs.py figs             the figures

Outputs: $SGN017_REPORT_OUT (default /mnt/nvme0/sgn017_price/report); figures: $SGN017_REPORT_FIGS.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

OUT = Path(os.environ.get("SGN017_REPORT_OUT", "/mnt/nvme0/sgn017_price/report"))
OUT.mkdir(parents=True, exist_ok=True)
FIG = Path(os.environ.get("SGN017_REPORT_FIGS", str(OUT / "figs")))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _xfit(T, r, folds):
    """cross-fitted point and nested conformal range of every row (deploy.combine's procedure)."""
    import deploy as D
    z, lo_, hi_ = np.zeros(len(T)), np.zeros(len(T)), np.zeros(len(T))
    for k in folds:
        mt, mp = T.fold.values != k, T.fold.values == k
        z[mp] = D._pred(D._fit_point(T, r, mt), T, r, mp)
        tau = D._tau(D._scores(T, r, mt))
        lo, hi = D._pred(D._fit_q(T, r, mt, 0.1), T, r, mp), D._pred(D._fit_q(T, r, mt, 0.9), T, r, mp)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        w = np.maximum(hi - lo, 1e-3)
        lo_[mp], hi_[mp] = lo - tau * w, hi + tau * w
        log(f"  fold {k} done")
    return z, lo_, hi_


def xfit():
    import deploy as D
    import experts3 as E
    O = D.oof_rows()
    keep = ["key", "fold", "type", "brand_family", "brand_norm", "source", "original_usd", "guess_family", "bv_p1"]
    X = O[keep].copy()
    for reg, tag in (("photo", "ph"), ("photo + brand", "pb")):
        z, lo, hi = _xfit(O, D.REG[reg], D.FOLDS)
        X[f"z_{tag}"], X[f"lo_{tag}"], X[f"hi_{tag}"] = E.clipz(z), lo, hi
        y = X.original_usd.values
        log(reg, "MdSA", E.mdsa(y, np.exp(E.clipz(z))), "coverage", float(((np.log(y) >= lo) & (np.log(y) <= hi)).mean()))
    X.to_parquet(OUT / "xfit.parquet")
    import named_brand as M
    import paradigms as P
    T = M.named_rows()
    ch = P.choices()["qnr"]["choice"]
    r = dict(cols=M._photo_cols() + M._gcols(T, M.NR_VARIANTS[ch["variant"]]), base=ch["base"], grid=ch["grid"])
    z, lo, hi = _xfit(T, r, sorted(T.fold.unique()))
    zp, lop, hip = _xfit(T, D.REG["photo"], sorted(T.fold.unique()))
    N = T[["key", "fold", "type", "brand_family", "original_usd", "wq_all_in"]].copy()
    N["z_nr"], N["lo_nr"], N["hi_nr"] = E.clipz(z), lo, hi
    N["z_ph"], N["lo_ph"], N["hi_ph"] = E.clipz(zp), lop, hip
    N.to_parquet(OUT / "xfit_named.parquet")
    y = N.original_usd.values
    inn = N.wq_all_in.values > 0
    log("named: photo", E.mdsa(y[inn], np.exp(N.z_ph.values[inn])), "-> named", E.mdsa(y[inn], np.exp(N.z_nr.values[inn])))


def pairs(min_sim=0.80, min_ratio=6.0, max_err=1.12):
    """hook candidates: same type, look-alike (SigLIP 2 whole-photo cosine), price ratio >= min_ratio, and both priced
    within max_err x by the photo-only regime (held out)."""
    import deploy as D
    X = pd.read_parquet(OUT / "xfit.parquet")
    it = pd.read_parquet(C.ITEMS).set_index("key")
    y = X.original_usd.values
    ok = np.abs(X.z_ph.values - np.log(y)) < np.log(max_err)
    F = D.feats_of(X.key, ["siglip2_g_harm_576_all"])["siglip2_g_harm_576_all"][:, :1536].astype(np.float32)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    rows_ = []
    for t in sorted(X.type.unique()):
        idx = np.flatnonzero(ok & (X.type.values == t))
        S = F[idx] @ F[idx].T
        lp = np.log(y[idx])
        cand = np.triu((S >= min_sim) & (np.abs(lp[:, None] - lp[None, :]) >= np.log(min_ratio)), 1)
        for a, b in zip(*np.where(cand)):
            i, j = idx[a], idx[b]
            if y[i] > y[j]:
                i, j = j, i
            rows_.append(dict(type=t, sim=round(float(S[a, b]), 3), ratio=round(float(y[j] / y[i]), 1),
                              cheap=X.key.values[i], cheap_brand=it.brand[X.key.values[i]], cheap_usd=round(float(y[i]), 2),
                              cheap_pred=round(float(np.exp(X.z_ph.values[i])), 2), dear=X.key.values[j],
                              dear_brand=it.brand[X.key.values[j]], dear_usd=round(float(y[j]), 2),
                              dear_pred=round(float(np.exp(X.z_ph.values[j])), 2),
                              cheap_title=it.title[X.key.values[i]], dear_title=it.title[X.key.values[j]]))
    P = pd.DataFrame(rows_).sort_values("sim", ascending=False)
    P.to_csv(OUT / "pairs.csv", index=False)
    log(len(P), "pairs");
    print(P.groupby("type").size())
    print(P.head(40).to_string())


HOOK = ("sg2023_20237507", "sg2023_21026563")          # A: Brunello Cucinelli velvet blazer, B: Tagliatore (held out)
DATA = C.DATA


def _img(key, kind="with"):
    from PIL import Image
    return Image.open(DATA / "576" / kind / f"{key}.png").convert("RGB")


def receipt_heldout(key=HOOK[0]):
    """a fully held-out receipt: the item's columns from the deploy part fitted without its fold, the combiners and
    range models fitted on the other folds' out-of-fold rows, out-of-fold tag probabilities."""
    import deploy as D
    import receipt as R
    import sgnprice as SP
    O = D.oof_rows()
    k = int(O.loc[O.key == key, "fold"].iloc[0])
    mt = O.fold.values != k

    class St:
        pass
    st = St()
    st.combine = {}
    for reg in ("photo", "photo + brand"):
        r = D.REG[reg]
        st.combine[reg] = dict(cols=r["cols"], base=r["base"], grid=r["grid"], point=D._fit_point(O, r, mt),
                               q10=D._fit_q(O, r, mt, 0.1), q90=D._fit_q(O, r, mt, 0.9), tau=D._tau(D._scores(O, r, mt)))
    T = O[O.key == key].reset_index(drop=True)
    it = pd.read_parquet(C.ITEMS).set_index("key").loc[[key]].reset_index()
    items = it[["type", "brand_family", "brand_norm"]].assign(source=it.source)
    tagger = R.Tagger(str(D.OUT / "state"))
    P = pd.read_parquet(D.OUT / "tags_oof.parquet").set_index("key").loc[[key], tagger.names].values
    out = {}
    for reg in ("photo + brand", "photo"):
        b = it.brand.iloc[0] if reg == "photo + brand" else None
        labels = [R.line_labels(it.type.iloc[0], b, it.brand_family.iloc[0] if b else None, it.brand_norm.iloc[0] if b else None)]
        r = R.build(st, R.Explainer(st), T, items, [reg], labels, tag_probs=P, tagger=tagger)[0]
        r["model"] = dict(repo=R.MODEL_REPO, version=SP.__version__, regime=reg, held_out=f"deploy fold {k}")
        r["inputs"] = dict(garment_type=it.type.iloc[0], brand_given=b, brand_family=it.brand_family.iloc[0] if b else None,
                           listed_line=it.brand_norm.iloc[0] if b else None)
        r["truth"] = dict(list_price_usd=float(it.original_usd.iloc[0]), title=it.title.iloc[0], brand=it.brand.iloc[0])
        out[reg] = r
    json.dump(out, open(OUT / f"receipt_{key}.json", "w"), indent=1, default=float)
    for reg, r in out.items():
        log(reg, r["price"], r["math"]["check"], [t["tag"] for t in r.get("visual_tags", [])])


BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
TYPES = ["jacket", "shirt", "pants", "shorts", "dress"]


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
                         "text.parse_math": False})
    return plt


def mdsa(y, p):
    return 100 * (np.exp(np.median(np.abs(np.log(np.asarray(p) / np.asarray(y))))) - 1)


def _usd(v):
    return f"${v:,.0f}"


def fig_hook():
    plt = _mpl()
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 3.9))
    for a, k, lab in zip(ax, HOOK, "AB"):
        a.imshow(_img(k))
        a.set_axis_off()
        a.set_title(lab, fontsize=13, fontweight="bold", pad=4)
    fig.subplots_adjust(wspace=0.04)
    fig.savefig(FIG / "hook.pdf")


def fig_stages(key=HOOK[0], logo_key=None):
    """source photo -> harmonised -> close-ups; and an original / logo-grayed pair."""
    from PIL import Image
    plt = _mpl()
    it = pd.read_parquet(C.ITEMS).set_index("key")
    if logo_key is None:
        X = pd.read_parquet(OUT / "xfit.parquet").set_index("key")
        c = it[(it.type == "jacket") & (it.n_logos_grayed > 0) & (it.gray_pct > 0.8) & (it.gray_pct < 2.0)].index
        c = [k for k in c if k in X.index and abs(X.z_pb[k] - np.log(X.original_usd[k])) < np.log(1.1)]
        logo_key = c[7]
    panels = [(Image.open(it.src_with[key]).convert("RGB"), "(a) source photo"),
              (_img(key), "(b) harmonised 576×768"),
              (Image.open(DATA / "crops" / "top" / "with" / f"{key}.png").convert("RGB"), "(c) top close-up"),
              (Image.open(DATA / "crops" / "mid" / "with" / f"{key}.png").convert("RGB"), "(d) centre close-up"),
              (_img(logo_key), "(e) another item"),
              (_img(logo_key, "no"), "(f) its logo grayed")]
    fig, ax = plt.subplots(2, 3, figsize=(6.0, 5.2))
    for a, (im, t) in zip(ax.ravel(), panels):
        a.imshow(im)
        a.set_axis_off()
        a.set_title(t, fontsize=8, pad=3)
    fig.subplots_adjust(wspace=0.05, hspace=0.15)
    fig.savefig(FIG / "stages.pdf")
    log("stages: logo example", logo_key, it.brand[logo_key])


def fig_scatter():
    plt = _mpl()
    X = pd.read_parquet(OUT / "xfit.parquet")
    y = X.original_usd.values
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    for ax, tag, name in zip(axs, ("ph", "pb"), ("photo only", "photo + brand name")):
        p = np.exp(X[f"z_{tag}"].values)
        hb = ax.hexbin(np.log10(y), np.log10(p), gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        lim = [np.log10(30), np.log10(30000)]
        for d, ls in ((0, "-"), (np.log10(2), ":"), (-np.log10(2), ":")):
            ax.plot(lim, [lim[0] + d, lim[1] + d], color=INK, lw=0.8, ls=ls)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        t = [100, 1000, 10000]
        ax.set_xticks(np.log10(t))
        ax.set_xticklabels(["$100", "$1k", "$10k"])
        ax.set_yticks(np.log10(t))
        ax.set_yticklabels(["$100", "$1k", "$10k"])
        ax.set_xlabel("true list price")
        ax.set_title(f"{name}: MdSA {mdsa(y, p):.1f}%", fontsize=8.5)
        ax.set_aspect("equal")
    axs[0].set_ylabel("held-out prediction")
    fig.colorbar(hb, ax=axs, shrink=0.8, label="items per cell")
    fig.savefig(FIG / "scatter.pdf")


def fig_examples(seed=3):
    plt = _mpl()
    X = pd.read_parquet(OUT / "xfit.parquet")
    it = pd.read_parquet(C.ITEMS).set_index("key")
    rng = np.random.default_rng(seed)
    y = X.original_usd.values
    e = np.abs(X.z_pb.values - np.log(y))
    keys = []
    for t in TYPES:                                         # one typical item per type (error near the median)
        m = np.flatnonzero((X.type.values == t) & (e > np.log(1.08)) & (e < np.log(1.25)))
        keys.append(X.key.values[rng.choice(m)])
    for t in ("dress", "jacket", "pants"):                  # three large misses, photo + brand
        m = np.flatnonzero((X.type.values == t) & (e > np.log(2.5)))
        keys.append(X.key.values[rng.choice(m)])
    Xi = X.set_index("key")
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.9))
    for a, k in zip(axs.ravel(), keys):
        a.imshow(_img(k))
        a.set_axis_off()
        r = Xi.loc[k]
        a.set_title(f"{it.brand[k].title()[:22]} {it.type[k]}\ntrue {_usd(r.original_usd)}\nphoto {_usd(np.exp(r.z_ph))}"
                    f" · +brand {_usd(np.exp(r.z_pb))}", fontsize=6.6, pad=2)
    fig.subplots_adjust(wspace=0.06, hspace=0.32)
    fig.savefig(FIG / "examples.pdf")
    json.dump(keys, open(OUT / "examples.json", "w"))
    log("examples", [(k, it.brand[k], it.title[k]) for k in keys])


def numbers():
    """every number the report quotes from the held-out predictions."""
    X = pd.read_parquet(OUT / "xfit.parquet")
    y = X.original_usd.values
    out = {}
    for tag in ("ph", "pb"):
        p, lo, hi = np.exp(X[f"z_{tag}"].values), X[f"lo_{tag}"].values, X[f"hi_{tag}"].values
        ar = np.abs(np.log(p / y))
        out[tag] = dict(mdsa=round(mdsa(y, p), 1), w20=round(100 * float((ar <= np.log(1.2)).mean()), 1),
                        w50=round(100 * float((ar <= np.log(1.5)).mean()), 1), w2x=round(100 * float((ar <= np.log(2)).mean()), 1),
                        cover=round(100 * float(((np.log(y) >= lo) & (np.log(y) <= hi)).mean()), 1),
                        width=round(float(np.exp(np.median(hi - lo))), 2),
                        per_fold=[round(mdsa(y[X.fold == k], p[X.fold == k]), 1) for k in range(5)],
                        r2_ln=round(1 - float(np.sum((np.log(p) - np.log(y)) ** 2) / np.sum((np.log(y) - np.log(y).mean()) ** 2)), 3),
                        cover_by_type={t: round(100 * float(((np.log(y) >= lo) & (np.log(y) <= hi))[X.type == t].mean()), 1) for t in TYPES})
    N = pd.read_parquet(OUT / "xfit_named.parquet")
    inn = N.wq_all_in.values > 0
    yn = N.original_usd.values
    out["named"] = dict(n=int(inn.sum()), n_all=len(N), photo=round(mdsa(yn[inn], np.exp(N.z_ph.values[inn])), 1),
                        named=round(mdsa(yn[inn], np.exp(N.z_nr.values[inn])), 1),
                        cover=round(100 * float(((np.log(yn) >= N.lo_nr) & (np.log(yn) <= N.hi_nr)).values[inn].mean()), 1),
                        width=round(float(np.exp(np.median((N.hi_nr - N.lo_nr).values[inn]))), 2),
                        per_fold={int(k): [round(mdsa(yn[inn & (N.fold.values == k)], np.exp(N.z_ph.values[inn & (N.fold.values == k)])), 1),
                                           round(mdsa(yn[inn & (N.fold.values == k)], np.exp(N.z_nr.values[inn & (N.fold.values == k)])), 1)] for k in range(4)})
    out["type_median_baseline"] = round(mdsa(y, np.exp(X.groupby("type").original_usd.transform(lambda s: np.median(np.log(s))).values)), 1)
    out["n_items"], out["price_median"] = len(X), float(np.median(y))
    json.dump(out, open(OUT / "numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def figs():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_hook, fig_shirts, fig_stages, fig_shirt_receipts, fig_scatter, fig_examples, fig_ladder, numbers):
        log(f.__name__)
        f()


SHIRTS = ("sg2023_21275313", "sg2023_19775183")         # A: Boggi Milano $162, B: Prada $938 (both plain white, held out)


def fig_shirts():
    plt = _mpl()
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 3.6))
    for a, k, lab in zip(ax, SHIRTS, "AB"):
        a.imshow(_img(k))
        a.set_axis_off()
        a.set_title(lab, fontsize=13, fontweight="bold", pad=4)
    fig.subplots_adjust(wspace=0.04)
    fig.savefig(FIG / "shirts.pdf")


def fig_shirt_receipts():
    """the two shirts' held-out photo-only receipts side by side: where the price gap comes from."""
    plt = _mpl()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    short = {"brand_recognised_from_photo": "brand\nguess", "garment_vs_brand": "garment\nvs brand"}
    for ax, k, lab in zip(axs, SHIRTS, ("A: Boggi Milano", "B: Prada")):
        r = json.load(open(OUT / f"receipt_{k}.json"))["photo"]
        s = r["math"]["start"]["usd"]
        ax.bar(0, s, color="#c9c9c9", width=0.6)
        ax.text(0, s, _usd(s), ha="center", va="bottom", fontsize=7)
        cum, names = s, ["typical\nshirt"]
        for j, ln in enumerate(r["math"]["lines"], start=1):
            v = ln["usd"]
            ax.bar(j, v, bottom=cum, color=ORANGE if v >= 0 else BLUE, width=0.6)
            ax.text(j, max(cum, cum + v), ("+" if v >= 0 else "−") + _usd(abs(v)), ha="center", va="bottom", fontsize=7)
            cum += v
            names.append(short[ln["factor"]] + (f"\n{r['brand_from_photo']['guess'].title()} {r['brand_from_photo']['p']:.0%}"
                                                 if ln["factor"] == "brand_recognised_from_photo" else ""))
        n = len(names)
        ax.bar(n, cum, color=INK, width=0.6)
        ax.text(n, cum, _usd(cum), ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.axhline(r["truth"]["list_price_usd"], color=INK, lw=0.8, ls="--")
        ax.text(n + 0.45, r["truth"]["list_price_usd"], f"true\n{_usd(r['truth']['list_price_usd'])}", fontsize=6.5, va="center", color=INK2)
        ax.set_xticks(range(n + 1))
        ax.set_xticklabels(names + ["price"], fontsize=7)
        ax.set_xlim(-0.6, n + 1.1)
        ax.set_title(lab, fontsize=8.5)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("USD (photo only)")
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _usd(v)))
    fig.savefig(FIG / "shirt_receipts.pdf")


# ------------------------------------------------------------------------------------------- price heatmaps (occlusion)
HEAT_FOLD = 2
HEAT_DIR = OUT / f"state_fold{HEAT_FOLD}"


def heatstate():
    """the predictor refitted without deploy fold HEAT_FOLD (as deploy.part), saved with combiners fitted on the other
    folds' out-of-fold rows: every fold-HEAT_FOLD photo is then new to it. Check: its columns from the cached features
    equal the saved deploy part's."""
    import joblib
    import deploy as D
    import experts as X
    import extras as XT
    import sgnprice as SP
    k = HEAT_FOLD
    tr = D.rows()
    m = (tr.fa != k).values
    fit, pred = tr[m].reset_index(drop=True), tr[~m].reset_index(drop=True)
    feats = D.feats_of(tr.key, SP.SG_FILES)
    feats_fit = {f: v[m] for f, v in feats.items()}
    feats_pred = {f: v[~m] for f, v in feats.items()}
    del feats
    tab, _ = X.price_table(pd.read_parquet(C.ITEMS), log=lambda *a: None)
    Mx, Xx = D.extras_data()
    st = D.fit_state(fit, dict(rows=pred, sig=feats_pred["siglip2_g_harm_576_all"][:, :XT.SIG_EMB]), feats_fit, tab,
                     D.texts(), Mx, Xx)
    HEAT_DIR.mkdir(parents=True, exist_ok=True)
    st.save(HEAT_DIR)
    O = D.oof_rows()
    mt = O.fold.values != k
    comb = {}
    for reg in ("photo", "photo + brand"):
        r = D.REG[reg]
        comb[reg] = dict(cols=r["cols"], base=r["base"], grid=r["grid"], point=D._fit_point(O, r, mt),
                         q10=D._fit_q(O, r, mt, 0.1), q90=D._fit_q(O, r, mt, 0.9), tau=D._tau(D._scores(O, r, mt)))
    joblib.dump(comb, HEAT_DIR / "combine.joblib", compress=3)
    json.dump(dict(fold=k, note="fitted without deploy fold %d (report heatmaps)" % k), open(HEAT_DIR / "info.json", "w"))
    st2 = SP.State.load(HEAT_DIR)
    s = pred.sample(256, random_state=0)
    ii = pred.index.get_indexer(s.index)
    T = SP.columns(st2, {f: v[ii] for f, v in feats_pred.items()}, s[["type", "brand_family", "brand_norm", "source"]].reset_index(drop=True), "cuda")
    P = pd.read_parquet(D.OUT / "parts" / f"oof{k}.parquet").set_index("key").loc[s.key]
    dev = {c: float(np.median(np.abs(T[c].values - P[c].values))) for c in ("im_q50", "e2_im_q50", "bc_im_q50", "bv_p1", "nm_est")}
    log("saved", HEAT_DIR, "| refit vs saved deploy part, median abs:", dev)


HEAT_KEYS = ["sg2023_19775183", "sg2023_21275313", "sg2023_21026563", "sg2023_22094445", "sg2023_19727994",
             "sg2023_21680138"]


def heatmaps(keys=None, G=9, mode="blur"):
    """occlusion maps on held-out photos: a gray square (2 x 2 cells of a G x G grid over the garment box) slides over
    the source photo; the crop box is kept (prepare(ref=)); the map is the drop in the photo-only log price when a
    region is hidden, averaged over the squares covering each cell (positive: the region adds price).
    mode "blur" (default): the square is blurred (fine detail removed, colours kept); "gray": flat gray 128, which adds a
    new visual element the model reacts to (a gray block on a white shirt reads as a design feature)."""
    from PIL import ImageDraw, ImageFilter
    import sgnprice as SP
    keys = keys or HEAT_KEYS
    st = SP.State.load(HEAT_DIR)
    it = pd.read_parquet(C.ITEMS).set_index("key")
    X = pd.read_parquet(OUT / "xfit.parquet").set_index("key")
    assert all(int(X.fold[k]) == HEAT_FOLD for k in keys), "heatmap photos must be in the held-out fold"
    preps, meta = [], []
    for k in keys:
        im0 = SP.load_rgb(it.src_with[k])
        pr = SP.prepare(im0)
        x0, y0, x1, y1 = pr["box"]
        cw, ch = (x1 - x0) / G, (y1 - y0) / G
        preps.append(pr)
        meta.append((k, -1, -1))
        for i in range(G - 1):
            for j in range(G - 1):
                im = im0.copy()
                b = tuple(int(round(v)) for v in (x0 + j * cw, y0 + i * ch, x0 + (j + 2) * cw, y0 + (i + 2) * ch))
                if mode == "gray":
                    ImageDraw.Draw(im).rectangle(b, fill=(128, 128, 128))
                else:
                    im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(radius=max(4, (b[2] - b[0]) / 6))), b[:2])
                preps.append(SP.prepare(im, ref=pr))
                meta.append((k, i, j))
    log(f"{len(preps)} prepared photos")
    feats = SP.Backbones("cuda").features(preps)
    M = pd.DataFrame(meta, columns=["key", "i", "j"])
    items = pd.DataFrame(dict(type=it.type[M.key].values, brand_family=pd.Series(it.brand_family[M.key].values, dtype=object),
                              brand_norm=pd.Series(it.brand_norm[M.key].values, dtype=object), source=it.source[M.key].values))
    T = SP.columns(st, feats, items, "cuda")
    M["z_ph"] = SP.combine_predict(st, T, "photo")[0]
    M["z_pb"] = SP.combine_predict(st, T, "photo + brand")[0]
    M["guess"], M["guess_p"] = T.guess_family.values, T.bv_p1.values
    M.to_parquet(OUT / ("heatmaps_meta.parquet" if mode == "blur" else f"heatmaps_meta_{mode}.parquet"))
    out = {}
    for k in keys:
        g = M[M.key == k]
        z0 = g[g.i < 0].iloc[0]
        for reg in ("z_ph", "z_pb"):
            H, N = np.zeros((G, G)), np.zeros((G, G))
            for _, r in g[g.i >= 0].iterrows():
                H[r.i:r.i + 2, r.j:r.j + 2] += z0[reg] - r[reg]
                N[r.i:r.i + 2, r.j:r.j + 2] += 1
            out[f"{k}|{reg}"] = H / np.maximum(N, 1)
        out[f"{k}|base"] = np.array([z0.z_ph, z0.z_pb, float(X.z_ph[k]), float(X.z_pb[k])])
        log(k, it.brand[k], "price photo / +brand:", np.exp([z0.z_ph, z0.z_pb]).round(), "| cached-feature path:",
            np.exp([X.z_ph[k], X.z_pb[k]]).round(), "| max drop", round(float(np.exp(out[f'{k}|z_ph'].max()) - 1), 3))
    np.savez(OUT / ("heatmaps.npz" if mode == "blur" else f"heatmaps_{mode}.npz"), **{k.replace("|", "__"): v for k, v in out.items()}, keys=np.array(keys), G=G)


LADDER_KNOWN = ["sg2023_21275313", "sg2023_19775183", "sg2023_20237507", "sg2023_22053026", "sg2023_20965265",
                "sg2023_20326800"]
LADDER_UNSEEN = ["sg2023_20950924", "us2026_32836034"]


def fig_ladder():
    """per garment: the price as each piece of information is added (all held out): the garment type only (its
    average price) -> + the photo (photo-only model) -> + the brand name and its price history (known brands) or the
    brand name and other shops' prices (brands never seen)."""
    import deploy as D
    import named_brand as M
    plt = _mpl()
    O = D.oof_rows().set_index("key")
    X = pd.read_parquet(OUT / "xfit.parquet").set_index("key")
    N = pd.read_parquet(OUT / "xfit_named.parquet").set_index("key")
    B = M.named_rows().set_index("key")
    it = pd.read_parquet(C.ITEMS).set_index("key")
    rows = []
    for k in LADDER_KNOWN:
        rows.append((k, [("type average", O.nm_base[k], "#9a9a9a"), ("+ photo", X.z_ph[k], BLUE),
                         ("+ brand name", X.z_pb[k], ORANGE)]))
    for k in LADDER_UNSEEN:
        rows.append((k, [("type average", B.nm_base[k], "#9a9a9a"), ("+ photo", N.z_ph[k], BLUE),
                         ("+ brand name, other shops' prices", N.z_nr[k], "#7a4fd6")]))
    n = len(rows)
    fig = plt.figure(figsize=(7.0, 0.92 * n + 0.6))
    gs = fig.add_gridspec(n, 2, width_ratios=[0.55, 6.0], hspace=0.25, wspace=0.02)
    lo, hi = np.log(80), np.log(12000)
    for r, (k, steps) in enumerate(rows):
        ai = fig.add_subplot(gs[r, 0])
        ai.imshow(_img(k))
        ai.set_axis_off()
        ax = fig.add_subplot(gs[r, 1])
        ys = 0.0
        for (lab, z, col), (lab2, z2, col2) in zip(steps[:-1], steps[1:]):
            ax.annotate("", xy=(z2, ys), xytext=(z, ys), arrowprops=dict(arrowstyle="-|>", color=col2, lw=1.4,
                                                                          shrinkA=4, shrinkB=4, mutation_scale=9))
        for lab, z, col in steps:
            ax.plot(z, ys, "o", color=col, ms=6, zorder=3)
        ax.plot(np.log(it.original_usd[k]), ys, marker="|", color=INK, ms=18, mew=2.2, zorder=4)
        last = steps[-1][1]
        ax.text(hi, ys + 0.42, f"{it.brand[k].title()} {it.type[k]}: true {_usd(it.original_usd[k])}, final {_usd(np.exp(last))}"
                + ("  (brand never seen)" if k in LADDER_UNSEEN else ""), ha="right", va="center", fontsize=7, color=INK)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, 0.75)
        ax.set_yticks([])
        for sp in ("left", "top", "right"):
            ax.spines[sp].set_visible(False)
        t = [100, 300, 1000, 3000, 10000]
        ax.set_xticks(np.log(t))
        ax.set_xticklabels(["$100", "$300", "$1k", "$3k", "$10k"] if r == n - 1 else [])
        ax.tick_params(axis="x", length=2)
        if r == 0:
            from matplotlib.lines import Line2D
            h = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
                 (("garment type only (its average price)", "#9a9a9a"), ("+ the photo", BLUE),
                  ("+ brand name & its price history", ORANGE), ("+ brand name & other shops' prices", "#7a4fd6"))]
            h.append(Line2D([], [], marker="|", ls="", color=INK, ms=10, mew=2, label="true price"))
            ax.legend(handles=h, ncol=3, fontsize=6.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    fig.savefig(FIG / "ladder.pdf")


def fig_heatmaps():
    """occlusion maps (held out, photo only): how much the price drops when each region of the garment is hidden."""
    from PIL import Image
    import sgnprice as SP
    plt = _mpl()
    Z = np.load(OUT / "heatmaps.npz")
    keys = list(Z["keys"])
    it = pd.read_parquet(C.ITEMS).set_index("key")
    H = {k: 100 * (1 - np.exp(-Z[f"{k}__z_ph"])) for k in keys}       # % the price drops when the region is hidden
    vmax = float(np.ceil(np.percentile(np.abs(np.concatenate([h.ravel() for h in H.values()])), 98)))
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.8, 3.55 * nrow))
    for a, k in zip(axs.ravel(), keys):
        im = SP.load_rgb(it.src_with[k])
        pr = SP.prepare(im)
        x0, y0, x1, y1 = pr["box"]
        crop = im.crop((x0, y0, x1, y1))
        a.imshow(crop)
        hm = np.asarray(Image.fromarray(H[k].astype(np.float32)).resize(crop.size, Image.Resampling.BILINEAR))
        rgba = plt.cm.RdBu_r(np.clip((hm + vmax) / (2 * vmax), 0, 1))
        rgba[..., 3] = 0.8 * np.clip(np.abs(hm) / vmax, 0, 1)
        a.imshow(rgba)
        a.set_axis_off()
        base = float(Z[f"{k}__base"][0])
        a.set_title(f"{it.brand[k].title()} {it.type[k]}\ntrue {_usd(it.original_usd[k])}, photo-only price {_usd(np.exp(base))}",
                    fontsize=7.2, pad=3)
    for a in axs.ravel()[len(keys):]:
        a.set_axis_off()
    fig.subplots_adjust(wspace=0.05, hspace=0.18, right=0.86)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.88, 0.3, 0.015, 0.4]))
    cb.set_label("% the price drops when this region is blurred\n(red: its detail adds price; blue: it lowers it)", fontsize=7)
    fig.savefig(FIG / "heatmaps.pdf")


if __name__ == "__main__":
    for step in sys.argv[1:]:
        log("== step", step)
        globals()[step]()
