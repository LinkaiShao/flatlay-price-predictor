"""The predictor's third regime: a brand the user names that the model has no price history for. It is priced from the
photo plus Wai Han's external price data, looked up by his canonical brand key so that any typed name works:
  xk_*  brand x type price levels from his E1 (five other retailers) and E2 (further Farfetch listings) tables;
  wq_*  his calibrated catalog quantiles p10..p90 for the brand and type (garment_upgrade.catalog.Catalog).
Its combiner is trained only on brand-held-out rows (split B), where no expert has seen the brand.

    python named_brand.py nr          dev fold (B1): choose variant / base / grid, apply the rule written in NR_RULE
    python named_brand.py nrfinal     B0 / B2 / B3, each scored once with the dev choice
    python named_brand.py nrdiag      E1 only (no Farfetch rows): how much of the gain does not depend on E2
    python named_brand.py extstate    his price data in the predictor's form -> state/ext.joblib (parity-checked)
    python named_brand.py combnamed   the regime's combiner and 80% range models, cross-fitted over the B folds

Like deploy.py, it runs inside the research pipeline (config, paradigms, proposal2, experts3, extmodels: the stack
tables per cell); see README.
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


SMOKE = bool(os.environ.get("SMOKE"))


EXT = C.DATA / "ext_models"


WU = EXT / "waihan"


WU_CODE = WU / "code_e7b0b26"


WU_ART = WU / "upgrade_2846663" / "specialists"


WU_SHARED = WU / "bundle"            # his shared encoder files at ecc09e1 (garment_upgrade.common.SHARED_SHA256)


OUT = C.RUNS / ("merge_smoke" if SMOKE else "merge")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write(name, lines, data=None):
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    if data is not None:
        json.dump(data, open(OUT / f"{name}.json", "w"), indent=1, default=float)
    print("\n".join(lines), flush=True)


def _wu_env():
    os.environ["GARMENT_UPGRADE_ARTIFACTS"] = str(WU_ART)
    os.environ["GARMENT_UPGRADE_SHARED"] = str(WU_SHARED)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if str(WU_CODE) not in sys.path:
        sys.path.insert(0, str(WU_CODE))


WQ_LEVELS = ("p10", "p25", "p50", "p75", "p90")


_WQ = {}


def wq_env():
    """his two catalogs (`garment_upgrade.catalog.Catalog`, digests checked on load) and our item -> his brand key."""
    if not _WQ:
        _wu_env()
        from garment_upgrade.catalog import Catalog
        import extmodels as XM
        import paradigms as P
        cats = {"all": Catalog.load("E1+E2"), "e1": Catalog.load("E1")}
        it = P._items().reset_index()
        keys = set(cats["all"].brands) | set(cats["e1"].brands)
        keys.discard("")

        def key_of(names):
            for a in names:
                for k in (XM._norm(a), XM._norm(a, False)):
                    if k in keys:
                        return k
            return ""
        km = {k: key_of((b, bn, f)) for k, b, bn, f in zip(it.key, it.brand, it.brand_norm, it.brand_family)}
        _WQ.update(cats=cats, key=km, norm=XM._norm, keys=keys)
    return _WQ


def wq_key(name):
    """a brand name as a user types it -> his catalog key ('' = not in his catalogs: the category distribution)."""
    W = wq_env()
    for k in (W["norm"](name), W["norm"](name, False)):
        if k in W["keys"]:
            return k
    return ""


def _wq_cols(fit, pred, part, f, ctx):
    W = wq_env()
    from garment_upgrade.common import LEVELS
    bk = pred.key.map(W["key"]).values
    typ = pred.type.values
    o = {}
    for nm, cat in W["cats"].items():
        q = cat.grouped_quant(bk, typ, LEVELS)
        for j, lv in enumerate(WQ_LEVELS):
            o[f"wq_{nm}_{lv}"] = q[:, j]
        o[f"wq_{nm}_in"] = np.isin(bk, cat.brands[1:]).astype(float)
        o[f"wq_{nm}_iqr"] = q[:, 3] - q[:, 1]
    ctx["info"][f"{part}{f}"] = dict(in_all=round(float(o["wq_all_in"].mean()), 3), in_e1=round(float(o["wq_e1_in"].mean()), 3))
    return pd.DataFrame(o)


_XK = {}


def xk_tables():
    """E1 / E2 / E1+E2 rows with brand_family := his canonical brand key (not our family: a brand a user names need
    not be one of ours), type, l = log full-retail USD."""
    if not _XK:
        d = {s_: pd.read_parquet(WU / "frozen" / f"{s_}.parquet") for s_ in ("E1", "E2")}
        for s_, t in d.items():
            _XK[s_] = pd.DataFrame(dict(brand_family=t.brand.values, type=t.category.values, l=np.log(t.full_retail_usd.values)))
        _XK["E1+E2"] = pd.concat([_XK["E1"], _XK["E2"]], ignore_index=True)
    return _XK


def _xk_cols(fit, pred, part, f, ctx):
    import extmodels as XM
    import proposal2 as Q
    X = xk_tables()
    _, _, tmed, _ = Q._levels(fit)
    bk = pred.key.map(wq_env()["key"]).values
    typ = pred.type.values
    o = {}
    for s_, pre in (("E1", "xk_e1"), ("E2", "xk_e2"), ("E1+E2", "xk_all")):
        l_, nf_, nft_, sd_ = XM._xr_level(X[s_], tmed, np.where(bk == "", "\x00none", bk), typ)
        o[f"{pre}_lv"], o[f"{pre}_nf"], o[f"{pre}_nft"], o[f"{pre}_sd"] = l_, nf_, nft_, sd_
    tm = pd.Series(typ).map(tmed).values
    o["xk_est"] = np.where(np.isfinite(o["xk_all_lv"]), o["xk_all_lv"], tm)
    ctx["info"][f"{part}{f}"] = dict(share_in_any=round(float(np.isfinite(o["xk_all_lv"]).mean()), 3))
    return pd.DataFrame(o)


XK_NAN = tuple(f"{p}_{c}" for p in ("xk_e1", "xk_e2", "xk_all") for c in ("lv", "sd"))


NR = "photo + named brand, other shops' prices"


NR_RULE = (f"ship the regime '{NR}' (the brand is named but has no price history of ours: the deploy today falls back to "
           "the photo regime) if on B1 (dev) it beats the photo regime by <= -0.3 with CI < 0 and replicates on B0, B2 and "
           "B3 (change < 0 with CI < 0 on each); the variant (xk = 5.21 levels by his brand key, wq = his calibrated quantiles, or both), "
           "base and grid are chosen on B1; the photo regime keeps its own s1 choice")


NR_VARIANTS = {"xk": ["xk"], "wq": ["wq"], "xk+wq": ["xk", "wq"]}


NR_BASES = ["e2_im_q50", "im_q50", "xk_est", "xk_est+rs_q50", "xk_est+e2_rs_q50", "wq_all_p50", "wq_all_p50+rs_q50",
            "wq_all_p50+e2_rs_q50", "wq_e1_p50"]


def _photo_cols():
    import deploy as D
    return list(D.COLS_PHOTO)


def nr_table(cell):
    import proposal2 as Q
    T = Q.s1_table(cell)
    T = Q.merge_group(T, Q.gtable(cell, "sgxk", _xk_cols, ["xk"], allow_nan=XK_NAN), ["xk"])
    T = Q.merge_group(T, Q.gtable(cell, "sgwq", _wq_cols, ["wq"]), ["wq"])
    return T


def _z(T, cols, cfg, fit_m=None, pred_m=None):
    """the stack's L1 combiner on an explicit column list (proposal2.zpred selects by group prefix)."""
    import experts3 as E
    from sklearn.ensemble import HistGradientBoostingRegressor
    fit_m = (T.part == "oof").values if fit_m is None else fit_m
    pred_m = (T.part == "test").values if pred_m is None else pred_m
    a, b = T[fit_m], T[pred_m]
    g = HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **E.GRID[cfg["grid"]])
    g.fit(a[cols].values, a.z.values - E.base_of(a, cfg["base"]))
    return E.base_of(b, cfg["base"]) + g.predict(b[cols].values)


def _gcols(T, groups):
    return [c for c in T.columns if c.startswith(tuple(g + "_" for g in groups))]


def nr_eval(cells, final=False):
    import experts3 as E
    import paradigms as P
    import proposal2 as Q
    choice = P.choices().get("qnr", {}).get("choice") if final else None
    rows_, preds = [], {}
    for cell in cells:
        T = nr_table(cell)
        te = T[T.part == "test"].reset_index(drop=True)
        y = te.original_usd.values
        pc = _photo_cols()
        assert all(c in T for c in pc)
        c0 = Q.s1_cfg(cell, "photo")
        z0 = _z(T, pc, c0)
        if not final:
            sc = {}
            for v, gs in NR_VARIANTS.items():
                cols = pc + _gcols(T, gs)
                for b in NR_BASES:
                    toks = b.split("+")
                    if any(t.startswith(("xk_", "wq_")) and not t.startswith(tuple(g + "_" for g in gs)) for t in toks):
                        continue
                    for gi in range(len(E.GRID)):
                        sc[(v, b, gi)] = E.err(T, _z(T, cols, dict(base=b, grid=gi)))
            v, b, gi = min(sc, key=sc.get)
            best = {vv: min(e for (v_, _, _), e in sc.items() if v_ == vv) for vv in NR_VARIANTS}
            choice = dict(variant=v, base=b, grid=gi, searched=len(sc), dev_best_per_variant=best)
        v = choice["variant"]
        z1 = _z(T, pc + _gcols(T, NR_VARIANTS[v]), dict(base=choice["base"], grid=choice["grid"]))
        p0, p1 = Q.px(z0), Q.px(z1)
        dm, cc, s_ = P.ci(te, p1, p0)
        inn = te.wq_all_in.values > 0
        r = dict(cell=cell, n=len(te), photo=P.mdsa(y, p0), named=P.mdsa(y, p1), change=s_, d=dm, ci=cc, variant=v,
                 base=choice["base"], grid=choice["grid"], share_in_catalog=round(float(inn.mean()), 3),
                 in_catalog=f"{P.mdsa(y[inn], p0[inn])} -> {P.mdsa(y[inn], p1[inn])}",
                 not_in_catalog=f"{P.mdsa(y[~inn], p0[~inn])} -> {P.mdsa(y[~inn], p1[~inn])}" if (~inn).any() else "")
        # the brand-only references: his catalog median alone, and 5.21's xr level alone (no photo, no combiner)
        r["wq_alone"] = P.mdsa(y, np.exp(te.wq_all_p50.values))
        r["xk_alone"] = P.mdsa(y, np.exp(te.xk_est.values))
        rows_.append(r)
        preds[cell] = (te[["key", "original_usd", "brand_family"]], p0, p1)
        log(r)
    return rows_, choice, preds


def nr():
    import paradigms as P
    from experts import md
    rows_, ch, _ = nr_eval(("B1_with",))
    r = rows_[0]
    adopt = bool(r["d"] <= -0.3 and r["ci"][1] < 0)
    P.set_choice("qnr", dict(adopt=adopt, rule=NR_RULE, choice=ch))
    write("nr", [f"# 5.24 nr: '{NR}' on B1 (dev)", "",
                 "Columns: the deploy's photo regime (38) + the variant's group. `xk`: 5.21's external levels (our type "
                 "median + the E1 / E2 brand x type residual, shrunk), grouped by his brand key instead of our family. `wq`: his calibrated catalog quantiles "
                 "(`garment_upgrade.catalog`, E1+E2 and E1: p10..p90, IQR, in-catalog flag) for the item's brand and type. "
                 "Reference: the photo regime (s1 choice) on the same table. `wq_alone` / `xk_alone`: the brand level with "
                 "no photo and no combiner.", "",
                 md(rows_, ["cell", "n", "photo", "named", "change", "variant", "base", "grid", "share_in_catalog", "in_catalog",
                            "not_in_catalog", "wq_alone", "xk_alone"]), "",
                 f"**Gate** (written before the run): {NR_RULE}. **Adopted on dev: {adopt}.** Choice: {json.dumps(ch)}"],
          dict(rows=rows_, adopt=adopt, choice=ch))


def nrfinal():
    import paradigms as P
    from experts import md
    assert P.choices().get("qnr"), "run nr first"
    rows_, ch, preds = nr_eval(("B0_with", "B2_with", "B3_with"), final=True)
    reps = {r["cell"]: bool(r["d"] < 0 and r["ci"][1] < 0) for r in rows_}
    d = pd.concat([preds[c][0] for c in preds], ignore_index=True)
    o, n = np.concatenate([preds[c][1] for c in preds]), np.concatenate([preds[c][2] for c in preds])
    dm, cc, sc = P.ci(d, n, o)
    pooled = dict(cell="B0+B2+B3", n=len(d), photo=P.mdsa(d.original_usd, o), named=P.mdsa(d.original_usd, n), change=sc)
    write("nrfinal", [f"# 5.24 nr finals: '{NR}' on B0 / B2 / B3 (dev choice, each scored once)", "",
                      md(rows_ + [pooled], ["cell", "n", "photo", "named", "change", "variant", "base", "grid", "share_in_catalog",
                                            "in_catalog", "not_in_catalog", "wq_alone", "xk_alone"]), "",
                      f"Reading (written before the run): change < 0 with CI < 0 on each cell. **Replicates: {reps}.**"],
          dict(rows=rows_, pooled=pooled, replicates=reps, choice=ch))


def nrdiag():
    """diagnostic (no gate): the named regime with E1 only (five non-Farfetch retailers), on B1. E2 is extra Farfetch
    observations, the same marketplace as our prices; if E1 alone gets most of the gain, the gain is not our items
    sitting inside his aggregates."""
    import experts3 as E
    import paradigms as P
    import proposal2 as Q
    T = nr_table("B1_with")
    te = T[T.part == "test"].reset_index(drop=True)
    y = te.original_usd.values
    pc = _photo_cols()
    e1 = [c for c in T.columns if c.startswith(("xk_e1_", "wq_e1_"))]
    T["xk_e1_est"] = np.where(np.isfinite(T.xk_e1_lv.values), T.xk_e1_lv.values, T.e2_im_q50.values)
    sc = {(b, gi): E.err(T, _z(T, pc + e1 + ["xk_e1_est"], dict(base=b, grid=gi)))
          for b in ["e2_im_q50", "im_q50", "wq_e1_p50", "wq_e1_p50+rs_q50", "xk_e1_est"] for gi in range(len(E.GRID))}
    b, gi = min(sc, key=sc.get)
    p0 = Q.px(_z(T, pc, Q.s1_cfg("B1_with", "photo")))
    p1 = Q.px(_z(T, pc + e1 + ["xk_e1_est"], dict(base=b, grid=gi)))
    q = P.choices()["qnr"]["choice"]
    p2 = Q.px(_z(T, pc + _gcols(T, NR_VARIANTS[q["variant"]]), dict(base=q["base"], grid=q["grid"])))
    inn = te.wq_e1_in.values > 0
    res = dict(photo=P.mdsa(y, p0), e1_only=P.mdsa(y, p1), e1_only_change=P.ci(te, p1, p0)[2], adopted_e1_e2=P.mdsa(y, p2),
               base=b, grid=gi, share_in_e1=round(float(inn.mean()), 3),
               in_e1=f"photo {P.mdsa(y[inn], p0[inn])} / E1 only {P.mdsa(y[inn], p1[inn])} / adopted {P.mdsa(y[inn], p2[inn])}")
    write("nrdiag", ["# 5.24 nrdiag: the named regime with E1 only (no Farfetch rows), B1 (diagnostic, no gate)", "",
                     json.dumps(res, indent=1)], res)


DEPLOY = Path(os.environ.get("SGN017_OUT", "/mnt/nvme0/sgn017_price")) / ("deploy_smoke" if SMOKE else "deploy")


NAMED_CELLS = ("B0_with", "B1_with", "B2_with", "B3_with")


def extstate():
    """Wai Han's external price data in the predictor's form -> deploy/state/ext.joblib; checked: sgnprice.ext_cols
    reproduces this study's xk / wq columns exactly on B1's test rows (same type medians)."""
    import joblib
    import proposal2 as Q
    import sgnprice as SP
    W = wq_env()
    X = xk_tables()
    ext, lam = {}, 4.0
    for s_, nm in (("E1", "e1"), ("E2", "e2"), ("E1+E2", "all")):
        t = X[s_]
        tm = t.groupby("type").l.median()
        r = t.assign(res=t.l - t.type.map(tm))
        gf = r.groupby("brand_family").res
        bf = gf.sum() / (gf.size() + lam)
        gft = r.groupby(["brand_family", "type"]).res
        n_ft = gft.size()
        lv = (gft.sum() + lam * bf.reindex(n_ft.index.get_level_values(0)).values) / (n_ft + lam)
        ext[f"xk_{nm}"] = dict(res_bt=lv, res_b=bf, nf=gf.size(), nft=n_ft, sd=gft.std())
    for nm, cat in W["cats"].items():
        ext[f"wq_{nm}"] = dict(index={b: i for i, b in enumerate(cat.brands)}, knots=np.asarray(cat.knots),
                               scale=np.asarray(cat.scale), levels=np.asarray(cat.levels))
    ext["keys"] = sorted(W["keys"])
    ext["source"] = dict(artifacts="huggingface.co/waihan/garment-pricing-artifacts @ 2846663 (specialists/catalog_E1E2.npz, "
                                   "catalog_E1.npz) and @ ecc09e1 (frozen/E1.parquet, E2.parquet)",
                         code="github.com/waihankan/garment-pricing-engine @ e7b0b26 (garment_upgrade.catalog)")
    (DEPLOY / "state").mkdir(parents=True, exist_ok=True)
    joblib.dump(ext, DEPLOY / "state" / "ext.joblib", compress=3)
    # parity on B1's test rows: the study's columns vs the predictor's function with the same type medians
    T = Q.merge_group(Q.merge_group(Q.s1_table("B1_with"), Q.gtable("B1_with", "sgxk", _xk_cols, ["xk"], allow_nan=XK_NAN), ["xk"]),
                      Q.gtable("B1_with", "sgwq", _wq_cols, ["wq"]), ["wq"])
    te = T[T.part == "test"].reset_index(drop=True)
    tr, _, _, _, _ = __import__("paradigms").rows("B1_with")
    _, _, tmed, _ = Q._levels(tr)
    st = type("S", (), {})()
    st.ext = ext
    o = SP.ext_cols(st, te.key.map(W["key"]).values, te.type.values, te.type.map(tmed).values)
    worst = {}
    for c in o.columns:
        a, b = o[c].values, te[c].values
        both = np.isfinite(a) & np.isfinite(b)
        assert (np.isfinite(a) == np.isfinite(b)).all(), c
        worst[c] = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
    assert max(worst.values()) < 1e-9, worst
    log(f"wrote {DEPLOY / 'state' / 'ext.joblib'}; parity with the study's columns on {len(te)} B1 test rows: max abs "
        f"{max(worst.values()):.1e} over {len(worst)} columns")


def named_rows():
    """the brand-held-out test rows of B0..B3 with the photo, xk and wq columns; fold = the cell's held-out fold."""
    out = []
    for k, cell in enumerate(NAMED_CELLS):
        T = nr_table(cell)
        te = T[T.part == "test"].copy()
        te["fold"] = k
        out.append(te)
    T = pd.concat(out, ignore_index=True)
    assert T.key.is_unique
    return T.reset_index(drop=True)


def combnamed():
    """the named-brand regime's point / q10 / q90 combiners and conformal tau, as deploy.combine does for the others:
    cross-fitted over the four held-out-brand cells (each cell's rows scored by combiners fitted on the other three),
    nested coverage; then fitted on all rows -> added to deploy/state/combine.joblib."""
    import joblib
    import deploy as D
    import experts3 as E
    import paradigms as P
    import sgnprice as SP
    ch = P.choices()["qnr"]
    assert ch["adopt"], ch
    c = ch["choice"]
    T = named_rows()
    cols = _photo_cols() + _gcols(T, NR_VARIANTS[c["variant"]])
    r = dict(cols=cols, base=c["base"], grid=c["grid"])
    y = T.original_usd.values
    inn = T.wq_all_in.values > 0
    zcv, cover, width = np.zeros(len(T)), np.zeros(len(T), bool), np.zeros(len(T))
    folds = sorted(T.fold.unique())
    for k in folds:
        mt, mp = T.fold.values != k, T.fold.values == k
        zcv[mp] = D._pred(D._fit_point(T, r, mt), T, r, mp)
        tau_k = D._tau(D._scores(T, r, mt))
        lo, hi = D._pred(D._fit_q(T, r, mt, 0.1), T, r, mp), D._pred(D._fit_q(T, r, mt, 0.9), T, r, mp)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        w = np.maximum(hi - lo, 1e-3)
        L, H = lo - tau_k * w, hi + tau_k * w
        cover[mp] = (T.z.values[mp] >= L) & (T.z.values[mp] <= H)
        width[mp] = H - L
        log(f"  [named] {NAMED_CELLS[k]}: MdSA {E.mdsa(y[mp], np.exp(E.clipz(zcv[mp])))} (in catalog "
            f"{E.mdsa(y[mp & inn], np.exp(E.clipz(zcv[mp & inn])))})  coverage {100 * cover[mp].mean():.1f}%")
    allm = np.ones(len(T), bool)
    tau = D._tau(D._scores(T, r, allm))
    model = dict(cols=cols, base=r["base"], grid=r["grid"], point=D._fit_point(T, r, allm), q10=D._fit_q(T, r, allm, 0.1),
                 q90=D._fit_q(T, r, allm, 0.9), tau=tau, trained_on="B0..B3 brand-held-out test rows (named_brand.named_rows)")
    path = DEPLOY / "state" / "combine.joblib"
    models = joblib.load(path)
    models[SP.NAMED] = model
    joblib.dump(models, path, compress=3)
    p = np.exp(E.clipz(zcv))
    ar = np.abs(np.log(p / y))
    res = dict(mdsa_pooled_in_catalog=E.mdsa(y[inn], p[inn]), mdsa_pooled_all=E.mdsa(y, p),
               **{f"{NAMED_CELLS[k]} in catalog": E.mdsa(y[(T.fold.values == k) & inn], p[(T.fold.values == k) & inn]) for k in folds},
               within_20=round(100 * float((ar[inn] <= np.log(1.2)).mean()), 1), within_50=round(100 * float((ar[inn] <= np.log(1.5)).mean()), 1),
               within_2x=round(100 * float((ar[inn] <= np.log(2)).mean()), 1), coverage_80=round(100 * float(cover[inn].mean()), 1),
               width_x=round(float(np.exp(np.median(width[inn]))), 2), tau=round(tau, 4), n=int(inn.sum()), n_all=len(T),
               config=dict(variant=c["variant"], base=c["base"], grid=c["grid"], n_cols=len(cols)))
    info = json.load(open(DEPLOY / "state" / "info.json"))
    info.setdefault("cv", {})[SP.NAMED] = res
    json.dump(info, open(DEPLOY / "state" / "info.json", "w"), indent=1)
    write("combnamed", [f"# 5.24 the deployable '{SP.NAMED}' regime: cross-fitted over B0..B3", "",
                        "Each held-out-brand cell's test rows scored by combiners fitted on the other three cells' test rows "
                        "(brands unseen by the stack's experts in every row); range tau nested. Figures are for brands in his "
                        "catalog (the predictor uses the regime only then).", "", json.dumps(res, indent=1)], res)

if __name__ == "__main__":
    for step in sys.argv[1:]:
        log("== step", step)
        globals()[step]()
