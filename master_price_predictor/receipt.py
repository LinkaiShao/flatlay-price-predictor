"""Math receipts for the flat-lay price predictor (sgnprice.py).

A receipt splits one prediction into dollar amounts that add up exactly to the predicted price:

    start  = the typical price of the garment type (median list price of that type in the training data)
    lines  = how many dollars each factor moved the price up or down
    total  = start + sum(lines) = the predicted price, to the cent

How the lines are computed (all in log price, where the model works, so every step is exact):

    ln price = base column + f(columns)                       f = the regime's boosted-tree combiner
    f(columns) = E[f] + sum_j SHAP_j                          exact TreeSHAP (path-dependent), per column
    base column = start + (anchor - start) + (base - anchor)  anchor = the brand's level:
        photo + brand: ft_est, the given brand's usual price for this type (training items + Farfetch listings)
        photo:         bv_exp_est, the usual price for this type of the brand the photo looks like
                       (brand classifier's probabilities x each brand's level)

Each column's SHAP value goes to one factor (FACTORS); (anchor - start) goes to the brand factor; (base - anchor)
plus E[f] goes to the garment factor. A factor's log contribution c_i is exact; its multiplier exp(c_i) is exact
(price = start x product of multipliers). Dollars are not additive in log space, so a factor's dollars are its Shapley
share of start x exp(sum c): order-free, each factor's dollars have the sign of its c_i, and they sum to
price - start exactly. Cents are rounded so that the lines still add up to the printed total.

Logo tax: the same photo with its logos grayed out, through the same regime: tax = price(original) - price(grayed).
It is split by factor as the dollar Shapley shares of each factor's change in log contribution, starting from the
grayed price, so a factor that did not move gets $0 and the parts sum to the tax to the cent.

Visual tags: 36 cut / material / decoration tags (gap.py P5 keyword list) from a linear probe on the same image
features. They describe the garment; they are NOT separate inputs to the price, so they have no dollar line.
"""
from __future__ import annotations

import json
import os
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

import sgnprice as SP

RECEIPT_VERSION = "1.0"

# column prefix -> factor; *_base columns (type medians, constant per type) and E[f] go to the garment factor
FACTORS = {
    "photo + brand": [
        ("brand_price_history", ("nm_", "tb_", "ft_", "tx_"),
         "The brand's usual price for a {type}: {brand}"),
        ("listed_line", ("ln_",),
         "The line it is listed under: {line}"),
        ("garment_vs_brand", ("im_", "rs_", "lt_", "lp_", "bc_", "e2_"),
         "This garment compared with the brand's usual {type}: what the photo shows (cut, fabric, details, finish)"),
        ("brand_signals_in_photo", ("bv_", "bb_", "zo_", "zos_"),
         "What the photo itself says about the brand (logo, house style)"),
    ],
    "photo": [
        ("brand_recognised_from_photo", ("bv_", "bb_", "zo_", "zos_"),
         "The brand the photo looks like ({guess}, {guess_p:.0%} sure) and that brand's usual price for a {type}"),
        ("garment_vs_brand", ("im_", "rs_", "lt_", "lp_", "bc_", "e2_"),
         "This garment compared with that brand's usual {type}: what the photo shows (cut, fabric, details, finish)"),
    ],
}
FACTORS[SP.NAMED] = [   # a named brand without price history here, priced with Wai Han's external catalogs (5.24)
    ("brand_price_other_shops", ("xk_", "wq_"),
     "Other shops' prices for a {brand} {type} (Wai Han's external price catalogs)"),
    ("garment_vs_brand", ("im_", "rs_", "lt_", "lp_", "e2_"),
     "This garment compared with the brand's usual {type} at other shops: what the photo shows (cut, fabric, details, finish)"),
    ("brand_signals_in_photo", ("bv_", "bb_", "zo_", "zos_"),
     "What the photo itself says about the brand (logo, house style)"),
]
ANCHOR = {"photo + brand": ("ft_est", "brand_price_history"), "photo": ("bv_exp_est", "brand_recognised_from_photo"),
          SP.NAMED: ("xk_est", "brand_price_other_shops")}
MODEL_REPO = "linsha1/flatlay-price-predictor"
GARMENT = "garment_vs_brand"

MEANING = {   # for the per-column detail (fact-checking), by prefix then suffix
    "im": "photo price head", "rs": "photo head: price vs the brand's own level", "lt": "photo head: price vs the price-table level",
    "lp": "photo head: position in the brand's lineup", "bv": "brand classifier", "bb": "rare-brand recogniser",
    "zo": "brand name read from the photo (open vocabulary)", "zos": "brand name read from the photo (open vocabulary)",
    "nm": "brand prior from training prices", "tb": "brand prior from Farfetch listings", "ft": "brand prior, training + listings",
    "tx": "brand-name text prior", "bc": "brand-context head (photo + the brand's other items)", "ln": "listed-line prior",
    "e2": "photo head also trained on extra products",
    "xk": "other shops' price level for the brand x type (Wai Han's E1 / E2 tables)",
    "wq": "other shops' price quantiles for the brand x type (Wai Han's calibrated catalog)",
}


def factor_of(col: str, regime: str) -> str:
    if col.endswith("_base"):
        return GARMENT
    for name, prefixes, _ in FACTORS[regime]:
        if col.startswith(prefixes):
            return name
    raise KeyError(f"column {col!r} has no factor in regime {regime!r}")


def dollar_shapley(p0: float, c: np.ndarray) -> np.ndarray:
    """Shapley split of p0 * (exp(sum c) - 1) over the factors of g(S) = p0 * exp(sum_{i in S} c_i)."""
    k = len(c)
    out = np.zeros(k)
    for i in range(k):
        rest = [j for j in range(k) if j != i]
        for r in range(k):
            w = factorial(r) * factorial(k - r - 1) / factorial(k)
            for S in combinations(rest, r):
                out[i] += w * p0 * np.exp(sum(c[j] for j in S)) * np.expm1(c[i])
    return out


def to_cents(parts: np.ndarray, total_cents: int) -> np.ndarray:
    """round dollars to cents so that they sum to total_cents: nearest cent, then the residual cent(s) to the parts
    rounded furthest in the other direction."""
    raw = np.asarray(parts, float) * 100
    ct = np.round(raw).astype(np.int64)
    diff = int(total_cents - ct.sum())
    if diff:
        order = np.argsort(-(raw - ct)) if diff > 0 else np.argsort(raw - ct)
        for k in range(abs(diff)):
            ct[order[k % len(ct)]] += 1 if diff > 0 else -1
    assert ct.sum() == total_cents
    return ct


class Explainer:
    """exact TreeSHAP for each regime's point combiner (shap.TreeExplainer, path-dependent)."""

    def __init__(self, st):
        import shap
        self.st = st
        self.ex = {reg: shap.TreeExplainer(st.combine[reg]["point"]) for reg in SP.REGIMES if reg in st.combine}

    def explain(self, T: pd.DataFrame, regime: str) -> dict:
        c = self.st.combine[regime]
        X = T[c["cols"]].values
        ex = self.ex[regime]
        phi = ex.shap_values(X, check_additivity=True)
        e0 = float(np.ravel(ex.expected_value)[0])
        base = sum(T[b].values for b in c["base"].split("+"))
        z, lo, hi = SP.combine_predict(self.st, T, regime)
        assert np.allclose(base + e0 + phi.sum(1), z, atol=1e-9)
        return dict(z=z, lo=lo, hi=hi, phi=pd.DataFrame(phi, columns=c["cols"], index=T.index), e0=e0, base=base)


def _math(T, i, ex, regime, type_, labels):
    """one item's factor lines in log price -> start, factors (name, label, c), z (clipped as the predictor prints it)."""
    start = float(T.nm_base.values[i])                       # ln median price of the type in the training data
    anchor_col, anchor_factor = ANCHOR[regime]
    anchor = float(T[anchor_col].values[i])
    c = {name: 0.0 for name, _, _ in FACTORS[regime]}
    for col, v in ex["phi"].iloc[i].items():
        c[factor_of(col, regime)] += float(v)
    c[anchor_factor] += anchor - start
    c[GARMENT] += float(ex["base"][i]) - anchor + ex["e0"]
    z = float(ex["z"][i])
    zc = float(SP.clipz(z))
    assert abs(start + sum(c.values()) - z) < 1e-9
    factors = [(name, tmpl.format(**labels), c[name]) for name, _, tmpl in FACTORS[regime]]
    if zc != z:
        factors.append(("clipped_to_model_range", "Clipped to the model's price range", zc - z))
    return start, factors, zc


def _lines(start, factors, zc):
    p0, p = float(np.exp(start)), float(np.exp(zc))
    start_c, total_c = int(round(p0 * 100)), int(round(p * 100))
    cs = np.array([f[2] for f in factors])
    cents = to_cents(dollar_shapley(p0, cs), total_c - start_c)
    lines = [dict(factor=n, label=lab, usd=round(int(ct) / 100, 2), multiplier=round(float(np.exp(cl)), 4), log=round(float(cl), 5))
             for (n, lab, cl), ct in zip(factors, cents)]
    return start_c, total_c, lines


def _top_columns(ex, i, T, k=8):
    s = ex["phi"].iloc[i]
    out = []
    for col in s.abs().sort_values(ascending=False).index[:k]:
        out.append(dict(column=col, meaning=MEANING.get(col.split("_")[0], ""), value=round(float(T[col].values[i]), 4),
                        shap_log=round(float(s[col]), 5)))
    return out


class Tagger:
    """36 visual tags: linear probe on the standardised stack features, Platt-calibrated, per-tag threshold."""

    def __init__(self, root):
        from safetensors.numpy import load_file
        self.meta = json.load(open(os.path.join(root, "tags.json")))
        self.W = load_file(os.path.join(root, "tags.safetensors"))
        self.names = [t["tag"] for t in self.meta["tags"]]

    def probs(self, X: np.ndarray) -> np.ndarray:
        s = X.astype(np.float32) @ self.W["weight"].T.astype(np.float32) + self.W["bias"].astype(np.float32)
        a = np.array([t["platt"][0] for t in self.meta["tags"]])
        b = np.array([t["platt"][1] for t in self.meta["tags"]])
        return 1 / (1 + np.exp(-(a * s + b)))

    def fired(self, p_row: np.ndarray, tier: str = "threshold") -> list:
        """tier "threshold": out-of-fold title precision >= 80%; "threshold_possible": >= 50% (and below the first)."""
        out = []
        for t, p in zip(self.meta["tags"], p_row):
            main = t["threshold"] if t["threshold"] is not None else np.inf
            lo = t[tier] if t[tier] is not None else np.inf
            if p >= lo and (tier == "threshold" or p < main):
                out.append(dict(tag=t["tag"], group=t["group"], p=round(float(p), 3)))
        return sorted(out, key=lambda d: -d["p"])


def line_labels(type_, brand_given, family, line):
    brand = brand_given if isinstance(brand_given, str) and brand_given.strip() else (family or "")
    if line and family and line == family:
        line = f"the main {brand} line"
    return dict(type=type_, brand=brand, line=line or "")


def build(st, explainer, T_with, items, regimes, labels, T_no=None, tag_probs=None, tagger=None, extra=None):
    """receipts for rows of T_with (columns of the original photos); T_no: the same items with logos grayed (or None
    per row via a NaN-free frame only for rows that have one); tag_probs: [n, 36] calibrated tag probabilities."""
    out = []
    by_reg = {reg: np.flatnonzero(np.asarray(regimes) == reg) for reg in SP.REGIMES}
    exw = {reg: explainer.explain(T_with.iloc[ix].reset_index(drop=True), reg) for reg, ix in by_reg.items() if len(ix)}
    exn = ({reg: explainer.explain(T_no.iloc[ix].reset_index(drop=True), reg) for reg, ix in by_reg.items() if len(ix)}
           if T_no is not None else {})
    pos = {i: (reg, j) for reg, ix in by_reg.items() for j, i in enumerate(ix)}
    for i in range(len(T_with)):
        reg, j = pos[i]
        Tw = T_with.iloc[by_reg[reg]].reset_index(drop=True)
        lab = dict(labels[i], guess=T_with.guess_family.values[i], guess_p=float(T_with.bv_p1.values[i]))
        start, factors, zc = _math(Tw, j, exw[reg], reg, items.type.values[i], lab)
        start_c, total_c, lines = _lines(start, factors, zc)
        lo, hi = float(np.exp(exw[reg]["lo"][j])), float(np.exp(exw[reg]["hi"][j]))
        r = dict(
            receipt_version=RECEIPT_VERSION, regime=reg,
            price=dict(predicted_usd=total_c / 100, range_80_usd=[round(lo, 2), round(hi, 2)]),
            math=dict(start=dict(label=f"Typical {items.type.values[i]}: the median list price of that garment type in the "
                                       f"training data", usd=start_c / 100),
                      lines=lines, total_usd=total_c / 100,
                      check="%.2f + (%s) = %.2f" % (start_c / 100, " + ".join("%.2f" % ln["usd"] for ln in lines), total_c / 100)),
            brand_from_photo=dict(guess=lab["guess"], p=round(lab["guess_p"], 3)),
        )
        if T_no is not None and extra is not None and extra[i].get("logo_grayed"):
            Tn = T_no.iloc[by_reg[reg]].reset_index(drop=True)
            lab_n = dict(labels[i], guess=T_no.guess_family.values[i], guess_p=float(T_no.bv_p1.values[i]))
            s_n, f_n, zc_n = _math(Tn, j, exn[reg], reg, items.type.values[i], lab_n)
            s_cn, t_cn, l_n = _lines(s_n, f_n, zc_n)
            assert s_cn == start_c
            # each factor's change in log contribution, original minus grayed; its dollars are its Shapley share of
            # the move from the grayed price to the original price (a factor that did not move gets $0)
            cw, cn = {n: c for n, _, c in factors}, {n: c for n, _, c in f_n}
            names = list(dict.fromkeys(list(cw) + list(cn)))
            dc = np.array([cw.get(n, 0.0) - cn.get(n, 0.0) for n in names])
            tax_c = total_c - t_cn
            cents = to_cents(dollar_shapley(t_cn / 100, dc), tax_c)
            by = {n: round(int(ct) / 100, 2) for n, ct in zip(names, cents)}
            r["logo_tax"] = dict(
                applicable=True, usd=tax_c / 100, pct_of_price=round(100 * tax_c / total_c, 2),
                price_with_logo_usd=total_c / 100, price_logo_grayed_usd=t_cn / 100, by_factor_usd=by,
                logo_grayed_run=dict(brand_from_photo=dict(guess=lab_n["guess"], p=round(lab_n["guess_p"], 3)),
                                     lines_usd={x["factor"]: x["usd"] for x in l_n}),
                meaning="price of the original photo minus the price of the same photo with its logos grayed out, "
                        "same inputs otherwise")
        elif T_no is not None:
            r["logo_tax"] = dict(applicable=False, usd=0.0, meaning="no logo was found to gray out in this photo")
        else:
            r["logo_tax"] = dict(applicable=False, usd=0.0, meaning="no logo-grayed photo was given, so no logo tax")
        if tag_probs is not None and tagger is not None:
            r["visual_tags"] = tagger.fired(tag_probs[i])
            r["possible_tags"] = tagger.fired(tag_probs[i], "threshold_possible")
        r["detail"] = dict(base_column=st.combine[reg]["base"], anchor_column=ANCHOR[reg][0],
                           combiner_average_correction_log=round(exw[reg]["e0"], 5), shap_top_columns=_top_columns(exw[reg], j, Tw))
        out.append(r)
    return out


def receipts(predictor, images, garment_types, brands=None, logo_grayed_images=None, tagger=None, narrator=None):
    """Receipts for new photos through the published predictor. logo_grayed_images: the same photos with logos
    grayed out (None, or None per photo, to skip the logo tax). narrator: a narrate.Narrator (Jintong Hou's verified
    narrator) -> each receipt gets "narration", the checked explanation of that receipt."""
    st = predictor.st
    n = len(images)
    brands = list(brands) if brands is not None else [None] * n
    types = [garment_types] * n if isinstance(garment_types, str) else list(garment_types)
    res = [predictor.resolve_brand(b) for b in brands]
    items = pd.DataFrame(dict(type=types, brand_family=pd.Series([r[0] for r in res], dtype=object),
                              brand_norm=pd.Series([r[1] for r in res], dtype=object), source="sg2023"))
    prep = [SP.prepare(im) for im in images]
    fw = predictor.backbones.features(prep)
    Tw = SP.columns(st, fw, items, predictor.device)
    lg = list(logo_grayed_images) if logo_grayed_images is not None else [None] * n
    have = [g is not None for g in lg]
    Tn = None
    if any(have):
        # the grayed copy reuses the original's crop box, as the training pipeline did (harmonize.py)
        fn = predictor.backbones.features([SP.prepare(g, ref=pr) if g is not None else pr for g, pr in zip(lg, prep)])
        Tn = SP.columns(st, fn, items, predictor.device)
    regimes = predictor.regimes(Tw, brands, items)
    if Tn is not None:
        assert (predictor.regimes(Tn, brands, items) == regimes).all()
    labels = [line_labels(t, b, fam, line) for t, b, (fam, line) in zip(types, brands, res)]
    tag_p = tagger.probs(SP.standardise(fw, SP.SG_FILES, st.mu, st.sd)) if tagger is not None else None
    out = build(st, Explainer(st), Tw, items, regimes, labels, T_no=Tn, tag_probs=tag_p, tagger=tagger,
                extra=[dict(logo_grayed=h) for h in have])
    for i, (r, b, (fam, line), h) in enumerate(zip(out, brands, res, have)):
        r["model"] = dict(repo=MODEL_REPO, version=SP.__version__, regime=r["regime"],
                          source=os.path.basename(os.path.normpath(predictor.root)))
        r["inputs"] = dict(garment_type=r["math"]["start"]["label"].split(":")[0].replace("Typical ", ""), brand_given=b,
                           brand_family=fam, listed_line=line, other_shops_brand_key=Tw.ext_key.values[i] or None)
        if not h:
            r["logo_tax"] = dict(applicable=False, usd=0.0, meaning="no logo-grayed photo was given, so no logo tax")
        r["notes"] = predictor.notes(b, r["regime"])
    if narrator is not None:
        from narrate import reader_photo
        notes = narrator.explain(out, [reader_photo(r, im, g) for r, im, g in zip(out, images, lg)])
        for r, nt in zip(out, notes):
            r["narration"] = dict(text=nt["note"], visual_details=nt["visual"],
                                  by="Jintong Hou's garment-price narrator (verified against this receipt)")
    return out
