"""Freeze the two 5-fold splits over ALL paired items; the jacket prototype uses their jacket rows.

    python splits.py        # -> SPLITS.json, SPLITS.md

Split A (seen brands): StratifiedGroupKFold, groups = product_group_id (colourways together),
  strata = type x price decile x source.
Split B (held-out brands): whole brand_families bin-packed longest-first into the fold that keeps
  item count, type, price-decile and source counts most even across folds.
Both are fixed on disk so the with_logo and no_logo arms see identical items in every fold.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from sgn_masker import holdout

K, SEED = 5, 20261116


def split_a(it):
    dec = pd.qcut(it.z, 10, labels=False)
    strata = it.type + "|" + dec.astype(str) + "|" + it.source
    f = np.full(len(it), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=SEED)
                                .split(it, strata, it.product_group_id)):
        f[te] = k
    return f


def split_b(it):
    dec = pd.qcut(it.z, 10, labels=False)
    feats = pd.concat([pd.Series(1, index=it.index, name="n"),
                       pd.get_dummies(it.type, prefix="t"),
                       pd.get_dummies(dec, prefix="d"),
                       pd.get_dummies(it.source, prefix="s")], axis=1).astype(float)
    B = feats.groupby(it.brand_family).sum()
    tot = B.sum(0).values
    w = np.ones(B.shape[1])
    w[0] = 4.0                                            # fold size matters most
    fold_sum = np.zeros((K, B.shape[1]))
    assign = {}
    order = B.sort_values("n", ascending=False)
    rng = np.random.default_rng(SEED)
    for brand, v in zip(order.index, order.values):
        best, best_cost = None, None
        for k in rng.permutation(K):                      # random tie-break among equal folds
            trial = fold_sum.copy()
            trial[k] += v
            cost = float((w * (trial / tot).var(0)).sum())
            if best_cost is None or cost < best_cost:
                best, best_cost = k, cost
        fold_sum[best] += v
        assign[brand] = best
    return it.brand_family.map(assign).values


def describe(it, col):
    rows = []
    for k in range(K):
        g = it[it[col] == k]
        j = g[g.type == "jacket"]
        rows.append(f"| {k} | {len(g):,} | {len(g) / len(it):.1%} | ${np.exp(g.z.median()):,.0f} | "
                    f"{(g.source == 'us2026').mean():.1%} | {len(j):,} | ${np.exp(j.z.median()):,.0f} | "
                    f"{(j.source == 'us2026').mean():.1%} | {g.brand_family.nunique():,} |")
    return ("| fold | items | share | median $ | US share | jackets | jacket median $ | jacket US share "
            "| brand families |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(rows))


def main():
    it = pd.read_parquet(C.ITEMS).merge(pd.read_parquet(C.GROUPS)[["key", "product_group_id"]])
    holdout.assert_clean(it.sku, "SGN-017 splits")
    it["A"] = split_a(it)
    it["B"] = split_b(it)
    assert (it.A >= 0).all() and it.B.notna().all()

    # measured, not assumed
    a_leak = it.groupby("product_group_id").A.nunique().max()
    b_leak = it.groupby("brand_family").B.nunique().max()
    b_grp = it.groupby("product_group_id").B.nunique().max()
    assert a_leak == 1 and b_leak == 1 and b_grp == 1, (a_leak, b_leak, b_grp)

    json.dump(dict(seed=SEED, k=K, n=len(it), keys=it.key.tolist(), A=it.A.astype(int).tolist(),
                   B=it.B.astype(int).tolist()), open(C.SPLITS, "w"))
    g = pd.read_parquet(C.GROUPS)
    md = f"""# SGN-017 splits (frozen {pd.Timestamp.today().date()}; built by `splits.py`, seed {SEED})

Items: **{len(it):,}** paired items (both `with_logo` and `no_logo`), from `items.parquet`:
`flatlay_by_type/manifest.csv` minus 1,315 logo-only items (quarantined as a stress set), minus
12 HOLDOUT_150 SKUs (`sgn_masker.holdout.assert_clean` passes), minus 3 suspect listings
(us2026 13508532 Nike furry track trousers $26,000; 29130391 / 29131782 Callipygian $17 / $18).

Product groups: {it.product_group_id.nunique():,} (`groups.py build --tau 1.01`: same brand family +
type + title without brand and colour words). The visual near-duplicate link was **rejected**: on
`qa_dedup_bands_jacket.jpg` even pairs at grayscale-CLS cosine >= 0.97 are mostly different products
of the same brand and type (two different blazers, two different puffers), so a union over them would
chain into mega-groups. Split B (whole brands held out) is unaffected by this choice. Items in groups of 2+:
{int((g.group_size > 1).sum()):,}. Brand families: {it.brand_family.nunique():,}
(from {it.brand.nunique():,} raw brand strings; audit in `brand_family_audit.csv`).

Checks (measured): product groups spanning >1 fold in A: **{int((it.groupby('product_group_id').A.nunique() > 1).sum())}**;
brand families spanning >1 fold in B: **{int((it.groupby('brand_family').B.nunique() > 1).sum())}**;
product groups spanning >1 fold in B: **{int((it.groupby('product_group_id').B.nunique() > 1).sum())}**.

## Split A: seen brands, colourways grouped

{describe(it, 'A')}

## Split B: held-out brand families

{describe(it, 'B')}

Prototype: jacket rows of fold 0 are the test set; the other folds' jacket rows train.
"""
    (C.HERE / "SPLITS.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
