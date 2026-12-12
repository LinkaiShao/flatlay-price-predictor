"""Empirical retail-price CDFs. This module does not import image or brand models."""

from functools import lru_cache
from typing import Mapping, TypedDict

import numpy as np
import pandas as pd

from .common import CATEGORIES, LEVELS, artifact_root, read_json


def groups(df, fields):
    return {k: np.sort(g.log_usd.to_numpy()) for k, g in df.groupby(fields, sort=False)}


class PriceEngine:
    def __init__(self, pool, shrinkage, genealogy=True):
        root = artifact_root("valuation")
        pools = ["E1"] if pool == "E1" else ["E1", "E2"]
        d = pd.concat(
            [
                pd.read_parquet(
                    root / "frozen" / (p + ".parquet"),
                    columns=["brand", "category", "full_retail_usd"],
                )
                for p in pools
            ],
            ignore_index=True,
        )
        m = pd.read_csv(root / "frozen/brand_families.csv", keep_default_na=False)
        self.parents = dict(
            zip(
                m.loc[m.reviewed_house, "canonical_brand"],
                m.loc[m.reviewed_house, "family"],
            )
        )
        self.lam = shrinkage
        self.genealogy = genealogy
        d["log_usd"] = np.log(d.full_retail_usd)
        d["house"] = d.brand.map(self.parents)
        self.axis = np.unique(d.log_usd)
        self.cat = groups(d, "category")
        self.br = groups(d, "brand")
        self.cell = groups(d, ["brand", "category"])
        self.parent = {}
        for b, h in self.parents.items():
            if h != b:
                vals = d.loc[
                    (d.house.eq(h) | d.brand.eq(h)) & ~d.brand.eq(b), "log_usd"
                ].to_numpy()
                if len(vals):
                    self.parent[b] = np.sort(vals)

    def components(self, b, c):
        result = [(self.cat[c], 1.0)]
        levels = [
            self.parent.get(b) if self.genealogy else None,
            self.br.get(b),
            self.cell.get((b, c)),
        ]
        for arr in levels:
            if arr is None:
                continue
            f = len(arr) / (len(arr) + self.lam)
            result = [(v, w * (1 - f)) for v, w in result] + [(arr, f)]
        return result

    def cdf(self, b, c, x, side="right"):
        return sum(
            w * np.searchsorted(a, x, side=side) / len(a)
            for a, w in self.components(b, c)
        )

    def quant(self, b, c, q):
        q = np.asarray(q)
        lo = np.zeros(q.shape, dtype=int)
        hi = np.full(q.shape, len(self.axis) - 1)
        while np.any(lo < hi):
            mid = (lo + hi) // 2
            left = self.cdf(b, c, self.axis[mid]) >= q - 2e-14
            hi = np.where(left, mid, hi)
            lo = np.where(left, lo, mid + 1)
        return self.axis[lo]

    def single_mix(self, probs, c, levels=LEVELS, fixed_generic=False):
        # Only evaluate the CDF at the binary-search knots needed for this one photo.
        lo = np.zeros(len(levels), int)
        hi = np.full(len(levels), len(self.axis) - 1)
        active = {
            b: p
            for b, p in probs.items()
            if b in self.br or (self.genealogy and b in self.parent)
        }
        while np.any(lo < hi):
            mid = (lo + hi) // 2
            x = self.axis[mid]
            p = (1 - sum(active.values())) * self.cdf("", c, x)
            for b, w in active.items():
                p += w * self.cdf(b, c, x)
            if fixed_generic:
                p += (1 - sum(probs.values())) * (
                    (x >= self.quant("", c, 0.5)).astype(float) - self.cdf("", c, x)
                )
            left = p >= levels - 2e-14
            hi = np.where(left, mid, hi)
            lo = np.where(left, lo, mid + 1)
        return self.axis[lo]


@lru_cache(maxsize=1)
def _engine():
    lock = read_json("price_lock.json")
    p = lock["pool"]
    return PriceEngine(p, lock["lambda"][p])


class BrandProbabilities(TypedDict):
    probabilities: Mapping[str, float]
    p_known: float


class PriceQuantiles(TypedDict):
    log_usd: dict[str, float]
    usd: dict[str, float]


def predict_price_quantiles(
    brand_or_probs: str | Mapping[str, float] | BrandProbabilities, category: str
) -> PriceQuantiles:
    """Return p10, p25, p50, p75 and p90 in natural-log USD and USD.

    A canonical label uses its catalog distribution with verified-house shrinkage.
    An unsupported label uses the category distribution. Pass joint brand masses
    or a recognition result to invert their weighted CDF. Residual mass uses
    the category distribution. Invalid categories or probabilities raise ValueError.
    """
    e = _engine()
    if category not in CATEGORIES:
        raise ValueError("Unsupported garment category")
    if isinstance(brand_or_probs, str):
        q = e.quant(brand_or_probs, category, LEVELS)
    else:
        if "probabilities" in brand_or_probs:
            p = brand_or_probs["probabilities"]
            pk = brand_or_probs["p_known"]
        else:
            p = {k: v for k, v in brand_or_probs.items() if k != "unknown"}
            pk = (
                1 - brand_or_probs["unknown"]
                if "unknown" in brand_or_probs
                else sum(p.values())
            )
        if not (
            -1e-12 <= pk <= 1 + 1e-12
            and np.isclose(sum(p.values()), pk, atol=1e-10, rtol=1e-10)
            and all(np.isfinite(v) and v >= 0 for v in p.values())
        ):
            raise ValueError(
                "Expected joint known-brand probabilities summing to p_known"
            )
        q = e.single_mix(p, category)
    keys = ["p10", "p25", "p50", "p75", "p90"]
    return dict(
        log_usd=dict(zip(keys, map(float, q))),
        usd=dict(zip(keys, map(float, np.exp(q)))),
    )
