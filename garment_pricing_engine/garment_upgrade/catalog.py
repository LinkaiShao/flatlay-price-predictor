"""Frozen external price distributions on a shared log-price quantile grid."""

import numpy as np
from .common import asset

CATEGORIES = ("dress", "jacket", "pants", "shirt", "shorts")
LEVELS = np.linspace(0, 1, 101)


class Catalog:
    """Use an empty or unrepresented brand key for the category-only distribution."""

    levels = LEVELS

    def __init__(self, brands, knots, scale=1.0):
        self.brands = tuple(brands)
        self._index = {b: i for i, b in enumerate(self.brands)}
        self.knots = knots
        self.scale = np.broadcast_to(np.asarray(scale, dtype=float), knots.shape[:2])
        assert self.brands[0] == ""
        assert knots.shape == (len(brands), len(CATEGORIES), len(self.levels))
        assert (
            (self.scale > 0).all()
            and np.isfinite(self.scale).all()
            and np.isfinite(knots).all()
        )
        assert np.all(np.diff(knots, axis=-1) >= -1e-12)

    @classmethod
    def load(cls, pool="E1+E2"):
        if pool not in {"E1", "E1+E2"}:
            raise ValueError(f"Unsupported catalog: {pool}")
        with np.load(
            asset(f"catalog_{pool.replace('+', '')}.npz"), allow_pickle=False
        ) as data:
            return cls(data["brands"].tolist(), data["knots"], data["scale"])

    def bank(self, brands, category, calibrated=True):
        """Rows align exactly with the supplied brand list, including duplicate or absent keys."""
        idx = np.fromiter(
            (self._index.get(b, 0) for b in brands), int, count=len(brands)
        )
        col = CATEGORIES.index(category)
        q = self.knots[idx, col]
        if calibrated:
            median = q[:, 50:51]
            q = median + self.scale[idx, col, None] * (q - median)
        return q

    def quant(self, brand, category, levels, calibrated=True):
        return np.interp(
            levels, self.levels, self.bank([brand], category, calibrated)[0]
        )

    def grouped_quant(self, brands, cats, levels, calibrated=True):
        cats = np.asarray(cats)
        brands = np.asarray(brands)
        levels = np.asarray(levels)
        result = np.empty((len(brands), len(levels)))
        for cat in np.unique(cats):
            selected = cats == cat
            u, inv = np.unique(brands[selected], return_inverse=True)
            q = self.bank(u, cat, calibrated)
            result[selected] = np.array(
                [np.interp(levels, self.levels, row) for row in q]
            )[inv]
        return result
