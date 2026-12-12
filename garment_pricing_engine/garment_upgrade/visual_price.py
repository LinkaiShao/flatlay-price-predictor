"""Masked-image pricing. The point price is the median of the full predictive mixture."""

import numpy as np

from .common import CATEGORIES, LEVELS, asset, unit


KNOTS = np.linspace(0, 1, 101)


def category_ids(categories):
    return np.array([CATEGORIES.index(c) for c in categories], dtype=int)


class KnownMixture:
    """Evaluate a weighted mixture of continuous linear quantiles, including any atoms.

    With a shared image shift the order of the known-component breakpoints is fixed.
    Cache interval IDs on their union. Each CDF query then needs only interpolation,
    one dot product over the brand masses, and the separate unknown-component CDF.
    """

    def __init__(self, bank, levels, indexed=True):
        curves, group = np.unique(
            np.asarray(bank, dtype=np.float64), axis=0, return_inverse=True
        )
        self.n_labels = len(group)
        self.order = np.argsort(group, kind="stable")
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(group[self.order]))]
        self.axis = np.unique(curves)
        levels = np.asarray(levels, dtype=np.float64)
        assert len(levels) <= 254 and levels[0] == 0 and levels[-1] == 1
        assert np.all(np.diff(curves, axis=1) >= -1e-12)
        self.interval = None
        self.curves = curves
        if indexed:
            self.interval = np.zeros((len(self.axis) + 1, len(curves)), np.uint8)
            for i, curve in enumerate(curves):
                self.interval[1:, i] = np.searchsorted(curve, self.axis, side="right")
        span = np.diff(curves)
        slopes = np.divide(
            np.diff(levels)[None, :], span, out=np.zeros_like(span), where=span > 0
        )
        pad = np.zeros((len(curves), 1))
        self.left = np.column_stack([pad, curves]).ravel()
        self.slope = np.column_stack([pad, slopes, pad]).ravel()
        self.prob = np.r_[0.0, levels]
        self.offset = (len(levels) + 1) * np.arange(len(curves), dtype=np.int32)

    def _intervals(self, x):
        if self.interval is not None:
            return self.interval[np.searchsorted(self.axis, x, side="right")]
        # Small batches can search each brand's curve directly, avoiding a large temporary index.
        count = self.curves.shape[1]
        lo = np.zeros((*x.shape, len(self.curves)), dtype=np.int32)
        hi = np.full_like(lo, count)
        offset = np.arange(len(self.curves), dtype=np.int32) * count
        for _ in range(count.bit_length()):
            mid = (lo + hi) // 2
            val = self.curves.ravel()[offset + np.minimum(mid, count - 1)]
            step = (lo < hi) & (val <= x[..., None])
            hi = np.where(step, hi, mid)
            lo = np.where(step, mid + 1, lo)
        return lo

    def inverse(
        self, weights, known_shift, generic_offset, generic, generic_levels, targets
    ):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape[1] != self.n_labels:
            raise ValueError("Brand probability columns must match classes")
        if (
            np.any(~np.isfinite(weights))
            or np.any(weights < 0)
            or np.any(weights.sum(1) > 1 + 1e-8)
        ):
            raise ValueError(
                "Expected nonnegative finite joint probabilities with sum at most one"
            )
        grouped = np.add.reduceat(weights[:, self.order], self.starts, axis=1)
        residual = np.maximum(0.0, 1.0 - weights.sum(1))
        out = np.empty((len(weights), len(targets)), dtype=np.float64)
        for start in range(0, len(out), 24):
            sl = slice(start, start + 24)
            # Coordinates relative to the common known-brand shift of this image.
            d = (generic_offset[sl] - known_shift[sl])[:, None]
            lo = np.broadcast_to(
                np.minimum(self.axis[0], generic[0] + d), out[sl].shape
            ).copy()
            hi = np.broadcast_to(
                np.maximum(self.axis[-1], generic[-1] + d), out[sl].shape
            ).copy()
            for _ in range(34):
                x = (lo + hi) / 2.0
                j = self._intervals(x)
                k = j.astype(np.int32) + self.offset
                cdf = self.prob[j] + (x[..., None] - self.left[k]) * self.slope[k]
                mass = np.einsum("bqk,bk->bq", cdf, grouped[sl], optimize=False)
                mass += residual[sl, None] * np.interp(
                    x - d, generic, generic_levels, left=0.0, right=1.0
                )
                upper = mass >= targets
                hi = np.where(upper, x, hi)
                lo = np.where(upper, lo, x)
            out[sl] = hi + known_shift[sl, None]
        return out


class VisualPricing:
    def __init__(self, arrays):
        self.__dict__.update(arrays)
        self.offset_row = {
            brand: j for j, brand in enumerate(self.train_brands.tolist())
        }

    @classmethod
    def load(cls):
        with np.load(asset("visual_price/384_final.npz"), allow_pickle=False) as saved:
            return cls(dict(saved))

    def inputs(self, masked, categories):
        """Image-only unknown center and scalar design score in natural-log USD."""
        x = unit(np.atleast_2d(masked).astype(np.float64))
        ids = category_ids(categories)
        # A fixed feature-axis reduction gives each photo the same score in every batch.
        return (
            np.einsum("ij,j->i", x, self.fallback_w, optimize=False)
            + self.fallback_bias[ids],
            np.einsum("ij,j->i", x, self.within_w, optimize=False),
        )

    def known_bank(self, catalog, labels, category, within):
        knots = catalog.bank(labels, category)
        if not within:
            return knots
        med = knots[:, np.searchsorted(catalog.levels, 0.5)]
        ids = [self.offset_row.get(b, len(self.train_brands)) for b in labels]
        offsets = self.brand_center[ids, CATEGORIES.index(category)]
        return (
            med[:, None]
            + self.spread * (knots - med[:, None])
            - self.gain * offsets[:, None]
        )

    def predict(
        self,
        masked,
        categories,
        joint,
        classes,
        catalog,
        *,
        visual_fallback=True,
        within=True,
    ):
        """Invert the complete distribution; return p10/p25/p50/p75/p90 in log USD."""
        generic_center, within_score = self.inputs(masked, categories)
        cats = np.asarray(categories)
        p = np.asarray(joint, dtype=np.float64)
        out = np.empty((len(cats), len(LEVELS)), dtype=np.float64)
        for ci, category in enumerate(CATEGORIES):
            ix = np.flatnonzero(cats == category)
            if not len(ix):
                continue
            mix = KnownMixture(
                self.known_bank(catalog, classes, category, within),
                catalog.levels,
                indexed=len(ix) > 64,
            )
            shift = self.gain * within_score[ix] if within else np.zeros(len(ix))
            if visual_fallback:
                generic = self.error_quantiles[ci]
                centers = generic_center[ix]
            else:
                generic = catalog.quant("", category, KNOTS)
                centers = np.zeros(len(ix))
            out[ix] = mix.inverse(p[ix], shift, centers, generic, KNOTS, LEVELS)
        return out

    def oracle(self, masked, categories, brands, catalog, *, within=True):
        """True-brand conditional quantiles, for measuring positioning separately."""
        _, score = self.inputs(masked, categories)
        cats = np.asarray(categories)
        out = np.empty((len(cats), len(LEVELS)))
        for category in CATEGORIES:
            ix = np.flatnonzero(cats == category)
            if not len(ix):
                continue
            labels, ids = np.unique(np.asarray(brands)[ix], return_inverse=True)
            bank = self.known_bank(catalog, labels, category, within)
            out[ix] = bank[ids][:, np.searchsorted(catalog.levels, LEVELS)]
            if within:
                out[ix] += self.gain * score[ix, None]
        return out
