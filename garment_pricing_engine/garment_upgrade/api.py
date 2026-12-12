"""Teammate-facing public entry points; only photograph calls load CUDA dependencies."""

import os
from functools import lru_cache
import numpy as np

from .common import CATEGORIES, LEVELS


@lru_cache(maxsize=2)
def catalog(pool):
    from .catalog import Catalog

    if pool not in {"E1", "E1+E2"}:
        raise ValueError("pool must be E1 or E1+E2")
    return Catalog.load(pool)


@lru_cache(maxsize=1)
def positioning():
    from .visual_price import VisualPricing

    return VisualPricing.load()


def as_prices(q):
    keys = ["p10", "p25", "p50", "p75", "p90"]
    return {
        "usd": dict(zip(keys, map(float, np.exp(q)))),
        "log_usd": dict(zip(keys, map(float, q))),
    }


def predict_catalog_quantiles(brand_name, category, pool="E1+E2"):
    """Return the selected catalog's five log-USD and USD quantiles on CPU."""
    if category not in CATEGORIES:
        raise ValueError(f"Supported categories: {', '.join(CATEGORIES)}")
    return as_prices(catalog(pool).quant(brand_name, category, LEVELS))


def predict_price_quantiles(brand_or_probs, category, pool="E1+E2"):
    """Accept a brand, joint probability map or recognition result; residual mass uses category."""
    if isinstance(brand_or_probs, str):
        return predict_catalog_quantiles(brand_or_probs, category, pool)
    if category not in CATEGORIES:
        raise ValueError(f"Supported categories: {', '.join(CATEGORIES)}")
    mass = dict(brand_or_probs.get("probabilities", brand_or_probs))
    unknown = mass.pop("unknown", None)
    known = sum(mass.values())
    if (
        not np.isfinite(known)
        or not 0 <= known <= 1 + 1e-10
        or any(v < 0 for v in mass.values())
    ):
        raise ValueError("Expected finite, nonnegative joint brand probabilities")
    if not np.isclose(
        brand_or_probs.get("p_known", known), known, atol=1e-10, rtol=1e-10
    ):
        raise ValueError("Known-brand mass does not match p_known")
    if unknown is not None and not np.isclose(
        unknown, 1 - known, atol=1e-10, rtol=1e-10
    ):
        raise ValueError("Unknown mass does not match 1 - p_known")
    if known == 0:
        return predict_catalog_quantiles("", category, pool)
    from .visual_price import KnownMixture

    engine = catalog(pool)
    bank = engine.bank(list(mass), category)
    solver = KnownMixture(bank, engine.levels, indexed=False)
    zeros = np.zeros(1)
    q = solver.inverse(
        np.array([list(mass.values())]),
        zeros,
        zeros,
        engine.quant("", category, engine.levels),
        engine.levels,
        LEVELS,
    )
    return as_prices(q[0])


def photo_features(path, category, *, pricing=False):
    if category not in CATEGORIES:
        raise ValueError(f"Supported categories: {', '.join(CATEGORIES)}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from PIL import Image
    from .vision import extract

    with Image.open(path) as item:
        result = extract(item.convert("RGB"), pricing=pricing)
    return {k: np.asarray(v)[None] for k, v in result.items()}


def recognition(features, category):
    from . import brand

    labels = brand.classes()
    if features["peak"][0] < brand.CUTOFF:
        joint, cutoff = brand.tuned_prediction(features, category)
        top = int(joint[0].argmax())
        accepted = joint[0, top] >= cutoff
    else:
        joint = brand.predict(features, [category])
        index, flags = brand.decisions(
            joint, features["peak"], operating="conservative"
        )
        top, accepted = int(index[0]), bool(flags[0])
    label = labels[top]
    decision = label if accepted else "unknown"
    return dict(
        candidate=label,
        brand=decision,
        conservative_brand=decision,
        p_known=float(joint.sum()),
        confidence=float(joint.max()),
        probabilities=dict(zip(labels, map(float, joint[0]))),
    ), joint


def predict_brand(image_path, category):
    """Score one photo against the frozen labeled training-reference embeddings."""
    return recognition(photo_features(image_path, category), category)[0]


def predict_garment(image_path, category, pool="E1+E2"):
    """Return the brand decision and the image-dependent distribution including its true median."""
    f = photo_features(image_path, category, pricing=True)
    decision, joint = recognition(f, category)
    from .brand import classes

    q = positioning().predict(
        f["masked"],
        np.array([category]),
        joint,
        classes(),
        catalog(pool),
        visual_fallback=True,
        within=True,
    )[0]
    prices = as_prices(q)
    return dict(
        recognition=decision, quantiles=prices, predicted_usd=prices["usd"]["p50"]
    )
