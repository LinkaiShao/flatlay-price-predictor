"""Compose v2 brand probabilities with the frozen catalog engine and v1 positioning model."""

from functools import lru_cache

import numpy as np

from study.common import artifact_root, categories, read_json, unit
from study.prices import _engine, predict_price_quantiles

from .brand import predict_brand
from .positioning import Encoder, Localizer
from .visual import load_image


@lru_cache(maxsize=1)
def positioning():
    with np.load(artifact_root("positioning") / "output/position.npz") as checkpoint:
        return (
            Encoder(),
            Localizer(),
            checkpoint["weight"],
            float(checkpoint["intercept"]),
            read_json("stage3_lock.json", "positioning")["policy"],
        )


def predict_garment(image_path, category):
    """Return v2 recognition, frozen external mixture quantiles, within-range percentile and USD."""
    brand = predict_brand(image_path, category)
    encoder, localizer, weights, intercept, policy = positioning()
    image = load_image(image_path)
    original, patches = encoder.encode(image)
    _, masked, _ = localizer.views(image, patches)
    feature = original if masked is None else encoder.encode(masked)[0]
    x = np.r_[unit(feature.astype("float32")), categories([category])[0]]
    percentile = float(np.clip(x @ weights + intercept, 0.001, 0.999))
    fixed = policy == "category_median" and brand["brand"] == "unknown"
    point = _engine().single_mix(
        brand["probabilities"], category, np.array([percentile]), fixed
    )[0]
    return dict(
        recognition=brand,
        quantiles=predict_price_quantiles(brand, category),
        percentile=percentile,
        predicted_usd=float(np.exp(point)),
    )
