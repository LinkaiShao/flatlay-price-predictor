"""Public entry points for valuation (CPU) and single-photo inference (CUDA)."""

import os
from pathlib import Path

from study.common import artifact_root, require_file
from study.prices import predict_price_quantiles

__all__ = ["predict_price_quantiles", "predict_brand", "predict_garment"]


def _prepare_vision() -> None:
    require_file(
        artifact_root("recognition") / "stage1_v2/artifacts" / "candidate.json"
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def predict_brand(image_path: str | Path, category: str) -> dict:
    """Return both selective decisions, the top candidate and joint brand probabilities."""
    _prepare_vision()
    from study.brand import predict_brand as recognize

    return recognize(image_path, category)


def predict_garment(image_path: str | Path, category: str) -> dict:
    """Return recognition, price quantiles, a masked-image percentile and its USD price."""
    _prepare_vision()
    from study.garment import predict_garment as estimate

    return estimate(image_path, category)
