"""Resolve external study artifacts and reproduce the frozen feature layout."""

import json
import os
from functools import lru_cache
from huggingface_hub import snapshot_download
from pathlib import Path

import numpy as np

DEFAULT_HF_REPO = "waihan/garment-pricing-artifacts"
DEFAULT_HF_REVISION = "ecc09e1ad7415ecfde3f2f51c77e5ce9c3e8b92e"
_FILES = {
    "valuation": ["frozen/*", "output/price_lock.json"],
    "recognition": ["stage1_v2/*"],
    "positioning": [
        "model/*",
        "output/position.npz",
        "output/localizer.npz",
        "output/stage3_lock.json",
    ],
}


@lru_cache
def _snapshot(repo: str, component: str) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo,
            repo_type="model",
            revision=DEFAULT_HF_REVISION if repo == DEFAULT_HF_REPO else None,
            allow_patterns=_FILES[component],
        )
    )


def artifact_root(component: str) -> Path:
    local = os.environ.get("GARMENT_STUDY")
    if local:
        return Path(local).expanduser()
    return _snapshot(
        os.environ.get("GARMENT_STUDY_HF_REPO") or DEFAULT_HF_REPO, component
    )


CATEGORIES = ["dress", "jacket", "pants", "shirt", "shorts"]
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Set GARMENT_STUDY to the external study artifact directory before importing the API."
        )
    return path


def read_json(name: str, component: str = "valuation") -> dict:
    return json.loads(
        require_file(artifact_root(component) / "output" / name).read_text()
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def categories(values):
    return np.eye(len(CATEGORIES), dtype=np.float32)[
        [CATEGORIES.index(c) for c in values]
    ]
