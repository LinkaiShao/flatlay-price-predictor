"""Shared feature layout and artifact resolution for the frozen four-upgrade model."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np

REVISION = "2846663f04138c82b4a343412ff3aaded8f86ff3"
CATEGORIES = ("dress", "jacket", "pants", "shirt", "shorts")
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
SHARED_REPO = "waihan/garment-pricing-artifacts"
SHARED_REVISION = "ecc09e1ad7415ecfde3f2f51c77e5ce9c3e8b92e"
SHARED_SHA256 = {
    "stage1_v2/siglip/model.safetensors": "979cc297d21bc2634d7fc0e3fdc2589b0c891acf380708ffdeb1f988e3a2d817",
    "stage1_v2/siglip/config.json": "b842f68af9512a2bc356df8143b59ebca61131a52bdb816be5125ad2299b5dea",
    "stage1_v2/artifacts/spatial.pt": "1f2b19232f0c8c3ed1e13f52a4a0df4397260ec12a7096558fae4d52abcaf33c",
}


def offline_root():
    value = os.environ.get("GARMENT_UPGRADE_ARTIFACTS")
    return Path(value).expanduser() if value else None


@lru_cache(maxsize=None)
def asset(relative):
    """Resolve a runtime asset from the offline bundle or the pinned public revision."""
    root = offline_root()
    if root is None:
        from huggingface_hub import hf_hub_download

        file = Path(
            hf_hub_download(SHARED_REPO, "specialists/" + relative, revision=REVISION)
        )
    else:
        file = root / relative
    if relative != "manifest.json":
        expected = json.loads(asset("manifest.json").read_text())["files"][relative][
            "sha256"
        ]
        with file.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"Runtime asset checksum mismatch for {relative}")
    return file


@lru_cache(maxsize=1)
def shared_root():
    """Fetch the three public vision artifacts on first image call, or use an offline copy."""
    if os.environ.get("GARMENT_UPGRADE_SHARED"):
        base = Path(os.environ["GARMENT_UPGRADE_SHARED"]).expanduser()
    elif offline_root() and (offline_root() / "shared").is_dir():
        base = offline_root() / "shared"
    else:
        from huggingface_hub import snapshot_download

        base = Path(
            snapshot_download(
                repo_id=SHARED_REPO,
                revision=SHARED_REVISION,
                allow_patterns=list(SHARED_SHA256),
            )
        )
    for relative, expected in SHARED_SHA256.items():
        with (base / relative).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect shared checkpoint: {relative}")
    return base


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def category_features(values):
    return np.eye(len(CATEGORIES), dtype=np.float32)[
        [CATEGORIES.index(c) for c in values]
    ]
