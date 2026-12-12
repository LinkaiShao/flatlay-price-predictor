"""CPU-only checks for the tuned release and its pinned catalog lookup."""

import hashlib
import json

import numpy as np
import pytest

from garment_upgrade import api, common, predict_price_quantiles


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("GARMENT_UPGRADE_ARTIFACTS", str(tmp_path))
    quantiles = np.tile(np.linspace(5, 6, 101), (2, 5, 1))
    quantiles[1] += 2
    name = "catalog_E1E2.npz"
    file = tmp_path / name
    np.savez(file, knots=quantiles, brands=["", "house"], scale=1.0)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {name: {"sha256": digest}}})
    )
    common.asset.cache_clear()
    api.catalog.cache_clear()
    yield file
    api.catalog.cache_clear()
    common.asset.cache_clear()


def test_public_price_mixture(catalog):
    base = predict_price_quantiles("unseen", "jacket")
    assert base == predict_price_quantiles({}, "jacket")
    np.testing.assert_allclose(
        list(predict_price_quantiles({"house": 0.5}, "jacket")["log_usd"].values()),
        [5.2, 5.5, 6.0, 7.5, 7.8],
        atol=1e-8,
    )
    with pytest.raises(ValueError):
        predict_price_quantiles({"house": 1.5}, "jacket")


def test_catalog_digest(catalog):
    catalog.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        predict_price_quantiles("unknown", "shirt")
