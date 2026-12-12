"""Exercise the public valuation interface on a small catalog with known quantiles."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from study import prices


class PriceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / "frozen"
            frozen.mkdir()
            rows = [("basic", 20)] * 36 + [("house", 200)] * 12 + [("line", 400)]
            pd.DataFrame(
                {
                    "site": "store",
                    "id": range(len(rows)),
                    "category": "shirt",
                    "brand": [brand for brand, _ in rows],
                    "full_retail_usd": [price for _, price in rows],
                }
            ).to_parquet(frozen / "E1.parquet")
            pd.DataFrame(
                {
                    "canonical_brand": ["line"],
                    "family": ["house"],
                    "reviewed_house": [True],
                }
            ).to_csv(frozen / "brand_families.csv", index=False)
            with patch.object(prices, "artifact_root", return_value=root):
                engine = prices.PriceEngine("E1", 4)
        cls.enterClassContext(patch.object(prices, "_engine", return_value=engine))

    def check_prices(self, brand, expected):
        result = prices.predict_price_quantiles(brand, "shirt")
        keys = ["p10", "p25", "p50", "p75", "p90"]
        np.testing.assert_allclose([result["usd"][q] for q in keys], expected)
        np.testing.assert_allclose(
            [result["log_usd"][q] for q in keys], np.log(expected)
        )

    def test_known(self):
        self.check_prices("house", [200] * 5)

    def test_unseen(self):
        self.check_prices("unlisted", [20, 20, 20, 200, 200])

    def test_sparse_line(self):
        # The one sublabel product costs 400. Its verified house pulls the median to 200.
        self.check_prices("line", [20, 200, 200, 400, 400])

    def test_residual(self):
        # 75% category mass places the median at 20 while the upper quartile hits 200.
        self.check_prices({"house": 0.25}, [20, 20, 20, 200, 200])
        self.check_prices({"house": 0.75}, [20, 200, 200, 200, 200])
