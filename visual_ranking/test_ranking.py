"""Small ranking and crop tests with synthetic data and no model downloads."""
import unittest
from pathlib import Path

import numpy as np

from detail_crops import overlap_count
from experiment import Item, scores


def garment(key, brand, price, kind="shirt"):
    return Item(key, brand, "us2026", kind, price, Path("unused"), False, "validation")


class RankingTests(unittest.TestCase):
    def test_brands_are_weighted_equally_and_categories_stay_separate(self):
        items = [garment("1", "A", 10), garment("2", "A", 20), garment("3", "A", 30),
                 garment("4", "B", 10), garment("5", "B", 20), garment("6", "A", 50, "pants")]
        result = scores(items, [1, 2, 3, 2, 1, 4])
        self.assertEqual(result["pairs_scored"], 4)
        self.assertEqual(result["brands_scored"], 2)
        self.assertAlmostEqual(result["brand_macro_pairwise_accuracy"], 0.5)

    def test_equal_prices_are_ignored_and_prediction_ties_get_half_credit(self):
        items = [garment("1", "A", 10), garment("2", "A", 10), garment("3", "A", 20)]
        result = scores(items, [1, 2, 2])
        self.assertEqual(result["pairs_scored"], 2)
        self.assertAlmostEqual(result["brand_macro_pairwise_accuracy"], 0.75)

    def test_half_overlap_counts_once_per_jacket(self):
        boxes = np.array([
            [[0, 0, 4, 4], [1, 0, 5, 4], [2, 0, 6, 4], [2, 0, 6, 4]],
            [[0, 0, 4, 4], [0, 0, 4, 4], [3, 0, 7, 4], [6, 0, 10, 4]],
            [[0, 0, 4, 4], [0, 0, 4, 4], [2, 0, 6, 4], [6, 0, 10, 4]],
        ])
        self.assertEqual(overlap_count(boxes), 2)


if __name__ == "__main__":
    unittest.main()
