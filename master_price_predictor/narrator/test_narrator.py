"""Offline checks with invented inputs. No checkpoint or receipt export is needed."""
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from core import TEAM
from describe import describe
from evaluation import changed, mutations
from narration import compose, verify
from vision import QUESTIONS


class NarratorTests(unittest.TestCase):
    def test_category_is_used_only_after_the_image_pass(self):
        image = Image.new("RGB", (16, 16))
        model = Mock()
        model.generate.side_effect = [["long sleeves"], ["unclear"], ["a zipper"], ["unclear"]]
        result = describe(model, image, "pants")
        self.assertEqual(model.generate.call_count, len(QUESTIONS))
        for call, prompt in zip(model.generate.call_args_list, QUESTIONS.values(), strict=True):
            self.assertEqual(call.args, ([prompt], 22, [image]))
        self.assertEqual(result["image_only"]["cut"], "long sleeves")
        self.assertIsNone(result["after_category_filter"]["cut"])
        self.assertEqual(result["after_category_filter"]["hardware"], "a visible zipper")

    def test_abstain_when_no_supported_detail_is_visible(self):
        model = Mock()
        model.generate.return_value = ["unclear"]
        result = describe(model, Image.new("RGB", (16, 16)))
        self.assertTrue(all(value is None for value in result["image_only"].values()))
        self.assertNotIn("after_category_filter", result)

    def test_reject_altered_or_stale_notes(self):
        receipt = {
            "source": TEAM, "category": "shirt", "brand": "inferred", "stat": "median",
            "base": 10000, "pred": 12000, "interval": [9000, 15000],
            "lines": {"brand_recognised_from_photo": 3000, "garment_vs_brand": -1000},
            "original": 12000, "grayed": 11500, "mask_change": -500,
        }
        visual = dict.fromkeys(QUESTIONS)
        row = {"receipt": receipt, "visual": visual}
        # Fix only the phrasing choices. The sentence builder and verifier run normally.
        with patch("narration.pick", return_value=[0, 1, 0]):
            note = next(compose(None, [row]))
        self.assertTrue(verify(note, visual, receipt))
        self.assertFalse(verify(note, visual, changed(receipt)))
        edits = mutations(note, row)
        self.assertEqual(len(edits), 10)
        self.assertTrue(all(edits.values()), edits)


if __name__ == "__main__":
    unittest.main()
