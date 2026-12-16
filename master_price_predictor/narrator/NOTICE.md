# Garment price narrator (vendored)

Author: Jintong (Doris) Hou, DAF CV final project.
Source: https://huggingface.co/Jintong11221177/garment-price-narrator, commit 9b70c2b7a81a64ec7aa155e8444cd26dcd80eccf
(2026-12-07). Narration model: HuggingFaceTB/SmolVLM-256M-Instruct @ d039ab0d4b9311b617e8ffec1d06c8464364aeb3.

The course repository adds `describe.py`, `check_saved.py`, `test_narrator.py` and a local README.
The original code is unchanged except for one marked block in `core.py` ("SGN-017 merge") that admits the
predictor's third regime, "photo + named brand, other shops' prices" (a named brand the predictor has no price
history for, priced with Wai Han's external price catalogs). Its receipts have three factors:
`brand_price_other_shops`, `garment_vs_brand`, `brand_signals_in_photo`.

The predictor calls it through `narrate.py` (one level up). `README_original.md` / `RESULTS_original.md` are the
author's README and results as published.
