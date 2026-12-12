# Garment Pricing Engine

Recognize a brand and estimate full retail price in USD from one front-view garment photo and its category. The supported categories are `dress`, `jacket`, `pants`, `shirt` and `shorts`. Brand-only valuation runs on CPU.

## Quick start

Use Python 3.11 on Linux. Clone the public repository and create a virtual environment.

```bash
git clone https://github.com/waihankan/garment-pricing-engine.git
cd garment-pricing-engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 huggingface_hub==0.36.2
python -c 'from garment_upgrade import predict_price_quantiles as price; print(price("unknown", "jacket")["usd"])'
```

The first call downloads its catalog from Hugging Face and caches it. Photo inference also requires a BF16-capable Ampere, Ada, or Hopper GPU, a driver compatible with CUDA 12.6, and the full dependencies. The pinned PyTorch build supports these architectures. Blackwell requires a newer CUDA build and has not been verified. Install them with `python -m pip install -r requirements.txt`. Downloads use pinned public revisions and work without account credentials. [Weights and price tables](https://huggingface.co/waihan/garment-pricing-artifacts/tree/2846663f04138c82b4a343412ff3aaded8f86ff3)

```python
from garment_upgrade import predict_brand, predict_garment, predict_price_quantiles

band = predict_price_quantiles({"prada": 0.60}, "jacket")
print(band["usd"])  # Remaining 40% uses the category price distribution.

brand = predict_brand("jacket.jpg", "jacket")
print(brand["brand"], brand["p_known"])  # The conservative decision can be "unknown".

# Use this single call when you need both recognition and photo-conditioned pricing.
item = predict_garment("jacket.jpg", "jacket")
print(item["recognition"]["brand"], item["quantiles"]["usd"], item["predicted_usd"])
```

Both price APIs return p10, p25, p50, p75 and p90 in USD and natural-log USD. The default pool, `E1+E2`, uses **All External Stores (+ External Farfetch)**. Pass `pool="E1"` for **Non-Farfetch Retailers (5 stores)**. Catalog-only valuation accepts a canonical brand name, a partial probability dictionary, or the output of `predict_brand`. The photo-based price additionally uses the garment to estimate unknown-brand prices and within-brand position.

## Results

On the shared 14,139-photo test benchmark, the tuned recognizer answered **20.72%** of photos at **91.91% precision**. Among 4,103 known-brand plain garments, it made **504 correct and 4 incorrect** accepted guesses. Published v2 made **498 correct and 55 incorrect**. Unfamiliar false accepts rose from **2.45% to 3.20%**. [Brand comparison and confidence intervals](docs/BRAND_TEST.md)

In the six-store pricing experiment, adding photo-based unknown-brand pricing and within-brand positioning reduced mixture pinball loss from **0.1926 to 0.1591**. Its predicted 80% range covered **81.4%** of actual prices. This experiment used the frozen recognition specialists, before design-encoder fine-tuning. [Pricing methods and results](docs/PRICING_UPGRADES.md)

## Artifacts and compatibility

For offline use, copy the published `specialists/` directory and set `GARMENT_UPGRADE_ARTIFACTS` to that directory. Set `GARMENT_UPGRADE_SHARED` to a local snapshot containing the shared `stage1_v2/siglip/` files and `stage1_v2/artifacts/spatial.pt`. The release verifies model and catalog digests on load. [Shared encoder revision](https://huggingface.co/waihan/garment-pricing-artifacts/tree/ecc09e1ad7415ecfde3f2f51c77e5ce9c3e8b92e)

Existing `from inference_api import ...` callers continue to use published v2 and its pinned artifacts. The latest release uses `from garment_upgrade import ...`. Run the tests with `python -m pytest -q` after installing the full dependencies. [v2 recognition report](docs/BRAND_DETECTIVE_V2.md) · [v2 valuation and matched-store analysis](docs/VALUATION_REPORT.md)

![Published v2 valuation comparison by catalog and brand coverage](assets/task2_valuation_summary.png)

![Published v2 recognition and pricing results](assets/test_results_v2.png)
