# Flat-lay price predictor

Give the model a front photo of a garment laid flat and tell it the garment type. It predicts the list price before discounts and gives an 80% price range. You can also supply the brand name or request a breakdown of the estimate in dollars.

[Why did the model price a plain white shirt at $776?](docs/qualitative-results.md) See the breakdown and compare predictions with list prices for nine garments.

DAF CV final project (Linkai Shao, Jintong Hou, Wai Han, Daixuan Li). Trained weights:
[huggingface.co/linsha1/flatlay-price-predictor](https://huggingface.co/linsha1/flatlay-price-predictor).

## Results (held out)

We tested 71,515 jackets, shirts, pants, shorts and dresses from 1,977 brands on Farfetch. We kept all colors of each test product together in the test set.

For familiar brands, **supplying the brand name reduced the typical error from 22.7% to 16.7%**. The last row shows a separate test on brands that were new to the model.

| What the model used | Brands | Typical error | Predictions within a factor of two | List prices inside the 80% range |
|---|:---:|---:|---:|---:|
| Median price for the garment type | Familiar | 69.9% | — | — |
| Photo and garment type | Familiar | 22.7% | 90.2% | 80.5% |
| Photo, garment type and brand name | Familiar | 16.7% | 97.0% | 80.0% |
| Photo, garment type, brand name and prices from other shops | New to the model | 22.4% | 95.3% | 80.4% |

**Typical error** is the median error across garments. Predicting $120 for a $100 item counts as a 20% error. So does predicting $100 for a $120 item.

**Within a factor of two** means the prediction was between half and twice the list price. For a $100 item, that means $50 to $200.

## Use it

```python
# pip install -r requirements.txt   (GPU recommended); run from the repository root
from huggingface_hub import snapshot_download
import sys
sys.path.insert(0, "master_price_predictor")
root = snapshot_download("linsha1/flatlay-price-predictor")      # the trained weights (state/)
from sgnprice import Predictor
import receipt, narrate

p = Predictor(root)
print(p.predict(["shirt.jpg"], ["shirt"], brands=["Prada"]))     # brand optional
recs = receipt.receipts(p, ["shirt.jpg"], ["shirt"], tagger=receipt.Tagger(f"{root}/state"),
                        narrator=narrate.Narrator())
print(recs[0]["math"]["check"]); print(recs[0]["narration"]["text"])
```

## How it works

1. **Prepare the photo:** crop to the garment, re-frame it on its own background, give every photo the same compression
   history, and cut two close-ups (top edge, centre).
2. **See:** three frozen pretrained vision models (DFN5B CLIP-H, C-RADIOv3-H, SigLIP 2 giant) turn the photo and
   close-ups into 21,248 numbers. They are never fine-tuned.
3. **Judge:** small expert heads on those features: price heads that predict a distribution over 100 price bands
   (HL-Gauss), heads that predict the price relative to the brand's usual level, brand recognisers, a brand-name reader,
   and a head that also sees the brand's other products.
4. **Combine:** a gradient-boosted combiner per kind of input (photo; photo + brand; photo + a brand without price
   history), trained on out-of-fold expert outputs. Brand price levels come from other products' prices and, for unseen
   brands, from other shops' prices (Wai Han's external catalogs).
5. **Set the price range.** Predict a lower and upper price, then adjust the ranges on separate examples to target 80% coverage.
6. **Explain:** exact TreeSHAP on the combiner, turned into dollar lines that add up to the price to the cent; Jintong
   Hou's narrator writes the receipt in plain English and checks every sentence against it.

## What is in this repository

The core of the project, not the whole research codebase.

- **`master_price_predictor/`**: the master price predictor, i.e. the system that produced the published model.
- [**SmolVLM photo demo and receipt checks**](master_price_predictor/narrator/) by Jintong Hou. Inspect raw garment descriptions, see which details survive filtering and run offline tests.
- [**Image-only price ranking**](visual_ranking/) by Jintong Hou. Compare frozen DINOv2 features from full images, random jacket crops and targeted close-ups on held-out brands.
- **`data_curation/`**: how the dataset was built.
- **`brand_encoder/`**: Daixuan Li's brand encoder: tells brands it never trained on apart from 1 to 5 photos (5-shot,
  128-way: 43.0% with logos grayed out, 48.4% with photo + brand name), and a fallback that prices a named brand outside
  the master system's families and the external catalogs from its most similar known brands (typical miss 55.9% -> 49.8%,
  brand-held-out; `brand_encoder/results/fallback_unseen_brands.md`). Standalone, not part of the published model (matches
  `DaixuanLi/flatlay-brand-encoder@e1df486`; weights on [Hugging Face](https://huggingface.co/radagon213/flatlay-brand-encoder)).
- **`garment_pricing_engine/`**: Wai Han's visual brand detective, calibrated external price catalogs, photo-conditioned fallback, and within-brand ranker (matches `waihankan/garment-pricing-engine@e7b0b26`; weights and tables on [Hugging Face](https://huggingface.co/waihan/garment-pricing-artifacts)).

| file (in `master_price_predictor/` unless noted) | what it does | runs on its own |
|---|---|---|
| `sgnprice.py` | the model: photo preparation, backbones, experts, regimes, combiners, ranges | yes, with the weights |
| `receipt.py` | math receipts (TreeSHAP, dollar lines summing to the cent), logo tax, 36 visual tags | yes |
| `narrate.py`, `narrator/` | Jintong Hou's narrator (vendored; see `narrator/NOTICE.md`) and its wrapper | yes |
| `deploy.py` | fits the model: experts refitted without each fold, combiners and conformal ranges on out-of-fold rows, nested 5-fold accuracy | needs the research pipeline |
| `hlgauss.py` | HL-Gauss targets and read-out for the price heads | yes |
| `named_brand.py` | the regime for a brand without price history: external price features, dev-fold choice, final folds, cross-fitted combiner | needs the research pipeline |
| `splits.py` | product-grouped folds (new products) and brand-grouped folds (unseen brands) | needs the research pipeline |
| `report_figs.py` | held-out evaluation and figures: accuracy, look-alike pairs, held-out receipts, occlusion heatmaps, the information ladder | needs the research pipeline |
| `data_curation/` | dataset building: three VLMs vote on view and type (`ff_vote.py`, `ff_agree.py`, `ff_catmap.py`), SAM 3 logo graying (`ff_logo.py`) | needs the raw photos |

"Needs the research pipeline": these scripts import data loaders, feature caches and the price table from the full
codebase, and need the dataset, which is not redistributed here. They show exactly how each number was produced.

## Data and credits

- Photos and prices: Farfetch Singapore
  ([images](https://huggingface.co/datasets/thanhhau097/farfetch_singapore_images),
  [prices](https://huggingface.co/datasets/DBQ/Farfetch.Product.prices.Singapore)) and Farfetch US product pages.
- Backbones: `apple/DFN5B-CLIP-ViT-H-14-378`, `nvidia/C-RADIOv3-H`, `timm/ViT-gopt-16-SigLIP2-384`.
- External price catalogs: Wai Han,
  [garment-pricing-artifacts](https://huggingface.co/waihan/garment-pricing-artifacts) /
  [garment-pricing-engine](https://github.com/waihankan/garment-pricing-engine).
- Brand encoder: Daixuan Li, [flatlay-brand-encoder](https://huggingface.co/radagon213/flatlay-brand-encoder) /
  [code](https://github.com/DaixuanLi/flatlay-brand-encoder).
- Narrator: Jintong Hou, [garment-price-narrator](https://huggingface.co/Jintong11221177/garment-price-narrator).
