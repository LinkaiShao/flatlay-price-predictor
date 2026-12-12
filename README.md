# Flat-lay price predictor

Estimate a garment's **list price from one front flat-lay photo**, optionally with its brand name. The model returns a
price and an 80% price range. It can also return a **math receipt**, which splits the price into dollar amounts that add
up exactly, and a **checked plain-English explanation** of that receipt.

DAF CV final project (Linkai Shao, Jintong Hou, Wai Han, Daixuan Li). Trained weights:
[huggingface.co/linsha1/flatlay-price-predictor](https://huggingface.co/linsha1/flatlay-price-predictor).

## Results (held out)

71,515 Farfetch garments (jacket, shirt, pants, shorts, dress; 1,977 brands). Every number comes from models that never
saw the item.

| the model is given | test | typical miss (MdSA) | within 2x | 80% range coverage |
|---|---|---:|---:|---:|
| nothing (average price of the type) | known brands | 69.9% | | |
| photo | known brands, new products | **22.7%** | 90.2% | 80.5% |
| photo + brand name | known brands, new products | **16.7%** | 97.0% | 80.0% |
| photo + a brand never seen, other shops' prices | unseen brands | **22.4%** | 95.3% | 80.4% |

MdSA is the median of how far off the prediction is, in either direction: 20% means half the predictions are within a
factor of 1.2 of the true price.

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
5. **Range:** quantile combiners with a conformal correction, so the 80% range holds the true price 80% of the time.
6. **Explain:** exact TreeSHAP on the combiner, turned into dollar lines that add up to the price to the cent; Jintong
   Hou's narrator writes the receipt in plain English and checks every sentence against it.

## What is in this repository

The core of the project, not the whole research codebase.

- **`master_price_predictor/`**: the master price predictor, i.e. the system that produced the published model.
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
