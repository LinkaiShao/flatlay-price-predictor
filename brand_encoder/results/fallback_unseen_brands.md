# Pricing named brands nobody has price data for (Dec 2026)

**Case.** A named brand that the price predictor ([linsha1/flatlay-price-predictor](https://huggingface.co/linsha1/flatlay-price-predictor))
cannot price from data: not one of its 1,977 brand families, and not in Wai Han's other-shop catalogs. This is 4.0% of its
unseen-brand items (2,307 of 57,212, from its `state/info.json`). Today it is priced from the photo alone.

**Fallback.** Build the brand's vector from its photos + name (`embed_brand` in `hf/flatlay_matcher.py`), find the 10 most
similar known brands, and take their similarity-weighted typical price for the garment type. A price model combines this
level with the photo.

**Test** (`analysis/fallback4.py`). 5 folds grouped by brand over all 72,845 garments: the price model and the price table
only see the other folds' brands. Scored: brands outside the catalogs. *clean* = val + test brands (the encoder never saw
them either); *all* = also train brands (photos seen by the encoder, prices never). Price model = ridge on frozen
SigLIP2-SO400M photo features, a stand-in for the predictor's photo pricing (the released predictor has trained on every
item). The headline setting (photo + name, 5 photos) is the encoder's own, fixed on val before any price test.

Typical miss (MdSA, lower is better); brackets: 95% intervals from resampling brands.

| price model is given | clean (10 brands, 282 items) | all (642 brands, 3,456 items) | vs photo only (all) | within 2x (all) |
|---|---:|---:|---:|---:|
| photo only (as today) | 49.6% | 55.9% | | 70.9% |
| + similar brands, by name only | 40.4% | 52.4% | -3.5 [-10.6, +6.3] | 73.8% |
| + similar brands, by frozen photos only | 38.7% | 50.7% | -5.1 [-9.9, -1.7] | 74.3% |
| + similar brands, by our photos only | 38.9% | 53.1% | -2.8 [-8.6, +1.5] | 72.8% |
| **+ similar brands, photo + name (ours)** | **35.1%** | **49.8%** | **-6.1 [-10.0, -1.7]** | **75.2%** |
| + garment description as well | 36.7% | 51.0% | -4.9 [-8.7, -0.9] | 74.6% |

Clean set, photo only vs ours: -14.6 points [-18.5, -0.8]. Every variant (1 vs 5 photos, description, all together) is in
`fallback4_log.txt`. The examples figure is made by `analysis/fallback_figure.py`.

Findings: photo and name together are what help (either alone does not reliably); the description adds nothing; when it
fails, the similar brands are usually right but the price model keeps trusting a misleading photo.
