# Can an image rank two garments from the same brand?

Jintong (Doris) Hou · DAF CV final project · Task 3

The ranker sees a front-view photo with detected logos grayed. It estimates the current U.S. listing price, including discounts where present. The [team predictor](../master_price_predictor/) estimates the pre-discount list price. Their evaluation splits and targets differ.

## Try the crop selection

From this directory, use Python 3.11 in a separate environment. These commands use an existing gallery image and require no trained weights or dataset.

```bash
python -m pip install -r requirements.txt
python detail_crops.py --image ../docs/images/tagliatore-jacket.jpg --audit-sheet runs/crops.png
python -m unittest discover
```

Open `runs/crops.png` to inspect the full jacket, two random squares, a front panel and the central closure. The two target locations approximate where stitching, fabric texture or fasteners might appear. They are geometric guesses. The single-photo demo seeds the random boxes from the image stem. The experiment uses the garment ID.

## Reproduce the validation results

Point `DATA` at the local export containing `manifest.csv`. Required fields are `source`, `sku`, `brand`, `type`, `no_logo`, `n_logos_grayed` and `price_usd`. The `no_logo` column holds a relative photo path. Keep the entire manifest so the brand split is reproducible. Photos, manifests, learned weights and per-item outputs stay local.

```bash
DATA=/path/to/flatlay_export
python experiment.py --data "$DATA" --audit-only
python experiment.py --data "$DATA" --crop --pairwise
python detail_crops.py --data "$DATA" --audit-sheet runs/training-crops.png
python detail_crops.py --data "$DATA"
python predict.py --checkpoint runs/us-baseline/ridge-head.json /path/to/masked-jacket.jpg
```

The first feature run downloads the pinned [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) encoder. For offline training set `FASHION_DINO_CHECKPOINT` to a local snapshot of that same revision. For offline prediction pass `--encoder-dir` with the same path. Use `--device cpu` for CPU training. For a small pipeline check, add `--limit-per-split 120 --out runs/smoke` to the second command.

The code splits normalized brand IDs 70/15/15 with seed 42 before filtering to the U.S. snapshot. It fits ridge regression with alpha 1 to log prices using the normalized 384-dimensional CLS vector from each padded 224 × 224 image. Brand names and prices never enter the image encoder. A higher score indicates a higher estimated listing price.

### Full-image ranking

The pooled model trained on 7,257 garments and scored 1,514 validation items. Each eligible pair shares a brand, category and source. Equal prices are excluded and tied scores receive half credit. We pool the pairs within each brand and average the resulting accuracies equally over 128 brands with 8,580 pairs. The test brands remain separate.

| Input and model | Validation ranking accuracy |
|---|---:|
| Training category median | 50.00% |
| Full image with ridge regression | **58.68%** |
| Full image and center crop with ridge regression | 59.16% |
| Full image with pairwise logistic regression | 56.85% |

See `runs/us-baseline/metrics.json` for per-category results, dollar errors and pair counts. The exported `ridge-head.json` is the full-image ridge model even when the comparison flags are enabled.

### Does crop placement matter for jackets?

We refit all three heads using only jackets with a complete set of four equal-size crops. There were 1,549 training and 405 validation jackets. We resized each patch to 168 × 168 and concatenated the mean of two normalized patch vectors with the full-image vector. All three variants scored the same 4,109 pairs across 49 brands.

| Jacket views | Validation ranking accuracy |
|---|---:|
| Full image | 50.68% |
| Full image and two random patches | 55.56% |
| Full image, front panel and closure | 55.69% |

The targeted crops led the random crops by 0.13 percentage points. The paired 95% bootstrap interval across brands was −8.11 to +7.88 points. On 101 of 405 validation jackets, a random square covered at least half a target square. The experiment leaves the benefit of targeting specific regions uncertain. See `runs/us-jacket-detail/jacket-detail-results.json` for all three comparisons.

## Connect the ranker to the VLM

After the full baseline run, use an export that also includes original image paths in `with_logo`. The optional script checks the exported head against the saved predictions and selects 40 validation items in each of five categories.

```bash
python build_ridge_inputs.py --data "$DATA" --out runs/ridge-inputs.json
python ../master_price_predictor/narrator/run.py runs/ridge-inputs.json --item G001
```

This is a separate experiment from the [50 team receipts](../master_price_predictor/narrator/). The ridge model compares the price to a category mean. Its feature contributions describe embedding dimensions, with no individual dollar attribution to visible garment details. Keep the generated JSON local because it contains paths to the source photos.
