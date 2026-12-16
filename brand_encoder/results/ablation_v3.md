# Ablation after reviewer feedback (Dec 2026)

Same brand-disjoint split as the released model (train 1,927 brands / val 85 / test 128). Settings were picked on val, and test was scored once.
Metric: 5-shot, 128-way, per-brand mean accuracy, 5 support draws, logos removed unless noted.

## Proposed fixes (training changes)

| change | val 5-shot (4 blocks) | test 5-shot (12 blocks) | kept |
|---|---:|---:|---|
| baseline | 49.67 | 43.0 | - |
| 3 sub-centers per brand (sub-center ArcFace) | 50.68 | 43.2 (paired 95% CI −0.7 to +1.2) | no |
| anti-overfitting: drop-path + EMA + random erasing | 49.49 | 41.8 (with sub-centers) | no |
| WiSE-FT 0.7 / 0.5 | - | 43.0 / 41.7 | no |
| cross-batch memory queue + same-type negatives, weight 0.5 / 0.1 | 46.21 / 47.81 | - | no |
| subtract per-type mean (type centering) | - | worse | no |
| text-anchored ArcFace (brand centres from brand-name text) | 46.1 (12 blocks) | 39.9 | no |

**3-fold brand CV** (71 held-out brands per fold, 4 blocks, 2 epochs): baseline 49.4 / 50.2 / 55.3 (mean 51.6), sub-centers 50.3 / 50.7 / 54.9 (mean 52.0).
In all 6 runs, val accuracy was higher after epoch 2 than after epoch 1, so the model is not overfitting at this length.

**By brand size (test 5-shot):** big houses score 34%, not ~19%.

| model | 10–19 items (41 brands) | 20–49 (35) | 50–149 (35) | 150+ (17) | all |
|---|---:|---:|---:|---:|---:|
| baseline | 48.0 | 44.5 | 39.9 | 34.0 | 43.0 |
| + sub-centers | 47.4 | 46.0 | 40.1 | 33.8 | 43.2 |
| + sub-centers + anti-overfitting | 45.9 | 45.8 | 38.6 | 30.3 | 41.8 |
| best photo-only pipeline | 48.9 | 47.0 | 40.4 | 34.6 | 44.1 |
| best pipeline | 51.2 | 51.1 | 44.9 | 41.4 | 48.2 |

## Match-time pipeline (`hf/flatlay_matcher.py`, same encoder weights)

| step | test 1-shot | test 5-shot | test 5-shot with logos |
|---|---:|---:|---:|
| 0. encoder, mean of supports | 24.9 | 43.0 | 49.0 |
| 1. + tight crop | - | 43.1 | - |
| 2. + 3 close-ups (top / centre / bottom), weight 0.25 | 25.5 | 43.6 | 50.1 |
| 3. + frozen SigLIP2 image score, weight 0.25 (photo-only) | 25.3 | 44.1 | 50.7 |
| 4. + brand-name text score, weight 0.5 | 32.9 | 47.8 | 57.2 |
| 5. + product-title text (brand words stripped), weight 0.25 | 32.1 | **48.2** | 57.1 |

Each score is z-scored over the candidate brands for every query, then summed with the weights above.
The text scores use the *frozen* SigLIP2 text tower; nothing is trained on names or titles.
Brand-name text alone (no example photos) gets 35.8.

Caveats:
- Steps 4–5 need the candidate brands' names, so they do not apply to anonymous brands (the blind benchmark).
- Generic names hurt (SYSTEM 17.1 → 1.9, 1989 STUDIO 25.0 → 6.7).
- About 14% of titles still contain a brand word after stripping.

## Price stand-in (unseen brands, ridge regression on log list price, MdSA, lower is better)

| features | MdSA |
|---|---:|
| frozen SigLIP2 image | 47.7 |
| + this encoder | 47.5 |
| + nearest-train-brand price | 46.8 |
| + both | 48.0 |

The encoder does not yet improve price prediction for unseen brands.

## Latency (`results/latency.json`, TITAN RTX, fp16, 128 candidate brands)

| step | time |
|---|---:|
| one query, full pipeline | 142 ms |
| one query, photo-only | 128 ms |
| one query, encoder only (single view) | 26 ms |
| batch of 32, full pipeline | 117 ms per image |
| enrol 128 brands × 5 photos | 78 s |
| load models | 39 s |
| peak GPU memory | 6.7 GB |
