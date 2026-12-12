# Stage 1 v2 — Visual Brand Detective

The v2 checkpoint and both cutoffs were fixed on pooled validation. After the single-photo check, the frozen model scored each test item once. This partition was already evaluated for v1, so the v2 comparison uses a shared benchmark.

## Localizer

| Detector and reference | Changed-photo patch IoU | False marks on unchanged photos |
|---|---|---|
| v1, original validation-cal reference | 0.398 | 50.08% |
| v1, pooled validation on the v2 reference grid | 0.231 | 48.85% |
| v2, family-held-out thresholds | 0.726 | 12.04% |

The spatial head used all 42,525 eligible training pairs, with triple negative loss weight on unchanged photos. The matched audit includes 5,657 changed and 8,500 unchanged references. For deployment the pooled peak threshold is 0.9245. A qualifying peak yields a padded crop from original pixels. Every absent detection yields a zero crop vector.

## Pooled validation

Four family-held-out outer folds each include eight unfamiliar houses, stratified by size. V1 keeps its frozen head and refits its three-signal calibrator within each training complement. V2 selects the detector cutoff, classifier/retrieval settings, optional DINO and gate within those complements. All 32 unfamiliar houses contribute held-out scores. The first whole-only row changes both resolution and crop availability.

| OOF progression | Macro top-1 | 1–5 micro | 1–5 macro | Known AUROC | AUGRC | Joint log loss | Coverage at 90% |
|---|---|---|---|---|---|---|---|
| v1 | 26.51% | 3.46% | 3.04% | 0.6883 | 0.3063 | 1.982 | 14.63% |
| high-res whole | 28.95% | 7.49% | 7.08% | 0.7166 | 0.2945 | 1.811 | 15.77% |
| spatial crop | 36.53% | 12.39% | 11.73% | 0.7794 | 0.2682 | 1.622 | 21.94% |
| adjusted head + retrieval | 44.05% | 29.11% | 29.06% | 0.7118 | 0.2800 | 1.965 | 13.94% |
| complementary encoder decision | 44.05% | 29.11% | 29.06% | 0.7118 | 0.2800 | 1.965 | 13.94% |
| rich gate | 44.05% | 29.11% | 29.06% | 0.8092 | 0.2719 | 1.863 | 20.69% |

Paired family-bootstrap 95% intervals for v2 minus v1 use 2,000 draws. Coverage thresholds are reselected in each draw. Intervals quantify the uncertainty of each change.

| Outcome | Observed difference | Paired 95% interval |
|---|---|---|
| macro | +0.1754 | [+0.1593, +0.1902] |
| few | +0.2565 | [+0.2094, +0.3042] |
| auc | +0.1209 | [+0.0914, +0.1485] |
| coverage90 | +0.0606 | [+0.0363, +0.0821] |

The full-validation choice uses SigLIP SO400M/14 at 384, alone, an adjusted cosine MLP (τ=1.5), and a 25% conditional-probability contribution from the 16 nearest labeled training photos. The selection-set macro top-5 was 56.86%. The gate uses the classifier head’s margin and logit energy before fusion. It also uses similarities to training exemplars of the fused candidate in three views, neighbor agreement, calibrated peak confidence and category.

| Encoder candidate | Macro top-1 on selection rows | Inner OOF AUROC |
|---|---|---|
| SigLIP | 44.38% | 0.8022 |
| SigLIP + DINO | 44.42% | 0.8084 |

| Gate on selected representation | Inner OOF AUROC | AUGRC | Joint log loss |
|---|---|---|---|
| logistic | 0.8022 | 0.2712 | 1.880 |
| tree | 0.8100 | 0.2709 | 1.858 |

The pooled choice was tree. The four outer gate choices were tree, tree, tree, tree.

| Point | Cutoff | Accepted | Coverage [95% CI] | Precision [95% CI] | Unfamiliar false accepts [95% CI] |
|---|---|---|---|---|---|
| standard | 0.4292726 | 2972 | 20.69% [16.80%, 25.42%] | 90.01% [85.33%, 93.69%] | 2.51% [1.21%, 4.95%] |
| conservative | 0.4890058 | 2753 | 19.16% [15.50%, 23.69%] | 92.01% [87.61%, 95.28%] | 2.01% [0.90%, 4.07%] |

Standard selects the lowest qualifying threshold at 90% OOF precision. Conservative selects the lowest qualifying threshold at 92% OOF precision. These are validation estimates. Precision on a new house is uncertain.

Single-photo invariance passed for 16 validation images from 5 categories, including 12 known and 8 reference-logo items. Identical decisions and joint probability dictionaries were required; maximum delta was 0. Live versus cached candidate probabilities differed by at most 0.

## Single locked v2 test evaluation

14,139 photos: 6,954 known and 7,185 unfamiliar. The 1–5 shot result covers 325 known items.

| Micro top-1 | Macro top-1 | 1–5 micro / macro | 6+ micro / macro | AUROC | AURC | AUGRC | Joint log loss | Brier |
|---|---|---|---|---|---|---|---|---|
| 58.41% | 48.63% | 36.62% / 34.55% | 59.48% / 53.67% | 0.8137 | 0.4029 | 0.2706 | 1.837 | 0.475 |

At the v1 locked cutoff the same test items had 15.06% coverage, 83.75% accepted precision and 4.31% unfamiliar false accepts. Its few-shot micro recall was 8.62%. V1 used 16 unfamiliar houses for its reserved operating point. V2 uses pooled family-held-out scores from 32.

| Point | Cutoff | Accepted | Coverage [95% CI] | Precision [95% CI] | Unfamiliar false accepts [95% CI] |
|---|---|---|---|---|---|
| standard | 0.4292726 | 3008 | 21.27% [16.18%, 27.28%] | 87.57% [76.68%, 94.62%] | 3.90% [1.12%, 9.78%] |
| conservative | 0.4890058 | 2738 | 19.36% [14.76%, 24.95%] | 90.94% [83.36%, 95.91%] | 2.45% [0.74%, 5.86%] |

| Min. confidence | Coverage | Accepted risk |
|---|---|---|
| 0.972502 | 1.00% | 0.00% |
| 0.927207 | 5.00% | 0.00% |
| 0.333816 | 25.00% | 18.78% |
| 0.103143 | 50.00% | 47.00% |
| 0.003447 | 100.00% | 71.27% |

The risk–coverage curve is shown in the [evaluation figure](../assets/test_results_v2.png).

| Family | Reference | Items | Standard coverage / precision / abstention | Conservative coverage / precision / abstention |
|---|---|---|---|---|
| known | logo | 2851 | 73.27% / 99.19% / 26.73% | 70.47% / 99.15% / 29.53% |
| known | plain | 4103 | 15.57% / 87.95% / 84.43% | 13.48% / 90.05% / 86.52% |
| unfamiliar | logo | 3874 | 4.13% / 0.00% / 95.87% | 2.58% / 0.00% / 97.42% |
| unfamiliar | plain | 3311 | 3.62% / 0.00% / 96.38% | 2.30% / 0.00% / 97.70% |

## Frozen valuation plug-in

| Catalog | Mode | v1 pinball | v2 pinball | Paired Δ 95% CI | v1 / v2 80% coverage |
|---|---|---|---|---|---|
| Non-Farfetch Retailers (5 stores) | hard | 0.2202 | 0.2166 | [-0.0055, -0.0020] | 79.48% / 79.21% |
| Non-Farfetch Retailers (5 stores) | mixture | 0.2090 | 0.2076 | [-0.0045, +0.0021] | 81.24% / 82.15% |
| All External Stores (+ External Farfetch) | hard | 0.2116 | 0.2051 | [-0.0093, -0.0043] | 78.97% / 78.75% |
| All External Stores (+ External Farfetch) | mixture | 0.1956 | 0.1926 | [-0.0069, +0.0011] | 81.19% / 82.97% |

Reusing the identical saved Stage 3 percentiles, automated mixture mean absolute log-price error was 0.5273 with v1 and 0.5229 with v2 (paired difference 95% CI [-0.0176, +0.0106]). The frozen valuation hierarchy and positioning weights were unchanged.
