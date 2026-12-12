# Locked test comparison
The same 14,139 garments, conservative decisions, and saved baseline predictions are used for all three models. Only the design branch was fine-tuned. Cutoffs were frozen before test scoring.

| Metric | Published v2 | Frozen specialists | Tuned specialists |
|---|---:|---:|---:|
| Known plain top-1 | 36.46% | 39.80% | 48.67% |
| Known plain coverage | 13.48% | 9.63% | 12.38% |
| Known plain accepted precision | 90.05% | 99.24% | 99.21% |
| Correct known plain identifications | 498 | 392 | 504 |
| Overall coverage | 19.36% | 19.75% | 20.72% |
| Overall accepted precision | 90.94% | 92.05% | 91.91% |
| Unfamiliar false-accept rate | 2.45% | 3.01% | 3.20% |
| Known logo coverage | 70.47% | 76.53% | 76.85% |
| Known logo accepted precision | 99.15% | 99.86% | 99.86% |
| Known-brand micro top-1 | 58.41% | 60.54% | 65.89% |
| Known-brand macro top-1 | 48.63% | 49.26% | 52.65% |
| Few-shot recall (1–5 training items) | 36.62% | 35.69% | 36.31% |
| Few-shot macro recall | 34.55% | 33.66% | 34.25% |
| 6+ example recall | 59.48% | 61.76% | 67.34% |
| Knownness AUROC | 0.8137 | 0.8328 | 0.8400 |
| AURC | 0.4029 | 0.3851 | 0.3537 |
| AUGRC | 0.2706 | 0.2615 | 0.2437 |
| Joint log loss | 1.8371 | 1.7137 | 1.5323 |
| Brier score | 0.4750 | 0.4502 | 0.4230 |
| Unfamiliar plain false accepts | 2.30% | 1.30% | 1.69% |
| Unfamiliar logo false accepts | 2.58% | 4.47% | 4.49% |

Paired differences use 2,000 family-clustered bootstrap draws. Differences and 95% intervals below are in percentage points.

| Tuned minus comparator | Plain top-1 | Plain coverage | Plain accepted precision | Correct among all known plain | Unfamiliar false accepts |
|---|---:|---:|---:|---:|
| Published v2 | +12.21 [+10.17, +14.36] | -1.10 [-2.30, +0.10] | +9.16 [+6.27, +12.41] | +0.15 [-1.04, +1.28] | +0.75 [-1.15, +4.33] |
| Frozen specialists | +8.87 [+7.61, +10.10] | +2.75 [+1.69, +3.90] | -0.03 [-0.97, +1.03] | +2.73 [+1.68, +3.86] | +0.19 [-0.09, +0.59] |

The tested plain-route cutoff was 0.663594, fitted on pooled validation. Reference-plain metrics use the benchmark logo annotation. Routing uses only the frozen detector. The published v2 comparison uses its original conservative cutoff. The frozen-specialist comparison isolates the design change.

Test design embeddings were scored on NVIDIA A30. On 16 validation photos, the maximum absolute embedding difference after changing the query order was 0. The maximum absolute difference from the saved A30 validation embeddings was 0.
