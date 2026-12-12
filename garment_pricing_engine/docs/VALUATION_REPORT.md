# Brand Valuation & Genealogy Engine

The engine estimates a distribution of full-retail USD prices from external listings. For a canonical brand and garment category, it combines empirical distributions at four levels. It starts with the category, then incorporates a verified parent house, the brand, and the brand/category pair. At each level with n products, the new observations receive weight n/(n+4). Parent-house counts exclude the focal sub-label. The shrinkage constant was selected on validation.

A hard decision uses the accepted brand or falls back to the category. A probability blend averages full cumulative distributions using joint known-brand probabilities and assigns the remaining mass to the category. Inverting that distribution gives five price quantiles.

## External catalogs and locked comparison

Non-Farfetch Retailers (5 stores) contains 102,461 products and 1,327 brand keys from Mr Porter, Net-a-Porter, My Theresa, Ounass and Matches Fashion. All External Stores (+ External Farfetch) contains 243,076 products and 2,276 brand keys. The external Farfetch pool had zero overlapping product codes with the held-out inventory. The catalogs also passed normalized brand/title overlap checks.

The table gives mean five-quantile pinball loss in natural-log USD and the percentage of actual prices inside the predicted 10th–90th percentile range. Lower loss is better. These strategies use the original locked recognizer on the same 14,139 items.

| Strategy | Non-Farfetch loss | 80% range hit rate | All stores loss | 80% range hit rate |
|---|---:|---:|---:|---:|
| Category only | 0.227 | 81.09% | 0.224 | 80.20% |
| Always guess top brand | 0.246 | 59.88% | 0.241 | 51.25% |
| Hard cutoff | 0.220 | 79.48% | 0.212 | 78.97% |
| Probability blend | 0.209 | 81.24% | 0.196 | 81.19% |
| Known true brand | 0.162 | 74.45% | 0.116 | 77.56% |

## Coverage, store matching and genealogy

Of the true-brand loss reduction, 68.164% came from brand/category pairs absent from the five-store catalog, 12.989% from pairs with 1–5 products, 3.265% from pairs with 6–19, and 15.582% from pairs with 20 or more. Missing and sparse pairs contributed 84.6% of the automated blend’s improvement.

In a separate equal-count comparison, 6,710 test items spanning 178 brands had at least 30 products per source in their brand/category. Across 20 fixed draws of 30 products per source and cell, Farfetch-only loss was 0.11941 and five-store loss was 0.12923. The paired difference was −0.00982 (95% family-bootstrap interval −0.01409 to −0.00458). The 80% range hit rates were 79.52% and 75.85%, respectively. Equal counts still allow differences in assortment, market and listing characteristics. These figures cannot assign a causal share to store matching.

For sparse sub-labels with verified house evidence, adding genealogy moved true-brand loss from 0.2634 to 0.1911 in the five-store pool (915 items) and from 0.1420 to 0.1435 in the combined pool (90 items). Both paired intervals included zero.

With v2 recognition, blend losses were 0.2076 and 0.1926, with 80% range hit rates of 82.15% and 82.97%. Both paired loss-change intervals included zero. [Recognition and valuation comparison](BRAND_DETECTIVE_V2.md)
