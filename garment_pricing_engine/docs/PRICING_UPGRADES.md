# Pricing upgrades on 14,139 garments

All comparisons used the same photos and prices. Validation families determined the fitted settings. Mean pinball loss measures error across the five predicted natural-log USD quantiles. Lower values are better. The 80% hit rate is the proportion of observed retail prices between p10 and p90.

## True-brand valuation

Store adjustments use brand/category groups carried by multiple retailers. Prices for a sparse group borrow information from its brand, verified parent house and garment category according to estimated sampling uncertainty. Small samples use Harrell–Davis quantiles. A validation-fitted scale adjusts interval widths by external listing count.

| Catalog | v2 → updated pinball loss | v2 → updated 80% hit rate |
|---|---:|---:|
| Non-Farfetch Retailers (5 stores) | 0.1616 → 0.1573 | 74.4% → 79.1% |
| All External Stores (+ External Farfetch) | 0.1163 → 0.1152 | 77.6% → 78.5% |

Coverage for cells with 3–10 listings rose from 66.8% to 81.0% in the five-store catalog and fell from 79.1% to 74.3% across six stores. For six-store cells with only 1–2 listings, it fell from 87.1% to 71.3%.

## Image-conditioned pricing

The image API assigns unknown-brand probability to a price distribution estimated from the masked garment. It also estimates how far each known-brand component should shift within its price range. The final USD point estimate is the median of the full mixture.

| Catalog | v2 mixture loss | Updated catalog and recognition | Add photo-based unknown fallback | Add within-brand positioning | Final 80% hit rate |
|---|---:|---:|---:|---:|---:|
| Non-Farfetch Retailers (5 stores) | 0.2076 | 0.2084 | 0.1753 | 0.1709 | 81.8% |
| All External Stores (+ External Farfetch) | 0.1926 | 0.1930 | 0.1627 | 0.1591 | 81.4% |

Across all six stores, mean absolute log-price error fell from 0.5229 to 0.4658. The paired 95% family-bootstrap interval for the change was −0.0901 to −0.0223. Within unfamiliar brand/category groups, the visual score correctly ranked 72.8% of 558,376 unequal-price pairs, up from 69.8%.

These pricing experiments used the frozen recognition specialists. The subsequent tuned-encoder evaluation measured recognition. Its results and operating point are in the [brand test report](BRAND_TEST.md).
