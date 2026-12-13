# How much of a garment's price can you see?

We asked the model to predict the list price from one photo and the garment type. Then we gave it the brand name and asked again.

## Two velvet jackets, $4,197 apart

| | <img src="images/tagliatore-jacket.jpg" width="148" alt="Burgundy velvet dinner jacket with rounded black lapels and a small neck label"><br>Tagliatore | <img src="images/brunello-cucinelli-jacket.jpg" width="148" alt="Burgundy velvet dinner jacket with pointed black lapels"><br>Brunello Cucinelli |
|:---|:---:|:---:|
| Actual list price | **$744** | **$4,941** |
| Predicted price<br>(photo alone) | $792 | $4,604 |

Both estimates were **within 7%**. When we blurred the area around the Tagliatore neck label in a separate test, the model guessed Brunello Cucinelli and more than tripled its estimate.

## Why did the model price a plain white shirt at $776?

Neither shirt has a visible logo. Both [price breakdowns](../master_price_predictor/receipt.py) start at the median shirt price of $469.

| | <img src="images/boggi-milano-shirt.jpg" width="148" alt="Plain white shirt with a curved hem"><br>Boggi Milano | <img src="images/prada-shirt.jpg" width="148" alt="Plain white shirt with a straighter hem"><br>Prada |
|:---|:---:|:---:|
| Median shirt price | $469 | $469 |
| Brand clues in the photo | −$181 | +$337 |
| This shirt relative to<br>the brand's usual shirts | −$123 | −$30 |
| **Predicted price**<br>(photo alone) | **$165** | **$776** |
| Actual list price | $162 | $938 |

Prada was the top guess at **26% confidence**. The model also weighed prices from other likely brands. Those brand clues account for most of the $611 gap between the predictions.

The Prada shirt's $938 list price fell inside the **80% price range of $549 to $1,145**. Across all test photos, the ranges included 80.5% of list prices.

## What changes when we name the brand?

Confirming Prada raised the prediction by **$173**, from $776 to $949. That put it $11 above the list price.

| | <img src="images/ps-paul-smith-shirt.jpg" width="148" alt="Blue and white striped shirt with a white lower panel"><br>PS Paul Smith shirt | <img src="images/brunello-cucinelli-trousers.jpg" width="148" alt="Metallic brown wide-leg trousers"><br>Brunello Cucinelli trousers |
|:---|:---:|:---:|
| Actual list price | **$319** | **$2,269** |
| Predicted price<br>(photo alone) | $628 | About $850 |
| Predicted price<br>(photo and brand name) | $270 | $2,390 |

Naming PS Paul Smith more than halved the shirt estimate. The photo alone got the model close on the Brunello Cucinelli jacket. For the trousers, the name cut the error from over $1,400 to $121.

Across [71,515 test garments](../README.md#results-held-out), giving the brand name reduced the typical error from **22.7% to 16.7%**.

## What does a front photo leave out?

| | <img src="images/amir-slama-dress.jpg" width="138" alt="Red sleeveless dress"><br>Amir Slama | <img src="images/levis-bomber.jpg" width="138" alt="Brown suede bomber jacket"><br>Levi's Made &amp; Crafted | <img src="images/thom-browne-trousers.jpg" width="138" alt="Gray trousers with embroidered legs"><br>Thom Browne |
|:---|:---:|:---:|:---:|
| Actual list price | **$141** | **$1,314** | **$11,371** |
| Predicted price<br>(photo alone) | $274 | $622 | $2,956 |
| Predicted price<br>(photo and brand name) | $354 | $445 | $3,786 |

The model ranked all three correctly. With the brand names, it priced the dress at more than twice its list price and the trousers at about a third of theirs.

The embroidery is visible. The fabric quality and labor are harder to judge. For garments priced at $3,000 or more, the typical error from the photo alone rose to **41%**.

## Bottom line

**The model can often tell which garment costs more, although predicting the exact price is harder.**

From the photos alone, the model correctly picked the more expensive of the two white shirts. Its first estimate was $162 too low. Once we told it the brand was Prada, it came within **$11 of the list price**.

[Photos and list prices from Farfetch](../README.md#data-and-credits) · [How we tested the model](../master_price_predictor/report_figs.py)

*Prices are in US dollars. We adjusted the shirt photos for display only.*
