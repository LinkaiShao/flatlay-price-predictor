# Garment price predictions

We gave the model a photo and the garment type, then added the brand name. We kept all colors of each test product out of training. Prices are in whole US dollars.

## Close estimates from a single photo

| | <img src="images/cp-company-shorts.jpg" width="150" alt="Red drawstring shorts"><br>C.P. Company shorts | <img src="images/needles-jacket.jpg" width="150" alt="Patterned zip jacket"><br>Needles jacket | <img src="images/miu-miu-dress.jpg" width="150" alt="Pale blue belted dress"><br>Miu Miu dress |
|:---|:---:|:---:|:---:|
| List price | **$237** | **$359** | **$2,344** |
| Photo alone | $226 | $404 | $2,546 |
| Photo and brand | $207 | $449 | $2,747 |

The model came within $11 on the shorts. Giving it the brand name [improved accuracy overall](../README.md#results-held-out), but made all three estimates here worse.

## Two white shirts, $776 apart

| | <img src="images/boggi-milano-shirt.jpg" width="188" alt="White shirt with a curved hem"><br>Boggi Milano | <img src="images/prada-shirt.jpg" width="188" alt="White shirt with a straight hem"><br>Prada |
|:---|:---:|:---:|
| List price | **$162** | **$938** |
| Photo alone | $165 | $776 |
| Photo and brand | $163 | $949 |

*We adjusted the contrast and background of both shirt photos for display only.*

Neither shirt has a visible logo. The model priced the Prada shirt $162 too low, enough to buy the other shirt. Giving it the brand name cut the error to $11.

For Prada, the model predicted an **80% range of $549 to $1,145** from the photo alone. Across 71,515 test photos, 80.5% of list prices fell inside these ranges.

## Where the model went wrong

| | <img src="images/amir-slama-dress.jpg" width="150" alt="Red sleeveless dress"><br>Amir Slama dress | <img src="images/levis-bomber.jpg" width="150" alt="Brown suede bomber jacket"><br>Levi's Made &amp; Crafted | <img src="images/thom-browne-trousers.jpg" width="150" alt="Gray trousers with embroidered legs"><br>Thom Browne |
|:---|:---:|:---:|:---:|
| List price | **$141** | **$1,314** | **$11,371** |
| Photo alone | $274 | $622 | $2,956 |
| Photo and brand | $354 | $445 | $3,786 |

Even with the brand name, the model priced the dress at more than twice its list price. It valued the suede bomber and embroidered trousers at about a third of theirs.

## When the model couldn't name the brand

In a [separate experiment](../garment_pricing_engine/docs/VALUATION_REPORT.md), a second model returned "unknown" for both brands. It estimated each price by combining prices across likely brands.

| | <img src="images/eleventy-trousers.jpg" width="188" alt="Light pleated trousers"><br>Eleventy trousers | <img src="images/moncler-grenoble-jacket.jpg" width="188" alt="Red hooded puffer jacket"><br>Moncler Grenoble jacket |
|:---|:---:|:---:|
| List price | **$499** | **$2,093** |
| Estimate | $513 | $916 |
| 80% range | $211 to $1,400 | $286 to $3,055 |

Both ranges included the list price. The model was $14 high on the trousers and $1,177 low on the jacket.

[Photos and list prices from Farfetch](../README.md#data-and-credits) · [How we tested the main model](../master_price_predictor/report_figs.py)
