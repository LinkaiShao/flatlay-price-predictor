# Which costs more?

Pick A or B in each pair, then reveal the prices. The model saw one photo at a time and knew the garment type.
We kept every color of these six products out of training.

## Which white shirt costs $938?

The other costs $162. Neither has a visible logo.

<img src="images/shirts.jpg" width="500" alt="Two white shirts. A on the left has a curved hem. B on the right has a buttoned collar and a straighter hem.">

<details>
<summary>Reveal the shirt prices</summary>

**B is the Prada shirt.** The model priced it $162 too low. That's the entire price of shirt A.

| Shirt | Photo alone | With brand name | List price |
|---|---:|---:|---:|
| A · Boggi Milano | $165 | $163 | $162 |
| B · Prada | $776 | $949 | $938 |

How did the model get **$776**? It started at $469, the median shirt price.
Guessing Prada added $337. This shirt looked a little cheaper than a typical Prada shirt, so the model took off $30.

The $938 list price still fell inside the model's **80% range of $549 to $1,145**.
Without brand names, those ranges covered [80.5% of the 71,515 test prices](../README.md#results-held-out).

</details>

## Which velvet jacket costs nearly $5,000?

<img src="images/jackets.jpg" width="500" alt="Two burgundy velvet jackets with black lapels. A on the left has two buttons and pointed lapels. B on the right has one button and rounded lapels.">

<details>
<summary>Reveal the jacket prices</summary>

**A costs more than six times as much as B.**

| Jacket | Photo alone | List price |
|---|---:|---:|
| A · Brunello Cucinelli | $4,604 | $4,941 |
| B · Tagliatore | $792 | $744 |

See the tiny label inside B's collar? When we blurred that area in a separate test,
the model switched its guess from Tagliatore to Brunello Cucinelli. Its price estimate more than tripled.

</details>

## The shirt or the bomber?

The model put them $6 apart. The store put them $995 apart.

<img src="images/shirt-and-bomber.jpg" width="500" alt="A on the left is a blue and white striped shirt. B on the right is a brown bomber jacket with a dark collar.">

<details>
<summary>Reveal the shirt and bomber prices</summary>

**B.** If you picked the bomber, you beat the model.

| Garment | Photo alone | With brand name | List price |
|---|---:|---:|---:|
| A · PS Paul Smith shirt | $628 | $270 | $319 |
| B · Levi's Made & Crafted bomber | $622 | $445 | $1,314 |

With both brand names, the model got the order right. It also dropped its estimate for the suede bomber to $445,
leaving it **$869 short**.

</details>

Selected [test examples](../master_price_predictor/report_figs.py) from [Farfetch](../README.md#data-and-credits).
We rounded all prices to the nearest US dollar.
