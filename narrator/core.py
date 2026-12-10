"""Adapt the two real receipt schemas. All prices below the adapters are integer cents."""
from decimal import Decimal
import re

TEAM = "linsha1/flatlay-price-predictor"
RIDGE = "dinov2-small/task3-ridge"
TYPES = {"jacket", "dress", "shirt", "pants", "shorts"}
FACTORS = {
    "brand_price_history": "The brand’s pricing history for this category",
    "listed_line": "The listed product line",
    "garment_vs_brand": "The garment’s visual position within the estimated brand lineup",
    "brand_signals_in_photo": "Brand cues in the photo",
    "brand_recognised_from_photo": "The price level associated with the photo-based brand guess",
    "reference_offset": "The shift from the category mean to the model reference",
    "rest": "The remaining image features combined",
}
BRANDS = {
    "given": "The predictor used the supplied brand.",
    "inferred": "The predictor used a photo-based brand guess. The identity is unconfirmed.",
    "unrecognized": "The supplied name was unrecognized. The predictor used its photo-only estimate.",
    "blind": "The pricing model received no brand identity.",
}
# --- SGN-017 merge (5.24): the predictor's third regime, a named brand it has no price history for, priced with
# Wai Han's external price catalogs. One new factor, one new brand status, its factor set. Nothing else changed.
NAMED = "photo + named brand, other shops' prices"
FACTORS["brand_price_other_shops"] = "Other shops’ prices for the brand in this category"
BRANDS["given_external"] = ("The predictor used the supplied brand. It has no price history of its own for that brand, "
                            "so it used other shops’ prices.")
EXPECTED = {"given": {"brand_price_history", "listed_line", "garment_vs_brand", "brand_signals_in_photo"},
            "inferred": {"brand_recognised_from_photo", "garment_vs_brand"},
            "unrecognized": {"brand_recognised_from_photo", "garment_vs_brand"},
            "given_external": {"brand_price_other_shops", "garment_vs_brand", "brand_signals_in_photo"}}
# --- end SGN-017 merge
LIMIT = "A flat photo cannot establish fiber composition or construction quality."
BRIDGE = "The receipt groups visual evidence together, so it assigns no separate dollar value to an individual detail."
NO_MASK = "No logo edit was recorded, so a masking effect is unavailable."


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cents(value):
    d = Decimal(str(value)) * 100
    require(d.is_finite() and d == d.to_integral_value(), "Amount must have cent precision")
    return int(d)


def usd(n):
    sign = "-" if n < 0 else ""
    n = abs(n)
    return f"{sign}${n // 100:,}.{n % 100:02d}"


def validate(r):
    require(r["category"] in TYPES and r["brand"] in BRANDS, "Unknown category or regime")
    require(r["source"] in (TEAM, RIDGE), "Unknown predictor")
    levels = [r["base"], r["pred"]]
    if r["interval"] is not None:
        low, high = r["interval"]
        levels += [low, high]
        require(low <= high, "Inverted interval")
    require(all(type(n) is int and n > 0 for n in levels), "Prices must be positive integer cents")
    lines = r["lines"]
    require(all(type(n) is int for n in lines.values()), "Invalid factor amount")
    if r["source"] == TEAM:
        require(r["brand"] != "blind" and r["stat"] == "median" and r["interval"] is not None, "Incorrect team regime")
        expected = EXPECTED[r["brand"]]   # SGN-017 merge: was the two-regime conditional
        require(set(lines) == expected, "Unexpected team factors")
    else:
        require(r["brand"] == "blind" and r["stat"] == "mean" and r["interval"] is None, "Incorrect ridge regime")
        dims = [k for k in lines if re.fullmatch(r"dim_\d+", k)]
        require(len(dims) == 3 and all(0 <= int(k[4:]) < 384 for k in dims)
                and set(lines) == set(dims) | {"reference_offset", "rest"}, "Unexpected ridge components")
    require(r["base"] + sum(lines.values()) == r["pred"], "Dollar contributions do not reconcile")
    change = r["mask_change"]
    if change is not None:
        require(type(change) is int and type(r["original"]) is int and type(r["grayed"]) is int
                and min(r["original"], r["grayed"]) > 0, "Invalid logo pair")
        require(r["grayed"] - r["original"] == change, "Incorrect mask direction or value")
        require(r["pred"] == (r["original"] if r["source"] == TEAM else r["grayed"]), "Logo pair anchored to wrong image")
    else:
        require(r["original"] is None and r["grayed"] is None, "Mask values without an edit")
    return r


def adapt_team(raw):
    require(raw["receipt_version"] == "1.0" and raw["model"]["repo"] == TEAM, "Unsupported receipt")
    inputs, math, price, logo = (raw[k] for k in ("inputs","math","price","logo_tax"))
    regime = raw["model"]["regime"]
    require(regime in ("photo", "photo + brand", NAMED), "Unknown model regime")   # SGN-017 merge: + NAMED
    if regime == NAMED:                                                             # SGN-017 merge
        require(bool(inputs["brand_given"]), "Supplied brand missing")
        brand = "given_external"
    elif regime == "photo + brand":
        require(bool(inputs["brand_given"] and inputs["brand_family"]), "Supplied brand missing")
        brand = "given"
    else:
        brand = "unrecognized" if inputs.get("brand_given") else "inferred"
    require("median" in math["start"]["label"].lower(), "Unknown reference statistic")
    require(cents(math["total_usd"]) == cents(price["predicted_usd"]), "Inconsistent prediction")
    lines = {d["factor"]: cents(d["usd"]) for d in math["lines"]}
    require(len(lines) == len(math["lines"]), "Repeated factor")
    require(type(logo["applicable"]) is bool, "Invalid mask status")
    edited = logo["applicable"]
    require(edited or cents(logo["usd"]) == 0, "Nonzero unavailable logo tax")
    return validate(dict(source=TEAM, category=inputs["garment_type"], brand=brand, stat="median",
                         base=cents(math["start"]["usd"]), pred=cents(price["predicted_usd"]),
                         interval=[cents(v) for v in price["range_80_usd"]], lines=lines,
                         mask_change=-cents(logo["usd"]) if edited else None,
                         original=cents(logo["price_with_logo_usd"]) if edited else None,
                         grayed=cents(logo["price_logo_grayed_usd"]) if edited else None))


def adapt_ridge(raw):
    require(raw["brand_status"] == "not supplied to the pricing model", "Unexpected ridge brand status")
    require(raw["category_average_cents"] + raw["reference_offset_cents"] == raw["reference_price_cents"], "Reference error")
    require(type(raw["logo_edit_recorded"]) is bool, "Invalid edit flag")
    edit = raw["logo_edit_recorded"]
    p, u, d = (raw[k] for k in ("prediction_cents","unmasked_prediction_cents","mask_delta_cents"))
    require(p-u == d and (edit or d == 0), "Invalid ridge image pair")
    lines = {f"dim_{x['dimension']}": x["delta_cents"] for x in raw["drivers"]}
    lines.update(reference_offset=raw["reference_offset_cents"], rest=raw["other_embedding_delta_cents"])
    return validate(dict(source=RIDGE, category=raw["category"], brand="blind", stat="mean",
                         base=raw["category_average_cents"], pred=p, interval=None, lines=lines,
                         mask_change=d if edit else None, original=u if edit else None, grayed=p if edit else None))


def label(key):
    return FACTORS[key] if key in FACTORS else f"Image embedding dimension {int(key[4:])}"


def ranked(r):
    return sorted(r["lines"], key=lambda k: (-abs(r["lines"][k]), k))


def compact(r):
    """Only facts available at inference. Both narration arms receive this same pricing information."""
    return dict(garment=r["category"], category_statistic=r["stat"], reference_USD=usd(r["base"]),
                predicted_list_USD=usd(r["pred"]), range_80_USD=[usd(n) for n in r["interval"]] if r["interval"] else None,
                brand_status=BRANDS[r["brand"]], factors_by_absolute_effect=[
                    [label(k), usd(r["lines"][k])] for k in ranked(r)],
                change_from_graying_USD=usd(r["mask_change"]) if r["mask_change"] is not None else None)
