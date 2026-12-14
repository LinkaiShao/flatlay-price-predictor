"""Build pricing receipts from the frozen Task 3 model and Farfetch U.S. validation."""
import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment import collect, features


def price_receipt(masked, original, reference, average, weights, intercept):
    """Allocate the dollar change along the straight path from the reference embedding."""
    delta = (masked - reference) * weights
    total = float(delta.sum())
    reference_price = float(np.exp(reference @ weights + intercept))
    scale = reference_price * (np.expm1(total) / total if total else 1.0)
    contributions = scale * delta
    prediction = round(float(np.exp(masked @ weights + intercept)) * 100)
    original_prediction = round(float(np.exp(original @ weights + intercept)) * 100)
    top = np.argsort(-abs(contributions), kind="stable")[:3]
    drivers = [{"dimension": int(i), "delta_cents": round(float(contributions[i]) * 100)} for i in top]
    reference_cents = round(reference_price * 100)
    return {
        "category_average_cents": round(average * 100),
        "prediction_cents": prediction,
        "reference_price_cents": reference_cents,
        "reference_offset_cents": reference_cents - round(average * 100),
        "drivers": drivers,
        "other_embedding_delta_cents": prediction - reference_cents - sum(d["delta_cents"] for d in drivers),
        "unmasked_prediction_cents": original_prediction,
        "mask_delta_cents": prediction - original_prediction,
        "brand_status": "not supplied to the pricing model",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("runs/us-baseline/predictions.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/us-baseline/ridge-head.json"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    settings = SimpleNamespace(data=args.data.resolve(), source="us2026", kind=None, masked_only=False,
                               target="price_usd", device="cpu", batch_size=16)
    items, _ = collect(settings)
    training = [item for item in items if item.split == "train"]
    validation = [item for item in items if item.split == "validation"]
    checkpoint = json.loads(args.checkpoint.read_text())
    if checkpoint["target"] != settings.target or checkpoint["market"] != settings.source:
        parser.error("Expected the U.S. listing-price checkpoint.")
    if len(training) != checkpoint["training_garments"]:
        parser.error("Training set does not match the exported ridge head.")
    weights = np.array(checkpoint["coefficients"], dtype=np.float32)
    intercept = np.float32(checkpoint["intercept"])
    all_features = features(training + validation, settings, crop=False)
    with args.predictions.open() as handle:
        saved = {row["garment_id"]: float(row["dinov2_full_ridge"]) for row in csv.DictReader(handle)}
    calculated = np.exp(all_features[len(training):] @ weights + intercept)
    np.testing.assert_allclose(calculated, [saved[item.key] for item in validation], rtol=2e-6)

    by_category = defaultdict(list)
    for i, item in enumerate(training):
        by_category[item.kind].append(i)
    references = {category: (all_features[indices].mean(axis=0),
                             np.mean([training[i].price for i in indices]))
                  for category, indices in by_category.items()}
    with (settings.data / "manifest.csv").open() as handle:
        originals = {f'{row["source"]}:{row["sku"]}': settings.data / row["with_logo"]
                     for row in csv.DictReader(handle) if row["with_logo"]}
    rng = np.random.default_rng(42)
    selected = []
    for category in sorted(references):
        eligible = [i for i, item in enumerate(validation)
                    if item.kind == category and item.key in originals and originals[item.key].is_file()]
        if len(eligible) < 40:
            parser.error(f"Need 40 validation garments with original images for {category}.")
        selected.extend(int(i) for i in rng.choice(eligible, 40, replace=False))
    rng.shuffle(selected)
    edited = [i for i in selected if validation[i].masked]
    unmasked = features([replace(validation[i], image=originals[validation[i].key])
                         for i in edited], settings, crop=False) if edited else []
    unmasked_by_index = dict(zip(edited, unmasked))
    rows = []
    for number, i in enumerate(selected, 1):
        item = validation[i]
        masked = all_features[len(training) + i]
        reference, average = references[item.kind]
        receipt = price_receipt(masked, unmasked_by_index.get(i, masked), reference, average, weights, intercept)
        receipt["category"] = item.kind
        receipt["logo_edit_recorded"] = item.masked
        rows.append({"id": f"G{number:03}", "image": str(item.image), "receipt": receipt})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {len(rows)} receipts, including {len(edited)} image pairs with logo edits.", flush=True)


if __name__ == "__main__":
    main()
