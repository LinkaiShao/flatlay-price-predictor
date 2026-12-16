"""Evaluate image-only price ranking on held-out Farfetch brands."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
MODEL_ID = "facebook/dinov2-small"


@dataclass(frozen=True)
class Item:
    key: str
    brand_id: str
    source: str
    kind: str
    price: float
    image: Path
    masked: bool
    split: str


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing manifest.csv and the garment images")
    parser.add_argument("--out", type=Path, default=Path("runs/us-baseline"))
    parser.add_argument("--source", choices=["us2026", "sg2023", "all"], default="us2026")
    parser.add_argument("--target", choices=["price_usd", "original_usd"], default="price_usd")
    parser.add_argument("--kind", choices=["dress", "jacket", "pants", "shirt", "shorts"])
    parser.add_argument("--masked-only", action="store_true", help="Keep only images actually edited by the logo masker.")
    parser.add_argument("--limit-per-split", type=int, help="Run a small smoke test, retaining groups for pair scoring.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--crop", action="store_true", help="Also compare full-image + center-crop embeddings.")
    parser.add_argument("--pairwise", action="store_true", help="Compare a full-image pairwise ranking head with ridge regression.")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--test", action="store_true", help="Use the reserved test brands after choosing settings on validation.")
    parser.add_argument("--baseline-predictions", type=Path, help="Optional CSV of garment_id,predicted_usd from the team model, using this split.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit_per_split is not None and args.limit_per_split < 2):
        parser.error("Batch size must be positive and a smoke split needs at least two items.")
    if args.test and args.limit_per_split:
        parser.error("Use the complete test partition for final scoring.")
    return args


def brand_key(name):
    normalized = " ".join(unicodedata.normalize("NFKC", name).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:20] if normalized else ""


def collect(args):
    with (args.data / "manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    for row in records:
        row["brand_id"] = brand_key(row["brand"])
    brands = sorted({row["brand_id"] for row in records} - {""})
    random.Random(42).shuffle(brands)
    train_end, validation_end = int(.70 * len(brands)), int(.85 * len(brands))
    splits = dict.fromkeys(brands[:train_end], "train")
    splits.update(dict.fromkeys(brands[train_end:validation_end], "validation"))
    splits.update(dict.fromkeys(brands[validation_end:], "test"))

    items, excluded = [], Counter()
    for row in records:
        if args.source != "all" and row["source"] != args.source:
            continue
        if args.kind and row["type"] != args.kind:
            continue
        if not row["no_logo"]:
            excluded["no_logo_image_unavailable"] += 1
            continue
        if not row["brand_id"]:
            excluded["unknown_brand"] += 1
            continue
        masked = int(row["n_logos_grayed"]) > 0
        if args.masked_only and not masked:
            excluded["no_logo_edit_needed"] += 1
            continue
        try:
            price = float(row[args.target])
        except ValueError:
            price = math.nan
        if not math.isfinite(price) or price <= 0:
            excluded["missing_or_invalid_price"] += 1
            continue
        image = args.data / row["no_logo"]
        if not image.is_file():
            excluded["missing_image_file"] += 1
            continue
        brand = row["brand_id"]
        items.append(Item(f'{row["source"]}:{row["sku"]}', brand, row["source"],
                          row["type"], price, image, masked, splits[brand]))
    if len({item.key for item in items}) != len(items):
        raise SystemExit("The manifest contains duplicate source/SKU keys. Resolve them before scoring.")
    return items, excluded


def groups(items):
    result = defaultdict(list)
    for index, item in enumerate(items):
        result[item.brand_id, item.kind, item.source].append(index)
    return result


def smoke_subset(items, limit):
    if limit is None:
        return items
    rng = random.Random(42)
    buckets = list(groups(items).values())
    rng.shuffle(buckets)
    comparable = [bucket for bucket in buckets if len({items[i].price for i in bucket}) > 1]
    selected = []
    for bucket in comparable + buckets:
        if len(selected) >= limit:
            break
        if bucket in comparable and any(i in selected for i in bucket):
            continue
        shuffled = rng.sample(bucket, len(bucket))
        if bucket in comparable and len({items[i].price for i in shuffled[:2]}) == 1:
            swap = next(i for i in range(2, len(shuffled)) if items[shuffled[i]].price != items[shuffled[0]].price)
            shuffled[1], shuffled[swap] = shuffled[swap], shuffled[1]
        selected.extend(shuffled[:limit - len(selected)])
    return [items[i] for i in sorted(selected)]


def comparable_pairs(values):
    counts = Counter(values)
    return math.comb(len(values), 2) - sum(math.comb(count, 2) for count in counts.values())


def summary(items):
    buckets = groups(items)
    comparable = {key: comparable_pairs([items[i].price for i in indices])
                  for key, indices in buckets.items()}
    return {
        "items": len(items),
        "brands": len({item.brand_id for item in items}),
        "brands_with_comparable_pairs": len({key[0] for key, count in comparable.items() if count}),
        "pairs": sum(comparable.values()),
        "edited_logo_images": sum(item.masked for item in items),
        "categories": dict(Counter(item.kind for item in items)),
        "sources": dict(Counter(item.source for item in items)),
    }


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def resolve_device(device):
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_encoder(checkpoint, device):
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        checkpoint, cache_dir=Path(__file__).resolve().parent / "model-cache",
        revision=MODEL_REVISION if checkpoint == MODEL_ID else None,
        use_safetensors=True, attn_implementation="eager",
    ).eval().to(device)


def features(items, args, crop):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    cache_root = Path(__file__).resolve().parent / "model-cache"
    cache_root.mkdir(exist_ok=True)
    checkpoint = os.environ.get("FASHION_DINO_CHECKPOINT", MODEL_ID)
    identity = f"{checkpoint}|224-pad-imagenet-v1|center-crop={crop}"
    device = resolve_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = None
    chunks = []
    for start in range(0, len(items), 256):
        batch_items = items[start:start + 256]
        stat = [item.image.stat() for item in batch_items]
        stamps = [(str(item.image), entry.st_size, entry.st_mtime_ns)
                  for item, entry in zip(batch_items, stat)]
        digest = hashlib.sha256(json.dumps([identity, stamps]).encode()).hexdigest()
        cached = cache_root / f"{digest}.npy"
        if cached.is_file():
            chunks.append(np.load(cached, allow_pickle=False))
            continue
        if model is None:
            print(f"Loading {checkpoint} on {device} ({'crop' if crop else 'full image'})", flush=True)
            model = load_encoder(checkpoint, device)
        embeddings = []
        for offset in range(0, len(batch_items), args.batch_size):
            pixels = []
            for item in batch_items[offset:offset + args.batch_size]:
                with Image.open(item.image) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                if crop:
                    w, h = image.size
                    image = image.crop((w // 5, h // 5, w - w // 5, h - h // 5))
                resized = ImageOps.pad(image, (224, 224), Image.Resampling.BICUBIC, color=(124, 116, 104))
                rgb = np.asarray(resized, dtype=np.float32) / np.float32(255)
                pixels.append(rgb.transpose(2, 0, 1))
            inputs = torch.from_numpy(np.stack(pixels)).to(device)
            mean = inputs.new_tensor([.485, .456, .406])[None, :, None, None]
            std = inputs.new_tensor([.229, .224, .225])[None, :, None, None]
            with torch.inference_mode():
                vector = model(pixel_values=(inputs - mean) / std).last_hidden_state[:, 0]
                embeddings.append(torch.nn.functional.normalize(vector, dim=1).cpu().numpy())
        chunk = np.concatenate(embeddings)
        temporary = cached.with_name(f"{digest}.{os.getpid()}.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, chunk, allow_pickle=False)
        temporary.replace(cached)
        chunks.append(chunk)
        print(f"Embedded {min(start + len(batch_items), len(items))}/{len(items)}", flush=True)
    return np.concatenate(chunks)


def brand_pairwise_accuracies(items, predicted):
    from scipy.stats import kendalltau

    by_brand = defaultdict(lambda: [0.0, 0])
    for (brand, _, _), indices in groups(items).items():
        actual = [items[i].price for i in indices]
        guesses = [float(predicted[i]) for i in indices]
        eligible = comparable_pairs(actual)
        if not eligible:
            continue
        guess_pairs = comparable_pairs(guesses)
        # tau-b times its denominator gives concordant minus discordant pairs.
        net_correct = 0.0
        if guess_pairs:
            net_correct = kendalltau(actual, guesses).statistic * math.sqrt(eligible * guess_pairs)
        by_brand[brand][0] += (eligible + net_correct) / 2
        by_brand[brand][1] += eligible
    return {brand: (wins / count, count) for brand, (wins, count) in by_brand.items()}


def scores(items, predicted, ranking_scores=None):
    by_brand = brand_pairwise_accuracies(items, predicted if ranking_scores is None else ranking_scores)
    return {
        "brand_macro_pairwise_accuracy": statistics.mean(accuracy for accuracy, _ in by_brand.values()) if by_brand else None,
        "mae_usd": statistics.mean(abs(item.price - float(guess)) for item, guess in zip(items, predicted)),
        "brands_scored": len(by_brand),
        "pairs_scored": sum(count for _, count in by_brand.values()),
    }


def fit_pairwise(train, training_vectors, evaluation_vectors):
    import numpy as np
    from sklearn.linear_model import LinearRegression, LogisticRegression

    pairs_by_brand = defaultdict(list)
    for (brand, _, _), indices in groups(train).items():
        for first, second in combinations(indices, 2):
            if train[first].price != train[second].price:
                expensive, cheap = sorted((first, second), key=lambda index: train[index].price, reverse=True)
                pairs_by_brand[brand].append((expensive, cheap))
    if not pairs_by_brand:
        raise SystemExit("Pairwise training requires at least one unequal-price pair in training.")

    pairs = np.array([pair for brand_pairs in pairs_by_brand.values() for pair in brand_pairs])
    weights = np.concatenate([np.full(len(brand_pairs), 1 / len(brand_pairs))
                              for brand_pairs in pairs_by_brand.values()])
    weights /= weights.mean()
    differences = training_vectors[pairs[:, 0]] - training_vectors[pairs[:, 1]]
    # A symmetric reversal supplies both labels without duplicating the feature matrix.
    # With no intercept, reversing a difference also reverses its logit.
    labels = np.arange(len(pairs)) % 2
    if len(pairs) == 1:
        differences = np.concatenate([differences, -differences])
        labels = np.array([1, 0])
        weights = np.repeat(weights / 2, 2)
    else:
        differences[labels == 0] *= -1
    ranker = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000, tol=1e-6)
    ranker.fit(differences, labels, sample_weight=weights)

    coefficients = ranker.coef_[0]
    score_train = training_vectors @ coefficients
    score_evaluation = evaluation_vectors @ coefficients
    log_prices = np.log([item.price for item in train])
    # Fit dollars separately because the pairwise loss learns only ordering.
    calibrator = LinearRegression(positive=True).fit(score_train[:, None], log_prices)
    dollars = np.exp(calibrator.predict(score_evaluation[:, None]))
    return score_evaluation, dollars, {"training_pairs": len(pairs), "training_brands": len(pairs_by_brand),
                                       "log_price_calibration_slope": float(calibrator.coef_[0])}


def compare_rankings(items, baseline, candidate):
    import numpy as np

    baseline_accuracy = brand_pairwise_accuracies(items, baseline)
    candidate_accuracy = brand_pairwise_accuracies(items, candidate)
    gains = np.array([candidate_accuracy[brand][0] - accuracy
                      for brand, (accuracy, _) in baseline_accuracy.items()])
    bootstrap = np.random.default_rng(42).choice(gains, size=(10000, len(gains)), replace=True).mean(axis=1)
    return {
        "gain_percentage_points": float(100 * gains.mean()),
        "paired_brand_bootstrap_95_percent_interval_percentage_points": (100 * np.quantile(bootstrap, [.025, .975])).tolist(),
    }


def main():
    args = arguments()
    args.data = args.data.resolve()
    items, excluded = collect(args)
    partitions = {split: [item for item in items if item.split == split]
                  for split in ("train", "validation", "test")}
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "split.csv", ["garment_id", "brand_id", "category", "source", "split"],
              ((item.key, item.brand_id, item.kind, item.source, item.split) for item in items))
    audit = {"manifest": str(args.data / "manifest.csv"), "source": args.source,
             "target": args.target, "excluded": dict(excluded),
             "splits": {split: summary(part) for split, part in partitions.items()}}
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    if args.audit_only:
        return

    import numpy as np
    from sklearn.linear_model import Ridge

    evaluation = "test" if args.test else "validation"
    train_and_validation = partitions["train"] + partitions["validation"] if args.test else partitions["train"]
    train = smoke_subset(train_and_validation, args.limit_per_split)
    evaluate = smoke_subset(partitions[evaluation], args.limit_per_split)
    if len(train) < 2 or not summary(evaluate)["pairs"]:
        raise SystemExit("This configuration needs at least two training items and one unequal-price evaluation pair.")
    all_items = train + evaluate
    train_prices = [item.price for item in train]
    median = statistics.median(train_prices)
    category_prices = defaultdict(list)
    for item in train:
        category_prices[item.kind].append(item.price)
    category_medians = {kind: statistics.median(values) for kind, values in category_prices.items()}
    predictions = {
        "training_median": np.full(len(evaluate), median),
        "category_median_diagnostic": np.array([category_medians.get(item.kind, median) for item in evaluate]),
    }
    full = features(all_items, args, crop=False)
    inputs = {"dinov2_full_ridge": full}
    if args.crop:
        inputs["dinov2_full_crop_ridge"] = np.concatenate([full, features(all_items, args, crop=True)], axis=1)
    for name, vectors in inputs.items():
        ridge = Ridge(alpha=1.0)
        ridge.fit(vectors[:len(train)], np.log(train_prices))
        predictions[name] = np.exp(ridge.predict(vectors[len(train):]))
        if name == "dinov2_full_ridge":
            # Inference consumes only the full-view vector. Keep training artifacts local.
            head = {
                "encoder": MODEL_ID, "revision": MODEL_REVISION,
                "preprocessing": "224-pad-imagenet-v1", "target": args.target,
                "market": args.source, "training_garments": len(train), "alpha": ridge.alpha,
                "coefficients": ridge.coef_.tolist(), "intercept": float(ridge.intercept_),
            }
            (args.out / "ridge-head.json").write_text(json.dumps(head, indent=2) + "\n")
    ranking_scores = {}
    pairwise_details = None
    if args.pairwise:
        name = "dinov2_full_pairwise"
        ranking_scores[name], predictions[name], pairwise_details = fit_pairwise(train, full[:len(train)], full[len(train):])
    if args.baseline_predictions:
        with args.baseline_predictions.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        lookup = {row["garment_id"]: float(row["predicted_usd"]) for row in rows}
        if len(lookup) != len(rows) or any(item.key not in lookup or not math.isfinite(lookup[item.key]) for item in evaluate):
            raise SystemExit("Team predictions must contain one finite predicted_usd per scored garment_id.")
        predictions["team_pooled_model"] = np.array([lookup[item.key] for item in evaluate])
    results = {name: scores(evaluate, pred, ranking_scores.get(name)) for name, pred in predictions.items()}
    output = {"source": args.source, "price_target": args.target,
              "evaluation": evaluation, "smoke": args.limit_per_split is not None,
              "training_items": len(train), "evaluation_items": len(evaluate), "models": results}
    output["full_ridge_by_category"] = {}
    for category in sorted({item.kind for item in evaluate}):
        indices = [i for i, item in enumerate(evaluate) if item.kind == category]
        output["full_ridge_by_category"][category] = scores(
            [evaluate[i] for i in indices], predictions["dinov2_full_ridge"][indices])
    if pairwise_details is not None:
        output["pairwise_training"] = pairwise_details
        output["pairwise_vs_full_image_ridge"] = compare_rankings(
            evaluate, predictions["dinov2_full_ridge"], ranking_scores["dinov2_full_pairwise"])
        if "team_pooled_model" in predictions:
            output["pairwise_vs_team_pooled_model"] = compare_rankings(
                evaluate, predictions["team_pooled_model"], ranking_scores["dinov2_full_pairwise"])
    (args.out / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    rank_columns = {f"{name}_score": values for name, values in ranking_scores.items()}
    outputs = {**predictions, **rank_columns}
    write_csv(args.out / "predictions.csv", ["garment_id", "brand_id", "category", "source", "actual_usd", *outputs],
              ((item.key, item.brand_id, item.kind, item.source, item.price,
                *(float(pred[i]) for pred in outputs.values())) for i, item in enumerate(evaluate)))
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
