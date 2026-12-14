"""Compare matched random and feature-region jacket crops on held-out brands."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import Ridge

from experiment import MODEL_ID, collect, compare_rankings, features, load_encoder, resolve_device, scores


def locate_crops(item):
    with Image.open(item.image) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    preview = ImageOps.contain(image, (256, 256))
    rgb = np.asarray(preview, dtype=np.int16)
    corners = np.concatenate([patch.reshape(-1, 3) for patch in
                              (rgb[:8, :8], rgb[:8, -8:], rgb[-8:, :8], rgb[-8:, -8:])])
    background = np.median(corners, axis=0)
    foreground = np.max(np.abs(rgb - background), axis=2) >= 12
    gray = np.max(np.abs(rgb - 128), axis=2) <= 2
    ys, xs = np.where(foreground)
    if len(xs) < foreground.size * .07:
        return None
    x0, x1 = np.quantile(xs, [.01, .99])
    y0, y1 = np.quantile(ys, [.01, .99])
    width, height = x1 - x0, y1 - y0
    side = max(12, round(.24 * min(width, height)))
    half = side // 2

    def candidate(x, y):
        cx, cy = round(x0 + width * x), round(y0 + height * y)
        left, top = cx - half, cy - half
        if min(left, top) < 0 or left + side > preview.width or top + side > preview.height:
            return None
        region = np.s_[top:top + side, left:left + side]
        if foreground[region].mean() < .85 or gray[region].mean() > .20:
            return None
        return left, top

    # The central placket around mid-torso is a proxy for zipper/buttons.
    closure = next((box for y in (.56, .49, .63, .42)
                    if (box := candidate(.50, y)) is not None), None)
    # A front panel offset from the placket emphasizes fabric and visible stitching.
    fabric = next((box for x, y in ((.34, .44), (.66, .44), (.34, .52), (.66, .52))
                   if (box := candidate(x, y)) is not None), None)
    if closure is None or fabric is None:
        return None

    random_candidates = sorted({box for x in np.linspace(.16, .84, 17)
                                for y in np.linspace(.22, .80, 15)
                                if (box := candidate(x, y)) is not None} - {fabric, closure})
    if len(random_candidates) < 2:
        return None
    rng = random.Random(f"jacket-crops-42:{item.key}")
    random_boxes = rng.sample(random_candidates, 2)

    # All four patches have the same native-pixel size for each garment.
    scale_x, scale_y = image.width / preview.width, image.height / preview.height
    native_side = round(side * min(scale_x, scale_y))
    native_boxes = []
    for left, top in [*random_boxes, fabric, closure]:
        x = round((left + side / 2) * scale_x - native_side / 2)
        y = round((top + side / 2) * scale_y - native_side / 2)
        native_boxes.append((x, y, x + native_side, y + native_side))
    return image, tuple(native_boxes)


def overlap_count(boxes):
    """Count jackets where any random crop covers at least half of a target square."""
    random_boxes = boxes[:, :2, None, :]
    targets = boxes[:, None, 2:, :]
    lo = np.maximum(random_boxes[..., :2], targets[..., :2])
    hi = np.minimum(random_boxes[..., 2:], targets[..., 2:])
    common = np.maximum(hi - lo, 0).prod(axis=-1)
    area = (targets[..., 2:] - targets[..., :2]).prod(axis=-1)
    return int((2 * common >= area).any(axis=(1, 2)).sum())


def get_crops(items, out, batch_size, device):
    import torch

    device = resolve_device(device)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    cache = out / "crop-cache"
    cache.mkdir(exist_ok=True)
    checkpoint = os.environ.get("FASHION_DINO_CHECKPOINT", MODEL_ID)
    positions, boxes, chunks = [], [], []
    model = None
    for start in range(0, len(items), 64):
        subset = items[start:start + 64]
        image_stamps = [(item.key, str(item.image), item.image.stat().st_mtime_ns) for item in subset]
        digest = hashlib.sha256(json.dumps([checkpoint, "region-v1-168", image_stamps]).encode()).hexdigest()
        path = cache / f"{digest}.npz"
        if path.is_file():
            with np.load(path) as saved:
                # Older caches stored global positions. Recompute moved chunks.
                pos = saved["positions"]
                if np.all((pos >= start) & (pos < start + len(subset))):
                    positions.extend(pos)
                    boxes.extend(saved["boxes"])
                    chunks.append(saved["vectors"])
                    continue

        inputs, chunk_positions, chunk_boxes = [], [], []
        for i, item in enumerate(subset, start):
            located = locate_crops(item)
            if located is None:
                continue
            image, native_boxes = located
            chunk_positions.append(i)
            chunk_boxes.append(native_boxes)
            for box in native_boxes:
                pixels = image.crop(box).resize((168, 168), Image.Resampling.BICUBIC)
                inputs.append((np.asarray(pixels, dtype=np.float32) / 255).transpose(2, 0, 1))
        if not inputs:
            continue
        if model is None:
            print(f"Extracting 168 px crop embeddings on {device}", flush=True)
            model = load_encoder(checkpoint, device)
        embeddings = []
        with torch.inference_mode():
            for offset in range(0, len(inputs), batch_size):
                pixels = torch.from_numpy(np.stack(inputs[offset:offset + batch_size])).to(device)
                mean = pixels.new_tensor([.485, .456, .406])[None, :, None, None]
                std = pixels.new_tensor([.229, .224, .225])[None, :, None, None]
                vectors = model(pixel_values=(pixels - mean) / std).last_hidden_state[:, 0]
                embeddings.append(torch.nn.functional.normalize(vectors, dim=1).cpu().numpy())
        vectors = np.concatenate(embeddings).reshape(len(chunk_positions), 4, -1)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, positions=chunk_positions, boxes=chunk_boxes, vectors=vectors)
        temporary.replace(path)
        positions.extend(chunk_positions)
        boxes.extend(chunk_boxes)
        chunks.append(vectors)
        print(f"Crops processed for {start + len(subset)}/{len(items)} jackets", flush=True)
    if not chunks:
        raise SystemExit("No jackets had a complete crop set.")
    return np.array(positions), np.array(boxes), np.concatenate(chunks)


def audit(items, output):
    if not items:
        raise SystemExit("No training jackets available for the audit.")
    output.parent.mkdir(parents=True, exist_ok=True)
    sample = random.Random(191).sample(items, min(48, len(items)))
    sheet = Image.new("RGB", (760, len(sample) * 94), "white")
    draw = ImageDraw.Draw(sheet)
    kept = 0
    for i, item in enumerate(sample):
        located = locate_crops(item)
        top = i * 94
        draw.text((4, top + 28), str(i), fill="black")
        if located is None:
            draw.text((110, top + 28), "No complete crop set", fill="black")
            continue
        kept += 1
        image, boxes = located
        thumb = ImageOps.contain(image, (88, 88))
        sheet.paste(thumb, (32, top))
        for x, box, label in zip((136, 269, 402, 535), boxes, ("random 1", "random 2", "fabric", "closure")):
            crop = image.crop(box).resize((72, 72))
            sheet.paste(crop, (x, top))
            draw.text((x, top + 74), label, fill="black")
    sheet.save(output)
    print(f"Complete crops for {kept}/{len(sample)} audit images.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Directory containing manifest.csv and the garment images")
    source.add_argument("--image", type=Path, help="Inspect a single jacket with --audit-sheet")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("runs/us-jacket-detail"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--audit-sheet", type=Path)
    options = parser.parse_args()
    if options.batch_size < 1:
        parser.error("--batch-size must be positive")
    if options.image:
        if not options.audit_sheet:
            parser.error("--image requires --audit-sheet output.png")
        audit([SimpleNamespace(image=options.image, key=options.image.stem)], options.audit_sheet)
        return
    args = SimpleNamespace(data=options.data.resolve(), source="us2026", target="price_usd",
                           kind=None, masked_only=False, device=options.device, batch_size=options.batch_size)
    all_items, _ = collect(args)
    full_items = [item for split in ("train", "validation") for item in all_items if item.split == split]
    jacket_positions = [i for i, item in enumerate(full_items) if item.kind == "jacket"]
    jackets = [full_items[i] for i in jacket_positions]
    if options.audit_sheet:
        audit([item for item in jackets if item.split == "train"], options.audit_sheet)
        return

    options.out.mkdir(parents=True, exist_ok=True)
    positions, boxes, patches = get_crops(jackets, options.out, options.batch_size, options.device)
    full = features(full_items, args, crop=False)[np.asarray(jacket_positions)[positions]]
    matched = [jackets[i] for i in positions]
    train = np.array([item.split == "train" for item in matched])
    validation = [item for item in matched if item.split == "validation"]
    actual_train = np.array([item.price for item in matched])[train]
    if not train.any() or train.all():
        raise SystemExit("Need matched jackets in both training and validation.")
    predictions = {}
    variants = (
        ("full_image", full),
        ("full_plus_random", np.concatenate([full, patches[:, :2].mean(axis=1)], axis=1)),
        ("full_plus_targeted", np.concatenate([full, patches[:, 2:].mean(axis=1)], axis=1)),
    )
    for name, vectors in variants:
        head = Ridge(alpha=1.0).fit(vectors[train], np.log(actual_train))
        predictions[name] = np.exp(head.predict(vectors[~train]))
    metrics = {name: scores(validation, predicted) for name, predicted in predictions.items()}
    if not metrics["full_image"]["pairs_scored"]:
        raise SystemExit("No comparable validation pairs remain after selecting crops.")
    report = {
        "source": "us2026", "price_target": "price_usd", "category": "jacket", "evaluation": "validation",
        "eligible_jackets": Counter(item.split for item in jackets),
        "matched_jackets": Counter(item.split for item in matched),
        "crop_native_side_pixels_median": float(np.median(boxes[:, :, 2] - boxes[:, :, 0])),
        "validation_jackets_with_half_target_overlap": overlap_count(boxes[~train]),
        "models": metrics,
        "targeted_vs_random": compare_rankings(validation, predictions["full_plus_random"], predictions["full_plus_targeted"]),
        "targeted_vs_full": compare_rankings(validation, predictions["full_image"], predictions["full_plus_targeted"]),
        "random_vs_full": compare_rankings(validation, predictions["full_image"], predictions["full_plus_random"]),
    }
    (options.out / "jacket-detail-results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
