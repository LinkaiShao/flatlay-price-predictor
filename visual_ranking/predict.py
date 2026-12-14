"""Predict listing prices from logo-masked garment photos."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/us-baseline/ridge-head.json"),
                        help="Full-image ridge head exported by experiment.py")
    parser.add_argument("--encoder-dir", type=Path, help="Use a local copy of the pinned DINOv2 encoder.")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModel

    if not args.checkpoint.is_file():
        parser.error("Run experiment.py first or supply --checkpoint /path/to/ridge-head.json")
    checkpoint = json.loads(args.checkpoint.read_text())
    if checkpoint["preprocessing"] != "224-pad-imagenet-v1":
        parser.error("Checkpoint uses unsupported image preprocessing")
    if args.encoder_dir:
        model = AutoModel.from_pretrained(args.encoder_dir, local_files_only=True,
                                          use_safetensors=True, attn_implementation="eager")
    else:
        model = AutoModel.from_pretrained(checkpoint["encoder"], revision=checkpoint["revision"],
                                          use_safetensors=True, attn_implementation="eager")
    model.eval()
    torch.set_num_threads(4)
    coefficients = np.asarray(checkpoint["coefficients"], dtype=np.float32)
    intercept = np.float32(checkpoint["intercept"])
    predictions = []
    with torch.inference_mode():
        for path in args.images:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            resized = ImageOps.pad(image, (224, 224), Image.Resampling.BICUBIC, color=(124, 116, 104))
            rgb = np.asarray(resized, dtype=np.float32) / np.float32(255)
            pixels = torch.from_numpy(rgb.transpose(2, 0, 1)[None])
            mean = pixels.new_tensor([.485, .456, .406])[None, :, None, None]
            std = pixels.new_tensor([.229, .224, .225])[None, :, None, None]
            vector = model(pixel_values=(pixels - mean) / std).last_hidden_state[:, 0]
            embedding = torch.nn.functional.normalize(vector, dim=1).numpy()[0]
            log_price = embedding @ coefficients + intercept
            predictions.append({"image": str(path), "ranking_score": float(log_price),
                                "predicted_usd": round(float(np.exp(log_price)), 2)})
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
