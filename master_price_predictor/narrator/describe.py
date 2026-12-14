"""Show what SmolVLM sees in a garment photo, before and after filtering."""
import argparse
import json
from pathlib import Path

from generate_inputs import observe
from run import REVISION
from vision import approved, compatible, photo
from vlm import LocalVLM


def describe(model, image, category=None):
    # The model receives pixels and fixed questions only. Apply the category afterwards.
    raw, _ = observe(model, [image])[0]
    details = approved(raw)
    result = {"raw_answers": raw, "image_only": details}
    if category is not None:
        result["category"] = category
        result["after_category_filter"] = compatible(details, category)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--category", choices=["dress", "jacket", "pants", "shirt", "shorts"])
    parser.add_argument("--vlm", type=Path, help="Path to a local SmolVLM snapshot")
    args = parser.parse_args()
    image = photo(args.image)
    if args.vlm is None:
        from huggingface_hub import snapshot_download
        args.vlm = snapshot_download("HuggingFaceTB/SmolVLM-256M-Instruct", revision=REVISION)
    print(json.dumps(describe(LocalVLM(args.vlm), image, args.category), indent=2))


if __name__ == "__main__":
    main()
