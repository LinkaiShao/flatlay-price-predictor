import hashlib
import json
from pathlib import Path
from core import adapt_team, adapt_ridge, require


def records(path, root=None):
    """Normalize real receipts and locate the blind view without exposing filenames to the VLM."""
    path = Path(path)
    if path.is_dir():
        path = path / "receipts.jsonl"
    root = Path(root or path.parent).resolve()
    with path.open() as handle:
        if path.suffix == ".jsonl":
            data = [json.loads(s) for s in handle if s.strip()]
        else:
            data = json.load(handle)
            if isinstance(data, dict):
                data = [data]
    result, ids, hashes = [], set(), set()
    for raw in data:
        if "receipt_version" in raw:
            r = adapt_team(raw)
            inp = raw["inputs"]
            view = inp["photo_logo_grayed"] if raw["logo_tax"]["applicable"] else inp["photo"]
            image = (root / view).resolve()
            require(image.is_relative_to(root), "Image outside receipt directory")
            item = raw["receipt_id"]
            provenance = {"commit":raw["model"]["commit"], "pricing_photo_in_training":raw["model"]["photo_in_training_data"]}
        else:
            r = adapt_ridge(raw["receipt"])
            image = Path(raw["image"])
            image = image if image.is_absolute() else root / image
            item, provenance = raw["id"], {"partition":"brand-held-out validation"}
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        require(item not in ids and digest not in hashes, "Duplicate item ID or identical blind photo")
        ids.add(item)
        hashes.add(digest)
        result.append(dict(id=item, path=image, photo_sha256=digest, receipt=r, provenance=provenance))
    require(bool(result), "No items")
    return result
