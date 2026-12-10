"""Jintong Hou's garment-price narrator, merged into the flat-lay price predictor (SGN-017 5.24).

Source: huggingface.co/Jintong11221177/garment-price-narrator @ 9b70c2b, vendored in narrator/ (see narrator/NOTICE.md;
one marked block in narrator/core.py admits the predictor's third regime). A receipt (receipt.py) and the photo go in;
one explanation comes out, built only from receipt-grounded sentences and checked sentence by sentence against the
receipt (narration.verify). Free model text is never published.

Her protocol, unchanged:
  1. image only: SmolVLM-256M answers four questions about cut, tailoring, hardware and surface. It sees the
     logo-grayed photo when the receipt has a logo tax (so it cannot read the brand), else the original;
  2. the answers are kept only where they name one allowed detail (vision.approved), and details that cannot belong
     to the garment type are dropped (vision.compatible);
  3. the same model picks between two fixed phrasings at three points; the note is verified before it is returned.

    from narrate import Narrator
    nar = Narrator()                                   # SmolVLM-256M-Instruct @ d039ab0; CPU is enough
    notes = nar.explain(receipts, photos)              # photos: what the reader sees (see above), PIL images or paths
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NARR = os.path.join(HERE, "narrator")
VLM_REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
VLM_REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"      # her run.py REVISION


def _mods():
    if NARR not in sys.path:
        sys.path.insert(0, NARR)
    import core
    import generate_inputs
    import narration
    import vision
    import vlm
    return core, vision, narration, generate_inputs, vlm


def _view(ph):
    from PIL import Image, ImageOps
    _, vision, _, _, _ = _mods()
    if isinstance(ph, Image.Image):
        return ImageOps.contain(ImageOps.exif_transpose(ph).convert("RGB"), (256, 256))
    return vision.photo(ph)


def reader_photo(receipt, photo, logo_grayed_photo=None):
    """the photo her reader sees: the logo-grayed copy when the receipt has a logo tax, else the original."""
    return logo_grayed_photo if receipt.get("logo_tax", {}).get("applicable") and logo_grayed_photo is not None else photo


class Narrator:
    def __init__(self, vlm_path=None, cache_dir=None):
        _, _, _, _, vlm = _mods()
        if vlm_path is None:
            from huggingface_hub import snapshot_download
            vlm_path = snapshot_download(VLM_REPO, revision=VLM_REVISION, cache_dir=cache_dir)
        self.model = vlm.LocalVLM(vlm_path)

    def explain(self, receipts, photos, batch_size=6):
        """receipts: receipt dicts with a "model" block (receipt.receipts adds it); photos: one per receipt, the reader's
        view (reader_photo). -> the verified notes, in order; raises ValueError if a note fails verification."""
        core, vision, narration, gi, _ = _mods()
        notes = []
        for s in range(0, len(receipts), batch_size):
            rr, ph = receipts[s:s + batch_size], [_view(p) for p in photos[s:s + batch_size]]
            rows = [dict(receipt=core.adapt_team(r)) for r in rr]
            for row, (raw, _) in zip(rows, gi.observe(self.model, ph), strict=True):
                row["visual_raw"] = raw
                row["visual"] = vision.compatible(vision.approved(raw), row["receipt"]["category"])
            for c in range(0, len(rows), 3):          # her benchmark composes in groups of min(3, batch size) (evaluation.finish)
                grp = rows[c:c + 3]
                for row, note in zip(grp, narration.compose(self.model, grp), strict=True):
                    assert narration.verify(note, row["visual"], row["receipt"])
                    notes.append(dict(note=note, visual=row["visual"]))
        return notes
