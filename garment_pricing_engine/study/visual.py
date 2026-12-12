"""Image loading and frozen 384px recognition encoder."""

import io
import os
import threading
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from transformers import SiglipVisionModel

from .common import artifact_root

_state = threading.local()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def archive_image(member):
    if not hasattr(_state, "archive"):
        _state.archive = zipfile.ZipFile(
            open(
                Path(os.environ["GARMENT_STUDY"]) / "export/images.zip",
                "rb",
                buffering=65536,
            )
        )
    with Image.open(io.BytesIO(_state.archive.read(member))) as image:
        return image.convert("RGB")


def load_image(path):
    if (
        os.environ.get("GARMENT_STUDY")
        and not Path(path).is_file()
        and str(path).startswith(("original/", "masked/"))
    ):
        return archive_image(str(path))
    with Image.open(path) as image:
        return image.convert("RGB")


class Encoder:
    def __init__(self):
        torch.use_deterministic_algorithms(True)
        self.model = (
            SiglipVisionModel.from_pretrained(
                artifact_root("recognition") / "stage1_v2/siglip",
                local_files_only=True,
                attn_implementation="sdpa",
                torch_dtype=torch.float16,
            )
            .eval()
            .cuda()
        )

    @torch.inference_mode()
    def __call__(self, image):
        a = (
            np.asarray(
                image.resize((384, 384), Image.Resampling.BICUBIC), dtype=np.float32
            )
            / 255.0
        )
        a = (a - 0.5) / 0.5
        y = self.model(torch.from_numpy(a).permute(2, 0, 1)[None].cuda().half())
        return y.pooler_output[0].cpu().numpy(), y.last_hidden_state[0].cpu().numpy()


def crop_box(prob, threshold, size):
    high = prob >= threshold
    if not high.any():
        return None
    lab, _ = label(high)
    y, x = np.where(lab == lab[np.unravel_index(prob.argmax(), prob.shape)])
    w, h = size
    return (
        int(max(0, x.min() - 1) * 14 * w / 384),
        int(max(0, y.min() - 1) * 14 * h / 384),
        min(w, int(np.ceil((x.max() + 2) * 14 * w / 384))),
        min(h, int(np.ceil((y.max() + 2) * 14 * h / 384))),
    )
