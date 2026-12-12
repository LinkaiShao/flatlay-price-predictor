"""Frozen 384px encoder and spatial localizer for an original-resolution RGB image."""

from functools import lru_cache
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from scipy.ndimage import label
from transformers import SiglipVisionModel

from .common import shared_root, asset

CUTOFF = 0.9245250821113586
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class Encoder:
    def __init__(self):
        torch.use_deterministic_algorithms(True)
        self.model = (
            SiglipVisionModel.from_pretrained(
                shared_root() / "stage1_v2/siglip",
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


@lru_cache(maxsize=1)
def models():
    from .networks import Spatial

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Photo inference requires CUDA; external catalog valuation runs on CPU"
        )
    model = Spatial().cuda().eval()
    model.load_state_dict(
        torch.load(shared_root() / "stage1_v2/artifacts/spatial.pt", weights_only=True)
    )
    return Encoder(), model


# Shared image transforms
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


def mask_image(image, prob):
    # The grid covers 378 of the 384 encoder pixels. Map each patch back to original pixels.
    area = prob >= max(0.22, 0.5 * float(prob.max()))
    if not area.any():
        return None
    grid = np.zeros((384, 384), np.uint8)
    grid[:378, :378] = area.repeat(14, 0).repeat(14, 1) * 255
    mask = Image.fromarray(grid).resize(image.size, Image.Resampling.NEAREST)
    return Image.composite(Image.new("RGB", image.size, (128, 128, 128)), image, mask)


def extract(image, *, pricing=False):
    import torch

    enc, loc = models()
    whole, patch = enc(image)
    with torch.inference_mode():
        p = loc(torch.from_numpy(patch[None]).cuda()).sigmoid()[0].cpu().numpy()
    peak = float(p.max())
    masked = mask_image(image, p)
    crop = np.zeros_like(whole)
    if peak >= CUTOFF:
        crop = enc(image.crop(crop_box(p, max(0.22, 0.5 * peak), image.size)))[0]
    result = {"crop": crop, "peak": np.float32(peak)}
    if peak >= CUTOFF or pricing:
        result["masked"] = whole if masked is None else enc(masked)[0]
    if peak < CUTOFF:
        result["tuned"] = tuned_vector(image if masked is None else masked)
    return result


@lru_cache(maxsize=1)
def tuned_encoder():
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The tuned design encoder requires a BF16-capable CUDA GPU.")
    enc = (
        SiglipVisionModel.from_pretrained(
            shared_root() / "stage1_v2/siglip",
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    checkpoint = torch.load(
        asset("tuned/model.pt"), map_location="cpu", weights_only=True
    )
    enc.load_state_dict(checkpoint["encoder"], strict=False)
    return enc


@torch.inference_mode()
def tuned_vector(image):
    from torch.nn.functional import normalize

    pixels = np.array(image.resize((384, 384), Image.Resampling.BICUBIC))
    x = (
        torch.from_numpy(pixels[None])
        .cuda()
        .permute(0, 3, 1, 2)
        .float()
        .div_(127.5)
        .sub_(1)
    )
    model = tuned_encoder()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return (
            normalize(model(pixel_values=x).pooler_output.float())
            .half()[0]
            .cpu()
            .numpy()
        )
