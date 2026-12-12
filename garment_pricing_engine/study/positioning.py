"""Frozen 224px masked-image encoder used for within-range price positioning."""

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from transformers import SiglipVisionModel

from .common import artifact_root


def resize(im):
    return im.resize((224, 224), Image.Resampling.BICUBIC)


class Encoder:
    def __init__(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.net = (
            SiglipVisionModel.from_pretrained(
                artifact_root("positioning") / "model",
                local_files_only=True,
                attn_implementation="eager",
            )
            .eval()
            .to(device="cuda", dtype=torch.float16)
        )

    @torch.inference_mode()
    def encode(self, image):
        pixels = np.array(resize(image))
        x = torch.from_numpy(pixels).to("cuda", torch.float32).permute(2, 0, 1)[None]
        out = self.net(pixel_values=(x / 127.5 - 1).half())
        return out.pooler_output[0].cpu().numpy(), out.last_hidden_state[
            0
        ].cpu().numpy()


class Localizer:
    def __init__(self):
        weights = np.load(artifact_root("positioning") / "output/localizer.npz")
        self.w, self.b = weights["w"], weights["b"]

    def regions(self, patch):
        from scipy.special import expit

        prob = expit(patch.astype(np.float32) @ self.w + self.b).reshape(14, 14)
        return prob, prob >= 0.5

    def views(self, image, patch):
        prob, marked = self.regions(patch)
        if not marked.any():
            return None, None, float(prob.max())
        groups, _ = label(marked)
        ys, xs = np.where(groups == groups[np.unravel_index(prob.argmax(), prob.shape)])
        w, h = image.size
        box = (
            int(max(0, xs.min() - 1) * w / 14),
            int(max(0, ys.min() - 1) * h / 14),
            int(np.ceil(min(14, xs.max() + 2) * w / 14)),
            int(np.ceil(min(14, ys.max() + 2) * h / 14)),
        )
        mask = Image.fromarray(marked.astype(np.uint8) * 255).resize(
            image.size, Image.Resampling.NEAREST
        )
        return (
            image.crop(box),
            Image.composite(Image.new("RGB", image.size, (128,) * 3), image, mask),
            float(prob.max()),
        )
