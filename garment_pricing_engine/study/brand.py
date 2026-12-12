"""Strictly single-photo candidate inference against an immutable labeled training gallery."""

import hashlib
import json
from functools import lru_cache

import joblib
import numpy as np
import torch

from .common import artifact_root
from .scorer import Cosine, Index, load_loc, make_vectors, predict
from .visual import Encoder, crop_box, load_image


class Detective:
    def __init__(self):
        directory = artifact_root("recognition") / "stage1_v2/artifacts"
        spec = json.loads((directory / "candidate.json").read_text())
        self.spec = spec
        self.val = json.loads((directory / "validation.json").read_text())
        self.enc = Encoder()
        self.loc = load_loc()
        gate_path = directory / "gate.joblib"
        with gate_path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != "252e59334792390d1b6183e3adebdfbefabc929c8a4e047544ac261d2d843d8d"
            ):
                raise ValueError("Unexpected recognition calibrator checksum")
            stream.seek(0)
            self.gate = joblib.load(stream)
        with np.load(directory / "train_gallery.npz") as g:
            head = Cosine(
                g["full"].shape[1] + g["crop"].shape[1] + 5, len(spec["classes"])
            ).cuda()
            head.load_state_dict(
                torch.load(directory / spec["head"], weights_only=True)
            )
            head.eval()
            self.index = Index(head, g["full"], g["crop"], g["y"], pen=g["pen"])

    @torch.inference_mode()
    def score(self, path, category):
        image = load_image(path)
        o, patch = self.enc(image)
        p = self.loc(torch.from_numpy(patch[None]).cuda()).sigmoid()[0].cpu().numpy()
        peak = float(p.max())
        t = self.spec["cutoff"]
        crop = np.zeros_like(o)
        if peak >= t:
            box = crop_box(p, max(0.22, 0.5 * peak), image.size)
            crop = self.enc(image.crop(box))[0]
        return self.from_embeddings(o, crop, peak, category)

    @torch.inference_mode()
    def from_embeddings(self, o, crop, peak, category):
        t = self.spec["cutoff"]
        vec = make_vectors(
            o[None],
            crop[None],
            np.array([peak]),
            [category],
            t,
        )
        z, f = self.index.evidence(*vec, self.spec["alpha"])
        pk, cond = predict(
            self.gate,
            z,
            f,
            np.array([peak]),
            np.array([category]),
        )
        return float(pk[0]), pk[0] * cond[0]

    def public(self, path, category):
        pk, p = self.score(path, category)
        j = p.argmax()
        name = self.spec["classes"][j]
        conf = float(p[j])
        accepted = lambda key: name if conf >= self.val[key]["threshold"] else "unknown"
        return dict(
            brand=accepted("standard"),
            conservative_brand=accepted("conservative"),
            candidate=name,
            confidence=conf,
            p_known=pk,
            probabilities=dict(zip(self.spec["classes"], map(float, p))),
        )


@lru_cache(maxsize=1)
def runtime():
    return Detective()


def predict_brand(image_path, category):
    return runtime().public(image_path, category)
