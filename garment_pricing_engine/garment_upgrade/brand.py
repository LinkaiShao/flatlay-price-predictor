"""Two single-photo brand specialists with a labeled training-only gallery per view."""

import json
import os
from functools import lru_cache

import joblib
import numpy as np
import torch
from scipy.special import logsumexp, softmax

from .networks import Cosine
from .common import asset, category_features, unit
from .vision import CUTOFF


FIELDS = ("z", "raw_max", "pen_max", "neighbor_ids", "votes", "top_sim")


def device():
    return torch.device(
        os.environ.get(
            "GARMENT_BRAND_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
    )


@lru_cache(maxsize=1)
def classes():
    return tuple(json.loads(asset("brand/classes.json").read_text()))


class Gallery:
    """Keep the individual training exemplars sorted by label for exact per-brand maxima."""

    def __init__(self, head, raw, penultimate, y, eligible, nclass):
        self.device = next(head.parameters()).device
        order = np.argsort(y, kind="stable")
        yy = y[order]
        self.labels, self.starts = np.unique(yy, return_index=True)
        self.y = yy
        self.raw = torch.as_tensor(raw[order], device=self.device)
        self.pen = torch.as_tensor(penultimate[order], device=self.device)
        self.head = head
        self.eligible = eligible
        self.nclass = nclass

    @torch.inference_mode()
    def evidence(self, image, context):
        """One query and an immutable labeled gallery; no evaluation neighbors."""
        view = unit(image.astype(np.float32))
        feature = np.r_[view, context][None]
        head, pen = self.head(torch.as_tensor(feature, device=self.device))
        raw = self.raw @ torch.as_tensor(view, device=self.device)
        trained = self.pen @ pen[0]
        sim = (raw + trained) * 0.5
        near = torch.topk(sim, min(16, len(self.y)))
        votes = torch.softmax((near.values - near.values[0]) / 0.05, dim=0)
        z = np.full(self.nclass, -60.0, dtype=np.float32)
        z[self.eligible] = head[0].cpu().numpy()
        a = np.full(self.nclass, -1.0, dtype=np.float32)
        b = a.copy()
        a[self.labels] = np.maximum.reduceat(raw.cpu().numpy(), self.starts)
        b[self.labels] = np.maximum.reduceat(trained.cpu().numpy(), self.starts)
        return (
            z,
            a,
            b,
            self.y[near.indices.cpu().numpy()],
            votes.cpu().numpy(),
            near.values[0].item(),
        )


@lru_cache(maxsize=2)
def gallery(view):
    state = torch.load(
        asset(f"brand/{view}_head.pt"), map_location=device(), weights_only=True
    )
    with np.load(asset(f"brand/{view}_gallery.npz")) as g:
        head = Cosine(g["raw"].shape[1] + 5, len(g["eligible"])).to(device()).eval()
        head.load_state_dict(state)
        return Gallery(head, g["raw"], g["pen"], g["y"], g["eligible"], len(classes()))


def vote_probs(data, alpha):
    z, ids, votes = data["z"], data["neighbor_ids"], data["votes"]
    prob = softmax(z, axis=1) * (1 - alpha)
    np.add.at(prob, (np.arange(len(ids))[:, None], ids), alpha * votes)
    return prob


def classifier_input(design, crop, peak, cats, route, config):
    """All feature values compare one photo to the frozen classifier or to training photos."""
    dprob = vote_probs(design, config["design_alpha"])
    prob = dprob
    if route:
        cprob = vote_probs(crop, config["logo_alpha"])
        w = config["logo_weight"]
        prob = (1.0 - w) * dprob + w * cprob
    top = prob.argmax(1)
    row = np.arange(len(top))
    logp = np.log(prob.clip(1e-35))
    lead = np.partition(logp, -2, axis=1)[:, -2:]
    features = [lead[:, 1] - lead[:, 0], prob[row, top], -(prob * logp).sum(1)]
    for body in [design, crop] if route else [design]:
        z = body["z"]
        lead = np.partition(z, -2, axis=1)[:, -2:]
        head = z.argmax(1)
        features.extend(
            [
                lead[:, 1] - lead[:, 0],
                logsumexp(z, axis=1),
                head == top,
                body["raw_max"][row, top],
                body["pen_max"][row, top],
                body["top_sim"],
                (body["neighbor_ids"] == top[:, None]).mean(1),
                body["neighbor_ids"][:, 0] == head,
            ]
        )
    features.append(peak)
    return logp, np.column_stack([*features, category_features(cats)])


def probabilities(calibration, logp, features):
    pk = calibration["gate"].predict_proba(features)[:, 1]
    pc = softmax(logp.astype(np.float64) / calibration["temperature"], axis=1)
    return pk[:, None] * pc


@lru_cache(maxsize=1)
def locked():
    return joblib.load(asset("brand/calibration.joblib"))


def one_dict(values):
    return {k: np.asarray(v)[None] for k, v in zip(FIELDS, values)}


def predict(features, categories):
    """Return joint known-brand probabilities [photos, classes()] from original-image views."""
    conf = locked()
    ctx = category_features(categories)
    masked = np.asarray(features["masked"]).reshape(len(ctx), -1)
    crops = np.asarray(features["crop"]).reshape(len(ctx), -1)
    peaks = np.asarray(features["peak"]).reshape(len(ctx))
    probs = np.empty((len(ctx), len(classes())), np.float64)
    for i, c in enumerate(categories):
        route = int(peaks[i] >= CUTOFF)
        d = one_dict(gallery("design").evidence(masked[i], ctx[i]))
        l = one_dict(gallery("logo").evidence(crops[i], ctx[i])) if route else None
        z, x = classifier_input(d, l, peaks[i : i + 1], [c], route, conf["config"])
        probs[i] = probabilities(conf["route"][route], z, x)[0]
    return probs


def decisions(joint, peak, operating="standard"):
    top = np.argmax(joint, axis=1)
    routes = (np.asarray(peak).reshape(-1) >= CUTOFF).astype(int)
    cutoffs = np.asarray(locked()["thresholds"][operating])
    return top, joint[np.arange(len(top)), top] >= cutoffs[routes]


@lru_cache(maxsize=1)
def tuned_specialist():
    checkpoint = torch.load(
        asset("tuned/model.pt"), map_location="cpu", weights_only=True
    )
    with np.load(asset("tuned/gallery.npz"), allow_pickle=False) as data:
        eligible = data["eligible"]
        assert np.array_equal(checkpoint["labels"], np.asarray(classes())[eligible])
        head = Cosine(data["raw"].shape[1] + 5, len(eligible)).eval()
        head.load_state_dict(checkpoint["head"])
        gallery = Gallery(
            head, data["raw"], data["pen"], data["y"], eligible, len(classes())
        )
    return gallery, joblib.load(asset("tuned/gate.joblib"))


def tuned_prediction(features, category):
    """Apply the CPU training-reference lookup and the locked plain-route cutoff."""
    gallery, calibration = tuned_specialist()
    vector = unit(features["tuned"][0].astype(np.float32))
    evidence = one_dict(gallery.evidence(vector, category_features([category])[0]))
    logits, signals = classifier_input(
        evidence, None, features["peak"], [category], 0, calibration
    )
    return probabilities(calibration["gate"], logits, signals), calibration[
        "plain_cutoff"
    ]
