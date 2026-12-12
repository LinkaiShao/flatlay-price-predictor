"""Frozen logo localizer, cosine head and labeled training-photo retrieval."""

import numpy as np
import torch
from scipy.special import logsumexp, softmax
from torch import nn
from torch.nn import functional as F

from .common import artifact_root, categories, unit


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1152, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        z = x.reshape(-1, 27, 27, 1152).permute(0, 3, 1, 2)
        return self.layers(z.float())[:, 0]


def load_loc():
    net = Spatial().cuda().eval()
    net.load_state_dict(
        torch.load(
            artifact_root("recognition") / "stage1_v2/artifacts/spatial.pt",
            weights_only=True,
        )
    )
    return net


class Cosine(nn.Module):
    def __init__(self, width, k):
        super().__init__()
        self.hidden = nn.Linear(width, 512)
        self.last = nn.Linear(512, k, bias=False)

    def forward(self, x):
        h = F.normalize(self.hidden(x).relu())
        return 24 * F.linear(h, F.normalize(self.last.weight)), h


def make_vectors(whole, crop, peak, cat, threshold):
    full = unit(whole.astype("float32"))
    c = unit(crop.astype("float32")) * (peak >= threshold)[:, None]
    return full, c, np.column_stack([full, c, categories(cat)])


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).cuda()


def fused(logits, vote_ids, votes, a):
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    if not a:
        return logp
    p = np.exp(logp) * (1 - a)
    np.add.at(p, (np.arange(len(p))[:, None], vote_ids), a * votes)
    return np.log(np.maximum(p, 1e-35))


class Index:
    @torch.inference_mode()
    def __init__(self, head, full, crop, y, pen):
        self.head = head
        self.full = tensor(full)
        self.crop = tensor(crop)
        self.h = tensor(pen)
        self.y = tensor(y)

    @torch.inference_mode()
    def evidence(self, full, crop, x, alpha):
        f = tensor(full)
        c = tensor(crop)
        z, h = self.head(tensor(x))
        fp = f @ self.full.T
        cp = c @ self.crop.T
        hp = h @ self.h.T
        has = c.abs().sum(1) > 0
        sim = torch.where(has[:, None], (hp + cp) / 2, hp)
        near = torch.topk(sim, 16, dim=1)
        ids = self.y[near.indices]
        vote = ((near.values - near.values[:, :1]) / 0.05).softmax(1)
        zz = z.cpu().numpy()
        ii = ids.cpu().numpy()
        vv = vote.cpu().numpy()
        sort = z.topk(2).values
        fused_scores = fused(zz, ii, vv, alpha)
        proposed = tensor(fused_scores.argmax(1))
        match = self.y[None, :] == proposed[:, None]
        signals = [sort[:, 0] - sort[:, 1], z.logsumexp(1)]
        signals.extend(s.masked_fill(~match, -2).amax(1) for s in (fp, cp, hp))
        signals.extend(
            [
                (ids == proposed[:, None]).float().mean(1),
                (ids[:, 0] == z.argmax(1)).float(),
            ]
        )
        return fused_scores, torch.stack(signals, 1).cpu().numpy()


def predict(g, z, feat, peak, cat):
    x = np.column_stack([feat, g["iso"].predict(peak), categories(cat)])
    pk = g["gate"].predict_proba(x)[:, 1]
    pc = softmax(z.astype("float64") / g["t"], axis=1)
    return pk, pc
