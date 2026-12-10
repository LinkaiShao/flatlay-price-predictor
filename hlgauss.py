"""HL-Gauss: log-price as a Gaussian-smoothed 100-bin histogram, read out as the CDF median.

    q_k(z) = Phi((e_k - z)/sigma) - Phi((e_{k-1} - z)/sigma), renormalised over the support
    loss   = cross-entropy(q(z), softmax(logits))
    median = interpolated inverse CDF at 0.5;  IQR = Q(0.75) - Q(0.25)   (in ln USD)

    python hlgauss.py      # self-test
"""
from __future__ import annotations

import torch

import config as C

EDGES = torch.linspace(C.Z_LO, C.Z_HI, C.K_BINS + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def targets(z: torch.Tensor) -> torch.Tensor:
    e = EDGES.to(z.device, torch.float32)
    cdf = torch.special.ndtr((e[None, :] - z.float()[:, None]) / C.SIGMA)
    q = cdf[:, 1:] - cdf[:, :-1]
    return q / q.sum(1, keepdim=True).clamp_min(1e-12)


def loss(logits: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return -(targets(z) * logits.float().log_softmax(-1)).sum(-1).mean()


def quantile(p: torch.Tensor, q: float) -> torch.Tensor:
    """p: (B, K) bin probabilities -> (B,) ln-price quantile, linear within the bin."""
    e = EDGES.to(p.device, torch.float32)
    cdf = p.float().cumsum(-1)
    k = (cdf < q).sum(-1).clamp(max=C.K_BINS - 1)
    c_prev = torch.where(k > 0, cdf.gather(1, (k - 1).clamp(min=0)[:, None])[:, 0],
                         torch.zeros_like(k, dtype=torch.float32))
    pk = p.float().gather(1, k[:, None])[:, 0]
    return e[k] + C.BIN_W * ((q - c_prev) / (pk + 1e-8)).clamp(0, 1)


def readout(logits: torch.Tensor) -> dict:
    p = logits.float().softmax(-1)
    return dict(z_med=quantile(p, 0.5), z_iqr=quantile(p, 0.75) - quantile(p, 0.25),
                z_mean=(p * CENTERS.to(p.device)).sum(-1))


def _selftest():
    z = torch.tensor([3.2, 5.0, 6.47, 9.9, 11.0])
    q = targets(z.clamp(C.Z_LO, C.Z_HI))
    assert torch.allclose(q.sum(1), torch.ones(5)), "targets must sum to 1"
    onehot = torch.full((3, C.K_BINS), -1e4)
    for i, k in enumerate((0, 37, 99)):
        onehot[i, k] = 0
    med = readout(onehot)["z_med"]
    assert torch.allclose(med, CENTERS[[0, 37, 99]], atol=1e-4), (med, CENTERS[[0, 37, 99]])
    zz = torch.tensor([4.0, 6.0, 6.47, 8.5])
    r = readout(targets(zz).log())                 # Gaussian -> its median back
    assert torch.allclose(r["z_med"], zz, atol=2e-3), r["z_med"]
    iqr = 2 * 0.6745 * (C.SIGMA ** 2 + C.BIN_W ** 2 / 12) ** 0.5
    assert torch.allclose(r["z_iqr"], torch.full((4,), iqr), rtol=0.05), (r["z_iqr"], iqr)
    lo = loss((targets(zz) + 1e-9).log(), zz)
    hi = loss((targets(zz + 1) + 1e-9).log(), zz)
    assert lo < hi, "loss must prefer the right bin"
    print("hlgauss self-test OK:", f"bin width {C.BIN_W:.4f}, sigma {C.SIGMA:.3f}, "
          f"Gaussian IQR {r['z_iqr'][0]:.3f} (expected {iqr:.3f})")


if __name__ == "__main__":
    _selftest()
