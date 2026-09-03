"""Closed-form global-gauge fitting for the frozen-K3 phase audit."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SimilarityGauge:
    reflection: int
    c: float
    d: float
    train_weighted_mse: float

    @property
    def scale(self) -> float:
        return math.hypot(self.c, self.d)

    @property
    def angle_radians(self) -> float:
        return math.atan2(self.d, self.c)


def similarity_design(
    q_vectors: torch.Tensor,
    mean_motion: torch.Tensor,
    operator_weights: torch.Tensor,
    *,
    link_index: int,
    reflection: int,
) -> torch.Tensor:
    """Return the two columns X for q^T G(c,d) m, marginalized over h.

    ``q_vectors`` has shape ``(B,H,N,2)``, ``mean_motion`` is
    ``(B,H,T,2)``, and ``operator_weights`` is ``(B,H)``.  ``reflection``
    selects one of the two connected components of planar similarities.
    """

    if reflection not in {-1, 1}:
        raise ValueError("reflection must be -1 or +1.")
    q = q_vectors[:, :, link_index]
    qx, qy = q.unbind(dim=-1)
    mx, my = mean_motion.unbind(dim=-1)
    if reflection == 1:
        first = qx[..., None] * mx + qy[..., None] * my
        second = -qx[..., None] * my + qy[..., None] * mx
    else:
        first = qx[..., None] * mx - qy[..., None] * my
        second = qx[..., None] * my + qy[..., None] * mx
    weight = operator_weights[..., None]
    return torch.stack(
        ((weight * first).sum(dim=1), (weight * second).sum(dim=1)),
        dim=-1,
    )


def fit_similarity_gauge(
    designs: list[torch.Tensor],
    observations: list[torch.Tensor],
    reliabilities: list[torch.Tensor],
    *,
    reflection: int,
    ridge: float = 1e-6,
) -> SimilarityGauge:
    """Fit one globally shared similarity by weighted 2-parameter LS."""

    if not designs:
        raise ValueError("at least one design batch is required.")
    x = torch.cat([value.reshape(-1, 2).double().cpu() for value in designs])
    y = torch.cat([value.reshape(-1).double().cpu() for value in observations])
    w = torch.cat([value.reshape(-1).double().cpu() for value in reliabilities])
    valid = torch.isfinite(x).all(dim=-1) & torch.isfinite(y) & torch.isfinite(w)
    x, y, w = x[valid], y[valid], w[valid].clamp_min(0.0)
    if x.shape[0] < 3 or float(w.sum()) <= 0.0:
        raise ValueError("not enough valid weighted observations.")

    # Column normalization makes the dimensionless ridge independent of the
    # wavelength scaling already present in q.
    scale = torch.sqrt(
        (w[:, None] * x.square()).sum(dim=0) / w.sum().clamp_min(1e-12)
    ).clamp_min(1e-12)
    xn = x / scale
    xtwx = xn.T @ (w[:, None] * xn)
    xtwy = xn.T @ (w * y)
    coefficient_normalized = torch.linalg.solve(
        xtwx + float(ridge) * torch.eye(2, dtype=x.dtype), xtwy
    )
    coefficient = coefficient_normalized / scale
    residual = y - x @ coefficient
    mse = (w * residual.square()).sum() / w.sum().clamp_min(1e-12)
    return SimilarityGauge(
        reflection=int(reflection),
        c=float(coefficient[0]),
        d=float(coefficient[1]),
        train_weighted_mse=float(mse),
    )


def predict_with_gauge(design: torch.Tensor, gauge: SimilarityGauge) -> torch.Tensor:
    coefficient = design.new_tensor((gauge.c, gauge.d))
    return torch.einsum("...c,c->...", design, coefficient)
