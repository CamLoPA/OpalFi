"""Affine projection-view field for correlated WiFi link observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AffineViewField:
    """Geometry-normalized shared, directional and private view statistics."""

    shared: torch.Tensor
    directional: torch.Tensor
    residual_rms: torch.Tensor
    precision_eigenvalues: torch.Tensor


def fit_affine_view_field(
    features: torch.Tensor,
    view_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    directional_ridge: float = 0.10,
    shared_ridge: float = 1e-6,
) -> AffineViewField:
    """Fit ``z_n = s + q_n^T M + epsilon_n`` by analytic GLS.

    ``s`` is deliberately almost unregularized, while the directional field
    ``M`` has a minimum-variation prior.  A single or redundant set of links
    therefore falls back to a shared event representation instead of
    hallucinating an unobserved direction.  Non-parallel links improve the
    directional normal matrix, and unexplained link-private multipath remains
    explicit in ``residual_rms``.
    """
    if features.shape[:-1] != view_vectors.shape[:-1]:
        raise ValueError("features and view_vectors must share leading shape.")
    if mask.shape != features.shape[:-1]:
        raise ValueError("mask must match features without its channel axis.")
    if view_vectors.shape[-1] != 2:
        raise ValueError("view_vectors must end in two coordinates.")
    if directional_ridge <= 0.0 or shared_ridge <= 0.0:
        raise ValueError("Both ridge values must be positive.")

    dtype = features.dtype
    device_type = features.device.type
    with torch.amp.autocast(device_type, enabled=False):
        z = features.float()
        q = F.normalize(view_vectors.float(), dim=-1, eps=1e-6)
        active = mask.float()
        design = torch.cat((torch.ones_like(q[..., :1]), q), dim=-1)
        weighted_design = design * active.unsqueeze(-1)
        normal = torch.einsum(
            "...ni,...nj->...ij", weighted_design, design
        )
        rhs = torch.einsum("...ni,...nd->...id", weighted_design, z)
        regularizer = torch.diag(
            normal.new_tensor(
                [float(shared_ridge), directional_ridge, directional_ridge]
            )
        )
        coefficients = torch.linalg.solve(normal + regularizer, rhs)
        prediction = torch.einsum("...ni,...id->...nd", design, coefficients)
        residual = (z - prediction) * active.unsqueeze(-1)
        count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
        residual_rms = torch.sqrt(
            residual.square().sum(dim=-2) / count + 1e-8
        )
        directional_precision = normal[..., 1:, 1:]
        eigenvalues = torch.linalg.eigvalsh(directional_precision)

    return AffineViewField(
        shared=coefficients[..., 0, :].to(dtype),
        directional=coefficients[..., 1:, :].to(dtype),
        residual_rms=residual_rms.to(dtype),
        precision_eigenvalues=eigenvalues.to(dtype),
    )
