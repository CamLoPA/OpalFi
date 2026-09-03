"""Parameter-free planar-bistatic 2.5-D geometry and measure operations.

The third task coordinate is not asserted to be metric vertical velocity.  It
is the component of height-weighted vertical motion whose synchronized-link
pattern cannot be represented by any horizontal velocity.  All functions are
label-free and contain no learned reliability gate.
"""

from __future__ import annotations

import math

import torch


def identifiable_25d_operator(
    positions: torch.Tensor,
    rx_coordinates: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    tx_coordinate: torch.Tensor | None = None,
    numerical_tolerance: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``[Q, c_perp/||c_perp||]``, novelty, and raw ``c_perp``.

    ``positions`` has shape ``(B,H,2)``, receiver coordinates ``(B,N,2)`` and
    the mask ``(B,N)``.  Current CSMI divides each horizontal bistatic row by
    its norm.  We therefore divide ``c_i`` by the *same* norm before taking
    its quotient; normalizing Q alone would change the physical experiment.
    """
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape (B,H,2)")
    if rx_coordinates.ndim != 3 or rx_coordinates.shape[-1] != 2:
        raise ValueError("rx_coordinates must have shape (B,N,2)")
    if link_mask.shape != rx_coordinates.shape[:2]:
        raise ValueError("link_mask must have shape (B,N)")
    if tx_coordinate is None:
        tx_coordinate = positions.new_zeros(2)
    tx_coordinate = tx_coordinate.to(positions)
    human = positions.unsqueeze(2)
    tx_delta = human - tx_coordinate
    rx_delta = human - rx_coordinates.unsqueeze(1)
    rho_tx = tx_delta.norm(dim=-1).clamp_min(1e-6)
    rho_rx = rx_delta.norm(dim=-1).clamp_min(1e-6)
    raw_q = -(
        tx_delta / rho_tx.unsqueeze(-1)
        + rx_delta / rho_rx.unsqueeze(-1)
    )
    row_scale = raw_q.norm(dim=-1).clamp_min(1e-6)
    q = raw_q / row_scale.unsqueeze(-1)
    c = -(rho_tx.reciprocal() + rho_rx.reciprocal()) / row_scale

    active = link_mask[:, None, :].to(q.dtype)
    q = q * active.unsqueeze(-1)
    c = c * active
    # pinv gives the exact Euclidean quotient in synchronized link space.
    coefficient = torch.matmul(torch.linalg.pinv(q.float()), c.float().unsqueeze(-1))
    explainable = torch.matmul(q.float(), coefficient).squeeze(-1)
    residual = (c.float() - explainable) * active.float()
    residual_norm = residual.norm(dim=-1)
    c_norm = c.float().norm(dim=-1).clamp_min(1e-8)
    novelty = residual_norm / c_norm
    # Enforce the algebraic two-link/full-row-rank zero against roundoff.  This
    # is a numerical support test, not a data-dependent fusion gate.
    identifiable = residual_norm > numerical_tolerance * c_norm
    vertical_column = torch.where(
        identifiable.unsqueeze(-1),
        residual / residual_norm.clamp_min(1e-8).unsqueeze(-1),
        torch.zeros_like(residual),
    )
    operator = torch.cat((q.float(), vertical_column.unsqueeze(-1)), dim=-1)
    return operator.to(positions.dtype), novelty.to(positions.dtype), residual.to(positions.dtype)


def symmetric_second_rows_3d(operator: torch.Tensor) -> torch.Tensor:
    """Frobenius-orthonormal rows for ``a^T S a``, ``S in Sym(3)``."""
    if operator.shape[-1] != 3:
        raise ValueError("operator rows must be three-dimensional")
    x, y, z = operator.unbind(dim=-1)
    root_two = math.sqrt(2.0)
    return torch.stack(
        (
            x.square(),
            root_two * x * y,
            root_two * x * z,
            y.square(),
            root_two * y * z,
            z.square(),
        ),
        dim=-1,
    )


def measure_mean_covariance(
    weights: torch.Tensor,
    supports: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean and covariance of a finite probability measure."""
    probability = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mean = torch.sum(probability.unsqueeze(-1) * supports, dim=-2)
    centered = supports - mean.unsqueeze(-2)
    covariance = torch.einsum(
        "...k,...kc,...kd->...cd", probability, centered, centered
    )
    return mean, covariance


def affine_transport_measure(
    weights: torch.Tensor,
    supports: torch.Tensor,
    target_mean: torch.Tensor,
    target_covariance: torch.Tensor,
    *,
    eigenvalue_floor: float = 1e-6,
) -> torch.Tensor:
    """Minimum affine push-forward matching target first/second moments.

    Four non-coplanar supports are the minimum that can realize a full-rank
    covariance in R^3.  The routine remains defined for lower-rank priors via
    a Moore--Penrose inverse square root, but cannot create rank outside the
    prior affine span; callers must audit this boundary explicitly.
    """
    prior_mean, prior_covariance = measure_mean_covariance(weights, supports)
    prior_value, prior_vector = torch.linalg.eigh(prior_covariance.float())
    target_value, target_vector = torch.linalg.eigh(target_covariance.float())
    prior_inverse_root = torch.einsum(
        "...ci,...i,...di->...cd",
        prior_vector,
        torch.where(
            prior_value > eigenvalue_floor,
            prior_value.clamp_min(eigenvalue_floor).rsqrt(),
            torch.zeros_like(prior_value),
        ),
        prior_vector,
    )
    target_root = torch.einsum(
        "...ci,...i,...di->...cd",
        target_vector,
        target_value.clamp_min(0.0).sqrt(),
        target_vector,
    )
    affine = torch.matmul(target_root, prior_inverse_root)
    centered = supports.float() - prior_mean.float().unsqueeze(-2)
    transported = target_mean.float().unsqueeze(-2) + torch.einsum(
        "...cd,...kd->...kc", affine, centered
    )
    return transported.to(supports.dtype)
