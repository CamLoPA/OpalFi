"""Information-preserving fusion of a finite set of projection views.

Synchronized link tokens are samples of one band-limited semantic field on
the signed projection circle.  The information-whitened natural statistic
below keeps the observed finite-view innovations without reconstructing
unsupported angular modes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CorrelatedViewFieldOutput:
    """Whitened field statistic and diagnostics of its sampled view frame."""

    statistic: torch.Tensor
    information_eigenvalues: torch.Tensor
    effective_rank: torch.Tensor


def third_order_bispectrum_quotient(
    statistic: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Quotient a third-order circular field by unknown global view angle.

    ``statistic`` must have harmonic rows
    ``[0, cos1, sin1, cos2, sin2, cos3, sin3]``. Per learned channel, the
    signature retains DC, three powers, and the phase couplings
    ``c1*c1*conj(c2)`` and ``c1*c2*conj(c3)``.
    """
    if statistic.shape[-2] != 7:
        raise ValueError("third-order statistic must contain seven basis rows.")
    if eps <= 0.0:
        raise ValueError("eps must be positive.")

    values = statistic.float()
    dc = values[..., 0, :]
    c1 = torch.complex(values[..., 1, :], values[..., 2, :])
    c2 = torch.complex(values[..., 3, :], values[..., 4, :])
    c3 = torch.complex(values[..., 5, :], values[..., 6, :])
    amplitude1 = c1.abs().clamp_min(eps)
    amplitude2 = c2.abs().clamp_min(eps)
    amplitude3 = c3.abs().clamp_min(eps)

    bispectrum112 = c1 * c1 * c2.conj()
    bispectrum123 = c1 * c2 * c3.conj()
    bispectrum112 = bispectrum112 / (
        amplitude1.square() * amplitude2
    ).clamp_min(eps)
    bispectrum123 = bispectrum123 / (
        amplitude1 * amplitude2 * amplitude3
    ).clamp_min(eps)
    return torch.cat(
        (
            dc,
            amplitude1,
            amplitude2,
            amplitude3,
            bispectrum112.real,
            bispectrum112.imag,
            bispectrum123.real,
            bispectrum123.imag,
        ),
        dim=-1,
    ).to(statistic.dtype)


def signed_harmonic_basis(
    q_vectors: torch.Tensor,
    *,
    order: int = 3,
) -> torch.Tensor:
    """Return ``[1, cos(theta), sin(theta), ..., cos(M theta), sin(M theta)]``."""
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must end in dimension 2.")
    if order < 1:
        raise ValueError("order must be positive.")

    unit = F.normalize(q_vectors, dim=-1, eps=1e-6)
    theta = torch.atan2(unit[..., 1], unit[..., 0])
    basis = [torch.ones_like(theta)]
    for harmonic in range(1, order + 1):
        basis.extend(
            (
                torch.cos(float(harmonic) * theta),
                torch.sin(float(harmonic) * theta),
            )
        )
    return torch.stack(basis, dim=-1)


def correlated_bandlimited_statistic(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
    covariance: torch.Tensor,
    *,
    order: int = 3,
    ridge: float = 0.10,
) -> CorrelatedViewFieldOutput:
    """Return ``(Phi^T C^-1 Phi + ridge I)^-1/2 Phi^T C^-1 Z``.

    This is a whitened natural statistic, not recovered angular coefficients.
    A joint permutation of observations, views, mask, and covariance leaves
    it invariant.  For at most ``2*order+1`` distinct signed views the
    trigonometric design is generically row-full-rank, so no observed link
    innovation is discarded.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the last."
        )
    if mask.shape != features.shape[:-1]:
        raise ValueError("mask must match the link dimensions of features.")
    if covariance.shape != mask.shape + (mask.shape[-1],):
        raise ValueError("covariance must have shape [..., N, N].")
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")

    output_dtype = features.dtype
    # The analytic matrices are at most 7x7.  Keep their solve/eigendecompose
    # in FP32 even under the training loop's CUDA autocast; convolutional
    # encoders remain mixed precision.
    with torch.autocast(device_type=features.device.type, enabled=False):
        basis = signed_harmonic_basis(
            q_vectors.detach().float(), order=order
        )
        active = mask.float()
        basis = basis * active.unsqueeze(-1)
        observations = features.float() * active.unsqueeze(-1)
        covariance = covariance.float()

        precision_basis = torch.linalg.solve(covariance, basis)
        precision_observations = torch.linalg.solve(covariance, observations)
        information = torch.einsum(
            "...nk,...nl->...kl", basis, precision_basis
        )
        natural = torch.einsum(
            "...nk,...nd->...kd", basis, precision_observations
        )

        eigenvalues, eigenvectors = torch.linalg.eigh(information)
        inverse_sqrt = torch.matmul(
            eigenvectors
            * (eigenvalues + float(ridge)).rsqrt().unsqueeze(-2),
            eigenvectors.transpose(-1, -2),
        )
        statistic = torch.matmul(inverse_sqrt, natural)
        tolerance = (
            eigenvalues[..., -1:].clamp_min(1e-8)
            * max(information.shape[-1], mask.shape[-1])
            * torch.finfo(eigenvalues.dtype).eps
        )
        effective_rank = (eigenvalues > tolerance).sum(
            dim=-1, keepdim=True
        )
    return CorrelatedViewFieldOutput(
        statistic=statistic.to(output_dtype),
        information_eigenvalues=eigenvalues.to(output_dtype),
        effective_rank=effective_rank.to(output_dtype),
    )
