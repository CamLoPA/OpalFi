"""Projection-quotient temporal subspace physics.

Let ``Z`` contain the intrinsic first and second velocity-moment tracks of a
finite planar motion measure.  Synchronized WiFi links observe

    Y = D_e A_{G,h} Z + noise,

where ``A`` is the known bistatic moment projection for geometry ``G`` and
hidden user state ``h``; ``D_e`` is an unknown nonsingular diagonal link-gain
matrix.  In the noise-free observable case

    Row(Y) = Row(A Z),

and left multiplication by ``D_e`` cannot change that row space.  When ``A``
is rank deficient, the equality concerns only the observable quotient and
places no requirement on the physical null space.  This is the desired
physics for an *equivalent* motion representation: no trajectory, DFS image,
absolute phase, receiver identity or canonical motion basis is reconstructed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuotientSubspaceDiagnostics:
    observed_rank: torch.Tensor
    predicted_rank: torch.Tensor
    observed_energy: torch.Tensor


def _center_and_normalize_rows(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quotient stationary rows and one arbitrary event-wide response unit."""

    centered = matrix - matrix.mean(dim=-1, keepdim=True)
    energy = centered.square().mean(dim=(-1, -2))
    scale = centered.square().sum(dim=(-1, -2), keepdim=True).clamp_min(1e-10).sqrt()
    return centered / scale, energy


def soft_row_projector(matrix: torch.Tensor, *, ridge: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a stable soft projector onto the temporal row space.

    The event matrix is Frobenius-normalized before this function is called,
    making ``ridge`` dimensionless.  Eigenvalues of the returned projector are
    ``sigma^2 / (sigma^2 + ridge)``; weak noise directions therefore receive
    continuously less authority without a hand-labelled motion threshold.
    """

    if matrix.ndim < 3:
        raise ValueError("matrix must end in (rows,time)")
    rows = matrix.shape[-2]
    gram = matrix @ matrix.transpose(-1, -2)
    eye = torch.eye(rows, device=matrix.device, dtype=matrix.dtype)
    inverse = torch.linalg.solve(gram + float(ridge) * eye, matrix)
    projector = matrix.transpose(-1, -2) @ inverse
    effective_rank = torch.diagonal(projector, dim1=-2, dim2=-1).sum(dim=-1)
    return projector, effective_rank


def observed_moment_tracks(dfs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build signed first/raw-second Doppler moment rows from ``(B,N,T,F)``."""

    if dfs.ndim != 4:
        raise ValueError(f"DFS must have shape (B,N,T,F), got {tuple(dfs.shape)}")
    distribution = torch.nan_to_num(dfs.float(), nan=0.0, posinf=0.0, neginf=0.0)
    distribution = distribution.clamp_min(0.0)
    distribution = distribution / distribution.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequency = torch.linspace(
        -1.0,
        1.0,
        distribution.shape[-1],
        device=distribution.device,
        dtype=distribution.dtype,
    )
    first = torch.sum(distribution * frequency, dim=-1)
    second = torch.sum(distribution * frequency.square(), dim=-1)
    tracks = torch.cat((first, second), dim=1)
    return _center_and_normalize_rows(tracks)


def projected_atom_moment_tracks(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytically project the same finite measure into first/second rows."""

    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if weights.ndim != 4 or velocities.shape != (*weights.shape, 2):
        raise ValueError("weights/velocities must have shapes (B,H,T,K)[,2]")
    mass = weights.float().clamp_min(0.0)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    projected = torch.einsum(
        "bhnc,bhtkc->bhntk", q_vectors.float(), velocities.float()
    )
    first = torch.sum(mass.unsqueeze(2) * projected, dim=-1)
    second = torch.sum(mass.unsqueeze(2) * projected.square(), dim=-1)
    tracks = torch.cat((first, second), dim=2)
    return _center_and_normalize_rows(tracks)


def projection_quotient_subspace_energy(
    predicted_tracks: torch.Tensor,
    observed_tracks: torch.Tensor,
    *,
    ridge: float = 0.02,
) -> tuple[torch.Tensor, QuotientSubspaceDiagnostics]:
    """Grassmann discrepancy between predicted and observed temporal spaces.

    Args:
        predicted_tracks: normalized ``(B,H,R,T)`` rows.
        observed_tracks: normalized ``(B,R,T)`` rows.
    Returns:
        Per-event/per-hypothesis energy ``(B,H)``.
    """

    if predicted_tracks.ndim != 4 or observed_tracks.ndim != 3:
        raise ValueError("predicted/observed tracks must be (B,H,R,T)/(B,R,T)")
    if predicted_tracks.shape[0] != observed_tracks.shape[0]:
        raise ValueError("batch axes do not match")
    if predicted_tracks.shape[-2:] != observed_tracks.shape[-2:]:
        raise ValueError("row/time axes do not match")
    predicted_projector, predicted_rank = soft_row_projector(
        predicted_tracks, ridge=ridge
    )
    observed_projector, observed_rank = soft_row_projector(
        observed_tracks, ridge=ridge
    )
    difference = predicted_projector - observed_projector.unsqueeze(1)
    numerator = difference.square().sum(dim=(-1, -2))
    denominator = (
        predicted_rank + observed_rank.unsqueeze(1)
    ).clamp_min(1e-6)
    energy = numerator / denominator
    diagnostics = QuotientSubspaceDiagnostics(
        observed_rank=observed_rank.detach(),
        predicted_rank=predicted_rank.detach(),
        observed_energy=observed_tracks.square().mean(dim=(-1, -2)).detach(),
    )
    return energy, diagnostics

