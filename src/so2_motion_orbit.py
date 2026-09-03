"""SO(2)-quotient motion-orbit physics for synchronized WiFi links.

For one hidden position/operator hypothesis, signed link evidence obeys

    s_t = Q u_t + noise,

where ``u_t`` is the world-frame mean velocity of a finite motion measure.
Unknown user yaw left-rotates every ``u_t`` by the same element of SO(2), but
cannot change the temporal Gram matrix ``G[t,r] = u_t^T u_r``.  The Gram is
therefore the maximal second-order metric carried by the motion orbit: it
keeps speed, reversal and turning relations while quotienting only absolute
orientation.

The inverse below is deliberately rank honest.  Both observed and predicted
motion are passed through the same Tikhonov observable projector.  A rank-one
layout can constrain only one projected component; its physical null space is
never filled by the loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MotionOrbitDiagnostics:
    effective_rank: torch.Tensor
    observed_energy: torch.Tensor
    authority: torch.Tensor


def signed_doppler_mean(dfs: torch.Tensor) -> torch.Tensor:
    """Return the signed first Doppler moment with shape ``(B,N,T)``."""

    if dfs.ndim != 4:
        raise ValueError(f"DFS must have shape (B,N,T,F), got {tuple(dfs.shape)}")
    distribution = torch.nan_to_num(
        dfs.float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)
    distribution = distribution / distribution.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    frequency = torch.linspace(
        -1.0,
        1.0,
        distribution.shape[-1],
        device=distribution.device,
        dtype=distribution.dtype,
    )
    return torch.sum(distribution * frequency, dim=-1)


def observable_inverse(
    q_vectors: torch.Tensor,
    signed_tracks: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    ridge: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve the shared two-dimensional inverse and return its projector.

    Args:
        q_vectors: ``(B,H,N,2)`` projection rows.
        signed_tracks: ``(B,N,T)`` link evidence.
        link_mask: ``(B,N)`` active-link mask.
    Returns:
        reconstructed motion ``(B,H,T,2)``, observable projector
        ``(B,H,2,2)`` and its soft effective rank ``(B,H)``.
    """

    q = q_vectors.float()
    # Absolute Doppler units are quotiented later.  Unit axes keep the inverse
    # governed by view geometry rather than an arbitrary link-length scale.
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-6)
    mask = link_mask[:, None, :, None].float()
    q_masked = q * mask
    normal = torch.einsum("bhni,bhnj->bhij", q_masked, q_masked)
    eye = torch.eye(2, device=q.device, dtype=q.dtype)
    regularized = normal + float(ridge) * eye
    rhs = torch.einsum("bhni,bnt->bhit", q_masked, signed_tracks.float())
    # Keep the tiny normal equation outside AMP.  Half-precision inversion of
    # a nearly rank-one link frame is both unsupported and physically unsafe.
    reconstructed = torch.linalg.solve(
        regularized.float(), rhs.float()
    ).transpose(-1, -2)
    projector = torch.linalg.solve(regularized.float(), normal.float())
    projector = 0.5 * (projector + projector.transpose(-1, -2))
    effective_rank = torch.diagonal(
        projector, dim1=-2, dim2=-1
    ).sum(dim=-1)
    return reconstructed, projector, effective_rank


def temporal_metric_gram(velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a scale-quotient temporal Gram and pre-normalization energy."""

    centered = velocity - velocity.mean(dim=-2, keepdim=True)
    energy = centered.square().mean(dim=(-1, -2))
    gram = centered @ centered.transpose(-1, -2)
    scale = gram.square().sum(dim=(-1, -2), keepdim=True).clamp_min(1e-10).sqrt()
    return gram / scale, energy


def so2_motion_orbit_energy(
    q_vectors: torch.Tensor,
    predicted_velocity: torch.Tensor,
    observed_signed_tracks: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    ridge: float = 0.05,
    evidence_floor: float = 2.5e-4,
) -> tuple[torch.Tensor, MotionOrbitDiagnostics]:
    """Compare only the observable SO(2)-quotient temporal motion metric.

    ``predicted_velocity`` has shape ``(B,H,T,2)``.  A low-energy signed
    track is observationally ambiguous (rest, tangential motion, or clutter),
    so it receives continuously vanishing authority rather than a hand-coded
    rest label.
    """

    observed_velocity, projector, effective_rank = observable_inverse(
        q_vectors,
        observed_signed_tracks,
        link_mask,
        ridge=ridge,
    )
    predicted_observable = torch.einsum(
        "bhij,bhtj->bhti", projector, predicted_velocity.float()
    )
    observed_gram, observed_energy = temporal_metric_gram(observed_velocity)
    predicted_gram, _ = temporal_metric_gram(predicted_observable)
    discrepancy = (predicted_gram - observed_gram).square().mean(dim=(-1, -2))
    authority = (
        observed_energy / (observed_energy + float(evidence_floor))
    ) * (effective_rank / 2.0).clamp(0.0, 1.0)
    diagnostics = MotionOrbitDiagnostics(
        effective_rank=effective_rank.detach(),
        observed_energy=observed_energy.detach(),
        authority=authority.detach(),
    )
    return discrepancy * authority, diagnostics
