"""Coordinate-indexed Fourier-slice sufficient statistics.

Each Doppler spectrum is a one-dimensional pushforward of the same latent
two-dimensional velocity measure.  Its characteristic function therefore
samples the latent characteristic function at ``k = xi * q``.  This module
places all synchronized samples in that common physical coordinate system
and returns the adjoint statistic together with the normal-operator kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class ProjectionSliceField:
    descriptor: torch.Tensor
    backprojection: torch.Tensor
    point_spread: torch.Tensor
    information_eigenvalues: torch.Tensor
    quadrature_weights: torch.Tensor


def projection_slice_temporal_normal_field(
    distribution: torch.Tensor,
    tube_mass: torch.Tensor,
    q_vectors: torch.Tensor,
    frequencies_hz: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    max_speed_m_s: float,
    grid_size: int = 7,
    radial_modes: int = 4,
    frame_ridge: float = 0.10,
    confidence_scale: float = 0.01,
) -> ProjectionSliceField:
    """Time-local normal statistic for the finite Fourier-slice experiment.

    Unlike :func:`projection_slice_normal_field`, the returned descriptor
    keeps time as an explicit axis.  Consequently one shared, low-capacity
    map can update the motion measure at time ``t`` only from the synchronized
    physical evidence at the same time.  It cannot use a global MLP to hide a
    class code across all 28 frames.

    Density compensation is computed from the projection frame.  Repeating a
    nearly identical link therefore improves precision but does not multiply
    that direction's contribution, while a complementary link fills a new
    part of the 2-D Fourier plane.
    """
    field = projection_slice_normal_field(
        distribution,
        tube_mass,
        q_vectors,
        frequencies_hz,
        link_mask,
        max_speed_m_s=max_speed_m_s,
        grid_size=grid_size,
        radial_modes=radial_modes,
        frame_ridge=frame_ridge,
        confidence_scale=confidence_scale,
    )
    b, h, t, _ = field.backprojection.shape
    backprojection = torch.cat(
        (field.backprojection.real, field.backprojection.imag), dim=-1
    )
    normal = torch.cat(
        (field.point_spread.real, field.point_spread.imag), dim=-1
    )[:, :, None, :].expand(b, h, t, -1)
    eigenvalues = field.information_eigenvalues[:, :, None, :].expand(
        b, h, t, -1
    )
    # A normalized reliability coordinate distinguishes an unsupported slice
    # from a genuinely near-zero characteristic response without a hard
    # motion/static decision rule.
    active = link_mask[:, :, None].to(tube_mass)
    reliability = (tube_mass * active).sum(dim=1) / active.sum(
        dim=1
    ).clamp_min(1.0)
    reliability = (
        reliability / (reliability + max(float(confidence_scale), 1e-8))
    )[:, None, :, None].expand(b, h, t, 1)
    descriptor = torch.cat(
        (backprojection, normal, eigenvalues, reliability), dim=-1
    ).to(distribution.dtype)
    return ProjectionSliceField(
        descriptor=descriptor,
        backprojection=field.backprojection,
        point_spread=field.point_spread,
        information_eigenvalues=field.information_eigenvalues,
        quadrature_weights=field.quadrature_weights,
    )


def _projective_frame_weights(
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Density-compensation weights for non-uniform projection directions."""
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    active = link_mask[:, None].expand(q.shape[:-1]).float()
    dot = torch.einsum("bhnc,bhmc->bhnm", q, q)
    pair_active = active.unsqueeze(-1) * active.unsqueeze(-2)
    kernel = (1.0 + 2.0 * dot.square()) * pair_active
    links = q.shape[-2]
    eye = torch.eye(links, device=q.device, dtype=q.dtype).view(
        1, 1, links, links
    )
    inverse = torch.linalg.inv(kernel + float(ridge) * eye)
    leverage = torch.diagonal(
        kernel @ inverse, dim1=-2, dim2=-1
    ).clamp_min(0.0)
    weights = leverage * active
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def projection_slice_normal_field(
    distribution: torch.Tensor,
    tube_mass: torch.Tensor,
    q_vectors: torch.Tensor,
    frequencies_hz: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    max_speed_m_s: float,
    grid_size: int = 7,
    radial_modes: int = 4,
    frame_ridge: float = 0.10,
    confidence_scale: float = 0.01,
) -> ProjectionSliceField:
    """Return ``(A*Wy, A*WA)`` for synchronized Doppler projections.

    Args:
        distribution: Coherent Doppler distributions ``(B,N,T,F)``.
        tube_mass: Label-free motion reliability ``(B,N,T)``.
        q_vectors: Candidate bistatic projection vectors ``(B,H,N,2)``.
        frequencies_hz: Signed Doppler-bin coordinates ``(F,)``.
        link_mask: Active links ``(B,N)``.

    The normal operator is shift invariant for the density-compensated
    independent-slice experiment, so it is represented by its point-spread
    kernel on the same velocity grid instead of a dense ``J x J`` matrix.
    """
    if grid_size < 3 or grid_size % 2 == 0:
        raise ValueError("grid_size must be an odd integer >= 3.")
    if radial_modes < 1:
        raise ValueError("radial_modes must be positive.")
    if distribution.ndim != 4 or q_vectors.ndim != 4:
        raise ValueError("Expected distribution (B,N,T,F) and q (B,H,N,2).")

    original_dtype = distribution.dtype
    distribution = distribution.float()
    q = q_vectors.detach().float()
    frequencies = frequencies_hz.detach().float()
    mask = link_mask.float()

    # The exact dual coordinate of a uniformly sampled Doppler axis.  Using
    # the physical frequency span avoids treating FFT index as a geometry.
    if frequencies.numel() > 1:
        step_hz = (frequencies[1:] - frequencies[:-1]).abs().median()
    else:
        step_hz = frequencies.new_tensor(1.0)
    period_hz = step_hz * float(frequencies.numel())
    radial_index = torch.arange(
        1, radial_modes + 1, device=q.device, dtype=q.dtype
    )
    xi = (2.0 * math.pi / period_hz.clamp_min(1e-6)) * radial_index
    observed_phase = torch.exp(
        -1j * xi[:, None] * frequencies[None, :]
    )
    characteristic = torch.einsum(
        "bntf,rf->bntr", distribution.to(observed_phase.dtype), observed_phase
    )

    reliability = (
        tube_mass.float()
        / (tube_mass.float() + max(float(confidence_scale), 1e-8))
    )
    reliability = reliability * mask.unsqueeze(-1)
    characteristic = characteristic * reliability.unsqueeze(-1)

    axis = torch.linspace(
        -float(max_speed_m_s),
        float(max_speed_m_s),
        grid_size,
        device=q.device,
        dtype=q.dtype,
    )
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
    velocity_grid = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)

    q_dot_v = torch.einsum("bhnc,jc->bhnj", q, velocity_grid)
    synthesis_phase = torch.exp(
        1j * xi.view(1, 1, 1, radial_modes, 1)
        * q_dot_v.unsqueeze(-2)
    )
    weights = _projective_frame_weights(q, link_mask, frame_ridge)

    # b=A*Wy.  The temporal reliability stays in y; directional density
    # compensation is carried by W.
    backprojection = torch.einsum(
        "bhn,bntr,bhnrj->bhtj",
        weights.to(characteristic.dtype),
        characteristic,
        synthesis_phase,
    ) / float(radial_modes)

    # J=A*WA is represented by its impulse response.  This explicitly reports
    # the finite-view blur/zero-space to the learned task prior.
    point_spread = torch.einsum(
        "bhn,bhnrj->bhj",
        weights.to(synthesis_phase.dtype),
        synthesis_phase,
    ) / float(radial_modes)

    unit_q = F.normalize(q, dim=-1, eps=1e-6)
    information = torch.einsum(
        "bhn,bhnc,bhnd->bhcd", weights, unit_q, unit_q
    ).float()
    eigenvalues = torch.linalg.eigvalsh(information)

    descriptor = torch.cat(
        (
            backprojection.real.flatten(start_dim=-2),
            backprojection.imag.flatten(start_dim=-2),
            point_spread.real,
            point_spread.imag,
            eigenvalues,
        ),
        dim=-1,
    ).to(original_dtype)
    return ProjectionSliceField(
        descriptor=descriptor,
        backprojection=backprojection,
        point_spread=point_spread,
        information_eigenvalues=eigenvalues,
        quadrature_weights=weights,
    )
