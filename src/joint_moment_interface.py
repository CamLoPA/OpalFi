"""Parameter-free joint-moment observables for synchronized WiFi links.

For a planar equivalent motion with second moment ``Q``, a link with
projection row ``q_i`` observes the marginal second moment

    nu_i = q_i^T Q q_i.

Two marginals do not identify a general ``Sym(2)`` state.  The missing scalar
is the synchronized joint moment

    kappa_ij = q_i^T Q q_j
             = rho_ij sqrt(nu_i nu_j).

This module deliberately contains no learned map.  It extracts candidate
``rho`` measurements from DFS or CSI-ratio phase, constructs the smallest PSD
joint report, and analytically transports it to a new receiver geometry.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _single_spatial_map(x: torch.Tensor, *, name: str) -> torch.Tensor:
    """Return ``(B,N,H,W)`` from one-channel or replicated image tensors."""

    if x.ndim == 4:
        return x.float()
    if x.ndim != 5:
        raise ValueError(f"{name} must be (B,N,H,W) or (B,N,C,H,W)")
    if x.shape[2] == 1:
        return x[:, :, 0].float()
    # Replicated DFS channels contain the same physical map.  Averaging is
    # also a deterministic quotient of an optional pseudo-RGB representation.
    return x.float().mean(dim=2)


def _resize_time(field: torch.Tensor, steps: int) -> torch.Tensor:
    """Resize only the final time axis of an arbitrary leading-rank tensor."""

    width = field.shape[-1]
    if width == int(steps):
        return field
    flat = field.reshape(-1, 1, width)
    return F.interpolate(
        flat,
        size=int(steps),
        mode="linear",
        align_corners=False,
    ).reshape(*field.shape[:-1], int(steps))


def dfs_signed_moments(
    dfs: torch.Tensor,
    *,
    steps: int = 28,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed first and raw second DFS moments, each ``(B,N,T)``.

    Only a per-sample/link affine intensity nuisance is removed.  Frequency is
    kept in normalized physical order ``[-1,1]`` and time order is preserved.
    """

    image = _single_spatial_map(dfs, name="dfs")
    image = torch.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    image = image - image.amin(dim=(-2, -1), keepdim=True)
    image = _resize_time(image, int(steps))
    distribution = image.transpose(-1, -2).clamp_min(0.0)  # B,N,T,F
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
    first = torch.sum(distribution * frequency, dim=-1)
    second = torch.sum(distribution * frequency.square(), dim=-1)
    return first, second


def csi_ratio_phase_increment_field(
    ap: torch.Tensor,
    *,
    steps: int = 28,
) -> torch.Tensor:
    """Return circular phase increments ``(B,N,30,T)`` without learning.

    The precomputed single-channel AP map stacks 30 amplitude rows followed by
    30 phase rows.  A constant phase offset cancels; ``atan2`` removes phase
    wrap impulses.  Per-subcarrier centering removes only static drift.
    """

    image = _single_spatial_map(ap, name="ap")
    if image.shape[-2] < 60:
        raise ValueError("AP map must contain 30 amplitude and 30 phase rows")
    phase = image[..., 30:60, :]
    minimum = phase.amin(dim=(-2, -1), keepdim=True)
    maximum = phase.amax(dim=(-2, -1), keepdim=True)
    angle = 2.0 * math.pi * (phase - minimum) / (
        maximum - minimum
    ).clamp_min(1e-6)
    raw = angle[..., 1:] - angle[..., :-1]
    increment = torch.atan2(torch.sin(raw), torch.cos(raw))
    increment = _resize_time(increment, int(steps))
    return increment - increment.mean(dim=-1, keepdim=True)


def local_temporal_average(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Average a moment over the same local window used for joint moments."""

    if int(radius) <= 0:
        return x
    width = 2 * int(radius) + 1
    flat = x.reshape(-1, 1, x.shape[-1])
    return F.avg_pool1d(
        flat,
        kernel_size=width,
        stride=1,
        padding=int(radius),
        count_include_pad=False,
    ).reshape_as(x)


def _bounded_correlation(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    reduce_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    left = left - left.mean(dim=reduce_dim, keepdim=True)
    right = right - right.mean(dim=reduce_dim, keepdim=True)
    numerator = torch.sum(left * right, dim=reduce_dim)
    denominator = torch.sqrt(
        torch.sum(left.square(), dim=reduce_dim)
        * torch.sum(right.square(), dim=reduce_dim)
    ).clamp_min(eps)
    return (numerator / denominator).clamp(-1.0, 1.0)


def joint_coupling_candidates(
    dfs_first: torch.Tensor,
    dfs_second: torch.Tensor,
    phase_increment: torch.Tensor,
    left: int,
    right: int,
    *,
    radius: int = 2,
) -> dict[str, torch.Tensor]:
    """Return zero-parameter candidates for ``rho_ij(t)`` in ``[-1,1]``."""

    first_left = dfs_first[:, int(left)]
    first_right = dfs_first[:, int(right)]
    second_left = dfs_second[:, int(left)]
    second_right = dfs_second[:, int(right)]
    centroid_product = local_temporal_average(
        first_left * first_right, int(radius)
    ) / torch.sqrt(second_left * second_right).clamp_min(1e-6)

    phase_left = phase_increment[:, int(left)]
    phase_right = phase_increment[:, int(right)]
    subcarrier = _bounded_correlation(
        phase_left,
        phase_right,
        reduce_dim=-2,
    )

    # A robust scalar phase flow avoids granting noisy subcarriers equal
    # authority.  Its local temporal correlation tests a distinct observable
    # assumption from the instantaneous cross-subcarrier correlation above.
    flow_left = phase_left.median(dim=-2).values
    flow_right = phase_right.median(dim=-2).values
    mean_left = local_temporal_average(flow_left, int(radius))
    mean_right = local_temporal_average(flow_right, int(radius))
    centered_left = flow_left - mean_left
    centered_right = flow_right - mean_right
    temporal = local_temporal_average(
        centered_left * centered_right, int(radius)
    ) / torch.sqrt(
        local_temporal_average(centered_left.square(), int(radius))
        * local_temporal_average(centered_right.square(), int(radius))
    ).clamp_min(1e-6)

    return {
        "independent_zero": torch.zeros_like(centroid_product),
        "dfs_centroid_product": centroid_product.clamp(-1.0, 1.0),
        "phase_subcarrier_correlation": subcarrier,
        "phase_flow_temporal_correlation": temporal.clamp(-1.0, 1.0),
    }


def joint_report_from_marginals(
    nu_left: torch.Tensor,
    nu_right: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Construct the smallest PSD joint moment matrix ``(...,2,2)``."""

    nu_left = nu_left.clamp_min(0.0)
    nu_right = nu_right.clamp_min(0.0)
    kappa = rho.clamp(-1.0, 1.0) * torch.sqrt(nu_left * nu_right)
    first = torch.stack((nu_left, kappa), dim=-1)
    second = torch.stack((kappa, nu_right), dim=-1)
    return torch.stack((first, second), dim=-2)


def invert_joint_report(
    design: torch.Tensor,
    report: torch.Tensor,
    *,
    psd_project: bool = True,
) -> torch.Tensor:
    """Return ``Q=B^dagger R B^dagger.T`` for batched/time reports."""

    if design.shape[-2:] != (2, 2) or report.shape[-2:] != (2, 2):
        raise ValueError("design and report must end in (2,2)")
    inverse = torch.linalg.pinv(design.double()).to(report.dtype)
    q_state = torch.einsum(
        "bij,btjk,bkl->btil",
        inverse,
        report,
        inverse.transpose(-1, -2),
    )
    q_state = 0.5 * (q_state + q_state.transpose(-1, -2))
    if psd_project:
        eigenvalue, eigenvector = torch.linalg.eigh(q_state.double())
        eigenvalue = eigenvalue.clamp_min(0.0)
        q_state = (
            eigenvector
            @ torch.diag_embed(eigenvalue)
            @ eigenvector.transpose(-1, -2)
        ).to(report.dtype)
    return q_state


def render_second_moment(q: torch.Tensor, q_state: torch.Tensor) -> torch.Tensor:
    """Render ``q^T Q_t q`` with q shaped ``(B,2)`` and Q ``(B,T,2,2)``."""

    return torch.einsum("bi,btij,bj->bt", q, q_state, q)
