"""Soft physical pullback of learned one-dimensional projection fields.

The routines in this file deliberately do *not* solve for a unique planar
velocity.  A link reports a field on its signed projection axis.  Known
bistatic geometry only pulls that field back to a common velocity disk, where
several links are accumulated.  Consequently weak or mutually redundant
views retain a broad field instead of producing a brittle pseudoinverse.

All operations are parameter free.  Learning is confined to the link report
and the task decoder in :mod:`pom_model`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def unit_disk_grid(size: int, *, device=None, dtype=None) -> torch.Tensor:
    """Return the Cartesian points of a square grid that lie in the unit disk."""

    if size < 5 or size % 2 == 0:
        raise ValueError("unit-disk grid size must be odd and at least five")
    axis = torch.linspace(-1.0, 1.0, size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    return points[points.square().sum(dim=-1) <= 1.0 + 1e-7]


def centered_parity_field(
    coefficients: torch.Tensor,
    projection_axis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize an exactly centered odd/even projection-axis field.

    ``coefficients`` has shape ``(B,N,T,C,4)``.  Its first two coefficients
    multiply reflection-odd basis functions and the last two multiply
    reflection-even non-constant basis functions.  The returned complete
    field has shape ``(B,N,T,F,C)`` and is centered exactly along ``F``.
    """

    if coefficients.ndim != 5 or coefficients.shape[-1] != 4:
        raise ValueError("coefficients must have shape (B,N,T,C,4)")
    if projection_axis.ndim != 1:
        raise ValueError("projection_axis must be one-dimensional")
    x = projection_axis.to(coefficients)
    odd_basis = torch.stack((x, torch.sin(torch.pi * x)), dim=0)
    even_basis = torch.stack(
        (torch.cos(torch.pi * x), torch.cos(2.0 * torch.pi * x)), dim=0
    )
    even_basis = even_basis - even_basis.mean(dim=-1, keepdim=True)
    odd = torch.einsum("bntck,kf->bntfc", coefficients[..., :2], odd_basis)
    even = torch.einsum("bntck,kf->bntfc", coefficients[..., 2:], even_basis)
    complete = odd + even
    complete = complete - complete.mean(dim=-2, keepdim=True)
    return complete, odd, even


def normalized_projection_pullback(
    projection_field: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    projection_axis: torch.Tensor,
    velocity_points: torch.Tensor,
    *,
    kernel_width: float = 0.12,
) -> torch.Tensor:
    """Pull link fields to a shared velocity disk with normalized kernels.

    Args:
        projection_field: ``(B,N,T,F,C)`` centered per-link fields.
        q_vectors: ``(B,H,N,2)`` bistatic projection directions.
        link_mask: ``(B,N)`` active-link mask.
        projection_axis: signed coordinates of the field bins.
        velocity_points: ``(M,2)`` points in the unit velocity disk.

    Returns:
        The accumulated field ``(B,H,T,M,C)``.  Each link contributes unit
        kernel mass at every velocity point, so scale cannot grow merely by
        refining the one-dimensional discretization.
    """

    if projection_field.ndim != 5:
        raise ValueError("projection_field must have shape (B,N,T,F,C)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if link_mask.shape != (q_vectors.shape[0], q_vectors.shape[2]):
        raise ValueError("link_mask must have shape (B,N)")
    if projection_field.shape[:2] != (q_vectors.shape[0], q_vectors.shape[2]):
        raise ValueError("projection field and q_vectors disagree on B or N")
    if projection_field.shape[-2] != projection_axis.numel():
        raise ValueError("projection field bin count does not match its axis")
    if kernel_width <= 0.0:
        raise ValueError("kernel_width must be positive")

    field = projection_field.float()
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    points = velocity_points.to(q)
    axis = projection_axis.to(q)
    projected_coordinate = torch.einsum("bhnc,mc->bhnm", q, points)
    logits = -0.5 * (
        (projected_coordinate.unsqueeze(-1) - axis) / float(kernel_width)
    ).square()
    kernel = torch.softmax(logits, dim=-1)
    pulled_per_link = torch.einsum("bhnmf,bntfc->bhntmc", kernel, field)
    active = link_mask[:, None, :, None, None, None].to(pulled_per_link)
    accumulated = (pulled_per_link * active).sum(dim=2)
    accumulated = accumulated / active.sum(dim=2).clamp_min(1.0)
    return accumulated.to(projection_field.dtype)


def analytic_projection_pullback_per_link(
    coefficients: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    velocity_points: torch.Tensor,
    *,
    phase_report: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate every link's continuous field on the shared velocity disk.

    This is the non-discretized counterpart of
    :func:`normalized_projection_pullback`.  Because the learned field uses a
    fixed four-function basis, evaluating it at ``q^T nu`` is both exact and
    substantially cheaper than constructing a dense one-dimensional kernel.

    The returned tensor has shape ``(B,H,N,T,M,C)``.  Keeping the link axis is
    useful for held-link and cross-view audits; it does not change the model's
    forward path or introduce trainable parameters.
    """

    if coefficients.ndim != 5 or coefficients.shape[-1] != 4:
        raise ValueError("coefficients must have shape (B,N,T,C,4)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if link_mask.shape != (q_vectors.shape[0], q_vectors.shape[2]):
        raise ValueError("link_mask must have shape (B,N)")
    if coefficients.shape[:2] != (q_vectors.shape[0], q_vectors.shape[2]):
        raise ValueError("coefficients and q_vectors disagree on B or N")
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    points = velocity_points.to(q)
    coordinate = torch.einsum("bhnc,mc->bhnm", q, points)
    basis = torch.stack(
        (
            coordinate,
            torch.sin(torch.pi * coordinate),
            torch.cos(torch.pi * coordinate),
            torch.cos(2.0 * torch.pi * coordinate),
        ),
        dim=-1,
    )
    pulled_per_link = torch.einsum(
        "bntck,bhnmk->bhntmc", coefficients.float(), basis
    )
    if phase_report is not None:
        if phase_report.shape != coefficients.shape[:3]:
            raise ValueError("phase_report must have shape (B,N,T)")
        anchor = (
            phase_report[:, None, :, :, None].float()
            * coordinate[:, :, :, None, :]
        )
        pulled_per_link = pulled_per_link + F.pad(
            anchor.unsqueeze(-1),
            (0, pulled_per_link.shape[-1] - 1),
        )
    active = link_mask[:, None, :, None, None, None].to(pulled_per_link)
    return (pulled_per_link * active).to(coefficients.dtype)


def analytic_projection_pullback(
    coefficients: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    velocity_points: torch.Tensor,
    *,
    phase_report: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate and average continuous link fields on projected points.

    This retains the established Projection-Fiber inference exactly.  The
    separate per-link helper above merely exposes the sufficient statistics
    needed by zero-training diagnostics.
    """

    pulled_per_link = analytic_projection_pullback_per_link(
        coefficients,
        q_vectors,
        link_mask,
        velocity_points,
        phase_report=phase_report,
    )
    active = link_mask[:, None, :, None, None, None].to(pulled_per_link)
    accumulated = (pulled_per_link * active).sum(dim=2)
    accumulated = accumulated / active.sum(dim=2).clamp_min(1.0)
    return accumulated.to(coefficients.dtype)


def complementary_fiber_product(
    per_link_field: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct a geometry-localized pair interaction field.

    Args:
        per_link_field: Pulled fields shaped ``(B,H,N,T,M,C)``.
        q_vectors: Corresponding projection directions ``(B,H,N,2)``.
        link_mask: Optional active-link mask ``(B,N)``.

    Each active pair contributes

    ``|det(unit(q_i), unit(q_j))| * field_i * field_j``.

    The sum is divided by the *number of active pairs*, not by the sum of
    determinant weights.  Consequently parallel views open no interaction
    capacity, while complementary views retain their physical magnitude.  No
    learned reliability or trainable parameter enters this operation.
    """

    if per_link_field.ndim != 6:
        raise ValueError("per_link_field must have shape (B,H,N,T,M,C)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if per_link_field.shape[:3] != q_vectors.shape[:3]:
        raise ValueError("per_link_field and q_vectors disagree on B, H or N")
    b, _, n, _, _, _ = per_link_field.shape
    if link_mask is None:
        link_mask = torch.ones(b, n, device=per_link_field.device)
    if link_mask.shape != (b, n):
        raise ValueError("link_mask must have shape (B,N)")
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    field = per_link_field.float()
    total = torch.zeros_like(field[:, :, 0])
    pair_count = field.new_zeros((b, 1, 1, 1, 1))
    for left in range(n):
        for right in range(left + 1, n):
            active = (link_mask[:, left] * link_mask[:, right]).to(field)
            determinant = (
                q[:, :, left, 0] * q[:, :, right, 1]
                - q[:, :, left, 1] * q[:, :, right, 0]
            ).abs()
            total = total + (
                active[:, None, None, None, None]
                * determinant[:, :, None, None, None]
                * field[:, :, left]
                * field[:, :, right]
            )
            pair_count = pair_count + active[:, None, None, None, None]
    return (total / pair_count.clamp_min(1.0)).to(per_link_field.dtype)


def joint_quotient_pair_features(
    per_link_field: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate the degree-two algebra of complementary view quotients.

    Every active pair is evaluated at the same task-equivalent coordinate and
    lifted to ``[a + b, a * b, abs(a - b)]``.  Its contribution is weighted
    by ``abs(det(unit(q_i), unit(q_j)))`` and divided by the number of active
    pairs.  Hence redundant views open no interaction capacity, while the
    geometric weight is never interpreted as measurement reliability.

    Returns the joint features ``(B,H,T,M,3*C)``, active pair counts ``(B,)``,
    and mean geometric complementarity ``(B,H)``.
    """

    if per_link_field.ndim != 6:
        raise ValueError("per_link_field must have shape (B,H,N,T,M,C)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if per_link_field.shape[:3] != q_vectors.shape[:3]:
        raise ValueError("per_link_field and q_vectors disagree on B, H or N")
    b, h, n, t, m, c = per_link_field.shape
    if link_mask is None:
        link_mask = torch.ones(b, n, device=per_link_field.device)
    if link_mask.shape != (b, n):
        raise ValueError("link_mask must have shape (B,N)")

    field = per_link_field.float()
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    total = field.new_zeros((b, h, t, m, 3 * c))
    pair_count = field.new_zeros((b, 1, 1, 1, 1))
    complementarity = field.new_zeros((b, h))
    for left in range(n):
        for right in range(left + 1, n):
            active = (link_mask[:, left] * link_mask[:, right]).to(field)
            determinant = (
                q[:, :, left, 0] * q[:, :, right, 1]
                - q[:, :, left, 1] * q[:, :, right, 0]
            ).abs()
            a = field[:, :, left]
            other = field[:, :, right]
            generators = torch.cat(
                (a + other, a * other, (a - other).abs()), dim=-1
            )
            weight = active[:, None] * determinant
            total = total + weight[:, :, None, None, None] * generators
            complementarity = complementarity + weight
            pair_count = pair_count + active[:, None, None, None, None]

    normalized_count = pair_count.clamp_min(1.0)
    features = total / normalized_count
    mean_complementarity = complementarity / normalized_count[:, :, 0, 0, 0]
    return (
        features.to(per_link_field.dtype),
        pair_count[:, 0, 0, 0, 0],
        mean_complementarity.to(per_link_field.dtype),
    )


def disk_harmonic_signature(
    field: torch.Tensor,
    velocity_points: torch.Tensor,
) -> torch.Tensor:
    """Return fixed degree-zero/one/two disk moments of a pulled-back field."""

    if field.ndim != 5:
        raise ValueError("field must have shape (B,H,T,M,C)")
    points = velocity_points.to(field)
    if points.shape != (field.shape[-2], 2):
        raise ValueError("velocity point count does not match field")
    x, y = points.unbind(dim=-1)
    basis = torch.stack(
        (
            torch.ones_like(x),
            x,
            y,
            x.square() - y.square(),
            2.0 * x * y,
            x.square() + y.square(),
        ),
        dim=-1,
    )
    basis = basis / basis.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-6)
    return torch.einsum("bhtmc,mk->bhtck", field, basis) / float(points.shape[0])
