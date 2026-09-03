"""Analytic transfer of interval-valued Doppler support across RF views."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def local_average_measure(measure: torch.Tensor, radius: int) -> torch.Tensor:
    """Average a ``(...,T,F)`` foreground measure over a local time window."""

    if int(radius) <= 0:
        return measure
    time, frequency = measure.shape[-2:]
    flat = measure.reshape(-1, 1, time, frequency).transpose(-1, -2)
    averaged = F.avg_pool1d(
        flat.reshape(-1, 1, time),
        kernel_size=2 * int(radius) + 1,
        stride=1,
        padding=int(radius),
        count_include_pad=False,
    ).reshape(*flat.shape).transpose(-1, -2)
    return averaged.reshape_as(measure)


def weighted_support_interval(
    measure: torch.Tensor,
    bins: torch.Tensor,
    *,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    include_zero: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weighted quantile support and its foreground mass.

    ``measure`` ends in ``(T,F)`` and ``bins`` is ordered.  No amplitude is
    shared across links: mass is used only to identify the visible support of
    each individual link.
    """

    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("support quantiles must satisfy 0<=low<high<=1")
    mass = measure.float().clamp_min(0.0)
    total = mass.sum(dim=-1)
    probability = mass / total.unsqueeze(-1).clamp_min(1e-8)
    cdf = probability.cumsum(dim=-1)

    def locate(quantile: float) -> torch.Tensor:
        index = (cdf >= float(quantile)).float().argmax(dim=-1)
        return bins.to(mass)[index]

    lower = locate(lower_quantile)
    upper = locate(upper_quantile)
    available = total > 1e-8
    lower = torch.where(available, lower, torch.zeros_like(lower))
    upper = torch.where(available, upper, torch.zeros_like(upper))
    if include_zero:
        lower = torch.minimum(lower, torch.zeros_like(lower))
        upper = torch.maximum(upper, torch.zeros_like(upper))
    return lower, upper, total


def project_strip_intersection(
    design: torch.Tensor,
    source_lower: torch.Tensor,
    source_upper: torch.Tensor,
    target_row: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project the intersection of two strips onto a target RF row.

    ``design`` is ``(B,2,2)``; source bounds are ``(B,T,2)``.  In source
    projection coordinates the feasible set is a rectangle.  The extrema of
    a target linear functional occur at rectangle corners and therefore have
    the closed form below.
    """

    inverse = torch.linalg.pinv(design.double()).to(source_lower)
    coefficient = torch.einsum("bi,bij->bj", target_row, inverse)
    coefficient = coefficient[:, None]
    first = coefficient * source_lower
    second = coefficient * source_upper
    lower = torch.minimum(first, second).sum(dim=-1)
    upper = torch.maximum(first, second).sum(dim=-1)
    return lower, upper


def containment_violation(
    predicted_lower: torch.Tensor,
    predicted_upper: torch.Tensor,
    observed_lower: torch.Tensor,
    observed_upper: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """One-sided error for ``observed support subset predicted support``."""

    gap = (predicted_lower - observed_lower).clamp_min(0.0) + (
        observed_upper - predicted_upper
    ).clamp_min(0.0)
    return (gap / max(float(scale), 1e-8)).square()
