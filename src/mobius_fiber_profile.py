"""Profile likelihood for a motion candidate under CSI-ratio nuisance fibers.

For a dominant dynamic path, a complex CSI ratio can be written as

    r(t) = (a z(t) + b) / (c z(t) + d),

where ``z(t)`` contains the motion-dependent path phase and ``(a,b,c,d)``
contain static channel/multipath nuisance.  This module analytically profiles
out that nuisance.  It therefore scores a *motion equivalence class* rather
than forcing a learned motion atom to reconstruct raw phase or DFS.

The fit and score use disjoint temporal segments.  Four complex nuisance
parameters cannot consequently interpolate every candidate trajectory and
claim a zero physical residual.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MobiusProfileResult:
    train_nmse: torch.Tensor
    validation_nmse: torch.Tensor
    coefficients: torch.Tensor
    valid_fraction: torch.Tensor


@dataclass(frozen=True)
class MobiusCrossRatio:
    coordinate: torch.Tensor
    reliability: torch.Tensor


def local_mobius_cross_ratio(
    trajectory: torch.Tensor,
    *,
    gap: int = 4,
    epsilon: float = 1e-6,
) -> MobiusCrossRatio:
    """Return a bounded local coordinate invariant to every Mobius map.

    Four samples ``(a,b,c,d)`` separated by ``gap`` define

        chi = ((a-c)(b-d)) / ((a-d)(b-c)).

    ``chi`` is unchanged by ``z -> (az+b)/(cz+d)``.  The bounded real chart
    ``atan(Re chi)`` is used only where the observed cross ratio is nearly
    real and the four points are non-degenerate.  Static/weak windows are
    therefore treated as uninformative instead of being forced to zero.
    """

    gap = int(gap)
    if gap < 1 or trajectory.shape[-1] <= 3 * gap:
        raise ValueError("trajectory is too short for the requested gap")
    a = trajectory[..., : -3 * gap]
    b = trajectory[..., gap : -2 * gap]
    c = trajectory[..., 2 * gap : -gap]
    d = trajectory[..., 3 * gap :]
    numerator = (a - c) * (b - d)
    denominator = (a - d) * (b - c)
    safe = denominator + (denominator.abs() < epsilon).to(denominator) * epsilon
    ratio = numerator / safe
    coordinate = torch.atan(ratio.real)
    reality = ratio.real.abs() / ratio.abs().clamp_min(epsilon)
    # Dimensionless separation certificate.  It is scale neutral and becomes
    # zero for an almost-static quadruple, where no projective motion can be
    # identified reliably.
    adjacent = torch.stack(
        ((a - b).abs(), (b - c).abs(), (c - d).abs()), dim=-1
    )
    spread = adjacent.amin(dim=-1)
    diameter = torch.stack(
        ((a - c).abs(), (a - d).abs(), (b - d).abs()), dim=-1
    ).amax(dim=-1)
    separation = (spread / diameter.clamp_min(epsilon)).clamp(0.0, 1.0)
    reliability = (reality * separation).clamp(0.0, 1.0)
    reliability = torch.where(
        denominator.abs() >= epsilon,
        reliability,
        torch.zeros_like(reliability),
    )
    return MobiusCrossRatio(coordinate=coordinate, reliability=reliability)


def _homogeneous_mobius_fit(
    candidate: torch.Tensor,
    observation: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Fit ``r=(az+b)/(cz+d)`` in homogeneous complex coordinates.

    ``candidate`` and ``observation`` have the same prefix and a final time
    axis.  The returned coefficients have final width four and unit norm.
    """

    if candidate.shape != observation.shape:
        raise ValueError("candidate and observation must have equal shapes")
    if candidate.shape[-1] < 5:
        raise ValueError("at least five time samples are required")
    design = torch.stack(
        (
            candidate,
            torch.ones_like(candidate),
            -observation * candidate,
            -observation,
        ),
        dim=-1,
    )
    # A tiny deterministic Tikhonov row fixes the scale only in degenerate
    # almost-static windows; it does not select a motion candidate.
    if ridge > 0.0:
        eye = torch.eye(4, dtype=design.dtype, device=design.device)
        eye = eye.reshape(*((1,) * (design.ndim - 2)), 4, 4)
        design = torch.cat(
            (design, float(ridge) ** 0.5 * eye.expand(*design.shape[:-2], 4, 4)),
            dim=-2,
        )
    _, _, vh = torch.linalg.svd(design, full_matrices=False)
    coefficients = vh[..., -1, :].conj()
    return coefficients / coefficients.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def apply_mobius(
    candidate: torch.Tensor,
    coefficients: torch.Tensor,
    *,
    denominator_floor: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply fitted coefficients and return prediction plus validity mask."""

    a, b, c, d = coefficients.unbind(dim=-1)
    numerator = a[..., None] * candidate + b[..., None]
    denominator = c[..., None] * candidate + d[..., None]
    valid = denominator.abs() >= float(denominator_floor)
    safe = torch.where(
        valid,
        denominator,
        denominator / denominator.abs().clamp_min(1e-8) * denominator_floor,
    )
    return numerator / safe, valid


def _normalized_error(
    prediction: torch.Tensor,
    observation: torch.Tensor,
    reference_mean: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = valid.to(observation.real.dtype)
    squared = (prediction - observation).abs().square()
    baseline = (observation - reference_mean[..., None]).abs().square()
    numerator = (squared * weight).sum(dim=-1)
    denominator = (baseline * weight).sum(dim=-1).clamp_min(1e-8)
    fraction = weight.mean(dim=-1)
    return numerator / denominator, fraction


def mobius_profile_train_validation(
    candidate: torch.Tensor,
    observation: torch.Tensor,
    *,
    fit_fraction: float = 0.5,
    ridge: float = 1e-7,
    denominator_floor: float = 1e-4,
) -> MobiusProfileResult:
    """Fit nuisance on an initial time segment and score the held-out tail.

    Prefix dimensions may represent samples, hidden operators, links and
    subcarriers.  A score below one beats the constant complex-ratio predictor
    estimated on the fit segment.
    """

    if candidate.shape != observation.shape:
        raise ValueError("candidate and observation must have equal shapes")
    width = candidate.shape[-1]
    split = int(round(width * float(fit_fraction)))
    split = min(max(split, 5), width - 4)
    train_candidate, valid_candidate = candidate[..., :split], candidate[..., split:]
    train_observation, valid_observation = (
        observation[..., :split],
        observation[..., split:],
    )
    coefficients = _homogeneous_mobius_fit(
        train_candidate, train_observation, ridge=ridge
    )
    reference = train_observation.mean(dim=-1)
    train_prediction, train_valid = apply_mobius(
        train_candidate, coefficients, denominator_floor=denominator_floor
    )
    validation_prediction, validation_valid = apply_mobius(
        valid_candidate, coefficients, denominator_floor=denominator_floor
    )
    train_nmse, _ = _normalized_error(
        train_prediction, train_observation, reference, train_valid
    )
    validation_nmse, valid_fraction = _normalized_error(
        validation_prediction,
        valid_observation,
        reference,
        validation_valid,
    )
    return MobiusProfileResult(
        train_nmse=train_nmse,
        validation_nmse=validation_nmse,
        coefficients=coefficients,
        valid_fraction=valid_fraction,
    )
