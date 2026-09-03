"""Geometry-response relations for equivalent WiFi motion measures.

This module deliberately does not reconstruct a DFS image.  It compares only
dimensionless relations that must change coherently when one shared planar
motion measure is viewed by different bistatic projection rows:

* signed direction ``E[f] / sqrt(E[f^2])``;
* event-normalized projected scale ``sqrt(E[f^2])``;
* their first temporal differences (gesture-stage transitions).

The comparison retains one event-shared scale gauge and one hidden operator
hypothesis for all links and times.  It never fits a private decoder or gauge
to an individual receiver.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProjectionResponse:
    signed_direction: torch.Tensor
    relative_scale: torch.Tensor
    confidence: torch.Tensor


def _event_normalize_scale(scale: torch.Tensor, link_axis: int) -> torch.Tensor:
    """Remove one positive scale shared by every link and time in an event."""

    time_axis = scale.ndim - 1
    axes = tuple(sorted((link_axis % scale.ndim, time_axis)))
    rms = scale.square().mean(dim=axes, keepdim=True).clamp_min(1e-10).sqrt()
    return scale / rms


def response_from_dfs(
    dfs: torch.Tensor,
    *,
    temporal_background_quotient: bool = False,
) -> ProjectionResponse:
    """Extract coarse signed response from ``(B,N,T,F)`` DFS evidence."""

    if dfs.ndim != 4:
        raise ValueError(f"DFS must have shape (B,N,T,F), got {tuple(dfs.shape)}")
    distribution = dfs.float().clamp_min(0.0)
    distribution = distribution / distribution.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if temporal_background_quotient:
        # A stationary path occupies a time-persistent frequency profile.  Its
        # per-event temporal median is a nuisance quotient, not a learned
        # motion extractor.  Only positive innovation above that background
        # supplies signed motion evidence; frames with no innovation retain a
        # wide uncertainty through the detached dynamic-mass confidence.
        background = distribution.median(dim=-2, keepdim=True).values
        innovation = (distribution - background).clamp_min(0.0)
        dynamic_mass = innovation.sum(dim=-1)
        distribution = innovation / dynamic_mass.unsqueeze(-1).clamp_min(1e-8)
    else:
        dynamic_mass = torch.ones_like(distribution[..., 0])
    frequency = torch.linspace(
        -1.0,
        1.0,
        distribution.shape[-1],
        device=distribution.device,
        dtype=distribution.dtype,
    )
    first = torch.sum(distribution * frequency, dim=-1)
    second = torch.sum(distribution * frequency.square(), dim=-1)
    scale = second.clamp_min(1e-10).sqrt()
    signed = first / scale.clamp_min(1e-6)
    relative_scale = _event_normalize_scale(scale, link_axis=1)
    # Absolute dynamic second moment supplies continuous evidence authority.
    # A zero-frequency dominated frame remains uncertain rather than becoming
    # a hard hand-labelled rest target.
    confidence = second * dynamic_mass
    confidence = confidence / confidence.mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    confidence = confidence.clamp(0.0, 4.0) / 4.0
    return ProjectionResponse(signed, relative_scale, confidence.detach())


def response_from_atoms(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
) -> ProjectionResponse:
    """Analytically project a finite planar measure into coarse responses.

    Args:
        q_vectors: ``(B,H,N,2)`` shared bistatic projection rows.
        weights: ``(B,H,T,K)`` non-negative motion masses.
        velocities: ``(B,H,T,K,2)`` planar support velocities.
    """

    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if weights.ndim != 4:
        raise ValueError("weights must have shape (B,H,T,K)")
    if velocities.shape != (*weights.shape, 2):
        raise ValueError("velocities must have shape (B,H,T,K,2)")
    projected = torch.einsum(
        "bhnc,bhtkc->bhntk", q_vectors.float(), velocities.float()
    )
    mass = weights.float().unsqueeze(2)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    first = torch.sum(mass * projected, dim=-1)
    second = torch.sum(mass * projected.square(), dim=-1)
    scale = second.clamp_min(1e-10).sqrt()
    signed = first / scale.clamp_min(1e-6)
    relative_scale = _event_normalize_scale(scale, link_axis=2)
    confidence = torch.ones_like(signed)
    return ProjectionResponse(signed, relative_scale, confidence)


def pairwise_response_energy(
    predicted: ProjectionResponse,
    observed: ProjectionResponse,
    link_mask: torch.Tensor,
    *,
    signed_weight: float = 1.0,
    scale_weight: float = 0.5,
    transition_weight: float = 0.5,
    common_motion_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return per-event/per-hypothesis cross-link relation discrepancy.

    The output shape is ``(B,H)``.  Absolute tracks are never compared: all
    terms are synchronized pairwise link contrasts.  Temporal differences
    test stage/turning behaviour without enforcing a preselected trajectory.
    """

    ps = predicted.signed_direction
    pm = predicted.relative_scale
    os = observed.signed_direction
    om = observed.relative_scale
    oc = observed.confidence
    if ps.ndim != 4 or pm.shape != ps.shape:
        raise ValueError("predicted response must have shape (B,H,N,T)")
    if os.ndim != 3 or om.shape != os.shape or oc.shape != os.shape:
        raise ValueError("observed response must have shape (B,N,T)")
    if ps.shape[0] != os.shape[0] or ps.shape[2:] != os.shape[1:]:
        raise ValueError("predicted and observed response axes do not match")
    if link_mask.shape != os.shape[:2]:
        raise ValueError("link_mask must have shape (B,N)")
    links = os.shape[1]
    if links < 2:
        zero = ps.new_zeros(ps.shape[:2])
        return zero, {
            "signed": zero,
            "scale": zero,
            "transition": zero,
            "common_motion": zero,
        }

    pair = torch.triu_indices(links, links, offset=1, device=ps.device)
    left, right = pair[0], pair[1]
    pred_signed = ps[:, :, left] - ps[:, :, right]
    obs_signed = os[:, left] - os[:, right]
    # Log ratios preserve relative projected scale while quotienting the one
    # event-wide unknown velocity/frequency unit.
    pred_scale = torch.log(pm[:, :, left].clamp_min(1e-4)) - torch.log(
        pm[:, :, right].clamp_min(1e-4)
    )
    obs_scale = torch.log(om[:, left].clamp_min(1e-4)) - torch.log(
        om[:, right].clamp_min(1e-4)
    )
    pair_confidence = torch.sqrt(
        (oc[:, left] * oc[:, right]).clamp_min(0.0)
    )
    pair_active = (
        link_mask[:, left].float() * link_mask[:, right].float()
    ).unsqueeze(-1)
    authority = pair_confidence * pair_active

    def weighted_mean(error: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # error is (B,H,P,T), weight is (B,P,T)
        numerator = (error * weight.unsqueeze(1)).sum(dim=(-1, -2))
        denominator = weight.sum(dim=(-1, -2)).clamp_min(1e-6).unsqueeze(1)
        return numerator / denominator

    signed_error = weighted_mean(
        (pred_signed - obs_signed.unsqueeze(1)).square(), authority
    )
    scale_error = weighted_mean(
        (pred_scale - obs_scale.unsqueeze(1)).square(), authority
    )

    pred_transition = torch.diff(pred_signed, dim=-1)
    obs_transition = torch.diff(obs_signed, dim=-1)
    transition_authority = torch.minimum(authority[..., 1:], authority[..., :-1])
    transition_error = weighted_mean(
        (pred_transition - obs_transition.unsqueeze(1)).square(),
        transition_authority,
    )

    # Pairwise differences intentionally quotient a common response, but that
    # also makes the all-zero motion a mathematical null solution.  One scalar
    # witness per time is the minimal missing coordinate: if any synchronized
    # view contains projected motion, at least one link's second moment must be
    # non-zero.  A max is appropriate here because redundant weak links must
    # not dilute a complementary strong view.  Both predicted and observed
    # scales already share one event-wide positive gauge.
    active = link_mask.float()
    predicted_masked_scale = pm.masked_fill(
        active[:, None, :, None] <= 0.0, -1e6
    )
    observed_masked_scale = om.masked_fill(active[:, :, None] <= 0.0, -1e6)
    predicted_common = predicted_masked_scale.max(dim=2).values
    observed_common = observed_masked_scale.max(dim=1).values
    common_authority = oc.max(dim=1).values
    common_motion_error = (
        (predicted_common - observed_common.unsqueeze(1)).square()
        * common_authority.unsqueeze(1)
    ).sum(dim=-1) / common_authority.sum(dim=-1).clamp_min(1e-6).unsqueeze(1)
    total = (
        float(signed_weight) * signed_error
        + float(scale_weight) * scale_error
        + float(transition_weight) * transition_error
        + float(common_motion_weight) * common_motion_error
    )
    normalizer = (
        float(signed_weight)
        + float(scale_weight)
        + float(transition_weight)
        + float(common_motion_weight)
    )
    if normalizer <= 0.0:
        raise ValueError("At least one geometry-response component is required.")
    components = {
        "signed": signed_error,
        "scale": scale_error,
        "transition": transition_error,
        "common_motion": common_motion_error,
    }
    return total / normalizer, components


def counterfactual_geometry_certificate(
    correct_energy: torch.Tensor,
    counterfactual_energy: torch.Tensor,
    geometry_separation: torch.Tensor,
    *,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One-sided causal certificate for a known receiver assignment.

    ``correct_energy`` and ``counterfactual_energy`` have shape ``(B,)`` and
    are computed from exactly the same signal, equivalent motion measure and
    hidden-user hypotheses.  Only the receiver assignment differs.  The
    counterfactual branch is stopped: training may improve the true geometric
    explanation, but it cannot win by deliberately corrupting the wrong one.

    The energy difference is divided by a detached common scale, so the loss
    cannot be reduced by changing arbitrary response units.  Geometrically
    indistinguishable counterfactuals abstain continuously instead of imposing
    an impossible margin.  At equal energies the certificate remains non-zero
    (log 2), hence the all-zero response is not an optimum.
    """

    if correct_energy.ndim != 1 or counterfactual_energy.shape != correct_energy.shape:
        raise ValueError("certificate energies must both have shape (B,)")
    if geometry_separation.shape != correct_energy.shape:
        raise ValueError("geometry_separation must have shape (B,)")
    temperature = max(float(temperature), 1e-6)
    common_scale = (
        0.5
        * (
            correct_energy.detach().abs()
            + counterfactual_energy.detach().abs()
        )
    ).clamp_min(1e-4)
    normalized_order = (
        correct_energy - counterfactual_energy.detach()
    ) / common_scale
    authority = geometry_separation.detach().clamp(0.0, 1.0)
    per_event = torch.nn.functional.softplus(normalized_order / temperature)
    normalizer = authority.sum().clamp_min(1.0)
    loss = (per_event * authority).sum() / normalizer
    diagnostics = {
        "correct": correct_energy.detach().mean(),
        "counterfactual": counterfactual_energy.detach().mean(),
        "win_rate": (correct_energy.detach() < counterfactual_energy.detach())
        .float()
        .mean(),
        "authority": authority.mean(),
    }
    return loss, diagnostics
