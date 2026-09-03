"""Gauge-aware audits for projection-slice WiFi motion physics.

The semantic motion atoms learned by an unconstrained classifier do not have
an a-priori world-coordinate gauge.  Before declaring such atoms physically
wrong, the fair test is therefore whether *one shared* similarity transform
of the complete event makes all synchronized links compatible with their
known bistatic views.  A separate transform per link is deliberately
forbidden: it would erase the multi-view physical constraint.

This module is diagnostic only.  It contains no learned parameters and is not
used to improve class accuracy.
"""

from __future__ import annotations

import math

import torch


def apply_global_planar_gauge(
    q_vectors: torch.Tensor,
    angle: torch.Tensor,
    log_scale: torch.Tensor,
    *,
    reflection: float = 1.0,
) -> torch.Tensor:
    """Map world bistatic rows into one dataset-shared latent velocity gauge.

    The two learned scalars are a coordinate calibration, not an event feature:
    they are shared by every sample, layout, link and time step.  Event-specific
    user position/orientation remains entirely in ``q_vectors``.
    """
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must end in two planar coordinates")
    if reflection not in {-1.0, 1.0}:
        raise ValueError("reflection must be +1 or -1")
    cosine, sine = angle.cos(), angle.sin()
    sign = torch.as_tensor(
        reflection, device=q_vectors.device, dtype=q_vectors.dtype
    )
    transform = torch.stack(
        (
            torch.stack((cosine, -sign * sine)),
            torch.stack((sine, sign * cosine)),
        )
    )
    transform = log_scale.exp() * transform
    return torch.einsum("dc,...c->...d", transform, q_vectors)


def planar_similarity_orbit(
    q_vectors: torch.Tensor,
    *,
    rotation_points: int = 12,
    log_scales: tuple[float, ...] = (-0.45, 0.0, 0.45),
    include_reflection: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand bistatic rows over one event-shared planar similarity gauge.

    Parameters
    ----------
    q_vectors:
        Tensor ``(B,H,N,2)``.  ``H`` is any pre-existing hidden-operator
        hypothesis dimension.

    Returns
    -------
    expanded_q:
        Tensor ``(B,H*G,N,2)`` where every gauge candidate is shared by all
        links of an event.
    gauge_parameters:
        Tensor ``(G,3)`` containing ``(angle, scale, reflection_sign)``.

    Notes
    -----
    If canonical atoms are transformed by ``v_world = s R v_canonical``, then
    ``q^T v_world = (s R^T q)^T v_canonical``.  We consequently transform the
    projection rows rather than copying the motion atoms.
    """
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if rotation_points < 4:
        raise ValueError("rotation_points must be at least four")
    if not log_scales:
        raise ValueError("log_scales must be non-empty")

    device, dtype = q_vectors.device, q_vectors.dtype
    angles = (
        2.0
        * math.pi
        * torch.arange(rotation_points, device=device, dtype=dtype)
        / float(rotation_points)
    )
    scales = torch.exp(torch.tensor(log_scales, device=device, dtype=dtype))
    reflections = torch.tensor(
        (1.0, -1.0) if include_reflection else (1.0,),
        device=device,
        dtype=dtype,
    )
    angle, scale, reflection = torch.meshgrid(
        angles, scales, reflections, indexing="ij"
    )
    angle = angle.reshape(-1)
    scale = scale.reshape(-1)
    reflection = reflection.reshape(-1)

    cosine, sine = angle.cos(), angle.sin()
    # S=diag(1, reflection) fixes one global O(2) gauge; R then supplies SO(2).
    transform = torch.stack(
        (
            torch.stack((cosine, -reflection * sine), dim=-1),
            torch.stack((sine, reflection * cosine), dim=-1),
        ),
        dim=-2,
    )
    transform = scale[:, None, None] * transform
    # q' = A^T q.  The G axis is common to every synchronized link.
    expanded = torch.einsum("gdc,bhnc->bhgnd", transform, q_vectors)
    b, h, g, n, c = expanded.shape
    parameters = torch.stack((angle, scale, reflection), dim=-1)
    return expanded.reshape(b, h * g, n, c), parameters


def reduce_shared_gauge_error(
    per_link_error: torch.Tensor,
    *,
    original_hypotheses: int,
    gauges: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimize a physical residual only after links/time are combined.

    ``per_link_error`` has shape ``(B,H*G,N)``.  Taking a minimum before the
    link reduction would let every receiver choose its own coordinate frame
    and would make the audit physically vacuous.
    """
    if per_link_error.ndim != 3:
        raise ValueError("per_link_error must have shape (B,H*G,N)")
    if per_link_error.shape[1] != original_hypotheses * gauges:
        raise ValueError("H*G does not match the error hypothesis dimension")
    joint = per_link_error.mean(dim=-1).reshape(
        per_link_error.shape[0], original_hypotheses, gauges
    )
    flat = joint.reshape(joint.shape[0], -1)
    best_error, best_index = flat.min(dim=-1)
    best_hypothesis = torch.div(best_index, gauges, rounding_mode="floor")
    best_gauge = torch.remainder(best_index, gauges)
    return best_error, best_hypothesis, best_gauge


def shared_gauge_error_per_hypothesis(
    per_link_error: torch.Tensor,
    *,
    original_hypotheses: int,
    gauges: int,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Return one event-shared gauge-marginal error for every operator.

    A zero temperature is the profile likelihood (minimum over the nuisance
    gauge).  A positive temperature is the normalized log-Haar soft minimum.
    Neither operation allows different links to select different gauges.
    """
    if per_link_error.ndim != 3:
        raise ValueError("per_link_error must have shape (B,H*G,N)")
    if per_link_error.shape[1] != original_hypotheses * gauges:
        raise ValueError("H*G does not match the error hypothesis dimension")
    joint = per_link_error.mean(dim=-1).reshape(
        per_link_error.shape[0], original_hypotheses, gauges
    )
    if temperature <= 0.0:
        return joint.amin(dim=-1)
    tau = float(temperature)
    return -tau * (
        torch.logsumexp(-joint / tau, dim=-1) - math.log(float(gauges))
    )
