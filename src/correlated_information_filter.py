"""Correlated information filtering for synchronized projection views.

The filter solves only the observable first-moment inverse problem.  It does
not attempt to reconstruct a complete motion distribution from finitely many
low-resolution Doppler projections.  For a semantic prior ``m^-`` and signed
link measurements ``s`` it computes

    m^+ = m^- + (lambda I + Q^T Sigma^-1 Q)^-1
                    Q^T Sigma^-1 (s - Q m^-).

``Sigma`` is fixed by projection geometry and label-free measurement
reliability.  Squared axial correlations make parallel and anti-parallel
links share one evidence budget, while complementary views add information in
different physical directions.  No parameter in this operation is learned.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CorrelatedInformationPosterior:
    mean: torch.Tensor
    correction: torch.Tensor
    information: torch.Tensor
    eigenvalues: torch.Tensor
    covariance: torch.Tensor


def correlated_linear_posterior(
    prior: torch.Tensor,
    observation: torch.Tensor,
    measurement_rows: torch.Tensor,
    unit_q: torch.Tensor,
    reliability: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    correlation_nugget: float = 0.25,
    prior_precision: float = 1.0,
) -> CorrelatedInformationPosterior:
    """General correlated information update for projection-linear moments.

    ``measurement_rows`` has shape ``(B,H,N,D)`` and defines a linear
    observation of a D-dimensional moment coordinate.  ``unit_q`` is kept
    separately because redundancy is a property of physical view axes, not
    of an arbitrary polynomial embedding of those axes.  This supports both
    first moments (D=2, row q) and planar symmetric second moments (D=3,
    row ``[qx^2, sqrt(2) qx qy, qy^2]``) with one redundancy model.
    """
    if prior.ndim != 4:
        raise ValueError("prior must have shape (B,H,T,D).")
    if observation.ndim != 4:
        raise ValueError("observation must have shape (B,H,T,N).")
    if measurement_rows.ndim != 4:
        raise ValueError("measurement_rows must have shape (B,H,N,D).")
    if unit_q.ndim != 4 or unit_q.shape[-1] != 2:
        raise ValueError("unit_q must have shape (B,H,N,2).")
    if measurement_rows.shape[:3] != unit_q.shape[:3]:
        raise ValueError("measurement_rows and unit_q must share (B,H,N).")
    if measurement_rows.shape[-1] != prior.shape[-1]:
        raise ValueError("measurement dimension must match prior dimension.")
    if reliability.shape != observation.shape:
        raise ValueError("reliability must match observation.")
    if not 0.0 < float(correlation_nugget) <= 1.0:
        raise ValueError("correlation_nugget must be in (0,1].")
    if float(prior_precision) <= 0.0:
        raise ValueError("prior_precision must be positive.")

    original_dtype = prior.dtype
    mean = prior.float()
    rows = torch.nan_to_num(measurement_rows.detach().float())
    q = torch.nan_to_num(unit_q.detach().float())
    confidence = reliability.detach().float().clamp(0.0, 1.0)
    active = link_mask.detach().float()[:, None, None, :]
    confidence = confidence * active

    gram = torch.einsum("bhnc,bhmc->bhnm", q, q)
    axial = gram.square()
    pair_active = (
        link_mask.float()[:, None, :, None]
        * link_mask.float()[:, None, None, :]
    )
    n = q.shape[-2]
    eye_n = torch.eye(n, device=q.device, dtype=torch.float32).view(
        1, 1, n, n
    )
    rho = 1.0 - float(correlation_nugget)
    base_covariance = (
        rho * axial * pair_active + float(correlation_nugget) * eye_n
    )
    noise_variance = (1.0 - confidence) / confidence.clamp_min(1e-4)
    noise_variance = torch.where(
        active.bool(), noise_variance, torch.full_like(noise_variance, 1e4)
    )
    covariance = (
        base_covariance[:, :, None]
        + torch.diag_embed(noise_variance)
        + 1e-5 * eye_n[:, :, None]
    )

    rows_time = rows[:, :, None].expand(
        -1, -1, prior.shape[2], -1, -1
    )
    rows_time = rows_time * active.unsqueeze(-1)
    predicted = torch.einsum("bhtnd,bhtd->bhtn", rows_time, mean)
    innovation = (observation.float() - predicted) * active
    precision_rows = torch.linalg.solve(covariance.float(), rows_time.float())
    precision_innovation = torch.linalg.solve(
        covariance.float(), innovation.float().unsqueeze(-1)
    )
    information_from_views = torch.einsum(
        "bhtnd,bhtne->bhtde",
        rows_time.float(),
        precision_rows.float(),
    ).float()
    natural_residual = torch.einsum(
        "bhtnd,bhtnq->bhtdq",
        rows_time.float(),
        precision_innovation.float(),
    ).squeeze(-1).float()
    d = prior.shape[-1]
    eye_d = torch.eye(d, device=q.device, dtype=torch.float32).view(
        1, 1, 1, d, d
    )
    information = (
        information_from_views.float() + float(prior_precision) * eye_d
    ).float()
    correction = torch.linalg.solve(
        information.float(), natural_residual.unsqueeze(-1).float()
    ).squeeze(-1)
    posterior = mean + correction
    return CorrelatedInformationPosterior(
        mean=posterior.to(original_dtype),
        correction=correction.to(original_dtype),
        information=information.to(original_dtype),
        eigenvalues=torch.linalg.svdvals(
            torch.nan_to_num(information_from_views.float())
        ).flip(-1).to(original_dtype),
        covariance=covariance.to(original_dtype),
    )


def correlated_barycentric_posterior(
    prior_mean: torch.Tensor,
    observed_projection: torch.Tensor,
    unit_q: torch.Tensor,
    reliability: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    correlation_nugget: float = 0.25,
    prior_precision: float = 1.0,
) -> CorrelatedInformationPosterior:
    """Update a 2-D motion barycenter from correlated 1-D projections.

    Args:
        prior_mean: Semantic prior with shape ``(B,H,T,2)``.
        observed_projection: Signed speed projections ``(B,H,T,N)``.
        unit_q: Detached projection directions ``(B,H,N,2)``.
        reliability: Label-free confidence in ``[0,1]``, ``(B,H,T,N)``.
        link_mask: Active links, ``(B,N)``.

    The returned correction always lies in ``range(Q^T)``.  Consequently a
    rank-deficient link set cannot create motion in an unobserved direction.
    """
    if prior_mean.ndim != 4 or prior_mean.shape[-1] != 2:
        raise ValueError("prior_mean must have shape (B,H,T,2).")
    if observed_projection.ndim != 4:
        raise ValueError("observed_projection must have shape (B,H,T,N).")
    if unit_q.ndim != 4 or unit_q.shape[-1] != 2:
        raise ValueError("unit_q must have shape (B,H,N,2).")
    if reliability.shape != observed_projection.shape:
        raise ValueError("reliability must match observed_projection.")
    if not 0.0 < float(correlation_nugget) <= 1.0:
        raise ValueError("correlation_nugget must be in (0,1].")
    if float(prior_precision) <= 0.0:
        raise ValueError("prior_precision must be positive.")

    original_dtype = prior_mean.dtype
    mean = prior_mean.float()
    observation = observed_projection.float()
    q = torch.nan_to_num(unit_q.detach().float())
    confidence = reliability.detach().float().clamp(0.0, 1.0)
    active = link_mask.detach().float()[:, None, None, :]
    confidence = confidence * active

    # A Schur-product axial kernel is PSD and sign invariant: q and -q are
    # the same observation axis for correlation accounting, although the
    # signed observation equation below still distinguishes their Doppler.
    gram = torch.einsum("bhnc,bhmc->bhnm", q, q)
    axial = gram.square()
    pair_active = (
        link_mask.float()[:, None, :, None]
        * link_mask.float()[:, None, None, :]
    )
    eye_n = torch.eye(
        q.shape[-2], device=q.device, dtype=torch.float32
    ).view(1, 1, q.shape[-2], q.shape[-2])
    rho = 1.0 - float(correlation_nugget)
    base_covariance = (
        rho * axial * pair_active
        + float(correlation_nugget) * eye_n
    )

    # Confidence is converted to an observation-noise variance.  Zero
    # confidence is an absent constraint rather than evidence for zero speed.
    noise_variance = (1.0 - confidence) / confidence.clamp_min(1e-4)
    noise_variance = torch.where(
        active.bool(),
        noise_variance,
        torch.full_like(noise_variance, 1e4),
    )
    covariance = (
        base_covariance[:, :, None]
        + torch.diag_embed(noise_variance)
        + 1e-5 * eye_n[:, :, None]
    )

    q_time = q[:, :, None].expand(
        -1, -1, prior_mean.shape[2], -1, -1
    )
    q_time = q_time * active.unsqueeze(-1)
    predicted = torch.einsum("bhtnc,bhtc->bhtn", q_time, mean)
    innovation = observation - predicted
    innovation = innovation * active

    # Cholesky is inappropriate when confidence is nearly zero and the
    # covariance condition number is large.  The small matrices (N <= 6 in
    # Widar3) are solved directly in fp32 under AMP.
    precision_q = torch.linalg.solve(
        covariance.float(), q_time.float()
    ).float()
    precision_innovation = torch.linalg.solve(
        covariance.float(), innovation.float().unsqueeze(-1)
    ).float()
    information_from_views = torch.einsum(
        "bhtnc,bhtnd->bhtcd", q_time.float(), precision_q
    ).float()
    natural_residual = torch.einsum(
        "bhtnc,bhtnq->bhtcq", q_time.float(), precision_innovation
    ).squeeze(-1).float()
    eye_2 = torch.eye(
        2, device=q.device, dtype=torch.float32
    ).view(1, 1, 1, 2, 2)
    information = (
        information_from_views + float(prior_precision) * eye_2
    )
    correction = torch.linalg.solve(
        information.float(), natural_residual.unsqueeze(-1).float()
    ).squeeze(-1)
    posterior = mean + correction

    return CorrelatedInformationPosterior(
        mean=posterior.to(original_dtype),
        correction=correction.to(original_dtype),
        information=information.to(original_dtype),
        eigenvalues=torch.linalg.svdvals(
            torch.nan_to_num(information_from_views.float())
        ).flip(-1).to(original_dtype),
        covariance=covariance.to(original_dtype),
    )
