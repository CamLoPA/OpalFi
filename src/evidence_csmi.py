"""Evidence-form CSMI posterior accumulation.

This module contains only the linear-Gaussian inference object used by the
E-CSMI prototype.  A link-specific network may learn a projected motion
report and its precision, but geometry enters through the analytic operator
``A`` and synchronized links are combined only by addition of Gaussian
natural parameters.

Class labels must not select a hidden operator.  Consequently the operator
posterior returned here is formed exclusively from the (optionally detached)
physical marginal likelihood under a uniform operator prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class EvidenceCSMIPosterior:
    """Conditional and operator-marginal motion posterior."""

    conditional_mean: Tensor
    conditional_covariance: Tensor
    information_matrix: Tensor
    natural_vector: Tensor
    operator_log_evidence_per_step: Tensor
    operator_log_evidence: Tensor
    operator_weights: Tensor
    mean: Tensor
    covariance: Tensor
    effective_precision: Optional[Tensor] = None
    view_leverage: Optional[Tensor] = None
    compatibility: Optional[Tensor] = None


def _expand_link_mask(link_mask: Tensor, reports: Tensor) -> Tensor:
    """Return a [B,T,N,1] mask without inventing missing observations."""

    if link_mask.ndim == 2:
        link_mask = link_mask[:, None, :]
    if link_mask.ndim != 3:
        raise ValueError("link_mask must have shape [B,N] or [B,T,N].")
    if link_mask.shape[:3] != reports.shape[:3]:
        if link_mask.shape[1] == 1 and reports.shape[1] != 1:
            link_mask = link_mask.expand(-1, reports.shape[1], -1)
        else:
            raise ValueError("link_mask is incompatible with reports.")
    return link_mask.to(dtype=reports.dtype).unsqueeze(-1)


def evidence_csmi_posterior(
    reports: Tensor,
    report_precision: Tensor,
    geometry: Tensor,
    link_mask: Tensor,
    prior_mean: Tensor,
    prior_precision: Tensor,
    *,
    detach_operator_evidence: bool = True,
    jitter: float = 1e-6,
) -> EvidenceCSMIPosterior:
    """Accumulate independent link evidence in Gaussian information form.

    Args:
        reports: Learned projected-motion reports ``[B,T,N,R]``.
        report_precision: Non-negative diagonal measurement precision with
            the same shape as ``reports``.
        geometry: Analytic projection matrices ``[B,H,T,N,R,D]`` for H
            hidden operators and D-dimensional motion.
        link_mask: Available links, ``[B,N]`` or ``[B,T,N]``.
        prior_mean: Operator-conditional prior mean ``[B,H,T,D]``.
        prior_precision: Positive-definite prior information matrix
            ``[B,H,T,D,D]``.

    Returns:
        Exact operator-conditional Gaussian posteriors, a physical-only
        operator posterior, and the moment-matched posterior mean/covariance.
    """

    if reports.ndim != 4:
        raise ValueError("reports must have shape [B,T,N,R].")
    if report_precision.shape != reports.shape:
        raise ValueError("report_precision must match reports.")
    if geometry.ndim != 6:
        raise ValueError("geometry must have shape [B,H,T,N,R,D].")
    batch, steps, links, report_dim = reports.shape
    if geometry.shape[0] != batch or geometry.shape[2:5] != (
        steps,
        links,
        report_dim,
    ):
        raise ValueError("geometry is incompatible with reports.")
    hypotheses = geometry.shape[1]
    state_dim = geometry.shape[-1]
    expected_mean = (batch, hypotheses, steps, state_dim)
    expected_precision = (*expected_mean, state_dim)
    if prior_mean.shape != expected_mean:
        raise ValueError(f"prior_mean must have shape {expected_mean}.")
    if prior_precision.shape != expected_precision:
        raise ValueError(
            f"prior_precision must have shape {expected_precision}."
        )
    if torch.any(report_precision < 0):
        raise ValueError("report_precision must be non-negative.")

    mask = _expand_link_mask(link_mask, reports)
    precision = report_precision * mask
    geometry = geometry.to(dtype=reports.dtype)
    prior_precision = 0.5 * (
        prior_precision + prior_precision.transpose(-1, -2)
    )

    # Lambda = Lambda_0 + sum_i A_i^T R_i A_i.
    link_information = torch.einsum(
        "bhtnrd,btnr,bhtnre->bhtde",
        geometry,
        precision,
        geometry,
    )
    information = prior_precision + link_information

    prior_natural = torch.einsum(
        "bhtde,bhte->bhtd", prior_precision, prior_mean
    )
    observed_natural = torch.einsum(
        "bhtnrd,btnr,btnr->bhtd",
        geometry,
        precision,
        reports,
    )
    natural = prior_natural + observed_natural

    eye = torch.eye(state_dim, device=reports.device, dtype=reports.dtype)
    stable_information = information + float(jitter) * eye
    stable_prior = prior_precision + float(jitter) * eye
    chol = torch.linalg.cholesky(stable_information)
    prior_chol = torch.linalg.cholesky(stable_prior)
    mean = torch.cholesky_solve(natural.unsqueeze(-1), chol).squeeze(-1)
    covariance = torch.cholesky_inverse(chol)

    posterior_quadratic = torch.sum(natural * mean, dim=-1)
    prior_quadratic = torch.sum(prior_natural * prior_mean, dim=-1)
    posterior_logdet = 2.0 * torch.log(
        torch.diagonal(chol, dim1=-2, dim2=-1)
    ).sum(dim=-1)
    prior_logdet = 2.0 * torch.log(
        torch.diagonal(prior_chol, dim1=-2, dim2=-1)
    ).sum(dim=-1)

    # Terms involving only y and R are shared by every hidden operator and
    # cancel under the uniform-prior softmax, so they are deliberately
    # omitted.  Summing over time implements independent physical evidence.
    log_evidence_per_step = 0.5 * (
        posterior_quadratic
        - prior_quadratic
        + prior_logdet
        - posterior_logdet
    )
    log_evidence = log_evidence_per_step.sum(dim=-1)
    weight_logits = log_evidence.detach() if detach_operator_evidence else log_evidence
    operator_weights = torch.softmax(weight_logits, dim=1)

    weights = operator_weights[:, :, None, None]
    marginal_mean = torch.sum(weights * mean, dim=1)
    centered = mean - marginal_mean[:, None]
    marginal_covariance = torch.sum(
        operator_weights[:, :, None, None, None]
        * (
            covariance
            + centered.unsqueeze(-1) * centered.unsqueeze(-2)
        ),
        dim=1,
    )
    return EvidenceCSMIPosterior(
        conditional_mean=mean,
        conditional_covariance=covariance,
        information_matrix=information,
        natural_vector=natural,
        operator_log_evidence_per_step=log_evidence_per_step,
        operator_log_evidence=log_evidence,
        operator_weights=operator_weights,
        mean=marginal_mean,
        covariance=marginal_covariance,
    )


def view_quotient_robust_posterior(
    reports: Tensor,
    report_precision: Tensor,
    geometry: Tensor,
    link_mask: Tensor,
    prior_mean: Tensor,
    prior_precision: Tensor,
    *,
    view_ridge: float = 0.1,
    student_nu: float = 3.0,
    physical_authority: float = 1.0,
    detach_robust_weights: bool = True,
    jitter: float = 1e-6,
) -> EvidenceCSMIPosterior:
    """One robust quotient-space correction of a learned task reference.

    Only the row Gram matrix of ``geometry`` determines how much *new view
    information* each observation contributes.  Ridge leverage therefore
    divides a finite directional budget among duplicate/near-duplicate
    views, while complementary rows retain separate observable modes.  A
    bounded Student influence evaluated at ``prior_mean`` suppresses a
    physical update when the learned report is incompatible with the coarse
    projection model.

    This is deliberately a single analytic update rather than an iterative
    reconstruction network.  Hidden-operator evidence is averaged over time
    (one gesture event, not 28 independent experiments), which prevents
    correlated frames from producing pseudo-replicated confidence.
    """

    if reports.ndim != 4:
        raise ValueError("reports must have shape [B,T,N,R].")
    if report_precision.shape != reports.shape:
        raise ValueError("report_precision must match reports.")
    if geometry.ndim != 6:
        raise ValueError("geometry must have shape [B,H,T,N,R,D].")
    batch, steps, links, report_dim = reports.shape
    if geometry.shape[0] != batch or geometry.shape[2:5] != (
        steps,
        links,
        report_dim,
    ):
        raise ValueError("geometry is incompatible with reports.")
    hypotheses = geometry.shape[1]
    state_dim = geometry.shape[-1]
    expected_mean = (batch, hypotheses, steps, state_dim)
    expected_precision = (*expected_mean, state_dim)
    if prior_mean.shape != expected_mean:
        raise ValueError(f"prior_mean must have shape {expected_mean}.")
    if prior_precision.shape != expected_precision:
        raise ValueError(
            f"prior_precision must have shape {expected_precision}."
        )
    if torch.any(report_precision < 0):
        raise ValueError("report_precision must be non-negative.")
    if view_ridge < 0.0:
        raise ValueError("view_ridge must be non-negative.")
    if student_nu <= 0.0:
        raise ValueError("student_nu must be positive.")
    if not 0.0 <= physical_authority <= 1.0:
        raise ValueError("physical_authority must lie in [0, 1].")

    geometry = geometry.to(dtype=reports.dtype)
    prior_precision = 0.5 * (
        prior_precision + prior_precision.transpose(-1, -2)
    )
    mask = _expand_link_mask(link_mask, reports)
    active = mask.expand(-1, -1, -1, report_dim)
    base_precision = report_precision * active

    # The row-Gram object is invariant to a common orthogonal change of the
    # latent motion coordinates.  Its ridge leverage is also equivariant to
    # a simultaneous link permutation.  Flattening N x R is valid for both
    # the degree-one scalar chart and future multi-report charts.
    rows = geometry.reshape(
        batch, hypotheses, steps, links * report_dim, state_dim
    )
    row_active = active.reshape(batch, steps, links * report_dim)
    gram = torch.matmul(rows, rows.transpose(-1, -2))
    pair_active = (
        row_active[:, None, :, :, None]
        * row_active[:, None, :, None, :]
    )
    gram = gram * pair_active
    row_count = links * report_dim
    eye_rows = torch.eye(
        row_count, device=reports.device, dtype=reports.dtype
    ).view(1, 1, 1, row_count, row_count)
    regularized_gram = gram + max(float(view_ridge), 1e-6) * eye_rows
    leverage = torch.diagonal(
        torch.linalg.solve(regularized_gram, gram),
        dim1=-2,
        dim2=-1,
    ).clamp(0.0, 1.0)
    leverage = leverage * row_active[:, None]
    leverage = leverage.reshape(
        batch, hypotheses, steps, links, report_dim
    )

    prediction = torch.einsum(
        "bhtnrd,bhtd->bhtnr", geometry, prior_mean
    )
    residual = reports[:, None] - prediction
    standardized_square = base_precision[:, None] * residual.square()
    robust_weight = (
        (float(student_nu) + 1.0)
        / (float(student_nu) + standardized_square)
    ).clamp(0.0, 1.0)
    active_h = active[:, None]
    mismatch = (standardized_square * active_h).sum(
        dim=(-2, -1), keepdim=True
    ) / active_h.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    compatibility = (
        float(student_nu) / (float(student_nu) + mismatch)
    ).clamp(0.0, 1.0)
    if detach_robust_weights:
        robust_weight = robust_weight.detach()
        compatibility = compatibility.detach()
        leverage = leverage.detach()

    effective_precision = (
        float(physical_authority)
        * base_precision[:, None]
        * leverage
        * robust_weight
        * compatibility
    )

    link_information = torch.einsum(
        "bhtnrd,bhtnr,bhtnre->bhtde",
        geometry,
        effective_precision,
        geometry,
    )
    information = prior_precision + link_information
    prior_natural = torch.einsum(
        "bhtde,bhte->bhtd", prior_precision, prior_mean
    )
    observed_natural = torch.einsum(
        "bhtnrd,bhtnr,btnr->bhtd",
        geometry,
        effective_precision,
        reports,
    )
    natural = prior_natural + observed_natural

    eye_state = torch.eye(
        state_dim, device=reports.device, dtype=reports.dtype
    )
    stable_information = information + float(jitter) * eye_state
    stable_prior = prior_precision + float(jitter) * eye_state
    chol = torch.linalg.cholesky(stable_information)
    prior_chol = torch.linalg.cholesky(stable_prior)
    conditional_mean = torch.cholesky_solve(
        natural.unsqueeze(-1), chol
    ).squeeze(-1)
    conditional_covariance = torch.cholesky_inverse(chol)
    prior_covariance = torch.cholesky_inverse(prior_chol)

    # Enforce the exact K3/reference boundary, including at finite numerical
    # jitter, whenever no physical row has authority.
    has_evidence = effective_precision.sum(dim=(-2, -1)) > 0.0
    conditional_mean = torch.where(
        has_evidence.unsqueeze(-1), conditional_mean, prior_mean
    )
    conditional_covariance = torch.where(
        has_evidence.unsqueeze(-1).unsqueeze(-1),
        conditional_covariance,
        prior_covariance,
    )

    posterior_quadratic = torch.sum(
        natural * conditional_mean, dim=-1
    )
    prior_quadratic = torch.sum(prior_natural * prior_mean, dim=-1)
    posterior_logdet = 2.0 * torch.log(
        torch.diagonal(chol, dim1=-2, dim2=-1)
    ).sum(dim=-1)
    prior_logdet = 2.0 * torch.log(
        torch.diagonal(prior_chol, dim1=-2, dim2=-1)
    ).sum(dim=-1)
    observed_quadratic = torch.sum(
        effective_precision * reports[:, None].square(), dim=(-2, -1)
    )
    log_evidence_per_step = 0.5 * (
        posterior_quadratic
        - prior_quadratic
        + prior_logdet
        - posterior_logdet
        - observed_quadratic
    )
    log_evidence_per_step = torch.where(
        has_evidence, log_evidence_per_step, torch.zeros_like(log_evidence_per_step)
    )

    valid_time = (active.sum(dim=(-2, -1)) > 0.0).to(reports.dtype)
    log_evidence = (
        log_evidence_per_step * valid_time[:, None]
    ).sum(dim=-1) / valid_time.sum(dim=-1, keepdim=True).clamp_min(1.0)
    operator_weights = torch.softmax(log_evidence.detach(), dim=1)

    weights = operator_weights[:, :, None, None]
    marginal_mean = torch.sum(weights * conditional_mean, dim=1)
    centered = conditional_mean - marginal_mean[:, None]
    marginal_covariance = torch.sum(
        operator_weights[:, :, None, None, None]
        * (
            conditional_covariance
            + centered.unsqueeze(-1) * centered.unsqueeze(-2)
        ),
        dim=1,
    )
    return EvidenceCSMIPosterior(
        conditional_mean=conditional_mean,
        conditional_covariance=conditional_covariance,
        information_matrix=information,
        natural_vector=natural,
        operator_log_evidence_per_step=log_evidence_per_step,
        operator_log_evidence=log_evidence,
        operator_weights=operator_weights,
        mean=marginal_mean,
        covariance=marginal_covariance,
        effective_precision=effective_precision,
        view_leverage=leverage,
        compatibility=compatibility,
    )
