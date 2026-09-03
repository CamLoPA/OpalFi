"""Small, label-free tools for observational-quotient audits.

These functions do not claim to recover a latent motion state.  They define a
calibrated predictive distribution for a held-out RF observable and evaluate
it with strictly proper scalar scores.
"""

from __future__ import annotations

import math

import torch


def symmetric_projection_row(q: torch.Tensor) -> torch.Tensor:
    """Return the row mapping vec_sym(Q)=(Qxx,Qxy,Qyy) to q^T Q q."""

    if q.shape[-1] != 2:
        raise ValueError("q must end in two Cartesian coordinates")
    return torch.stack(
        (q[..., 0].square(), 2.0 * q[..., 0] * q[..., 1], q[..., 1].square()),
        dim=-1,
    )


def ridge_query_prediction(
    source_rows: torch.Tensor,
    source_observations: torch.Tensor,
    query_row: torch.Tensor,
    *,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict a query linear observation and its dimensionless leverage.

    ``source_rows`` has shape ``(B,N,D)``, observations ``(B,N,T)``, and the
    query row ``(B,D)``.  The returned mean has shape ``(B,T)``.  Leverage is
    ``1 + q^T (A^T A + ridge I)^-1 q``; after a residual scale is calibrated
    on a separate split it gives a non-cheating predictive variance.
    """

    if source_rows.ndim != 3 or source_observations.ndim != 3:
        raise ValueError("source rows and observations must be rank three")
    if source_rows.shape[:2] != source_observations.shape[:2]:
        raise ValueError("source row and observation axes must agree")
    if query_row.shape != (source_rows.shape[0], source_rows.shape[-1]):
        raise ValueError("query_row must have shape (B,D)")
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")

    dtype = torch.float64
    rows = source_rows.to(dtype)
    observations = source_observations.to(dtype)
    query = query_row.to(dtype)
    dimension = rows.shape[-1]
    eye = torch.eye(dimension, device=rows.device, dtype=dtype).expand(
        rows.shape[0], -1, -1
    )
    gram = torch.einsum("bnd,bne->bde", rows, rows)
    inverse = torch.linalg.inv(gram + float(ridge) * eye)
    natural = torch.einsum("bnd,bnt->bdt", rows, observations)
    state = torch.einsum("bde,bet->bdt", inverse, natural)
    mean = torch.einsum("bd,bdt->bt", query, state)
    leverage = 1.0 + torch.einsum("bd,bde,be->b", query, inverse, query)
    return mean.to(source_observations.dtype), leverage.to(source_observations.dtype)


def calibrate_residual_variance(
    residual: torch.Tensor,
    leverage: torch.Tensor,
    *,
    shrinkage: float = 0.2,
    floor: float = 1e-6,
) -> torch.Tensor:
    """Calibrate per-time residual variance with shrinkage to a global scale."""

    if residual.ndim != 2 or leverage.shape != (residual.shape[0],):
        raise ValueError("residual must be (B,T) and leverage (B,)")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must lie in [0,1]")
    normalized = residual.double().square() / leverage.double().clamp_min(floor)[:, None]
    local = normalized.mean(dim=0)
    global_scale = normalized.mean()
    return ((1.0 - shrinkage) * local + shrinkage * global_scale).clamp_min(floor)


def gaussian_crps(
    observation: torch.Tensor,
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
) -> torch.Tensor:
    """Closed-form CRPS for a univariate Gaussian; lower is better."""

    observation, mean = torch.broadcast_tensors(observation, mean)
    sigma = torch.broadcast_to(
        standard_deviation.to(mean).clamp_min(1e-8), mean.shape
    )
    z = (observation - mean) / sigma
    normal_pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return sigma * (
        z * (2.0 * normal_cdf - 1.0)
        + 2.0 * normal_pdf
        - 1.0 / math.sqrt(math.pi)
    )


def gaussian_nll(
    observation: torch.Tensor,
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
) -> torch.Tensor:
    """Gaussian negative log likelihood, including its normalizing term."""

    observation, mean = torch.broadcast_tensors(observation, mean)
    sigma = torch.broadcast_to(
        standard_deviation.to(mean).clamp_min(1e-8), mean.shape
    )
    return (
        0.5 * ((observation - mean) / sigma).square()
        + sigma.log()
        + 0.5 * math.log(2.0 * math.pi)
    )


def canonical_nullspace_direction(rows: torch.Tensor) -> torch.Tensor:
    """Return the canonically signed 1-D null direction of a 2x3 design.

    SVD vectors have an arbitrary global sign.  The largest-magnitude entry is
    forced positive so completion coordinates are comparable across samples.
    """

    if rows.ndim != 3 or rows.shape[-2:] != (2, 3):
        raise ValueError("rows must have shape (B,2,3)")
    _, _, vh = torch.linalg.svd(rows.double(), full_matrices=True)
    direction = vh[:, -1]
    pivot = direction.abs().argmax(dim=-1, keepdim=True)
    pivot_value = direction.gather(-1, pivot)
    sign = torch.where(pivot_value < 0.0, -1.0, 1.0)
    return (direction * sign).to(rows.dtype)


def fiber_completion_coordinates(
    source_rows: torch.Tensor,
    source_observations: torch.Tensor,
    query_row: torch.Tensor,
    query_observation: torch.Tensor,
    *,
    exposure_floor: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """Decompose a two-view second-moment inverse into x0+n*xi.

    The oracle coordinate ``xi`` uses the held-out observation and is only a
    diagnostic label.  It must never enter a deployable predictor.
    """

    if source_rows.shape[-2:] != (2, 3):
        raise ValueError("source_rows must have shape (B,2,3)")
    if source_observations.shape[:2] != source_rows.shape[:2]:
        raise ValueError("source observation link axes must match")
    if query_row.shape != (source_rows.shape[0], 3):
        raise ValueError("query_row must have shape (B,3)")
    if query_observation.shape != (
        source_rows.shape[0],
        source_observations.shape[-1],
    ):
        raise ValueError("query observation must have shape (B,T)")

    rows = source_rows.double()
    observations = source_observations.double()
    query = query_row.double()
    x0 = torch.einsum(
        "bdn,bnt->bdt", torch.linalg.pinv(rows), observations
    )
    null = canonical_nullspace_direction(rows).double()
    coupling = torch.einsum("bd,bd->b", query, null)
    base_query = torch.einsum("bd,bdt->bt", query, x0)
    valid = coupling.abs() > float(exposure_floor) * query.norm(dim=-1).clamp_min(1e-12)
    safe_coupling = torch.where(valid, coupling, torch.ones_like(coupling))
    xi = (query_observation.double() - base_query) / safe_coupling[:, None]
    xi = torch.where(valid[:, None], xi, torch.full_like(xi, torch.nan))
    exposure = coupling.abs() / query.norm(dim=-1).clamp_min(1e-12)
    completed = x0 + null[:, :, None] * xi[:, None]
    return {
        "x0": x0.to(source_observations.dtype),
        "null": null.to(source_rows.dtype),
        "coupling": coupling.to(query_row.dtype),
        "exposure": exposure.to(query_row.dtype),
        "xi": xi.to(source_observations.dtype),
        "completed_state": completed.to(source_observations.dtype),
        "valid": valid,
    }


def symmetric_state_eigenvalues(state: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of vech states ordered as (Qxx,Qxy,Qyy)."""

    if state.shape[-2] != 3:
        raise ValueError("state must have coordinate axis of length three")
    matrix = torch.stack(
        (
            torch.stack((state[..., 0, :], state[..., 1, :]), dim=-1),
            torch.stack((state[..., 1, :], state[..., 2, :]), dim=-1),
        ),
        dim=-2,
    )
    return torch.linalg.eigvalsh(matrix.double())
