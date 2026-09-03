"""Label-free redundant-view calibration for cross-Reynolds reports.

The construction in this module deliberately stops before gesture
classification.  A pair of views is exactly sufficient to interpolate a
2-D symmetric second moment, so its self-reconstruction residual cannot
certify that a learned report is physical.  A third synchronized view adds
the first falsifiable constraints:

    reports from (a, b) -> analytic Q_ab -> reports at held-out c.

Unknown user state is represented by a *shared* finite set of projection
frames.  It is marginalized as a nuisance variable; no class posterior and
no learned receiver gate is accepted by this layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GaugeFixResult:
    """Losses and diagnostics for one redundant-view calibration batch."""

    loss: torch.Tensor
    cross_view_loss: torch.Tensor
    geometry_ranking_loss: torch.Tensor
    psd_loss: torch.Tensor
    variance_loss: torch.Tensor
    correct_error: torch.Tensor
    counterfactual_error: torch.Tensor
    correct_geometry_win_rate: torch.Tensor
    subset_state_disagreement: torch.Tensor


@dataclass(frozen=True)
class VectorFactorGaugeResult:
    """Diagnostics for the minimal rank-sufficient vector report."""

    loss: torch.Tensor
    cross_view_loss: torch.Tensor
    geometry_ranking_loss: torch.Tensor
    variance_loss: torch.Tensor
    correct_error: torch.Tensor
    counterfactual_error: torch.Tensor
    correct_geometry_win_rate: torch.Tensor
    column_space_error: torch.Tensor
    counterfactual_column_space_error: torch.Tensor
    subset_q_disagreement: torch.Tensor


def fixed_position_projection_cubature(
    rx_coords: torch.Tensor,
    *,
    tx_coord: torch.Tensor,
    position_center: torch.Tensor,
    position_half_range: torch.Tensor,
    nodes_per_axis: int = 3,
) -> torch.Tensor:
    """Build a non-learned common-user-position nuisance cubature.

    The report calibrator may not reuse the class-trained operator regressor:
    doing so would merely move gauge co-adaptation into the hidden user state.
    A small Cartesian cubature over the declared sensing region keeps user
    position unknown while making the geometry path analytic and immutable.

    Returns normalized world-frame bistatic normals shaped ``(B,H,N,2)``.
    User/body orientation is intentionally absent: a Reynolds state in world
    coordinates absorbs that global rotation, while downstream task learning
    may marginalize body-frame hypotheses after the report has been frozen.
    """

    if rx_coords.ndim != 3 or rx_coords.shape[-1] != 2:
        raise ValueError("rx_coords must have shape (B,N,2)")
    if nodes_per_axis < 2:
        raise ValueError("nodes_per_axis must be at least 2")
    axis = torch.linspace(
        -0.65,
        0.65,
        nodes_per_axis,
        device=rx_coords.device,
        dtype=rx_coords.dtype,
    )
    grid = torch.cartesian_prod(axis, axis)
    positions = position_center.to(rx_coords)[None] + (
        position_half_range.to(rx_coords)[None] * grid
    )
    positions = positions[None].expand(rx_coords.shape[0], -1, -1)
    human = positions[:, :, None]
    tx_direction = F.normalize(
        human - tx_coord.to(rx_coords).view(1, 1, 1, 2), dim=-1, eps=1e-6
    )
    rx_direction = F.normalize(
        human - rx_coords[:, None], dim=-1, eps=1e-6
    )
    return F.normalize(-(tx_direction + rx_direction), dim=-1, eps=1e-6)


def symmetric_design(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return the orthonormal Sym(2) row for ``sym(left right^T)``.

    The state coordinate is ``(Q_xx, sqrt(2) Q_xy, Q_yy)``.  Consequently
    the Euclidean inner product of this row and the state equals
    ``left^T Q right`` exactly.
    """

    if left.shape != right.shape or left.shape[-1] != 2:
        raise ValueError("left/right must have the same (...,2) shape")
    return torch.stack(
        (
            left[..., 0] * right[..., 0],
            (
                left[..., 0] * right[..., 1]
                + left[..., 1] * right[..., 0]
            )
            / math.sqrt(2.0),
            left[..., 1] * right[..., 1],
        ),
        dim=-1,
    )


def _state_to_matrix(state: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            torch.stack(
                (state[..., 0], state[..., 1] / math.sqrt(2.0)), dim=-1
            ),
            torch.stack(
                (state[..., 1] / math.sqrt(2.0), state[..., 2]), dim=-1
            ),
        ),
        dim=-2,
    )


def solve_two_view_state(
    reports: torch.Tensor,
    q_vectors: torch.Tensor,
    left: int,
    right: int,
    *,
    ridge: float = 1e-5,
) -> torch.Tensor:
    """Solve a symmetric state from one synchronized view pair.

    Args:
        reports: Geometry-blind scalar reports shaped ``(B,N,E)``.
        q_vectors: Shared-user-state projection candidates ``(B,H,N,2)``.
        left/right: Source view indices.
        ridge: Relative Tikhonov floor used only for numerical stability.

    Returns:
        Symmetric-state coordinates shaped ``(B,H,E,3)``.
    """

    if reports.ndim != 3:
        raise ValueError("reports must have shape (B,N,E)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if reports.shape[0] != q_vectors.shape[0] or reports.shape[1] != q_vectors.shape[2]:
        raise ValueError("report and projection batch/link axes must match")
    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    ql = q[:, :, left]
    qr = q[:, :, right]
    design = torch.stack(
        (
            symmetric_design(ql, ql),
            symmetric_design(ql, qr),
            symmetric_design(qr, qr),
        ),
        dim=-2,
    )
    observed = torch.stack(
        (
            reports[:, left].square(),
            reports[:, left] * reports[:, right],
            reports[:, right].square(),
        ),
        dim=1,
    ).float()
    gram = torch.einsum("bhpc,bhpd->bhcd", design, design)
    natural = torch.einsum("bhpc,bpe->bhce", design, observed)
    scale = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 3.0
    eye = torch.eye(3, device=gram.device, dtype=gram.dtype)
    state = torch.linalg.solve(
        gram + (ridge * scale).clamp_min(1e-7)[..., None, None] * eye,
        natural,
    )
    return state.transpose(-1, -2)


def render_pair_reports(
    state: torch.Tensor,
    q_vectors: torch.Tensor,
    left: int,
    right: int,
) -> torch.Tensor:
    """Render ``(r_ll,r_lr,r_rr)`` from a solved symmetric state."""

    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    rows = torch.stack(
        (
            symmetric_design(q[:, :, left], q[:, :, left]),
            symmetric_design(q[:, :, left], q[:, :, right]),
            symmetric_design(q[:, :, right], q[:, :, right]),
        ),
        dim=-2,
    )
    return torch.einsum("bhpc,bhec->bhpe", rows, state)


def _robust_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target[:, None].expand_as(prediction)
    return F.smooth_l1_loss(prediction, target, reduction="none").mean(
        dim=(-2, -1)
    )


def _nuisance_soft_min(errors: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalized soft minimum over a fixed common-user-state cubature."""

    if errors.ndim != 2:
        raise ValueError("errors must have shape (B,H)")
    if temperature <= 0.0:
        return errors.min(dim=1).values
    weights = torch.softmax(-errors / temperature, dim=1).detach()
    return torch.sum(weights * errors, dim=1)


def _shared_nuisance_comparison(
    correct_errors: torch.Tensor,
    counterfactual_errors: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate both geometries under one identical nuisance posterior."""

    if correct_errors.shape != counterfactual_errors.shape:
        raise ValueError("nuisance comparison errors must have equal shape")
    if temperature <= 0.0:
        index = correct_errors.argmin(dim=1, keepdim=True)
        return (
            correct_errors.gather(1, index).squeeze(1),
            counterfactual_errors.gather(1, index).squeeze(1),
        )
    # A counterfactual may alter receiver geometry, but it may not silently
    # choose another user position.  Correct geometry defines the posterior.
    weights = torch.softmax(-correct_errors / temperature, dim=1).detach()
    return (
        torch.sum(weights * correct_errors, dim=1),
        torch.sum(weights * counterfactual_errors, dim=1),
    )


def _normalize_vector_report_shape(reports: torch.Tensor) -> torch.Tensor:
    """Remove the unidentifiable per-channel magnitude, not its anisotropy."""

    scale = reports.float().square().mean(dim=(1, 3), keepdim=True).sqrt()
    return reports.float() / scale.clamp_min(1e-4)


def solve_vector_factor(
    reports: torch.Tensor,
    q_vectors: torch.Tensor,
    source_indices: tuple[int, ...],
    *,
    ridge: float = 1e-5,
) -> torch.Tensor:
    """Solve ``L`` in ``S=B L`` for a visible link subset.

    ``reports`` has shape ``(B,N,E,2)`` and the returned factors have shape
    ``(B,H,E,2,2)``.  The right-most axis is a harmless global O(2) gauge;
    the physical state ``Q=L L^T`` is gauge invariant.
    """

    if reports.ndim != 4 or reports.shape[-1] != 2:
        raise ValueError("vector reports must have shape (B,N,E,2)")
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if len(source_indices) < 2:
        raise ValueError("at least two source links are required")
    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    design = q[:, :, source_indices]
    observed = reports.float()[:, source_indices]
    gram = torch.einsum("bhnc,bhnd->bhcd", design, design)
    natural = torch.einsum("bhnc,bned->bhecd", design, observed)
    scale = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 2.0
    eye = torch.eye(2, device=gram.device, dtype=gram.dtype)
    inverse = torch.linalg.inv(
        gram + (ridge * scale).clamp_min(1e-7)[..., None, None] * eye
    )
    return torch.einsum("bhcd,bhedk->bheck", inverse, natural)


def render_vector_report(
    factor: torch.Tensor,
    q_vectors: torch.Tensor,
    link_index: int,
) -> torch.Tensor:
    """Project a common factor to one link, returning ``(B,H,E,2)``."""

    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    return torch.einsum("bhc,bheck->bhek", q[:, :, link_index], factor)


def vector_factor_gauge_fix(
    reports: torch.Tensor,
    q_vectors: torch.Tensor,
    *,
    counterfactual_q_vectors: torch.Tensor | None = None,
    margin: float = 0.05,
    nuisance_temperature: float = 0.05,
    geometry_weight: float = 1.0,
    variance_weight: float = 0.01,
    variance_floor: float = 0.20,
) -> VectorFactorGaugeResult:
    """Label-free solve-two/predict-one calibration of 2-D link factors.

    The objective is invariant to a sample-dependent *global* right O(2)
    action, but not to link-dependent gauges.  Consequently the classifier
    must only consume ``Q=L L^T`` and never the factor coordinates directly.
    Unknown user position is marginalized over the fixed ``q_vectors``
    cubature with one common candidate for all held-out folds.
    """

    if reports.ndim != 4 or reports.shape[-1] != 2:
        raise ValueError("reports must have shape (B,N,E,2)")
    if reports.shape[1] < 3:
        raise ValueError("vector gauge calibration requires at least 3 links")
    normalized = _normalize_vector_report_shape(reports)
    n = normalized.shape[1]
    correct_folds = []
    wrong_folds = []
    factors = []
    for held_out in range(n):
        sources = tuple(index for index in range(n) if index != held_out)
        for pair in itertools.combinations(sources, 2):
            factor = solve_vector_factor(normalized, q_vectors, pair)
            factors.append(factor)
            target = normalized[:, held_out, None]
            prediction = render_vector_report(factor, q_vectors, held_out)
            correct_folds.append(
                F.smooth_l1_loss(
                    prediction, target.expand_as(prediction), reduction="none"
                ).mean(dim=(-2, -1))
            )
            if counterfactual_q_vectors is None:
                wrong_q = q_vectors.clone()
                wrong_q[:, :, held_out, 0] *= -1.0
            else:
                if counterfactual_q_vectors.shape != q_vectors.shape:
                    raise ValueError(
                        "counterfactual_q_vectors must match q_vectors"
                    )
                wrong_q = counterfactual_q_vectors
            wrong_prediction = render_vector_report(
                factor, wrong_q, held_out
            )
            wrong_folds.append(
                F.smooth_l1_loss(
                    wrong_prediction,
                    target.expand_as(wrong_prediction),
                    reduction="none",
                ).mean(dim=(-2, -1))
            )

    correct_by_fold = torch.stack(correct_folds, dim=1)
    wrong_by_fold = torch.stack(wrong_folds, dim=1)
    correct, wrong = _shared_nuisance_comparison(
        correct_by_fold.mean(dim=1),
        wrong_by_fold.mean(dim=1),
        nuisance_temperature,
    )
    cross_view = correct.mean()
    ranking = F.relu(margin + correct - wrong).mean()

    # Direct column-space certificate E_col.  It asks whether both learned
    # report coordinates lie in the physical view subspace col(B).
    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    projector = torch.matmul(q, torch.linalg.pinv(q, rtol=1e-4))
    projected = torch.einsum("bhij,bjek->bhiek", projector, normalized)
    denominator = normalized.square().mean(dim=(1, 2, 3)).clamp_min(1e-6)
    column_by_h = (
        projected - normalized[:, None]
    ).square().mean(dim=(2, 3, 4)) / denominator[:, None]

    if counterfactual_q_vectors is None:
        wrong_all = q_vectors.clone()
        # Reflect only one receiver row.  Reflecting every row is a global
        # change of world basis and leaves col(B) exactly unchanged.
        wrong_all[:, :, -1, 0] *= -1.0
    else:
        wrong_all = counterfactual_q_vectors
    wrong_q = F.normalize(wrong_all.float(), dim=-1, eps=1e-6)
    wrong_projector = torch.matmul(
        wrong_q, torch.linalg.pinv(wrong_q, rtol=1e-4)
    )
    wrong_projected = torch.einsum(
        "bhij,bjek->bhiek", wrong_projector, normalized
    )
    wrong_column_by_h = (
        wrong_projected - normalized[:, None]
    ).square().mean(dim=(2, 3, 4)) / denominator[:, None]
    column_error, wrong_column_error = _shared_nuisance_comparison(
        column_by_h,
        wrong_column_by_h,
        nuisance_temperature,
    )

    stacked = torch.stack(factors, dim=1)
    q_states = torch.matmul(stacked, stacked.transpose(-1, -2))
    trace = q_states.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    q_states = q_states / trace[..., None, None].clamp_min(1e-6)
    centre = q_states.mean(dim=1, keepdim=True)
    subset_q_disagreement = (
        (q_states - centre).square().mean().sqrt()
        / q_states.square().mean().sqrt().clamp_min(1e-6)
    )

    report_std = reports.float().std(dim=(0, 1, 2), unbiased=False)
    variance = F.relu(variance_floor - report_std).square().mean()
    loss = cross_view + geometry_weight * ranking + variance_weight * variance
    return VectorFactorGaugeResult(
        loss=loss,
        cross_view_loss=cross_view,
        geometry_ranking_loss=ranking,
        variance_loss=variance,
        correct_error=correct.mean(),
        counterfactual_error=wrong.mean(),
        correct_geometry_win_rate=(correct < wrong).float().mean(),
        column_space_error=column_error.mean(),
        counterfactual_column_space_error=wrong_column_error.mean(),
        subset_q_disagreement=subset_q_disagreement,
    )


def redundant_view_gauge_fix(
    reports: torch.Tensor,
    q_vectors: torch.Tensor,
    *,
    margin: float = 0.05,
    nuisance_temperature: float = 0.05,
    psd_weight: float = 0.01,
    variance_weight: float = 0.01,
    geometry_weight: float = 1.0,
    variance_floor: float = 0.20,
) -> GaugeFixResult:
    """Calibrate reports by solve-two/predict-one physical falsification.

    ``q_vectors`` must be produced by a fixed physical state cubature or by
    independent metadata.  Passing class-trained/user-ID-conditioned geometry
    violates the intended gauge separation and is therefore outside this API.

    Counterfactual geometry reflects the held-out projection vector across
    the world x axis.  This preserves its norm and sensing difficulty while
    changing the physical cross-view relation.
    """

    if reports.shape[1] < 3:
        raise ValueError("redundant-view gauge fixing requires at least 3 links")
    states = []
    correct_errors = []
    wrong_errors = []
    psd_terms = []
    n = reports.shape[1]
    for held_out in range(n):
        sources = [index for index in range(n) if index != held_out]
        for left, right in itertools.combinations(sources, 2):
            state = solve_two_view_state(reports, q_vectors, left, right)
            states.append(state)
            prediction = render_pair_reports(state, q_vectors, left, held_out)
            target = torch.stack(
                (
                    reports[:, left].square(),
                    reports[:, left] * reports[:, held_out],
                    reports[:, held_out].square(),
                ),
                dim=1,
            )
            correct_errors.append(_robust_error(prediction, target))

            counterfactual_q = q_vectors.clone()
            counterfactual_q[:, :, held_out, 0] *= -1.0
            wrong_prediction = render_pair_reports(
                state, counterfactual_q, left, held_out
            )
            wrong_errors.append(_robust_error(wrong_prediction, target))

            eigenvalues = torch.linalg.eigvalsh(_state_to_matrix(state))
            psd_terms.append(F.relu(-eigenvalues).square().mean(dim=(-2, -1)))

    correct_by_fold = torch.stack(correct_errors, dim=1)
    wrong_by_fold = torch.stack(wrong_errors, dim=1)
    correct, wrong = _shared_nuisance_comparison(
        correct_by_fold.mean(dim=1),
        wrong_by_fold.mean(dim=1),
        nuisance_temperature,
    )
    cross_view = correct.mean()
    ranking = F.relu(margin + correct - wrong).mean()
    psd = torch.stack(psd_terms, dim=1).mean()

    # A weak anti-collapse term only establishes scale.  It does not whiten
    # or decorrelate physical Reynolds components.
    report_std = reports.float().std(dim=(0, 1), unbiased=False)
    variance = F.relu(variance_floor - report_std).square().mean()

    if len(states) > 1:
        # State candidates share the same H ordering because the physical
        # cubature is common to every subset.  This metric is diagnostic; the
        # held-out predictive score remains the actual supervision.
        stacked = torch.stack(states, dim=1)
        centre = stacked.mean(dim=1, keepdim=True)
        disagreement = (
            (stacked - centre).square().sum(dim=-1).sqrt().mean()
            / stacked.square().sum(dim=-1).sqrt().mean().clamp_min(1e-6)
        )
    else:
        disagreement = reports.new_zeros(())

    loss = (
        cross_view
        + geometry_weight * ranking
        + psd_weight * psd
        + variance_weight * variance
    )
    return GaugeFixResult(
        loss=loss,
        cross_view_loss=cross_view,
        geometry_ranking_loss=ranking,
        psd_loss=psd,
        variance_loss=variance,
        correct_error=correct.mean(),
        counterfactual_error=wrong.mean(),
        correct_geometry_win_rate=(correct < wrong).float().mean(),
        subset_state_disagreement=disagreement,
    )
