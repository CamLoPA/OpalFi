r"""Operator-predictive transport on the exact M6 moment chart.

This module is deliberately training-only.  It does not add an inference
branch or change the M6 atoms.  A leave-one-link-out M6 measure is pushed
forward after observing a newly added view.  Only the added-versus-retained
encoded feature contrast selects coefficients of one bounded affine map;
its basis is fixed by known view geometry.  The transported
measure is compared with a stop-gradient full-view M6 target in a
permutation-invariant, mass-bound central-moment quotient.

The affine action is exact for every finite measure::

    m' = A m + b
    C' = A C A^T
    T3' = A^{\otimes 3} T3

Consequently the auxiliary objective supervises a physical group action,
not an unconstrained semantic correction.  Setting its external loss weight
to zero recovers the original M6 training and inference function exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class OperatorPredictiveTransportResult:
    """Loss and label-free diagnostics for one synchronized batch."""

    loss: torch.Tensor
    target_loss: torch.Tensor
    path_loss: torch.Tensor
    coefficient_norm: torch.Tensor
    complementarity: torch.Tensor
    max_support_speed: torch.Tensor
    shuffled_geometry_target_loss: torch.Tensor
    geometry_advantage: torch.Tensor
    complementarity_response_correlation: torch.Tensor


class OperatorPredictiveTransportHead(nn.Module):
    """Small shared coefficient reporter for a geometry-fixed affine action.

    The head receives only the layer-normalized contrast between the added
    view feature and the retained-view mean.  Its six bounded outputs
    parameterize four matrix-basis coefficients and two translation
    coefficients.  Zero initialization makes the initial action exactly the
    identity without consuming another random initialization after the M6
    backbone has already been built.
    """

    def __init__(self, feature_dim: int = 192) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        # nn.Linear's default initializer consumes the global RNG before it is
        # overwritten below.  Preserve the state so merely enabling the exact
        # identity endpoint cannot change data order or any later stochastic
        # control in the established experiment.
        rng_state = torch.random.get_rng_state()
        self.coefficient = nn.Linear(self.feature_dim, 6)
        torch.random.set_rng_state(rng_state)
        nn.init.zeros_(self.coefficient.weight)
        nn.init.zeros_(self.coefficient.bias)

    def forward(self, retained_feature: torch.Tensor) -> torch.Tensor:
        if retained_feature.shape[-1] != self.feature_dim:
            raise ValueError(
                "OPT-M6 feature width mismatch: expected "
                f"{self.feature_dim}, got {retained_feature.shape[-1]}."
            )
        # Parameter-free normalization prevents raw feature scale from being
        # mistaken for transport authority.  It introduces no second head.
        normalized = F.layer_norm(
            retained_feature.float(), (self.feature_dim,)
        )
        return torch.tanh(self.coefficient(normalized))


def _normalized_weights(weights: torch.Tensor) -> torch.Tensor:
    if weights.shape[-1] != 2:
        raise ValueError("OPT-M6 requires the two-support M6 carrier split.")
    return weights.float() / weights.float().sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)


def m6_mass_bound_coordinates(
    weights: torch.Tensor,
    velocities: torch.Tensor,
    activity: torch.Tensor,
    *,
    speed_scale_m_s: float,
) -> torch.Tensor:
    """Return [mass, mass*m, mass*C, mass*T3] for a 2-D finite measure."""

    weights = _normalized_weights(weights)
    velocities = velocities.float()
    if velocities.shape[-2] != 2 or velocities.shape[-1] != 2:
        raise ValueError(
            "OPT-M6 requires velocities shaped (..., time, 2 supports, 2-D)."
        )
    scale = max(float(speed_scale_m_s), 1e-6)
    velocity = velocities / scale
    mean = torch.sum(weights.unsqueeze(-1) * velocity, dim=-2)
    centered = velocity - mean.unsqueeze(-2)
    x = centered[..., 0]
    y = centered[..., 1]
    covariance = torch.stack(
        (
            torch.sum(weights * x.square(), dim=-1),
            torch.sum(weights * x * y, dim=-1),
            torch.sum(weights * y.square(), dim=-1),
        ),
        dim=-1,
    )
    third = torch.stack(
        (
            torch.sum(weights * x.pow(3), dim=-1),
            torch.sum(weights * x.square() * y, dim=-1),
            torch.sum(weights * x * y.square(), dim=-1),
            torch.sum(weights * y.pow(3), dim=-1),
        ),
        dim=-1,
    )
    mass = activity.float()
    if mass.ndim == weights.ndim:
        mass = mass.squeeze(-1)
    mass = mass.unsqueeze(-1)
    return torch.cat(
        (mass, mass * mean, mass * covariance, mass * third), dim=-1
    )


def output_m6_mass_bound_coordinates(
    output,
    *,
    speed_scale_m_s: float,
) -> torch.Tensor:
    """Read the exact M6 measure used by the classifier from a POM output."""

    activity = getattr(output, "latent_motion_activity", None)
    if activity is None:
        activity = getattr(output, "motion_activity", None)
    if activity is None:
        raise ValueError("OPT-M6 requires an exposed M6 motion activity.")
    return m6_mass_bound_coordinates(
        output.motion_weights,
        output.motion_velocities,
        activity,
        speed_scale_m_s=speed_scale_m_s,
    )


def _source_geometry_basis(
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    held_out: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a geometry-only local basis and complementarity certificate."""

    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-8)
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError("view_quotient_vectors must have shape (B,H,N,2).")
    if link_mask.ndim != 2 or link_mask.shape[1] != q.shape[2]:
        raise ValueError("view_quotient_link_mask must have shape (B,N).")
    source_mask = link_mask.detach().float().clone()
    source_mask[:, int(held_out)] = 0.0
    source_mask = source_mask[:, None, :, None]
    # This geometric projector is a 2x2 analytic control object, not a neural
    # activation.  CUDA autocast may otherwise cast the einsum back to fp16,
    # while pinv intentionally has no half-precision implementation.  Keep
    # the complete projector construction in fp32 under mixed precision.
    with torch.autocast(device_type=q.device.type, enabled=False):
        visible_q = q.float() * source_mask.float()
        gram = torch.einsum(
            "bhni,bhnj->bhij", visible_q, visible_q
        )
        projector = torch.linalg.pinv(gram.float()) @ gram.float()
    projector = 0.5 * (projector + projector.transpose(-1, -2))
    held = q[:, :, int(held_out)]
    parallel = torch.einsum("bhij,bhj->bhi", projector, held)
    perpendicular = held - parallel
    parallel_norm = parallel.norm(dim=-1, keepdim=True)
    e_parallel = parallel / parallel_norm.clamp_min(1e-8)
    # A rank-zero source should never occur for a legal LOO fold, but this
    # fallback keeps the identity endpoint finite and explicit.
    e_parallel = torch.where(
        parallel_norm > 1e-7, e_parallel, held
    )
    perpendicular_norm = perpendicular.norm(dim=-1, keepdim=True)
    rotated = torch.stack((-e_parallel[..., 1], e_parallel[..., 0]), dim=-1)
    e_perpendicular = perpendicular / perpendicular_norm.clamp_min(1e-8)
    e_perpendicular = torch.where(
        perpendicular_norm > 1e-7, e_perpendicular, rotated
    )
    complementarity = perpendicular_norm.clamp(0.0, 1.0)
    return e_parallel, e_perpendicular, parallel, complementarity


def bounded_geometry_affine_action(
    coefficients: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    held_out: int,
    *,
    max_log_deformation: float,
    max_translation_fraction: float,
    max_speed_m_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a bounded affine map whose non-source basis is geometry-fixed."""

    if coefficients.ndim != 2 or coefficients.shape[-1] != 6:
        raise ValueError("OPT-M6 coefficients must have shape (B,6).")
    e0, e1, parallel, complementarity = _source_geometry_basis(
        q_vectors, link_mask, held_out
    )
    batch, hypotheses = e0.shape[:2]
    coefficient = coefficients[:, None].expand(batch, hypotheses, 6)
    identity = torch.eye(2, device=e0.device, dtype=e0.dtype).view(1, 1, 2, 2)
    parallel_outer = e0.unsqueeze(-1) * e0.unsqueeze(-2)
    perpendicular_outer = e1.unsqueeze(-1) * e1.unsqueeze(-2)
    skew = e1.unsqueeze(-1) * e0.unsqueeze(-2) - e0.unsqueeze(-1) * e1.unsqueeze(-2)
    authority = complementarity.unsqueeze(-1)
    generator = (
        coefficient[..., 0, None, None] * identity
        + coefficient[..., 1, None, None] * parallel_outer
        + coefficient[..., 2, None, None] * authority * perpendicular_outer
        + coefficient[..., 3, None, None] * authority * skew
    ) * float(max_log_deformation)
    matrix = torch.matrix_exp(generator)
    perpendicular = complementarity * e1
    translation = (
        coefficient[..., 4, None] * parallel
        + coefficient[..., 5, None] * perpendicular
    ) * (float(max_translation_fraction) * float(max_speed_m_s))
    return matrix, translation, complementarity.squeeze(-1)


def apply_bounded_affine_pushforward(
    weights: torch.Tensor,
    velocities: torch.Tensor,
    matrix: torch.Tensor,
    translation: torch.Tensor,
    *,
    max_speed_m_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Push both M6 supports through one affine map and preserve speed bounds."""

    # The affine push-forward changes support locations only.  Preserve the
    # original M6 masses bit-for-bit; normalization belongs to moment readout.
    weights = weights.float()
    velocity = torch.einsum(
        "bhij,bhtkj->bhtki", matrix, velocities.float()
    ) + translation[:, :, None, None]
    # If a rare event reaches the support boundary, shrink the entire affine
    # map for that (batch,hypothesis) by one common positive scalar.  The
    # result remains exactly affine: A_eff=sA, b_eff=sb, and both supports are
    # transformed by the same map.
    peak = velocity.norm(dim=-1).amax(dim=(-1, -2))
    limit = max(float(max_speed_m_s), 1e-6)
    common_scale = torch.clamp(limit / peak.clamp_min(limit), max=1.0)
    effective_matrix = matrix * common_scale[..., None, None]
    effective_translation = translation * common_scale[..., None]
    velocity = torch.einsum(
        "bhij,bhtkj->bhtki", effective_matrix, velocities.float()
    ) + effective_translation[:, :, None, None]
    return weights, velocity, effective_matrix, effective_translation


def _group_normalized_pair_cost(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Pairwise hidden-operator cost on the mass-bound moment quotient."""

    if left.ndim != 4 or right.ndim != 4:
        raise ValueError("M6 moment sets must have shape (B,H,T,10).")
    if left.shape[0] != right.shape[0] or left.shape[-2:] != right.shape[-2:]:
        raise ValueError("M6 moment sets have incompatible batch/time/chart shapes.")
    left_pair = left[:, :, None]
    right_pair = right[:, None, :]
    group_slices = (slice(0, 1), slice(1, 3), slice(3, 6), slice(6, 10))
    costs = []
    for group in group_slices:
        difference = (
            left_pair[..., group] - right_pair[..., group]
        ).square().mean(dim=(-1, -2))
        energy = 0.5 * (
            left_pair[..., group].square()
            + right_pair[..., group].square()
        ).mean(dim=(-1, -2)).detach()
        costs.append(
            torch.where(energy > 1e-10, difference / energy, difference)
        )
    return torch.stack(costs, dim=-1).mean(dim=-1)


def exact_operator_set_distance(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Exact minimum over the hidden-operator slot gauge (H!; H=4)."""

    pair_cost = _group_normalized_pair_cost(left, right)
    hypotheses = pair_cost.shape[-1]
    if pair_cost.shape[-2] != hypotheses or hypotheses < 1:
        raise ValueError("OPT-M6 requires two equally sized operator sets.")
    if hypotheses > 6:
        raise ValueError("Exact OPT-M6 matching is intentionally limited to H<=6.")
    row = torch.arange(hypotheses, device=pair_cost.device)
    candidates = []
    for permutation in permutations(range(hypotheses)):
        column = torch.as_tensor(permutation, device=pair_cost.device)
        candidates.append(pair_cost[:, row, column].mean(dim=-1))
    return torch.stack(candidates, dim=-1).amin(dim=-1).mean()


def operator_predictive_transport_m6_loss(
    head: OperatorPredictiveTransportHead,
    full_output,
    folds: Sequence,
    pair_features: torch.Tensor,
    *,
    held_out_indices: Sequence[int] | None,
    speed_scale_m_s: float,
    max_log_deformation: float = 0.08,
    max_translation_fraction: float = 0.08,
    path_weight: float = 0.5,
) -> OperatorPredictiveTransportResult:
    """Transport each LOO M6 chart to a stopped full-view chart.

    The predictor sees the encoded *relative* evidence of an added view:
    ``f_i - mean(f_S)``.  It never maps that feature to a motion value or an
    atom; it may only select bounded coefficients of the geometry-generated
    affine action.  Full-view moments are detached targets.  Different LOO
    additions must also agree after transport, giving the two-path/cocycle
    certificate without adding another learned map.
    """

    if not folds:
        zero = pair_features.new_zeros(())
        return OperatorPredictiveTransportResult(
            zero, zero, zero, zero, zero, zero, zero, zero, zero
        )
    if pair_features.ndim != 3:
        raise ValueError("pair_features must have shape (B,N,F).")
    num_links = pair_features.shape[1]
    if held_out_indices is None:
        held_out_indices = tuple(range(num_links))
    else:
        held_out_indices = tuple(int(index) for index in held_out_indices)
    if len(held_out_indices) != len(folds):
        raise ValueError("folds and held_out_indices must have equal length.")
    if len(folds) != num_links:
        raise ValueError(
            "OPT-M6 requires the complete deterministic LOO fold set; "
            "stochastic fold budgeting is not a certified cocycle."
        )

    full_target = output_m6_mass_bound_coordinates(
        full_output, speed_scale_m_s=speed_scale_m_s
    ).detach()
    transported_sets = []
    target_losses = []
    coefficient_norms = []
    complementarity_values = []
    speed_values = []
    shuffled_geometry_losses = []
    response_values = []
    all_link_mask = torch.ones(
        pair_features.shape[0],
        num_links,
        device=pair_features.device,
        dtype=pair_features.dtype,
    )
    for fold, held_out in zip(folds, held_out_indices):
        if not 0 <= int(held_out) < num_links:
            raise ValueError("held_out_indices contains an invalid link index.")
        q_vectors = getattr(fold, "view_quotient_vectors", None)
        q_mask = getattr(fold, "view_quotient_link_mask", None)
        if q_vectors is None:
            raise ValueError("OPT-M6 requires fold view_quotient_vectors.")
        if q_mask is None:
            q_mask = all_link_mask
        source_mask = q_mask.to(pair_features).clone()
        source_mask[:, int(held_out)] = 0.0
        retained_feature = torch.sum(
            pair_features * source_mask.unsqueeze(-1), dim=1
        ) / source_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        added_feature = pair_features[:, int(held_out)]
        coefficients = head(added_feature - retained_feature)
        matrix, translation, complementarity = (
            bounded_geometry_affine_action(
                coefficients,
                q_vectors,
                q_mask,
                int(held_out),
                max_log_deformation=max_log_deformation,
                max_translation_fraction=max_translation_fraction,
                max_speed_m_s=speed_scale_m_s,
            )
        )
        weights, velocities, _, _ = apply_bounded_affine_pushforward(
            fold.motion_weights,
            fold.motion_velocities,
            matrix,
            translation,
            max_speed_m_s=speed_scale_m_s,
        )
        activity = getattr(fold, "latent_motion_activity", None)
        if activity is None:
            activity = getattr(fold, "motion_activity", None)
        if activity is None:
            raise ValueError("OPT-M6 requires fold M6 motion activity.")
        transported = m6_mass_bound_coordinates(
            weights,
            velocities,
            activity,
            speed_scale_m_s=speed_scale_m_s,
        )
        transported_sets.append(transported)
        target_losses.append(
            exact_operator_set_distance(transported, full_target)
        )
        coefficient_norms.append(coefficients.square().mean().sqrt())
        complementarity_values.append(complementarity.detach())
        speed_values.append(velocities.norm(dim=-1).amax())
        response_values.append(
            coefficients[:, [2, 3, 5]].abs().mean(dim=-1).detach()
        )
        # Causal audit only: preserve the learned relative evidence and atom
        # state, but associate it with another sample's geometry.  This path
        # is detached and never changes the optimizer objective.
        with torch.no_grad():
            shuffled_q = torch.roll(q_vectors.detach(), shifts=1, dims=0)
            shuffled_mask = torch.roll(q_mask.detach(), shifts=1, dims=0)
            shuffled_matrix, shuffled_translation, _ = (
                bounded_geometry_affine_action(
                    coefficients.detach(),
                    shuffled_q,
                    shuffled_mask,
                    int(held_out),
                    max_log_deformation=max_log_deformation,
                    max_translation_fraction=max_translation_fraction,
                    max_speed_m_s=speed_scale_m_s,
                )
            )
            shuffled_weights, shuffled_velocities, _, _ = (
                apply_bounded_affine_pushforward(
                    fold.motion_weights.detach(),
                    fold.motion_velocities.detach(),
                    shuffled_matrix,
                    shuffled_translation,
                    max_speed_m_s=speed_scale_m_s,
                )
            )
            shuffled_coordinates = m6_mass_bound_coordinates(
                shuffled_weights,
                shuffled_velocities,
                activity.detach(),
                speed_scale_m_s=speed_scale_m_s,
            )
            shuffled_geometry_losses.append(
                exact_operator_set_distance(
                    shuffled_coordinates, full_target
                )
            )

    target_loss = torch.stack(target_losses).mean()
    path_losses = []
    for first in range(len(transported_sets)):
        for second in range(first + 1, len(transported_sets)):
            path_losses.append(
                exact_operator_set_distance(
                    transported_sets[first], transported_sets[second]
                )
            )
    path_loss = (
        torch.stack(path_losses).mean()
        if path_losses
        else target_loss.new_zeros(())
    )
    shuffled_geometry_target_loss = torch.stack(
        shuffled_geometry_losses
    ).mean()
    geometry_advantage = shuffled_geometry_target_loss - target_loss.detach()
    complementarity_vector = torch.cat(
        [
            value.mean(dim=1).reshape(-1)
            for value in complementarity_values
        ]
    )
    response_vector = torch.cat(
        [value.reshape(-1) for value in response_values]
    )
    complementarity_centered = (
        complementarity_vector - complementarity_vector.mean()
    )
    response_centered = response_vector - response_vector.mean()
    correlation_denominator = (
        complementarity_centered.square().mean().sqrt()
        * response_centered.square().mean().sqrt()
    )
    complementarity_response_correlation = torch.where(
        correlation_denominator > 1e-8,
        (
            complementarity_centered * response_centered
        ).mean() / correlation_denominator.clamp_min(1e-8),
        correlation_denominator.new_zeros(()),
    )
    loss = target_loss + float(path_weight) * path_loss
    return OperatorPredictiveTransportResult(
        loss=loss,
        target_loss=target_loss.detach(),
        path_loss=path_loss.detach(),
        coefficient_norm=torch.stack(coefficient_norms).mean().detach(),
        complementarity=torch.stack(complementarity_values).mean().detach(),
        max_support_speed=torch.stack(speed_values).amax().detach(),
        shuffled_geometry_target_loss=(
            shuffled_geometry_target_loss.detach()
        ),
        geometry_advantage=geometry_advantage.detach(),
        complementarity_response_correlation=(
            complementarity_response_correlation.detach()
        ),
    )


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
