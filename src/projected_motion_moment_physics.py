"""Geometry-exact motion-moment physics for synchronized WiFi links.

The radio observation of a finite 2-D velocity measure is a one-dimensional
signed push-forward.  Full-link physics and leave-one-out physics therefore
have different mathematical roles:

* full-link feasibility asks whether every synchronized link can be explained
  by one common conditional velocity measure;
* LOO prediction asks which part of a held-out projection is determined by
  the row space of the retained bistatic frame.  Its exact null space remains
  an interval, rather than being hallucinated as a point target.

Neither objective renders or reconstructs a DFS image.  A time-stationary
background is removed analytically and the remaining signed first and second
moments are normalized by foreground mass.  Visibility/activity is therefore
a nuisance and cannot be reduced to win the physical loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class ProjectedMomentObservation:
    """Error intervals for signed projected mean and raw second moment."""

    first: torch.Tensor
    first_radius: torch.Tensor
    second: torch.Tensor
    second_radius: torch.Tensor
    reliability: torch.Tensor
    dynamic_mass: torch.Tensor


@dataclass(frozen=True)
class FullMomentFeasibilityResult:
    loss: torch.Tensor
    candidate_energy: torch.Tensor
    first_violation: torch.Tensor
    second_violation: torch.Tensor
    reliability: torch.Tensor
    effective_rank_first: torch.Tensor
    effective_rank_second: torch.Tensor


@dataclass(frozen=True)
class PredictiveLOOMomentResult:
    loss: torch.Tensor
    per_fold_loss: torch.Tensor
    source_energy: torch.Tensor
    held_out_energy: torch.Tensor
    held_out_observability: torch.Tensor


def dfs_to_projected_moment_intervals(
    dfs_distribution: torch.Tensor,
    doppler_frequencies_hz: torch.Tensor,
    wavelength_m: float,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
) -> ProjectedMomentObservation:
    """Extract conditional signed-speed moments and uncertainty intervals.

    The input is normalized over frequency only.  Subtracting temporal
    background quantiles yields lower/central/upper foreground sub-measures.
    Their *conditional* moments remove unknown dynamic visibility.  When no
    foreground survives, reliability is exactly zero and no rest/motion point
    label is invented.
    """

    if dfs_distribution.ndim != 4:
        raise ValueError("DFS must have shape (B,N,T,F).")
    if doppler_frequencies_hz.ndim != 1:
        raise ValueError("Doppler frequencies must be one-dimensional.")
    if dfs_distribution.shape[-1] != doppler_frequencies_hz.numel():
        raise ValueError("DFS and Doppler frequency axes do not match.")
    q_low, q_mid, q_high = (float(value) for value in background_quantiles)
    if not 0.0 <= q_low <= q_mid <= q_high < 1.0:
        raise ValueError("Expected 0<=q_low<=q_mid<=q_high<1.")

    target = dfs_distribution.detach().float().clamp_min(0.0)
    quantiles = torch.tensor(
        (q_low, q_mid, q_high), device=target.device, dtype=target.dtype
    )
    background = torch.quantile(target, quantiles, dim=-2)
    # A larger background produces a lower foreground measure.
    foregrounds = torch.stack(
        tuple(
            (target - background[index].unsqueeze(-2)).clamp_min(0.0)
            for index in (2, 1, 0)
        ),
        dim=0,
    )
    speed = (
        float(wavelength_m)
        * doppler_frequencies_hz.detach().float().to(target.device)
    )
    mass = foregrounds.sum(dim=-1)
    safe_mass = mass.clamp_min(1e-8)
    first_all = torch.sum(foregrounds * speed, dim=-1) / safe_mass
    second_all = torch.sum(foregrounds * speed.square(), dim=-1) / safe_mass
    valid = mass > 1e-8
    first_all = torch.where(valid, first_all, torch.zeros_like(first_all))
    second_all = torch.where(valid, second_all, torch.zeros_like(second_all))

    first = first_all[1]
    second = second_all[1]
    first_radius = torch.maximum(
        (first_all[0] - first).abs(), (first_all[2] - first).abs()
    )
    second_radius = torch.maximum(
        (second_all[0] - second).abs(), (second_all[2] - second).abs()
    )
    if speed.numel() > 1:
        bin_width = torch.diff(torch.sort(speed).values).abs().median()
    else:
        bin_width = speed.new_tensor(0.0)
    # Quantization is a real observation uncertainty, not a tunable margin.
    first_radius = first_radius + 0.5 * bin_width
    second_radius = second_radius + bin_width * first.abs() + 0.25 * bin_width.square()

    lower_mass, centre_mass, upper_mass = mass.unbind(0)
    del lower_mass
    mass_uncertainty = (upper_mass - centre_mass).clamp_min(0.0)
    # Continuous, threshold-free evidence.  Zero foreground has zero weight;
    # stable foreground with little background ambiguity approaches one.
    reliability = centre_mass.square() / (
        centre_mass.square() + mass_uncertainty.square() + 1e-8
    )
    reliability = reliability * centre_mass / upper_mass.clamp_min(1e-8)
    reliability = torch.where(
        centre_mass > 1e-8, reliability, torch.zeros_like(reliability)
    )
    return ProjectedMomentObservation(
        first=first,
        first_radius=first_radius,
        second=second,
        second_radius=second_radius,
        reliability=reliability,
        dynamic_mass=centre_mass,
    )


def _conditional_motion_moments(output) -> tuple[torch.Tensor, torch.Tensor]:
    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    ).float()
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    ).float()
    conditional = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    first = torch.sum(conditional.unsqueeze(-1) * velocities, dim=-2)
    second = torch.einsum(
        "bhtk,bhtkc,bhtkd->bhtcd", conditional, velocities, velocities
    )
    return first, second


def _symmetric_design(q: torch.Tensor) -> torch.Tensor:
    root_two = math.sqrt(2.0)
    return torch.stack(
        (q[..., 0].square(), root_two * q[..., 0] * q[..., 1], q[..., 1].square()),
        dim=-1,
    )


def _frame_leverage(
    rows: torch.Tensor, link_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return row leverage and exact numerical rank of a projection frame."""

    mask = link_mask[:, None, :, None].to(rows)
    active_rows = rows * mask
    gram = torch.einsum("bhnd,bhne->bhde", active_rows, active_rows)
    projector_inverse = torch.linalg.pinv(gram, rtol=1e-4)
    leverage = torch.einsum(
        "bhnd,bhde,bhne->bhn", rows, projector_inverse, rows
    ).clamp_min(0.0)
    leverage = leverage * link_mask[:, None].to(leverage)
    rank = torch.linalg.matrix_rank(gram, rtol=1e-4).to(leverage)
    return leverage, rank


def _uniform_prior_soft_min(energy: torch.Tensor, temperature: float) -> torch.Tensor:
    tau = max(float(temperature), 1e-6)
    return -tau * (
        torch.logsumexp(-energy / tau, dim=1)
        - math.log(max(energy.shape[1], 1))
    )


def _geometry_coordinates(model, pair_ids: torch.Tensor, mode: str) -> torch.Tensor:
    rx_coords = model.rx_coord_table[pair_ids]
    tx = model.tx_coord.to(rx_coords)
    if mode == "correct":
        return rx_coords
    if mode == "receiver_mirror":
        return 2.0 * tx - rx_coords
    if mode == "receiver_rotation_90":
        relative = rx_coords - tx
        return tx + torch.stack((-relative[..., 1], relative[..., 0]), dim=-1)
    if mode == "receiver_id_shift":
        count = model.rx_coord_table.shape[0] - 1
        shifted = ((pair_ids - 1 + 2) % count) + 1
        return model.rx_coord_table[shifted]
    if mode == "receiver_permutation":
        return torch.roll(rx_coords, shifts=1, dims=1)
    raise ValueError(f"Unknown geometry mode: {mode!r}.")


def _candidate_interval_residuals(
    model,
    output,
    observation: ProjectedMomentObservation,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    geometry_mode: str = "correct",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    first, second = _conditional_motion_moments(output)
    rx_coords = _geometry_coordinates(model, pair_ids, geometry_mode)
    q = float(model.wavelength_m) * model._projection_vectors(
        output.positions, output.orientations, rx_coords
    ).float()
    predicted_first = torch.einsum("bhnc,bhtc->bhnt", q, first)
    predicted_second = torch.einsum("bhnc,bhtcd,bhnd->bhnt", q, second, q)

    first_violation = (
        (predicted_first - observation.first[:, None]).abs()
        - observation.first_radius[:, None]
    ).clamp_min(0.0)
    second_violation = (
        (predicted_second - observation.second[:, None]).abs()
        - observation.second_radius[:, None]
    ).clamp_min(0.0)
    speed_scale = max(float(model.max_speed_m_s), 1e-6)
    first_violation = first_violation / speed_scale
    second_violation = second_violation / (speed_scale * speed_scale)

    first_leverage, first_rank = _frame_leverage(q, link_mask)
    second_leverage, second_rank = _frame_leverage(_symmetric_design(q), link_mask)
    geometry_weight = first_leverage + second_leverage
    evidence = (
        geometry_weight.unsqueeze(-1)
        * observation.reliability[:, None]
        * link_mask[:, None, :, None].to(first_violation)
    )
    residual = first_violation.square() + second_violation.square()
    candidate_energy = (evidence * residual).sum(dim=(2, 3)) / evidence.sum(
        dim=(2, 3)
    ).clamp_min(1e-8)
    return candidate_energy, first_violation, second_violation, first_rank, second_rank


def full_link_motion_moment_feasibility(
    model,
    output,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    geometry_mode: str = "correct",
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    operator_temperature: float = 0.05,
) -> FullMomentFeasibilityResult:
    """Require one conditional motion measure to explain all active views."""

    if link_mask is None:
        link_mask = torch.ones_like(pair_ids, dtype=torch.float32)
    target = model._target_dfs_distribution(dfs)
    observation = dfs_to_projected_moment_intervals(
        target,
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    candidate_energy, first_violation, second_violation, rank1, rank2 = (
        _candidate_interval_residuals(
            model,
            output,
            observation,
            pair_ids,
            link_mask,
            geometry_mode=geometry_mode,
        )
    )
    return FullMomentFeasibilityResult(
        loss=_uniform_prior_soft_min(candidate_energy, operator_temperature).mean(),
        candidate_energy=candidate_energy,
        first_violation=first_violation,
        second_violation=second_violation,
        reliability=observation.reliability,
        effective_rank_first=rank1,
        effective_rank_second=rank2,
    )


def _interval_gap(
    predicted_low: torch.Tensor,
    predicted_high: torch.Tensor,
    observed_low: torch.Tensor,
    observed_high: torch.Tensor,
) -> torch.Tensor:
    return (
        (predicted_low - observed_high).clamp_min(0.0)
        + (observed_low - predicted_high).clamp_min(0.0)
    )


def predictive_loo_motion_moments(
    model,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    conditional_temperature: float = 0.05,
) -> PredictiveLOOMomentResult:
    """Predict held-out moment intervals from the retained observable row space.

    The retained frame determines ``P v`` only.  The exact orthogonal
    component is bounded by the decoder's velocity support and marginalized
    into a prediction interval.  Consequently one source link never teaches
    an arbitrary orthogonal velocity, while complementary links make the same
    interval collapse automatically.
    """

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return PredictiveLOOMomentResult(zero, empty, empty, empty, empty)
    num_links = pair_ids.shape[1]
    if len(folds) != num_links:
        raise ValueError("Expected exactly one fold per held-out link.")
    target = model._target_dfs_distribution(dfs)
    observation = dfs_to_projected_moment_intervals(
        target,
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    tau = max(float(conditional_temperature), 1e-6)
    speed_bound = math.sqrt(2.0) * float(model.max_speed_m_s)
    source_energies = []
    held_energies = []
    observabilities = []
    losses = []
    all_coords = model.rx_coord_table[pair_ids]
    for held_out, fold in enumerate(folds):
        first, second = _conditional_motion_moments(fold)
        q = float(model.wavelength_m) * model._projection_vectors(
            fold.positions, fold.orientations, all_coords
        ).float()
        source_mask = torch.ones_like(pair_ids, dtype=torch.float32)
        source_mask[:, held_out] = 0.0
        source_energy, _, _, _, _ = _candidate_interval_residuals(
            model,
            fold,
            observation,
            pair_ids,
            source_mask,
        )

        retained_q = q * source_mask[:, None, :, None].to(q)
        gram = torch.einsum("bhnd,bhne->bhde", retained_q, retained_q)
        projector = torch.matmul(torch.linalg.pinv(gram, rtol=1e-4), gram)
        held_q = q[:, :, held_out]
        observable_q = torch.einsum("bhc,bhcd->bhd", held_q, projector)
        null_q = held_q - observable_q
        null_norm = torch.linalg.vector_norm(null_q, dim=-1)
        held_norm = torch.linalg.vector_norm(held_q, dim=-1).clamp_min(1e-8)
        observability = (
            1.0 - null_norm.square() / held_norm.square()
        ).clamp(0.0, 1.0)

        predicted_first = torch.einsum("bhc,bhtc->bht", observable_q, first)
        first_width = null_norm.unsqueeze(-1) * speed_bound
        first_low = predicted_first - first_width
        first_high = predicted_first + first_width

        observable_second = torch.einsum(
            "bhc,bhtcd,bhd->bht", observable_q, second, observable_q
        ).clamp_min(0.0)
        second_root = observable_second.sqrt()
        null_second_width = null_norm.unsqueeze(-1) * speed_bound
        second_low = (second_root - null_second_width).clamp_min(0.0).square()
        second_high = (second_root + null_second_width).square()

        obs_first_low = observation.first[:, held_out] - observation.first_radius[:, held_out]
        obs_first_high = observation.first[:, held_out] + observation.first_radius[:, held_out]
        obs_second_low = (
            observation.second[:, held_out] - observation.second_radius[:, held_out]
        ).clamp_min(0.0)
        obs_second_high = observation.second[:, held_out] + observation.second_radius[:, held_out]
        first_gap = _interval_gap(
            first_low, first_high, obs_first_low[:, None], obs_first_high[:, None]
        ) / max(float(model.max_speed_m_s), 1e-6)
        second_gap = _interval_gap(
            second_low,
            second_high,
            obs_second_low[:, None],
            obs_second_high[:, None],
        ) / max(float(model.max_speed_m_s) ** 2, 1e-6)
        evidence = observation.reliability[:, held_out, None]
        held_energy = (
            evidence * (first_gap.square() + second_gap.square())
        ).sum(dim=-1) / evidence.sum(dim=-1).clamp_min(1e-8)
        log_source = torch.logsumexp(-source_energy / tau, dim=1)
        log_joint = torch.logsumexp(
            -(source_energy + held_energy) / tau, dim=1
        )
        conditional = (tau * (log_source - log_joint)).clamp_min(0.0)
        losses.append(conditional)
        source_energies.append(source_energy)
        held_energies.append(held_energy)
        observabilities.append(observability)

    per_fold = torch.stack(losses, dim=1)
    return PredictiveLOOMomentResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=torch.stack(source_energies, dim=1),
        held_out_energy=torch.stack(held_energies, dim=1),
        held_out_observability=torch.stack(observabilities, dim=1),
    )
