"""Set-valued signed-Doppler supervision for finite motion measures.

This module deliberately does *not* reconstruct a DFS image.  A normalized
DFS snapshot is treated as a noisy observation of the signed bistatic
path-rate measure

    s = lambda f = <lambda q(L, h), v>.

Time-stationary link clutter is a nuisance measure.  Three temporal
quantiles give lower, centre and upper foreground sub-measures, hence an
observation ambiguity set rather than a point target.  The two-support M6
motion measure is pushed through the analytic bistatic row and compared with
that set by a small semi-discrete unbalanced optimal-transport problem.

The source side has only the two M6 support points, so the implementation is
O(KF), K=2, instead of forming a 121 x 121 transport matrix.  This keeps the
physical constraint materially cheaper than a second neural decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SignedVelocityObservation:
    """A DFS-derived UOT ambiguity set on the signed path-rate axis."""

    centre: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    radius: torch.Tensor
    speed_bins_m_s: torch.Tensor


@dataclass(frozen=True)
class UOTFeasibilityResult:
    """Per-sample and per-hypothesis diagnostics for one physical test."""

    loss: torch.Tensor
    candidate_energy: torch.Tensor
    raw_transport: torch.Tensor
    violation: torch.Tensor
    ambiguity_radius: torch.Tensor
    feasible_fraction: torch.Tensor


@dataclass(frozen=True)
class UOTSetPredictiveResult:
    """Conditional free energy of held-out links given source feasible sets."""

    loss: torch.Tensor
    per_fold_loss: torch.Tensor
    source_energy: torch.Tensor
    held_out_energy: torch.Tensor


def dfs_to_signed_velocity_observation(
    dfs_distribution: torch.Tensor,
    doppler_frequencies_hz: torch.Tensor,
    wavelength_m: float,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    mass_penalty: float = 0.35,
    radius_floor: float = 0.0,
) -> SignedVelocityObservation:
    """Map DFS to a signed projected-speed measure and an error radius.

    ``dfs_distribution`` has shape ``(B,N,T,F)`` and is normalized only over
    frequency.  A link-specific background spectrum is time stationary to
    first order, so it is estimated independently at every frequency bin by
    temporal quantiles.  Subtracting it preserves Doppler sign and temporal
    order while avoiding the invalid assumption that all zero-Doppler mass is
    human motion.

    The low/high background estimates bound the foreground sub-measure.  The
    L1 deletion cost is a conservative upper bound on the UOT distance from
    the centre estimate to either bound, and therefore supplies a genuine
    observation-dependent ambiguity radius without labels or target data.
    """

    if dfs_distribution.ndim != 4:
        raise ValueError("dfs_distribution must have shape (B,N,T,F).")
    if doppler_frequencies_hz.ndim != 1:
        raise ValueError("doppler_frequencies_hz must be one-dimensional.")
    if dfs_distribution.shape[-1] != doppler_frequencies_hz.numel():
        raise ValueError("DFS frequency bins and Doppler axis do not match.")
    q_low, q_mid, q_high = (float(v) for v in background_quantiles)
    if not 0.0 <= q_low <= q_mid <= q_high < 1.0:
        raise ValueError("background quantiles must satisfy 0<=low<=mid<=high<1.")
    if mass_penalty <= 0.0:
        raise ValueError("mass_penalty must be positive.")

    # The observation is fixed data.  Quantile gradients are both unnecessary
    # and undesirable: the radio target must not adapt to the inverse model.
    target = dfs_distribution.detach().float().clamp_min(0.0)
    quantiles = torch.tensor(
        (q_low, q_mid, q_high), device=target.device, dtype=target.dtype
    )
    background = torch.quantile(target, quantiles, dim=-2, keepdim=False)
    low_background, mid_background, high_background = background.unbind(0)
    lower = (target - high_background.unsqueeze(-2)).clamp_min(0.0)
    centre = (target - mid_background.unsqueeze(-2)).clamp_min(0.0)
    upper = (target - low_background.unsqueeze(-2)).clamp_min(0.0)

    # Deleting/creating one unit of mass costs mass_penalty in the UOT model.
    # Hence this is a conservative set radius even before source calibration.
    lower_gap = (centre - lower).abs().sum(dim=-1)
    upper_gap = (upper - centre).abs().sum(dim=-1)
    radius = float(mass_penalty) * torch.maximum(lower_gap, upper_gap)
    radius = radius + float(radius_floor)
    speed_bins = (
        float(wavelength_m)
        * doppler_frequencies_hz.detach().float().to(target.device)
    )
    return SignedVelocityObservation(
        centre=centre,
        lower=lower,
        upper=upper,
        radius=radius,
        speed_bins_m_s=speed_bins,
    )


def _generalized_kl(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Elementwise generalized KL for non-negative, non-normalized masses."""

    eps = torch.finfo(first.dtype).eps
    first_safe = first.clamp_min(eps)
    second_safe = second.clamp_min(eps)
    return first_safe * (first_safe.log() - second_safe.log()) - first_safe + second_safe


def semi_discrete_uot_work(
    source_mass: torch.Tensor,
    source_locations_m_s: torch.Tensor,
    target_mass: torch.Tensor,
    target_locations_m_s: torch.Tensor,
    *,
    speed_scale_m_s: float = 1.0,
    entropy: float = 0.08,
    mass_penalty: float = 0.35,
    iterations: int = 12,
) -> torch.Tensor:
    """Return positive UOT transport work for K atoms against F DFS bins.

    Shapes are broadcast as follows:

    * source mass/locations: ``(...,K)``;
    * target mass: ``(...,F)`` (it may omit the hypothesis dimension);
    * target locations: ``(F,)``.

    Generalized Sinkhorn scaling finds an entropically regularized unbalanced
    coupling.  We report its positive transport plus marginal creation/
    deletion work, rather than the entropy offset, so zero remains the natural
    feasibility origin used by the ambiguity set.
    """

    if source_mass.shape != source_locations_m_s.shape:
        raise ValueError("source masses and locations must have identical shape.")
    if target_mass.shape[-1] != target_locations_m_s.numel():
        raise ValueError("target mass and locations do not match.")
    if speed_scale_m_s <= 0.0 or entropy <= 0.0 or mass_penalty <= 0.0:
        raise ValueError("UOT scales and penalties must be positive.")
    if iterations < 1:
        raise ValueError("iterations must be positive.")

    a = source_mass.float().clamp_min(0.0)
    x = source_locations_m_s.float()
    b = target_mass.float().clamp_min(0.0)
    y = target_locations_m_s.float().to(x.device)
    # Insert missing hypothesis axes directly before (time, frequency).
    while b.ndim < a.ndim:
        b = b.unsqueeze(1)
    cost = (x.unsqueeze(-1) - y.view(*([1] * x.ndim), -1)).abs()
    cost = cost / float(speed_scale_m_s)
    log_kernel = (-cost / float(entropy)).clamp(min=-50.0, max=0.0)
    kernel = log_kernel.exp()

    tiny = 1e-8
    a_safe = a.clamp_min(tiny)
    b_safe = b.clamp_min(tiny)
    u = torch.ones_like(a_safe)
    v = torch.ones_like(b_safe)
    exponent = float(mass_penalty) / (float(mass_penalty) + float(entropy))
    for _ in range(int(iterations)):
        kv = torch.sum(kernel * v.unsqueeze(-2), dim=-1).clamp_min(tiny)
        u = (a_safe / kv).pow(exponent)
        ktu = torch.sum(kernel * u.unsqueeze(-1), dim=-2).clamp_min(tiny)
        v = (b_safe / ktu).pow(exponent)

    coupling = u.unsqueeze(-1) * kernel * v.unsqueeze(-2)
    source_marginal = coupling.sum(dim=-1)
    target_marginal = coupling.sum(dim=-2)
    transport = torch.sum(coupling * cost, dim=(-2, -1))
    marginal = float(mass_penalty) * (
        _generalized_kl(source_marginal, a_safe).sum(dim=-1)
        + _generalized_kl(target_marginal, b_safe).sum(dim=-1)
    )
    return transport + marginal


def _operator_soft_min(energy: torch.Tensor, temperature: float) -> torch.Tensor:
    """Uniform-prior soft minimum that equals E when all candidates equal E."""

    tau = max(float(temperature), 1e-6)
    count = energy.shape[1]
    return -tau * (
        torch.logsumexp(-energy / tau, dim=1) - math.log(max(count, 1))
    )


def conditional_set_free_energy(
    source_energy: torch.Tensor,
    held_out_energy: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Negative log posterior-predictive mass of one held-out constraint.

    For finite inverse candidates h this is

      -tau log [sum_h exp(-(E_-j(h)+R_j(h))/tau)
                / sum_h exp(-E_-j(h)/tau)].

    It is zero when every source-feasible candidate also explains the held-out
    link, positive otherwise, and never identifies a single-link null-space
    coordinate by forcing it to equal the full-link inverse.
    """

    if source_energy.shape != held_out_energy.shape:
        raise ValueError("source and held-out candidate energies must match.")
    tau = max(float(temperature), 1e-6)
    log_source = torch.logsumexp(-source_energy / tau, dim=1)
    log_joint = torch.logsumexp(
        -(source_energy + held_out_energy) / tau, dim=1
    )
    return (tau * (log_source - log_joint)).clamp_min(0.0)


def full_link_uot_feasibility(
    model,
    output,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    geometry_mode: str = "correct",
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    speed_scale_m_s: float = 1.0,
    entropy: float = 0.08,
    mass_penalty: float = 0.35,
    iterations: int = 12,
    radius_floor: float = 0.0,
    operator_temperature: float = 0.05,
) -> UOTFeasibilityResult:
    """Test whether one shared M6 measure explains all synchronized links."""

    if output.motion_activity is None:
        raise RuntimeError(
            "UOT feasibility requires the carrier-split activity in POMOutput."
        )
    rx_coords = model.rx_coord_table[pair_ids]
    if geometry_mode == "receiver_mirror":
        rx_coords = 2.0 * model.tx_coord.to(rx_coords) - rx_coords
    elif geometry_mode == "receiver_permutation":
        rx_coords = torch.roll(rx_coords, shifts=1, dims=1)
    elif geometry_mode == "receiver_id_shift":
        table_size = model.rx_coord_table.shape[0] - 1
        shifted_ids = ((pair_ids - 1 + 2) % table_size) + 1
        rx_coords = model.rx_coord_table[shifted_ids]
    elif geometry_mode == "receiver_rotation_90":
        relative = rx_coords - model.tx_coord.to(rx_coords)
        rx_coords = model.tx_coord.to(rx_coords) + torch.stack(
            (-relative[..., 1], relative[..., 0]), dim=-1
        )
    elif geometry_mode == "receiver_collapse":
        rx_coords = rx_coords[:, :1].expand_as(rx_coords)
    elif geometry_mode != "correct":
        raise ValueError(
            "geometry_mode must be correct, receiver_mirror, "
            "receiver_permutation, receiver_id_shift, receiver_rotation_90 "
            "or receiver_collapse."
        )
    q_vectors = model._projection_vectors(
        output.positions, output.orientations, rx_coords
    ).float()
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    ).float()
    dynamic_weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    ).float()
    activity = output.motion_activity.float()
    source_mass = activity.unsqueeze(-1) * dynamic_weights
    projected_speed = float(model.wavelength_m) * torch.einsum(
        "bhnc,bhtkc->bhntk", q_vectors, velocities
    )

    target = model._target_dfs_distribution(dfs)
    observation = dfs_to_signed_velocity_observation(
        target,
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
        mass_penalty=mass_penalty,
        radius_floor=radius_floor,
    )
    raw = semi_discrete_uot_work(
        source_mass[:, :, None].expand_as(projected_speed),
        projected_speed,
        observation.centre,
        observation.speed_bins_m_s,
        speed_scale_m_s=speed_scale_m_s,
        entropy=entropy,
        mass_penalty=mass_penalty,
        iterations=iterations,
    )
    radius = observation.radius[:, None]
    violation = (raw - radius).clamp_min(0.0)
    if link_mask is None:
        active_links = torch.ones_like(pair_ids, dtype=violation.dtype)
    else:
        active_links = link_mask.to(violation)
    active = active_links[:, None, :, None]
    denominator = active.sum(dim=(2, 3)).clamp_min(1.0) * violation.shape[-1]
    candidate_energy = (active * violation.square()).sum(dim=(2, 3)) / denominator
    per_sample = _operator_soft_min(candidate_energy, operator_temperature)
    feasible = ((violation <= 1e-7).to(violation) * active).sum(dim=(2, 3))
    feasible = feasible / denominator
    return UOTFeasibilityResult(
        loss=per_sample.mean(),
        candidate_energy=candidate_energy,
        raw_transport=raw,
        violation=violation,
        ambiguity_radius=radius,
        feasible_fraction=feasible,
    )


def set_predictive_loo_uot_feasibility(
    model,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    speed_scale_m_s: float = 1.0,
    entropy: float = 0.08,
    mass_penalty: float = 0.35,
    iterations: int = 12,
    radius_floor: float = 0.0,
    conditional_temperature: float = 0.05,
) -> UOTSetPredictiveResult:
    """Predict each held-out UOT set from the N-1 physical solution set.

    Every fold was inferred from N-1 synchronized links.  We evaluate all its
    hidden-operator candidates on those source links and on the held-out link.
    Source energies define a Gibbs approximation to the identified set; the
    conditional free-energy increment is the proper set-valued predictive
    loss.  No candidate index, latent XY coordinate or full-link atom is used
    as a teacher.
    """

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return UOTSetPredictiveResult(zero, empty, empty, empty)
    num_links = pair_ids.shape[1]
    if len(folds) != num_links:
        raise ValueError("one LOO fold is required for every synchronized link.")
    fold_losses = []
    source_energies = []
    held_out_energies = []
    for held_out, fold in enumerate(folds):
        result = full_link_uot_feasibility(
            model,
            fold,
            dfs,
            pair_ids,
            geometry_mode="correct",
            background_quantiles=background_quantiles,
            speed_scale_m_s=speed_scale_m_s,
            entropy=entropy,
            mass_penalty=mass_penalty,
            iterations=iterations,
            radius_floor=radius_floor,
            operator_temperature=conditional_temperature,
        )
        squared = result.violation.square()
        held = squared[:, :, held_out].mean(dim=-1)
        source_mask = torch.ones(
            num_links, device=squared.device, dtype=squared.dtype
        )
        source_mask[held_out] = 0.0
        source = (
            squared * source_mask.view(1, 1, num_links, 1)
        ).sum(dim=(2, 3)) / max((num_links - 1) * squared.shape[-1], 1)
        conditional = conditional_set_free_energy(
            source, held, conditional_temperature
        )
        fold_losses.append(conditional)
        source_energies.append(source)
        held_out_energies.append(held)
    per_fold = torch.stack(fold_losses, dim=1)
    return UOTSetPredictiveResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=torch.stack(source_energies, dim=1),
        held_out_energy=torch.stack(held_out_energies, dim=1),
    )
