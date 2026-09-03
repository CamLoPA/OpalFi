"""Deterministic dominant-motion ridge measure for noisy WiFi DFS.

The full Doppler spectrum is an observation corrupted by persistent
zero-Doppler clutter, multipath texture and isolated interference.  This
module therefore extracts a *partial physical observation*: a rest mass and
at most two temporally coherent signed Doppler ridges.  It never uses gesture
labels and has no trainable parameters.

The returned distribution is deliberately compatible with the projected
spiked-Gaussian motion atom: a narrow rest component plus a two-component
moving Gaussian mixture.  Confidence is low when neither coherent motion nor
a concentrated zero-Doppler rest observation is present.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DopplerRidgeMeasure:
    distribution: torch.Tensor
    frame_confidence: torch.Tensor
    activity: torch.Tensor
    centers_hz: torch.Tensor
    widths_hz: torch.Tensor
    branch_mass: torch.Tensor
    branch_confidence: torch.Tensor
    coherent_foreground: torch.Tensor


def _local_frequency_support(
    values: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    if radius <= 0:
        return values
    shape = values.shape
    return F.max_pool1d(
        values.reshape(-1, 1, shape[-1]),
        kernel_size=2 * radius + 1,
        stride=1,
        padding=radius,
    ).reshape(shape)


def _continuous_path(
    emission: torch.Tensor,
    *,
    transition_radius: int,
    transition_penalty: float,
) -> torch.Tensor:
    """Maximum-evidence path with a bounded random-walk transition.

    ``emission`` has shape ``(S,T,F)``.  The hard path is used only to build
    a frozen target observation, so no gradient or learned correction is
    hidden in this operation.
    """
    sequences, steps, bins = emission.shape
    radius = max(1, min(int(transition_radius), bins - 1))
    offsets = torch.arange(
        -radius,
        radius + 1,
        device=emission.device,
    )
    frequency_index = torch.arange(bins, device=emission.device)
    predecessor = frequency_index[:, None] + offsets[None, :]
    valid = (predecessor >= 0) & (predecessor < bins)
    predecessor = predecessor.clamp(0, bins - 1)
    transition_cost = (
        float(transition_penalty)
        * (offsets.float() / max(float(radius), 1.0)).square()
    )

    log_emission = emission.clamp_min(1e-10).log()
    score = log_emission[:, 0]
    choices: list[torch.Tensor] = []
    for time_index in range(1, steps):
        candidate = score[:, predecessor]
        candidate = candidate - transition_cost.view(1, 1, -1)
        candidate = candidate.masked_fill(~valid.view(1, bins, -1), -1e9)
        best_score, best_choice = candidate.max(dim=-1)
        score = best_score + log_emission[:, time_index]
        choices.append(best_choice)

    path = torch.empty(
        sequences,
        steps,
        dtype=torch.long,
        device=emission.device,
    )
    current = score.argmax(dim=-1)
    path[:, -1] = current
    for time_index in range(steps - 1, 0, -1):
        choice = choices[time_index - 1].gather(
            1, current.unsqueeze(-1)
        ).squeeze(-1)
        current = (current + offsets[choice]).clamp(0, bins - 1)
        path[:, time_index - 1] = current
    return path


def _weighted_curvature_smoother(
    observations: torch.Tensor,
    confidence: torch.Tensor,
    smoothness: float,
) -> torch.Tensor:
    """Whittaker/MAP smoother with heteroscedastic observations."""
    steps = observations.shape[-2]
    if steps < 3 or smoothness <= 0.0:
        return observations
    difference = torch.zeros(
        steps - 2,
        steps,
        device=observations.device,
        dtype=observations.dtype,
    )
    index = torch.arange(steps - 2, device=observations.device)
    difference[index, index] = 1.0
    difference[index, index + 1] = -2.0
    difference[index, index + 2] = 1.0
    curvature = difference.T @ difference

    # (..., T, K) -> (..., K, T), then solve every branch independently.
    values = observations.transpose(-1, -2)
    weights = confidence.transpose(-1, -2).clamp_min(0.0)
    normal = (
        torch.diag_embed(weights + 1e-4)
        + float(smoothness) * curvature
    )
    smoothed = torch.linalg.solve(
        normal.float(),
        (weights * values).unsqueeze(-1).float(),
    ).squeeze(-1).to(observations.dtype)
    return smoothed.transpose(-1, -2)


@torch.no_grad()
def extract_doppler_ridge_measure(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
    ridge_smoothness: float = 4.0,
    transition_penalty: float = 0.35,
    local_width_bins: float = 3.0,
) -> DopplerRidgeMeasure:
    """Extract a rest-plus-two-ridge sub-observation from normalized DFS.

    Parameters are signal-resolution quantities, not learned gesture rules.
    The final two axes of ``distribution`` must be time and frequency.
    """
    if distribution.ndim < 2:
        raise ValueError("distribution must have time and frequency axes")
    if frequencies_hz.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional")
    if distribution.shape[-1] != frequencies_hz.numel():
        raise ValueError("frequency axis does not match frequencies_hz")
    if not 0.0 <= foreground_quantile < 0.5:
        raise ValueError("foreground_quantile must lie in [0, 0.5)")
    if zero_sigma_hz <= 0.0 or static_cutoff_hz <= 0.0:
        raise ValueError("zero and cutoff frequencies must be positive")

    original_dtype = distribution.dtype
    values = distribution.float().clamp_min(0.0)
    values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(values).float()
    leading_shape = values.shape[:-2]
    steps, bins = values.shape[-2:]
    flattened = values.reshape(-1, steps, bins)
    sequences = flattened.shape[0]

    # Persistent frequency response is a nuisance quotient.  Estimating it
    # over the whole event is more robust than assuming that the first frame
    # is static and avoids converting boundary interference into a motion
    # label.
    temporal_background = torch.quantile(
        flattened,
        q=float(foreground_quantile),
        dim=-2,
        keepdim=True,
    )
    residual = (flattened - temporal_background).clamp_min(0.0)

    # Remove the best non-negative zero-Doppler kernel from the *motion*
    # channel only.  The original spectrum remains available below to certify
    # projected rest.  Thus a large zero bin cannot hide an off-zero ridge,
    # but it is not incorrectly deleted from the observation altogether.
    zero_kernel = torch.softmax(
        -0.5 * (frequencies / float(zero_sigma_hz)).square(), dim=-1
    )
    coefficient = torch.sum(
        residual * zero_kernel.view(1, 1, bins), dim=-1, keepdim=True
    ) / zero_kernel.square().sum().clamp_min(1e-8)
    moving = (
        residual
        - coefficient.clamp_min(0.0) * zero_kernel.view(1, 1, bins)
    ).clamp_min(0.0)
    spectral_floor = torch.quantile(
        moving,
        q=float(foreground_quantile),
        dim=-1,
        keepdim=True,
    )
    moving = (moving - spectral_floor).clamp_min(0.0)

    previous = torch.cat((moving[:, :1], moving[:, :-1]), dim=1)
    following = torch.cat((moving[:, 1:], moving[:, -1:]), dim=1)
    previous = _local_frequency_support(previous, coherence_radius_bins)
    following = _local_frequency_support(following, coherence_radius_bins)
    witness = torch.sqrt((previous * following).clamp_min(0.0))
    if steps > 1:
        witness[:, 0] = following[:, 0]
        witness[:, -1] = previous[:, -1]
    coherent = torch.minimum(moving, witness)

    # Near-zero content is handled by the rest component; this soft gate only
    # prevents the moving path from spending all its mass on residual static
    # leakage.  It does not alter the original DFS or impose a motion state.
    moving_gate = 1.0 - torch.exp(
        -0.5 * (frequencies.abs() / float(static_cutoff_hz)).pow(4)
    )
    coherent = coherent * moving_gate.view(1, 1, bins)

    transition_radius = max(2 * int(coherence_radius_bins), 4)
    emission = coherent / coherent.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    first_path = _continuous_path(
        emission,
        transition_radius=transition_radius,
        transition_penalty=transition_penalty,
    )
    bin_axis = torch.arange(bins, device=values.device).float()
    separation = bin_axis.view(1, 1, bins) - first_path.unsqueeze(-1).float()
    # Exclude the complete local mode rather than only its peak bin.  Without
    # this wider exclusion a broad first ridge is rediscovered as the second
    # component and true counter-motion is missed.
    suppression_sigma = max(2.0 * float(local_width_bins), 2.0)
    second_source = coherent * (
        1.0 - torch.exp(-0.5 * (separation / suppression_sigma).square())
    )
    residual_emission = second_source / second_source.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    second_path = _continuous_path(
        residual_emission,
        transition_radius=transition_radius,
        transition_penalty=transition_penalty,
    )
    paths = torch.stack((first_path, second_path), dim=-1)

    local_distance = (
        bin_axis.view(1, 1, 1, bins) - paths.unsqueeze(-1).float()
    )
    local_kernel = torch.exp(
        -0.5 * (local_distance / max(float(local_width_bins), 1.0)).square()
    )
    # The second component is measured on the residual left after suppressing
    # the dominant mode.  Reusing the original foreground for both branches
    # double-counts a single broad ridge and falsely turns it into two bodies.
    branch_source = torch.stack((coherent, second_source), dim=-2)
    local_measure = branch_source * local_kernel
    branch_mass = local_measure.sum(dim=-1)
    raw_centers = (
        torch.sum(
            local_measure * frequencies.view(1, 1, 1, bins), dim=-1
        )
        / local_measure.sum(dim=-1).clamp_min(1e-8)
    )

    # One common scale prevents the second path from promoting its own noise
    # to unit confidence.  It is naturally retained for Clap only when it has
    # non-negligible coherent mass relative to the dominant path.
    mass_scale = torch.quantile(
        branch_mass.sum(dim=-1).detach(), 0.90, dim=-1, keepdim=True
    ).clamp_min(1e-8)
    branch_confidence = (
        branch_mass / mass_scale.unsqueeze(-1)
    ).clamp(0.0, 1.0)
    centers = _weighted_curvature_smoother(
        raw_centers,
        branch_confidence,
        ridge_smoothness,
    )

    centered_frequency = (
        frequencies.view(1, 1, 1, bins) - centers.unsqueeze(-1)
    )
    centered_kernel = torch.exp(
        -0.5
        * (
            centered_frequency
            / max(
                float(local_width_bins)
                * float((frequencies[1] - frequencies[0]).abs()),
                1e-3,
            )
        ).square()
    )
    centered_measure = branch_source * centered_kernel
    centered_mass = centered_measure.sum(dim=-1)
    variance = (
        torch.sum(
            centered_measure
            * centered_frequency.square(),
            dim=-1,
        )
        / centered_measure.sum(dim=-1).clamp_min(1e-8)
    )
    bin_width_hz = float((frequencies[1] - frequencies[0]).abs())
    widths = variance.clamp_min(bin_width_hz**2).sqrt().clamp_max(
        max(8.0 * bin_width_hz, bin_width_hz)
    )

    total_motion_mass = centered_mass.sum(dim=-1)
    quiet = torch.quantile(
        total_motion_mass.detach(), 0.20, dim=-1, keepdim=True
    )
    active = torch.quantile(
        total_motion_mass.detach(), 0.90, dim=-1, keepdim=True
    )
    activity = (
        (total_motion_mass - quiet)
        / (active - quiet).clamp_min(1e-8)
    ).clamp(0.0, 1.0)
    component_weight = centered_mass / total_motion_mass.unsqueeze(
        -1
    ).clamp_min(1e-8)

    frequency_grid = frequencies.view(1, 1, 1, bins)
    component_logits = -0.5 * (
        (frequency_grid - centers.unsqueeze(-1))
        / widths.unsqueeze(-1).clamp_min(bin_width_hz)
    ).square()
    components = torch.softmax(component_logits, dim=-1)
    dynamic = torch.sum(
        components * component_weight.unsqueeze(-1), dim=-2
    )
    static = zero_kernel.view(1, 1, bins)
    ridge_distribution = (
        (1.0 - activity).unsqueeze(-1) * static
        + activity.unsqueeze(-1) * dynamic
    )
    ridge_distribution = ridge_distribution / ridge_distribution.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    central_mask = (frequencies.abs() <= float(static_cutoff_hz)).float()
    central_concentration = torch.sum(
        flattened * central_mask.view(1, 1, bins), dim=-1
    )
    captured = centered_mass.sum(dim=-1) / coherent.sum(
        dim=-1
    ).clamp_min(1e-8)
    motion_confidence = activity * captured.clamp(0.0, 1.0)
    rest_confidence = (1.0 - activity) * central_concentration.clamp(0.0, 1.0)
    frame_confidence = torch.maximum(
        motion_confidence, rest_confidence
    ).clamp(0.0, 1.0)

    def restore(tensor: torch.Tensor, *tail: int) -> torch.Tensor:
        return tensor.reshape(*leading_shape, *tail).to(original_dtype)

    return DopplerRidgeMeasure(
        distribution=restore(ridge_distribution, steps, bins),
        frame_confidence=restore(frame_confidence, steps),
        activity=restore(activity, steps),
        centers_hz=restore(centers, steps, 2),
        widths_hz=restore(widths, steps, 2),
        branch_mass=restore(centered_mass, steps, 2),
        branch_confidence=restore(branch_confidence, steps, 2),
        coherent_foreground=restore(coherent, steps, bins),
    )
