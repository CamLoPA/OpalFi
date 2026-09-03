"""Track-before-detect posterior for weak WiFi Doppler motion evidence.

Unlike a ridge smoother, this model never assumes that a motion curve exists
at every time.  Each track has an explicit null state and a bank of signed
Doppler states.  Forward-backward inference integrates weak but dynamically
consistent evidence over time, while isolated bright interference is not
enough to create a trajectory.  The output is a posterior band, not a forced
sinusoidal line.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DopplerTBDMeasure:
    distribution: torch.Tensor
    frame_confidence: torch.Tensor
    activity: torch.Tensor
    track_activity: torch.Tensor
    track_posterior: torch.Tensor
    centers_hz: torch.Tensor
    widths_hz: torch.Tensor
    coherent_foreground: torch.Tensor
    motion_log_bayes: torch.Tensor


def _local_support(values: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return values
    shape = values.shape
    return F.max_pool1d(
        values.reshape(-1, 1, shape[-1]),
        kernel_size=2 * radius + 1,
        stride=1,
        padding=radius,
    ).reshape(shape)


def _normalise_log_state(
    null: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    normaliser = torch.logsumexp(
        torch.cat((null.unsqueeze(-1), active), dim=-1),
        dim=-1,
    )
    return null - normaliser, active - normaliser.unsqueeze(-1)


def _mixture_log_bayes(
    observation: torch.Tensor,
    background: torch.Tensor,
    motion_kernels: torch.Tensor,
    amplitudes: torch.Tensor,
    *,
    effective_count: float,
    complexity_penalty: float,
) -> torch.Tensor:
    """GLR evidence for ``background + signed moving component``.

    The unknown reflected-motion strength is profiled over a small fixed grid.
    Consequently a broad/noisy frame does not become a track merely because
    it contains energy: a candidate velocity must improve the static model
    enough to pay a one-parameter complexity penalty.
    """
    baseline_log = background.clamp_min(1e-8).log()
    baseline_fit = torch.einsum("stf,sf->st", observation, baseline_log)
    mixture = (
        (1.0 - amplitudes.view(1, -1, 1, 1))
        * background[:, None, None, :]
        + amplitudes.view(1, -1, 1, 1)
        * motion_kernels[None, None, :, :]
    )
    candidate_fit = torch.einsum(
        "stf,sajf->staj", observation, mixture.clamp_min(1e-8).log()
    )
    improvement = candidate_fit.max(dim=-2).values - baseline_fit.unsqueeze(-1)
    return (
        max(float(effective_count), 1.0) * improvement
        - float(complexity_penalty)
    )


def _forward_backward_track(
    active_emission: torch.Tensor,
    null_emission: torch.Tensor,
    *,
    transition_radius: int,
    transition_sigma_bins: float,
    birth_probability: float,
    death_probability: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Posterior over null and frequency states for shape ``(S,T,F)``."""
    sequences, steps, bins = active_emission.shape
    radius = max(1, min(int(transition_radius), bins - 1))
    offsets = torch.arange(-radius, radius + 1, device=active_emission.device)
    log_kernel = -0.5 * (
        offsets.float() / max(float(transition_sigma_bins), 1e-3)
    ).square()
    log_kernel = log_kernel - torch.logsumexp(log_kernel, dim=0)
    frequency_index = torch.arange(bins, device=active_emission.device)
    predecessor = frequency_index[:, None] + offsets[None, :]
    successor = frequency_index[:, None] + offsets[None, :]
    pred_valid = (predecessor >= 0) & (predecessor < bins)
    succ_valid = (successor >= 0) & (successor < bins)
    predecessor = predecessor.clamp(0, bins - 1)
    successor = successor.clamp(0, bins - 1)

    birth = min(max(float(birth_probability), 1e-5), 1.0 - 1e-5)
    death = min(max(float(death_probability), 1e-5), 1.0 - 1e-5)
    log_birth = active_emission.new_tensor(birth).log()
    log_null_stay = active_emission.new_tensor(1.0 - birth).log()
    log_death = active_emission.new_tensor(death).log()
    log_active_stay = active_emission.new_tensor(1.0 - death).log()
    log_uniform_frequency = active_emission.new_tensor(float(bins)).log()

    initial_activity = active_emission.new_tensor(0.20)
    alpha_null = (1.0 - initial_activity).log() + null_emission[:, 0]
    alpha_active = (
        initial_activity.log()
        - log_uniform_frequency
        + active_emission[:, 0]
    )
    alpha_null, alpha_active = _normalise_log_state(
        alpha_null, alpha_active
    )
    alpha_null_history = [alpha_null]
    alpha_active_history = [alpha_active]
    for time_index in range(1, steps):
        candidates = alpha_active[:, predecessor] + log_kernel.view(
            1, 1, -1
        )
        candidates = candidates.masked_fill(
            ~pred_valid.view(1, bins, -1), -1e9
        )
        from_active = (
            torch.logsumexp(candidates, dim=-1) + log_active_stay
        )
        from_null = alpha_null[:, None] + log_birth - log_uniform_frequency
        next_active = active_emission[:, time_index] + torch.logaddexp(
            from_active, from_null
        )
        next_null = null_emission[:, time_index] + torch.logaddexp(
            alpha_null + log_null_stay,
            torch.logsumexp(alpha_active, dim=-1) + log_death,
        )
        alpha_null, alpha_active = _normalise_log_state(
            next_null, next_active
        )
        alpha_null_history.append(alpha_null)
        alpha_active_history.append(alpha_active)

    beta_null = torch.zeros(sequences, device=active_emission.device)
    beta_active = torch.zeros(
        sequences, bins, device=active_emission.device
    )
    beta_null_history = [beta_null]
    beta_active_history = [beta_active]
    for time_index in range(steps - 2, -1, -1):
        next_active_value = (
            active_emission[:, time_index + 1] + beta_active
        )
        successors = next_active_value[:, successor] + log_kernel.view(
            1, 1, -1
        )
        successors = successors.masked_fill(
            ~succ_valid.view(1, bins, -1), -1e9
        )
        active_to_active = (
            torch.logsumexp(successors, dim=-1) + log_active_stay
        )
        active_to_null = (
            null_emission[:, time_index + 1, None]
            + beta_null[:, None]
            + log_death
        )
        previous_active = torch.logaddexp(
            active_to_active, active_to_null
        )
        null_to_active = (
            torch.logsumexp(next_active_value, dim=-1)
            + log_birth
            - log_uniform_frequency
        )
        null_to_null = (
            null_emission[:, time_index + 1]
            + beta_null
            + log_null_stay
        )
        previous_null = torch.logaddexp(null_to_null, null_to_active)
        beta_null, beta_active = _normalise_log_state(
            previous_null, previous_active
        )
        beta_null_history.append(beta_null)
        beta_active_history.append(beta_active)
    beta_null_history.reverse()
    beta_active_history.reverse()

    log_null = torch.stack(alpha_null_history, dim=1) + torch.stack(
        beta_null_history, dim=1
    )
    log_active = torch.stack(alpha_active_history, dim=1) + torch.stack(
        beta_active_history, dim=1
    )
    log_null, log_active = _normalise_log_state(log_null, log_active)
    null_probability = log_null.exp()
    active_posterior = log_active.exp()
    activity = 1.0 - null_probability
    conditional = active_posterior / activity.unsqueeze(-1).clamp_min(1e-8)
    return activity, conditional, null_probability


@torch.no_grad()
def extract_doppler_tbd_measure(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
    transition_radius_bins: int = 10,
    transition_sigma_bins: float = 3.5,
    birth_probability: float = 0.08,
    death_probability: float = 0.10,
    motion_sigma_hz: float = 2.0,
    effective_count: float = 24.0,
    complexity_penalty: float | None = None,
) -> DopplerTBDMeasure:
    """Return a null-aware two-track posterior from a normalized DFS.

    Each candidate state is tested against a frozen static-background model.
    The state emission is a generalized likelihood ratio for adding one
    signed Doppler component with unknown non-negative strength.  Track
    existence is therefore supported only by an explanatory improvement over
    rest, rather than by the visual smoothness of an arbitrary path.
    """
    if distribution.ndim < 2:
        raise ValueError("distribution must have time and frequency axes")
    if distribution.shape[-1] != frequencies_hz.numel():
        raise ValueError("frequency axis does not match frequencies_hz")

    values = distribution.float().clamp_min(0.0)
    values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(values).float()
    leading_shape = values.shape[:-2]
    steps, bins = values.shape[-2:]
    flattened = values.reshape(-1, steps, bins)
    sequences = flattened.shape[0]

    temporal_background = torch.quantile(
        flattened,
        q=float(foreground_quantile),
        dim=-2,
        keepdim=False,
    )
    zero_kernel = torch.softmax(
        -0.5 * (frequencies / max(float(zero_sigma_hz), 1e-6)).square(),
        dim=-1,
    )
    uniform = torch.full_like(zero_kernel, 1.0 / float(bins))
    # A small Dirichlet floor prevents zero-valued image bins from producing
    # infinite likelihood ratios.  The zero kernel represents the physically
    # explicit rest hypothesis; it is not learned from gesture labels.
    background = (
        0.82 * temporal_background
        + 0.13 * zero_kernel.view(1, bins)
        + 0.05 * uniform.view(1, bins)
    )
    background = background / background.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    residual = (flattened - background[:, None, :]).clamp_min(0.0)
    spectral_floor = torch.quantile(
        residual, q=float(foreground_quantile), dim=-1, keepdim=True
    )
    moving = (residual - spectral_floor).clamp_min(0.0)

    previous = torch.cat((moving[:, :1], moving[:, :-1]), dim=1)
    following = torch.cat((moving[:, 1:], moving[:, -1:]), dim=1)
    neighbour_support = torch.sqrt(
        (
            _local_support(previous, coherence_radius_bins)
            * _local_support(following, coherence_radius_bins)
        ).clamp_min(0.0)
    )
    if steps > 1:
        neighbour_support[:, 0] = _local_support(
            following[:, 0], coherence_radius_bins
        )
        neighbour_support[:, -1] = _local_support(
            previous[:, -1], coherence_radius_bins
        )
    coherent = torch.sqrt((moving * neighbour_support).clamp_min(0.0))
    moving_gate = 1.0 - torch.exp(
        -0.5
        * (
            frequencies.abs() / max(float(static_cutoff_hz), 1e-6)
        ).pow(4)
    )
    coherent = coherent * moving_gate.view(1, 1, bins)

    frequency_delta = frequencies[:, None] - frequencies[None, :]
    motion_kernels = torch.softmax(
        -0.5
        * (frequency_delta / max(float(motion_sigma_hz), 1e-6)).square(),
        dim=-1,
    )
    amplitudes = flattened.new_tensor((0.025, 0.05, 0.10, 0.20, 0.35))
    null_emission = torch.zeros(
        sequences, steps, device=flattened.device, dtype=flattened.dtype
    )

    if complexity_penalty is None:
        # One profiled non-negative mixture-strength parameter.  The Doppler
        # state itself is already charged through the HMM's uniform birth
        # prior, so counting it again here would suppress faint tracks twice.
        complexity_penalty = 0.5 * math.log(max(float(effective_count), 2.0))

    activities = []
    conditionals = []
    log_bayes_history = []
    # Only evidence that has support in neighbouring frames is permitted to
    # enter the track likelihood.  This is track-before-detect accumulation:
    # a faint repeatable component survives, whereas a single bright block is
    # not treated as a motion state merely because its amplitude is large.
    current_observation = background[:, None, :] + coherent
    current_observation = current_observation / current_observation.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    current_coherent = coherent
    for track_index in range(2):
        active_emission = _mixture_log_bayes(
            current_observation,
            background,
            motion_kernels,
            amplitudes,
            effective_count=effective_count,
            complexity_penalty=complexity_penalty,
        )
        # The rest neighbourhood is represented by the null state, not by an
        # active velocity at approximately zero.
        active_emission = active_emission.masked_fill(
            frequencies.abs().view(1, 1, bins) <= float(static_cutoff_hz),
            -1e4,
        )
        activity, conditional, _ = _forward_backward_track(
            active_emission,
            null_emission,
            transition_radius=transition_radius_bins,
            transition_sigma_bins=transition_sigma_bins,
            birth_probability=birth_probability,
            death_probability=death_probability,
        )
        activities.append(activity)
        conditionals.append(conditional)
        log_bayes_history.append(active_emission.max(dim=-1).values)
        coverage = F.max_pool1d(
            conditional.reshape(-1, 1, bins),
            kernel_size=2 * coherence_radius_bins + 1,
            stride=1,
            padding=coherence_radius_bins,
        ).reshape(sequences, steps, bins)
        # Conditional posterior coverage identifies which signed component
        # has already been explained.  Multiplying by existence probability
        # leaves a strong first component in the residual and makes the
        # second tracker rediscover it; coverage alone is safe because null
        # frames contain negligible coherent residual to remove.
        explained = (
            coverage
            / coverage.amax(dim=-1, keepdim=True).clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        current_coherent = current_coherent * (
            1.0 - explained
        ).clamp(0.0, 1.0)
        # Explain away only the positive motion residual.  The static template
        # is retained exactly, so the second component cannot be created by a
        # renormalisation artefact after removing the first.
        remaining_residual = coherent * (1.0 - explained)
        current_observation = background[:, None, :] + remaining_residual
        current_observation = current_observation / current_observation.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)

    track_activity = torch.stack(activities, dim=-1)
    track_conditional = torch.stack(conditionals, dim=-2)
    unconditional_tracks = (
        track_activity.unsqueeze(-1) * track_conditional
    )
    any_activity = 1.0 - torch.prod(1.0 - track_activity, dim=-1)
    mixture_weights = track_activity / track_activity.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    moving_distribution = torch.sum(
        mixture_weights.unsqueeze(-1) * track_conditional, dim=-2
    )
    output_distribution = (
        (1.0 - any_activity).unsqueeze(-1)
        * zero_kernel.view(1, 1, bins)
        + any_activity.unsqueeze(-1) * moving_distribution
    )
    output_distribution = output_distribution / output_distribution.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    centers = torch.sum(
        track_conditional * frequencies.view(1, 1, 1, bins), dim=-1
    )
    variance = torch.sum(
        track_conditional
        * (
            frequencies.view(1, 1, 1, bins) - centers.unsqueeze(-1)
        ).square(),
        dim=-1,
    )
    widths = variance.clamp_min(
        float((frequencies[1] - frequencies[0]).abs()) ** 2
    ).sqrt()
    rest_probability = torch.prod(1.0 - track_activity, dim=-1)
    conditional_entropy = -(
        track_conditional.clamp_min(1e-10)
        * track_conditional.clamp_min(1e-10).log()
    ).sum(dim=-1) / max(float(torch.log(torch.tensor(bins)).item()), 1.0)
    track_confidence = track_activity * (1.0 - conditional_entropy)
    confidence = torch.maximum(
        rest_probability,
        track_confidence.max(dim=-1).values,
    )
    motion_log_bayes = torch.stack(log_bayes_history, dim=-1)

    def restore(tensor: torch.Tensor, suffix: tuple[int, ...]) -> torch.Tensor:
        return tensor.reshape(*leading_shape, *suffix).to(distribution.dtype)

    return DopplerTBDMeasure(
        distribution=restore(output_distribution, (steps, bins)),
        frame_confidence=restore(confidence, (steps,)),
        activity=restore(any_activity, (steps,)),
        track_activity=restore(track_activity, (steps, 2)),
        track_posterior=restore(unconditional_tracks, (steps, 2, bins)),
        centers_hz=restore(centers, (steps, 2)),
        widths_hz=restore(widths, (steps, 2)),
        coherent_foreground=restore(coherent, (steps, bins)),
        motion_log_bayes=restore(motion_log_bayes, (steps, 2)),
    )
