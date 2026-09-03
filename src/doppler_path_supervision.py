"""Offline continuous-Doppler-path targets and sequence-level supervision.

The DFS is an imperfect observation of motion, not an image reconstruction
target.  This module consequently separates two operations that must not be
mixed in the training loop:

1. ``build_doppler_path_target`` is a frozen, label-free preprocessing step.
   It is intended to run once per stored DFS link and to be cached.
2. ``continuous_path_assignment_error`` compares projected latent motion to
   the cached paths.  It never runs a GLRT, HMM, ridge detector or smoother.

The assignment between the two predicted SGMM branches and the two observed
paths is fixed for the complete event.  A model can therefore not lower the
loss by explaining unrelated DFS pixels with a different branch at every
time step.  First differences are matched as well as signed frequency, so a
set of isolated frame-wise hits is not equivalent to a continuous motion
trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .doppler_ridge_measure import extract_doppler_ridge_measure
from .doppler_tbd_measure import extract_doppler_tbd_measure


# Packed target fields.  A tensor representation keeps DataLoader collation
# cheap and makes the offline artifact independent of Python dataclasses.
PATH_CENTER_HZ = 0
PATH_WIDTH_HZ = 1
PATH_CONFIDENCE = 2
PATH_MASS_FRACTION = 3
PATH_REST_CONFIDENCE = 4
PATH_TARGET_FIELDS = 5


@dataclass(frozen=True)
class PathLossDiagnostics:
    position: torch.Tensor
    velocity_change: torch.Tensor
    width: torch.Tensor
    mass: torch.Tensor
    occupancy: torch.Tensor
    rest: torch.Tensor
    assignment: torch.Tensor


@torch.no_grad()
def build_doppler_path_target(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
    ridge_smoothness: float = 0.25,
    confidence_smoothing_radius: int = 2,
) -> torch.Tensor:
    """Build a cacheable two-path target from a normalized DFS sequence.

    ``distribution`` ends in ``(time, frequency)``.  The returned tensor ends
    in ``(time, path=2, field=5)``.  This function deliberately wraps the
    current deterministic connected-ridge planner, but no part of that
    planner is needed after the target has been serialized.

    A modest smoother is used only to remove bin-scale staircase artefacts.
    It is not a sinusoidal or gesture-class prior and does not prescribe a
    trajectory shape.
    """
    observation = extract_doppler_ridge_measure(
        distribution,
        frequencies_hz,
        zero_sigma_hz=zero_sigma_hz,
        static_cutoff_hz=static_cutoff_hz,
        foreground_quantile=foreground_quantile,
        coherence_radius_bins=coherence_radius_bins,
        ridge_smoothness=ridge_smoothness,
    )
    branch_mass = observation.branch_mass.float().clamp_min(0.0)
    mass_fraction = branch_mass / branch_mass.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    motion_confidence = (
        observation.branch_confidence.float()
        * observation.frame_confidence.float().unsqueeze(-1)
        * observation.activity.float().unsqueeze(-1)
    ).clamp(0.0, 1.0)
    # The detector's frame evidence can briefly vanish inside one continuous
    # movement because the WiFi return is weak or crosses zero Doppler.  A
    # short, fixed, label-free triangular observation kernel integrates that
    # evidence over neighbouring frames.  This is not a motion-shape prior:
    # it cannot bridge a long rest interval and it never changes the planned
    # signed-frequency path.  It only prevents a physically continuous path
    # from becoming a collection of independent supervised pixels.
    radius = max(int(confidence_smoothing_radius), 0)
    if radius > 0 and motion_confidence.shape[-2] > 1:
        steps = motion_confidence.shape[-2]
        leading = motion_confidence.shape[:-2]
        branches = motion_confidence.shape[-1]
        offsets = torch.arange(
            -radius,
            radius + 1,
            device=motion_confidence.device,
            dtype=motion_confidence.dtype,
        )
        kernel = (radius + 1.0 - offsets.abs()).clamp_min(0.0)
        kernel = (kernel / kernel.sum()).view(1, 1, -1)
        sequences = motion_confidence.transpose(-1, -2).reshape(
            -1, 1, steps
        )
        sequences = F.pad(sequences, (radius, radius), mode="replicate")
        integrated = F.conv1d(sequences, kernel).reshape(
            *leading, branches, steps
        ).transpose(-1, -2)
        motion_confidence = torch.maximum(
            0.5 * motion_confidence,
            integrated,
        ).clamp(0.0, 1.0)
    rest_confidence = (
        (1.0 - observation.activity.float())
        * observation.frame_confidence.float()
    ).clamp(0.0, 1.0)
    rest_confidence = rest_confidence.unsqueeze(-1).expand_as(motion_confidence)
    return torch.stack(
        (
            observation.centers_hz.float(),
            observation.widths_hz.float(),
            motion_confidence,
            mass_fraction,
            rest_confidence,
        ),
        dim=-1,
    )


@torch.no_grad()
def build_doppler_projection_certificate(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
) -> torch.Tensor:
    """Build a null-aware *soft* projected-motion certificate.

    This target has the same compact ``(T, 2, 5)`` representation as the
    legacy hard-path cache, but its semantics are deliberately different:

    * a branch centre/width is a posterior credible tube, not a selected DFS
      ridge;
    * branch confidence is track-existence probability times posterior
      concentration;
    * rest is certified only when the explicit null posterior agrees with a
      narrow near-zero measured spectrum;
    * low-confidence frames abstain instead of being forced to motion or rest.

    Consequently the target is a set-valued certificate of the observable
    scalar projection ``q^T v``.  It is not a pseudo ground-truth 2-D body
    trajectory and it does not impose a gesture-shape prior.
    """
    observation = extract_doppler_tbd_measure(
        distribution,
        frequencies_hz,
        zero_sigma_hz=zero_sigma_hz,
        static_cutoff_hz=static_cutoff_hz,
        foreground_quantile=foreground_quantile,
        coherence_radius_bins=coherence_radius_bins,
    )
    track_activity = observation.track_activity.float().clamp(0.0, 1.0)
    track_posterior = observation.track_posterior.float().clamp_min(0.0)
    conditional = track_posterior / track_activity.unsqueeze(-1).clamp_min(1e-8)
    bins = conditional.shape[-1]
    entropy = -torch.sum(
        conditional.clamp_min(1e-10) * conditional.clamp_min(1e-10).log(),
        dim=-1,
    ) / max(float(torch.log(torch.tensor(bins)).item()), 1.0)
    concentration = (1.0 - entropy).clamp(0.0, 1.0)
    motion_confidence = (track_activity * concentration).clamp(0.0, 1.0)

    branch_mass = track_activity
    mass_fraction = branch_mass / branch_mass.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    values = distribution.float().clamp_min(0.0)
    values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(values).float()
    # A single weak link at zero Doppler is only a certificate for q^T v=0,
    # never for global body rest.  The downstream multi-link geometry decides
    # whether several such scalar certificates span the velocity plane.
    zero_band = (
        frequencies.abs() <= max(2.0 * float(static_cutoff_hz), 3.0)
    ).to(values)
    zero_concentration = torch.sum(values * zero_band, dim=-1)
    # Continuous ramp: diffuse/noisy frames abstain; a narrow zero spectrum
    # supplies strong projected-rest evidence without a hand-labelled state.
    zero_shape_confidence = (
        (zero_concentration - 0.35) / 0.45
    ).clamp(0.0, 1.0)
    null_probability = torch.prod(1.0 - track_activity, dim=-1)
    rest_confidence = (
        null_probability
        * zero_shape_confidence
        * observation.frame_confidence.float().clamp(0.0, 1.0)
    ).clamp(0.0, 1.0)
    rest_confidence = rest_confidence.unsqueeze(-1).expand_as(motion_confidence)

    return torch.stack(
        (
            observation.centers_hz.float(),
            observation.widths_hz.float(),
            motion_confidence,
            mass_fraction,
            rest_confidence,
        ),
        dim=-1,
    )


@torch.no_grad()
def build_doppler_posterior_measure_target(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
) -> torch.Tensor:
    """Cache the complete HMM posterior instead of a fitted ridge/tube.

    The output ends in ``(time, frequency + 3)``.  The first ``F`` values are
    the conditional signed moving-measure posterior.  The final entries are
    respectively moving evidence, projected-rest evidence and total physical
    reliability.  Keeping a distribution is essential: reducing a symmetric
    ``(+f, -f)`` posterior to its mean creates the spurious zero-Doppler
    solution that this target is designed to avoid.

    This remains a *projected* certificate.  A narrow zero posterior from one
    link certifies only ``q_n^T v ~= 0``; the downstream shared M6 measure and
    receiver geometry decide whether synchronized links imply body rest.
    """
    observation = extract_doppler_tbd_measure(
        distribution,
        frequencies_hz,
        zero_sigma_hz=zero_sigma_hz,
        static_cutoff_hz=static_cutoff_hz,
        foreground_quantile=foreground_quantile,
        coherence_radius_bins=coherence_radius_bins,
    )
    activity = observation.track_activity.float().clamp(0.0, 1.0)
    unconditional = observation.track_posterior.float().clamp_min(0.0)
    active_mass = activity.sum(dim=-1)
    moving_posterior = unconditional.sum(dim=-2) / active_mass.unsqueeze(
        -1
    ).clamp_min(1e-8)
    moving_posterior = moving_posterior / moving_posterior.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    bins = moving_posterior.shape[-1]
    entropy = -torch.sum(
        moving_posterior.clamp_min(1e-10)
        * moving_posterior.clamp_min(1e-10).log(),
        dim=-1,
    ) / max(float(torch.log(torch.tensor(bins)).item()), 1.0)
    concentration = (1.0 - entropy).clamp(0.0, 1.0)
    any_motion = 1.0 - torch.prod(1.0 - activity, dim=-1)
    moving_evidence = (any_motion * concentration).clamp(0.0, 1.0)

    values = distribution.float().clamp_min(0.0)
    values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(values).float()
    zero_band = (
        frequencies.abs() <= max(2.0 * float(static_cutoff_hz), 3.0)
    ).to(values)
    zero_concentration = torch.sum(values * zero_band, dim=-1)
    zero_shape = ((zero_concentration - 0.35) / 0.45).clamp(0.0, 1.0)
    null_probability = torch.prod(1.0 - activity, dim=-1)
    rest_evidence = (
        null_probability
        * zero_shape
        * observation.frame_confidence.float().clamp(0.0, 1.0)
    ).clamp(0.0, 1.0)
    reliability = torch.maximum(moving_evidence, rest_evidence)
    return torch.cat(
        (
            moving_posterior,
            moving_evidence.unsqueeze(-1),
            rest_evidence.unsqueeze(-1),
            reliability.unsqueeze(-1),
        ),
        dim=-1,
    )


@torch.no_grad()
def build_doppler_track_posterior_target(
    distribution: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
    static_cutoff_hz: float = 2.0,
    foreground_quantile: float = 0.20,
    coherence_radius_bins: int = 4,
) -> torch.Tensor:
    """Keep both HMM track posteriors and their existence probabilities.

    Output shape is ``(..., T, 2, F+2)``.  Each track stores its conditional
    frequency posterior, its entropy-calibrated existence evidence and the
    shared projected-rest evidence.  Unlike a mixture marginal, this target
    can express that two opposite components coexist (Clap) rather than that
    they are mutually exclusive alternatives.
    """
    observation = extract_doppler_tbd_measure(
        distribution,
        frequencies_hz,
        zero_sigma_hz=zero_sigma_hz,
        static_cutoff_hz=static_cutoff_hz,
        foreground_quantile=foreground_quantile,
        coherence_radius_bins=coherence_radius_bins,
    )
    activity = observation.track_activity.float().clamp(0.0, 1.0)
    posterior = observation.track_posterior.float().clamp_min(0.0)
    conditional = posterior / activity.unsqueeze(-1).clamp_min(1e-8)
    conditional = conditional / conditional.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    bins = conditional.shape[-1]
    entropy = -torch.sum(
        conditional.clamp_min(1e-10) * conditional.clamp_min(1e-10).log(),
        dim=-1,
    ) / max(float(torch.log(torch.tensor(bins)).item()), 1.0)
    track_evidence = (activity * (1.0 - entropy)).clamp(0.0, 1.0)

    values = distribution.float().clamp_min(0.0)
    values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(values).float()
    zero_band = (
        frequencies.abs() <= max(2.0 * float(static_cutoff_hz), 3.0)
    ).to(values)
    zero_concentration = torch.sum(values * zero_band, dim=-1)
    zero_shape = ((zero_concentration - 0.35) / 0.45).clamp(0.0, 1.0)
    null_probability = torch.prod(1.0 - activity, dim=-1)
    rest_evidence = (
        null_probability
        * zero_shape
        * observation.frame_confidence.float().clamp(0.0, 1.0)
    ).clamp(0.0, 1.0)
    return torch.cat(
        (
            conditional,
            track_evidence.unsqueeze(-1),
            rest_evidence.unsqueeze(-1).unsqueeze(-1).expand(
                *rest_evidence.shape, 2, 1
            ),
        ),
        dim=-1,
    )


def _markov_apply(
    values: torch.Tensor,
    *,
    radius: int,
    sigma_bins: float,
) -> torch.Tensor:
    """Apply the row-normalised HMM transition kernel along frequency."""
    bins = values.shape[-1]
    radius = max(1, min(int(radius), bins - 1))
    offsets = torch.arange(
        -radius, radius + 1, device=values.device, dtype=values.dtype
    )
    kernel = torch.exp(
        -0.5 * (offsets / max(float(sigma_bins), 1e-3)).square()
    )
    kernel = kernel.view(1, 1, -1)
    flat = values.reshape(-1, 1, bins)
    transported = F.conv1d(F.pad(flat, (radius, radius)), kernel)
    normaliser = F.conv1d(
        F.pad(torch.ones_like(flat), (radius, radius)), kernel
    )
    return (transported / normaliser.clamp_min(1e-8)).reshape_as(values)


def posterior_measure_markov_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    temporal_weight: float = 0.25,
    transition_radius_bins: int = 10,
    transition_sigma_bins: float = 3.5,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Marginal physical likelihood under a full measure-valued HMM target.

    The state term is a Bhattacharyya distance between the projected M6
    finite measure and the *complete* moving posterior.  The temporal term is
    the Bhattacharyya distance between their Markov bridge distributions
    ``p_t(f) K(f,f') p_{t+1}(f')``.  It sums over all supported paths instead
    of selecting a Viterbi ridge, and it cannot turn opposite signed modes
    into their zero-valued arithmetic mean.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("posterior HMM physics requires two M6 supports")
    bins = frequencies_hz.numel()
    if target.shape[-1] != bins + 3:
        raise ValueError(
            "posterior target must end in F+3 fields, got "
            f"{target.shape[-1]} for F={bins}"
        )

    frequencies = frequencies_hz.to(projected_centers_hz).float()
    bin_width = (frequencies[1:] - frequencies[:-1]).abs().mean()
    grid = frequencies.view(*([1] * projected_centers_hz.ndim), -1)
    width = projected_widths_hz.float().clamp_min(float(bin_width))
    components = torch.softmax(
        -0.5
        * (
            (grid - projected_centers_hz.float().unsqueeze(-1))
            / width.unsqueeze(-1)
        ).square(),
        dim=-1,
    )
    mass = predicted_mass.float().clamp_min(0.0)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    predicted = torch.sum(mass.unsqueeze(-1) * components, dim=-2)

    moving_target = target[..., :bins].float().clamp_min(0.0).unsqueeze(1)
    moving_target = moving_target / moving_target.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    motion_evidence = target[..., bins].float().clamp(0.0, 1.0).unsqueeze(1)
    rest_evidence = target[..., bins + 1].float().clamp(0.0, 1.0).unsqueeze(1)

    overlap = torch.sum(
        torch.sqrt((predicted * moving_target).clamp_min(1e-12)), dim=-1
    ).clamp(1e-6, 1.0)
    moving_frame = -2.0 * overlap.log()

    zero = torch.softmax(
        -0.5
        * (frequencies / max(float(bin_width), 1.0)).square(),
        dim=-1,
    )
    rest_overlap = torch.sum(
        torch.sqrt((predicted * zero).clamp_min(1e-12)), dim=-1
    ).clamp(1e-6, 1.0)
    rest_frame = -2.0 * rest_overlap.log()
    frame_weight = motion_evidence + rest_evidence
    state = _weighted_mean(
        moving_frame * motion_evidence + rest_frame * rest_evidence,
        torch.ones_like(frame_weight),
        dimensions=(-1,),
    ) / frame_weight.mean(dim=-1).clamp_min(1e-6)

    # Markov-bridge Bhattacharyya coefficient.  Convolution applies the
    # banded transition kernel without materialising an F x F matrix per
    # sample, keeping the additional training cost modest.
    matched = torch.sqrt((predicted * moving_target).clamp_min(1e-12))
    numerator = torch.sum(
        matched[..., :-1, :]
        * _markov_apply(
            matched[..., 1:, :],
            radius=transition_radius_bins,
            sigma_bins=transition_sigma_bins,
        ),
        dim=-1,
    )
    predicted_z = torch.sum(
        predicted[..., :-1, :]
        * _markov_apply(
            predicted[..., 1:, :],
            radius=transition_radius_bins,
            sigma_bins=transition_sigma_bins,
        ),
        dim=-1,
    )
    target_z = torch.sum(
        moving_target[..., :-1, :]
        * _markov_apply(
            moving_target[..., 1:, :],
            radius=transition_radius_bins,
            sigma_bins=transition_sigma_bins,
        ),
        dim=-1,
    )
    bridge_overlap = (
        numerator / torch.sqrt((predicted_z * target_z).clamp_min(1e-12))
    ).clamp(1e-6, 1.0)
    transition_frame = -2.0 * bridge_overlap.log()
    transition_evidence = torch.minimum(
        motion_evidence[..., :-1], motion_evidence[..., 1:]
    )
    transition = _weighted_mean(
        transition_frame, transition_evidence, dimensions=(-1,)
    )
    total = state + float(temporal_weight) * transition
    zeros = torch.zeros_like(total)
    diagnostics = PathLossDiagnostics(
        position=state.detach(),
        velocity_change=transition.detach(),
        width=zeros,
        mass=zeros,
        occupancy=rest_frame.mean(dim=-1).detach(),
        rest=rest_frame.mean(dim=-1).detach(),
        assignment=torch.zeros_like(total, dtype=torch.bool),
    )
    return total.to(projected_centers_hz.dtype), diagnostics


def posterior_track_marginal_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    temporal_weight: float = 0.25,
    transition_radius_bins: int = 10,
    transition_sigma_bins: float = 3.5,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Negative log compatibility after marginalising physical paths.

    This implements the intended posterior objective directly.  Every active
    observed track is explained by the *mixture* of M6 supports, while the
    support identity and every HMM frequency path are summed out.  A broad or
    multimodal posterior therefore describes alternatives; it is not a shape
    that the latent motion must reproduce.  Two simultaneously supported
    tracks still contribute two likelihood factors.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("track-marginal physics requires two M6 supports")
    bins = frequencies_hz.numel()
    if target.shape[-2:] != (2, bins + 2):
        raise ValueError(
            "track posterior target must end in (2,F+2), got "
            f"{tuple(target.shape[-2:])}"
        )
    frequencies = frequencies_hz.to(projected_centers_hz).float()
    bin_width = (frequencies[1:] - frequencies[:-1]).abs().mean()
    grid = frequencies.view(*([1] * projected_centers_hz.ndim), -1)
    width = projected_widths_hz.float().clamp_min(float(bin_width))
    # Unnormalised observation kernel: compatibility is an expectation under
    # the HMM posterior, not a request to reproduce posterior uncertainty.
    support_kernel = torch.exp(
        -0.5
        * (
            (grid - projected_centers_hz.float().unsqueeze(-1))
            / width.unsqueeze(-1)
        ).square()
    )
    mass = predicted_mass.float().clamp_min(0.0)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    track_posterior = target[..., :bins].float().clamp_min(0.0).unsqueeze(1)
    track_posterior = track_posterior / track_posterior.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    track_evidence = target[..., bins].float().clamp(0.0, 1.0).unsqueeze(1)
    rest_evidence = target[..., bins + 1].float().mean(
        dim=-1
    ).clamp(0.0, 1.0).unsqueeze(1)

    # (B,H,N,T,predicted_support,observed_track)
    support_track = torch.einsum(
        "bhntkf,bhntjf->bhntkj", support_kernel, track_posterior
    ).clamp_min(1e-8)
    track_likelihood = torch.sum(
        mass.unsqueeze(-1) * support_track, dim=-2
    ).clamp(1e-6, 1.0)
    track_nll = -track_likelihood.log()
    moving = torch.sum(track_nll * track_evidence, dim=(-2, -1)) / torch.sum(
        track_evidence, dim=(-2, -1)
    ).clamp_min(1e-6)

    zero_compatibility = torch.exp(
        -0.5
        * (
            projected_centers_hz.float()
            / max(float(bin_width), 1.0)
        ).square()
    )
    rest_likelihood = torch.sum(
        mass * zero_compatibility, dim=-1
    ).clamp(1e-6, 1.0)
    rest_frame = -rest_likelihood.log()
    rest = torch.sum(rest_frame * rest_evidence, dim=-1) / rest_evidence.sum(
        dim=-1
    ).clamp_min(1e-6)

    # Posterior Markov bridge.  We marginalise both k_t and k_{t+1}, so an
    # arbitrary carrier/split support ordering cannot create a false penalty.
    current_kernel = support_kernel[..., :-1, :, :]
    next_kernel = support_kernel[..., 1:, :, :]
    current_q = track_posterior[..., :-1, :, :]
    next_q = track_posterior[..., 1:, :, :]
    # q_t(f) times candidate compatibility at f, one tensor per support/track.
    current_match = current_kernel.unsqueeze(-2) * current_q.unsqueeze(-3)
    next_match = next_kernel.unsqueeze(-2) * next_q.unsqueeze(-3)
    transported_next = _markov_apply(
        next_match,
        radius=transition_radius_bins,
        sigma_bins=transition_sigma_bins,
    )
    pair_compatibility = torch.einsum(
        "bhntkjf,bhntljf->bhntklj",
        current_match,
        transported_next,
    )
    transported_q = _markov_apply(
        next_q,
        radius=transition_radius_bins,
        sigma_bins=transition_sigma_bins,
    )
    bridge_normaliser = torch.sum(
        current_q * transported_q, dim=-1
    ).clamp_min(1e-8)
    pair_compatibility = (
        pair_compatibility / bridge_normaliser.unsqueeze(-2).unsqueeze(-2)
    ).clamp(0.0, 1.0)
    pair_mass = torch.sqrt(
        (
            mass[..., :-1, :, None]
            * mass[..., 1:, None, :]
        ).clamp_min(0.0)
    )
    bridge_likelihood = torch.sum(
        pair_mass.unsqueeze(-1) * pair_compatibility, dim=(-3, -2)
    ).clamp(1e-6, 1.0)
    transition_nll = -bridge_likelihood.log()
    transition_evidence = torch.minimum(
        track_evidence[..., :-1, :], track_evidence[..., 1:, :]
    )
    transition = torch.sum(
        transition_nll * transition_evidence, dim=(-2, -1)
    ) / transition_evidence.sum(dim=(-2, -1)).clamp_min(1e-6)

    total = moving + 0.25 * rest + float(temporal_weight) * transition
    zeros = torch.zeros_like(total)
    diagnostics = PathLossDiagnostics(
        position=moving.detach(),
        velocity_change=transition.detach(),
        width=zeros,
        mass=zeros,
        occupancy=rest.detach(),
        rest=rest.detach(),
        assignment=torch.zeros_like(total, dtype=torch.bool),
    )
    return total.to(projected_centers_hz.dtype), diagnostics


def _weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    dimensions: tuple[int, ...],
) -> torch.Tensor:
    return torch.sum(values * weights, dim=dimensions) / torch.sum(
        weights, dim=dimensions
    ).clamp_min(1e-6)


def render_projection_certificate(
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    zero_sigma_hz: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a packed certificate as a distribution plus reliability.

    The result ends in ``(time, frequency)`` and keeps the target's leading
    batch/link axes.  Motion and projected-rest hypotheses are mixed only in
    proportion to their frozen evidence; when neither is supported the
    returned reliability is zero and downstream losses abstain.
    """
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError("projection certificate must end in (2, 5)")
    frequencies = frequencies_hz.to(target).float()
    bin_width = (frequencies[1:] - frequencies[:-1]).abs().mean()
    grid = frequencies.view(*([1] * (target.ndim - 1)), -1)
    center = target[..., PATH_CENTER_HZ].float()
    width = target[..., PATH_WIDTH_HZ].float().clamp_min(float(bin_width))
    confidence = target[..., PATH_CONFIDENCE].float().clamp(0.0, 1.0)
    mass = target[..., PATH_MASS_FRACTION].float().clamp_min(0.0)
    components = torch.softmax(
        -0.5 * ((grid - center.unsqueeze(-1)) / width.unsqueeze(-1)).square(),
        dim=-1,
    )
    weights = mass * confidence
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    moving = torch.sum(weights.unsqueeze(-1) * components, dim=-2)
    motion_evidence = 1.0 - torch.prod(1.0 - confidence, dim=-1)
    rest_evidence = target[..., PATH_REST_CONFIDENCE].float().mean(
        dim=-1
    ).clamp(0.0, 1.0)
    zero = torch.softmax(
        -0.5 * (frequencies / max(float(zero_sigma_hz), 1e-6)).square(),
        dim=-1,
    )
    evidence = motion_evidence + rest_evidence
    distribution = (
        motion_evidence.unsqueeze(-1) * moving
        + rest_evidence.unsqueeze(-1) * zero
    ) / evidence.unsqueeze(-1).clamp_min(1e-8)
    return distribution.to(target.dtype), evidence.clamp(0.0, 1.0).to(target.dtype)


def conditional_path_measure_transport_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    temporal_weight: float = 0.5,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Compare the identifiable moving DFS quotient as probability measures.

    A normalized WiFi DFS is a zero-inflated observation whose static-clutter
    mass and dynamic-reflection mass are not separately identifiable without
    a calibrated background.  The identifiable object is therefore the
    *conditional moving measure* after quotienting the zero-frequency
    nuisance.  Both the predicted SGMM and the frozen two-path observation are
    rendered as signed 1-D probability measures; their CDF-L1 distance is the
    exact discrete Wasserstein-1 metric on the Doppler line.

    No activity/occupancy target appears in this loss.  Absence of a coherent
    path causes abstention rather than a false rest label, and component order
    is marginalized automatically by the probability-measure representation.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("conditional path measure requires two components")
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError("path target must end in (2, 5)")
    if frequencies_hz.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional")

    frequencies = frequencies_hz.to(projected_centers_hz).float()
    scale = frequencies.abs().max().clamp_min(1e-6)
    bin_width = (
        frequencies[1:] - frequencies[:-1]
    ).abs().mean().clamp_min(1e-6)
    grid = frequencies.view(*([1] * projected_centers_hz.ndim), -1)

    predicted_width = projected_widths_hz.float().clamp_min(float(bin_width))
    predicted_logits = -0.5 * (
        (grid - projected_centers_hz.float().unsqueeze(-1))
        / predicted_width.unsqueeze(-1)
    ).square()
    predicted_components = torch.softmax(predicted_logits, dim=-1)
    predicted_weights = predicted_mass.float().clamp_min(0.0)
    predicted_weights = predicted_weights / predicted_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    predicted_distribution = torch.sum(
        predicted_weights.unsqueeze(-1) * predicted_components, dim=-2
    )

    target_center = target[..., PATH_CENTER_HZ].float().unsqueeze(1)
    target_width = target[..., PATH_WIDTH_HZ].float().clamp_min(
        float(bin_width)
    ).unsqueeze(1)
    target_confidence = target[..., PATH_CONFIDENCE].float().unsqueeze(1)
    target_mass = target[..., PATH_MASS_FRACTION].float().unsqueeze(1)
    target_logits = -0.5 * (
        (grid - target_center.unsqueeze(-1)) / target_width.unsqueeze(-1)
    ).square()
    target_components = torch.softmax(target_logits, dim=-1)
    target_weights = (target_mass * target_confidence).clamp_min(0.0)
    target_weights = target_weights / target_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    target_distribution = torch.sum(
        target_weights.unsqueeze(-1) * target_components, dim=-2
    )

    reliability = 1.0 - torch.prod(1.0 - target_confidence, dim=-1)
    predicted_cdf = predicted_distribution.cumsum(dim=-1)
    target_cdf = target_distribution.cumsum(dim=-1)
    frame_w1 = (
        (predicted_cdf - target_cdf).abs().sum(dim=-1)
        * bin_width
        / scale
    )
    position = _weighted_mean(frame_w1, reliability, dimensions=(-1,))

    predicted_increment = predicted_cdf[..., 1:, :] - predicted_cdf[..., :-1, :]
    target_increment = target_cdf[..., 1:, :] - target_cdf[..., :-1, :]
    increment_reliability = torch.minimum(
        reliability[..., 1:], reliability[..., :-1]
    )
    temporal_frame = (
        (predicted_increment - target_increment).abs().sum(dim=-1)
        * bin_width
        / scale
    )
    temporal = _weighted_mean(
        temporal_frame, increment_reliability, dimensions=(-1,)
    )
    total = position + float(temporal_weight) * temporal
    zeros = torch.zeros_like(total)
    diagnostics = PathLossDiagnostics(
        position=position.detach(),
        velocity_change=temporal.detach(),
        width=zeros,
        mass=zeros,
        occupancy=zeros,
        rest=zeros,
        assignment=torch.zeros_like(total, dtype=torch.bool),
    )
    return total.to(projected_centers_hz.dtype), diagnostics


def projection_centerline_transport_error(
    projected_centers_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    temporal_weight: float = 0.5,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Fit only the reliable signed centre curves of a DPC certificate.

    This is the deliberately sharp counterpart of
    :func:`conditional_path_measure_transport_error`.  The DPC width is an
    uncertainty diagnostic, not a target motion bandwidth: allowing a very
    wide target tube makes almost every projected motion feasible.  Here each
    reliable centre is therefore rendered with exactly one Doppler-bin of
    fixed uncertainty.  Frames without coherent path evidence abstain.

    Both prediction and target remain two-support probability measures.  The
    discrete one-dimensional Wasserstein distance consequently marginalizes
    branch numbering while preserving Doppler sign.  A second term compares
    adjacent CDF increments, so matching isolated centres by temporal jitter
    is not a cheap solution.  Target width and rest confidence are never read.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("projection centerline requires two components")
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError("path target must end in (2, 5)")
    if frequencies_hz.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional")

    frequencies = frequencies_hz.to(projected_centers_hz).float()
    scale = frequencies.abs().max().clamp_min(1e-6)
    bin_width = (
        frequencies[1:] - frequencies[:-1]
    ).abs().mean().clamp_min(1e-6)
    grid = frequencies.view(*([1] * projected_centers_hz.ndim), -1)

    # A common one-bin point-spread function represents frequency
    # quantization only.  In particular, the frozen certificate width cannot
    # widen the feasible set or reduce the loss scale.
    predicted_logits = -0.5 * (
        (grid - projected_centers_hz.float().unsqueeze(-1)) / bin_width
    ).square()
    predicted_components = torch.softmax(predicted_logits, dim=-1)
    predicted_weights = predicted_mass.float().clamp_min(0.0)
    predicted_weights = predicted_weights / predicted_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    predicted_distribution = torch.sum(
        predicted_weights.unsqueeze(-1) * predicted_components, dim=-2
    )

    target_center = target[..., PATH_CENTER_HZ].float().unsqueeze(1)
    target_confidence = target[..., PATH_CONFIDENCE].float().clamp(
        0.0, 1.0
    ).unsqueeze(1)
    target_mass = target[..., PATH_MASS_FRACTION].float().clamp_min(
        0.0
    ).unsqueeze(1)
    target_logits = -0.5 * (
        (grid - target_center.unsqueeze(-1)) / bin_width
    ).square()
    target_components = torch.softmax(target_logits, dim=-1)
    target_weights = target_mass * target_confidence
    target_weights = target_weights / target_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    target_distribution = torch.sum(
        target_weights.unsqueeze(-1) * target_components, dim=-2
    )

    # Union evidence: either coherent signed branch can certify the frame.
    # Zero evidence yields an exact abstention rather than a rest assertion.
    reliability = 1.0 - torch.prod(1.0 - target_confidence, dim=-1)
    predicted_cdf = predicted_distribution.cumsum(dim=-1)
    target_cdf = target_distribution.cumsum(dim=-1)
    frame_w1 = (
        (predicted_cdf - target_cdf).abs().sum(dim=-1)
        * bin_width
        / scale
    )
    position = _weighted_mean(frame_w1, reliability, dimensions=(-1,))

    predicted_increment = predicted_cdf[..., 1:, :] - predicted_cdf[..., :-1, :]
    target_increment = target_cdf[..., 1:, :] - target_cdf[..., :-1, :]
    increment_reliability = torch.minimum(
        reliability[..., 1:], reliability[..., :-1]
    )
    temporal_frame = (
        (predicted_increment - target_increment).abs().sum(dim=-1)
        * bin_width
        / scale
    )
    temporal = _weighted_mean(
        temporal_frame, increment_reliability, dimensions=(-1,)
    )
    total = position + float(temporal_weight) * temporal
    zeros = torch.zeros_like(total)
    diagnostics = PathLossDiagnostics(
        position=position.detach(),
        velocity_change=temporal.detach(),
        width=zeros,
        mass=zeros,
        occupancy=zeros,
        rest=zeros,
        assignment=torch.zeros_like(total, dtype=torch.bool),
    )
    return total.to(projected_centers_hz.dtype), diagnostics


def projection_certificate_transport_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    temporal_weight: float = 0.5,
    rest_weight: float = 0.25,
    static_cutoff_hz: float = 2.0,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Score a latent projection against a soft observable certificate.

    The moving part is compared as a signed probability measure, hence is
    invariant to component numbering and does not ask the latent model to
    reproduce DFS texture.  The null part is a one-sided scalar certificate:
    when the measured spectrum is confidently narrow around zero, predicted
    mass outside the static band is penalised.  Ambiguous frames have zero
    effective weight and therefore remain in the physical null space.

    This is intentionally a per-link law.  ``q_n^T v≈0`` is valid even when
    the body is moving tangentially to link ``n``; no single link is allowed
    to declare global rest.
    """
    moving, moving_diagnostics = conditional_path_measure_transport_error(
        projected_centers_hz,
        projected_widths_hz,
        predicted_mass,
        target,
        frequencies_hz,
        temporal_weight=temporal_weight,
    )
    frequencies = frequencies_hz.to(projected_centers_hz).float()
    width = projected_widths_hz.float().clamp_min(1e-4)
    center = projected_centers_hz.float()
    weights = predicted_mass.float().clamp_min(0.0)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    cutoff = max(float(static_cutoff_hz), 1e-6)
    sqrt_two = float(2.0**0.5)
    inside_static = 0.5 * (
        torch.erf((cutoff - center) / (sqrt_two * width))
        - torch.erf((-cutoff - center) / (sqrt_two * width))
    )
    predicted_offzero = torch.sum(
        weights * (1.0 - inside_static).clamp(0.0, 1.0), dim=-1
    )
    rest_confidence = target[..., PATH_REST_CONFIDENCE].mean(
        dim=-1
    ).float().unsqueeze(1)
    rest = _weighted_mean(
        predicted_offzero,
        rest_confidence,
        dimensions=(-1,),
    )
    total = moving.float() + float(rest_weight) * rest
    diagnostics = PathLossDiagnostics(
        position=moving_diagnostics.position,
        velocity_change=moving_diagnostics.velocity_change,
        width=moving_diagnostics.width,
        mass=moving_diagnostics.mass,
        occupancy=rest.detach(),
        rest=rest.detach(),
        assignment=moving_diagnostics.assignment,
    )
    return total.to(projected_centers_hz.dtype), diagnostics


def motion_hull_intersection_error(
    per_link_error: torch.Tensor,
    link_mask: torch.Tensor,
    ambiguity_radius: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the exact max-violation of synchronized link certificates.

    Each scalar ``per_link_error[..., n]`` defines a sublevel set of latent
    motion measures that is consistent with receiver ``n``.  The feasible
    multi-view *motion hull* is their intersection, hence its natural
    violation functional is the maximum rather than the arithmetic mean::

        {mu : max_n d_n(mu) <= eps} = intersection_n {mu : d_n(mu) <= eps}.

    This construction has two properties that an averaged link loss lacks:

    * duplicating an identical receiver constraint is idempotent;
    * an additional complementary view can only shrink a sublevel set.

    The uncertainty handling stays inside each frozen DPC: unreliable frames
    already abstain before this function is called.  Consequently the maximum
    is over physical certificate violations, not raw DFS residuals.
    """
    if per_link_error.ndim < 2:
        raise ValueError("per_link_error must end in a link dimension")
    if link_mask.shape != (
        per_link_error.shape[0],
        per_link_error.shape[-1],
    ):
        raise ValueError(
            "link_mask must have shape (B,N), got "
            f"{tuple(link_mask.shape)} for {tuple(per_link_error.shape)}"
        )
    violation = per_link_error
    if ambiguity_radius is not None:
        if ambiguity_radius.shape != (
            per_link_error.shape[0], per_link_error.shape[-1]
        ):
            raise ValueError(
                "ambiguity_radius must have shape (B,N), got "
                f"{tuple(ambiguity_radius.shape)} for "
                f"{tuple(per_link_error.shape)}"
            )
        radius = ambiguity_radius.to(per_link_error)
        while radius.ndim < per_link_error.ndim:
            radius = radius.unsqueeze(1)
        violation = (per_link_error - radius).clamp_min(0.0)

    active = link_mask.to(device=per_link_error.device, dtype=torch.bool)
    while active.ndim < per_link_error.ndim:
        active = active.unsqueeze(1)
    active = active.expand_as(per_link_error)
    negative_infinity = torch.full_like(violation, -torch.inf)
    maximum = torch.where(active, violation, negative_infinity).amax(
        dim=-1
    )
    any_active = active.any(dim=-1)
    return torch.where(any_active, maximum, torch.zeros_like(maximum))


def projection_certificate_ambiguity_radius(
    target: torch.Tensor,
    *,
    frequency_scale_hz: float = 60.0,
    temporal_weight: float = 0.5,
) -> torch.Tensor:
    """Return the analytic transport radius of a frozen DPC credible tube.

    The target ends in ``(time, branch=2, field=5)``.  Its posterior width is
    an observation uncertainty, not motion that the latent representation
    should reproduce.  Converting it to the units of the DPC transport score
    yields the radius of the set-valued link certificate.  This uses neither
    labels nor a learned reliability/gating network.
    """
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError("projection certificate must end in (2, 5)")
    width = target[..., PATH_WIDTH_HZ].float().clamp_min(0.0)
    confidence = target[..., PATH_CONFIDENCE].float().clamp(0.0, 1.0)
    mass = target[..., PATH_MASS_FRACTION].float().clamp_min(0.0)
    component_weight = confidence * mass
    frame_weight = component_weight.sum(dim=-1)
    frame_width = torch.sum(component_weight * width, dim=-1) / (
        frame_weight.clamp_min(1e-8)
    )
    scale = max(float(frequency_scale_hz), 1e-6)
    evidence = frame_weight.sum(dim=-1)
    position_radius = torch.sum(frame_weight * frame_width, dim=-1) / (
        evidence.clamp_min(1e-8) * scale
    )
    if frame_width.shape[-1] > 1:
        pair_weight = torch.minimum(frame_weight[..., 1:], frame_weight[..., :-1])
        pair_radius = frame_width[..., 1:] + frame_width[..., :-1]
        temporal_radius = torch.sum(pair_weight * pair_radius, dim=-1) / (
            pair_weight.sum(dim=-1).clamp_min(1e-8) * scale
        )
    else:
        temporal_radius = torch.zeros_like(position_radius)
    radius = position_radius + float(temporal_weight) * temporal_radius
    return torch.where(evidence > 1e-8, radius, torch.zeros_like(radius))


def robust_frame_certificate_error(
    per_link_error: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    ambiguity_radius: torch.Tensor,
    layout_ids: torch.Tensor | None = None,
    *,
    quantization_floor: float = 1.0 / 60.0,
    upper_confidence_risk: bool = False,
    spectral_effective_views: bool = False,
    entropic_link_risk: bool = False,
    bounded_link_risk: bool = False,
    spectral_bounded_link_risk: bool = False,
    layout_grouped_link_risk: bool = False,
    falsifiable_link_risk: bool = False,
) -> torch.Tensor:
    """Fuse synchronized DPC violations in a whitened projection frame.

    Raw receiver losses cannot be added as if they were i.i.d. measurements:
    their credible widths differ, parallel receivers repeat one observable
    direction, and one corrupted certificate can dominate a max violation.
    This functional applies the three corresponding analytic corrections::

        z_n = [d_n - r_n]_+ / (r_n + delta)
        ell_n = diag(Q (Q^T Q)^dagger Q^T)_n
        L = sum_n normalized(ell_n) * s_n * (sqrt(1 + z_n^2) - 1)

    ``r_n`` is the frozen DPC ambiguity radius, so ``z_n`` is a dimensionless
    credible-set violation rather than a raw DFS fitting error.  Multiplying
    the pseudo-Huber score by ``s_n = r_n + delta`` restores the original DPC
    distance unit while keeping each receiver's influence derivative bounded
    by one.  Thus this aggregation does not silently change the global physics
    weight merely because it calibrates heterogeneous certificates. ``ell_n`` is
    the canonical leverage of the *direction-normalized* bistatic projection
    frame: duplicate/parallel receivers share one information budget, whereas
    a complementary direction contributes another.  The pseudo-Huber score
    has bounded influence and therefore prevents a single damaged receiver
    from replacing the shared-motion solution with its private nuisance.

    No learned gate, class label or target-domain statistic enters the loss.
    The geometry and certificate widths are detached because they define the
    measurement metric, not a route through which classification can move the
    hidden operator to obtain easier weights.
    """
    if per_link_error.ndim != 3:
        raise ValueError("per_link_error must have shape (B,H,N)")
    if q_vectors.shape != (*per_link_error.shape, 2):
        raise ValueError(
            "q_vectors must have shape (B,H,N,2) matching per_link_error"
        )
    if link_mask.shape != (per_link_error.shape[0], per_link_error.shape[-1]):
        raise ValueError("link_mask must have shape (B,N)")
    if ambiguity_radius.shape != link_mask.shape:
        raise ValueError("ambiguity_radius must have shape (B,N)")

    dtype = per_link_error.dtype
    active = link_mask.detach().to(device=per_link_error.device, dtype=torch.float32)
    radius = ambiguity_radius.detach().to(
        device=per_link_error.device, dtype=torch.float32
    )
    floor = max(float(quantization_floor), 1e-8)
    scale = radius[:, None, :] + floor
    standardized = F.relu(per_link_error.float() - radius[:, None, :]) / scale
    robust_standardized = torch.sqrt(1.0 + standardized.square()) - 1.0
    robust_violation = scale * robust_standardized

    # Leverage describes directional novelty, not received power.  Normalize
    # q before constructing the frame so link range/sensitivity cannot be
    # counted a second time after it has already acted in the forward model.
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    q = q * active[:, None, :, None]
    frame = torch.einsum("bhnc,bhnd->bhcd", q, q).float()
    inverse = torch.linalg.pinv(frame, rtol=1e-5, hermitian=True)
    leverage = torch.einsum(
        "bhnc,bhcd,bhnd->bhn", q, inverse, q
    ).clamp_min(0.0)
    leverage = leverage * active[:, None, :]
    weights = leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mean = torch.sum(robust_violation * weights, dim=-1)
    if (
        not upper_confidence_risk
        and not entropic_link_risk
        and not bounded_link_risk
        and not spectral_bounded_link_risk
        and not layout_grouped_link_risk
        and not falsifiable_link_risk
    ):
        return mean.to(dtype)

    reference_scale = torch.sum(weights * scale, dim=-1)
    if (
        bounded_link_risk
        or spectral_bounded_link_risk
        or layout_grouped_link_risk
        or falsifiable_link_risk
    ):
        # Exact distributionally robust risk over a bounded likelihood-ratio
        # neighbourhood of the canonical geometry measure.  A plain mean
        # lets an easy receiver compensate a persistently inconsistent one,
        # whereas max/log-sum-exp lets one corrupted WiFi link take over the
        # whole gradient.  Instead solve
        #
        #   max_w <w,u>,  sum w=1,
        #   (1-rho) pi_n <= w_n <= (1+rho) pi_n,
        #
        # where u is the uncertainty-whitened pseudo-Huber violation and pi
        # is the projection-frame leverage measure.  The finite-view radius
        # rho=1/sqrt(N_eff) is fixed analytically rather than tuned.
        def bounded_adversary(
            nominal: torch.Tensor,
            difficulty: torch.Tensor,
            effective_views_override: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if effective_views_override is None:
                effective_views = (
                    1.0 / nominal.square().sum(dim=-1).clamp_min(1e-8)
                )
            else:
                effective_views = effective_views_override
            rho = torch.rsqrt(effective_views.clamp_min(1.0)).clamp(max=1.0)
            lower = nominal * (1.0 - rho.unsqueeze(-1))
            upper = nominal * (1.0 + rho.unsqueeze(-1))
            solution = lower.clone()
            remaining = (1.0 - lower.sum(dim=-1)).clamp_min(0.0)
            order = torch.argsort(
                difficulty.detach(), dim=-1, descending=True
            )
            capacity = upper - lower
            for rank in range(per_link_error.shape[-1]):
                index = order[..., rank : rank + 1]
                available = torch.gather(
                    capacity, dim=-1, index=index
                ).squeeze(-1)
                allocation = torch.minimum(remaining, available)
                solution.scatter_add_(
                    dim=-1, index=index, src=allocation.unsqueeze(-1)
                )
                remaining = (remaining - allocation).clamp_min(0.0)
            return solution

        if layout_grouped_link_risk:
            if layout_ids is None:
                raise ValueError(
                    "layout_grouped_link_risk requires layout_ids"
                )
            if layout_ids.shape != link_mask.shape:
                raise ValueError("layout_ids must have shape (B,N)")
            # Robustify the *conditional population objective* of a physical
            # layout, not every noisy event independently:
            #
            #   sup_w E[L_n | layout], not E[sup_w L_n | event].
            #
            # Thus an isolated corrupted DFS cannot redirect its event's
            # entire gradient, while a receiver that is persistently
            # sacrificed across the minibatch is still exposed.  No running
            # state or learned reliability model is introduced.
            _, inverse_layout = torch.unique(
                layout_ids.detach(), dim=0, return_inverse=True
            )
            adversarial = torch.zeros_like(weights)
            for group_index in range(int(inverse_layout.max().item()) + 1):
                member = inverse_layout == group_index
                member_weight = member.to(weights).view(-1, 1, 1)
                count = member_weight.sum(dim=0).clamp_min(1.0)
                group_nominal = torch.sum(
                    weights * member_weight, dim=0
                ) / count
                group_nominal = group_nominal / group_nominal.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1e-8)
                group_difficulty = torch.sum(
                    robust_standardized * member_weight, dim=0
                ) / count
                group_adversarial = bounded_adversary(
                    group_nominal, group_difficulty
                )
                adversarial = torch.where(
                    member_weight.bool(),
                    group_adversarial.unsqueeze(0),
                    adversarial,
                )
        else:
            spectral_views = None
            if spectral_bounded_link_risk:
                # A planar event has at most two independent projection
                # directions no matter how many receivers are deployed.
                # The participation ratio of Q^TQ therefore measures actual
                # observable dimension, whereas 1/sum(pi^2) incorrectly
                # treats repeated/parallel receivers as new evidence.
                eigenvalues = torch.linalg.eigvalsh(frame).clamp_min(0.0)
                spectral_views = (
                    eigenvalues.sum(dim=-1).square()
                    / eigenvalues.square().sum(dim=-1).clamp_min(1e-8)
                ).clamp(min=1.0, max=2.0)
            adversarial = bounded_adversary(
                weights,
                robust_standardized,
                effective_views_override=spectral_views,
            )
        # This is the envelope-theorem gradient of the robust value: the
        # adversarial distribution is an optimizer, not a learned gate.
        adversarial = adversarial.detach()
        nominal_standardized = torch.sum(
            weights * robust_standardized, dim=-1
        )
        robust_standardized_risk = torch.sum(
            adversarial * robust_standardized, dim=-1
        )
        excess_risk = robust_standardized_risk - nominal_standardized
        if not layout_grouped_link_risk:
            excess_risk = excess_risk.clamp_min(0.0)
        robust_value = mean + reference_scale * excess_risk
        if falsifiable_link_risk:
            # An unrestricted planar motion has two degrees of freedom.  With
            # at most two scalar link projections, every residual vector can
            # be explained by some motion correction; no cross-link residual
            # remains to distinguish wrong motion from receiver nuisance.
            # Only overdetermined observations (N>2) provide a non-empty left
            # nullspace ker(Q^T) and therefore a falsifiable shared-motion
            # statement.  Abstention below that boundary is part of the
            # physical model, not a task-dependent switch.
            active_links = active.sum(dim=-1)
            falsifiable_dof = (active_links - 2.0).clamp(min=0.0, max=1.0)
            robust_value = robust_value * falsifiable_dof.unsqueeze(-1)
        return robust_value.to(dtype)

    if entropic_link_risk:
        # Exact entropy-regularized worst-case reweighting of synchronized
        # link objectives:
        #
        #   sup_w <w,u> - KL(w || pi) = log sum_n pi_n exp(u_n).
        #
        # Unlike an arithmetic sum, a persistently bad link cannot be
        # cancelled by an easy one.  Unlike a hard maximum, one damaged WiFi
        # receiver cannot acquire infinite influence: u is uncertainty-
        # whitened and pseudo-Huber bounded before this joint risk is formed.
        # Subtracting the nominal standardized mean makes this a pure
        # multi-link imbalance penalty and preserves the calibrated physical
        # units and global weight of the original DPC objective.
        log_weights = torch.log(weights.clamp_min(1e-30))
        worst_case = torch.logsumexp(
            log_weights + robust_standardized, dim=-1
        )
        nominal_standardized = torch.sum(
            weights * robust_standardized, dim=-1
        )
        excess_risk = (worst_case - nominal_standardized).clamp_min(0.0)
        return (mean + reference_scale * excess_risk).to(dtype)

    # A plain mean still permits an easy receiver to compensate a difficult
    # one.  Treat the canonical frame measure as the nominal distribution of
    # physical objectives and minimize its finite-view upper confidence risk.
    # The radius is not tuned: 1/N_eff is the sampling uncertainty implied by
    # the effective number of independent projection views.  This is the
    # closed-form interior solution of a local chi-square DRO problem.
    standardized_mean = torch.sum(
        weights * robust_standardized, dim=-1
    )
    variance = torch.sum(
        weights
        * (robust_standardized - standardized_mean.unsqueeze(-1)).square(),
        dim=-1,
    )
    if spectral_effective_views:
        # Kish's effective sample size of the diagonal leverages still grows
        # when a projection direction is duplicated: two identical rows have
        # weights (1/2, 1/2), hence it incorrectly reports two independent
        # views.  The participation ratio of the 2-D frame spectrum instead
        # measures the number of *observable directions*:
        #
        #     r_eff = tr(G)^2 / ||G||_F^2,  G = Q^T Q.
        #
        # It is one for arbitrarily many parallel links, two for balanced
        # orthogonal views, varies continuously between them, and can never
        # exceed the latent motion dimension.  Geometry is detached, so this
        # correction cannot become a learned reliability shortcut.
        frame_trace = torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1)
        frame_energy = frame.square().sum(dim=(-1, -2))
        effective_views = frame_trace.square() / frame_energy.clamp_min(1e-8)
        effective_views = effective_views.clamp(min=1.0, max=2.0)
    else:
        effective_views = 1.0 / weights.square().sum(dim=-1).clamp_min(1e-8)
    # Dispersion must be measured after uncertainty whitening; otherwise two
    # equally plausible certificates with different credible widths are
    # falsely labelled imbalanced.  Convert only the final dimensionless
    # standard error back to DPC units using the canonical mean scale.
    upper_risk = mean + reference_scale * torch.sqrt(
        variance.clamp_min(0.0) / effective_views.clamp_min(1.0) + 1e-12
    )
    return upper_risk.to(dtype)


def projection_certificate_weak_virtual_work_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    per_link_error: torch.Tensor,
    ambiguity_radius: torch.Tensor,
    *,
    quantization_floor: float = 1.0 / 60.0,
) -> torch.Tensor:
    """Weak PINN residual of the robust synchronized projection inverse.

    The DPC loss says how far each one-dimensional Doppler measure is from
    its credible observation tube.  It does *not* by itself test whether the
    signed corrections requested by all receivers can be produced by one
    common two-dimensional motion.  For a virtual carrier displacement
    ``delta_v`` the first variation of the one-dimensional W1 discrepancy is

        delta R = <sum_n alpha_n q_n s_n, delta_v>,

    where ``s_n`` is the signed translation score of link ``n``.  A stationary
    shared-motion inverse must therefore satisfy the weak virtual-work law

        sum_n alpha_n q_n s_n = 0.

    ``alpha`` is the same finite-view density-ratio-bounded adversary used by
    the robust frame certificate.  Errors inside the frozen DPC ambiguity
    radius exert zero force; outside it the pseudo-Huber influence is bounded.
    The residual is measured in the dual norm of ``Q^T W Q``, so duplicating a
    projection direction cannot manufacture extra physical evidence.  Only a
    common translation of the finite motion measure is tested: its split and
    all finite-view null-space degrees remain available to the semantic path.

    This is a Galerkin/KKT PINN for the *actual measurement inverse*, not a
    smoothness or guessed human-dynamics prior.
    """
    if projected_centers_hz.ndim != 5 or projected_centers_hz.shape[-1] != 2:
        raise ValueError(
            "projected_centers_hz must have shape (B,H,N,T,2)"
        )
    if projected_widths_hz.shape != projected_centers_hz.shape:
        raise ValueError("projected_widths_hz must match projected centers")
    if predicted_mass.shape != projected_centers_hz.shape:
        raise ValueError("predicted_mass must match projected centers")
    b, h, n, _, _ = projected_centers_hz.shape
    if q_vectors.shape != (b, h, n, 2):
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if link_mask.shape != (b, n):
        raise ValueError("link_mask must have shape (B,N)")
    if per_link_error.shape != (b, h, n):
        raise ValueError("per_link_error must have shape (B,H,N)")
    if ambiguity_radius.shape != (b, n):
        raise ValueError("ambiguity_radius must have shape (B,N)")
    if target.shape[:2] != (b, n) or target.shape[-2:] != (
        2,
        PATH_TARGET_FIELDS,
    ):
        raise ValueError("target must have shape (B,N,T,2,5)")

    dtype = projected_centers_hz.dtype
    with torch.autocast(
        device_type=projected_centers_hz.device.type, enabled=False
    ):
        centers = projected_centers_hz.float()
        widths = projected_widths_hz.float().clamp_min(1e-4)
        masses = predicted_mass.float().clamp_min(0.0)
        masses = masses / masses.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        frequencies = frequencies_hz.detach().to(centers).float()
        grid = frequencies.view(1, 1, 1, 1, 1, -1)
        predicted_components = torch.softmax(
            -0.5 * ((grid - centers.unsqueeze(-1)) / widths.unsqueeze(-1)).square(),
            dim=-1,
        )
        predicted_distribution = torch.sum(
            masses.unsqueeze(-1) * predicted_components, dim=-2
        )
        target_distribution, frame_evidence = render_projection_certificate(
            target.detach().to(device=centers.device, dtype=torch.float32),
            frequencies,
        )
        target_distribution = target_distribution.unsqueeze(1)
        frame_evidence = frame_evidence.float()

        # Smooth subgradient of one-dimensional W1 under a common translation
        # of the predicted measure.  It preserves Doppler sign and is zero at
        # equality; no branch identity or learned critic is introduced.
        cdf_residual = (
            predicted_distribution.cumsum(dim=-1)
            - target_distribution.cumsum(dim=-1)
        )
        cdf_quantization = 1.0 / max(float(frequencies.numel()), 1.0)
        dual_potential_slope = cdf_residual / torch.sqrt(
            cdf_residual.square() + cdf_quantization**2
        )
        signed_translation_score = -torch.sum(
            dual_potential_slope * predicted_distribution, dim=-1
        )
        signed_translation_score = (
            signed_translation_score * frame_evidence.unsqueeze(1)
        )

        active = link_mask.detach().to(device=centers.device, dtype=torch.float32)
        radius = ambiguity_radius.detach().to(device=centers.device).float()
        floor = max(float(quantization_floor), 1e-8)
        scale = radius[:, None, :] + floor
        standardized = F.relu(per_link_error.float() - radius[:, None, :]) / scale
        influence = standardized / torch.sqrt(1.0 + standardized.square())

        q_unit = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
        q_unit = q_unit * active[:, None, :, None]
        unit_frame = torch.einsum("bhnc,bhnd->bhcd", q_unit, q_unit)
        unit_inverse = torch.linalg.pinv(unit_frame, rtol=1e-5, hermitian=True)
        leverage = torch.einsum(
            "bhnc,bhcd,bhnd->bhn", q_unit, unit_inverse, q_unit
        ).clamp_min(0.0)
        leverage = leverage * active[:, None, :]
        nominal = leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Exact optimizer of the bounded likelihood-ratio ambiguity set used
        # by M7-PF-DRO.  Detaching it applies the envelope theorem: the
        # adversary selects the test measure but is not a learnable gate.
        effective_views = 1.0 / nominal.square().sum(dim=-1).clamp_min(1e-8)
        rho = torch.rsqrt(effective_views.clamp_min(1.0)).clamp(max=1.0)
        lower = nominal * (1.0 - rho.unsqueeze(-1))
        upper = nominal * (1.0 + rho.unsqueeze(-1))
        adversarial = lower.clone()
        remaining = (1.0 - lower.sum(dim=-1)).clamp_min(0.0)
        capacity = upper - lower
        order = torch.argsort(standardized.detach(), dim=-1, descending=True)
        for rank in range(n):
            index = order[..., rank : rank + 1]
            available = torch.gather(capacity, dim=-1, index=index).squeeze(-1)
            allocation = torch.minimum(remaining, available)
            adversarial.scatter_add_(
                dim=-1, index=index, src=allocation.unsqueeze(-1)
            )
            remaining = (remaining - allocation).clamp_min(0.0)
        adversarial = adversarial.detach()

        coefficient = adversarial * influence
        q_physical = q_vectors.detach().float() * active[:, None, :, None]
        virtual_force = torch.einsum(
            "bhn,bhnt,bhnc->bhtc",
            coefficient,
            signed_translation_score,
            q_physical,
        )
        frame = torch.einsum(
            "bhn,bhnc,bhnd->bhcd", adversarial, q_physical, q_physical
        )
        trace = torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1)
        eye = torch.eye(2, device=frame.device, dtype=frame.dtype).view(
            1, 1, 2, 2
        )
        regularized_frame = frame + (
            1e-4 * trace.clamp_min(1e-6)
        )[..., None, None] * eye
        inverse_frame = torch.linalg.pinv(
            regularized_frame, rtol=1e-5, hermitian=True
        )
        virtual_work = torch.einsum(
            "bhtc,bhcd,bhtd->bht",
            virtual_force,
            inverse_frame,
            virtual_force,
        ).clamp_min(0.0)
        joint_evidence = torch.einsum(
            "bhn,bnt->bht", adversarial, frame_evidence
        )
        event_residual = torch.sum(virtual_work, dim=-1) / torch.sum(
            joint_evidence, dim=-1
        ).clamp_min(1e-6)
        reference_scale = torch.sum(adversarial * scale, dim=-1)
        result = 0.5 * reference_scale * event_residual
        result = torch.where(
            active.sum(dim=-1, keepdim=True) > 0.0,
            result,
            torch.zeros_like(result),
        )
    return result.to(dtype)


def projection_certificate_bounded_characteristic_step(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    link_mask: torch.Tensor,
    per_link_error: torch.Tensor,
    ambiguity_radius: torch.Tensor,
    *,
    quantization_floor: float = 1.0 / 60.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One set-valued physical characteristic step on the motion carrier.

    This is the constructive counterpart of the weak virtual-work equation.
    It does not force the semantic measure to be a stationary solution of a
    noisy inverse.  Instead it computes the minimum-norm observable carrier
    correction requested by the synchronized DPC credible sets::

        delta_t = argmin_delta ||delta||_2
                  s.t. q_n^T delta cancels each falsified signed innovation.

    Innovations inside the per-frame certificate width are exactly zero.
    Link coefficients use the same ambiguity whitening, bounded influence and
    density-ratio adversary as PF-DRO.  A rank-deficient frame is solved with
    the Moore--Penrose inverse, hence no null-space motion is invented.  The
    same ``delta_t`` translates both supports, preserving the carrier split,
    covariance and higher semantic moments.

    The returned step is detached from the observation solver.  The neural
    inverse is trained through the corrected carrier, but cannot change the
    analytic solver, certificate or geometry to create a shortcut.
    """
    if motion_velocities.ndim != 5 or motion_velocities.shape[-2:] != (2, 2):
        raise ValueError("motion_velocities must have shape (B,H,T,2,2)")
    if motion_weights.shape != motion_velocities.shape[:-1]:
        raise ValueError("motion_weights must have shape (B,H,T,2)")
    b, h, t, _, _ = motion_velocities.shape
    n = q_vectors.shape[2]
    if q_vectors.shape != (b, h, n, 2):
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if target.shape[:3] != (b, n, t):
        raise ValueError("target must have shape (B,N,T,2,5)")

    dtype = motion_velocities.dtype
    with torch.autocast(device_type=motion_velocities.device.type, enabled=False):
        q = q_vectors.detach().float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        velocity = motion_velocities.float()
        carrier = torch.sum(weights.unsqueeze(-1) * velocity, dim=-2)
        predicted_mean = torch.einsum("bhnc,bhtc->bhnt", q, carrier)

        frequencies = frequencies_hz.detach().to(velocity).float()
        target_distribution, frame_evidence = render_projection_certificate(
            target.detach().to(device=velocity.device, dtype=torch.float32),
            frequencies,
        )
        target_mean = torch.sum(
            target_distribution * frequencies.view(1, 1, 1, -1), dim=-1
        )
        target_variance = torch.sum(
            target_distribution
            * (frequencies.view(1, 1, 1, -1) - target_mean.unsqueeze(-1)).square(),
            dim=-1,
        )
        target_sigma = target_variance.clamp_min(0.0).sqrt()
        signed_innovation = predicted_mean - target_mean.unsqueeze(1)
        # Set-valued observation law: every projected mean inside the frozen
        # one-sigma tube is physically admissible and produces no correction.
        signed_innovation = torch.sign(signed_innovation) * F.relu(
            signed_innovation.abs() - target_sigma.unsqueeze(1)
        )

        active = link_mask.detach().to(device=velocity.device, dtype=torch.float32)
        radius = ambiguity_radius.detach().to(device=velocity.device).float()
        floor = max(float(quantization_floor), 1e-8)
        scale = radius[:, None, :] + floor
        standardized = F.relu(per_link_error.float() - radius[:, None, :]) / scale
        influence = standardized / torch.sqrt(1.0 + standardized.square())

        q_unit = F.normalize(q, dim=-1, eps=1e-6) * active[:, None, :, None]
        unit_frame = torch.einsum("bhnc,bhnd->bhcd", q_unit, q_unit)
        unit_inverse = torch.linalg.pinv(unit_frame, rtol=1e-5, hermitian=True)
        leverage = torch.einsum(
            "bhnc,bhcd,bhnd->bhn", q_unit, unit_inverse, q_unit
        ).clamp_min(0.0)
        leverage = leverage * active[:, None, :]
        nominal = leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        effective_views = 1.0 / nominal.square().sum(dim=-1).clamp_min(1e-8)
        rho = torch.rsqrt(effective_views.clamp_min(1.0)).clamp(max=1.0)
        lower = nominal * (1.0 - rho.unsqueeze(-1))
        upper = nominal * (1.0 + rho.unsqueeze(-1))
        adversarial = lower.clone()
        remaining = (1.0 - lower.sum(dim=-1)).clamp_min(0.0)
        capacity = upper - lower
        order = torch.argsort(standardized.detach(), dim=-1, descending=True)
        for rank in range(n):
            index = order[..., rank : rank + 1]
            available = torch.gather(capacity, dim=-1, index=index).squeeze(-1)
            allocation = torch.minimum(remaining, available)
            adversarial.scatter_add_(
                dim=-1, index=index, src=allocation.unsqueeze(-1)
            )
            remaining = (remaining - allocation).clamp_min(0.0)
        adversarial = adversarial.detach()

        coefficient = (
            adversarial.unsqueeze(-1)
            * influence.unsqueeze(-1)
            * frame_evidence.unsqueeze(1)
        )
        frame = torch.einsum(
            "bhnt,bhnc,bhnd->bhtcd", coefficient, q, q
        )
        right_hand_side = torch.einsum(
            "bhnt,bhnc,bhnt->bhtc", coefficient, q, signed_innovation
        )
        trace = torch.diagonal(frame, dim1=-2, dim2=-1).sum(dim=-1)
        eye = torch.eye(2, device=frame.device, dtype=frame.dtype).view(
            1, 1, 1, 2, 2
        )
        inverse = torch.linalg.pinv(
            frame + (1e-4 * trace.clamp_min(1e-6))[..., None, None] * eye,
            rtol=1e-5,
            hermitian=True,
        )
        delta = -torch.einsum("bhtcd,bhtd->bhtc", inverse, right_hand_side)
        has_evidence = coefficient.sum(dim=2) > 1e-8
        delta = torch.where(has_evidence.unsqueeze(-1), delta, torch.zeros_like(delta))
        corrected = velocity + delta.detach().unsqueeze(-2)
    return corrected.to(dtype), delta.detach().to(dtype)


def temporal_projection_certificate_hull_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    temporal_weight: float = 0.5,
    rest_weight: float = 0.25,
    static_cutoff_hz: float = 2.0,
) -> torch.Tensor:
    """Intersect synchronized DPC credible sets before temporal averaging.

    Inputs use ``(B,H,N,T,R)`` for predicted two-support measures and
    ``(B,N,T,2,5)`` for frozen DPC targets.  A receiver may be reliable only
    during part of an event; consequently taking ``max`` after each receiver
    has already been averaged over time is not a multi-view intersection.
    This function first computes the confidence-discounted distance to every
    time-local credible set, intersects synchronized links through their
    maximum violation, and only then integrates time.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("temporal motion hull requires two supports")
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError("projection certificate must end in (2, 5)")
    if link_mask.shape != (
        projected_centers_hz.shape[0], projected_centers_hz.shape[2]
    ):
        raise ValueError("link_mask must have shape (B,N)")

    centers = projected_centers_hz.float()
    widths = projected_widths_hz.float().clamp_min(1e-4)
    masses = predicted_mass.float().clamp_min(0.0)
    masses = masses / masses.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = frequencies_hz.to(centers).float()
    scale = frequencies.abs().max().clamp_min(1e-6)
    bin_width = (frequencies[1:] - frequencies[:-1]).abs().mean()
    grid = frequencies.view(1, 1, 1, 1, 1, -1)
    predicted_components = torch.softmax(
        -0.5 * ((grid - centers.unsqueeze(-1)) / widths.unsqueeze(-1)).square(),
        dim=-1,
    )
    predicted_distribution = torch.sum(
        masses.unsqueeze(-1) * predicted_components, dim=-2
    )

    target_f = target.to(device=centers.device, dtype=torch.float32)
    target_center = target_f[..., PATH_CENTER_HZ]
    target_width = target_f[..., PATH_WIDTH_HZ].clamp_min(float(bin_width))
    target_confidence = target_f[..., PATH_CONFIDENCE].clamp(0.0, 1.0)
    target_mass = target_f[..., PATH_MASS_FRACTION].clamp_min(0.0)
    target_grid = frequencies.view(1, 1, 1, 1, -1)
    target_components = torch.softmax(
        -0.5
        * (
            (target_grid - target_center.unsqueeze(-1))
            / target_width.unsqueeze(-1)
        ).square(),
        dim=-1,
    )
    target_component_weight = target_confidence * target_mass
    target_component_weight = target_component_weight / (
        target_component_weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    )
    target_distribution = torch.sum(
        target_component_weight.unsqueeze(-1) * target_components, dim=-2
    ).unsqueeze(1)

    motion_evidence = (
        1.0 - torch.prod(1.0 - target_confidence, dim=-1)
    ).unsqueeze(1)
    predicted_cdf = predicted_distribution.cumsum(dim=-1)
    target_cdf = target_distribution.cumsum(dim=-1)
    frame_w1 = (
        (predicted_cdf - target_cdf).abs().sum(dim=-1) * bin_width / scale
    )
    raw_component_weight = target_confidence * target_mass
    frame_weight = raw_component_weight.sum(dim=-1)
    frame_radius = torch.sum(
        raw_component_weight * target_width, dim=-1
    ) / frame_weight.clamp_min(1e-8) / scale
    moving_violation = (frame_w1 - frame_radius.unsqueeze(1)).clamp_min(0.0)

    active = link_mask.to(device=centers.device, dtype=torch.bool)
    active = active[:, None, :, None]

    def joint_average(
        violation: torch.Tensor, evidence: torch.Tensor
    ) -> torch.Tensor:
        eligible = active & (evidence > 1e-8)
        weighted = violation * evidence
        negative_infinity = torch.full_like(weighted, -torch.inf)
        joint = torch.where(eligible, weighted, negative_infinity).amax(dim=2)
        any_eligible = eligible.any(dim=2)
        joint = torch.where(any_eligible, joint, torch.zeros_like(joint))
        normalizer = torch.where(
            eligible, evidence, torch.zeros_like(evidence)
        ).amax(dim=2)
        return joint.sum(dim=-1) / normalizer.sum(dim=-1).clamp_min(1e-6)

    moving = joint_average(moving_violation, motion_evidence)

    cutoff = max(float(static_cutoff_hz), 1e-6)
    sqrt_two = float(2.0**0.5)
    inside_static = 0.5 * (
        torch.erf((cutoff - centers) / (sqrt_two * widths))
        - torch.erf((-cutoff - centers) / (sqrt_two * widths))
    )
    predicted_offzero = torch.sum(
        masses * (1.0 - inside_static).clamp(0.0, 1.0), dim=-1
    )
    rest_evidence = target_f[..., PATH_REST_CONFIDENCE].mean(
        dim=-1
    ).unsqueeze(1).clamp(0.0, 1.0)
    rest = joint_average(predicted_offzero, rest_evidence)

    if centers.shape[-2] > 1:
        predicted_increment = predicted_cdf[..., 1:, :] - predicted_cdf[..., :-1, :]
        target_increment = target_cdf[..., 1:, :] - target_cdf[..., :-1, :]
        temporal_w1 = (
            (predicted_increment - target_increment).abs().sum(dim=-1)
            * bin_width
            / scale
        )
        temporal_evidence = torch.minimum(
            motion_evidence[..., 1:], motion_evidence[..., :-1]
        )
        temporal_radius = (
            frame_radius[..., 1:] + frame_radius[..., :-1]
        ).unsqueeze(1)
        temporal_violation = (temporal_w1 - temporal_radius).clamp_min(0.0)
        temporal = joint_average(temporal_violation, temporal_evidence)
    else:
        temporal = torch.zeros_like(moving)

    return (
        moving + float(rest_weight) * rest + float(temporal_weight) * temporal
    ).to(projected_centers_hz.dtype)


def geometry_balanced_joint_posterior_error(
    projected_centers_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    posterior_target: torch.Tensor,
    frequencies_hz: torch.Tensor,
    q_vectors: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    contamination_floor: float = 0.05,
    frame_ridge: float = 0.05,
    zero_sigma_hz: float = 2.0,
) -> torch.Tensor:
    """Robust joint likelihood of one shared motion under all radio views.

    The cached target ends in ``(T,F+3)``: a complete signed moving posterior,
    moving evidence, projected-rest evidence and total reliability.  It is
    mixed with a uniform Huber-contamination component before any link is
    allowed to constrain motion.  Candidate velocities are then projected by
    the analytic bistatic vectors and evaluated jointly.

    Ridge-leverage weights of the 2-D projection frame divide one finite
    directional budget among duplicate/near-parallel receivers.  Thus adding
    a copied link is idempotent, while a new direction changes the joint
    feasible set.  No class label or learned view weight appears here.
    """
    if not 0.0 <= float(contamination_floor) < 1.0:
        raise ValueError("contamination_floor must lie in [0,1)")
    if frame_ridge <= 0.0:
        raise ValueError("frame_ridge must be positive")
    if projected_centers_hz.ndim != 5:
        raise ValueError("projected centers must have shape (B,H,N,T,R)")
    b, h, n, t, r = projected_centers_hz.shape
    bins = posterior_target.shape[-1] - 3
    if bins < 2 or posterior_target.shape[:3] != (b, n, t):
        raise ValueError("posterior target must have shape (B,N,T,F+3)")
    if q_vectors.shape != (b, h, n, 2):
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if link_mask.shape != (b, n):
        raise ValueError("link_mask must have shape (B,N)")

    target = posterior_target.to(
        device=projected_centers_hz.device, dtype=torch.float32
    )
    moving = target[..., :bins].clamp_min(0.0)
    moving = moving / moving.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    moving_evidence = target[..., bins].clamp(0.0, 1.0)
    rest_evidence = target[..., bins + 1].clamp(0.0, 1.0)
    reliability = target[..., bins + 2].clamp(0.0, 1.0)

    frequencies = frequencies_hz.to(projected_centers_hz).float()
    if frequencies.numel() != bins:
        raise ValueError("posterior frequency bins do not match model grid")
    zero = torch.softmax(
        -0.5 * (frequencies / max(float(zero_sigma_hz), 1e-6)).square(),
        dim=-1,
    ).view(1, 1, 1, bins)
    structured_weight = moving_evidence + rest_evidence
    structured = (
        moving_evidence.unsqueeze(-1) * moving
        + rest_evidence.unsqueeze(-1) * zero
    ) / structured_weight.unsqueeze(-1).clamp_min(1e-8)
    uniform = torch.full_like(structured, 1.0 / float(bins))
    clean_probability = (
        (1.0 - float(contamination_floor)) * reliability
    ).clamp(0.0, 1.0)
    observation = (
        clean_probability.unsqueeze(-1) * structured
        + (1.0 - clean_probability).unsqueeze(-1) * uniform
    )

    # Linear interpolation of the robust posterior at q_n(h)^T v.
    minimum = frequencies[0]
    maximum = frequencies[-1]
    coordinate = (
        (projected_centers_hz.float() - minimum)
        / (maximum - minimum).clamp_min(1e-6)
        * float(bins - 1)
    ).clamp(0.0, float(bins - 1))
    lower = coordinate.floor().long()
    upper = (lower + 1).clamp_max(bins - 1)
    fraction = coordinate - lower.float()
    expanded = observation[:, None].expand(b, h, n, t, bins)
    lower_value = torch.gather(expanded, -1, lower)
    upper_value = torch.gather(expanded, -1, upper)
    likelihood = lower_value + fraction * (upper_value - lower_value)
    # Uniform evidence defines the boundary of the feasible set.  Posterior
    # density above uniform is accepted; only observations less plausible
    # than the contamination model produce a physical penalty.
    support_violation = (-torch.log(
        likelihood.mul(float(bins)).clamp_min(1e-8)
    )).clamp_min(0.0)
    mass = predicted_mass.float().clamp_min(0.0)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    per_link_time = torch.sum(mass * support_violation, dim=-1)

    # The certificate cache is intentionally stored in FP16.  AMP would
    # otherwise cast this tiny geometry solve back to FP16, for which
    # torch.linalg.inv is unsupported (and unnecessarily ill-conditioned).
    # Geometry is only 2-D, so keep this analytic frame calculation in FP32;
    # the returned certificate is cast back to the model dtype below.
    device_type = q_vectors.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        unit_q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
        active = link_mask[:, None, :].float()
        gram = torch.einsum(
            "bhn,bhnc,bhnd->bhcd", active, unit_q, unit_q
        )
        eye = torch.eye(2, device=gram.device, dtype=torch.float32).view(
            1, 1, 2, 2
        )
        inverse = torch.linalg.inv(gram + float(frame_ridge) * eye)
        leverage = torch.einsum(
            "bhnc,bhcd,bhnd->bhn", unit_q, inverse, unit_q
        ).clamp_min(0.0) * active
    view_weight = leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    joint = torch.sum(view_weight.unsqueeze(-1) * per_link_time, dim=2)
    return joint.mean(dim=-1).to(projected_centers_hz.dtype)


def continuous_path_assignment_error(
    projected_centers_hz: torch.Tensor,
    projected_widths_hz: torch.Tensor,
    predicted_mass: torch.Tensor,
    target: torch.Tensor,
    *,
    predicted_activity: torch.Tensor | None = None,
    frequency_scale_hz: float = 60.0,
    temporal_weight: float = 0.5,
    width_weight: float = 0.1,
    mass_weight: float = 0.1,
    occupancy_weight: float = 0.0,
    occupancy_mode: str = "linkwise",
    projection_observability: torch.Tensor | None = None,
    rest_weight: float = 0.25,
    static_cutoff_hz: float = 2.0,
) -> tuple[torch.Tensor, PathLossDiagnostics]:
    """Match two predicted components to two cached paths over a full event.

    Shapes:

    * predicted centers/widths/mass: ``(B,H,N,T,2)``;
    * target: ``(B,N,T,2,5)``;
    * returned error: ``(B,H,N)``.

    Only two *global* permutations are evaluated.  The winning permutation is
    selected after accumulating the complete trajectory cost, not per frame.
    This is the key difference from a DFS pixel loss or a marginal HMM loss.
    """
    if projected_centers_hz.shape[-1] != 2:
        raise ValueError("continuous path assignment currently requires two components")
    if target.shape[-2:] != (2, PATH_TARGET_FIELDS):
        raise ValueError(
            "path target must end in (2, 5), got " f"{tuple(target.shape)}"
        )
    if projected_centers_hz.shape != projected_widths_hz.shape:
        raise ValueError("projected centers and widths must have identical shapes")
    if projected_centers_hz.shape != predicted_mass.shape:
        raise ValueError("predicted mass must match projected path shape")
    if occupancy_mode not in {
        "linkwise",
        "positive_path_witness",
        "factorized_observable",
        "global_witness",
        "hierarchical_witness",
    }:
        raise ValueError(
            "occupancy_mode must be 'linkwise', 'positive_path_witness', "
            "'factorized_observable', 'global_witness' or "
            "'hierarchical_witness', got "
            f"{occupancy_mode!r}"
        )

    scale = max(float(frequency_scale_hz), 1e-6)
    target_center = target[..., PATH_CENTER_HZ].unsqueeze(1)
    target_width = target[..., PATH_WIDTH_HZ].unsqueeze(1)
    confidence = target[..., PATH_CONFIDENCE].unsqueeze(1)
    target_mass = target[..., PATH_MASS_FRACTION].unsqueeze(1)
    rest_confidence = target[..., PATH_REST_CONFIDENCE].mean(
        dim=-1
    ).unsqueeze(1)

    # Pair every predicted component k with every observed path r.  The two
    # singleton axes give (B,H,N,T,K,R).
    predicted_center_pair = projected_centers_hz.unsqueeze(-1)
    target_center_pair = target_center.unsqueeze(-2)
    pair_confidence = confidence.unsqueeze(-2)
    predicted_center_pair, target_center_pair = torch.broadcast_tensors(
        predicted_center_pair, target_center_pair
    )
    position_frame = F.smooth_l1_loss(
        predicted_center_pair / scale,
        target_center_pair / scale,
        reduction="none",
        beta=0.05,
    )
    position_pair = _weighted_mean(
        position_frame,
        pair_confidence,
        dimensions=(-3,),
    )

    predicted_delta = projected_centers_hz[..., 1:, :] - projected_centers_hz[..., :-1, :]
    target_delta = target_center[..., 1:, :] - target_center[..., :-1, :]
    delta_confidence = torch.minimum(confidence[..., 1:, :], confidence[..., :-1, :])
    predicted_delta_pair, target_delta_pair = torch.broadcast_tensors(
        predicted_delta.unsqueeze(-1), target_delta.unsqueeze(-2)
    )
    delta_frame = F.smooth_l1_loss(
        predicted_delta_pair / scale,
        target_delta_pair / scale,
        reduction="none",
        beta=0.025,
    )
    temporal_pair = _weighted_mean(
        delta_frame,
        delta_confidence.unsqueeze(-2),
        dimensions=(-3,),
    )

    predicted_width_pair, target_width_pair = torch.broadcast_tensors(
        projected_widths_hz.unsqueeze(-1), target_width.unsqueeze(-2)
    )
    width_frame = F.smooth_l1_loss(
        predicted_width_pair / scale,
        target_width_pair / scale,
        reduction="none",
        beta=0.025,
    )
    width_pair = _weighted_mean(
        width_frame,
        pair_confidence,
        dimensions=(-3,),
    )

    predicted_mass_pair, target_mass_pair = torch.broadcast_tensors(
        predicted_mass.unsqueeze(-1), target_mass.unsqueeze(-2)
    )
    mass_frame = F.smooth_l1_loss(
        predicted_mass_pair,
        target_mass_pair,
        reduction="none",
        beta=0.05,
    )
    mass_pair = _weighted_mean(
        mass_frame,
        pair_confidence,
        dimensions=(-3,),
    )

    pair_cost = (
        position_pair
        + float(temporal_weight) * temporal_pair
        + float(width_weight) * width_pair
        + float(mass_weight) * mass_pair
    )
    identity = pair_cost[..., 0, 0] + pair_cost[..., 1, 1]
    swapped = pair_cost[..., 0, 1] + pair_cost[..., 1, 0]
    use_swapped = swapped < identity
    assigned = torch.minimum(identity, swapped) * 0.5

    # The normalized DFS is a zero-inflated observation: it contains a
    # persistent/static mass near zero Doppler and, conditionally on visible
    # motion, a signed projected velocity measure.  Path position supervises
    # only the latter.  Without a separate occupancy likelihood the model can
    # match path centres while assigning nearly all physical activity to the
    # zero-frequency component.  Use the frozen path/rest confidences as soft
    # evidence for projected non-zero occupancy; ambiguous frames receive
    # little weight and are never hard-labelled as motion or rest.
    motion_evidence = 1.0 - torch.prod(1.0 - confidence, dim=-1)
    rest_evidence = rest_confidence
    evidence_sum = motion_evidence + rest_evidence
    target_occupancy = motion_evidence / evidence_sum.clamp_min(1e-6)
    occupancy_reliability = evidence_sum.clamp(0.0, 1.0)

    cutoff = max(float(static_cutoff_hz), 1e-6)
    width = projected_widths_hz.clamp_min(1e-4)
    sqrt_two = float(2.0**0.5)
    inside_static = 0.5 * (
        torch.erf((cutoff - projected_centers_hz) / (sqrt_two * width))
        - torch.erf((-cutoff - projected_centers_hz) / (sqrt_two * width))
    )
    conditional_offzero = torch.sum(
        predicted_mass * (1.0 - inside_static).clamp(0.0, 1.0), dim=-1
    ).clamp(0.0, 1.0)
    if occupancy_mode == "positive_path_witness":
        # A coherent off-zero path is positive evidence for projected motion,
        # but its absence is not evidence of body rest: the link may be
        # tangent to the motion, deeply faded, or corrupted by multipath.
        # Treat the frozen detector output as a *lower bound* on visible
        # moving mass.  This is a one-sided partial-observation likelihood,
        # not a binary motion/rest pseudo-label.  It closes A3's zero-mass
        # shortcut without forcing uncertain frames or weak links to move.
        predicted_visible_mass = conditional_offzero
        if predicted_activity is not None:
            predicted_visible_mass = (
                predicted_visible_mass * predicted_activity
            ).clamp(0.0, 1.0)
        positive_reliability = motion_evidence.clamp(0.0, 1.0)
        lower_bound = motion_evidence.detach()
        positive_violation = F.relu(lower_bound - predicted_visible_mass)
        occupancy_error = _weighted_mean(
            positive_violation.square(),
            positive_reliability,
            dimensions=(-1,),
        )
    elif occupancy_mode in {
        "factorized_observable",
        "global_witness",
        "hierarchical_witness",
    } and predicted_activity is not None:
        # Hierarchical projected-motion model:
        #
        #   Z_t          : the body is moving (shared across links),
        #   M_n,t | Z_t  : that motion is visible away from zero Doppler in
        #                  link n.
        #
        # A weak/tangential link may have M_n=0 while Z=1.  The former A4
        # product P(M_n)=P(Z)P(M_n|Z) let such a link suppress the shared
        # activity gate.  Factor the likelihood instead: any reliable moving
        # link supports Z=1; all-link rest supports Z=0 only when the known
        # projection matrix spans the 2-D motion plane.
        predicted_global_activity = predicted_activity.mean(dim=-2).clamp(0.0, 1.0)
        if occupancy_mode in {"global_witness", "hierarchical_witness"}:
            # Synchronized links are correlated views of the same event, not
            # conditionally independent Bernoulli trials.  Noisy-or/product
            # therefore overcounts or undercounts duplicated views as link
            # count changes.  Existential/universal witness aggregation is
            # idempotent: one credible moving view proves Z_t=1, whereas
            # every view must support rest before Z_t=0 is admissible.
            joint_motion = motion_evidence.amax(dim=-2)
            joint_rest = rest_evidence.amin(dim=-2)
        else:
            joint_motion = 1.0 - torch.prod(1.0 - motion_evidence, dim=-2)
            joint_rest = torch.prod(rest_evidence, dim=-2)
        joint_motion = joint_motion.expand(
            -1, predicted_global_activity.shape[1], -1
        )
        joint_rest = joint_rest.expand_as(predicted_global_activity)
        if projection_observability is not None:
            if projection_observability.shape != predicted_global_activity.shape[:2]:
                raise ValueError(
                    "projection_observability must have shape (B,H), got "
                    f"{tuple(projection_observability.shape)}"
                )
            joint_rest = joint_rest * projection_observability.to(
                joint_rest
            ).unsqueeze(-1)
        global_evidence = joint_motion + joint_rest
        global_target = joint_motion / global_evidence.clamp_min(1e-6)
        global_frame = F.binary_cross_entropy_with_logits(
            torch.logit(predicted_global_activity.float(), eps=1e-5),
            global_target.float(),
            reduction="none",
        ).to(dtype=predicted_global_activity.dtype)
        global_error = _weighted_mean(
            global_frame,
            global_evidence.clamp(0.0, 1.0),
            dimensions=(-1,),
        )

        if occupancy_mode == "global_witness":
            # A3 already conditions on link-visible motion and constrains its
            # signed path location.  Repeating a noisy per-link occupancy BCE
            # would double-supervise visibility and reintroduce a
            # layout-specific shortcut.  The only missing likelihood factor
            # is the shared activity variable itself.
            occupancy_error = global_error.unsqueeze(-1).expand(
                -1, -1, projected_centers_hz.shape[2]
            )
        else:
            # Conditional visibility is supervised only when some
            # synchronized view supplies motion evidence.  It therefore
            # teaches q_n^T v=0 for a tangential link without declaring the
            # complete body motion zero.
            conditional_reliability = (
                occupancy_reliability
                * joint_motion.unsqueeze(-2)
            )
            conditional_frame = F.binary_cross_entropy_with_logits(
                torch.logit(conditional_offzero.float(), eps=1e-5),
                target_occupancy.expand_as(conditional_offzero).float(),
                reduction="none",
            ).to(dtype=conditional_offzero.dtype)
            conditional_error = _weighted_mean(
                conditional_frame,
                conditional_reliability.expand_as(conditional_frame),
                dimensions=(-1,),
            )
            occupancy_error = conditional_error + global_error.unsqueeze(-1)
    else:
        predicted_occupancy = conditional_offzero
        if predicted_activity is not None:
            predicted_occupancy = (
                predicted_occupancy * predicted_activity
            ).clamp(0.0, 1.0)
        # Work in logit space so the likelihood remains safe under mixed
        # precision.  This is only a stable reparameterization: gradients still
        # flow to atom activity, centre, width, and mixture mass.
        occupancy_logits = torch.logit(predicted_occupancy.float(), eps=1e-5)
        occupancy_frame = F.binary_cross_entropy_with_logits(
            occupancy_logits,
            target_occupancy.expand_as(predicted_occupancy).float(),
            reduction="none",
        ).to(dtype=predicted_occupancy.dtype)
        occupancy_error = _weighted_mean(
            occupancy_frame,
            occupancy_reliability.expand_as(occupancy_frame),
            dimensions=(-1,),
        )

    # Rest is a projected statement.  It penalizes component mass away from
    # zero in this link, but never asserts that the underlying 2-D motion is
    # zero.  Complementary links can still observe tangential motion.
    physical_mass = predicted_mass
    if predicted_activity is not None:
        physical_mass = physical_mass * predicted_activity.unsqueeze(-1)
    offzero = (
        physical_mass
        * (projected_centers_hz.abs() / max(cutoff, 0.05 * scale)).clamp(0.0, 1.0)
    ).sum(dim=-1)
    rest_error = _weighted_mean(
        offzero,
        rest_confidence,
        dimensions=(-1,),
    )
    effective_rest_weight = (
        0.0
        if occupancy_mode in {
            "factorized_observable",
            "global_witness",
            "hierarchical_witness",
        }
        else float(rest_weight)
    )
    total = (
        assigned
        + float(occupancy_weight) * occupancy_error
        + effective_rest_weight * rest_error
    )

    def selected_pair(values: torch.Tensor) -> torch.Tensor:
        direct = values[..., 0, 0] + values[..., 1, 1]
        reverse = values[..., 0, 1] + values[..., 1, 0]
        return torch.where(use_swapped, reverse, direct) * 0.5

    diagnostics = PathLossDiagnostics(
        position=selected_pair(position_pair).detach(),
        velocity_change=selected_pair(temporal_pair).detach(),
        width=selected_pair(width_pair).detach(),
        mass=selected_pair(mass_pair).detach(),
        occupancy=occupancy_error.detach(),
        rest=rest_error.detach(),
        assignment=use_swapped.detach(),
    )
    return total, diagnostics
