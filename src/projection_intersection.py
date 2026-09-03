"""Geometry-aligned multi-link Doppler evidence.

The functions in this module are deliberately parameter free.  A WiFi link
observes a one-dimensional signed projection of a latent two-dimensional
velocity measure.  ``projection_intersection_field`` pulls every link
distribution back to a common velocity hypothesis space *before* any learned
fusion takes place.

This is not a point reconstruction.  Parallel links produce a ridge,
complementary links may localise an intersection, and weak measurements remain
broad.  The accompanying information matrix makes those three cases explicit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ProjectionIntersection:
    """Outputs of the analytic projection-intersection layer."""

    velocity_grid: torch.Tensor
    per_link_log_evidence: torch.Tensor
    joint_log_evidence: torch.Tensor
    joint_probability: torch.Tensor
    scalar_information: torch.Tensor
    information_matrix: torch.Tensor
    information_eigenvalues: torch.Tensor
    temporal_reliability: torch.Tensor
    common_support_compatibility: torch.Tensor


def make_velocity_grid(
    max_speed_m_s: float,
    bins_per_axis: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a square world/body-frame velocity grid with shape ``(M, 2)``."""

    if bins_per_axis < 3:
        raise ValueError("bins_per_axis must be at least 3.")
    axis = torch.linspace(
        -float(max_speed_m_s),
        float(max_speed_m_s),
        int(bins_per_axis),
        device=device,
        dtype=dtype,
    )
    vx, vy = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((vx.reshape(-1), vy.reshape(-1)), dim=-1)


def _sample_frequency_distribution(
    distribution: torch.Tensor,
    projected_hz: torch.Tensor,
    frequencies_hz: torch.Tensor,
) -> torch.Tensor:
    """Linearly sample ``distribution`` at geometry-predicted frequencies.

    ``distribution`` has shape ``(B,N,T,F)`` and ``projected_hz`` has shape
    ``(B,H,N,M)``.  The result has shape ``(B,H,N,T,M)``.
    """

    if distribution.ndim != 4:
        raise ValueError("distribution must have shape (B,N,T,F).")
    if projected_hz.ndim != 4:
        raise ValueError("projected_hz must have shape (B,H,N,M).")
    if frequencies_hz.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional.")
    if distribution.shape[-1] != frequencies_hz.numel():
        raise ValueError("Distribution and frequency-bin counts do not match.")

    frequencies_hz = frequencies_hz.to(
        device=distribution.device, dtype=distribution.dtype
    )
    if frequencies_hz.numel() < 2:
        raise ValueError("At least two Doppler bins are required.")
    spacing = frequencies_hz[1] - frequencies_hz[0]
    if spacing <= 0 or not torch.allclose(
        frequencies_hz[1:] - frequencies_hz[:-1],
        spacing.expand_as(frequencies_hz[1:]),
        rtol=1e-4,
        atol=1e-6,
    ):
        raise ValueError("Doppler bins must be uniformly increasing.")

    continuous_index = (
        projected_hz.to(distribution.dtype) - frequencies_hz[0]
    ) / spacing
    inside = (
        (continuous_index >= 0.0)
        & (continuous_index <= float(frequencies_hz.numel() - 1))
    )
    lower = continuous_index.floor().long().clamp(
        0, frequencies_hz.numel() - 1
    )
    upper = (lower + 1).clamp(0, frequencies_hz.numel() - 1)
    fraction = (continuous_index - lower.to(continuous_index.dtype)).unsqueeze(
        -2
    )

    batch, hypotheses, links, velocity_points = projected_hz.shape
    time_steps = distribution.shape[-2]
    values = distribution[:, None].expand(
        batch, hypotheses, links, time_steps, distribution.shape[-1]
    )
    lower_index = lower.unsqueeze(-2).expand(
        batch, hypotheses, links, time_steps, velocity_points
    )
    upper_index = upper.unsqueeze(-2).expand_as(lower_index)
    sampled = (
        values.gather(-1, lower_index) * (1.0 - fraction)
        + values.gather(-1, upper_index) * fraction
    )
    return sampled * inside.unsqueeze(-2).to(sampled.dtype)


def coherent_scalar_information(
    reference: torch.Tensor,
    tube_mass: torch.Tensor,
    frequencies_hz: torch.Tensor,
    *,
    mass_scale: float = 0.01,
    probability_floor: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-link/time scalar Doppler information.

    The Fisher term measures how strongly a one-dimensional Doppler
    distribution constrains a shift along its signed frequency axis.  It is
    multiplied by the coherent Motion-Tube mass, so an isolated sharp noise
    spike cannot become strong evidence merely because its derivative is high.
    """

    if reference.ndim != 4 or tube_mass.shape != reference.shape[:-1]:
        raise ValueError(
            "reference and tube_mass must have shapes (B,N,T,F) and (B,N,T)."
        )
    frequencies_hz = frequencies_hz.to(
        device=reference.device, dtype=reference.dtype
    )
    spacing = (frequencies_hz[1] - frequencies_hz[0]).abs().clamp_min(1e-6)
    probability = reference.clamp_min(0.0)
    probability = probability / probability.sum(dim=-1, keepdim=True).clamp_min(
        1e-8
    )
    log_probability = (probability + float(probability_floor)).log()
    # ``replicate`` padding of only the final axis is not implemented for
    # every PyTorch build when the input is four-dimensional.
    padded = torch.cat(
        (
            log_probability[..., :1],
            log_probability,
            log_probability[..., -1:],
        ),
        dim=-1,
    )
    derivative = (padded[..., 2:] - padded[..., :-2]) / (2.0 * spacing)
    fisher = torch.sum(probability * derivative.square(), dim=-1)
    reliability = tube_mass / (tube_mass + float(mass_scale))
    return reliability * fisher, reliability


def projection_intersection_field(
    reference: torch.Tensor,
    tube_mass: torch.Tensor,
    q_vectors: torch.Tensor,
    frequencies_hz: torch.Tensor,
    velocity_grid: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    mass_scale: float = 0.01,
    probability_floor: float = 1e-5,
    likelihood_temperature: float = 1.0,
) -> ProjectionIntersection:
    """Build a common latent-velocity evidence field from all active links.

    Args:
        reference: coherent signed Doppler distributions, ``(B,N,T,F)``.
        tube_mass: unnormalised coherent evidence mass, ``(B,N,T)``.
        q_vectors: signed projection vectors in Hz/(m/s), ``(B,H,N,2)``.
        frequencies_hz: uniformly spaced signed Doppler bins, ``(F,)``.
        velocity_grid: continuous velocity hypotheses, ``(M,2)``.
        link_mask: optional active-link mask, ``(B,N)``.

    The independent-link log evidences add only after every link has been
    sampled at the frequency predicted by the *same* velocity hypothesis.
    Consequently the aggregation is permutation invariant and linear in the
    number of links, while retaining signed, multi-modal and time-resolved
    evidence.
    """

    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2).")
    if velocity_grid.ndim != 2 or velocity_grid.shape[-1] != 2:
        raise ValueError("velocity_grid must have shape (M,2).")
    if reference.shape[0] != q_vectors.shape[0]:
        raise ValueError("Batch sizes do not match.")
    if reference.shape[1] != q_vectors.shape[2]:
        raise ValueError("Link counts do not match.")

    batch, _, links, _ = q_vectors.shape
    if link_mask is None:
        link_mask = torch.ones(
            batch, links, device=reference.device, dtype=reference.dtype
        )
    else:
        link_mask = link_mask.to(device=reference.device, dtype=reference.dtype)

    velocity_grid = velocity_grid.to(
        device=q_vectors.device, dtype=q_vectors.dtype
    )
    projected_hz = torch.einsum("bhnc,mc->bhnm", q_vectors, velocity_grid)
    sampled = _sample_frequency_distribution(
        reference, projected_hz, frequencies_hz
    )
    scalar_information, reliability = coherent_scalar_information(
        reference,
        tube_mass,
        frequencies_hz,
        mass_scale=mass_scale,
        probability_floor=probability_floor,
    )
    active_reliability = reliability * link_mask.unsqueeze(-1)
    per_link_log = (sampled + float(probability_floor)).log()
    per_link_log = per_link_log * active_reliability[:, None, :, :, None]
    # Average over available sensors, not over their reliability.  Dividing
    # by the reliability sum would re-amplify a weak interval into a sharp
    # likelihood and erase the very uncertainty Motion-Tube was designed to
    # preserve.  With this normalization a low-mass observation contributes
    # an almost flat log field and therefore leaves a semantic prior intact.
    active_count = link_mask.sum(dim=1).clamp_min(1.0)
    joint_log = per_link_log.sum(dim=2) / active_count[:, None, None, None]
    joint_log = joint_log / max(float(likelihood_temperature), 1e-6)
    joint_probability = torch.softmax(joint_log, dim=-1)
    # The compatibility is one exactly when all individual link likelihoods
    # attain their maxima at a common velocity hypothesis.  It decays with
    # the gap between separate best explanations and the best shared one.
    active = link_mask[:, None, :, None]
    individual_best = (
        per_link_log.max(dim=-1).values * active
    ).sum(dim=2) / active_count[:, None, None]
    common_best = joint_log.max(dim=-1).values
    compatibility_gap = (individual_best - common_best).clamp_min(0.0)
    compatibility = torch.exp(-compatibility_gap)

    active_scalar = scalar_information * link_mask.unsqueeze(-1)
    information = torch.einsum(
        "bnt,bhnc,bhnd->bhtcd",
        active_scalar,
        q_vectors,
        q_vectors,
    )
    eigenvalues = torch.linalg.eigvalsh(information.float()).to(
        information.dtype
    )
    return ProjectionIntersection(
        velocity_grid=velocity_grid,
        per_link_log_evidence=per_link_log,
        joint_log_evidence=joint_log,
        joint_probability=joint_probability,
        scalar_information=active_scalar,
        information_matrix=information,
        information_eigenvalues=eigenvalues,
        temporal_reliability=active_reliability,
        common_support_compatibility=compatibility,
    )


def normalized_entropy(probability: torch.Tensor) -> torch.Tensor:
    """Return entropy on the final axis, normalized to the interval [0, 1]."""

    count = probability.shape[-1]
    if count <= 1:
        return probability.new_zeros(probability.shape[:-1])
    probability = probability.clamp_min(1e-12)
    return -torch.sum(probability * probability.log(), dim=-1) / torch.log(
        probability.new_tensor(float(count))
    )


def atomic_measure_posterior(
    weights: torch.Tensor,
    velocities: torch.Tensor,
    physical_log_evidence: torch.Tensor,
    velocity_grid: torch.Tensor,
    *,
    prior_sigma_m_s: float,
    strength: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Update a complete atomic motion measure with projection evidence.

    Unlike an independent point-wise update, this treats the K weighted atoms
    as one Gaussian-mixture prior.  Every velocity-grid cell is assigned among
    the atoms by a shared responsibility, so multiple atoms cannot all claim
    the same physical evidence without competing for its probability mass.

    The finite-grid, prior-only reconstruction is subtracted explicitly.
    Consequently ``strength=0`` (or a flat likelihood) returns the input
    measure up to floating-point precision, and permuting atoms only permutes
    the returned atoms.
    """

    if prior_sigma_m_s <= 0.0:
        raise ValueError("prior_sigma_m_s must be positive.")
    grid = velocity_grid.to(device=velocities.device, dtype=velocities.dtype)
    squared_distance = (
        velocities.unsqueeze(-2) - grid.view(
            *((1,) * (velocities.ndim - 1)), -1, 2
        )
    ).square().sum(dim=-1)
    component_log = (
        weights.clamp_min(eps).log().unsqueeze(-1)
        - 0.5 * squared_distance / (float(prior_sigma_m_s) ** 2)
    )
    log_prior_grid = torch.logsumexp(component_log, dim=-2)
    responsibilities = torch.softmax(component_log, dim=-2)

    centered_evidence = physical_log_evidence.to(log_prior_grid)
    centered_evidence = centered_evidence - centered_evidence.mean(
        dim=-1, keepdim=True
    )
    prior_grid_probability = torch.softmax(log_prior_grid, dim=-1)
    posterior_grid_probability = torch.softmax(
        log_prior_grid + float(strength) * centered_evidence,
        dim=-1,
    )

    prior_joint = prior_grid_probability.unsqueeze(-2) * responsibilities
    posterior_joint = posterior_grid_probability.unsqueeze(-2) * responsibilities
    prior_mass = prior_joint.sum(dim=-1).clamp_min(eps)
    posterior_mass = posterior_joint.sum(dim=-1).clamp_min(eps)
    prior_mean = torch.einsum("...km,mc->...kc", prior_joint, grid)
    prior_mean = prior_mean / prior_mass.unsqueeze(-1)
    posterior_mean = torch.einsum("...km,mc->...kc", posterior_joint, grid)
    posterior_mean = posterior_mean / posterior_mass.unsqueeze(-1)

    corrected_velocities = velocities + (posterior_mean - prior_mean)
    mass_ratio = posterior_mass / prior_mass
    corrected_weights = weights * mass_ratio
    corrected_weights = corrected_weights / corrected_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(eps)
    correction_norm = (posterior_mean - prior_mean).norm(dim=-1)
    return corrected_weights, corrected_velocities, correction_norm
