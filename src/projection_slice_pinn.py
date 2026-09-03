"""Weak projection-slice physics for latent WiFi motion measures.

The physical law is an integral equation, not a generic smoothness prior.  If
``mu_t`` is a 2-D velocity measure and ``q_n`` is the bistatic path-rate
vector of link ``n``, the link Doppler law is the push-forward

    nu_nt = (v -> q_n^T v)_# mu_t.

Equivalently, their characteristic functions obey the Fourier-slice identity

    phi_nu_nt(tau) = phi_mu_t(tau q_n).

This file evaluates a finite set of low-frequency weak tests directly on the
motion atoms.  It deliberately bypasses the Gaussian DFS renderer: renderer
bandwidth is an engineering visualization choice and is not part of the
push-forward law.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .characteristic_slice_audit import planar_similarity_orbit


def _projective_density_weights(
    q_vectors: torch.Tensor,
    *,
    ridge: float = 0.10,
) -> torch.Tensor:
    """Return leverage weights on the unoriented projection frame.

    Two nearly parallel links sample almost the same Fourier slice.  Equal
    link averaging counts that slice twice and changes the physics merely by
    duplicating a receiver.  Leverage weights approximate density
    compensation on the projective circle, while complementary directions
    retain independent weight.
    """
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    dot = torch.einsum("bhnc,bhmc->bhnm", q, q)
    kernel = 1.0 + 2.0 * dot.square()
    links = q.shape[-2]
    eye = torch.eye(links, device=q.device, dtype=q.dtype).view(
        1, 1, links, links
    )
    inverse = torch.linalg.inv(kernel + float(ridge) * eye)
    leverage = torch.diagonal(
        kernel @ inverse, dim1=-2, dim2=-1
    ).clamp_min(0.0)
    return leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def projection_slice_normal_equation_error(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    num_harmonics: int = 4,
    test_grid_size: int = 5,
    max_speed_m_s: float = 2.5,
    frame_ridge: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Galerkin/normal-equation PINN for the shared motion measure.

    Let ``A_q`` be the finite Fourier-slice observation operator and ``W``
    its projective density compensation.  A physically admissible latent
    measure need not fit every noisy link independently, but it must satisfy

        A_q^* W (A_q mu - y) = 0

    on the observable test space.  This is the weak Euler--Lagrange equation
    of the multi-link inverse problem.  Unlike a per-link DFS loss it:

    * constrains only residuals that can be explained by one *shared* 2-D
      motion measure;
    * leaves the finite-view null space to the semantic M6 prior;
    * does not let duplicated/parallel links dominate complementary views;
    * profiles the unknown zero-Doppler/static mass analytically.

    The adjoint is evaluated on a small fixed velocity test grid.  No learned
    physical adapter, ridge extractor, or target-domain statistic is used.
    """
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if test_grid_size < 3 or test_grid_size % 2 == 0:
        raise ValueError("test_grid_size must be an odd integer >= 3")
    if max_speed_m_s <= 0.0:
        raise ValueError("max_speed_m_s must be positive")

    with torch.autocast(device_type=q_vectors.device.type, enabled=False):
        q = q_vectors.float()
        velocity = motion_velocities.float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        observed = observed_dfs.float().clamp_min(0.0)
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        fmax = doppler_frequencies.detach().float().abs().max().clamp_min(1.0)
        harmonics = torch.arange(
            1, int(num_harmonics) + 1, device=q.device, dtype=q.dtype
        )
        xi = math.pi * harmonics / fmax

        projected_hz = torch.einsum("bhnc,bhtkc->bhntk", q, velocity)
        predicted_phase = projected_hz.unsqueeze(-1) * xi.view(
            1, 1, 1, 1, 1, -1
        )
        predicted = torch.sum(
            weights.unsqueeze(2).unsqueeze(-1)
            * torch.complex(predicted_phase.cos(), predicted_phase.sin()),
            dim=-2,
        )

        observed_phase = (
            doppler_frequencies.detach().float().view(1, 1, 1, -1, 1)
            * xi.view(1, 1, 1, 1, -1)
        )
        observed_characteristic = torch.sum(
            observed.unsqueeze(-1)
            * torch.complex(observed_phase.cos(), observed_phase.sin()),
            dim=-2,
        ).unsqueeze(1)

        # In r=1-phi coordinates, unknown static mass is one non-negative
        # visibility scalar per link and time.  Variable projection removes
        # it before the shared-motion normal equation is tested.
        predicted_residual = 1.0 - predicted
        observed_residual = 1.0 - observed_characteristic
        harmonic_weight = harmonics.reciprocal()
        harmonic_weight = harmonic_weight / harmonic_weight.sum()
        sqrt_harmonic = harmonic_weight.sqrt().view(1, 1, 1, 1, -1)
        pred_weighted = predicted_residual * sqrt_harmonic
        obs_weighted = observed_residual * sqrt_harmonic
        numerator = torch.sum(
            (pred_weighted.conj() * obs_weighted).real, dim=-1
        )
        denominator = torch.sum(pred_weighted.abs().square(), dim=-1).clamp_min(
            1e-8
        )
        visibility = (numerator / denominator).clamp(0.0, 1.0)
        residual = (
            visibility.unsqueeze(-1) * pred_weighted - obs_weighted
        )

        axis = torch.linspace(
            -float(max_speed_m_s),
            float(max_speed_m_s),
            int(test_grid_size),
            device=q.device,
            dtype=q.dtype,
        )
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        test_velocity = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        q_dot_test = torch.einsum("bhnc,jc->bhnj", q, test_velocity)
        adjoint_phase = q_dot_test.unsqueeze(-2) * xi.view(1, 1, 1, -1, 1)
        adjoint_basis = torch.complex(
            adjoint_phase.cos(), -adjoint_phase.sin()
        )
        density = _projective_density_weights(q, ridge=frame_ridge)
        # A^*Wr, shape (B,H,T,J).  One operator hypothesis must explain all
        # synchronized links jointly; no link gets a private latent motion.
        normal_residual = torch.einsum(
            "bhn,bhntr,bhnrj->bhtj",
            density.to(residual.dtype),
            residual,
            adjoint_basis,
        ) / float(num_harmonics)
        squared_norm = normal_residual.abs().square().mean(dim=-1)
        # Bounded influence across time: a corrupted frame cannot dominate an
        # event, but gradients near the physical solution remain quadratic.
        joint_error = torch.log1p(squared_norm / 0.01).mean(dim=-1)
        links = q.shape[-2]
        per_link_error = joint_error.unsqueeze(-1).expand(-1, -1, links)
        evidence = torch.linalg.vector_norm(
            obs_weighted, dim=-1
        ).squeeze(1)

    return (
        per_link_error.to(q_vectors.dtype),
        visibility.to(q_vectors.dtype),
        evidence.to(q_vectors.dtype),
    )


def projection_slice_so2_orbit_error(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    num_harmonics: int = 4,
    quadrature_points: int = 12,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weak projection residual marginalized over the latent SO(2) gauge.

    User orientation is unobserved, hence a body-frame motion measure is only
    identifiable up to one *shared* planar rotation.  The nuisance rotation
    must be common to every synchronized link; allowing each link to choose a
    separate angle would destroy multi-view consistency.  We approximate the
    normalized Haar integral on SO(2) by the periodic trapezoidal rule and
    return the exact log-marginal objective replicated over links so existing
    full-link aggregation preserves it.
    """
    if quadrature_points < 4:
        raise ValueError("quadrature_points must be at least four")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    b, h, n, _ = q_vectors.shape
    angles = (
        2.0
        * math.pi
        * torch.arange(
            quadrature_points,
            device=q_vectors.device,
            dtype=q_vectors.dtype,
        )
        / float(quadrature_points)
    )
    cosine, sine = angles.cos(), angles.sin()
    rotations = torch.stack(
        (
            torch.stack((cosine, -sine), dim=-1),
            torch.stack((sine, cosine), dim=-1),
        ),
        dim=-2,
    )
    # R^T q is equivalent to pushing the body-frame measure by R.  One orbit
    # index is shared by all N links of the event.
    rotated_q = torch.einsum("jdc,bhnc->bhjnd", rotations, q_vectors)
    rotated_q = rotated_q.reshape(b, h * quadrature_points, n, 2)
    weights = (
        motion_weights.unsqueeze(2)
        .expand(-1, -1, quadrature_points, -1, -1)
        .reshape(b, h * quadrature_points, *motion_weights.shape[2:])
    )
    velocities = (
        motion_velocities.unsqueeze(2)
        .expand(-1, -1, quadrature_points, -1, -1, -1)
        .reshape(b, h * quadrature_points, *motion_velocities.shape[2:])
    )
    per_link, visibility, evidence = projection_slice_characteristic_error(
        rotated_q,
        weights,
        velocities,
        observed_dfs,
        doppler_frequencies,
        num_harmonics=num_harmonics,
        component_mode="signed_complex",
    )
    per_link = per_link.reshape(b, h, quadrature_points, n)
    joint = per_link.mean(dim=-1)
    tau = float(temperature)
    marginal = -tau * (
        torch.logsumexp(-joint / tau, dim=2)
        - math.log(float(quadrature_points))
    )
    # Replication makes the downstream mean over links equal the joint Haar
    # marginal; no link is allowed to pick its own latent orientation.
    marginal_per_link = marginal.unsqueeze(-1).expand(-1, -1, n)
    visibility = visibility.reshape(
        b, h, quadrature_points, n, *visibility.shape[3:]
    ).mean(dim=2)
    return marginal_per_link, visibility, evidence


def projection_slice_similarity_orbit_error(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    num_harmonics: int = 4,
    rotation_points: int = 8,
    log_scales: tuple[float, ...] = (-0.45, 0.0, 0.45),
    include_reflection: bool = True,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Physical likelihood on the similarity orbit of a canonical measure.

    A semantics-only motion decoder is free to choose one global planar gauge:
    its axes, handedness and unit scale need not initially equal world velocity
    coordinates.  Treating that gauge as known made earlier projection losses
    force an arbitrary source-domain chart onto the atoms.  This objective
    instead marginalizes one *event-shared* similarity transform and asks only
    whether a single transformed measure can explain every synchronized link.

    The nuisance transform is shared across links and time.  It can therefore
    absorb a coordinate convention, but cannot give each receiver a private
    explanation or erase the relative geometry of the projection frame.
    """
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    b, h, n, _ = q_vectors.shape
    expanded_q, gauges = planar_similarity_orbit(
        q_vectors,
        rotation_points=rotation_points,
        log_scales=log_scales,
        include_reflection=include_reflection,
    )
    g = gauges.shape[0]
    expanded_weights = motion_weights.repeat_interleave(g, dim=1)
    expanded_velocities = motion_velocities.repeat_interleave(g, dim=1)
    per_link, visibility, evidence = projection_slice_characteristic_error(
        expanded_q,
        expanded_weights,
        expanded_velocities,
        observed_dfs,
        doppler_frequencies,
        num_harmonics=num_harmonics,
        component_mode="signed_complex",
    )
    per_link = per_link.reshape(b, h, g, n)
    # The physical event likelihood is formed before nuisance marginalization:
    # one gauge must explain all links jointly.  Replicating the resulting
    # event score keeps the existing masked-link mean exactly unchanged.
    joint = per_link.mean(dim=-1)
    tau = float(temperature)
    marginal = -tau * (
        torch.logsumexp(-joint / tau, dim=2) - math.log(float(g))
    )
    marginal_per_link = marginal.unsqueeze(-1).expand(-1, -1, n)
    visibility = visibility.reshape(
        b, h, g, n, *visibility.shape[3:]
    ).mean(dim=2)
    return marginal_per_link, visibility, evidence


def projection_slice_gauss_newton_update(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    num_harmonics: int = 4,
    prior_information_ratio: float = 1.0,
    max_update_m_s: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One MAP/Gauss--Newton step on the Fourier-slice integral equation.

    The semantic measure is the prior.  The only optimized physical degree of
    freedom is a common translation of all its supports, i.e. its carrier.
    Therefore the update cannot alter multimodal split structure merely to
    fit radio clutter.  Unknown static/background mass is profiled exactly as
    in :func:`projection_slice_characteristic_error`.

    ``prior_information_ratio`` multiplies the mean observed Fisher
    information.  This makes the damping scale invariant: duplicating every
    projection duplicates both likelihood and prior precision and leaves the
    update unchanged.
    """
    if prior_information_ratio <= 0.0:
        raise ValueError("prior_information_ratio must be positive")
    if max_update_m_s <= 0.0:
        raise ValueError("max_update_m_s must be positive")
    with torch.autocast(device_type=q_vectors.device.type, enabled=False):
        q = q_vectors.detach().float()
        velocity = motion_velocities.float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        observed = observed_dfs.float().clamp_min(0.0)
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if link_mask is None:
            active_links = torch.ones(
                q.shape[0], q.shape[2], device=q.device, dtype=q.dtype
            )
        else:
            if link_mask.shape != (q.shape[0], q.shape[2]):
                raise ValueError(
                    "link_mask must have shape (B,N) matching q_vectors."
                )
            active_links = link_mask.detach().to(device=q.device, dtype=q.dtype)

        fmax = doppler_frequencies.detach().float().abs().max().clamp_min(1.0)
        harmonics = torch.arange(
            1, int(num_harmonics) + 1, device=q.device, dtype=q.dtype
        )
        tau = math.pi * harmonics / fmax
        projected_hz = torch.einsum("bhnc,bhtkc->bhntk", q, velocity)
        phase = projected_hz.unsqueeze(-1) * tau.view(1, 1, 1, 1, 1, -1)
        phi_real = torch.sum(
            weights.unsqueeze(2).unsqueeze(-1) * phase.cos(), dim=-2
        )
        phi_imag = torch.sum(
            weights.unsqueeze(2).unsqueeze(-1) * phase.sin(), dim=-2
        )

        observed_phase = (
            doppler_frequencies.detach().float().view(1, 1, 1, -1, 1)
            * tau.view(1, 1, 1, 1, -1)
        )
        obs_real = torch.sum(
            observed.unsqueeze(-1) * observed_phase.cos(), dim=-2
        ).unsqueeze(1)
        obs_imag = torch.sum(
            observed.unsqueeze(-1) * observed_phase.sin(), dim=-2
        ).unsqueeze(1)

        pred_residual = torch.cat((1.0 - phi_real, -phi_imag), dim=-1)
        obs_residual = torch.cat((1.0 - obs_real, -obs_imag), dim=-1)
        harmonic_weight = harmonics.reciprocal()
        harmonic_weight = harmonic_weight / harmonic_weight.sum()
        coordinate_weight = torch.cat((harmonic_weight, harmonic_weight))
        sqrt_weight = coordinate_weight.sqrt().view(1, 1, 1, 1, -1)
        pred_weighted = pred_residual * sqrt_weight
        obs_weighted = obs_residual * sqrt_weight
        visibility = (
            torch.sum(pred_weighted * obs_weighted, dim=-1)
            / torch.sum(pred_weighted.square(), dim=-1).clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        residual = obs_weighted - visibility.unsqueeze(-1) * pred_weighted

        # d(1-phi)/dc = [tau*q*Im(phi), -tau*q*Re(phi)] in the
        # concatenated real/imag residual chart.  Visibility is a profiled
        # nuisance and is held fixed for this Gauss--Newton step (variable
        # projection / envelope theorem).
        real_jacobian = (
            phi_imag.unsqueeze(-1)
            * tau.view(1, 1, 1, 1, -1, 1)
            * q.unsqueeze(3).unsqueeze(4)
        )
        imag_jacobian = (
            -phi_real.unsqueeze(-1)
            * tau.view(1, 1, 1, 1, -1, 1)
            * q.unsqueeze(3).unsqueeze(4)
        )
        jacobian = torch.cat((real_jacobian, imag_jacobian), dim=-2)
        jacobian = (
            visibility.unsqueeze(-1).unsqueeze(-1)
            * sqrt_weight.unsqueeze(-1)
            * jacobian
        )
        active = active_links[:, None, :, None, None, None]
        jacobian = jacobian * active
        residual = residual * active_links[:, None, :, None, None]
        gram = torch.einsum("bhntdc,bhntde->bhtce", jacobian, jacobian)
        rhs = torch.einsum("bhntdc,bhntd->bhtc", jacobian, residual)
        active_information = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        ridge = (
            float(prior_information_ratio)
            * active_information
            / 2.0
        ).clamp_min(1e-6)
        eye = torch.eye(2, device=q.device, dtype=q.dtype)
        delta = torch.linalg.solve(
            gram + ridge.unsqueeze(-1).unsqueeze(-1) * eye,
            rhs.unsqueeze(-1),
        ).squeeze(-1)
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta = delta * (float(max_update_m_s) / norm).clamp(max=1.0)
        corrected = (velocity + delta.unsqueeze(-2)).clamp(
            -2.5, 2.5
        )
        observable = torch.linalg.solve(
            gram + ridge.unsqueeze(-1).unsqueeze(-1) * eye, gram
        ).diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 2.0
    return (
        corrected.to(motion_velocities.dtype),
        delta.to(motion_velocities.dtype),
        observable.to(motion_velocities.dtype),
    )


def projection_moment_proximal_update(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    zero_bandwidth_hz: float = 2.0,
    prior_information_ratio: float = 2.0,
    max_carrier_update_m_s: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a two-support motion prior onto its observable Doppler carrier.

    This is a data-proximal weak-PINN layer, not a DFS reconstruction loss.
    For the push-forward ``nu_i = (q_i^T)_# mu`` the degree-one and
    degree-one and degree-two Galerkin test functions obey the identities

        E_nu[f]   = q_i^T E_mu[v],
        E_nu[f^2] = q_i^T E_mu[v v^T] q_i.

    The measured DFS may contain a dominant static atom at zero Doppler.  A
    fixed smooth test function ``f^2 / (f^2 + f0^2)`` annihilates that atom;
    its retained mass is also the confidence of the weak measurement.  The
    semantic inverse remains the proximal prior.  Only the uniquely defined
    range component of the first-order frame is corrected.  Degree-two data
    are intentionally not written into a two-support measure: at repeated
    eigenvalues its principal axis is not identifiable.  The split and all
    finite-view null-space components therefore remain unchanged.

    Exactly two supports are required because the M6 carrier/split measure is
    the smallest measure that has an independent mean and rank-one covariance.
    No learned physical adapter, class label, or target-domain statistic is
    used in this update.
    """
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if motion_weights.ndim != 4 or motion_weights.shape[-1] != 2:
        raise ValueError("motion_weights must have shape (B,H,T,2)")
    if motion_velocities.shape != motion_weights.shape + (2,):
        raise ValueError("motion_velocities must have shape (B,H,T,2,2)")
    if observed_dfs.ndim != 4:
        raise ValueError("observed_dfs must have shape (B,N,T,F)")
    if doppler_frequencies.ndim != 1:
        raise ValueError("doppler_frequencies must be one-dimensional")
    if zero_bandwidth_hz <= 0.0:
        raise ValueError("zero_bandwidth_hz must be positive")
    if prior_information_ratio <= 0.0:
        raise ValueError("prior_information_ratio must be positive")

    output_dtype = motion_velocities.dtype
    with torch.autocast(device_type=q_vectors.device.type, enabled=False):
        q = q_vectors.detach().float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        velocity = motion_velocities.float()
        observed = observed_dfs.detach().float().clamp_min(0.0)
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        batch, hypotheses, links, _ = q.shape
        if observed.shape[:3] != (
            batch,
            links,
            motion_weights.shape[2],
        ):
            raise ValueError("DFS batch/link/time axes do not match motion")
        if observed.shape[-1] != doppler_frequencies.numel():
            raise ValueError("DFS frequency axis does not match frequency bins")
        if link_mask is None:
            active = torch.ones(batch, links, device=q.device, dtype=q.dtype)
        else:
            if link_mask.shape != (batch, links):
                raise ValueError("link_mask must have shape (B,N)")
            active = link_mask.detach().to(device=q.device, dtype=q.dtype)

        # A small fixed local average reduces isolated packet artefacts without
        # extracting a learned ridge or imposing a hand-crafted trajectory.
        steps, bins = observed.shape[-2:]
        smoothed = F.avg_pool2d(
            observed.reshape(batch * links, 1, steps, bins),
            kernel_size=(3, 3),
            stride=1,
            padding=(1, 1),
        ).reshape(batch, links, steps, bins)
        smoothed = smoothed / smoothed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        frequency = doppler_frequencies.detach().float().to(q.device)
        highpass_test = frequency.square() / (
            frequency.square() + float(zero_bandwidth_hz) ** 2
        )
        moving_measure = smoothed * highpass_test.view(1, 1, 1, -1)
        moving_mass = moving_measure.sum(dim=-1)
        moving_measure = moving_measure / moving_mass.unsqueeze(-1).clamp_min(1e-8)
        observed_first = torch.sum(
            moving_measure * frequency.view(1, 1, 1, -1), dim=-1
        )
        observed_second = torch.sum(
            moving_measure * frequency.square().view(1, 1, 1, -1), dim=-1
        )

        # A signed first moment is reliable only when the moving measure is
        # not nearly mirror symmetric.  The even second moment remains useful
        # for simultaneous approaching/receding components such as Clap.
        signed_coherence = observed_first.abs() / observed_second.sqrt().clamp_min(1e-6)
        first_reliability = (
            moving_mass * signed_coherence.clamp(0.0, 1.0) * active.unsqueeze(-1)
        )

        prior_mean = torch.sum(weights.unsqueeze(-1) * velocity, dim=-2)
        predicted_first = torch.einsum("bhnc,bhtc->bhnt", q, prior_mean)
        first_residual = observed_first[:, None] - predicted_first
        gram1 = torch.einsum(
            "bnt,bhnc,bhnd->bhtcd", first_reliability, q, q
        )
        rhs1 = torch.einsum(
            "bnt,bhnc,bhnt->bhtc", first_reliability, q, first_residual
        )
        eye2 = torch.eye(2, device=q.device, dtype=q.dtype)
        ridge1 = (
            float(prior_information_ratio)
            * gram1.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            / 2.0
        ).clamp_min(1e-6)
        carrier_delta = torch.linalg.solve(
            gram1 + ridge1.unsqueeze(-1).unsqueeze(-1) * eye2,
            rhs1.unsqueeze(-1),
        ).squeeze(-1)
        delta_norm = carrier_delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        carrier_delta = carrier_delta * (
            float(max_carrier_update_m_s) / delta_norm
        ).clamp(max=1.0)
        # Degree two is deliberately *not* written back.  With two supports,
        # an isotropic or weakly observed covariance has no unique principal
        # axis; selecting one would inject an arbitrary physical direction.
        # The M6 split therefore remains the semantic/null-space completion,
        # while the uniquely observable carrier is translated as one measure.
        corrected = (velocity + carrier_delta.unsqueeze(-2)).clamp(-2.5, 2.5)

        observable1 = torch.linalg.solve(
            gram1 + ridge1.unsqueeze(-1).unsqueeze(-1) * eye2, gram1
        ).diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 2.0
        observability = observable1

    return (
        corrected.to(output_dtype),
        carrier_delta.to(output_dtype),
        observability.to(output_dtype),
    )


def projection_central_moment_proximal_chart(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    zero_bandwidth_hz: float = 2.0,
    prior_information_ratio: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the prior mean/covariance chart onto observed link moments.

    For ``nu_i=(q_i^T)_# mu``, ``E[nu_i]=q_i^T m`` and
    ``Var(nu_i)=q_i^T C q_i``.  These are linear frames on the vector ``m``
    and the symmetric-matrix chart ``(Cxx,Cxy,Cyy)``.  Ridge projection
    changes only their finite-view observable subspaces and retains the
    semantic prior in the nullspace.  The moment chart is returned directly:
    decomposing a partially observed covariance back into two velocity
    supports would choose a non-identifiable eigenframe.

    A fixed high-pass weak test annihilates exact zero-Doppler static mass.
    The geometry and observation are stopped; no learned physical adapter or
    class label participates in this analytic update.
    """
    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if motion_weights.ndim != 4:
        raise ValueError("motion_weights must have shape (B,H,T,K)")
    if motion_velocities.shape != motion_weights.shape + (2,):
        raise ValueError("motion_velocities must have shape (B,H,T,K,2)")
    if observed_dfs.ndim != 4:
        raise ValueError("observed_dfs must have shape (B,N,T,F)")
    if doppler_frequencies.ndim != 1:
        raise ValueError("doppler_frequencies must be one-dimensional")
    if zero_bandwidth_hz <= 0.0 or prior_information_ratio <= 0.0:
        raise ValueError("bandwidth and prior information ratio must be positive")

    output_dtype = motion_velocities.dtype
    with torch.autocast(device_type=q_vectors.device.type, enabled=False):
        q = q_vectors.detach().float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        velocity = motion_velocities.float()
        observed = observed_dfs.detach().float().clamp_min(0.0)
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        batch, hypotheses, links, _ = q.shape
        steps = weights.shape[2]
        if observed.shape[:3] != (batch, links, steps):
            raise ValueError("DFS batch/link/time axes do not match motion")
        if observed.shape[-1] != doppler_frequencies.numel():
            raise ValueError("DFS frequency axis does not match frequency bins")
        if link_mask is None:
            active = torch.ones(batch, links, device=q.device, dtype=q.dtype)
        else:
            if link_mask.shape != (batch, links):
                raise ValueError("link_mask must have shape (B,N)")
            active = link_mask.detach().to(device=q.device, dtype=q.dtype)

        bins = observed.shape[-1]
        smoothed = F.avg_pool2d(
            observed.reshape(batch * links, 1, steps, bins),
            kernel_size=(3, 3), stride=1, padding=(1, 1),
        ).reshape(batch, links, steps, bins)
        smoothed = smoothed / smoothed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        frequency = doppler_frequencies.detach().float().to(q.device)
        highpass = frequency.square() / (
            frequency.square() + float(zero_bandwidth_hz) ** 2
        )
        moving = smoothed * highpass.view(1, 1, 1, -1)
        moving_mass = moving.sum(dim=-1)
        moving = moving / moving_mass.unsqueeze(-1).clamp_min(1e-8)
        observed_mean = torch.sum(
            moving * frequency.view(1, 1, 1, -1), dim=-1
        )
        observed_second = torch.sum(
            moving * frequency.square().view(1, 1, 1, -1), dim=-1
        )
        observed_variance = (observed_second - observed_mean.square()).clamp_min(0.0)

        prior_mean = torch.sum(weights.unsqueeze(-1) * velocity, dim=-2)
        centered = velocity - prior_mean.unsqueeze(-2)
        prior_covariance = torch.einsum(
            "bhtk,bhtkc,bhtkd->bhtcd", weights, centered, centered
        )
        prior_cov_chart = torch.stack(
            (prior_covariance[..., 0, 0], prior_covariance[..., 0, 1],
             prior_covariance[..., 1, 1]), dim=-1,
        )

        signed_coherence = observed_mean.abs() / observed_second.sqrt().clamp_min(1e-6)
        first_weight = moving_mass * signed_coherence.clamp(0.0, 1.0) * active.unsqueeze(-1)
        second_weight = moving_mass * active.unsqueeze(-1)

        # Work in velocity units.  With raw Hz/(m/s) vectors, scaling the
        # ridge by trace(Q'WQ) makes weak and strong evidence produce nearly
        # the same shrinkage.  Unit directions plus a fixed prior precision
        # give the correct Bayesian/data-proximal limit: weak or missing links
        # cause the update to vanish, while complementary links accumulate
        # Fisher information.
        q_scale = q.norm(dim=-1).clamp_min(1e-6)
        unit_q = q / q_scale.unsqueeze(-1)
        observed_velocity_mean = observed_mean[:, None] / q_scale.unsqueeze(-1)
        predicted_mean = torch.einsum("bhnc,bhtc->bhnt", unit_q, prior_mean)
        mean_residual = observed_velocity_mean - predicted_mean
        gram1 = torch.einsum("bnt,bhnc,bhnd->bhtcd", first_weight, unit_q, unit_q)
        rhs1 = torch.einsum(
            "bnt,bhnc,bhnt->bhtc", first_weight, unit_q, mean_residual
        )
        eye2 = torch.eye(2, device=q.device, dtype=q.dtype)
        ridge1 = torch.full_like(
            gram1[..., 0, 0], float(prior_information_ratio)
        )
        delta_mean = torch.linalg.solve(
            gram1 + ridge1.unsqueeze(-1).unsqueeze(-1) * eye2,
            rhs1.unsqueeze(-1),
        ).squeeze(-1)
        corrected_mean = prior_mean + delta_mean

        qx, qy = unit_q[..., 0], unit_q[..., 1]
        covariance_frame = torch.stack((qx.square(), 2.0 * qx * qy, qy.square()), dim=-1)
        observed_velocity_variance = (
            observed_variance[:, None] / q_scale.square().unsqueeze(-1)
        )
        predicted_variance = torch.einsum(
            "bhnr,bhtr->bhnt", covariance_frame, prior_cov_chart
        )
        variance_residual = observed_velocity_variance - predicted_variance
        gram2 = torch.einsum(
            "bnt,bhnr,bhns->bhtrs", second_weight, covariance_frame, covariance_frame
        )
        rhs2 = torch.einsum(
            "bnt,bhnr,bhnt->bhtr", second_weight, covariance_frame, variance_residual
        )
        eye3 = torch.eye(3, device=q.device, dtype=q.dtype)
        ridge2 = torch.full_like(
            gram2[..., 0, 0], float(prior_information_ratio)
        )
        delta_cov = torch.linalg.solve(
            gram2 + ridge2.unsqueeze(-1).unsqueeze(-1) * eye3,
            rhs2.unsqueeze(-1),
        ).squeeze(-1)
        corrected_cov_chart = prior_cov_chart + delta_cov

        covariance = torch.stack(
            (torch.stack((corrected_cov_chart[..., 0], corrected_cov_chart[..., 1]), dim=-1),
             torch.stack((corrected_cov_chart[..., 1], corrected_cov_chart[..., 2]), dim=-1)),
            dim=-2,
        )
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        covariance = torch.einsum(
            "...ci,...i,...di->...cd", eigenvectors, eigenvalues.clamp_min(0.0), eigenvectors
        )
        corrected_cov_chart = torch.stack(
            (covariance[..., 0, 0], covariance[..., 0, 1], covariance[..., 1, 1]), dim=-1
        )
        observable1 = torch.linalg.solve(
            gram1 + ridge1.unsqueeze(-1).unsqueeze(-1) * eye2, gram1
        ).diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 2.0
        observable2 = torch.linalg.solve(
            gram2 + ridge2.unsqueeze(-1).unsqueeze(-1) * eye3, gram2
        ).diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 3.0

    return (corrected_mean.to(output_dtype), corrected_cov_chart.to(output_dtype),
            observable1.to(output_dtype), observable2.to(output_dtype))


def projection_slice_characteristic_error(
    q_vectors: torch.Tensor,
    motion_weights: torch.Tensor,
    motion_velocities: torch.Tensor,
    observed_dfs: torch.Tensor,
    doppler_frequencies: torch.Tensor,
    *,
    num_harmonics: int = 4,
    component_mode: str = "signed_complex",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the weak push-forward residual for every operator and link.

    Parameters
    ----------
    q_vectors:
        Bistatic vectors with shape ``(B,H,N,2)`` in Hz/(m/s).
    motion_weights, motion_velocities:
        Atomic 2-D motion measure with shapes ``(B,H,T,K)`` and
        ``(B,H,T,K,2)``.
    observed_dfs:
        Measured per-frame Doppler probability measure ``(B,N,T,F)``.

    The measured DFS contains an unknown zero-Doppler component:

        nu_obs = (1-eta) delta_0 + eta nu_motion.

    In characteristic coordinates ``r=1-phi``, this becomes
    ``r_obs = eta r_motion``.  We profile the scalar ``eta`` analytically for
    each link and frame.  Consequently, weak/static evidence leaves a large
    feasible set instead of forcing a hallucinated zero velocity, while the
    complex phase retains the sign of visible Doppler motion.
    """
    if q_vectors.ndim not in {4, 5, 6} or q_vectors.shape[-1] != 2:
        raise ValueError(
            "q_vectors must have shape (B,H,N,2), (B,H,N,T,2), or "
            "(B,H,N,T,K,2)"
        )
    if motion_weights.ndim != 4:
        raise ValueError("motion_weights must have shape (B,H,T,K)")
    if motion_velocities.shape != motion_weights.shape + (2,):
        raise ValueError("motion_velocities must have shape (B,H,T,K,2)")
    if observed_dfs.ndim != 4:
        raise ValueError("observed_dfs must have shape (B,N,T,F)")
    if doppler_frequencies.ndim != 1:
        raise ValueError("doppler_frequencies must be one-dimensional")
    if observed_dfs.shape[-1] != doppler_frequencies.numel():
        raise ValueError("DFS frequency axis does not match frequency bins")
    if num_harmonics <= 0:
        raise ValueError("num_harmonics must be positive")
    if component_mode not in {"signed_complex", "orientation_quotient_even"}:
        raise ValueError(
            "component_mode must be 'signed_complex' or "
            f"'orientation_quotient_even', got {component_mode!r}"
        )

    with torch.autocast(device_type=q_vectors.device.type, enabled=False):
        q = q_vectors.float()
        velocity = motion_velocities.float()
        weights = motion_weights.float().clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        observed = observed_dfs.float().clamp_min(0.0)
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        fmax = doppler_frequencies.detach().float().abs().max().clamp_min(1.0)
        harmonics = torch.arange(
            1,
            int(num_harmonics) + 1,
            device=q.device,
            dtype=q.dtype,
        )
        # tau_k = k/(2 f_max), so 2*pi*tau_k*f = pi*k*f/f_max.
        if q.ndim == 4:
            projected_hz = torch.einsum(
                "bhnc,bhtkc->bhntk", q, velocity
            )
        elif q.ndim == 5:
            if q.shape[3] != velocity.shape[2]:
                raise ValueError(
                    "dynamic q time dimension must match motion time"
                )
            projected_hz = torch.einsum(
                "bhntc,bhtkc->bhntk", q, velocity
            )
        else:
            if q.shape[3:5] != velocity.shape[2:4]:
                raise ValueError(
                    "atomwise dynamic q time/atom dimensions must match "
                    "the motion measure"
                )
            # Each quadrature support is an equivalent moving scatterer.  Its
            # own integrated path changes its Tx/Rx eikonal gradient.  Using
            # one barycentric q here would erase simultaneous opposite motion
            # whenever the carrier mean cancels (for example, Clap).
            projected_hz = torch.einsum(
                "bhntkc,bhtkc->bhntk", q, velocity
            )
        predicted_phase = (
            math.pi
            * projected_hz.unsqueeze(-1)
            / fmax
            * harmonics.view(1, 1, 1, 1, 1, -1)
        )
        predicted_real = torch.sum(
            weights.unsqueeze(2).unsqueeze(-1) * predicted_phase.cos(),
            dim=-2,
        )
        predicted_imag = torch.sum(
            weights.unsqueeze(2).unsqueeze(-1) * predicted_phase.sin(),
            dim=-2,
        )

        observed_phase = (
            math.pi
            * doppler_frequencies.detach().float().view(1, 1, 1, -1, 1)
            / fmax
            * harmonics.view(1, 1, 1, 1, -1)
        )
        observed_real = torch.sum(
            observed.unsqueeze(-1) * observed_phase.cos(), dim=-2
        )
        observed_imag = torch.sum(
            observed.unsqueeze(-1) * observed_phase.sin(), dim=-2
        )

        if component_mode == "orientation_quotient_even":
            # Unknown body orientation includes the exact gauge q ~ -q.
            # cos(tau q^T v) is invariant on that quotient whereas the sine
            # component changes sign.  Constraining only the even component
            # prevents a source-domain sign convention from becoming a false
            # physical anchor.  Signed evidence remains available to M6's
            # semantic encoder; it is merely excluded from this PINN residual.
            predicted_residual = 1.0 - predicted_real
            observed_residual = (1.0 - observed_real).unsqueeze(1)
        else:
            predicted_residual = torch.cat(
                (1.0 - predicted_real, -predicted_imag), dim=-1
            )
            observed_residual = torch.cat(
                (1.0 - observed_real, -observed_imag), dim=-1
            ).unsqueeze(1)

        harmonic_weight = harmonics.reciprocal()
        harmonic_weight = harmonic_weight / harmonic_weight.sum()
        coordinate_weight = (
            harmonic_weight
            if component_mode == "orientation_quotient_even"
            else torch.cat((harmonic_weight, harmonic_weight))
        )
        sqrt_weight = coordinate_weight.sqrt().view(1, 1, 1, 1, -1)
        predicted_weighted = predicted_residual * sqrt_weight
        observed_weighted = observed_residual * sqrt_weight

        numerator = torch.sum(
            predicted_weighted * observed_weighted, dim=-1
        )
        denominator = torch.sum(
            predicted_weighted.square(), dim=-1
        ).clamp_min(1e-8)
        visibility = (numerator / denominator).clamp(0.0, 1.0)
        residual = (
            observed_weighted
            - visibility.unsqueeze(-1) * predicted_weighted
        )

        # The bounded influence is the weak-PINN analogue of a robust test
        # function: one corrupted DFS frame cannot dominate a whole event.
        squared_norm = torch.sum(residual.square(), dim=-1)
        frame_error = torch.log1p(squared_norm / 0.01)
        per_link_error = frame_error.mean(dim=-1)
        evidence = torch.linalg.vector_norm(observed_weighted, dim=-1).squeeze(1)

    return (
        per_link_error.to(q_vectors.dtype),
        visibility.to(q_vectors.dtype),
        evidence.to(q_vectors.dtype),
    )
