"""Set-valued projected-motion support physics for synchronized WiFi links.

First-principles observation model
----------------------------------
For one link ``i`` the dynamic Doppler measure is more accurately written as

    nu_i,t = (q_i^T)_# [w_i,t(v) mu_t(dv)] + clutter_i,t,

where ``mu_t`` is shared human kinematics but ``w_i,t`` is a link-dependent
scattering/visibility field.  Consequently different links do *not* share
the first or second moment of one common weighted velocity distribution.
What survives the unknown visibility field is a weaker, set-valued law: every
reliable observed signed speed must be explainable by the projection of a
shared finite velocity support.

This module implements exactly that invariant.  It never reconstructs a DFS
image and it never equates link-specific mixture weights.  Full-link physics
is a synchronized support-feasibility test.  Predictive LOO physics conditions
on retained links and marginalizes the exact projection null space into an
interval before scoring the held-out observation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .signed_projection_uot import dfs_to_signed_velocity_observation


@dataclass(frozen=True)
class ProjectedSupportObservation:
    """Directional barycentres and ambiguity intervals of foreground motion."""

    anchors: torch.Tensor
    radii: torch.Tensor
    reliability: torch.Tensor
    speed_bins_m_s: torch.Tensor


@dataclass(frozen=True)
class FullSupportFeasibilityResult:
    loss: torch.Tensor
    candidate_energy: torch.Tensor
    quantization_error: torch.Tensor
    reliability: torch.Tensor
    effective_rank: torch.Tensor


@dataclass(frozen=True)
class CoherentMotionWitnessResult:
    """Geometry-certified motion witnesses triangulated from real links."""

    loss: torch.Tensor
    witness_residual: torch.Tensor
    certificate: torch.Tensor
    effective_redundancy: torch.Tensor
    witness: torch.Tensor | None = None
    witness_evidence: torch.Tensor | None = None


@dataclass(frozen=True)
class PredictiveLOOSupportResult:
    loss: torch.Tensor
    per_fold_loss: torch.Tensor
    source_energy: torch.Tensor
    held_out_energy: torch.Tensor
    held_out_observability: torch.Tensor


def dfs_to_projected_support_observation(
    dfs_distribution: torch.Tensor,
    doppler_frequencies_hz: torch.Tensor,
    wavelength_m: float,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
) -> ProjectedSupportObservation:
    """Extract a conservative foreground core without inventing a ridge.

    Temporal background quantiles define lower/centre/upper foreground
    measures.  Each is reduced to one negative- and one positive-Doppler
    barycentre.  A barycentre is invariant to within-side spectral spreading
    and is guaranteed to lie in the convex hull of visible projected body
    velocities.  The quantile variants provide its error interval.  No hard
    motion/rest decision, peak picker or sinusoidal trajectory prior is used.
    """

    ambiguity = dfs_to_signed_velocity_observation(
        dfs_distribution,
        doppler_frequencies_hz,
        wavelength_m,
        background_quantiles=background_quantiles,
        mass_penalty=1.0,
    )
    speed = ambiguity.speed_bins_m_s.to(ambiguity.centre)

    def directional(measure: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = []
        masses = []
        for mask in (speed < 0.0, speed > 0.0):
            selected = measure * mask.to(measure)
            mass = selected.sum(dim=-1)
            mean = torch.sum(selected * speed, dim=-1) / mass.clamp_min(1e-8)
            mean = torch.where(mass > 1e-8, mean, torch.zeros_like(mean))
            values.append(mean)
            masses.append(mass)
        return torch.stack(values, dim=-1), torch.stack(masses, dim=-1)

    lower_anchor, lower_mass = directional(ambiguity.lower)
    centre_anchor, centre_mass = directional(ambiguity.centre)
    upper_anchor, upper_mass = directional(ambiguity.upper)
    radius = torch.maximum(
        (lower_anchor - centre_anchor).abs(),
        (upper_anchor - centre_anchor).abs(),
    )
    if speed.numel() > 1:
        radius = radius + 0.5 * torch.diff(torch.sort(speed).values).abs().median()
    certainty = lower_mass / upper_mass.clamp_min(1e-8)
    presence = centre_mass / upper_mass.clamp_min(1e-8)
    reliability = torch.sqrt((certainty * presence).clamp_min(0.0))
    reliability = torch.where(
        centre_mass > 1e-8, reliability, torch.zeros_like(reliability)
    )
    return ProjectedSupportObservation(
        anchors=centre_anchor,
        radii=radius,
        reliability=reliability,
        speed_bins_m_s=ambiguity.speed_bins_m_s,
    )


def _motion_support(output) -> torch.Tensor:
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    return velocities.float()


def _frame_leverage(
    rows: torch.Tensor, link_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = link_mask[:, None, :, None].to(rows)
    active = rows * mask
    gram = torch.einsum("bhnd,bhne->bhde", active, active)
    inverse = torch.linalg.pinv(gram, rtol=1e-4)
    leverage = torch.einsum(
        "bhnd,bhde,bhne->bhn", rows, inverse, rows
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


def _projected_rows(model, output, pair_ids: torch.Tensor) -> torch.Tensor:
    rx = model.rx_coord_table[pair_ids]
    # q returned by the model is in Hz per (m/s).  Multiplication by lambda
    # produces the dimensionless signed path-rate row paired with lambda*f.
    return float(model.wavelength_m) * model._projection_vectors(
        output.positions, output.orientations, rx
    ).float()


def _observed_to_support_error(
    projected_support: torch.Tensor,
    observation: ProjectedSupportObservation,
) -> torch.Tensor:
    """Distance from directional evidence intervals to projected convex hull.

    ``projected_support`` is (B,H,N,T,K).  Each observed frequency bin may be
    explained by an arbitrary non-negative mixture of the rest state and the
    two body-part supports.  Such mixtures fill their 1-D convex hull.  This
    analytically removes unknown link-specific visibility weights instead of
    fitting every noisy DFS bin or incorrectly sharing mixture moments.
    """

    rest = torch.zeros_like(projected_support[..., :1])
    completed = torch.cat((rest, projected_support), dim=-1)
    predicted_low = completed.amin(dim=-1).unsqueeze(-1)
    predicted_high = completed.amax(dim=-1).unsqueeze(-1)
    observed_low = observation.anchors[:, None] - observation.radii[:, None]
    observed_high = observation.anchors[:, None] + observation.radii[:, None]
    gap = (
        (predicted_low - observed_high).clamp_min(0.0)
        + (observed_low - predicted_high).clamp_min(0.0)
    )
    bins = observation.speed_bins_m_s.to(projected_support)
    scale = max(float(bins.abs().max().item()), 1e-6)
    return (gap / scale).square()


def _candidate_support_energy(
    model,
    output,
    observation: ProjectedSupportObservation,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    evidence_mode: str = "leverage",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = _projected_rows(model, output, pair_ids)
    support = _motion_support(output)
    projected = torch.einsum("bhnc,bhtkc->bhntk", rows, support)
    per_link_time = _observed_to_support_error(projected, observation)
    leverage, rank = _frame_leverage(rows, link_mask)
    if evidence_mode == "leverage":
        geometry_weight = leverage
    elif evidence_mode == "overidentification":
        # Diagonal of I-H for the projection design matrix.  This is the
        # portion of a link observation that cannot be fitted merely because
        # a 2-D velocity has two free coordinates.  Therefore:
        #   * two independent links in 2-D receive zero physical weight;
        #   * a third non-collinear link contributes one over-identifying
        #     degree of freedom in total;
        #   * repeated/collinear links only test their mutual consistency.
        # This is the GMM over-identification principle, applied pointwise to
        # the bistatic projection frame.  It prevents a just-determined
        # inverse from being mistaken for independently verified physics.
        geometry_weight = (1.0 - leverage).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unsupported support evidence mode: {evidence_mode}")
    evidence = (
        geometry_weight.unsqueeze(-1).unsqueeze(-1)
        * observation.reliability[:, None]
        * link_mask[:, None, :, None, None].to(per_link_time)
    )
    energy = (evidence * per_link_time).sum(dim=(2, 3, 4)) / evidence.sum(
        dim=(2, 3, 4)
    ).clamp_min(1e-8)
    return energy, per_link_time, rank


def full_link_motion_support_feasibility(
    model,
    output,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    operator_temperature: float = 0.05,
    evidence_mode: str = "leverage",
) -> FullSupportFeasibilityResult:
    """Fit one shared velocity support, not one shared scattering measure."""

    if link_mask is None:
        link_mask = torch.ones_like(pair_ids, dtype=torch.float32)
    target = model._target_dfs_distribution(dfs)
    observation = dfs_to_projected_support_observation(
        target,
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    energy, per_link_time, rank = _candidate_support_energy(
        model,
        output,
        observation,
        pair_ids,
        link_mask,
        evidence_mode=evidence_mode,
    )
    return FullSupportFeasibilityResult(
        loss=_uniform_prior_soft_min(energy, operator_temperature).mean(),
        candidate_energy=energy,
        quantization_error=per_link_time,
        reliability=observation.reliability,
        effective_rank=rank,
    )


def full_link_coherent_motion_witness(
    model,
    output,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    sign_temperature: float = 0.10,
    operator_temperature: float = 0.05,
    conditioned_certificate: bool = False,
    preserve_certificate_mass: bool = False,
) -> CoherentMotionWitnessResult:
    """Anchor latent supports only to over-identified observed motion.

    At one time instant a DFS may contain a negative and/or positive dominant
    moving component.  Which side belongs to a common body part is hidden.
    For every sign assignment across synchronized links we therefore solve

        v_hat = argmin_v sum_i w_i |q_i^T v - s_i|^2,

    and evaluate its *over-identifying* residual after accounting for the
    observed ambiguity interval.  With two independent rows in 2-D the
    residual has zero degrees of freedom and the loss abstains.  With three
    or more compatible views, only sign assignments that the observations
    themselves certify can anchor a predicted motion support.  This prevents
    an unreliable/noisy DFS branch from becoming a physical label merely by
    being present.
    """

    if link_mask is None:
        link_mask = torch.ones_like(pair_ids, dtype=torch.float32)
    target = model._target_dfs_distribution(dfs)
    observation = dfs_to_projected_support_observation(
        target,
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    rows = _projected_rows(model, output, pair_ids)
    batch, hypotheses, links, dimensions = rows.shape
    if dimensions != 2:
        raise ValueError("Coherent witnesses currently require 2-D geometry.")

    # Enumerating the 2^N signed branches is not a learned search: it is the
    # exact finite marginalization of the unknown visible Doppler direction.
    pattern_ids = torch.arange(2**links, device=rows.device)
    bit_ids = torch.arange(links, device=rows.device)
    patterns = ((pattern_ids[:, None] >> bit_ids[None]) & 1).long()
    num_patterns = patterns.shape[0]

    def select_side(values: torch.Tensor) -> torch.Tensor:
        # values: (B,N,T,2) -> (B,P,N,T)
        expanded = values[:, None].expand(-1, num_patterns, -1, -1, -1)
        index = patterns[None, :, :, None, None].expand(
            batch, -1, -1, values.shape[2], 1
        )
        return torch.gather(expanded, dim=-1, index=index).squeeze(-1)

    signed_speed = select_side(observation.anchors)
    ambiguity = select_side(observation.radii)
    reliability = select_side(observation.reliability)
    reliability = reliability * link_mask[:, None, :, None].to(reliability)
    # Reliability is an observation certificate, not a trainable attention.
    weight = reliability.detach().square()

    gram = torch.einsum(
        "bhnc,bpnt,bhnd->bhptcd", rows, weight, rows
    )
    rhs = torch.einsum(
        "bhnc,bpnt,bpnt->bhptc", rows, weight, signed_speed
    )
    inverse = torch.linalg.pinv(gram, rtol=1e-4)
    witness = torch.einsum("bhptcd,bhptd->bhptc", inverse, rhs)
    fitted = torch.einsum("bhnc,bhptc->bhpnt", rows, witness)

    speed_bins = observation.speed_bins_m_s.to(rows)
    if speed_bins.numel() > 1:
        resolution = torch.diff(torch.sort(speed_bins).values).abs().median()
    else:
        resolution = rows.new_tensor(float(model.wavelength_m))
    resolution = resolution.clamp_min(1e-6)
    gap = ((fitted - signed_speed[:, None]).abs() - ambiguity[:, None]).clamp_min(0.0)
    residual = (
        weight[:, None] * (gap / resolution).square()
    ).sum(dim=3) / weight[:, None].sum(dim=3).clamp_min(1e-8)

    # n_eff-rank is the number of independent checks left after estimating
    # the 2-D motion.  It is zero for a just-determined inverse.  Detaching the
    # certificate prevents the hidden operator from gaming its own authority.
    n_eff = weight.sum(dim=2).square() / weight.square().sum(dim=2).clamp_min(1e-8)
    detached_gram = gram.detach()
    rank = torch.linalg.matrix_rank(detached_gram, rtol=1e-4).to(n_eff)
    redundancy = (n_eff[:, None] - rank).clamp_min(0.0)
    valid = redundancy.clamp(0.0, 1.0)
    if conditioned_certificate:
        # Closed-form eigenvalues of a symmetric 2x2 Gram matrix avoid the
        # very large batched LAPACK workspace of eigvalsh.  This is exactly
        # the same condition certificate with O(1) scalar arithmetic.
        gram_xx = detached_gram[..., 0, 0]
        gram_xy = 0.5 * (
            detached_gram[..., 0, 1] + detached_gram[..., 1, 0]
        )
        gram_yy = detached_gram[..., 1, 1]
        trace = gram_xx + gram_yy
        discriminant = torch.sqrt(
            ((gram_xx - gram_yy).square() + 4.0 * gram_xy.square()).clamp_min(0.0)
        )
        eigen_max = 0.5 * (trace + discriminant)
        eigen_min = 0.5 * (trace - discriminant)
        frame_condition = (
            eigen_min.clamp_min(0.0) / eigen_max.clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        # A formally consistent sign assignment can still imply an
        # impossible speed when the frame is nearly tangent/ill-conditioned.
        # Such a point is not a physical witness for this bounded latent
        # family.  The bound is declared by the model, not tuned on targets.
        speed_excess = (
            torch.linalg.vector_norm(witness.detach(), dim=-1)
            - math.sqrt(2.0) * float(model.max_speed_m_s)
        ).clamp_min(0.0) / resolution
        speed_admissibility = torch.exp(-0.5 * speed_excess.square())
    else:
        frame_condition = torch.ones_like(valid)
        speed_admissibility = torch.ones_like(valid)
    certificate = (
        valid
        * frame_condition
        * speed_admissibility
        * torch.exp(-0.5 * residual.detach())
    )

    support = _motion_support(output)
    # (B,H,P,T,K): distance from each certified real-motion witness to the
    # nearest unordered latent support.  No slot identity is imposed.
    distance = torch.linalg.vector_norm(
        witness.unsqueeze(-2) - support[:, :, None], dim=-1
    ) / max(float(model.max_speed_m_s), 1e-6)
    distance = distance.amin(dim=-1).square()

    tau_sign = max(float(sign_temperature), 1e-6)
    sign_prior = torch.softmax(-residual.detach() / tau_sign, dim=2)
    evidence = sign_prior * certificate
    if preserve_certificate_mass:
        # Partial-identification risk: an abstaining observation must reduce
        # the total authority of physics, not merely disappear from the
        # denominator.  sign_prior already integrates to one over signed
        # branches, hence division by time (rather than evidence mass) is the
        # Monte-Carlo estimate E[c(Y)d(Y,M)].  The former conditional risk
        # E[d|c>0] incorrectly promoted a rare certified frame to full weight.
        per_hypothesis = (evidence * distance).sum(dim=(2, 3)) / max(
            int(distance.shape[3]), 1
        )
    else:
        per_hypothesis = (evidence * distance).sum(dim=(2, 3)) / evidence.sum(
            dim=(2, 3)
        ).clamp_min(1e-8)
    # Candidates with no certified observation contribute exactly zero; the
    # physical loss abstains rather than selecting a convenient hypothesis.
    has_evidence = (evidence.sum(dim=(2, 3)) > 1e-8).to(per_hypothesis)
    per_hypothesis = per_hypothesis * has_evidence
    tau_h = max(float(operator_temperature), 1e-6)
    valid_hypothesis = has_evidence > 0.0
    masked_score = torch.where(
        valid_hypothesis,
        -per_hypothesis / tau_h,
        torch.full_like(per_hypothesis, -torch.inf),
    )
    valid_count = valid_hypothesis.sum(dim=1)
    per_sample = -tau_h * (
        torch.logsumexp(masked_score, dim=1)
        - valid_count.clamp_min(1).float().log()
    )
    per_sample = torch.where(
        valid_count > 0, per_sample, torch.zeros_like(per_sample)
    )
    loss = per_sample.mean()
    return CoherentMotionWitnessResult(
        loss=loss,
        witness_residual=residual,
        certificate=certificate,
        effective_redundancy=redundancy,
        witness=witness,
        witness_evidence=evidence,
    )


def predictive_loo_from_coherent_witness_set(
    model,
    full_output,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    sign_temperature: float = 0.10,
    operator_temperature: float = 0.05,
    excess_over_full: bool = False,
    certified_full_support_target: bool = False,
) -> PredictiveLOOSupportResult:
    """Predict a measurement-defined physical set from every N-1 inverse.

    The teacher is not the full-link network latent.  It is the set of real
    2-D motion witnesses triangulated from synchronized DFS observations and
    certified by over-identifying residuals.  Hidden operator and sign
    branches remain an unordered set.  Each fold is trained to cover that
    physical set with its own unordered motion supports, so no latent slot or
    inverse gauge is equated across views.

    This implements set-valued held-view prediction:

        W(Y_1:N, R_1:N) subset M_theta(Y_-j, R_-j)

    only where ``W`` is physically certified.  The target construction is
    stop-gradient.  Hence the held observation supervises what the N-1
    inverse must preserve, but cannot be absorbed by moving the target
    operator or by copying a full-link semantic latent.
    """

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return PredictiveLOOSupportResult(zero, empty, empty, empty, empty)

    with torch.no_grad():
        teacher = full_link_coherent_motion_witness(
            model,
            full_output,
            dfs,
            pair_ids,
            background_quantiles=background_quantiles,
            sign_temperature=sign_temperature,
            operator_temperature=operator_temperature,
            conditioned_certificate=True,
            preserve_certificate_mass=True,
        )
    if teacher.witness is None or teacher.witness_evidence is None:
        raise RuntimeError("Coherent witness target was not returned.")
    witness = teacher.witness.detach().permute(0, 3, 1, 2, 4)
    evidence = teacher.witness_evidence.detach()

    if certified_full_support_target:
        # The target is the physically certified all-link solution set, not
        # the raw neural latent.  A hypothesis receives posterior authority
        # only to the extent that its unordered supports cover coherent
        # witnesses extracted from the synchronized measurements.
        full_support = _motion_support(full_output).detach()
        witness_hpt = teacher.witness.detach()
        target_distance = torch.linalg.vector_norm(
            witness_hpt.unsqueeze(-2) - full_support[:, :, None], dim=-1
        ).amin(dim=-1)
        target_distance = (
            target_distance / max(float(model.max_speed_m_s), 1e-6)
        ).square()
        target_risk = (evidence * target_distance).sum(dim=(2, 3)) / max(
            int(target_distance.shape[3]), 1
        )
        valid = evidence.sum(dim=(2, 3)) > 1e-8
        target_score = torch.where(
            valid,
            -target_risk / max(float(operator_temperature), 1e-6),
            torch.full_like(target_risk, -torch.inf),
        )
        posterior = torch.softmax(target_score, dim=1)
        posterior = torch.where(valid, posterior, torch.zeros_like(posterior))
        # Preserve absolute certificate mass so a noisy observation abstains
        # instead of being normalized into a full-strength latent teacher.
        certificate_mass = evidence.sum(dim=(2, 3)) / max(
            int(evidence.shape[2] * evidence.shape[3]), 1
        )
        authority = (posterior * certificate_mass).detach()

        target = full_support.permute(0, 2, 1, 3, 4)
        fold_losses = []
        fold_energies = []
        for fold in folds:
            source = _motion_support(fold).permute(0, 2, 1, 3, 4)
            # One-sided Chamfer distance implements set inclusion: every
            # certified all-link solution must remain representable after one
            # view is hidden, while the underdetermined fold may retain extra
            # null-space candidates without penalty.
            distance = torch.linalg.vector_norm(
                target[:, :, :, :, None, None]
                - source[:, :, None, None],
                dim=-1,
            ).amin(dim=(-1, -2))
            per_hypothesis = (
                distance / max(float(model.max_speed_m_s), 1e-6)
            ).square().mean(dim=(1, 3))
            fold_loss = (authority * per_hypothesis).sum(dim=1)
            fold_losses.append(fold_loss)
            fold_energies.append(per_hypothesis.mean(dim=1))
        per_fold = torch.stack(fold_losses, dim=1)
        fold_energy = torch.stack(fold_energies, dim=1)
        teacher_residual = teacher.witness_residual.mean(dim=(1, 2, 3))
        teacher_redundancy = teacher.effective_redundancy.mean(dim=(1, 2, 3))
        return PredictiveLOOSupportResult(
            loss=per_fold.mean(),
            per_fold_loss=per_fold,
            source_energy=teacher_residual[:, None].expand_as(per_fold),
            held_out_energy=fold_energy,
            held_out_observability=teacher_redundancy[:, None].expand_as(
                per_fold
            ),
        )

    def coverage_risk(candidate_output):
        support = _motion_support(candidate_output).permute(0, 2, 1, 3, 4)
        # (B,T,H_teacher,P,H_fold,K).  Candidate identities are nuisance;
        # a certified real witness is covered by the nearest unordered fold
        # support, regardless of slot or operator numbering.
        distance = torch.linalg.vector_norm(
            witness[:, :, :, :, None, None]
            - support[:, :, None, None],
            dim=-1,
        ).amin(dim=(-1, -2))
        distance = (
            distance / max(float(model.max_speed_m_s), 1e-6)
        ).square().permute(0, 2, 3, 1)
        per_hypothesis = (evidence * distance).sum(dim=(2, 3)) / max(
            int(distance.shape[3]), 1
        )
        has_evidence = evidence.sum(dim=(2, 3)) > 1e-8
        masked_score = torch.where(
            has_evidence,
            -per_hypothesis / max(float(operator_temperature), 1e-6),
            torch.full_like(per_hypothesis, -torch.inf),
        )
        valid_count = has_evidence.sum(dim=1)
        sample_risk = -max(float(operator_temperature), 1e-6) * (
            torch.logsumexp(masked_score, dim=1)
            - valid_count.clamp_min(1).float().log()
        )
        sample_risk = torch.where(
            valid_count > 0, sample_risk, torch.zeros_like(sample_risk)
        )
        return sample_risk, per_hypothesis.mean(dim=1)

    full_reference = None
    if excess_over_full:
        # The all-link output is the nested-information oracle.  Its absolute
        # risk is already paid by the full physical term, so LOO supervises
        # only the additional prediction error caused by hiding one view.
        full_reference, _ = coverage_risk(full_output)
        full_reference = full_reference.detach()

    per_fold_losses = []
    fold_energies = []
    for fold in folds:
        fold_loss, fold_energy = coverage_risk(fold)
        if full_reference is not None:
            fold_loss = (fold_loss - full_reference).clamp_min(0.0)
        per_fold_losses.append(fold_loss)
        fold_energies.append(fold_energy)

    per_fold = torch.stack(per_fold_losses, dim=1)
    fold_energy = torch.stack(fold_energies, dim=1)
    teacher_residual = teacher.witness_residual.mean(dim=(1, 2, 3))
    teacher_redundancy = teacher.effective_redundancy.mean(dim=(1, 2, 3))
    return PredictiveLOOSupportResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=teacher_residual[:, None].expand_as(per_fold),
        held_out_energy=fold_energy,
        held_out_observability=teacher_redundancy[:, None].expand_as(per_fold),
    )


def _held_out_interval_energy(
    centres: torch.Tensor,
    half_width: torch.Tensor,
    observation: ProjectedSupportObservation,
    held_out: int,
) -> torch.Tensor:
    """Score held-out evidence against a union of null-space intervals."""

    width = half_width.unsqueeze(-1).unsqueeze(-1)
    support_low = centres - width
    support_high = centres + width
    rest = torch.zeros_like(support_low[..., :1])
    predicted_low = torch.cat((rest, support_low), dim=-1).amin(dim=-1)
    predicted_high = torch.cat((rest, support_high), dim=-1).amax(dim=-1)
    observed_low = (
        observation.anchors[:, held_out]
        - observation.radii[:, held_out]
    )[:, None]
    observed_high = (
        observation.anchors[:, held_out]
        + observation.radii[:, held_out]
    )[:, None]
    gap = (
        (predicted_low.unsqueeze(-1) - observed_high).clamp_min(0.0)
        + (observed_low - predicted_high.unsqueeze(-1)).clamp_min(0.0)
    )
    bins = observation.speed_bins_m_s.to(centres)
    scale = max(float(bins.abs().max().item()), 1e-6)
    squared = (gap / scale).square()
    evidence = observation.reliability[:, held_out, None]
    return (evidence * squared).sum(dim=(-1, -2)) / evidence.sum(
        dim=(-1, -2)
    ).clamp_min(1e-8)


def predictive_loo_motion_support(
    model,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    conditional_temperature: float = 0.05,
    detach_geometry: bool = False,
    detach_source_posterior: bool = False,
) -> PredictiveLOOSupportResult:
    """Posterior-predict held-out support while marginalizing source nullspace."""

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return PredictiveLOOSupportResult(zero, empty, empty, empty, empty)
    if len(folds) != pair_ids.shape[1]:
        raise ValueError("Expected one fold for each held-out link.")
    observation = dfs_to_projected_support_observation(
        model._target_dfs_distribution(dfs),
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    tau = max(float(conditional_temperature), 1e-6)
    velocity_bound = math.sqrt(2.0) * float(model.max_speed_m_s)
    losses = []
    source_energies = []
    held_energies = []
    observabilities = []
    for held_out, fold in enumerate(folds):
        rows = _projected_rows(model, fold, pair_ids)
        if detach_geometry:
            # Geometry/operator calibration belongs to the independently
            # anchored all-link objective.  A held-view score must not lower
            # its own error by rotating a row or widening its null interval.
            rows = rows.detach()
        source_mask = torch.ones_like(pair_ids, dtype=torch.float32)
        source_mask[:, held_out] = 0.0
        source_energy, _, _ = _candidate_support_energy(
            model, fold, observation, pair_ids, source_mask
        )
        if detach_source_posterior:
            # Retained observations define a nuisance posterior.  Freezing
            # its responsibilities makes the proper held score update the
            # motion support rather than changing which source hypothesis is
            # selected after seeing the prediction error.
            source_energy = source_energy.detach()

        retained = rows * source_mask[:, None, :, None].to(rows)
        gram = torch.einsum("bhnd,bhne->bhde", retained, retained)
        projector = torch.matmul(torch.linalg.pinv(gram, rtol=1e-4), gram)
        held_row = rows[:, :, held_out]
        observable_row = torch.einsum("bhc,bhcd->bhd", held_row, projector)
        null_row = held_row - observable_row
        null_norm = torch.linalg.vector_norm(null_row, dim=-1)
        held_norm = torch.linalg.vector_norm(held_row, dim=-1).clamp_min(1e-8)
        observability = (
            1.0 - null_norm.square() / held_norm.square()
        ).clamp(0.0, 1.0)

        support = _motion_support(fold)
        centres = torch.einsum("bhc,bhtkc->bhtk", observable_row, support)
        width = null_norm * velocity_bound
        held_energy = _held_out_interval_energy(
            centres, width, observation, held_out
        )
        log_source = torch.logsumexp(-source_energy / tau, dim=1)
        log_joint = torch.logsumexp(
            -(source_energy + held_energy) / tau, dim=1
        )
        losses.append((tau * (log_source - log_joint)).clamp_min(0.0))
        source_energies.append(source_energy.mean(dim=1))
        held_energies.append(held_energy.mean(dim=1))
        observabilities.append(observability.mean(dim=1))

    per_fold = torch.stack(losses, dim=1)
    return PredictiveLOOSupportResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=torch.stack(source_energies, dim=1),
        held_out_energy=torch.stack(held_energies, dim=1),
        held_out_observability=torch.stack(observabilities, dim=1),
    )


def _held_out_support_error(
    centres: torch.Tensor,
    half_width: torch.Tensor,
    observation: ProjectedSupportObservation,
    held_out: int,
) -> torch.Tensor:
    """Unreduced interval error for a held-out signed-speed measure.

    ``centres`` has shape ``(B,H,T,K)`` and ``half_width`` has shape
    ``(B,H)``.  The return value is ``(B,H,T,2)``.  Keeping this error
    unreduced is important: evidence mass is applied by the caller and is
    divided by the *fixed measurement capacity*, not by the amount of
    evidence that happened to survive foreground extraction.
    """

    width = half_width[:, :, None, None]
    support_low = centres - width
    support_high = centres + width
    rest = torch.zeros_like(support_low[..., :1])
    predicted_low = torch.cat((rest, support_low), dim=-1).amin(dim=-1)
    predicted_high = torch.cat((rest, support_high), dim=-1).amax(dim=-1)
    observed_low = (
        observation.anchors[:, held_out]
        - observation.radii[:, held_out]
    )[:, None]
    observed_high = (
        observation.anchors[:, held_out]
        + observation.radii[:, held_out]
    )[:, None]
    gap = (
        (predicted_low.unsqueeze(-1) - observed_high).clamp_min(0.0)
        + (observed_low - predicted_high.unsqueeze(-1)).clamp_min(0.0)
    )
    bins = observation.speed_bins_m_s.to(centres)
    scale = max(float(bins.abs().max().item()), 1e-6)
    return (gap / scale).square()


def conditional_predictive_loo_motion_support(
    model,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    conditional_temperature: float = 0.05,
    held_target_mode: str = "synchronized",
) -> PredictiveLOOSupportResult:
    """Predict a held link from the source-link physical posterior.

    This is a conditional prediction objective, not a reconstruction or a
    teacher/student equality between two arbitrary latent gauges.  For fold
    ``j`` the retained links first define

        p(h | Y_-j) proportional to c_h exp[-E_-j(h) / tau],

    where ``h`` is an unknown user-state/operator hypothesis and ``c_h`` is
    a detached observability certificate.  The same unordered velocity
    support is then projected through the known held receiver geometry and
    scored against ``Y_j``:

        -tau log E_{p(h|Y_-j)} exp[-E_j(h) / tau].

    The held observation never constructs the source posterior.  Projection
    components outside ``row(Q_-j)`` are interval-marginalized using the
    declared speed bound.  A rank-deficient/weak source therefore abstains
    instead of supervising an arbitrary null-space completion.

    Reliability is an *evidence mass*.  Both source and held errors are
    divided by the fixed number of possible measurements, never by surviving
    reliability.  Thus rare evidence cannot silently acquire full authority.
    """

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return PredictiveLOOSupportResult(zero, empty, empty, empty, empty)
    if len(folds) != pair_ids.shape[1]:
        raise ValueError("Expected one fold for each held-out link.")
    if held_target_mode not in {
        "synchronized",
        "time_roll",
        "time_reverse",
        "batch_roll",
    }:
        raise ValueError(
            "held_target_mode must be 'synchronized', 'time_roll', "
            "'time_reverse' or 'batch_roll'."
        )

    observation = dfs_to_projected_support_observation(
        model._target_dfs_distribution(dfs),
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    tau = max(float(conditional_temperature), 1e-6)
    velocity_bound = math.sqrt(2.0) * float(model.max_speed_m_s)
    fold_losses = []
    source_energies = []
    held_energies = []
    observabilities = []

    for held_out, fold in enumerate(folds):
        held_observation = observation
        if held_target_mode != "synchronized":
            anchors = observation.anchors.clone()
            radii = observation.radii.clone()
            reliability = observation.reliability.clone()
            if held_target_mode == "time_roll":
                shift = max(int(anchors.shape[2] // 3), 1)
                anchors[:, held_out] = anchors[:, held_out].roll(shift, dims=1)
                radii[:, held_out] = radii[:, held_out].roll(shift, dims=1)
                reliability[:, held_out] = reliability[:, held_out].roll(
                    shift, dims=1
                )
            elif held_target_mode == "time_reverse":
                anchors[:, held_out] = anchors[:, held_out].flip(1)
                radii[:, held_out] = radii[:, held_out].flip(1)
                reliability[:, held_out] = reliability[:, held_out].flip(1)
            else:
                shift = max(int(anchors.shape[0] // 2), 1)
                anchors[:, held_out] = anchors[:, held_out].roll(shift, dims=0)
                radii[:, held_out] = radii[:, held_out].roll(shift, dims=0)
                reliability[:, held_out] = reliability[:, held_out].roll(
                    shift, dims=0
                )
            held_observation = ProjectedSupportObservation(
                anchors=anchors,
                radii=radii,
                reliability=reliability,
                speed_bins_m_s=observation.speed_bins_m_s,
            )

        rows = _projected_rows(model, fold, pair_ids)
        support = _motion_support(fold)
        projected = torch.einsum("bhnc,bhtkc->bhntk", rows, support)
        source_error = _observed_to_support_error(projected, observation)

        source_mask = torch.ones_like(pair_ids, dtype=torch.float32)
        source_mask[:, held_out] = 0.0
        source_evidence = (
            observation.reliability[:, None]
            * source_mask[:, None, :, None, None].to(source_error)
        )
        fixed_source_capacity = (
            source_mask.sum(dim=1).clamp_min(1.0)
            * float(source_error.shape[3] * source_error.shape[4])
        )
        source_energy = (source_evidence * source_error).sum(
            dim=(2, 3, 4)
        ) / fixed_source_capacity[:, None]

        # The certificate is computed from measured source reliability and
        # known geometry, then detached.  The hidden operator cannot gain
        # authority by changing the condition number of its own inverse.
        link_reliability = observation.reliability.mean(dim=(2, 3))
        source_link_weight = (
            link_reliability * source_mask.to(link_reliability)
        ).detach()
        detached_rows = rows.detach()
        gram = torch.einsum(
            "bhnc,bn,bhnd->bhcd",
            detached_rows,
            source_link_weight,
            detached_rows,
        )
        inverse = torch.linalg.pinv(gram, rtol=1e-4)
        projector = torch.matmul(inverse, gram)
        rank = torch.linalg.matrix_rank(gram, rtol=1e-4)

        gram_xx = gram[..., 0, 0]
        gram_xy = 0.5 * (gram[..., 0, 1] + gram[..., 1, 0])
        gram_yy = gram[..., 1, 1]
        trace = gram_xx + gram_yy
        discriminant = torch.sqrt(
            ((gram_xx - gram_yy).square() + 4.0 * gram_xy.square()).clamp_min(0.0)
        )
        eigen_max = 0.5 * (trace + discriminant)
        eigen_min = 0.5 * (trace - discriminant)
        frame_condition = (
            eigen_min.clamp_min(0.0) / eigen_max.clamp_min(1e-8)
        ).clamp(0.0, 1.0)

        held_row = detached_rows[:, :, held_out]
        observable_row = torch.einsum("bhc,bhcd->bhd", held_row, projector)
        null_row = held_row - observable_row
        null_norm = torch.linalg.vector_norm(null_row, dim=-1)
        held_norm = torch.linalg.vector_norm(held_row, dim=-1).clamp_min(1e-8)
        observability = (
            1.0 - null_norm.square() / held_norm.square()
        ).clamp(0.0, 1.0)
        source_mass = (
            source_link_weight.sum(dim=1)
            / source_mask.sum(dim=1).clamp_min(1.0)
        )
        certificate = (
            (rank >= 2).to(frame_condition)
            * torch.sqrt(frame_condition)
            * observability
            * source_mass[:, None]
        ).detach()

        centres = torch.einsum("bhc,bhtkc->bhtk", observable_row, support)
        held_error = _held_out_support_error(
            centres,
            null_norm * velocity_bound,
            held_observation,
            held_out,
        )
        held_evidence = held_observation.reliability[:, held_out, None]
        fixed_held_capacity = float(held_error.shape[2] * held_error.shape[3])
        held_energy = (held_evidence * held_error).sum(
            dim=(2, 3)
        ) / max(fixed_held_capacity, 1.0)

        valid = certificate > 1e-8
        log_source = torch.where(
            valid,
            torch.log(certificate.clamp_min(1e-8)) - source_energy / tau,
            torch.full_like(source_energy, -torch.inf),
        )
        log_source_norm = torch.logsumexp(log_source, dim=1)
        log_joint_norm = torch.logsumexp(
            log_source - held_energy / tau, dim=1
        )
        conditional = tau * (log_source_norm - log_joint_norm)
        source_posterior = torch.softmax(log_source, dim=1)
        authority = (source_posterior * certificate).sum(dim=1)
        has_certificate = valid.any(dim=1)
        conditional = torch.where(
            has_certificate,
            authority * conditional.clamp_min(0.0),
            torch.zeros_like(conditional),
        )

        fold_losses.append(conditional)
        source_energies.append(source_energy.mean(dim=1))
        held_energies.append(held_energy.mean(dim=1))
        observabilities.append(observability.mean(dim=1))

    per_fold = torch.stack(fold_losses, dim=1)
    return PredictiveLOOSupportResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=torch.stack(source_energies, dim=1),
        held_out_energy=torch.stack(held_energies, dim=1),
        held_out_observability=torch.stack(observabilities, dim=1),
    )


def coherent_witness_predictive_loo(
    model,
    folds: list,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    background_quantiles: tuple[float, float, float] = (0.10, 0.20, 0.30),
    conditional_temperature: float = 0.05,
    held_target_mode: str = "synchronized",
    detach_source_nuisance: bool = False,
) -> PredictiveLOOSupportResult:
    """Cross-validate the hidden operator by held-link motion prediction.

    Full-link physics and LOO physics have different identifiable targets.
    The former may anchor a learned motion support.  In a LOO fold, however,
    forcing an N-1 latent support to equal a full-link latent support confuses
    two arbitrary inverse gauges.  Here the retained *observations* instead
    triangulate every finite signed-speed witness allowed by an operator
    hypothesis.  Their source-only posterior predicts the held projection.

    For each time and source sign branch ``p``:

        v_hat(h,p) = argmin_v sum_{i != j} w_i |q_i(h)^T v-s_i(p)|^2

        p(s_j | Y_-j) = sum_{h,p} p(h,p | Y_-j)
                         p(s_j | q_j(h)^T v_hat(h,p)).

    The held observation is absent from ``v_hat`` and from the source
    posterior.  Unknown component visibility is handled in the correct
    direction: each reliable held component must be explained by *some*
    source-derived witness; a source component need not be visible in every
    held link.  The objective therefore identifies the operator/geometry and
    is complementary to, rather than a duplicate of, full-link atom physics.
    """

    if not folds:
        zero = dfs.new_zeros(())
        empty = dfs.new_zeros((dfs.shape[0], 0))
        return PredictiveLOOSupportResult(zero, empty, empty, empty, empty)
    if len(folds) != pair_ids.shape[1]:
        raise ValueError("Expected one fold for each held-out link.")
    if held_target_mode not in {
        "synchronized",
        "time_roll",
        "time_reverse",
        "batch_roll",
    }:
        raise ValueError(
            "held_target_mode must be 'synchronized', 'time_roll', "
            "'time_reverse' or 'batch_roll'."
        )

    observation = dfs_to_projected_support_observation(
        model._target_dfs_distribution(dfs),
        model.doppler_frequencies,
        model.wavelength_m,
        background_quantiles=background_quantiles,
    )
    speed_bins = observation.speed_bins_m_s.to(dfs)
    if speed_bins.numel() > 1:
        resolution = torch.diff(torch.sort(speed_bins).values).abs().median()
    else:
        resolution = dfs.new_tensor(float(model.wavelength_m))
    resolution = resolution.clamp_min(1e-6)
    # Predictive error is a fraction of the declared admissible motion
    # range, not a count of Doppler bins.  Quantization uncertainty has
    # already been removed by the observed intervals.  Using one bin as the
    # remaining loss unit would make a physically identical discrepancy grow
    # merely when the spectrogram resolution increases and would overwhelm
    # the semantic objective at 5 GHz sampling rates.
    motion_scale = max(float(model.max_speed_m_s), float(resolution.item()))
    tau = max(float(conditional_temperature), 1e-6)
    num_links = pair_ids.shape[1]
    fold_losses = []
    source_energies = []
    held_energies = []
    observabilities = []

    for held_out, fold in enumerate(folds):
        source_indices = [index for index in range(num_links) if index != held_out]
        num_source = len(source_indices)
        if num_source < 2:
            zero = dfs.new_zeros((dfs.shape[0],))
            fold_losses.append(zero)
            source_energies.append(zero)
            held_energies.append(zero)
            observabilities.append(zero)
            continue

        held_observation = observation
        if held_target_mode != "synchronized":
            anchors = observation.anchors.clone()
            radii = observation.radii.clone()
            reliability = observation.reliability.clone()
            if held_target_mode == "time_roll":
                shift = max(int(anchors.shape[2] // 3), 1)
                anchors[:, held_out] = anchors[:, held_out].roll(shift, dims=1)
                radii[:, held_out] = radii[:, held_out].roll(shift, dims=1)
                reliability[:, held_out] = reliability[:, held_out].roll(
                    shift, dims=1
                )
            elif held_target_mode == "time_reverse":
                anchors[:, held_out] = anchors[:, held_out].flip(1)
                radii[:, held_out] = radii[:, held_out].flip(1)
                reliability[:, held_out] = reliability[:, held_out].flip(1)
            else:
                shift = max(int(anchors.shape[0] // 2), 1)
                anchors[:, held_out] = anchors[:, held_out].roll(shift, dims=0)
                radii[:, held_out] = radii[:, held_out].roll(shift, dims=0)
                reliability[:, held_out] = reliability[:, held_out].roll(
                    shift, dims=0
                )
            held_observation = ProjectedSupportObservation(
                anchors=anchors,
                radii=radii,
                reliability=reliability,
                speed_bins_m_s=observation.speed_bins_m_s,
            )

        rows = _projected_rows(model, fold, pair_ids)
        source_rows = rows[:, :, source_indices]
        source_anchor_all = observation.anchors[:, source_indices]
        source_radius_all = observation.radii[:, source_indices]
        source_reliability_all = observation.reliability[:, source_indices]

        pattern_ids = torch.arange(2**num_source, device=rows.device)
        bit_ids = torch.arange(num_source, device=rows.device)
        patterns = ((pattern_ids[:, None] >> bit_ids[None]) & 1).long()
        num_patterns = patterns.shape[0]

        def select_source_side(values: torch.Tensor) -> torch.Tensor:
            # (B,S,T,2) -> (B,P,S,T)
            expanded = values[:, None].expand(
                -1, num_patterns, -1, -1, -1
            )
            index = patterns[None, :, :, None, None].expand(
                values.shape[0], -1, -1, values.shape[2], 1
            )
            return torch.gather(expanded, -1, index).squeeze(-1)

        signed_speed = select_source_side(source_anchor_all)
        ambiguity = select_source_side(source_radius_all)
        reliability = select_source_side(source_reliability_all)
        weight = reliability.detach().square()
        if num_source == 2:
            # Two independent 2-D projection equations are exactly
            # determined.  Their WLS solution is Q^{-1}s for every positive
            # diagonal weight, so recomputing a pseudo-inverse for each time
            # and sign branch is mathematically redundant.  One inverse per
            # operator hypothesis is both exact and hundreds of times
            # cheaper for the common three-link LOO case.
            source_inverse = torch.linalg.pinv(source_rows, rtol=1e-4)
            witness = torch.einsum(
                "bhcs,bpst->bhptc", source_inverse, signed_speed
            )
            base_gram = torch.einsum(
                "bhsc,bhsd->bhcd", source_rows, source_rows
            )
            gram = base_gram
        else:
            gram = torch.einsum(
                "bhsc,bpst,bhsd->bhptcd", source_rows, weight, source_rows
            )
            rhs = torch.einsum(
                "bhsc,bpst,bpst->bhptc", source_rows, weight, signed_speed
            )
            witness = torch.einsum(
                "bhptcd,bhptd->bhptc",
                torch.linalg.pinv(gram, rtol=1e-4),
                rhs,
            )
        fitted = torch.einsum("bhsc,bhptc->bhpst", source_rows, witness)
        gap = (
            (fitted - signed_speed[:, None]).abs() - ambiguity[:, None]
        ).clamp_min(0.0)
        source_residual = (
            weight[:, None] * (gap / motion_scale).square()
        ).sum(dim=3) / max(num_source, 1)

        if num_source == 2:
            # A missing signed branch removes one of the two equations even
            # though the unweighted geometric frame is rank two.
            detached_gram = base_gram.detach()
            base_rank = torch.linalg.matrix_rank(detached_gram, rtol=1e-4)
            available = (reliability > 1e-8).all(dim=2)[:, None]
            rank = base_rank[:, :, None, None] * available.to(base_rank)
            gram_xx = detached_gram[..., 0, 0][:, :, None, None]
            gram_xy = 0.5 * (
                detached_gram[..., 0, 1] + detached_gram[..., 1, 0]
            )[:, :, None, None]
            gram_yy = detached_gram[..., 1, 1][:, :, None, None]
        else:
            detached_gram = gram.detach()
            rank = torch.linalg.matrix_rank(detached_gram, rtol=1e-4)
            gram_xx = detached_gram[..., 0, 0]
            gram_xy = 0.5 * (
                detached_gram[..., 0, 1] + detached_gram[..., 1, 0]
            )
            gram_yy = detached_gram[..., 1, 1]
        trace = gram_xx + gram_yy
        discriminant = torch.sqrt(
            ((gram_xx - gram_yy).square() + 4.0 * gram_xy.square()).clamp_min(0.0)
        )
        eigen_max = 0.5 * (trace + discriminant)
        eigen_min = 0.5 * (trace - discriminant)
        frame_condition = (
            eigen_min.clamp_min(0.0) / eigen_max.clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        source_mass = reliability.mean(dim=2)
        speed_excess = (
            torch.linalg.vector_norm(witness.detach(), dim=-1)
            - math.sqrt(2.0) * float(model.max_speed_m_s)
        ).clamp_min(0.0) / resolution
        speed_admissibility = torch.exp(-0.5 * speed_excess.square())
        certificate = (
            (rank >= 2).to(frame_condition)
            * torch.sqrt(frame_condition)
            * source_mass[:, None]
            * speed_admissibility
            * torch.exp(-0.5 * source_residual.detach())
        ).detach()

        # In the orthogonal cross-fit form the source inverse is a nuisance
        # estimate: it is computed only from Y_-j and treated as fixed while
        # scoring Y_j.  This removes the unstable derivative of a nearly
        # singular pseudo-inverse and, more importantly, prevents the same
        # network from changing its source explanation to improve its held
        # score.  Every link still receives gradients when it takes its turn
        # as the held forward operator.
        predictive_witness = (
            witness.detach() if detach_source_nuisance else witness
        )
        held_prediction = torch.einsum(
            "bhc,bhptc->bhpt", rows[:, :, held_out], predictive_witness
        )
        held_low = (
            held_observation.anchors[:, held_out]
            - held_observation.radii[:, held_out]
        )[:, None, None]
        held_high = (
            held_observation.anchors[:, held_out]
            + held_observation.radii[:, held_out]
        )[:, None, None]
        prediction = held_prediction.unsqueeze(-1)
        held_error = (
            (prediction - held_high).clamp_min(0.0)
            + (held_low - prediction).clamp_min(0.0)
        ).div(motion_scale).square()

        # Source posterior is normalized independently for every time step.
        # Flattening (H,P) marginalizes both user state and signed component
        # association; no slot identity is imposed.
        posterior_source_residual = (
            source_residual.detach()
            if detach_source_nuisance
            else source_residual
        )
        log_source = torch.where(
            certificate > 1e-8,
            torch.log(certificate.clamp_min(1e-8))
            - posterior_source_residual / tau,
            torch.full_like(source_residual, -torch.inf),
        ).permute(0, 3, 1, 2).flatten(start_dim=2)
        held_error_flat = held_error.permute(0, 3, 4, 1, 2).flatten(start_dim=3)
        has_certificate = torch.isfinite(log_source).any(dim=-1)
        # logsumexp/softmax over an all -inf row is undefined.  Such a row is
        # not a low-probability physical hypothesis; it is the explicit
        # abstention event.  Replace it by a harmless uniform dummy posterior
        # for arithmetic, then set its predictive risk and authority to zero.
        safe_log_source = torch.where(
            has_certificate.unsqueeze(-1),
            log_source,
            torch.zeros_like(log_source),
        )
        log_source_expanded = safe_log_source[:, :, None]
        log_source_norm = torch.logsumexp(log_source_expanded, dim=-1)
        log_joint_norm = torch.logsumexp(
            log_source_expanded - held_error_flat / tau, dim=-1
        )
        predictive_nll = tau * (log_source_norm - log_joint_norm)
        predictive_nll = torch.where(
            has_certificate[:, :, None],
            predictive_nll,
            torch.zeros_like(predictive_nll),
        )

        source_posterior = torch.softmax(safe_log_source, dim=-1)
        certificate_flat = certificate.permute(0, 3, 1, 2).flatten(start_dim=2)
        authority = (source_posterior * certificate_flat).sum(dim=-1)
        held_evidence = held_observation.reliability[:, held_out]
        per_time_side = (
            authority.unsqueeze(-1)
            * held_evidence
            * predictive_nll.clamp_min(0.0)
        )
        per_time_side = torch.where(
            has_certificate.unsqueeze(-1),
            per_time_side,
            torch.zeros_like(per_time_side),
        )
        per_sample = per_time_side.sum(dim=(1, 2)) / max(
            int(per_time_side.shape[1] * per_time_side.shape[2]), 1
        )
        fold_losses.append(per_sample)
        source_energies.append(source_residual.mean(dim=(1, 2, 3)))
        held_energies.append(held_error.mean(dim=(1, 2, 3, 4)))
        observabilities.append((rank >= 2).float().mean(dim=(1, 2, 3)))

    per_fold = torch.stack(fold_losses, dim=1)
    return PredictiveLOOSupportResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=torch.stack(source_energies, dim=1),
        held_out_energy=torch.stack(held_energies, dim=1),
        held_out_observability=torch.stack(observabilities, dim=1),
    )


def posterior_predictive_loo_motion_support(
    model,
    full_output,
    folds: list,
    pair_ids: torch.Tensor,
) -> PredictiveLOOSupportResult:
    """Predict the full-link physical posterior from each N-1 support set.

    A retained-link inverse is a set, not a point.  Its exact geometric null
    component widens every held-out projection into an interval.  The
    full-link inverse is the same posterior after one more observation and
    therefore must be contained in that interval-valued prediction:

        S(Y_1:N) subset S(Y_-j),
        P_j S(Y_1:N) subset P_j S(Y_-j).

    The full-link target is stop-gradient.  Thus held-out data cannot pull the
    full inverse toward the student or leak through a learned DFS renderer;
    it only teaches the N-1 amortized inverse to preserve the physically
    admissible set needed to predict the missing view.
    """

    if not folds:
        zero = full_output.log_probs.new_zeros(())
        empty = zero.new_zeros((pair_ids.shape[0], 0))
        return PredictiveLOOSupportResult(zero, empty, empty, empty, empty)
    if len(folds) != pair_ids.shape[1]:
        raise ValueError("Expected one fold for each held-out link.")

    full_rows = _projected_rows(model, full_output, pair_ids).detach()
    full_support = _motion_support(full_output).detach()
    frequencies = model.doppler_frequencies.detach().float()
    if frequencies.numel() > 1:
        speed_resolution = float(model.wavelength_m) * float(
            torch.diff(torch.sort(frequencies).values).abs().median().item()
        )
    else:
        speed_resolution = float(model.wavelength_m)
    speed_resolution = max(speed_resolution, 1e-6)
    velocity_bound = math.sqrt(2.0) * float(model.max_speed_m_s)
    fold_losses = []
    observabilities = []
    for held_out, fold in enumerate(folds):
        source_rows = _projected_rows(model, fold, pair_ids)
        source_mask = torch.ones_like(pair_ids, dtype=torch.float32)
        source_mask[:, held_out] = 0.0
        retained = source_rows * source_mask[:, None, :, None].to(source_rows)
        gram = torch.einsum("bhnd,bhne->bhde", retained, retained)
        projector = torch.matmul(torch.linalg.pinv(gram, rtol=1e-4), gram)
        held_row = source_rows[:, :, held_out]
        observable_row = torch.einsum("bhc,bhcd->bhd", held_row, projector)
        null_row = held_row - observable_row
        null_norm = torch.linalg.vector_norm(null_row, dim=-1)
        held_norm = torch.linalg.vector_norm(held_row, dim=-1).clamp_min(1e-8)
        observability = (
            1.0 - null_norm.square() / held_norm.square()
        ).clamp(0.0, 1.0)

        source_support = _motion_support(fold)
        centre = torch.einsum(
            "bhc,bhtkc->bhtk", observable_row, source_support
        )
        width = null_norm[:, :, None, None] * velocity_bound
        predicted_low = centre - width
        predicted_high = centre + width
        # (B,T,Hs*K): source candidates are an unordered feasible set.
        predicted_low = predicted_low.permute(0, 2, 1, 3).flatten(start_dim=2)
        predicted_high = predicted_high.permute(0, 2, 1, 3).flatten(start_dim=2)

        target = torch.einsum(
            "bhc,bhtkc->bhtk",
            full_rows[:, :, held_out],
            full_support,
        )
        # Keep full hidden-operator hypotheses separate.  Each hypothesis is
        # scored against the entire N-1 feasible set, then marginalized by a
        # uniform-prior soft minimum rather than relying on slot identity.
        target = target.permute(0, 2, 1, 3)
        distance = (
            (predicted_low[:, :, None, None, :] - target[..., None])
            .clamp_min(0.0)
            + (target[..., None] - predicted_high[:, :, None, None, :])
            .clamp_min(0.0)
        ).amin(dim=-1)
        # A sub-bin discrepancy is not physically resolvable.  Beyond one
        # half-bin, smooth-L1 in units of the native Doppler resolution gives
        # the loss an instrument-defined scale rather than a tuned multiplier.
        normalized = (
            (distance - 0.5 * speed_resolution).clamp_min(0.0)
            / speed_resolution
        )
        robust = torch.where(
            normalized < 1.0,
            0.5 * normalized.square(),
            normalized - 0.5,
        )
        per_candidate = robust.mean(dim=(1, 3))
        fold_loss = _uniform_prior_soft_min(per_candidate, 0.05)
        fold_losses.append(fold_loss)
        observabilities.append(observability.mean(dim=1))

    per_fold = torch.stack(fold_losses, dim=1)
    zeros = torch.zeros_like(per_fold)
    return PredictiveLOOSupportResult(
        loss=per_fold.mean(),
        per_fold_loss=per_fold,
        source_energy=zeros,
        held_out_energy=per_fold.detach(),
        held_out_observability=torch.stack(observabilities, dim=1),
    )
