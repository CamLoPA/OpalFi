"""Fixed-step training for the minimal continuous POM network."""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import random
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def clip_model_gradients(model: torch.nn.Module, max_norm: float) -> None:
    """Clip semantic and independently calibrated likelihood gradients apart.

    A single global norm would let a large auxiliary calibration gradient
    rescale the otherwise disjoint semantic update, creating an unintended
    optimization shortcut despite the explicit detach boundary.
    """
    likelihood_head = getattr(
        model, "projection_likelihood_variance_head", None
    )
    if likelihood_head is None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        return
    likelihood_parameters = [
        parameter for parameter in likelihood_head.parameters()
        if parameter.requires_grad
    ]
    likelihood_ids = {id(parameter) for parameter in likelihood_parameters}
    semantic_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in likelihood_ids
    ]
    if semantic_parameters:
        torch.nn.utils.clip_grad_norm_(semantic_parameters, max_norm)
    if likelihood_parameters:
        torch.nn.utils.clip_grad_norm_(likelihood_parameters, max_norm)

from src.pom_model import (
    POMOutput,
    action_parallel_transport_motion_atoms,
    pom_model_from_config,
)
from src.research_data_loader import (
    create_additional_research_test_loaders,
    create_research_dataloaders,
)
from src.signed_projection_uot import (
    full_link_uot_feasibility,
    set_predictive_loo_uot_feasibility,
)
from src.projected_motion_moment_physics import (
    full_link_motion_moment_feasibility,
    predictive_loo_motion_moments,
)
from src.projected_motion_support_physics import (
    coherent_witness_predictive_loo,
    conditional_predictive_loo_motion_support,
    full_link_coherent_motion_witness,
    full_link_motion_support_feasibility,
    posterior_predictive_loo_motion_support,
    predictive_loo_from_coherent_witness_set,
    predictive_loo_motion_support,
)
from src.geometry_response_relation import (
    counterfactual_geometry_certificate,
    pairwise_response_energy,
    response_from_atoms,
    response_from_dfs,
)
from src.projection_quotient_subspace import (
    observed_moment_tracks,
    projected_atom_moment_tracks,
    projection_quotient_subspace_energy,
)
from src.so2_motion_orbit import (
    signed_doppler_mean,
    so2_motion_orbit_energy,
)
from src.projection_realizability_certificate import (
    cross_motion_with_projection_states,
    dfs_to_doppler_set_evidence,
    loo_projection_predictive_certificate,
)
from src.operator_predictive_transport_m6 import (
    OperatorPredictiveTransportHead,
    operator_predictive_transport_m6_loss,
    parameter_count as operator_predictive_transport_parameter_count,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def event_layout_orbit_loss(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
) -> torch.Tensor:
    """Jensen-Shannon consistency over known same-event layout projections.

    The batch sampler places layout views of one synchronized physical event
    consecutively.  We align only their class quotient, not Euclidean motion
    particles, because the latter retain a legitimate hidden-operator gauge.
    """
    views = int(views_per_event)
    if views <= 1:
        return log_probs.new_zeros(())
    if log_probs.shape[0] % views:
        raise ValueError("Orbit batch size must be divisible by views_per_event")
    grouped_labels = labels.view(-1, views)
    if not torch.equal(grouped_labels, grouped_labels[:, :1].expand_as(grouped_labels)):
        raise ValueError("Orbit batch contains different labels for one event")
    grouped_log_probs = log_probs.view(-1, views, log_probs.shape[-1])
    grouped_probs = grouped_log_probs.exp()
    mean_probs = grouped_probs.mean(dim=1).clamp_min(1e-8)
    return (
        grouped_probs
        * (grouped_log_probs - mean_probs.log().unsqueeze(1))
    ).sum(dim=-1).mean()


def event_observable_posterior_loss(
    model,
    output: POMOutput,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
) -> torch.Tensor:
    """Align synchronized inverse posteriors only where radio geometry observes.

    The latent object is the first/second moment of the finite velocity measure,
    not a reconstructed DFS image.  Different layouts of one *synchronized*
    Widar event must describe the same world-frame measure.  A rank-deficient
    view, however, has no authority over its projection null space.  We therefore
    compare each view with the event barycenter after analytic projection onto
    ``range(Q^T)`` and the corresponding degree-two observable subspace.

    Geometry is detached on this loss path: the constraint may shape the motion
    posterior, but it cannot be satisfied by rotating a learned hidden operator.
    No DFS, phase target, class logit or learned attention weight enters here.
    """

    views = int(views_per_event)
    if views <= 1:
        return output.log_probs.new_zeros(())
    batch = labels.shape[0]
    if batch % views:
        raise ValueError(
            "Observable-posterior batch must be divisible by views_per_event"
        )
    grouped_labels = labels.view(-1, views)
    if not torch.equal(
        grouped_labels,
        grouped_labels[:, :1].expand_as(grouped_labels),
    ):
        raise ValueError("Observable-posterior batch mixes physical events")

    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float() / max(
        float(model.max_speed_m_s), 1e-6
    )
    if weights.ndim != 4 or velocities.ndim != 5:
        raise ValueError("Motion measure must have shapes (B,H,T,K)/(B,H,T,K,2)")
    first = torch.sum(weights.unsqueeze(-1) * velocities, dim=-2)
    second = torch.einsum(
        "bhtk,bhtki,bhtkj->bhtij", weights, velocities, velocities
    )
    second_chart = torch.stack(
        (
            second[..., 0, 0],
            math.sqrt(2.0) * second[..., 0, 1],
            second[..., 1, 1],
        ),
        dim=-1,
    )

    events = batch // views
    first = first.view(events, views, *first.shape[1:])
    second_chart = second_chart.view(
        events, views, *second_chart.shape[1:]
    )
    # The synchronized event barycenter is a stop-gradient teacher.  This is a
    # posterior-consistency target, not another class-trained representation.
    first_teacher = first.mean(dim=1, keepdim=True).detach()
    second_teacher = second_chart.mean(dim=1, keepdim=True).detach()
    first_delta = first - first_teacher
    second_delta = second_chart - second_teacher

    safe_pair_ids = pair_ids.clamp_min(0)
    rx_coords = model.rx_coord_table[safe_pair_ids]
    q = model._projection_vectors(
        output.positions.detach(),
        output.orientations.detach(),
        rx_coords,
    ).float()
    active = (pair_ids >= 0).to(q.dtype)[:, None, :]
    q = F.normalize(q, dim=-1, eps=1e-6)
    qx, qy = q.unbind(dim=-1)
    degree_two_rows = torch.stack(
        (qx.square(), math.sqrt(2.0) * qx * qy, qy.square()), dim=-1
    )
    degree_two_rows = F.normalize(degree_two_rows, dim=-1, eps=1e-6)

    def canonical_projection_loss(
        rows: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        """Duplicate-neutral observable norm without an SVD per mini-batch."""

        dimension = rows.shape[-1]
        with torch.autocast(device_type=rows.device.type, enabled=False):
            rows32 = rows.float()
            active32 = active.float()
            frame = torch.einsum(
                "bhn,bhni,bhnj->bhij", active32, rows32, rows32
            )
            trace = frame.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            ridge = (1e-4 * trace / float(dimension)).clamp_min(1e-6)
            eye = torch.eye(
                dimension, device=rows.device, dtype=torch.float32
            ).view(1, 1, dimension, dimension)
            inverse = torch.linalg.inv(frame + ridge[..., None, None] * eye)
            leverage = torch.einsum(
                "bhni,bhij,bhnj->bhn", rows32, inverse, rows32
            ).clamp_min(0.0) * active32
            leverage = leverage / leverage.sum(dim=-1, keepdim=True).clamp_min(
                1e-6
            )
        leverage = leverage.view(events, views, *leverage.shape[1:])
        rows_grouped = rows.view(events, views, *rows.shape[1:])
        projected_delta = torch.einsum(
            "evhni,evhti->evhnt", rows_grouped, delta
        )
        return torch.sum(
            leverage.unsqueeze(-1) * projected_delta.square(), dim=3
        ).mean()

    return canonical_projection_loss(q, first_delta) + canonical_projection_loss(
        degree_two_rows, second_delta
    )


def paired_projection_field_loss(
    model,
    output: POMOutput,
    pair_features: torch.Tensor,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
) -> torch.Tensor:
    """Cross-render synchronized layouts from one shared action latent.

    Equal class predictions are insufficient: each source layout must explain
    the held-out per-link observation features of every other source layout.
    Targets are stop-gradient so the observation encoder cannot collapse to
    make the forward problem artificially easy.
    """
    views = int(views_per_event)
    if views <= 1:
        raise ValueError("paired projection fields require at least two views")
    if labels.shape[0] % views:
        raise ValueError("Paired-view batch size must be divisible by views")
    grouped_labels = labels.view(-1, views)
    if not torch.equal(
        grouped_labels,
        grouped_labels[:, :1].expand_as(grouped_labels),
    ):
        raise ValueError("Paired-view batch contains different event labels")

    event_count = labels.shape[0] // views
    target_features = F.normalize(
        pair_features.detach(), dim=-1
    ).view(event_count, views, pair_features.shape[1], -1)
    grouped_pair_ids = pair_ids.view(
        event_count, views, pair_ids.shape[1]
    )
    total = output.log_probs.new_zeros(())
    comparisons = 0
    for source_view in range(views):
        source_indices = (
            torch.arange(event_count, device=labels.device) * views
            + source_view
        )
        source_output = POMOutput(
            **{
                descriptor.name: (
                    value[source_indices]
                    if (
                        torch.is_tensor(value)
                        and value.ndim > 0
                        and value.shape[0] == labels.shape[0]
                    )
                    else value
                )
                for descriptor in fields(POMOutput)
                for value in (getattr(output, descriptor.name),)
            }
        )
        for target_view in range(views):
            if source_view == target_view:
                continue
            prediction = model.render_projection_field(
                source_output,
                grouped_pair_ids[:, target_view],
            )
            target = target_features[:, target_view]
            total = total + (1.0 - (prediction * target).sum(dim=-1)).mean()
            comparisons += 1
    return total / max(comparisons, 1)


def paired_cross_layout_physics_loss(
    model,
    output: POMOutput,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
) -> torch.Tensor:
    """Test one layout's inverse solution against another synchronized view.

    Unlike the learned projection-field probe, this path has no observation
    decoder. Source-layout motion atoms and hidden-operator particles are
    projected analytically through the queried Rx coordinates. The configured
    robust DFS metric (Motion-Tube W1 for the backbone experiments) compares
    only physically observable Doppler motion.
    """
    views = int(views_per_event)
    if views <= 1:
        raise ValueError("cross-layout physics requires at least two views")
    if labels.shape[0] % views:
        raise ValueError("Cross-layout batch size must be divisible by views")
    grouped_labels = labels.view(-1, views)
    if not torch.equal(
        grouped_labels,
        grouped_labels[:, :1].expand_as(grouped_labels),
    ):
        raise ValueError("Cross-layout batch contains different event labels")

    event_count = labels.shape[0] // views
    total = output.log_probs.new_zeros(())
    comparisons = 0
    for source_view in range(views):
        source_indices = (
            torch.arange(event_count, device=labels.device) * views
            + source_view
        )
        source_output = POMOutput(
            **{
                descriptor.name: (
                    value[source_indices]
                    if (
                        torch.is_tensor(value)
                        and value.ndim > 0
                        and value.shape[0] == labels.shape[0]
                    )
                    else value
                )
                for descriptor in fields(POMOutput)
                for value in (getattr(output, descriptor.name),)
            }
        )
        for target_view in range(views):
            if source_view == target_view:
                continue
            target_indices = (
                torch.arange(event_count, device=labels.device) * views
                + target_view
            )
            target_pair_ids = pair_ids[target_indices]
            target_rx_coords = model.rx_coord_table[target_pair_ids]
            query_q = model._projection_vectors(
                source_output.positions,
                source_output.orientations,
                target_rx_coords,
            )
            predicted = model._project_dfs(
                query_q,
                source_output.motion_weights,
                source_output.motion_velocities,
            )
            target = model._target_dfs_distribution(dfs[target_indices])
            per_candidate_link = model._per_link_projection_error(
                predicted,
                target,
            )
            # The physics loss must not improve by changing class-posterior
            # confidence. It may only improve the inverse particles/atoms.
            posterior = source_output.operator_weights.detach()
            total = total + (
                posterior.unsqueeze(-1) * per_candidate_link
            ).sum(dim=1).mean()
            comparisons += 1
    return total / max(comparisons, 1)


def projection_fiber_intersection_loss(
    model,
    output: POMOutput,
    pair_features: torch.Tensor,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retract each deployable layout toward the joint observable fiber.

    The synchronized union has a smaller inverse fiber than any constituent
    layout. It is evaluated by the same model and cached link features, so this
    is neither an ensemble nor an additional encoder. Each subset solution is
    aligned with the union only after analytic projection onto all observed
    source links; null-space components remain unconstrained.
    """
    views = int(views_per_event)
    if views <= 1:
        raise ValueError("fiber intersection requires at least two views")
    if labels.shape[0] % views:
        raise ValueError("Fiber-intersection batch must be divisible by views")
    grouped_labels = labels.view(-1, views)
    if not torch.equal(
        grouped_labels,
        grouped_labels[:, :1].expand_as(grouped_labels),
    ):
        raise ValueError("Fiber-intersection batch mixes physical events")

    event_count = labels.shape[0] // views
    links_per_view = pair_features.shape[1]
    repeated_features = pair_features.view(
        event_count, views * links_per_view, pair_features.shape[-1]
    )
    repeated_pair_ids = pair_ids.view(
        event_count, views * links_per_view
    )
    repeated_dfs = dfs.view(
        event_count,
        views * dfs.shape[1],
        dfs.shape[-2],
        dfs.shape[-1],
    )
    # A set union counts one physical receiver view once.  Earlier versions
    # concatenated layouts as a multiset, so a receiver shared by three
    # layouts contributed three copies to Q^TQ and biased the privileged
    # teacher toward the most frequently repeated direction.  Gather the
    # first synchronized copy of every Rx ID for each event instead.  The
    # layouts may arrive in a different order for every event, hence the
    # per-event index lookup.
    union_ids = torch.unique(repeated_pair_ids[0], sorted=True)
    present = repeated_pair_ids.unsqueeze(-1) == union_ids.view(1, 1, -1)
    if not bool(present.any(dim=1).all()):
        raise ValueError(
            "Event-layout batch does not share one common receiver union"
        )
    first_index = present.to(torch.int64).argmax(dim=1)
    event_index = torch.arange(
        event_count, device=pair_ids.device
    ).unsqueeze(-1)
    union_features = repeated_features[event_index, first_index]
    union_dfs = repeated_dfs[event_index, first_index]
    union_pair_ids = repeated_pair_ids[event_index, first_index]
    # The union is a privileged physical teacher only. Preserve RNG state so
    # its unused semantic dropout cannot perturb the nested V3 optimization.
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = (
        torch.cuda.get_rng_state_all()
        if pair_features.is_cuda
        else None
    )
    with torch.no_grad():
        union_output = model._forward_from_pair_features(
            union_features,
            union_dfs,
            pair_ids=union_pair_ids,
        )
    torch.random.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(cuda_rng_state)

    # The joint candidate itself must remain inside the real multi-view
    # measurement tube; this is the only raw-DFS term in the new objective.
    union_physics = (
        union_output.operator_weights.detach()
        * union_output.projection_errors
    ).sum(dim=1).mean()
    teacher_projections = union_output.predicted_dfs.detach()
    teacher_weights = union_output.operator_weights.detach()
    union_rx = model.rx_coord_table[union_pair_ids]

    quotient = output.log_probs.new_zeros(())
    for source_view in range(views):
        source_indices = (
            torch.arange(event_count, device=labels.device) * views
            + source_view
        )
        source_output = POMOutput(
            **{
                descriptor.name: (
                    value[source_indices]
                    if (
                        torch.is_tensor(value)
                        and value.ndim > 0
                        and value.shape[0] == labels.shape[0]
                    )
                    else value
                )
                for descriptor in fields(POMOutput)
                for value in (getattr(output, descriptor.name),)
            }
        )
        query_q = model._projection_vectors(
            source_output.positions,
            source_output.orientations,
            union_rx,
        )
        student_projection = model._project_dfs(
            query_q,
            source_output.motion_weights,
            source_output.motion_velocities,
        )
        # Directed set inclusion, not point-estimate equality:
        # F_union must be covered by F_subset. For every physically retained
        # joint candidate, at least one subset candidate must give an
        # equivalent projection. Other subset candidates remain free to span
        # the unobservable null space.
        directed_coverage = output.log_probs.new_zeros(event_count)
        for teacher_index in range(teacher_projections.shape[1]):
            per_candidate_link = model._per_link_projection_error(
                student_projection,
                teacher_projections[:, teacher_index],
            )
            nearest_subset = per_candidate_link.mean(dim=-1).min(dim=1).values
            directed_coverage = directed_coverage + (
                teacher_weights[:, teacher_index] * nearest_subset
            )
        quotient = quotient + directed_coverage.mean()
    quotient = quotient / views
    # Per-layout V3-W1 already anchors every real source link to its DFS.
    # Adding union_physics would count the same approximate measurement model
    # twice. The only new theorem-derived constraint is directed set inclusion.
    return quotient, union_physics, quotient


def _gi_second_state(
    q_vectors: torch.Tensor,
    reports: torch.Tensor,
    *,
    ridge_strength: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply CSMI's degree-two inverse to a differentiable RF report.

    Geometry is detached by the caller.  Therefore this loss cannot be reduced
    by moving the hidden operator; only the shared RF encoder/report can adapt.
    """
    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    reports = reports.float()
    rows, observations = [], []
    for left in range(q.shape[2]):
        for right in range(left, q.shape[2]):
            ql, qr = q[:, :, left], q[:, :, right]
            outer = 0.5 * (
                ql.unsqueeze(-1) * qr.unsqueeze(-2)
                + qr.unsqueeze(-1) * ql.unsqueeze(-2)
            )
            rows.append(
                torch.stack(
                    (
                        outer[..., 0, 0],
                        math.sqrt(2.0) * outer[..., 0, 1],
                        outer[..., 1, 1],
                    ),
                    dim=-1,
                )
            )
            observations.append(reports[:, left] * reports[:, right])
    design = torch.stack(rows, dim=2)
    observed = torch.stack(observations, dim=1)
    unit = F.normalize(design, dim=-1, eps=1e-6)
    frame = torch.einsum("bhpc,bhpd->bhcd", unit, unit)
    # AMP is useful for the RF encoder but unsafe (and unsupported by pinv) for
    # these tiny analytic information systems.  Keep the closed-form inverse in
    # FP32 so its geometry is not changed by half-precision roundoff.
    frame_pinv = torch.linalg.pinv(frame.float(), rtol=1e-4, hermitian=True)
    leverage = torch.einsum(
        "bhpc,bhcd,bhpd->bhp", unit, frame_pinv, unit
    ).clamp_min(0.0)
    leverage = leverage / leverage.sum(dim=2, keepdim=True).clamp_min(1e-6)
    information = torch.einsum(
        "bhp,bhpc,bhpd->bhcd", leverage, design, design
    ).float()
    natural = torch.einsum(
        "bhp,bhpc,bpe->bhce", leverage, design, observed
    ).float()
    trace = information.diagonal(dim1=-2, dim2=-1).sum(-1)
    ridge = (float(ridge_strength) * trace / 3.0).clamp_min(1e-4)
    eye = torch.eye(3, device=q.device, dtype=q.dtype).view(1, 1, 3, 3)
    state = torch.linalg.solve(
        information + ridge[..., None, None] * eye,
        natural,
    )
    raw_information = torch.einsum("bhpc,bhpd->bhcd", design, design)
    return state, raw_information


def operator_gauge_identification_loss(
    model,
    output: POMOutput,
    pair_features: torch.Tensor,
    reflected_pair_features: torch.Tensor,
    ap: torch.Tensor,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    views_per_event: int,
    alignment_mode: str = "per_operator",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align synchronized source operators in their observable task gauge.

    The receiver union is a stop-gradient teacher.  Each deployable layout is
    compared in its own ``A_S^T A_S`` metric, not the union metric: otherwise a
    rank-deficient subset would be punished for coordinates it cannot observe,
    contradicting finite-view identifiability.
    """
    views = int(views_per_event)
    if views <= 1 or labels.numel() % views:
        raise ValueError("GI requires grouped batches with at least two views")
    grouped_labels = labels.view(-1, views)
    if not torch.equal(grouped_labels, grouped_labels[:, :1].expand_as(grouped_labels)):
        raise ValueError("GI batch mixes different physical events")
    if reflected_pair_features is None:
        raise RuntimeError("GI requires reflected CSMI report features")
    student_reports = getattr(
        model, "_last_cross_reynolds_second_reports_for_loss", None
    )
    if student_reports is None:
        raise RuntimeError("GI did not receive a differentiable CSMI report")

    events = labels.numel() // views
    links = pair_ids.shape[1]
    repeated_ids = pair_ids.view(events, views * links)
    repeated_features = pair_features.view(events, views * links, -1)
    repeated_reflected = reflected_pair_features.view(events, views * links, -1)
    repeated_dfs = dfs.view(events, views * links, dfs.shape[-2], dfs.shape[-1])
    repeated_ap = ap.view(
        events,
        views * links,
        model.ap_channels,
        ap.shape[-2],
        ap.shape[-1],
    )
    union_ids = torch.unique(repeated_ids[0], sorted=True)
    present = repeated_ids.unsqueeze(-1) == union_ids.view(1, 1, -1)
    if not bool(present.any(dim=1).all()):
        raise ValueError("GI events do not share one source receiver union")
    first = present.to(torch.int64).argmax(dim=1)
    event_index = torch.arange(events, device=pair_ids.device).unsqueeze(-1)
    union_pair_ids = repeated_ids[event_index, first]
    union_features = repeated_features[event_index, first]
    union_reflected = repeated_reflected[event_index, first]
    union_dfs = repeated_dfs[event_index, first]
    union_ap = repeated_ap[event_index, first].flatten(1, 2)

    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if ap.is_cuda else None
    with torch.no_grad():
        teacher_output = model._forward_from_pair_features(
            union_features,
            union_dfs,
            pair_ids=union_pair_ids,
            x_ap=union_ap,
            reflected_pair_features=union_reflected,
        )
        teacher_reports = model._last_cross_reynolds_second_reports_for_loss
        teacher_rx = model.rx_coord_table[union_pair_ids]
        teacher_q = model._projection_vectors(
            teacher_output.positions,
            teacher_output.orientations,
            teacher_rx,
        )
        teacher_state, _ = _gi_second_state(
            teacher_q,
            teacher_reports,
            ridge_strength=model.view_frame_ridge,
        )
        teacher_weights = teacher_output.operator_weights.detach().float()
        teacher_state = teacher_state.detach()
    torch.random.set_rng_state(cpu_rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(cuda_rng_state)

    student_rx = model.rx_coord_table[pair_ids]
    student_q = model._projection_vectors(
        output.positions,
        output.orientations,
        student_rx,
    )
    student_state, student_information = _gi_second_state(
        student_q,
        student_reports,
        ridge_strength=model.view_frame_ridge,
    )
    if alignment_mode == "posterior_mean":
        # Retained only as a causal ablation: averaging before alignment lets
        # hidden hypotheses cancel one another and is not the GI proposition.
        student_weights = output.operator_weights.detach().float()
        student_mean = torch.einsum(
            "bh,bhce->bce", student_weights, student_state
        )
        teacher_mean = torch.einsum(
            "bh,bhce->bce", teacher_weights, teacher_state
        )
        metric = torch.einsum(
            "bh,bhcd->bcd", student_weights, student_information
        ).detach().float()
        target = (
            teacher_mean[:, None]
            .expand(-1, views, -1, -1)
            .reshape_as(student_mean)
        )
        delta = student_mean - target
        per_channel = torch.einsum("bce,bcd,bde->be", delta, metric, delta)
        trace = metric.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)
        loss = (per_channel.mean(-1) / trace).mean()
        eigenvalues = torch.linalg.eigvalsh(metric.float())
        rank = (
            eigenvalues / eigenvalues[..., -1:].clamp_min(1e-8) > 1e-4
        ).sum(-1).float().mean()
        return loss, delta.square().mean().detach(), rank.detach()
    if alignment_mode != "per_operator":
        raise ValueError(
            "pom_gi_alignment_mode must be 'per_operator' or "
            f"'posterior_mean', got {alignment_mode!r}"
        )

    # Hidden hypotheses are distinct candidate explanations.  Align each one
    # in its own observable metric before applying the detached full-source
    # posterior; averaging states first would let operators cancel one
    # another and would no longer implement the GI proposition.
    target = (
        teacher_state[:, None]
        .expand(-1, views, -1, -1, -1)
        .reshape_as(student_state)
    )
    posterior = (
        teacher_weights[:, None]
        .expand(-1, views, -1)
        .reshape(student_state.shape[0], student_state.shape[1])
    )
    metric = student_information.detach().float()
    delta = student_state - target
    per_channel = torch.einsum("bhce,bhcd,bhde->bhe", delta, metric, delta)
    trace = metric.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)
    per_operator = per_channel.mean(-1) / trace
    loss = (posterior * per_operator).sum(-1).mean()
    eigenvalues = torch.linalg.eigvalsh(metric.float())
    operator_rank = (
        eigenvalues / eigenvalues[..., -1:].clamp_min(1e-8) > 1e-4
    ).sum(-1).float()
    rank = (posterior * operator_rank).sum(-1).mean()
    raw_msd = (
        posterior * delta.square().mean(dim=(-1, -2))
    ).sum(-1).mean()
    return loss, raw_msd.detach(), rank.detach()


def within_layout_singleton_gauge_identification_loss(
    model,
    output: POMOutput,
    pair_features: torch.Tensor,
    reflected_pair_features: torch.Tensor,
    ap: torch.Tensor,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    alignment_mode: str = "per_operator",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-deficient GI stress test for one fixed multi-link layout.

    The full layout is a stop-gradient teacher.  Each singleton link is a
    student and is compared with the teacher only in that singleton's analytic
    observable metric.  This is deliberately *not* the normal GI proposition:
    a singleton cannot identify the three-dimensional degree-two state.  The
    objective merely tests whether observable gauge agreement can preserve a
    strong full-layout CSMI solution when no second source layout exists.
    """
    if pair_ids.shape[1] < 2:
        raise ValueError("singleton GI stress test requires at least two links")
    if reflected_pair_features is None:
        raise RuntimeError("singleton GI requires reflected CSMI report features")
    teacher_reports = getattr(
        model, "_last_cross_reynolds_second_reports_for_loss", None
    )
    if teacher_reports is None:
        raise RuntimeError("singleton GI did not receive a differentiable report")

    teacher_rx = model.rx_coord_table[pair_ids]
    teacher_q = model._projection_vectors(
        output.positions,
        output.orientations,
        teacher_rx,
    )
    teacher_state, _ = _gi_second_state(
        teacher_q,
        teacher_reports,
        ridge_strength=model.view_frame_ridge,
    )
    teacher_state = teacher_state.detach()
    teacher_weights = output.operator_weights.detach().float()

    losses, raw_msds, ranks = [], [], []
    for link_index in range(pair_ids.shape[1]):
        start = link_index * model.ap_channels
        stop = start + model.ap_channels
        student_output = model._forward_from_pair_features(
            pair_features[:, link_index : link_index + 1],
            dfs[:, link_index : link_index + 1],
            pair_ids=pair_ids[:, link_index : link_index + 1],
            x_ap=ap[:, start:stop],
            reflected_pair_features=(
                reflected_pair_features[:, link_index : link_index + 1]
            ),
        )
        student_reports = getattr(
            model, "_last_cross_reynolds_second_reports_for_loss", None
        )
        student_rx = model.rx_coord_table[
            pair_ids[:, link_index : link_index + 1]
        ]
        student_q = model._projection_vectors(
            student_output.positions,
            student_output.orientations,
            student_rx,
        )
        student_state, student_information = _gi_second_state(
            student_q,
            student_reports,
            ridge_strength=model.view_frame_ridge,
        )
        if alignment_mode == "posterior_mean":
            student_weights = student_output.operator_weights.detach().float()
            student_mean = torch.einsum(
                "bh,bhce->bce", student_weights, student_state
            )
            teacher_mean = torch.einsum(
                "bh,bhce->bce", teacher_weights, teacher_state
            )
            metric = torch.einsum(
                "bh,bhcd->bcd", student_weights, student_information
            ).detach().float()
            delta = student_mean - teacher_mean
            per_channel = torch.einsum(
                "bce,bcd,bde->be", delta, metric, delta
            )
            trace = metric.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)
            losses.append((per_channel.mean(-1) / trace).mean())
            raw_msds.append(delta.square().mean())
            eigenvalues = torch.linalg.eigvalsh(metric.float())
            ranks.append(
                (
                    eigenvalues / eigenvalues[..., -1:].clamp_min(1e-8)
                    > 1e-4
                ).sum(-1).float().mean()
            )
            continue
        if alignment_mode != "per_operator":
            raise ValueError(
                "singleton GI alignment must be 'posterior_mean' or "
                f"'per_operator', got {alignment_mode!r}"
            )

        metric = student_information.detach().float()
        delta = student_state - teacher_state
        per_channel = torch.einsum(
            "bhce,bhcd,bhde->bhe", delta, metric, delta
        )
        trace = metric.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)
        per_operator = per_channel.mean(-1) / trace
        losses.append((teacher_weights * per_operator).sum(-1).mean())
        raw_msds.append(
            (teacher_weights * delta.square().mean(dim=(-1, -2)))
            .sum(-1)
            .mean()
        )
        eigenvalues = torch.linalg.eigvalsh(metric.float())
        operator_rank = (
            eigenvalues / eigenvalues[..., -1:].clamp_min(1e-8) > 1e-4
        ).sum(-1).float()
        ranks.append((teacher_weights * operator_rank).sum(-1).mean())

    return (
        torch.stack(losses).mean(),
        torch.stack(raw_msds).mean().detach(),
        torch.stack(ranks).mean().detach(),
    )


def weak_evidence_fiber_curvature_loss(
    model,
    output: POMOutput,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
) -> torch.Tensor:
    """Suppress unsupported turning without inventing a physical trajectory.

    A motion component may be weak because it is tangent to one Fresnel view,
    so low energy in one link must never be interpreted as "no motion".
    The gate therefore uses the strongest synchronized-link Motion-Tube
    evidence.  It activates only when *all* links are weak and the current
    projection frame is anisotropic.  Within that set it penalizes direction
    changes of the atom-weighted equivalent motion, not speed magnitude:
    constant unobserved motion and evidence-supported O/Z turns remain legal.

    Geometry/evidence gates are detached.  The loss can simplify a semantic
    completion but cannot rotate the hidden operator to make itself vanish.
    """
    target = model._target_dfs_distribution(dfs)
    _, tube_mass = model._motion_tube_reference(target)
    # DFS snapshots are normalized, so one global absolute threshold often
    # saturates.  Use a detached within-event robust scale: this compares
    # temporal support, not gesture amplitude across samples or classes.
    scale = torch.quantile(
        tube_mass.detach().flatten(1), 0.75, dim=1, keepdim=True
    ).clamp_min(1e-6)
    confidence = (tube_mass / scale[:, None]).clamp(0.0, 1.0)
    weak_all_links = 1.0 - confidence.max(dim=1).values

    rx_coords = model.rx_coord_table[pair_ids]
    q = model._projection_vectors(
        output.positions, output.orientations, rx_coords
    ).detach()
    q = F.normalize(q, dim=-1, eps=1e-6)
    frame = torch.einsum("bhnc,bhnd->bhcd", q, q)
    eigenvalues = torch.linalg.eigvalsh(frame.float())
    anisotropy = (
        (eigenvalues[..., 1] - eigenvalues[..., 0])
        / eigenvalues.sum(dim=-1).clamp_min(1e-6)
    ).to(output.motion_velocities.dtype).detach()

    mean_velocity = (
        output.motion_weights.unsqueeze(-1) * output.motion_velocities
    ).sum(dim=-2)
    previous = mean_velocity[..., :-1, :]
    current = mean_velocity[..., 1:, :]
    cross = previous[..., 0] * current[..., 1] - previous[..., 1] * current[..., 0]
    previous_speed = previous.norm(dim=-1)
    current_speed = current.norm(dim=-1)
    speed_product = previous_speed * current_speed
    turning = cross.square() / speed_product.square().clamp_min(0.05**4)
    moving = (torch.minimum(previous_speed, current_speed) / 0.20).clamp(0.0, 1.0)
    gate = (
        weak_all_links[:, None, 1:].detach()
        * anisotropy.square().unsqueeze(-1)
        * moving.detach()
    )
    return (gate * turning).sum() / gate.sum().clamp_min(1.0)


def projection_constrained_minimum_action_loss(
    model,
    output: POMOutput,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    sinkhorn_temperature: float = 0.05,
    sinkhorn_iterations: int = 5,
    weak_evidence_only: bool = False,
    weak_form_radius: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Remove motion changes unsupported by any synchronized projection.

    Let ``mu_t`` be the unordered atomic measure of normalized 2-D velocity.
    A Doppler view is the Lipschitz push-forward

        p_{h,n,t} = (k q_{h,n})_# mu_t.

    Wasserstein contraction therefore gives a per-view lower bound on the
    latent velocity-space action:

        W1(mu_t, mu_{t+1}) >=
        W1(p_{n,t}, p_{n,t+1}) / (k ||q_{h,n}||).

    The strongest synchronized view supplies the observable lower bound.  The
    positive *excess* above that bound is motion created in the projection
    fiber rather than required by the measurements.  Minimizing only this
    excess is a one-sided variational/PINN residual: observable O/Z turns stay
    legal, while unsupported tail folding is assigned its minimum-action lift.

    Consecutive unordered atom measures are coupled by a tiny entropic OT
    problem.  This avoids treating atom indices as named body parts.  Geometry
    and the measured lower bound are detached, so the semantic task cannot
    rotate the hidden operator or alter the evidence to make the loss vanish.
    """
    if sinkhorn_temperature <= 0.0:
        raise ValueError("sinkhorn_temperature must be positive.")
    if sinkhorn_iterations < 1:
        raise ValueError("sinkhorn_iterations must be at least one.")
    if weak_form_radius < 0:
        raise ValueError("weak_form_radius must be non-negative.")

    velocities = (
        output.motion_velocities.float() / max(float(model.max_speed_m_s), 1e-6)
    )
    weights = output.motion_weights.float().clamp_min(1e-7)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-7)
    source_weight = weights[..., :-1, :]
    target_weight = weights[..., 1:, :]
    source_velocity = velocities[..., :-1, :, :]
    target_velocity = velocities[..., 1:, :, :]

    cost = torch.linalg.vector_norm(
        source_velocity.unsqueeze(-2) - target_velocity.unsqueeze(-3),
        dim=-1,
    )
    log_kernel = -cost / max(float(sinkhorn_temperature), 1e-5)
    log_source_weight = source_weight.log()
    log_target_weight = target_weight.log()
    log_left = torch.zeros_like(source_weight)
    log_right = torch.zeros_like(target_weight)
    for _ in range(int(sinkhorn_iterations)):
        log_left = log_source_weight - torch.logsumexp(
            log_kernel + log_right.unsqueeze(-2), dim=-1
        )
        log_right = log_target_weight - torch.logsumexp(
            log_kernel + log_left.unsqueeze(-1), dim=-2
        )
    log_plan = (
        log_left.unsqueeze(-1)
        + log_kernel
        + log_right.unsqueeze(-2)
    )
    plan = log_plan.exp()
    latent_action = (plan * cost).sum(dim=(-2, -1))

    with torch.no_grad():
        target_dfs = model._target_dfs_distribution(dfs).float()
        reference, tube_mass = model._motion_tube_reference(target_dfs)
        reference_cdf = reference.cumsum(dim=-1)
        doppler_frequencies = model.doppler_frequencies.float()
        bin_width_hz = float(
            (doppler_frequencies[1] - doppler_frequencies[0]).abs()
        )
        observed_w1_hz = (
            reference_cdf[..., 1:, :] - reference_cdf[..., :-1, :]
        ).abs().sum(dim=-1) * bin_width_hz

        # A coherent tube must exist at both ends of a transport interval.
        # Its absolute mass is small after snapshot normalization, so use a
        # detached within-event scale rather than treating raw mass as a
        # probability.  This contains no cross-sample or "static" threshold.
        support_scale = torch.quantile(
            tube_mass.flatten(1), 0.75, dim=1, keepdim=True
        ).clamp_min(1e-7)
        relative_support = (
            tube_mass / support_scale[:, None]
        ).clamp(0.0, 1.0)
        interval_support = torch.sqrt(
            relative_support[..., 1:].clamp_min(0.0)
            * relative_support[..., :-1].clamp_min(0.0)
        ).clamp(0.0, 1.0)

        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions.detach(),
            output.orientations.detach(),
            rx_coords,
        )
        doppler_hz_per_normalized_speed = (
            q_vectors.norm(dim=-1)
            / float(model.wavelength_m)
            * float(model.max_speed_m_s)
        ).clamp_min(1e-4)
        per_link_lower_bound = (
            observed_w1_hz[:, None]
            * interval_support[:, None]
            / doppler_hz_per_normalized_speed.unsqueeze(-1)
        )
        observable_lower_bound = per_link_lower_bound.max(dim=2).values

    excess_action = F.relu(latent_action - observable_lower_bound)
    operator_weight = output.operator_weights.detach().float()
    operator_weight = operator_weight / operator_weight.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-7)
    per_interval_excess = (
        operator_weight.unsqueeze(-1) * excess_action
    ).sum(dim=1)
    if weak_evidence_only:
        # In the forced continuity equation, coherent synchronized Doppler
        # support is evidence for a nonzero control/acceleration.  Only the
        # complement is regularized.  Taking the strongest view prevents a
        # Fresnel-tangent link from vetoing motion visible to another link.
        synchronized_support = interval_support.max(dim=1).values
        if weak_form_radius > 0:
            # Weak-form temporal test function: an isolated low-velocity
            # turning/stopping point is supported by evidence immediately
            # before or after it, whereas an unsupported tail remains weak
            # throughout the compact window.
            radius = int(weak_form_radius)
            synchronized_support = F.max_pool1d(
                synchronized_support.unsqueeze(1),
                kernel_size=2 * radius + 1,
                stride=1,
                padding=radius,
            ).squeeze(1)
        weak_evidence_weight = (1.0 - synchronized_support).detach()
        loss = (weak_evidence_weight * per_interval_excess).mean()
    else:
        weak_evidence_weight = torch.ones_like(per_interval_excess)
        loss = per_interval_excess.mean()
    diagnostics = {
        "latent_action": latent_action.detach().mean(),
        "observable_action_lower_bound": observable_lower_bound.detach().mean(),
        "excess_action": excess_action.detach().mean(),
        "minimum_action_weak_evidence_weight": (
            weak_evidence_weight.detach().mean()
        ),
    }
    return loss.to(output.motion_velocities.dtype), diagnostics


def physical_operator_family_coverage_loss(
    model,
    output: POMOutput,
    pair_ids: torch.Tensor,
) -> torch.Tensor:
    """Keep hidden operators on a coordinate-defined physical family.

    Every predicted operator is already a realizable bistatic projection at
    one learned position, but class gradients may collapse all H proposals to
    the same semantically convenient part of that family.  Compare
    orientation-invariant link-space Gram matrices and require the proposal
    set to cover fixed quadrature representatives of the whole position
    family.  This is a set constraint (symmetric Chamfer), so operator slots
    have no imposed identity.  With one link every normalized Gram is [1] and
    the loss is exactly zero.
    """
    rx_coords = model.rx_coord_table[pair_ids]
    predicted_q = model._projection_vectors(
        output.positions, output.orientations, rx_coords
    )
    predicted_unit = F.normalize(predicted_q, dim=-1, eps=1e-6)
    predicted_gram = torch.einsum(
        "bhnc,bhmc->bhnm", predicted_unit, predicted_unit
    )

    mask = torch.ones(
        pair_ids.shape, device=pair_ids.device, dtype=predicted_q.dtype
    )
    family_q = model._position_quadrature_projection_vectors(
        rx_coords, mask
    ).detach()
    family_unit = F.normalize(family_q, dim=-1, eps=1e-6)
    family_gram = torch.einsum(
        "bsnc,bsmc->bsnm", family_unit, family_unit
    )
    difference = (
        predicted_gram[:, :, None] - family_gram[:, None]
    ).square().mean(dim=(-1, -2))
    predicted_to_family = difference.min(dim=2).values.mean(dim=1)
    family_to_predicted = difference.min(dim=1).values.mean(dim=1)
    return 0.5 * (predicted_to_family + family_to_predicted).mean()


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def unpack(batch, device):
    if len(batch) not in {4, 5}:
        raise ValueError(
            "POM expects (ap, dfs, pair_ids, labels[, path_target])."
        )
    ap, dfs, pair_ids, labels = batch[:4]
    path_target = batch[4] if len(batch) == 5 else None
    return (
        ap.to(device, non_blocking=True),
        dfs.to(device, non_blocking=True),
        pair_ids.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        (
            None
            if path_target is None
            else path_target.to(device, non_blocking=True)
        ),
    )


def random_link_mask(batch_size: int, num_links: int, probability: float, device) -> torch.Tensor:
    mask = torch.ones(batch_size, num_links, device=device)
    if num_links <= 1 or probability <= 0:
        return mask
    selected = torch.rand(batch_size, device=device) < probability
    dropped = torch.randint(0, num_links, (batch_size,), device=device)
    mask[torch.arange(batch_size, device=device)[selected], dropped[selected]] = 0.0
    return mask


def strict_loo_masks(batch_size: int, num_links: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    inference = torch.ones(batch_size, num_links, device=device)
    if num_links < 2:
        return inference, inference
    held_out = torch.randint(0, num_links, (batch_size,), device=device)
    inference[torch.arange(batch_size, device=device), held_out] = 0.0
    return inference, 1.0 - inference


def v717_random_single_drop(batch_size: int, num_links: int, device) -> torch.Tensor:
    """Drop exactly one link per sample, but never fabricate a zero-link view."""
    mask = torch.ones(batch_size, num_links, device=device)
    if num_links < 2:
        return mask
    held_out = torch.randint(0, num_links, (batch_size,), device=device)
    mask[torch.arange(batch_size, device=device), held_out] = 0.0
    return mask


def v717_mask_semantic_loss(
    full: POMOutput,
    masked: POMOutput,
    labels: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One stochastic subset inherits semantics from the full-link particle path.

    The complete synchronized set remains the deployed classifier.  The
    random subset is not asked to invert or reconstruct an omitted link.
    """
    teacher = full.log_probs.detach().exp()
    consistency = F.kl_div(masked.log_probs, teacher, reduction="batchmean")
    subset_ce = F.nll_loss(masked.log_probs, labels)
    weight_ce = float(config.get("v717_mask_ce_weight", 1.0))
    return consistency + weight_ce * subset_ce, consistency


def _v717_dfs_image(distribution: torch.Tensor, x_dfs: torch.Tensor) -> torch.Tensor:
    """Convert normalized (B,N,T,F) spectra to the frozen DFS branch input."""
    b, n, _, _ = distribution.shape
    image = distribution.permute(0, 1, 3, 2).reshape(
        b * n, 1, distribution.shape[-1], distribution.shape[-2]
    )
    image = F.interpolate(
        image,
        size=(x_dfs.shape[-2], x_dfs.shape[-1]),
        mode="bilinear",
        align_corners=False,
    )
    flat = image.flatten(1)
    minimum = flat.min(dim=1).values.view(-1, 1, 1, 1)
    maximum = flat.max(dim=1).values.view(-1, 1, 1, 1)
    image = (image - minimum) / (maximum - minimum).clamp_min(1e-6)
    channels = x_dfs.shape[1] // n
    if channels > 1:
        image = image.expand(-1, channels, -1, -1)
    return image


def v717_frozen_feature_physics_loss(
    model,
    output: POMOutput,
    target_features: torch.Tensor,
    x_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match particle renderings in a fixed action-sensitive DFS metric.

    The posterior-mean rendering keeps the cost independent of the number of
    operator particles.  A counterfactual Rx assignment ensures that the
    fixed representation cannot be matched while silently ignoring geometry.
    """
    posterior = output.operator_weights.detach()
    positive = (posterior[:, :, None, None, None] * output.predicted_dfs).sum(dim=1)

    # Use the most distinct available Rx projection, rather than an arbitrary
    # adjacent receiver.  Selection is label-free and based only on known
    # geometry plus the current hidden-operator particles.
    true_coords = model.rx_coord_table[pair_ids]
    true_q = model._projection_vectors(
        output.positions, output.orientations, true_coords
    )
    true_unit = F.normalize(true_q, dim=-1)
    candidate_scores = []
    for candidate_id in range(1, model.rx_coord_table.shape[0]):
        candidate_ids = torch.full_like(pair_ids, candidate_id)
        candidate_q = model._projection_vectors(
            output.positions,
            output.orientations,
            model.rx_coord_table[candidate_ids],
        )
        signed_distance = 1.0 - (
            true_unit * F.normalize(candidate_q, dim=-1)
        ).sum(-1)
        score = (posterior.unsqueeze(-1) * signed_distance).sum(1)
        score = score.masked_fill(pair_ids == candidate_id, -1.0)
        candidate_scores.append(score)
    wrong_pair_ids = torch.stack(candidate_scores, dim=-1).argmax(-1) + 1
    wrong_coords = model.rx_coord_table[wrong_pair_ids]
    wrong_q = model._projection_vectors(
        output.positions, output.orientations, wrong_coords
    )
    wrong_all = model._project_dfs(
        wrong_q, output.motion_weights, output.motion_velocities
    )
    negative = (posterior[:, :, None, None, None] * wrong_all).sum(dim=1)

    synthetic = torch.cat((positive, negative), dim=0)
    synthetic_images = _v717_dfs_image(synthetic, x_dfs)
    encoded = model._dfs_observation_features(synthetic_images)
    b, n = pair_ids.shape
    positive_features, negative_features = encoded.view(2, b, n, -1)
    target = target_features.detach()

    if str(config.get("v717_feature_metric", "cosine")) == "temporal_centered":
        temporal_bins = int(config.get("v717_temporal_bins", 14))

        def motion_distance(left, right):
            channels = left.shape[-1] // temporal_bins
            left = left.view(b, n, channels, temporal_bins)
            right = right.view(b, n, channels, temporal_bins)
            # Remove time-constant background response and compare both the
            # residual trajectory and its temporal changes.  This keeps the
            # frozen layer-2 metric but prevents static/high-energy offsets
            # from dominating it.
            left_centered = left - left.mean(dim=-1, keepdim=True)
            right_centered = right - right.mean(dim=-1, keepdim=True)
            centered = 1.0 - F.cosine_similarity(
                left_centered.flatten(start_dim=2),
                right_centered.flatten(start_dim=2),
                dim=-1,
            )
            left_delta = left[..., 1:] - left[..., :-1]
            right_delta = right[..., 1:] - right[..., :-1]
            delta = 1.0 - F.cosine_similarity(
                left_delta.flatten(start_dim=2),
                right_delta.flatten(start_dim=2),
                dim=-1,
            )
            return 0.5 * (centered + delta)

        positive_distance = motion_distance(positive_features, target)
        negative_distance = motion_distance(negative_features, target)
    else:
        positive_distance = 1.0 - F.cosine_similarity(
            positive_features, target, dim=-1
        )
        negative_distance = 1.0 - F.cosine_similarity(
            negative_features, target, dim=-1
        )
    feature_loss = positive_distance.mean()
    margin = float(config.get("v717_geometry_margin", 0.05))
    geometry_loss = F.relu(
        margin + positive_distance - negative_distance
    ).mean()
    gap = (negative_distance.detach() - positive_distance.detach()).mean()
    accuracy = (negative_distance.detach() > positive_distance.detach()).float().mean()
    return feature_loss, geometry_loss, gap, accuracy


def uniform_operator_softmin(
    errors: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Marginalize mutually exclusive hidden operators under a fixed prior.

    ``errors`` has shape ``(B,H)``.  This is the Gibbs negative
    log-marginal with a uniform prior over the H latent operators:

        -tau log mean_h exp(-e_h / tau).

    No learned posterior can move probability mass to manufacture an easier
    physical target.  In the zero-temperature limit it becomes existential
    feasibility (minimum error), while finite temperature keeps gradients for
    all still-plausible hidden states.
    """
    if errors.ndim != 2:
        raise ValueError("operator errors must have shape (B,H)")
    if temperature <= 0.0:
        raise ValueError("softmin temperature must be positive")
    return -temperature * (
        torch.logsumexp(-errors / temperature, dim=1)
        - math.log(float(errors.shape[1]))
    )


def adaptive_uniform_operator_marginal(
    errors: torch.Tensor,
    minimum_temperature: float = 0.05,
) -> torch.Tensor:
    """Marginalize an unobserved operator at its robust discrepancy scale.

    A near-zero fixed temperature turns the nuisance integral into a hard
    point estimate: whichever particle wins early receives nearly all of the
    physics gradient.  That is not justified when the radio forward model is
    imperfect.  Here the likelihood temperature is the detached per-sample
    MAD of the mutually exclusive operator residuals.  Ambiguous observations
    therefore retain several physical explanations, while a genuinely sharp
    residual landscape still contracts the posterior.  The floor is the
    irreducible discrepancy of the dimensionless weak characteristic score.
    """
    if errors.ndim != 2:
        raise ValueError("operator errors must have shape (B,H)")
    if minimum_temperature <= 0.0:
        raise ValueError("minimum_temperature must be positive")
    median = errors.detach().median(dim=1, keepdim=True).values
    mad = (errors.detach() - median).abs().median(dim=1).values
    temperature = (1.4826 * mad).clamp_min(float(minimum_temperature))
    return -temperature * (
        torch.logsumexp(-errors / temperature.unsqueeze(1), dim=1)
        - math.log(float(errors.shape[1]))
    )


def losses(
    output: POMOutput,
    labels: torch.Tensor,
    config: dict,
    projection_sample_weight: torch.Tensor | None = None,
):
    classification = F.nll_loss(output.log_probs, labels)
    if output.physical_log_probs is None:
        supervised_classification = classification
    else:
        # The physical motion path keeps exactly its original direct label
        # supervision.  The joint predictor uses a detached physical logit,
        # so this additional term updates only the isolated semantic fiber.
        physical_classification = F.nll_loss(
            output.physical_log_probs, labels
        )
        supervised_classification = (
            float(
                config.get("pom_physical_classification_duplicate_weight", 1.0)
            )
            * physical_classification
            + float(
                config.get(
                    "pom_conditional_innovation_classification_weight",
                    config.get(
                        "pom_isolated_semantic_fiber_classification_weight",
                        1.0,
                    ),
                )
            )
            * classification
        )
        # A low-dimensional semantic fiber has a trivial constant solution
        # when the physical source classifier is already nearly perfect: the
        # joint residual receives almost no label innovation, while LOO
        # consistency actively rewards collapse.  An optional fiber-only
        # objective removes exactly that degeneracy.  It cannot update the
        # radio encoder or physical carrier because the fiber input is
        # stop-gradient, and its contribution to the deployed classifier is
        # still norm bounded by the model interface.
        fiber_aux_weight = float(
            config.get("pom_isolated_semantic_fiber_aux_weight", 0.0)
        )
        if (
            fiber_aux_weight > 0.0
            and output.isolated_semantic_residual_logits is not None
        ):
            fiber_log_probs = F.log_softmax(
                output.isolated_semantic_residual_logits,
                dim=-1,
            )
            supervised_classification = (
                supervised_classification
                + fiber_aux_weight * F.nll_loss(fiber_log_probs, labels)
            )
    if output.measure_transport_prior_log_probs is not None:
        supervised_classification = supervised_classification + float(
            config.get("pom_measure_transport_prior_auxiliary_weight", 0.0)
        ) * F.nll_loss(output.measure_transport_prior_log_probs, labels)
    projection_aggregation = str(
        config.get("pom_projection_loss_aggregation", "posterior_mean")
    )
    if projection_aggregation == "physical_posterior":
        # Hidden user state makes the operator particles mutually exclusive
        # hypotheses.  Physics should fit explanations supported by the
        # observed DFS, while the semantic head continues to marginalize the
        # unobserved state under its prior.  Keeping these two measures
        # separate prevents source-domain physical selection from rewriting
        # deployment class evidence.
        scale = max(
            float(config.get("pom_projection_loss_posterior_scale", 120.0)),
            1e-6,
        )
        log_prior = torch.log_softmax(output.prior_logits, dim=1)
        physical_weights = torch.softmax(
            log_prior - scale * output.projection_errors.detach(),
            dim=1,
        )
        projection_per_sample = (
            physical_weights.detach() * output.projection_errors
        ).sum(dim=1)
    elif projection_aggregation == "posterior_mean":
        # The detached posterior makes the physical objective fit the
        # explanations currently selected by the model without rewarding
        # weight collapse.
        projection_per_sample = (
            output.operator_weights.detach() * output.projection_errors
        ).sum(dim=1)
    elif projection_aggregation == "uniform_softmin":
        projection_per_sample = uniform_operator_softmin(
            output.projection_errors,
            float(
                config.get(
                    "pom_projection_loss_softmin_temperature",
                    0.01,
                )
            ),
        )
    elif projection_aggregation == "adaptive_uniform_marginal":
        projection_per_sample = adaptive_uniform_operator_marginal(
            output.projection_errors,
            float(
                config.get(
                    "pom_projection_loss_minimum_temperature",
                    0.05,
                )
            ),
        )
    else:
        raise ValueError(
            "pom_projection_loss_aggregation must be 'posterior_mean', "
            "'physical_posterior', 'uniform_softmin' or "
            "'adaptive_uniform_marginal', "
            f"got {projection_aggregation!r}."
        )
    if projection_sample_weight is not None:
        projection_per_sample = projection_per_sample * projection_sample_weight
    projection = projection_per_sample.mean()
    diversity = output.diversity_loss
    total = (
        float(config.get("pom_supervised_classification_weight", 1.0))
        * supervised_classification
        + float(config.get("pom_projection_loss_weight", 2.0)) * projection
        + float(config.get("pom_diversity_loss_weight", 0.01)) * diversity
    )
    if output.conditional_innovation_reconstruction_loss is not None:
        total = total + float(
            config.get("pom_conditional_innovation_reconstruction_weight", 0.0)
        ) * output.conditional_innovation_reconstruction_loss
    if output.conditional_innovation_crossview_loss is not None:
        total = total + float(
            config.get("pom_conditional_innovation_crossview_weight", 0.0)
        ) * output.conditional_innovation_crossview_loss
    if output.projection_likelihood_calibration_loss is not None:
        total = total + float(
            config.get("pom_projection_likelihood_calibration_weight", 0.0)
        ) * output.projection_likelihood_calibration_loss
    carrier_auxiliary = classification.new_zeros(())
    if output.carrier_log_probs is not None:
        carrier_auxiliary = F.nll_loss(
            output.carrier_log_probs,
            labels,
        )
        total = total + float(
            config.get("pom_motion_carrier_auxiliary_weight", 0.0)
        ) * carrier_auxiliary
    output.carrier_auxiliary_loss = carrier_auxiliary.detach()
    observable_moment = classification.new_zeros(())
    if output.observable_moment_errors is not None:
        moment_aggregation = str(
            config.get("pom_observable_moment_aggregation", "posterior_mean")
        )
        if moment_aggregation == "minimum":
            # The effective user state/operator is hidden, so physical
            # feasibility is existential.  Averaging violations over mutually
            # exclusive hypotheses wrongly demands that every user pose explain
            # the same observation.  The minimum is the finite-particle
            # approximation of inf_g d(A_g mu_g, y).
            observable_moment = output.observable_moment_errors.min(dim=1).values.mean()
        elif moment_aggregation == "softmin":
            temperature = max(
                float(config.get("pom_observable_moment_temperature", 0.01)),
                1e-6,
            )
            errors = output.observable_moment_errors
            observable_moment = (
                -temperature * torch.logsumexp(-errors / temperature, dim=1)
                + temperature * math.log(float(errors.shape[1]))
            ).mean()
        elif moment_aggregation == "posterior_mean":
            observable_moment = (
                output.operator_weights.detach() * output.observable_moment_errors
            ).sum(dim=1).mean()
        else:
            raise ValueError(
                "pom_observable_moment_aggregation must be 'posterior_mean', "
                f"'minimum' or 'softmin', got {moment_aggregation!r}."
            )
        total = total + float(
            config.get("pom_observable_moment_weight", 0.0)
        ) * observable_moment
    output.observable_moment_loss = observable_moment.detach()
    tangent = getattr(output, "fiber_tangent_loss", None)
    if tangent is not None:
        total = total + float(config.get("v75_tangent_weight", 0.0)) * tangent
    witness_semantic = classification.new_zeros(())
    if output.restricted_witness_logits is not None:
        witness_particle_log_probs = torch.log_softmax(
            output.restricted_witness_logits, dim=-1
        )
        witness_log_probs = torch.logsumexp(
            output.operator_weights.detach().clamp_min(1e-8).log().unsqueeze(-1)
            + witness_particle_log_probs,
            dim=1,
        )
        witness_semantic = F.nll_loss(witness_log_probs, labels) + float(
            config.get("pom_task_restricted_consistency_ratio", 0.25)
        ) * F.kl_div(
            witness_log_probs,
            output.log_probs.detach().exp(),
            reduction="batchmean",
        )
        total = total + float(
            config.get("pom_task_restricted_semantic_weight", 0.0)
        ) * witness_semantic
    output.restricted_witness_semantic_loss = witness_semantic.detach()
    return total, classification, projection, diversity


def joint_observable_motion_envelope_loss(
    model,
    output: POMOutput,
    x_dfs: torch.Tensor,
    *,
    link_mask: torch.Tensor | None = None,
    power: float = 8.0,
    beta: float = 0.025,
) -> torch.Tensor:
    """Match the motion envelope jointly observable across synchronized links.

    For link ``n`` and time ``t``, ``E[|f|]`` is a low-order measure of
    *projected* motion.  A weak value on one link cannot certify rest because
    motion may lie in that link's projection nullspace.  Complementary links
    resolve this ambiguity: the high-order power mean

        M_t = (mean_n E[|f|]_{n,t}^p)^(1/p)

    approximates the maximum projected motion visible in any synchronized
    view.  It preserves motion seen by one complementary view, while opposing
    a latent completion whose projections move strongly when every observed
    view is quiet.

    Operator weights are detached so this auxiliary objective must correct the
    motion atoms instead of winning by collapsing the hidden-operator
    posterior.  Unlike a per-link activity gate, it never labels one weak
    projection as static.
    """
    if output.predicted_dfs.ndim != 5:
        raise ValueError("predicted_dfs must have shape (B,H,N,T,F)")
    if power < 1.0:
        raise ValueError("joint motion envelope power must be at least 1")
    if beta <= 0.0:
        raise ValueError("joint motion envelope beta must be positive")

    target = model._target_dfs_distribution(x_dfs).float()
    predicted = output.predicted_dfs.float()
    posterior = output.operator_weights.detach().float()
    posterior_prediction = torch.sum(
        posterior[:, :, None, None, None] * predicted,
        dim=1,
    )

    frequencies = model.doppler_frequencies.to(
        device=predicted.device, dtype=torch.float32
    )
    normalized_abs_frequency = (
        frequencies.abs() / frequencies.abs().max().clamp_min(1.0)
    )
    target_projected_motion = torch.sum(
        target * normalized_abs_frequency.view(1, 1, 1, -1),
        dim=-1,
    )
    predicted_projected_motion = torch.sum(
        posterior_prediction
        * normalized_abs_frequency.view(1, 1, 1, -1),
        dim=-1,
    )

    if link_mask is None:
        active = torch.ones_like(target_projected_motion)
    else:
        if link_mask.shape != target_projected_motion.shape[:2]:
            raise ValueError(
                "link_mask must have shape (B,N) matching the DFS links"
            )
        active = link_mask.float().unsqueeze(-1).expand_as(
            target_projected_motion
        )
    denominator = active.sum(dim=1).clamp_min(1.0)

    def envelope(projected_motion: torch.Tensor) -> torch.Tensor:
        powered = projected_motion.clamp_min(0.0).pow(power) * active
        return (powered.sum(dim=1) / denominator).clamp_min(1e-12).pow(
            1.0 / power
        )

    target_envelope = envelope(target_projected_motion)
    predicted_envelope = envelope(predicted_projected_motion)
    return F.smooth_l1_loss(
        predicted_envelope,
        target_envelope,
        beta=beta,
        reduction="mean",
    ).to(output.log_probs.dtype)


def semantic_feasible_physics_backward(
    model,
    semantic_loss: torch.Tensor,
    physical_losses: torch.Tensor,
    *,
    scaler,
    max_physics_ratio: float,
    trust_link_consensus: bool = False,
    semantic_projection_fraction: torch.Tensor | None = None,
    physics_parameter_scope: str = "all",
) -> dict[str, float]:
    """Apply physics only inside the first-order semantic feasible cone.

    The full-link and LOO-CVaR classification objective is lexicographically
    primary.  A physical gradient is accepted unchanged when it is a descent
    direction for that semantic risk; its conflicting component is otherwise
    removed.  The remaining norm is bounded relative to the semantic step.

    Gradients are obtained from the same forward graph and remain scaled for
    AMP; cosine, projection and norm ratios are invariant to that common
    scale.  Parameters touched only by physics are deliberately ignored:
    without a semantic anchor they could create an auxiliary shortcut.
    """
    if max_physics_ratio < 0.0:
        raise ValueError("max_physics_ratio must be non-negative.")
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    parameters = [parameter for _, parameter in named_parameters]
    if physics_parameter_scope == "all":
        physics_scope = [True] * len(parameters)
    elif physics_parameter_scope == "motion_decoder":
        # The weak integral equation is a residual on the physical state
        # variable mu.  It must not train the signal encoder to manufacture a
        # cleaner observation, nor the classifier/operator prior to exploit a
        # source-domain shortcut.  M6's motion_decoder is exactly the map whose
        # output parameterizes mu_t.
        physics_scope = [
            name.startswith("motion_decoder.") for name, _ in named_parameters
        ]
        if not any(physics_scope):
            raise RuntimeError(
                "motion_decoder physics scope selected but no parameters matched"
            )
    else:
        raise ValueError(
            "physics_parameter_scope must be 'all' or 'motion_decoder', got "
            f"{physics_parameter_scope!r}."
        )
    # Gradient geometry must be measured before dynamic loss scaling.  Squared
    # norms of 2^16-scaled ResNet gradients can overflow FP32 even when the
    # underlying update is finite, corrupting the cone projection itself.
    scale = 1.0
    semantic_gradients = torch.autograd.grad(
        semantic_loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    if physical_losses.ndim == 0:
        physical_losses = physical_losses.unsqueeze(0)
    per_link_gradients = []
    for index, physical_loss in enumerate(physical_losses.unbind()):
        per_link_gradients.append(
            torch.autograd.grad(
                physical_loss,
                parameters,
                retain_graph=index + 1 < physical_losses.numel(),
                allow_unused=True,
            )
        )
    physical_gradients = []
    for in_scope, gradients in zip(physics_scope, zip(*per_link_gradients)):
        if not in_scope:
            physical_gradients.append(None)
            continue
        available = [gradient for gradient in gradients if gradient is not None]
        physical_gradients.append(
            None if not available else torch.stack(available).mean(dim=0)
        )

    semantic_norm_sq = semantic_loss.new_zeros((), dtype=torch.float32)
    physical_norm_sq = semantic_norm_sq.clone()
    dot = semantic_norm_sq.clone()
    for semantic_gradient, physical_gradient in zip(
        semantic_gradients, physical_gradients
    ):
        # The feasible cone lives in the variable block that the physical
        # residual can actually move.  Including classifier/encoder-only
        # semantic gradients in this norm would artificially enlarge the
        # permitted state update and corrupt the orthogonal projection.
        if semantic_gradient is None or physical_gradient is None:
            continue
        semantic_float = semantic_gradient.float()
        semantic_norm_sq = semantic_norm_sq + semantic_float.square().sum()
        physical_float = physical_gradient.float()
        physical_norm_sq = physical_norm_sq + physical_float.square().sum()
        dot = dot + (semantic_float * physical_float).sum()

    semantic_norm = semantic_norm_sq.sqrt()
    physical_norm = physical_norm_sq.sqrt()
    cosine = dot / (semantic_norm * physical_norm).clamp_min(1e-12)
    link_pair_cosines = []
    if trust_link_consensus and len(per_link_gradients) >= 2:
        for left in range(len(per_link_gradients)):
            for right in range(left + 1, len(per_link_gradients)):
                pair_dot = semantic_norm_sq.new_zeros(())
                left_norm_sq = semantic_norm_sq.new_zeros(())
                right_norm_sq = semantic_norm_sq.new_zeros(())
                for semantic_gradient, left_gradient, right_gradient in zip(
                    semantic_gradients,
                    per_link_gradients[left],
                    per_link_gradients[right],
                ):
                    if (
                        semantic_gradient is None
                        or left_gradient is None
                        or right_gradient is None
                    ):
                        continue
                    left_float = left_gradient.float()
                    right_float = right_gradient.float()
                    pair_dot = pair_dot + (left_float * right_float).sum()
                    left_norm_sq = left_norm_sq + left_float.square().sum()
                    right_norm_sq = right_norm_sq + right_float.square().sum()
                link_pair_cosines.append(
                    pair_dot
                    / (left_norm_sq.sqrt() * right_norm_sq.sqrt()).clamp_min(1e-12)
                )
    if link_pair_cosines:
        # The weakest pair determines whether a direction is independently
        # reproducible across all synchronized projections. Negative/orthogonal
        # evidence has no authority to override the semantic quotient.
        link_agreement = torch.stack(link_pair_cosines).min().clamp(0.0, 1.0)
    else:
        link_agreement = semantic_norm_sq.new_zeros(())
    if semantic_projection_fraction is None:
        projection_fraction = 1.0 - link_agreement
    else:
        projection_fraction = semantic_projection_fraction.detach().float().clamp(
            0.0, 1.0
        )
    conflict_coefficient = projection_fraction * torch.minimum(
        dot, dot.new_zeros(())
    ) / (
        semantic_norm_sq.clamp_min(1e-12)
    )

    projected_physics: list[torch.Tensor | None] = []
    projected_norm_sq = semantic_norm_sq.new_zeros(())
    for semantic_gradient, physical_gradient in zip(
        semantic_gradients, physical_gradients
    ):
        if semantic_gradient is None or physical_gradient is None:
            projected_physics.append(None)
            continue
        projected = physical_gradient - conflict_coefficient.to(
            physical_gradient.dtype
        ) * semantic_gradient
        projected_physics.append(projected)
        projected_norm_sq = projected_norm_sq + projected.float().square().sum()
    projected_norm = projected_norm_sq.sqrt()
    physics_scale = torch.minimum(
        projected_norm.new_ones(()),
        max_physics_ratio * semantic_norm / projected_norm.clamp_min(1e-12),
    )

    for parameter, semantic_gradient, projected in zip(
        parameters, semantic_gradients, projected_physics
    ):
        if semantic_gradient is None:
            parameter.grad = None
        elif projected is None:
            parameter.grad = semantic_gradient.detach()
        else:
            parameter.grad = (
                semantic_gradient + physics_scale.to(projected.dtype) * projected
            ).detach()

    return {
        "semantic_physics_cosine": float(cosine.detach().cpu()),
        "physics_gradient_scale": float(physics_scale.detach().cpu()),
        "semantic_gradient_norm": float((semantic_norm / scale).detach().cpu()),
        "projected_physics_gradient_norm": float(
            (projected_norm * physics_scale / scale).detach().cpu()
        ),
        "physics_conflict": float((dot < 0.0).detach().cpu()),
        "physical_link_agreement": float(link_agreement.detach().cpu()),
        "semantic_projection_fraction": float(
            projection_fraction.detach().cpu()
        ),
    }


def particle_gauge_consistency_loss(
    model, output: POMOutput, labels: torch.Tensor, config: dict
) -> torch.Tensor:
    """Train the semantic readout on an exactly equivalent atom ordering.

    The particle generator is detached: this loss cannot change the inferred
    motion to make the auxiliary task easy.  It only removes atom-index
    dependence from the classifier.  Unlike link masking, the transformation
    preserves the full synchronized physical observation and q^T v rendering.
    """
    atoms = output.motion_weights.shape[-1]
    if atoms < 2:
        return labels.new_zeros((), dtype=output.log_probs.dtype)
    permutation = torch.randperm(atoms, device=output.motion_weights.device)
    permuted_weights = output.motion_weights.detach()[..., permutation]
    permuted_velocities = output.motion_velocities.detach()[..., permutation, :]
    particle_logits = model._motion_logits(permuted_weights, permuted_velocities)
    particle_log_probs = torch.log_softmax(particle_logits, dim=-1)
    log_weights = output.operator_weights.detach().clamp_min(1e-8).log()
    permuted_log_probs = torch.logsumexp(
        log_weights.unsqueeze(-1) + particle_log_probs, dim=1
    )
    semantic = F.nll_loss(permuted_log_probs, labels)
    consistency = F.kl_div(
        permuted_log_probs,
        output.log_probs.detach().exp(),
        reduction="batchmean",
        log_target=False,
    )
    return semantic + float(config.get("v719_consistency_ratio", 0.25)) * consistency


def operator_tail_risk(
    output: POMOutput,
    labels: torch.Tensor,
    temperature: float,
    *,
    model=None,
    detach_motion: bool = False,
    gradient_mode: str | None = None,
    pair_ids: torch.Tensor | None = None,
    ambiguity_ridge: float = 0.25,
) -> torch.Tensor:
    """Entropic semantic risk over the operator ambiguity set.

    ``detach_motion=False`` is the historical objective: the worst candidate
    can change both the semantic head and the inferred motion.  That coupling
    admits an undesirable shortcut in which all operator-conditioned motions
    collapse merely to make their labels agree.

    ``detach_motion=True`` treats the inferred particles as a fixed physical
    ambiguity set for this auxiliary objective.  Gradients update the shared
    semantic readout, but cannot shrink or deform the operator fiber.  The
    main classification, LOO semantic, and projection objectives still train
    the inverse model normally.
    """
    temperature = max(float(temperature), 1e-4)
    if gradient_mode is None:
        gradient_mode = "detached" if detach_motion else "direct"
    if gradient_mode not in {
        "direct",
        "detached",
        "geometry_nullspace",
        "geometry_relative_nullspace",
    }:
        raise ValueError(
            "operator tail gradient_mode must be 'direct', 'detached' or "
            f"a geometry null-space mode, got {gradient_mode!r}"
        )
    if gradient_mode == "detached":
        if model is None:
            raise ValueError("model is required for detached operator tail risk")
        particle_logits = model._motion_logits(
            output.motion_weights.detach(), output.motion_velocities.detach()
        )
    elif gradient_mode in {"geometry_nullspace", "geometry_relative_nullspace"}:
        if model is None or pair_ids is None:
            raise ValueError(
                "model and pair_ids are required for geometry null-space risk"
            )
        # Q describes the signed multi-link velocity observations for each
        # hidden operator. Detaching Q prevents labels from moving the hidden
        # operator merely to open an easier semantic gradient route.
        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions.detach(), output.orientations.detach(), rx_coords
        )
        unit_q = F.normalize(q_vectors.detach(), dim=-1, eps=1e-6)
        gram = torch.einsum("bhnc,bhnd->bhcd", unit_q, unit_q)
        eye = torch.eye(2, device=gram.device, dtype=gram.dtype)
        if gradient_mode == "geometry_nullspace":
            ridge = max(float(ambiguity_ridge), 1e-6)
            # Historical V12.1 Tikhonov projector. Its spectrum is
            # lambda/(sigma_i^2+lambda), hence the absolute ridge also changes
            # with link count and proved unnecessarily sensitive in ablation.
            ambiguity = ridge * torch.linalg.inv(
                gram.float() + ridge * eye
            ).to(gram.dtype)
        else:
            # Parameter-free relative observability projector:
            # P_amb = I - Q^T Q / lambda_max(Q^T Q).
            # Its eigenvalues are 1-sigma_i^2/sigma_max^2. A direction observed
            # as strongly as the best direction receives no auxiliary semantic
            # gradient; an exact geometric null direction receives the full
            # gradient. This is invariant to duplicating a link view.
            largest = torch.linalg.eigvalsh(gram.float())[..., -1:].clamp_min(1e-6)
            ambiguity = eye - gram.float() / largest.unsqueeze(-1)
            ambiguity = ambiguity.to(gram.dtype)
        velocity_delta = output.motion_velocities - output.motion_velocities.detach()
        routed_delta = torch.einsum("bhcd,bhtrd->bhtrc", ambiguity, velocity_delta)
        routed_velocities = output.motion_velocities.detach() + routed_delta
        # Atom masses directly change the rendered Doppler distribution and
        # have no analogous 2-D geometric null space, so this auxiliary loss
        # may not alter them.
        particle_logits = model._motion_logits(
            output.motion_weights.detach(), routed_velocities
        )
    else:
        particle_logits = output.particle_logits
    particle_log_probs = torch.log_softmax(particle_logits, dim=-1)
    gather_labels = labels[:, None, None].expand(-1, particle_log_probs.shape[1], 1)
    particle_nll = -particle_log_probs.gather(-1, gather_labels).squeeze(-1)
    log_weights = output.operator_weights.detach().clamp_min(1e-8).log()
    return temperature * torch.logsumexp(
        log_weights + particle_nll / temperature, dim=1
    ).mean()


def loo_fold_outputs(
    model,
    ap,
    dfs,
    pair_ids,
    projection_path_target=None,
    *,
    encoded_evidence=None,
    refresh_encoder_running_stats: bool = False,
    held_out_indices: list[int] | tuple[int, ...] | None = None,
) -> list[POMOutput]:
    """Infer from N-1 links and predict the one held-out synchronized link."""
    num_links = pair_ids.shape[1]
    if num_links < 2:
        return []
    if held_out_indices is None:
        held_out_indices = tuple(range(num_links))
    else:
        held_out_indices = tuple(int(index) for index in held_out_indices)
        if not held_out_indices:
            raise ValueError("held_out_indices must contain at least one fold")
        if min(held_out_indices) < 0 or max(held_out_indices) >= num_links:
            raise ValueError(
                "held_out_indices must index the synchronized input links"
            )
    folds: list[POMOutput] = []
    for held_out in held_out_indices:
        inference_mask = torch.ones(
            pair_ids.shape[0], num_links, device=pair_ids.device, dtype=ap.dtype
        )
        inference_mask[:, held_out] = 0.0
        if encoded_evidence is None:
            fold = model.forward_with_aux(
                ap,
                dfs,
                pair_ids=pair_ids,
                link_mask=inference_mask,
                evidence_mask=1.0 - inference_mask,
                robust_rho=0.0,
                projection_path_target=projection_path_target,
            )
        else:
            if refresh_encoder_running_stats and model.training:
                # Preserve the historical BatchNorm update sequence without
                # building another ResNet autograd graph.  ResNet-18 contains
                # no dropout, so the discarded pass changes only its running
                # statistics; all fold gradients still accumulate through the
                # single cached feature graph exactly as repeated identical
                # encoder evaluations would.
                with torch.no_grad():
                    model.encode_pair_evidence(ap, dfs)
            pair_features, patch_evidence, reflected_pair_features = (
                encoded_evidence
            )
            fold = model._forward_from_pair_features(
                pair_features,
                dfs,
                pair_ids=pair_ids,
                link_mask=inference_mask,
                evidence_mask=1.0 - inference_mask,
                robust_rho=0.0,
                projection_path_target=projection_path_target,
                x_ap=ap,
                patch_evidence=patch_evidence,
                reflected_pair_features=reflected_pair_features,
            )
        folds.append(fold)
    return folds


def projection_realizability_loo_training_certificate(
    model,
    fold: POMOutput,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    held_out: int,
    *,
    predictive_mode: str = "mixture",
):
    """Geometry-conditioned held-view certificate for K3 motion measures.

    The fold was inferred without ``held_out``.  Known Rx coordinates define
    a fixed quadrature over one *shared* hidden user position/orientation.  We
    marginalize that nuisance state and ask whether the retained-view
    posterior predicts dynamic evidence on the held link better than the
    static-clutter null.  No class label, learned radio decoder, or target
    position/orientation label appears in this path.
    """

    link_mask = (pair_ids > 0).to(dfs)
    rx = model.rx_coord_table[pair_ids]
    world_q = model._position_quadrature_projection_vectors(rx, link_mask)
    orientation_nodes = 4
    angles = torch.arange(
        orientation_nodes, device=world_q.device, dtype=world_q.dtype
    ) * (2.0 * math.pi / float(orientation_nodes))
    cosine = angles.cos().view(1, 1, orientation_nodes, 1)
    sine = angles.sin().view(1, 1, orientation_nodes, 1)
    qx = cosine * world_q[:, :, None, :, 0] + sine * world_q[:, :, None, :, 1]
    qy = -sine * world_q[:, :, None, :, 0] + cosine * world_q[:, :, None, :, 1]
    physical_q = torch.stack((qx, qy), dim=-1).flatten(1, 2)
    q, state_prior, weights, velocities = cross_motion_with_projection_states(
        physical_q,
        fold.operator_weights.detach(),
        fold.motion_weights,
        fold.motion_velocities,
    )
    target = model._target_dfs_distribution(dfs)
    evidence = dfs_to_doppler_set_evidence(
        target,
        model.doppler_frequencies,
        background_quantiles=(0.10, 0.20, 0.30),
    )
    return loo_projection_predictive_certificate(
        q,
        state_prior,
        weights,
        velocities,
        evidence,
        model.doppler_frequencies,
        link_mask,
        int(held_out),
        sensor_sigma_hz=max(float(model.doppler_sigma_hz), 1.0),
        predictive_mode=predictive_mode,
    )


def projected_moment_loo_predictive_loss(
    model,
    full: POMOutput,
    folds: list[POMOutput],
    pair_ids: torch.Tensor,
    *,
    temperature: float = 0.02,
) -> torch.Tensor:
    """Rank-aware N-1 -> held-out prediction in the physical moment chart.

    The target is not a raw DFS image.  It is the geometry-blind scalar
    measurement emitted by the shared link encoder: signed carrier motion and
    axial split energy.  A fold must transport its common 2-D inverse to the
    held-out known geometry.  Crucially, each error is multiplied by the exact
    row-space observability of that held-out projection.  A single link is
    therefore never asked to identify its orthogonal velocity; two
    complementary links may supervise the full carrier; the symmetric second
    moment follows the analogous three-dimensional rank boundary.

    Hidden operator candidates form a solution set.  A soft minimum requires
    at least one physically admissible explanation rather than collapsing all
    candidates onto an arbitrary source-domain gauge.
    """
    if not folds:
        return full.log_probs.new_zeros(())
    if (
        full.projected_first_measurements is None
        or full.projected_second_measurements is None
    ):
        raise RuntimeError(
            "Projected-moment LOO loss requires the PMFI architecture."
        )
    tau = max(float(temperature), 1e-5)
    rx_coords = model.rx_coord_table[pair_ids]
    target_first = full.projected_first_measurements.detach()
    target_second = full.projected_second_measurements.detach()
    losses = []
    for held_out, fold in enumerate(folds):
        if (
            fold.reprojected_first_moments is None
            or fold.reprojected_second_moments is None
            or fold.observable_first_projector is None
            or fold.observable_second_projector is None
        ):
            raise RuntimeError("Incomplete PMFI diagnostics in a LOO fold.")
        q = F.normalize(
            model._projection_vectors(
                fold.positions, fold.orientations, rx_coords
            ).float(),
            dim=-1,
            eps=1e-6,
        )
        q_j = q[:, :, held_out]
        p1 = fold.observable_first_projector.float()
        first_observability = torch.einsum(
            "bhc,bhcd,bhd->bh", q_j, p1, q_j
        ).clamp(0.0, 1.0)

        a_j = torch.stack(
            (
                q_j[..., 0].square(),
                2.0 * q_j[..., 0] * q_j[..., 1],
                q_j[..., 1].square(),
            ),
            dim=-1,
        )
        p2 = fold.observable_second_projector.float()
        second_observability = (
            torch.einsum("bhc,bhcd,bhd->bh", a_j, p2, a_j)
            / a_j.square().sum(dim=-1).clamp_min(1e-8)
        ).clamp(0.0, 1.0)

        first_error = (
            fold.reprojected_first_moments[:, :, held_out].float()
            - target_first[:, held_out, None].float()
        ).square().mean(dim=-1)
        second_error = (
            fold.reprojected_second_moments[:, :, held_out].float()
            - target_second[:, held_out, None].float()
        ).square().mean(dim=-1)
        candidate_error = (
            first_observability.detach() * first_error
            + second_observability.detach() * second_error
        )
        # -tau log mean_h exp(-e_h/tau): set-valued prediction, not a forced
        # correspondence between arbitrary hidden-operator slot indices.
        fold_loss = -tau * (
            torch.logsumexp(-candidate_error / tau, dim=1)
            - math.log(candidate_error.shape[1])
        )
        losses.append(fold_loss)
    return torch.stack(losses, dim=1).mean()


def csi_ratio_phase_increment(
    ap: torch.Tensor,
    *,
    steps: int,
    subcarrier_mode: str = "raw",
) -> torch.Tensor:
    """Robust relative CSI-ratio phase motion, shaped ``(B,N,30,T)``.

    The offline tensors independently normalize amplitude and phase, so the
    absolute complex Möbius circle is not identifiable.  Temporal increments,
    temporal order and their cross-subcarrier subspace are still preserved.
    This fixed map removes only phase offset and impulsive wrap/outlier
    contamination; it contains no learned observation decoder.
    """

    if ap.ndim == 5:
        if ap.shape[2] != 1:
            raise ValueError(
                "Five-dimensional AP input must have one channel, got "
                f"{tuple(ap.shape)}."
            )
        ap = ap[:, :, 0]
    if ap.ndim != 4 or ap.shape[-2] < 60:
        raise ValueError(
            "LOO phase physics expects (B,N,60,T) AP input with CSI-ratio "
            f"phase in rows 30:60, got {tuple(ap.shape)}."
        )
    phase = ap[:, :, 30:60].float()
    delta = phase[..., 1:] - phase[..., :-1]
    # Targets are observations, not learnable quantities.  Robust quantiles
    # prevent a phase-wrap impulse from defining the complete physical loss.
    with torch.no_grad():
        flat = delta.flatten(start_dim=-2)
        low = torch.quantile(flat, 0.02, dim=-1, keepdim=True)
        high = torch.quantile(flat, 0.98, dim=-1, keepdim=True)
    delta = torch.maximum(
        torch.minimum(delta, high.unsqueeze(-1)),
        low.unsqueeze(-1),
    )
    delta = F.adaptive_avg_pool1d(
        delta.flatten(end_dim=2).unsqueeze(1), int(steps)
    ).squeeze(1).reshape(*delta.shape[:3], int(steps))
    delta = delta - delta.mean(dim=-1, keepdim=True)
    if subcarrier_mode == "raw":
        return delta
    if subcarrier_mode != "robust_rank2":
        raise ValueError(
            "phase subcarrier mode must be 'raw' or 'robust_rank2', got "
            f"{subcarrier_mode!r}."
        )

    # Thirty CSI-ratio subcarriers share the same motion time axis, but their
    # static multipath/Mobius gains may reverse sign or strongly rescale the
    # phase response. A direct mean can therefore cancel genuine motion.
    # Estimate the common rank-two temporal subspace instead. The second pass
    # downweights subcarriers poorly explained by the first robust subspace;
    # it contains no label, geometry or learned reliability network.
    with torch.no_grad():
        centered = delta - delta.median(dim=-1, keepdim=True).values
        mad = centered.abs().median(dim=-1, keepdim=True).values
        standardized = centered / mad.clamp_min(1e-4)
        standardized = standardized.clamp(-8.0, 8.0)
        _, _, vh0 = torch.linalg.svd(standardized, full_matrices=False)
        rank = min(2, vh0.shape[-2])
        basis0 = vh0[..., :rank, :]
        reconstruction = torch.matmul(
            torch.matmul(standardized, basis0.transpose(-1, -2)),
            basis0,
        )
        residual = torch.linalg.vector_norm(
            standardized - reconstruction, dim=-1
        )
        reference = residual.median(dim=-1, keepdim=True).values.clamp_min(
            1e-4
        )
        quality = 1.0 / (1.0 + (residual / reference).square())
        weighted = standardized * quality.sqrt().unsqueeze(-1)
        _, singular, vh = torch.linalg.svd(weighted, full_matrices=False)
        components = vh[..., :rank, :]
        # Preserve relative rank-one/rank-two evidence while quotienting the
        # arbitrary global phase scale later in the analytic regression.
        relative = singular[..., :rank]
        relative = relative / relative[..., :1].clamp_min(1e-6)
        components = components * relative.unsqueeze(-1)
    return components


def phase_dfs_first_moment_certificate(
    model,
    ap: torch.Tensor,
    dfs: torch.Tensor,
    *,
    steps: int,
) -> torch.Tensor:
    """Return a fixed cross-modal certificate for signed first motion.

    CSI-ratio phase increments and the signed DFS first moment are two noisy
    measurements of the same link-projected velocity.  A first-moment phase
    constraint is admissible only when (i) a majority of phase subcarriers
    agree with the DFS signed moment up to the unavoidable static sign/scale
    nuisance and (ii) the DFS first moment is identifiable relative to its
    even second moment.  Median squared correlation is a closed-form robust
    common-motion statistic: unlike an SVD it introduces no expensive latent
    basis calculation in every batch.  The product below is label-free,
    parameter-free and detached: it can abstain from unreliable physics, but
    cannot be trained into a semantic gate.

    Returns a tensor of shape ``(B,N)`` in ``[0,1]``.
    """

    with torch.no_grad():
        raw_phase = csi_ratio_phase_increment(
            ap,
            steps=int(steps),
            subcarrier_mode="raw",
        ).float()
        centered_phase = raw_phase - raw_phase.median(
            dim=-1, keepdim=True
        ).values
        phase_mad = centered_phase.abs().median(
            dim=-1, keepdim=True
        ).values
        standardized_phase = (
            centered_phase / phase_mad.clamp_min(1e-4)
        ).clamp(-8.0, 8.0)
        target_dfs = model._target_dfs_distribution(dfs).float()
        frequencies = model.doppler_frequencies.to(
            device=target_dfs.device, dtype=target_dfs.dtype
        )
        maximum_doppler = max(
            float(2.0 * model.max_speed_m_s / model.wavelength_m),
            1e-6,
        )
        normalized_frequency = (frequencies / maximum_doppler).clamp(
            -1.0, 1.0
        )
        dfs_first = torch.sum(
            target_dfs * normalized_frequency.view(1, 1, 1, -1),
            dim=-1,
        )
        dfs_second = torch.sum(
            target_dfs * normalized_frequency.square().view(1, 1, 1, -1),
            dim=-1,
        )
        if dfs_first.shape[-1] != int(steps):
            dfs_first = F.adaptive_avg_pool1d(
                dfs_first.flatten(end_dim=1).unsqueeze(1), int(steps)
            ).squeeze(1).reshape(*dfs_first.shape[:2], int(steps))
            dfs_second = F.adaptive_avg_pool1d(
                dfs_second.flatten(end_dim=1).unsqueeze(1), int(steps)
            ).squeeze(1).reshape(*dfs_second.shape[:2], int(steps))

        dfs_curve = dfs_first - dfs_first.mean(dim=-1, keepdim=True)
        per_subcarrier_correlation = (
            (
                standardized_phase
                * dfs_curve.unsqueeze(-2)
            ).sum(dim=-1).square()
            / (
                standardized_phase.square().sum(dim=-1)
                * dfs_curve.square().sum(dim=-1, keepdim=True)
            ).clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        temporal_correlation = per_subcarrier_correlation.median(
            dim=-1
        ).values
        dfs_first_identifiability = (
            dfs_first.square().mean(dim=-1)
            / dfs_second.mean(dim=-1).clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        certificate = (
            temporal_correlation
            * dfs_first_identifiability
        ).clamp(0.0, 1.0)
    return certificate.detach()


def _phase_quotient_regression_error(
    projected_components: torch.Tensor,
    phase_increment: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Profile out only static per-subcarrier Möbius scale/sign nuisance.

    ``projected_components`` has shape ``(B,H,N,T,K)`` and is produced
    analytically as mass-carrying bistatic projections of the K latent motion
    supports.  ``phase_increment`` is ``(B,N,S,T)``.  A constant S-by-K
    coefficient matrix is solved analytically for each event, hypothesis and
    link.  It may change subcarrier scale/sign but cannot reorder time, invent
    a decoder or use class labels.
    """

    u = projected_components.float().permute(0, 1, 2, 4, 3)
    u = u - u.mean(dim=-1, keepdim=True)
    y = phase_increment.float()
    # Expand the observation over hidden user-state hypotheses without
    # materializing a writable copy.
    y_h = y.unsqueeze(1).expand(-1, u.shape[1], -1, -1, -1)
    # This is only a K-by-K profiled nuisance solve (K<=4), but U can be
    # nearly rank deficient when two motion supports coincide or the event is
    # stationary.  Form and solve the normal equations in float64; casting
    # the detached optimum back to float32 keeps the expensive residual and
    # model gradient in the training dtype.
    u64 = u.double()
    y64 = y_h.double()
    gram = torch.matmul(u64, u64.transpose(-1, -2))
    rank = gram.shape[-1]
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
    ridge_scale = (
        float(ridge) * trace / float(max(rank, 1))
    ).clamp_min(1e-6)
    identity = torch.eye(rank, device=u.device, dtype=torch.float64)
    regularized = gram + ridge_scale.unsqueeze(-1) * identity
    cross = torch.matmul(y64, u64.transpose(-1, -2))
    # A = Y U^T (U U^T + lambda I)^-1.  solve() is more stable than an
    # explicit inverse and remains differentiable with respect to U.
    coefficients = torch.linalg.solve(
        regularized,
        cross.transpose(-1, -2),
    ).transpose(-1, -2)
    # The coefficients are profiled nuisance parameters, not a learned
    # decoder.  By the envelope theorem, the derivative of the minimized
    # residual with respect to the motion basis is its partial derivative at
    # the optimum; differentiating through the normal-equation inverse is
    # unnecessary.  Detaching the analytic optimum also avoids an unstable
    # inverse-backward when two motion supports temporarily become collinear.
    coefficients = coefficients.detach().float()
    fitted = torch.matmul(coefficients, u.float())
    residual = (y_h - fitted).square().sum(dim=(-2, -1))
    total = y_h.square().sum(dim=(-2, -1)).clamp_min(1e-6)
    return residual / total


def _phase_quotient_crossfit_prediction_error(
    projected_components: torch.Tensor,
    phase_increment: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Predict held-out phase times after calibrating static link nuisance.

    The CSI-ratio phase of one link is observed through an unknown static
    local Moebius tangent.  Its per-subcarrier sign/scale may therefore be
    calibrated, but using the same samples for calibration and validation is
    reconstruction rather than prediction.  Two complementary temporal
    folds are used here: even increments calibrate the nuisance and must
    predict odd increments, then odd calibrate and predict even.  No label,
    target-domain choice or learned decoder enters this variable-projection
    test.

    Returns one normalized predictive error per (batch, hypothesis, link).
    """

    u = projected_components.float().permute(0, 1, 2, 4, 3)
    u = u - u.mean(dim=-1, keepdim=True)
    y = phase_increment.float()
    y_h = y.unsqueeze(1).expand(-1, u.shape[1], -1, -1, -1)
    steps = u.shape[-1]
    if steps < 4:
        raise ValueError("Cross-fitted phase prediction requires >=4 steps.")

    errors = []
    all_indices = torch.arange(steps, device=u.device)
    for calibration_parity in (0, 1):
        calibration = all_indices[(all_indices % 2) == calibration_parity]
        prediction = all_indices[(all_indices % 2) != calibration_parity]
        u_cal = u.index_select(-1, calibration)
        y_cal = y_h.index_select(-1, calibration)
        u_pred = u.index_select(-1, prediction)
        y_pred = y_h.index_select(-1, prediction)

        u64 = u_cal.double()
        y64 = y_cal.double()
        gram = torch.matmul(u64, u64.transpose(-1, -2))
        rank = gram.shape[-1]
        trace = gram.diagonal(dim1=-2, dim2=-1).sum(
            dim=-1, keepdim=True
        )
        ridge_scale = (
            float(ridge) * trace / float(max(rank, 1))
        ).clamp_min(1e-6)
        identity = torch.eye(rank, device=u.device, dtype=torch.float64)
        regularized = gram + ridge_scale.unsqueeze(-1) * identity
        cross = torch.matmul(y64, u64.transpose(-1, -2))
        coefficients = torch.linalg.solve(
            regularized,
            cross.transpose(-1, -2),
        ).transpose(-1, -2)
        coefficients = coefficients.detach().float()
        fitted = torch.matmul(coefficients, u_pred)
        residual = (y_pred - fitted).square().sum(dim=(-2, -1))
        # The score is normalized by held-out phase energy only.  A model
        # cannot improve it by inflating the latent projection amplitude,
        # since static amplitude is entirely absorbed by the calibrated
        # quotient coefficient.
        total = y_pred.square().sum(dim=(-2, -1)).clamp_min(1e-6)
        errors.append(residual / total)
    return torch.stack(errors, dim=0).mean(dim=0)


def _phase_carrier_projective_error(
    projected_carrier: torch.Tensor,
    phase_increment: torch.Tensor,
) -> torch.Tensor:
    """Bounded projective distance for one physical carrier trajectory.

    For a single barycentric carrier the local CSI-ratio/Moebius nuisance is
    only a static sign and scale per subcarrier.  Profiling a regression is
    therefore unnecessary: squared temporal correlation is the exact
    quotient statistic.  It is bounded, has no matrix solve and cannot
    become singular when the predicted motion is weak.

    ``projected_carrier`` is ``(B,H,N,T)`` and phase is ``(B,N,S,T)``.
    The median over subcarriers rejects isolated corrupt CSI ratios without
    learning a reliability gate.
    """

    prediction = projected_carrier.float()
    observation = phase_increment.float().unsqueeze(1)
    prediction = prediction - prediction.mean(dim=-1, keepdim=True)
    observation = observation - observation.mean(dim=-1, keepdim=True)
    prediction = prediction.unsqueeze(-2)
    numerator = (prediction * observation).sum(dim=-1).square()
    # The additive floor makes the quotient continuous at zero motion.  Both
    # terms are non-negative and the resulting score remains in [0,1].
    epsilon = 1e-6 * float(max(prediction.shape[-1], 1))
    denominator = (
        prediction.square().sum(dim=-1)
        * observation.square().sum(dim=-1)
        + epsilon
    )
    correlation_squared = (numerator / denominator).clamp(0.0, 1.0)
    return (1.0 - correlation_squared).median(dim=-1).values


def _sign_scale_quotient_error(
    prediction: torch.Tensor,
    observation: torch.Tensor,
) -> torch.Tensor:
    """Squared-correlation distance after removing offset, sign and scale."""

    prediction = prediction.float()
    observation = observation.float()
    prediction = prediction - prediction.mean(dim=-1, keepdim=True)
    observation = observation - observation.mean(dim=-1, keepdim=True)
    numerator = torch.sum(prediction * observation, dim=-1).square()
    denominator = (
        torch.sum(prediction.square(), dim=-1)
        * torch.sum(observation.square(), dim=-1)
    ).clamp_min(1e-8)
    return 1.0 - (numerator / denominator).clamp(0.0, 1.0)


def _nonnegative_scale_quotient_error(
    prediction: torch.Tensor,
    observation: torch.Tensor,
) -> torch.Tensor:
    """Cosine distance for non-negative magnitude trajectories."""

    prediction = prediction.float().clamp_min(0.0)
    observation = observation.float().clamp_min(0.0)
    numerator = torch.sum(prediction * observation, dim=-1)
    denominator = (
        torch.linalg.vector_norm(prediction, dim=-1)
        * torch.linalg.vector_norm(observation, dim=-1)
    ).clamp_min(1e-8)
    return 1.0 - (numerator / denominator).clamp(0.0, 1.0)


def _phase_role_observations(
    phase_increment: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Separate coherent phase motion from simultaneous residual motion.

    A rank-one temporal component is the least-assumptive observation of one
    dominant moving part shared across subcarriers.  Energy outside that
    component is not forced into a second signed trajectory--Möbius phase can
    reverse its sign--but it is valid evidence that one carrier alone is
    insufficient.  The rank-two energy fraction supplies a detached
    reliability for this secondary observation.
    """

    phase = phase_increment.float()
    u, singular, vh = torch.linalg.svd(phase, full_matrices=False)
    main = singular[..., :1] * vh[..., 0, :]
    rank_one = (
        u[..., :, :1]
        * singular[..., None, :1]
        * vh[..., :1, :]
    )
    residual = phase - rank_one
    split_magnitude = residual.square().mean(dim=-2).clamp_min(1e-8).sqrt()
    total_energy = singular.square().sum(dim=-1).clamp_min(1e-8)
    if singular.shape[-1] > 1:
        split_confidence = (
            singular[..., 1].square() / total_energy
        ).detach().clamp(0.0, 1.0)
    else:
        split_confidence = total_energy.new_zeros(total_energy.shape)
    return main, split_magnitude, split_confidence


def _phase_role_preserving_error(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
    phase_increment: torch.Tensor,
    activity: torch.Tensor | None,
) -> torch.Tensor:
    """Match carrier and two-part split without a free S-by-2 decoder.

    The two-support finite measure has a unique barycentric carrier ``c`` and
    a label-free relative split magnitude ``|d|``.  Known bistatic geometry
    maps them to ``q^T c`` and ``|q^T d|``.  This preserves the distinction
    seen in the data: Z/O-like motion may share one dominant direction,
    whereas Clap can require simultaneous opposite components.
    """

    carrier = torch.sum(weights.unsqueeze(-1) * velocities, dim=-2)
    split = velocities[..., 0, :] - velocities[..., 1, :]
    carrier_projection = torch.einsum(
        "bhnc,bhtc->bhnt", q_vectors.float(), carrier.float()
    )
    split_projection = torch.einsum(
        "bhnc,bhtc->bhnt", q_vectors.float(), split.float()
    ).abs()
    balance = torch.sqrt(
        (weights[..., 0] * weights[..., 1]).clamp_min(1e-8)
    )
    split_projection = split_projection * balance.unsqueeze(2)
    if activity is not None:
        if activity.ndim == 2:
            activity = activity[:, None]
        carrier_projection = (
            carrier_projection * activity.float().unsqueeze(2)
        )
        split_projection = (
            split_projection * activity.float().unsqueeze(2)
        )

    main, split_magnitude, split_confidence = _phase_role_observations(
        phase_increment
    )
    main_error = _sign_scale_quotient_error(
        carrier_projection,
        main.unsqueeze(1),
    )
    split_error = _nonnegative_scale_quotient_error(
        split_projection,
        split_magnitude.unsqueeze(1),
    )
    confidence = split_confidence.unsqueeze(1)
    return (main_error + confidence * split_error) / (1.0 + confidence)


def _phase_m6_odd_moment_error(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
    phase_increment: torch.Tensor,
    activity: torch.Tensor | None,
    *,
    ridge: float,
) -> torch.Tensor:
    """Map the M6 finite measure to phase through its odd moments.

    For the projected M6 measure ``X=q^T V``, the imaginary part of its
    characteristic function has the local expansion

      Im E[exp(i omega X)] = omega E[X] - omega^3 E[X^3] / 6 + O(omega^5).

    The first and third raw moments therefore form the minimal signed phase
    basis that is already present in M6's degree-three moment chart.  Unlike
    fitting the two velocity supports independently, this map is invariant to
    exchanging their labels and remains well-defined when they coincide.

    A static per-subcarrier two-coefficient nuisance profiles out the unknown
    local CSI-ratio/Mobius response.  It may rescale these two physically
    fixed odd-moment roles but cannot reorder time or rotate arbitrary latent
    support identities.
    """

    projected = torch.einsum(
        "bhnc,bhtkc->bhntk",
        q_vectors.float(),
        velocities.float(),
    )
    mass = weights.float().unsqueeze(2)
    first = torch.sum(mass * projected, dim=-1)
    third = torch.sum(mass * projected.pow(3), dim=-1)
    if activity is not None:
        activity = activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        activity = activity.unsqueeze(2)
        first = first * activity
        third = third * activity

    # Per-trajectory normalization removes the arbitrary units separating
    # first- and third-order Taylor coordinates before the ridge solve.  A
    # zero/constant coordinate remains zero through centering and cannot
    # manufacture phase evidence.
    basis = torch.stack((first, third), dim=-1)
    centered = basis - basis.mean(dim=-2, keepdim=True)
    scale = torch.linalg.vector_norm(centered, dim=-2, keepdim=True).clamp_min(
        1e-6
    )
    basis = centered / scale
    return _phase_quotient_regression_error(
        basis,
        phase_increment,
        ridge=ridge,
    )


def _phase_m6_tangent_subspace_error(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
    phase_increment: torch.Tensor,
    activity: torch.Tensor | None,
    *,
    ridge: float,
) -> torch.Tensor:
    """Score phase in the local Mobius tangent space of the M6 measure.

    Around a fixed multipath operating point, the temporal derivative of a
    CSI-ratio phase is first order in every moving path's bistatic radial
    velocity.  For M6 this gives the label-free temporal subspace

      span_t { a_t rho_t q^T v_1(t),
               a_t (1-rho_t) q^T v_2(t) }.

    Static complex channel/path gains become one *time-constant* coefficient
    per subcarrier and support and are profiled out analytically.  The loss is
    therefore invariant to exchanging M6's two support labels, remains finite
    when they coincide, and cannot reorder time or learn an observation
    decoder.  It is deliberately a local tangent model: unlike the odd-moment
    experiment, it does not claim that normalized CSI-ratio phase directly
    observes a velocity characteristic function.
    """

    projected = torch.einsum(
        "bhnc,bhtkc->bhntk",
        q_vectors.float(),
        velocities.float(),
    )
    components = weights.float().unsqueeze(2) * projected
    if activity is not None:
        activity = activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        components = components * activity.unsqueeze(2).unsqueeze(-1)

    # Regression already quotients global scale.  A common (not per-support)
    # normalization only conditions the 2x2 solve while preserving relative
    # support mass and activity.  The all-zero motion remains exactly zero.
    centered = components - components.mean(dim=-2, keepdim=True)
    common_norm = torch.linalg.vector_norm(
        centered,
        dim=(-2, -1),
        keepdim=True,
    ).clamp_min(1e-6)
    components = centered / common_norm
    return _phase_quotient_regression_error(
        components,
        phase_increment,
        ridge=ridge,
    )


def _phase_local_mobius_tangent_error(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
    phase_increment: torch.Tensor,
    activity: torch.Tensor | None,
    *,
    ridge: float,
    nuisance_basis_count: int = 3,
) -> torch.Tensor:
    """Local, low-rank CSI-ratio phase likelihood for LOO validation.

    For one dynamic path, CSI ratio is a Mobius transform of
    ``z(t)=exp(-j k d(t))``.  Its phase derivative is therefore proportional
    to bistatic path-length velocity, but the proportionality (the Mobius
    Jacobian) changes with the operating point ``z(t)``.  Treating it as one
    constant over a complete gesture was the main misspecification of the
    earlier phase loss.

    We let that nuisance Jacobian live in a *fixed* low-frequency hat basis:

        g_s,k(t) = sum_l c_s,k,l B_l(t),

    and profile the coefficients out analytically.  Three smooth basis
    functions allow slow multipath operating-point drift without becoming a
    learned decoder: time cannot be reordered and high-frequency phase noise
    cannot be fitted.  With robust rank-two phase observations this is a
    small 2K-by-T physical regression, not a 30-subcarrier black box.
    """

    projected = torch.einsum(
        "bhnc,bhtkc->bhntk",
        q_vectors.float(),
        velocities.float(),
    )
    components = weights.float().unsqueeze(2) * projected
    if activity is not None:
        activity = activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        components = components * activity.unsqueeze(2).unsqueeze(-1)

    steps = components.shape[-2]
    basis_count = max(1, min(int(nuisance_basis_count), steps))
    time = torch.linspace(
        0.0,
        1.0,
        steps,
        device=components.device,
        dtype=components.dtype,
    )
    if basis_count == 1:
        nuisance_basis = torch.ones_like(time).unsqueeze(-1)
    else:
        knots = torch.linspace(
            0.0,
            1.0,
            basis_count,
            device=components.device,
            dtype=components.dtype,
        )
        spacing = 1.0 / float(basis_count - 1)
        nuisance_basis = (
            1.0 - (time[:, None] - knots[None, :]).abs() / spacing
        ).clamp_min(0.0)
        nuisance_basis = nuisance_basis / nuisance_basis.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)

    local_components = (
        components.unsqueeze(-1) * nuisance_basis[None, None, None, :, None, :]
    ).flatten(start_dim=-2)
    centered = local_components - local_components.mean(dim=-2, keepdim=True)
    common_norm = torch.linalg.vector_norm(
        centered,
        dim=(-2, -1),
        keepdim=True,
    ).clamp_min(1e-6)
    local_components = centered / common_norm
    return _phase_quotient_regression_error(
        local_components,
        phase_increment,
        ridge=ridge,
    )


def _phase_m6_transport_subspace_error(
    q_vectors: torch.Tensor,
    weights: torch.Tensor,
    velocities: torch.Tensor,
    phase_increment: torch.Tensor,
    activity: torch.Tensor | None,
    *,
    ridge: float,
) -> torch.Tensor:
    """Validate a transported finite measure against relative CSI phase.

    M6 defines an unordered velocity measure at every frame.  Phase, however,
    is accumulated by persistent moving paths.  We therefore choose no named
    support: adjacent measures are first coupled by the parameter-free,
    minimum-action parallel transport used by the dynamic semantic readout.
    The transported support velocities are then projected through the known
    bistatic geometry and integrated into phase paths.  A time-constant
    linear Mobius tangent is profiled out analytically.

    This makes support permutation a gauge, keeps sudden evidence-supported
    turns legal, and prevents an arbitrary per-frame support swap from being
    interpreted as physical phase motion.
    """

    transported_weights, transported_velocities = (
        action_parallel_transport_motion_atoms(weights, velocities)
    )
    projected = torch.einsum(
        "bhnc,bhtkc->bhntk",
        q_vectors.float(),
        transported_velocities.float(),
    )
    components = transported_weights.float().unsqueeze(2) * projected
    if activity is not None:
        activity = activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        components = components * activity.unsqueeze(2).unsqueeze(-1)

    # Phase is path length, not an instantaneous velocity label.  Integrate
    # both sides before quotient regression.  The unknown resize duration and
    # wavelength-to-normalized-phase scale are static nuisances and are
    # removed by the closed-form coefficient fit; temporal order is not.
    phase_path_basis = torch.cumsum(components, dim=-2)
    observed_phase_path = torch.cumsum(phase_increment.float(), dim=-1)
    return _phase_quotient_regression_error(
        phase_path_basis,
        observed_phase_path,
        ridge=ridge,
    )


def loo_phase_quotient_loss(
    model,
    folds: list[POMOutput],
    ap: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
    dfs: torch.Tensor | None = None,
) -> torch.Tensor:
    """LOO relative-phase validation with source-only operator selection.

    N-1 links infer a shared latent motion measure.  Candidate user-state h is
    selected using phase fit on those observed links only; the held-out phase
    can score the prediction but cannot select h.  This prevents the target
    observation from leaking into the hidden-operator posterior.
    """

    if not folds:
        return ap.new_zeros((), dtype=torch.float32)
    steps = int(config.get("pom_motion_steps", 28))
    phase_increment = csi_ratio_phase_increment(
        ap,
        steps=steps,
        subcarrier_mode=str(
            config.get("pom_loo_phase_subcarrier_mode", "raw")
        ),
    )
    if not torch.isfinite(phase_increment).all():
        raise RuntimeError("Non-finite robust phase observation before LOO loss.")
    cross_modal_certificate = None
    if bool(config.get("pom_loo_phase_cross_modal_certificate", False)):
        if dfs is None:
            raise ValueError(
                "Cross-modal LOO phase certification requires DFS input."
            )
        cross_modal_certificate = phase_dfs_first_moment_certificate(
            model,
            ap,
            dfs,
            steps=steps,
        )
        if not torch.isfinite(cross_modal_certificate).all():
            raise RuntimeError("Non-finite phase-DFS first-moment certificate.")
        model._last_loo_phase_cross_modal_certificate = (
            cross_modal_certificate.mean().detach()
        )
    geometry_mode = str(
        config.get("pom_loo_phase_geometry_mode", "correct")
    )
    if geometry_mode == "correct":
        physical_pair_ids = pair_ids
    elif geometry_mode == "cyclic_shuffle":
        physical_pair_ids = pair_ids.roll(1, dims=1)
    elif geometry_mode == "receiver_mirror":
        # Strong coordinate counterfactual for the six Widar receivers:
        # 1<->6, 2<->5 and 3<->4.  Unlike cyclic link reassignment, this
        # changes the actual coordinate set of a layout.
        if int(pair_ids.max().item()) > 6:
            raise ValueError(
                "receiver_mirror is defined only for Widar Rx ids 1..6."
            )
        mirror = torch.tensor(
            [0, 6, 5, 4, 3, 2, 1],
            device=pair_ids.device,
            dtype=pair_ids.dtype,
        )
        physical_pair_ids = mirror[pair_ids]
    elif geometry_mode == "receiver_shift2":
        if int(pair_ids.max().item()) > 6:
            raise ValueError(
                "receiver_shift2 is defined only for Widar Rx ids 1..6."
            )
        physical_pair_ids = ((pair_ids - 1 + 2) % 6) + 1
    else:
        raise ValueError(
            "pom_loo_phase_geometry_mode must be 'correct', "
            "'cyclic_shuffle', 'receiver_mirror' or 'receiver_shift2', "
            f"got {geometry_mode!r}."
        )
    rx_coords = model.rx_coord_table[physical_pair_ids]
    ridge = float(config.get("pom_loo_phase_ridge", 0.02))
    phase_mode = str(
        config.get("pom_loo_phase_mode", "free_subcarrier_mixing")
    )
    if phase_mode not in {
        "free_subcarrier_mixing",
        "role_preserving",
        "m6_odd_moment",
        "m6_tangent_subspace",
        "m6_transport_subspace",
        "local_mobius_tangent",
        "m6_carrier_crossfit",
        "m6_carrier_projective",
    }:
        raise ValueError(
            "pom_loo_phase_mode must be 'free_subcarrier_mixing', "
            "'role_preserving', 'm6_odd_moment' or "
            "'m6_tangent_subspace', 'm6_transport_subspace' or "
            "'local_mobius_tangent', 'm6_carrier_crossfit' or "
            "'m6_carrier_projective', "
            f"got {phase_mode!r}."
        )
    temperature = max(
        float(config.get("pom_loo_phase_operator_temperature", 0.10)),
        1e-4,
    )
    objective = str(
        config.get("pom_loo_phase_objective", "posterior_expected_error")
    )
    if objective not in {
        "posterior_expected_error",
        "marginal_predictive_nll",
        "robust_marginal_predictive_nll",
        "uniform_marginal_predictive_nll",
    }:
        raise ValueError(
            "pom_loo_phase_objective must be "
            "'posterior_expected_error', 'marginal_predictive_nll', "
            "'robust_marginal_predictive_nll' or "
            "'uniform_marginal_predictive_nll', "
            f"got {objective!r}."
        )
    predictive_temperature = max(
        float(
            config.get(
                "pom_loo_phase_predictive_temperature",
                temperature,
            )
        ),
        1e-4,
    )
    fold_losses = []
    num_links = pair_ids.shape[1]
    held_target_mode = str(
        config.get("pom_loo_phase_held_target_mode", "synchronized")
    )
    if held_target_mode not in {
        "synchronized",
        "time_roll",
        "time_reverse",
        "batch_roll",
    }:
        raise ValueError(
            "pom_loo_phase_held_target_mode must be 'synchronized', "
            "'time_roll', 'time_reverse' or 'batch_roll'."
        )
    for held_out, output in enumerate(folds):
        # Diagnostic counterfactuals alter only the held-out observation.
        # Source-link phase, source posterior, inferred atoms and geometry are
        # identical.  They therefore test actual synchronized prediction,
        # not generic phase smoothness or a changed inverse problem.
        scored_phase_increment = phase_increment
        if held_target_mode != "synchronized":
            scored_phase_increment = phase_increment.clone()
            held_phase = phase_increment[:, held_out]
            if held_target_mode == "time_roll":
                shift = max(int(held_phase.shape[-1] // 3), 1)
                held_phase = held_phase.roll(shift, dims=-1)
            elif held_target_mode == "time_reverse":
                held_phase = held_phase.flip(-1)
            else:
                shift = max(int(held_phase.shape[0] // 2), 1)
                held_phase = held_phase.roll(shift, dims=0)
            scored_phase_increment[:, held_out] = held_phase
        q_vectors = model._projection_vectors(
            output.positions,
            output.orientations,
            rx_coords,
        )
        weights = (
            output.projection_motion_weights
            if output.projection_motion_weights is not None
            else output.motion_weights
        )
        velocities = (
            output.projection_motion_velocities
            if output.projection_motion_velocities is not None
            else output.motion_velocities
        )
        held_out_observability = None
        if bool(config.get("pom_loo_phase_observable_subspace", False)):
            # Only the row space of Q_{-j} is identifiable from the links
            # that generated this LOO inverse.  Penalizing its orthogonal
            # complement would turn an arbitrary null-space completion into
            # a supposed physical target.  Project the latent velocity onto
            # the source-observable subspace and certify how much of the
            # held-out projection direction lies in that subspace.
            source_indices = [
                index for index in range(num_links) if index != held_out
            ]
            # Observability is a certificate of the current inverse problem,
            # not a trainable gate.  Stop its gradient so the hidden operator
            # cannot improve the score by changing the rank/conditioning of
            # its own geometry, and so no unstable inverse derivative enters
            # AMP training.
            source_q = torch.nan_to_num(
                q_vectors[:, :, source_indices, :].detach().float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            gram = torch.einsum("bhnc,bhnd->bhcd", source_q, source_q)
            observable_ridge = max(
                float(config.get("pom_loo_phase_observable_ridge", 1e-3)),
                1e-8,
            )
            # Use the detached Tikhonov row-space projector
            #
            #   P = G (G + lambda I)^-1,  G = Q^T Q.
            #
            # It has the same eigenvalues sigma^2/(sigma^2+lambda) as the
            # previous eigendecomposition, but a regularized 2x2 solve in
            # float64 remains stable when the two source views are parallel
            # or exactly repeated.  This is a numerical implementation change
            # only; the observable-subspace theory is unchanged.
            with torch.autocast(device_type=gram.device.type, enabled=False):
                gram64 = gram.double()
                identity = torch.eye(
                    gram64.shape[-1],
                    device=gram64.device,
                    dtype=gram64.dtype,
                )
                regularized = gram64 + observable_ridge * identity
                observable_projector = torch.linalg.solve(
                    regularized,
                    gram64,
                )
                observable_projector = 0.5 * (
                    observable_projector
                    + observable_projector.transpose(-1, -2)
                )
                observable_projector = observable_projector.float()
            # The forward value remains the complete semantic solution v,
            # including its source-null component.  Only the gradient from
            # this physical loss is routed through row(Q_-j).  Therefore
            # physics cannot invent a unique completion of an underdetermined
            # inverse, while LOO semantics may retain label-relevant null-space
            # information.
            velocity_delta = velocities.float() - velocities.float().detach()
            observable_velocity_delta = torch.einsum(
                "bhcd,bhtkd->bhtkc",
                observable_projector,
                velocity_delta,
            )
            velocities = velocities.float().detach() + observable_velocity_delta
            held_q = q_vectors[:, :, held_out, :].detach().float()
            observable_held_q = torch.einsum(
                "bhcd,bhd->bhc", observable_projector, held_q
            )
            held_out_observability = (
                (held_q * observable_held_q).sum(dim=-1)
                / held_q.square().sum(dim=-1).clamp_min(1e-8)
            ).clamp(0.0, 1.0)
        if phase_mode in {
            "m6_carrier_crossfit",
            "m6_carrier_projective",
        }:
            # The local CSI-ratio/Moebius tangent may rescale or reverse one
            # link's phase response, but it may not assign an independent
            # coefficient to every latent support.  First form the physical
            # barycentric projected path-rate q^T E[V], then profile exactly
            # one static coefficient per observed subcarrier.  Thus nuisance
            # can change units/sign but cannot absorb receiver geometry by
            # remixing the two M6 supports.
            carrier = torch.sum(
                weights.float().unsqueeze(-1) * velocities.float(), dim=-2
            )
            projected_carrier = torch.einsum(
                "bhnc,bhtc->bhnt", q_vectors.float(), carrier
            )
            if output.motion_activity is not None:
                activity = output.motion_activity.float()
                if activity.ndim == 2:
                    activity = activity[:, None]
                projected_carrier = (
                    projected_carrier * activity.unsqueeze(2)
                )
            if phase_mode == "m6_carrier_projective":
                per_link = _phase_carrier_projective_error(
                    projected_carrier,
                    scored_phase_increment,
                )
            else:
                per_link = _phase_quotient_crossfit_prediction_error(
                    projected_carrier.unsqueeze(-1),
                    scored_phase_increment,
                    ridge=ridge,
                )
        elif phase_mode == "role_preserving":
            per_link = _phase_role_preserving_error(
                q_vectors,
                weights,
                velocities,
                scored_phase_increment,
                output.motion_activity,
            )
        elif phase_mode == "m6_odd_moment":
            per_link = _phase_m6_odd_moment_error(
                q_vectors,
                weights,
                velocities,
                scored_phase_increment,
                output.motion_activity,
                ridge=ridge,
            )
        elif phase_mode == "m6_tangent_subspace":
            per_link = _phase_m6_tangent_subspace_error(
                q_vectors,
                weights,
                velocities,
                scored_phase_increment,
                output.motion_activity,
                ridge=ridge,
            )
        elif phase_mode == "m6_transport_subspace":
            per_link = _phase_m6_transport_subspace_error(
                q_vectors,
                weights,
                velocities,
                scored_phase_increment,
                output.motion_activity,
                ridge=ridge,
            )
        elif phase_mode == "local_mobius_tangent":
            per_link = _phase_local_mobius_tangent_error(
                q_vectors,
                weights,
                velocities,
                phase_increment,
                output.motion_activity,
                ridge=ridge,
                nuisance_basis_count=int(
                    config.get("pom_loo_phase_nuisance_basis_count", 3)
                ),
            )
        else:
            projected = torch.einsum(
                "bhnc,bhtkc->bhntk",
                q_vectors.float(),
                velocities.float(),
            )
            projected = projected * weights.float().unsqueeze(2)
            if output.motion_activity is not None:
                activity = output.motion_activity.float()
                if activity.ndim == 3:
                    projected = (
                        projected
                        * activity.unsqueeze(2).unsqueeze(-1)
                    )
                elif activity.ndim == 2:
                    projected = (
                        projected
                        * activity[:, None, None, :, None]
                    )
            if bool(config.get("pom_loo_phase_crossfit_nuisance", False)):
                per_link = _phase_quotient_crossfit_prediction_error(
                    projected,
                    scored_phase_increment,
                    ridge=ridge,
                )
            else:
                per_link = _phase_quotient_regression_error(
                    projected,
                    scored_phase_increment,
                    ridge=ridge,
                )
        if not torch.isfinite(per_link).all():
            raise RuntimeError(
                "Non-finite LOO phase error: "
                f"q={bool(torch.isfinite(q_vectors).all())}, "
                f"weights={bool(torch.isfinite(weights).all())}, "
                f"velocities={bool(torch.isfinite(velocities).all())}, "
                "activity="
                f"{output.motion_activity is None or bool(torch.isfinite(output.motion_activity).all())}, "
                f"phase={bool(torch.isfinite(phase_increment).all())}."
            )
        source_mask = torch.ones(
            num_links,
            device=per_link.device,
            dtype=per_link.dtype,
        )
        source_mask[held_out] = 0.0
        if cross_modal_certificate is None:
            source_error = (
                per_link * source_mask[None, None]
            ).sum(dim=-1) / source_mask.sum().clamp_min(1.0)
        else:
            certified_source = (
                cross_modal_certificate * source_mask.unsqueeze(0)
            )
            source_evidence = certified_source.sum(dim=-1)
            source_error = (
                per_link * certified_source.unsqueeze(1)
            ).sum(dim=-1) / source_evidence.unsqueeze(1).clamp_min(1e-6)
            # With no certified source evidence the phase posterior must stay
            # uniform; it must not manufacture a hidden-operator preference.
            source_error = torch.where(
                (source_evidence > 1e-6).unsqueeze(1),
                source_error,
                torch.zeros_like(source_error),
            )
        # Crucially, the held-out phase does not participate in pi(h|source).
        source_log_posterior = F.log_softmax(
            -source_error / temperature,
            dim=1,
        )
        held_out_error = per_link[..., held_out]
        if cross_modal_certificate is not None:
            held_out_error = held_out_error * (
                cross_modal_certificate[:, held_out].unsqueeze(1)
            )
        if held_out_observability is not None:
            # This analytic coefficient is detached so the inverse cannot
            # reduce its loss by deliberately making the learned operator
            # rank deficient.  Kappa=0 means the held-out view probes only a
            # source-null direction and hence supplies no valid physical
            # penalty; kappa=1 means it is fully source-observable.
            held_out_error = (
                held_out_error * held_out_observability.detach()
            )
        if not (
            torch.isfinite(source_error).all()
            and torch.isfinite(source_log_posterior).all()
            and torch.isfinite(held_out_error).all()
        ):
            raise RuntimeError(
                "Non-finite phase marginalization: "
                f"source={bool(torch.isfinite(source_error).all())}, "
                f"posterior={bool(torch.isfinite(source_log_posterior).all())}, "
                f"held={bool(torch.isfinite(held_out_error).all())}, "
                "observability="
                f"{held_out_observability is None or bool(torch.isfinite(held_out_observability).all())}."
            )
        if objective == "uniform_marginal_predictive_nll":
            # The N-1 encoder has already produced a finite approximation of
            # the source-conditioned operator fiber.  Do not point-select it
            # a second time with source phase.  The held-out observation
            # scores the complete set through a proper mixture likelihood.
            # This preserves unresolved user position/orientation instead of
            # forcing all hypotheses toward one source-domain section.
            uniform_log_prior = -math.log(max(held_out_error.shape[1], 1))
            predictive_log_likelihood = torch.logsumexp(
                uniform_log_prior
                - held_out_error / predictive_temperature,
                dim=1,
            )
            fold_losses.append(
                -predictive_temperature * predictive_log_likelihood
            )
        elif objective in {
            "marginal_predictive_nll",
            "robust_marginal_predictive_nll",
        }:
            # Proper mixture prediction over the complete source-compatible
            # operator fiber.  Unlike E_q[E_j], this does not require every
            # plausible hidden user state to predict the held-out link.  It
            # only requires the *marginalized solution set* to assign the
            # observation high probability, so unresolved projection-null
            # directions are retained instead of being collapsed to a
            # source-domain point estimate.
            predictive_log_likelihood = torch.logsumexp(
                source_log_posterior
                - held_out_error / predictive_temperature,
                dim=1,
            )
            predictive_nll = (
                -predictive_temperature * predictive_log_likelihood
            )
            if objective == "robust_marginal_predictive_nll":
                # The analytical phase quotient is deliberately only an
                # approximate WiFi observation model: residual multipath,
                # interpolation and CSI-ratio corruption are not generated
                # by the finite motion measure.  A generalized-Bayes
                # (heavy-tailed) score therefore acts on the *sample-level
                # posterior predictive residual*, after operator
                # marginalization.  It leaves the ranking and integration of
                # hidden operators untouched while bounding the influence of
                # observations that the approximate forward model cannot
                # explain.  This is model-error robustness, not a learned
                # reliability gate or a target-domain selector.
                robust_scale = max(
                    float(config.get("pom_loo_phase_robust_scale", 0.25)),
                    1e-6,
                )
                predictive_nll = robust_scale * torch.log1p(
                    predictive_nll.clamp_min(0.0) / robust_scale
                )
            fold_losses.append(predictive_nll)
        else:
            source_operator_weights = source_log_posterior.exp()
            fold_losses.append(
                (source_operator_weights * held_out_error).sum(dim=1)
            )
    loss = torch.stack(fold_losses, dim=1).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite final LOO phase marginal loss.")
    return loss


def _carrier_phase_candidate_error(
    model,
    output: POMOutput,
    phase_increment: torch.Tensor,
    rx_coords: torch.Tensor,
    *,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return candidate phase errors and their physical carrier projections.

    M6's barycentric velocity ``c_t`` is the first signed moment of its
    two-support motion measure.  For a hidden user-state candidate ``h`` and
    known receiver geometry ``n``, the bistatic first moment is exactly

        x_hnt = q_hn^T c_ht.

    The CSI-ratio phase is only a local Mobius observation of this quantity,
    so a *time-constant* coefficient is profiled independently for every
    subcarrier.  It may absorb static multipath scale/sign, but it cannot
    reorder time or decode a gesture label.  No split/covariance coordinate
    is constrained by this first-order observation.
    """

    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    carrier = torch.sum(weights.unsqueeze(-1) * velocities, dim=-2)
    if output.motion_activity is not None:
        activity = output.motion_activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        carrier = carrier * activity.unsqueeze(-1)
    q_vectors = model._projection_vectors(
        output.positions,
        output.orientations,
        rx_coords,
    ).float()
    projected = torch.einsum("bhnc,bhtc->bhnt", q_vectors, carrier)
    per_link = _phase_quotient_regression_error(
        projected.unsqueeze(-1),
        phase_increment,
        ridge=ridge,
    )
    return per_link, projected


def random_loo_geometry_posterior_loss(
    model,
    full: POMOutput,
    folds: list[POMOutput],
    ap: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """LOO geometry posterior prediction plus Bayesian update consistency.

    This is one physical objective, not a full-link reconstruction term plus
    an unrelated LOO regularizer.  A randomly selected N-1 fold defines a
    posterior over the hidden user-state/motion hypotheses using only the
    retained phase observations.  That posterior must (i) assign likelihood
    to the held-out link and (ii), after the held-out likelihood is applied,
    agree with the all-link posterior *in observable projection space*.

    Candidate slot identities are never equated across the two inverses.
    Instead, both posteriors are pushed forward to the signed carrier
    trajectories q^T c and their first two posterior moments are compared.
    This is invariant to candidate permutation and leaves projection-null
    motion unresolved.  The all-link push-forward is a stopped teacher.
    """

    zero = full.log_probs.new_zeros(())
    diagnostics = {
        "loo_bayes_predictive": zero.detach(),
        "loo_bayes_update": zero.detach(),
        "loo_bayes_entropy_drop": zero.detach(),
        "loo_bayes_observability": zero.detach(),
        "loo_bayes_held_out": zero.detach(),
        "loo_bayes_epistemic_trace": zero.detach(),
        "loo_bayes_heldout_contraction": zero.detach(),
        "loo_bayes_null_variance": zero.detach(),
    }
    if not folds:
        return zero, diagnostics

    num_links = pair_ids.shape[1]
    if len(folds) != num_links:
        raise ValueError(
            "Random LOO posterior physics expects one fold per held-out link."
        )
    held_out = int(
        torch.randint(0, num_links, (1,), device=pair_ids.device).item()
    )
    fold = folds[held_out]
    steps = int(config.get("pom_motion_steps", 28))
    phase_increment = csi_ratio_phase_increment(
        ap,
        steps=steps,
        subcarrier_mode=str(
            config.get("pom_loo_bayes_phase_subcarrier_mode", "raw")
        ),
    )
    geometry_mode = str(
        config.get("pom_loo_bayes_geometry_mode", "correct")
    )
    if geometry_mode == "correct":
        physical_pair_ids = pair_ids
    elif geometry_mode == "cyclic_shuffle":
        physical_pair_ids = pair_ids.roll(1, dims=1)
    elif geometry_mode == "receiver_mirror":
        if int(pair_ids.max().item()) > 6:
            raise ValueError(
                "receiver_mirror is defined only for Widar Rx ids 1..6."
            )
        mirror = torch.tensor(
            [0, 6, 5, 4, 3, 2, 1],
            device=pair_ids.device,
            dtype=pair_ids.dtype,
        )
        physical_pair_ids = mirror[pair_ids]
    else:
        raise ValueError(
            "pom_loo_bayes_geometry_mode must be 'correct', "
            "'cyclic_shuffle' or 'receiver_mirror'."
        )
    rx_coords = model.rx_coord_table[physical_pair_ids]
    ridge = max(float(config.get("pom_loo_bayes_phase_ridge", 0.02)), 1e-8)
    temperature = max(
        float(config.get("pom_loo_bayes_temperature", 0.10)),
        1e-4,
    )
    robust_scale = max(
        float(config.get("pom_loo_bayes_robust_scale", 0.25)),
        1e-6,
    )

    fold_error, fold_projection = _carrier_phase_candidate_error(
        model,
        fold,
        phase_increment,
        rx_coords,
        ridge=ridge,
    )
    full_error, full_projection = _carrier_phase_candidate_error(
        model,
        full,
        phase_increment,
        rx_coords,
        ridge=ridge,
    )
    source_mask = torch.ones(
        num_links,
        device=fold_error.device,
        dtype=fold_error.dtype,
    )
    source_mask[held_out] = 0.0
    source_error = (
        fold_error * source_mask[None, None]
    ).sum(dim=-1) / source_mask.sum().clamp_min(1.0)
    source_log_posterior = F.log_softmax(
        -source_error / temperature,
        dim=1,
    )
    held_out_error = fold_error[..., held_out]

    # A reduced inverse can predict only the component of the held-out row
    # that lies in row(Q_-j).  Treating the orthogonal component as a point
    # prediction is precisely the hidden-operator hallucination that this
    # framework is meant to avoid.  Kappa is the fraction of held-out
    # projection energy visible from the retained frame.  It is a detached
    # certificate of the inverse problem, never a trainable confidence gate.
    if bool(config.get("pom_loo_bayes_observable_subspace", False)):
        fold_q = model._projection_vectors(
            fold.positions,
            fold.orientations,
            rx_coords,
        ).detach().float()
        retained = [index for index in range(num_links) if index != held_out]
        retained_q = fold_q[:, :, retained]
        gram = torch.einsum(
            "bhnc,bhnd->bhcd", retained_q, retained_q
        )
        observable_ridge = max(
            float(config.get("pom_loo_bayes_observable_ridge", 1e-3)),
            1e-8,
        )
        identity = torch.eye(
            2, device=gram.device, dtype=torch.float64
        )
        with torch.autocast(device_type=gram.device.type, enabled=False):
            gram64 = gram.double()
            projector = torch.linalg.solve(
                gram64 + observable_ridge * identity,
                gram64,
            ).float()
        projector = 0.5 * (projector + projector.transpose(-1, -2))
        held_q = fold_q[:, :, held_out]
        observable_held_q = torch.einsum(
            "bhcd,bhd->bhc", projector, held_q
        )
        held_out_observability = (
            torch.sum(held_q * observable_held_q, dim=-1)
            / held_q.square().sum(dim=-1).clamp_min(1e-8)
        ).clamp(0.0, 1.0)
    else:
        held_out_observability = held_out_error.new_ones(
            held_out_error.shape
        )
    observable_held_out_error = (
        held_out_observability * held_out_error
    )

    # Proper posterior-predictive likelihood.  logsumexp marginalizes the
    # unresolved source-compatible candidates; it does not require every
    # candidate to guess the unobservable completion of an N-1 inverse.
    predictive_nll = -temperature * torch.logsumexp(
        source_log_posterior - observable_held_out_error / temperature,
        dim=1,
    )
    predictive = robust_scale * torch.log1p(
        predictive_nll.clamp_min(0.0) / robust_scale
    )
    predictive_loss = predictive.mean()

    # Bayes update on the same fold candidate set after seeing the held-out
    # link.  The corresponding all-link posterior is independently inferred;
    # candidate indices need not correspond.
    update_log_posterior = F.log_softmax(
        source_log_posterior - observable_held_out_error / temperature,
        dim=1,
    )
    full_joint_error = full_error.mean(dim=-1)
    full_log_posterior = F.log_softmax(
        -full_joint_error / temperature,
        dim=1,
    )

    speed_scale_hz = max(
        2.0 * float(model.max_speed_m_s) / float(model.wavelength_m),
        1e-6,
    )
    fold_chart = (fold_projection / speed_scale_hz).clamp(-1.0, 1.0)
    full_chart = (full_projection / speed_scale_hz).clamp(-1.0, 1.0)

    def posterior_pushforward(
        chart: torch.Tensor,
        log_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        posterior = log_weights.exp()[..., None, None]
        mean = torch.sum(posterior * chart, dim=1)
        second = torch.sum(posterior * chart.square(), dim=1)
        variance = (second - mean.square()).clamp_min(0.0)
        return mean, variance

    update_mean, update_variance = posterior_pushforward(
        fold_chart,
        update_log_posterior,
    )
    with torch.no_grad():
        teacher_mean, teacher_variance = posterior_pushforward(
            full_chart.detach(),
            full_log_posterior.detach(),
        )
    mean_error = F.smooth_l1_loss(
        update_mean,
        teacher_mean,
        beta=0.05,
        reduction="none",
    ).mean(dim=(-2, -1))
    variance_error = F.smooth_l1_loss(
        update_variance,
        teacher_variance,
        beta=0.02,
        reduction="none",
    ).mean(dim=(-2, -1))
    source_weights = source_log_posterior.exp().detach()
    sample_observability = torch.sum(
        source_weights * held_out_observability,
        dim=1,
    )
    variance_weight = float(
        config.get("pom_loo_bayes_variance_weight", 0.25)
    )
    update_loss = torch.mean(
        sample_observability
        * (mean_error + variance_weight * variance_error)
    )
    update_weight = float(config.get("pom_loo_bayes_update_weight", 0.5))
    total = predictive_loss + update_weight * update_loss

    source_entropy = -torch.sum(
        source_log_posterior.exp() * source_log_posterior,
        dim=1,
    )
    update_entropy = -torch.sum(
        update_log_posterior.exp() * update_log_posterior,
        dim=1,
    )
    diagnostics = {
        "loo_bayes_predictive": predictive_loss.detach(),
        "loo_bayes_update": update_loss.detach(),
        "loo_bayes_entropy_drop": (
            source_entropy - update_entropy
        ).mean().detach(),
        "loo_bayes_observability": sample_observability.mean().detach(),
        "loo_bayes_held_out": total.new_tensor(float(held_out)).detach(),
        "loo_bayes_epistemic_trace": total.new_zeros(()).detach(),
        "loo_bayes_heldout_contraction": total.new_zeros(()).detach(),
        "loo_bayes_null_variance": total.new_zeros(()).detach(),
    }
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite random LOO geometry posterior loss.")
    return total, diagnostics


def linear_gaussian_velocity_covariance(
    q_vectors: torch.Tensor,
    reliability: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    prior_variance_m2_s2: float,
    observation_variance_hz2: float,
) -> torch.Tensor:
    """Analytic epistemic covariance of a finite-view velocity inverse.

    The covariance is *not* the within-body motion covariance of M6.  It is
    the posterior uncertainty of the barycentric velocity ``c_t`` under the
    linear bistatic observation model

        y_nt = q_n^T c_t + epsilon_nt.

    A fixed isotropic prior makes the construction coordinate equivariant.
    Label-free DFS reliability enters as a power likelihood.  Consequently a
    rank-one view can contract only its observed direction, while the exact
    orthogonal null space retains the prior variance.  ``q_vectors`` should
    be detached by the caller when this matrix is used as an observability
    certificate, preventing the hidden-operator network from manufacturing
    confidence by rotating its own sensing frame.
    """

    if q_vectors.ndim != 4 or q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2).")
    if reliability.ndim != 3:
        raise ValueError("reliability must have shape (B,N,T).")
    if link_mask.shape != reliability.shape[:2]:
        raise ValueError("link_mask must have shape (B,N).")
    prior_variance = max(float(prior_variance_m2_s2), 1e-8)
    observation_variance = max(float(observation_variance_hz2), 1e-8)
    q = q_vectors.float()
    precision_weight = (
        reliability.detach().float()
        * link_mask.detach().float().unsqueeze(-1)
        / observation_variance
    )
    information = torch.einsum(
        "bnt,bhnc,bhnd->bhtcd",
        precision_weight,
        q,
        q,
    )
    identity = torch.eye(2, device=q.device, dtype=torch.float32)
    information = information + identity / prior_variance
    information = 0.5 * (
        information + information.transpose(-1, -2)
    )
    covariance = torch.linalg.solve(
        information,
        identity.expand_as(information),
    )
    return 0.5 * (covariance + covariance.transpose(-1, -2))


def linear_gaussian_scalar_update(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    q_vector: torch.Tensor,
    observation: torch.Tensor,
    reliability: torch.Tensor,
    *,
    observation_variance_hz2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Gaussian update by one possibly fractional scalar observation.

    ``reliability`` is a power-likelihood exponent in [0,1].  At zero the
    posterior is exactly the prior; at one this reduces to the standard
    Kalman/Bayes rank-one update.  This continuous limit avoids inventing a
    binary motion-state classifier.
    """

    observation_variance = max(float(observation_variance_hz2), 1e-8)
    q = q_vector.float()
    prior_mean = mean.float()
    prior_covariance = covariance.float()
    effective_precision = (
        reliability.detach().float().unsqueeze(1) / observation_variance
    )
    covariance_q = torch.einsum(
        "bhtcd,bhd->bhtc", prior_covariance, q
    )
    projected_variance = torch.einsum(
        "bhd,bhtd->bht", q, covariance_q
    ).clamp_min(0.0)
    gain_scale = effective_precision / (
        1.0 + effective_precision * projected_variance
    )
    predicted = torch.einsum("bhd,bhtd->bht", q, prior_mean)
    innovation = observation.float().unsqueeze(1) - predicted
    posterior_mean = (
        prior_mean
        + gain_scale.unsqueeze(-1)
        * covariance_q
        * innovation.unsqueeze(-1)
    )
    posterior_covariance = prior_covariance - (
        gain_scale.unsqueeze(-1).unsqueeze(-1)
        * covariance_q.unsqueeze(-1)
        * covariance_q.unsqueeze(-2)
    )
    posterior_covariance = 0.5 * (
        posterior_covariance + posterior_covariance.transpose(-1, -2)
    )
    return posterior_mean.to(mean.dtype), posterior_covariance.to(
        covariance.dtype
    )


def _coherent_dfs_carrier_observation(
    model,
    dfs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a signed Doppler first moment and fixed physical reliability.

    The coherent moving reference is only an observation of the barycentric
    projected velocity.  It does not define the within-body covariance and it
    is never supplied to the semantic classifier.  Reliability is normalized
    within each event and stopped, so corrupted/empty intervals remove
    precision rather than teaching a learned gate.
    """

    with torch.no_grad():
        target = model._target_dfs_distribution(dfs.float())
        reference, coherent_mass = model._motion_tube_reference(target)
        frequencies = model.doppler_frequencies.to(
            device=reference.device, dtype=reference.dtype
        )
        observation = torch.sum(
            reference * frequencies.view(1, 1, 1, -1), dim=-1
        )
        event_scale = torch.quantile(
            coherent_mass.amax(dim=1),
            0.90,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)
        reliability = (
            coherent_mass / event_scale.unsqueeze(1)
        ).clamp(0.0, 1.0)
    return observation, reliability


def _gaussian_inverse_candidate_nll(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    q_vectors: torch.Tensor,
    observation: torch.Tensor,
    reliability: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    observation_variance_hz2: float,
) -> torch.Tensor:
    """Power-likelihood NLL for every hidden operator candidate."""

    observation_variance = max(float(observation_variance_hz2), 1e-8)
    q = q_vectors.float()
    predicted = torch.einsum("bhnc,bhtc->bhnt", q, mean.float())
    projected_epistemic = torch.einsum(
        "bhnc,bhtcd,bhnd->bhnt", q, covariance.float(), q
    ).clamp_min(0.0)
    predictive_variance = observation_variance + projected_epistemic
    residual = observation.float().unsqueeze(1) - predicted
    point_nll = 0.5 * (
        torch.log(predictive_variance / observation_variance)
        + residual.square() / predictive_variance
    )
    weight = (
        reliability.detach().float()
        * link_mask.detach().float().unsqueeze(-1)
    )
    normalizer = weight.sum(dim=(-2, -1)).clamp_min(1e-8)
    return torch.sum(point_nll * weight.unsqueeze(1), dim=(-2, -1)) / (
        normalizer.unsqueeze(1)
    )


def _gaussian_mixture_projection_moments(
    mean: torch.Tensor,
    covariance: torch.Tensor,
    q_vectors: torch.Tensor,
    log_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauge- and candidate-permutation-invariant projected moments."""

    q = q_vectors.float()
    projected_mean = torch.einsum(
        "bhnc,bhtc->bhnt", q, mean.float()
    )
    projected_variance = torch.einsum(
        "bhnc,bhtcd,bhnd->bhnt", q, covariance.float(), q
    ).clamp_min(0.0)
    weights = log_weights.exp()[..., None, None]
    mixture_mean = torch.sum(weights * projected_mean, dim=1)
    mixture_second = torch.sum(
        weights * (projected_variance + projected_mean.square()), dim=1
    )
    mixture_variance = (
        mixture_second - mixture_mean.square()
    ).clamp_min(0.0)
    return mixture_mean, mixture_variance


def random_loo_gaussian_inverse_loss(
    model,
    full: POMOutput,
    folds: list[POMOutput],
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Random-LOO posterior prediction with explicit epistemic covariance.

    M6's physical spread S_t and inverse uncertainty U_t are deliberately
    different objects.  S_t remains part of the two-support body-motion
    measure consumed by the classifier.  U_t is constructed analytically
    from the known finite-view frame and a fixed observation-noise model.

    One held-out Doppler first moment is evaluated under

        y_j | Y_-j, h ~ N(q_j^T mu_-j,h,
                          r + q_j^T U_-j,h q_j),

    followed by the exact rank-one Gaussian update.  The updated mixture is
    compared with the stopped all-link mixture only after both are pushed to
    observable link space.  No hidden-candidate indices are matched, and no
    null-space coordinate is assigned a point target.
    """

    zero = full.log_probs.new_zeros(())
    diagnostic_keys = (
        "loo_bayes_predictive",
        "loo_bayes_update",
        "loo_bayes_entropy_drop",
        "loo_bayes_observability",
        "loo_bayes_held_out",
        "loo_bayes_epistemic_trace",
        "loo_bayes_heldout_contraction",
        "loo_bayes_null_variance",
    )
    diagnostics = {key: zero.detach() for key in diagnostic_keys}
    if not folds:
        return zero, diagnostics
    num_links = pair_ids.shape[1]
    if len(folds) != num_links:
        raise ValueError(
            "Random LOO Gaussian inverse expects one fold per held-out link."
        )

    held_out = int(
        torch.randint(0, num_links, (1,), device=pair_ids.device).item()
    )
    fold = folds[held_out]
    geometry_mode = str(
        config.get("pom_loo_gaussian_geometry_mode", "correct")
    )
    if geometry_mode == "correct":
        physical_pair_ids = pair_ids
    elif geometry_mode == "cyclic_shuffle":
        physical_pair_ids = pair_ids.roll(1, dims=1)
    elif geometry_mode == "receiver_mirror":
        if int(pair_ids.max().item()) > 6:
            raise ValueError(
                "receiver_mirror is defined only for Widar Rx ids 1..6."
            )
        mirror = torch.tensor(
            [0, 6, 5, 4, 3, 2, 1],
            device=pair_ids.device,
            dtype=pair_ids.dtype,
        )
        physical_pair_ids = mirror[pair_ids]
    else:
        raise ValueError(
            "pom_loo_gaussian_geometry_mode must be 'correct', "
            "'cyclic_shuffle' or 'receiver_mirror'."
        )
    rx_coords = model.rx_coord_table[physical_pair_ids]
    fold_q = model._projection_vectors(
        fold.positions, fold.orientations, rx_coords
    ).float()
    full_q = model._projection_vectors(
        full.positions, full.orientations, rx_coords
    ).float()

    def carrier(output: POMOutput) -> torch.Tensor:
        value = torch.sum(
            output.motion_weights.float().unsqueeze(-1)
            * output.motion_velocities.float(),
            dim=-2,
        )
        if output.motion_activity is not None:
            activity = output.motion_activity.float()
            if activity.ndim == 2:
                activity = activity[:, None]
            value = value * activity.unsqueeze(-1)
        return value

    fold_mean = carrier(fold)
    full_mean = carrier(full)
    observation, reliability = _coherent_dfs_carrier_observation(model, dfs)
    prior_sigma = max(
        float(config.get("pom_loo_gaussian_prior_sigma_m_s", 1.0)), 1e-4
    )
    observation_sigma = max(
        float(config.get("pom_loo_gaussian_observation_sigma_hz", 8.0)),
        1e-4,
    )
    prior_variance = prior_sigma**2
    observation_variance = observation_sigma**2
    source_mask = torch.ones(
        pair_ids.shape,
        device=pair_ids.device,
        dtype=reliability.dtype,
    )
    source_mask[:, held_out] = 0.0
    all_mask = torch.ones_like(source_mask)

    # U is a stopped physical certificate.  Means and projected residuals
    # remain trainable, but the hidden operator cannot rotate q merely to
    # claim lower epistemic uncertainty.
    fold_covariance = linear_gaussian_velocity_covariance(
        fold_q.detach(),
        reliability,
        source_mask,
        prior_variance_m2_s2=prior_variance,
        observation_variance_hz2=observation_variance,
    )
    full_covariance = linear_gaussian_velocity_covariance(
        full_q.detach(),
        reliability,
        all_mask,
        prior_variance_m2_s2=prior_variance,
        observation_variance_hz2=observation_variance,
    )
    source_nll = _gaussian_inverse_candidate_nll(
        fold_mean,
        fold_covariance,
        fold_q,
        observation,
        reliability,
        source_mask,
        observation_variance_hz2=observation_variance,
    )
    temperature = max(
        float(config.get("pom_loo_gaussian_temperature", 0.10)), 1e-4
    )
    source_log_posterior = F.log_softmax(
        -source_nll / temperature, dim=1
    )

    held_mask = torch.zeros_like(source_mask)
    held_mask[:, held_out] = 1.0
    held_out_nll = _gaussian_inverse_candidate_nll(
        fold_mean,
        fold_covariance,
        fold_q,
        observation,
        reliability,
        held_mask,
        observation_variance_hz2=observation_variance,
    )
    predictive_nll = -temperature * torch.logsumexp(
        source_log_posterior - held_out_nll / temperature,
        dim=1,
    )
    robust_scale = max(
        float(config.get("pom_loo_gaussian_robust_scale", 0.25)), 1e-6
    )
    predictive_loss = (
        robust_scale
        * torch.log1p(predictive_nll.clamp_min(0.0) / robust_scale)
    ).mean()
    update_log_posterior = F.log_softmax(
        source_log_posterior - held_out_nll / temperature,
        dim=1,
    )
    updated_mean, updated_covariance = linear_gaussian_scalar_update(
        fold_mean,
        fold_covariance,
        fold_q[:, :, held_out],
        observation[:, held_out],
        reliability[:, held_out],
        observation_variance_hz2=observation_variance,
    )

    full_nll = _gaussian_inverse_candidate_nll(
        full_mean,
        full_covariance,
        full_q,
        observation,
        reliability,
        all_mask,
        observation_variance_hz2=observation_variance,
    )
    full_log_posterior = F.log_softmax(
        -full_nll / temperature, dim=1
    )
    update_projection_mean, update_projection_variance = (
        _gaussian_mixture_projection_moments(
            updated_mean,
            updated_covariance,
            fold_q,
            update_log_posterior,
        )
    )
    with torch.no_grad():
        teacher_projection_mean, teacher_projection_variance = (
            _gaussian_mixture_projection_moments(
                full_mean.detach(),
                full_covariance.detach(),
                full_q.detach(),
                full_log_posterior.detach(),
            )
        )
    speed_scale_hz = max(
        2.0 * float(model.max_speed_m_s) / float(model.wavelength_m),
        1e-6,
    )
    mean_error = F.smooth_l1_loss(
        update_projection_mean / speed_scale_hz,
        teacher_projection_mean / speed_scale_hz,
        beta=0.05,
        reduction="none",
    )
    variance_error = F.smooth_l1_loss(
        update_projection_variance / (speed_scale_hz**2),
        teacher_projection_variance / (speed_scale_hz**2),
        beta=0.02,
        reduction="none",
    )
    evidence_weight = reliability.detach().float()
    evidence_normalizer = evidence_weight.sum().clamp_min(1e-8)
    variance_weight = float(
        config.get("pom_loo_gaussian_variance_weight", 0.25)
    )
    update_loss = torch.sum(
        evidence_weight
        * (mean_error + variance_weight * variance_error)
    ) / evidence_normalizer
    update_weight = float(
        config.get("pom_loo_gaussian_update_weight", 0.50)
    )
    total = predictive_loss + update_weight * update_loss

    source_entropy = -torch.sum(
        source_log_posterior.exp() * source_log_posterior, dim=1
    )
    update_entropy = -torch.sum(
        update_log_posterior.exp() * update_log_posterior, dim=1
    )
    source_operator_weight = source_log_posterior.exp().detach()
    source_trace = fold_covariance.diagonal(
        dim1=-2, dim2=-1
    ).sum(dim=-1)
    updated_trace = updated_covariance.diagonal(
        dim1=-2, dim2=-1
    ).sum(dim=-1)
    weighted_source_trace = torch.sum(
        source_operator_weight[..., None] * source_trace, dim=1
    )
    weighted_updated_trace = torch.sum(
        update_log_posterior.exp().detach()[..., None] * updated_trace,
        dim=1,
    )
    source_eigenvalues = torch.linalg.eigvalsh(fold_covariance.float())
    weighted_null_variance = torch.sum(
        source_operator_weight[..., None]
        * source_eigenvalues[..., -1],
        dim=1,
    )
    diagnostics = {
        "loo_bayes_predictive": predictive_loss.detach(),
        "loo_bayes_update": update_loss.detach(),
        "loo_bayes_entropy_drop": (
            source_entropy - update_entropy
        ).mean().detach(),
        "loo_bayes_observability": (
            1.0
            - weighted_source_trace.mean()
            / (2.0 * prior_variance)
        ).clamp(0.0, 1.0).detach(),
        "loo_bayes_held_out": total.new_tensor(float(held_out)).detach(),
        "loo_bayes_epistemic_trace": (
            weighted_source_trace.mean() / (2.0 * prior_variance)
        ).detach(),
        "loo_bayes_heldout_contraction": (
            1.0
            - weighted_updated_trace.mean()
            / weighted_source_trace.mean().clamp_min(1e-8)
        ).clamp(0.0, 1.0).detach(),
        "loo_bayes_null_variance": (
            weighted_null_variance.mean() / prior_variance
        ).detach(),
    }
    if not torch.isfinite(total):
        raise RuntimeError("Non-finite random LOO Gaussian inverse loss.")
    return total, diagnostics


def full_phase_quotient_loss(
    model,
    output: POMOutput,
    ap: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> torch.Tensor:
    """Validate one full-link motion measure against every observed phase.

    This is the matched non-LOO counterpart of
    :func:`loo_phase_quotient_loss`.  All synchronized links first generate
    one shared finite motion measure.  Every hidden user-state hypothesis is
    then projected analytically through the known bistatic geometry to all
    links, and one *shared* hypothesis is selected by their joint phase fit.
    Links are never allowed to choose different operators.

    Unlike the LOO objective, the observations used to infer the measure are
    also used for physical validation.  The experiment therefore tests
    whether direct full-view consistency is a useful regularizer or merely an
    autoencoding shortcut; it deliberately changes no semantic component.
    """

    steps = int(config.get("pom_motion_steps", 28))
    phase_increment = csi_ratio_phase_increment(ap, steps=steps)
    rx_coords = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions,
        output.orientations,
        rx_coords,
    )
    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    projected = torch.einsum(
        "bhnc,bhtkc->bhntk",
        q_vectors.float(),
        velocities.float(),
    )
    projected = projected * weights.float().unsqueeze(2)
    if output.motion_activity is not None:
        activity = output.motion_activity.float()
        if activity.ndim == 3:
            projected = projected * activity.unsqueeze(2).unsqueeze(-1)
        elif activity.ndim == 2:
            projected = projected * activity[:, None, None, :, None]

    per_link = _phase_quotient_regression_error(
        projected,
        phase_increment,
        ridge=float(config.get("pom_full_phase_ridge", 0.02)),
    )
    joint_error = per_link.mean(dim=-1)
    temperature = max(
        float(config.get("pom_full_phase_operator_temperature", 0.10)),
        1e-4,
    )
    shared_operator_weights = torch.softmax(
        -joint_error / temperature,
        dim=1,
    )
    return torch.sum(shared_operator_weights * joint_error, dim=1).mean()


def geometry_certified_rest_loss(
    model,
    output: POMOutput,
    dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    *,
    margin: float = 2.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One-sided rest certificate from synchronized Doppler dispersion.

    For one link, a zero-centred DFS cannot distinguish true rest from motion
    tangent to that link.  For synchronized views with projection matrix Q,

        sum_n E[(q_n^T V)^2] >= lambda_min(Q^T Q) E[||V||^2].

    Therefore the observed second moments provide only an *upper bound* on
    latent kinetic energy.  The bound becomes non-informative for collinear
    views (small lambda_min) or broad/noisy DFS, exactly where physics should
    abstain.  It never forces motion and never declares a single weak link to
    be static.
    """

    target = model._target_dfs_distribution(dfs).float()
    frequencies = model.doppler_frequencies.to(target).float()
    observed_second = torch.sum(
        target * frequencies.square().view(1, 1, 1, -1),
        dim=-1,
    )
    rx_coords = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions.detach(),
        output.orientations.detach(),
        rx_coords,
    ).float()
    # CUDA autocast otherwise demotes this tiny normal matrix to fp16, for
    # which eigvalsh is not implemented and whose small eigenvalue is not
    # numerically trustworthy.
    with torch.autocast(
        device_type=q_vectors.device.type,
        enabled=False,
    ):
        gram = torch.einsum(
            "bhnc,bhnd->bhcd", q_vectors.float(), q_vectors.float()
        )
        minimum_eigenvalue = (
            torch.linalg.eigvalsh(gram.float())[..., 0].clamp_min(1e-6)
        )
    observed_upper = (
        observed_second.sum(dim=1).unsqueeze(1)
        / minimum_eigenvalue.unsqueeze(-1)
    )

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
    latent_energy = torch.sum(
        weights * velocities.square().sum(dim=-1),
        dim=-1,
    )
    if output.motion_activity is not None:
        activity = output.motion_activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        latent_energy = latent_energy * activity

    scale = max(float(model.max_speed_m_s) ** 2, 1e-6)
    violation = F.relu(
        latent_energy / scale
        - float(margin) * observed_upper.detach() / scale
    )
    per_hypothesis = violation.square().mean(dim=-1)
    operator_weight = output.operator_weights.detach().float()
    loss = torch.sum(operator_weight * per_hypothesis, dim=1).mean()
    diagnostics = {
        "geometry_rest_active": (violation > 0).float().mean().detach(),
        "geometry_rest_min_eigenvalue": (
            minimum_eigenvalue.mean().detach()
        ),
        "geometry_rest_latent_energy": latent_energy.mean().detach(),
        "geometry_rest_upper": observed_upper.mean().detach(),
    }
    return loss, diagnostics


def carrier_split_quotient_action_loss(
    model,
    output: POMOutput,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Bound temporal variation of the label-free finite-measure quotient.

    Earlier minimum-action experiments transported named atom slots.  Those
    names are a gauge, so smoothing them can penalize two physically identical
    measures after a support swap.  For the carrier/split representation the
    first two raw moments are gauge invariant:

        m1 = a E[V],       m2 = a E[V V^T].

    Their adjacent-time variation is a low-order Wasserstein surrogate on the
    observable motion measure.  It permits Clap-like opposite velocities
    through m2 while preventing an unconstrained hidden hypothesis from
    changing direction arbitrarily after every frame.  The semantic fiber is
    not read by this loss.
    """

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
    scale = max(float(model.max_speed_m_s), 1e-6)
    normalized = velocities / scale
    first = torch.sum(weights.unsqueeze(-1) * normalized, dim=-2)
    x = normalized[..., 0]
    y = normalized[..., 1]
    second = torch.stack(
        (
            torch.sum(weights * x.square(), dim=-1),
            torch.sum(weights * x * y, dim=-1),
            torch.sum(weights * y.square(), dim=-1),
        ),
        dim=-1,
    )
    if output.motion_activity is not None:
        activity = output.motion_activity.float()
        if activity.ndim == 2:
            activity = activity[:, None]
        first = first * activity.unsqueeze(-1)
        second = second * activity.unsqueeze(-1)

    first_increment = first[..., 1:, :] - first[..., :-1, :]
    second_increment = second[..., 1:, :] - second[..., :-1, :]
    first_action = F.smooth_l1_loss(
        first_increment,
        torch.zeros_like(first_increment),
        beta=0.05,
    )
    second_action = F.smooth_l1_loss(
        second_increment,
        torch.zeros_like(second_increment),
        beta=0.05,
    )
    loss = first_action + 0.5 * second_action
    return loss, {
        "quotient_carrier_action": first_action.detach(),
        "quotient_split_action": second_action.detach(),
    }


def m6_piecewise_smooth_measure_dynamics_loss(
    model,
    output: POMOutput,
    *,
    charbonnier_delta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize framewise jitter of the *measure*, not named supports.

    M6 represents at every motion time step the sub-probability measure

        nu_t = a_t [rho_t delta(v_t+) + (1-rho_t) delta(v_t-)].

    Its two support labels are a gauge, so smoothing decoder slot 1/2 is not
    a physical law.  For a two-support measure, the mass-bound central moment
    chart through degree three identifies ``nu_t`` generically and is exactly
    the chart read by the M6 classifier.  We therefore regularize the temporal
    *jerk* of the four permutation-invariant moment orders:

        z = (m0, m1, C2, T3),       D2 z_t = Dz_t - Dz_(t-1).

    Each order is divided by its own first-difference energy.  The residual is
    consequently invariant to a common non-zero rescaling and cannot be
    reduced merely by contracting all velocities toward zero.  A Charbonnier
    penalty is quadratic for small framewise jitter and linear for a genuine
    turn, giving the standard edge-preserving / piecewise-smooth variational
    prior instead of erasing PushPull or Zigzag direction changes.

    No DFS target, class label, receiver coordinate, atom index or learned
    confidence gate enters this loss.  It is a dynamics law on the same
    quotient that carries semantic evidence.
    """

    if charbonnier_delta <= 0.0:
        raise ValueError("charbonnier_delta must be positive.")
    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    if weights.shape[-1] != 2 or velocities.shape[-2:] != (2, 2):
        raise ValueError(
            "M6 measure dynamics requires exactly two 2-D supports."
        )
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = max(float(model.max_speed_m_s), 1e-6)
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
    if output.motion_activity is None:
        activity = weights.new_ones(weights.shape[:-1])
    else:
        activity = output.motion_activity.float()
        if activity.ndim == weights.ndim:
            activity = activity.squeeze(-1)
    mass = activity.unsqueeze(-1)
    groups = (
        mass,
        mass * mean,
        mass * covariance,
        mass * third,
    )
    group_names = ("mass", "carrier", "covariance", "third")
    penalties = []
    diagnostics: dict[str, torch.Tensor] = {}
    delta = float(charbonnier_delta)
    for name, coordinates in zip(group_names, groups):
        first_difference = coordinates[..., 1:, :] - coordinates[..., :-1, :]
        second_difference = (
            first_difference[..., 1:, :] - first_difference[..., :-1, :]
        )
        first_energy = first_difference.square().mean(
            dim=(-2, -1), keepdim=True
        )
        second_energy = second_difference.square().mean(dim=-1)
        # The exactly constant path has zero physical residual.  Away from
        # that boundary, division by first-difference energy is a projective
        # (positive-scale quotient) comparison and blocks motion contraction.
        normalized_second = torch.where(
            first_energy.squeeze(-1) > 1e-12,
            second_energy / first_energy.squeeze(-1).clamp_min(1e-12),
            second_energy,
        )
        penalty = (
            torch.sqrt(normalized_second + delta * delta) - delta
        ).mean()
        penalties.append(penalty)
        diagnostics[f"measure_dynamics_{name}"] = penalty.detach()
    loss = torch.stack(penalties).mean()
    diagnostics["measure_dynamics_total"] = loss.detach()
    return loss, diagnostics


def m6_view_quotient_inertial_dynamics_loss(
    model,
    output: POMOutput,
    *,
    deadzone: float = 0.20,
    huber_delta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Robust temporal inertia on the analytic M6 view quotient.

    For every known bistatic view q this evaluates the permutation-invariant
    push-forward chart

        A_q(mu_t) = (q^T m_t, q^T C_t q, T3_t[q,q,q])

    of the same two-support finite measure consumed by the classifier.  The
    only penalized quantity is its temporal second difference.  Consequently
    acceleration, reversal and shape change inside the fixed admissible ball
    are free; only abrupt curvature outside that ball pays a Huber cost.

    Geometry is detached.  A temporal perturbation in the common kernel of
    all D A_q therefore has exactly zero first-order cost, while adding a view
    adds a positive-semidefinite Jacobian Gram term.  This is the temporal
    non-overreach counterpart of M6 LOO, not atom-coordinate smoothing.
    """
    if deadzone < 0.0:
        raise ValueError("VQID deadzone must be non-negative")
    if huber_delta <= 0.0:
        raise ValueError("VQID huber_delta must be positive")
    q_vectors = output.view_quotient_vectors
    link_mask = output.view_quotient_link_mask
    if q_vectors is None or link_mask is None:
        raise ValueError("VQID requires known view vectors and link mask")
    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    if weights.shape[-1] != 2 or velocities.shape[-2:] != (2, 2):
        raise ValueError("VQID requires the two-support M6 measure")
    if velocities.shape[-3] < 3:
        raise ValueError("VQID requires at least three motion frames")
    probability = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    speed = max(float(model.max_speed_m_s), 1e-8)
    velocity = velocities / speed
    mean = torch.sum(probability.unsqueeze(-1) * velocity, dim=-2)
    centered = velocity - mean.unsqueeze(-2)

    q = F.normalize(q_vectors.detach().float(), dim=-1, eps=1e-6)
    projected_mean = torch.einsum("bhtd,bhnd->bhtn", mean, q)
    projected_centered = torch.einsum(
        "bhtkd,bhnd->bhtkn", centered, q
    )
    projected_second = torch.sum(
        probability.unsqueeze(-1) * projected_centered.square(), dim=-2
    )
    projected_third = torch.sum(
        probability.unsqueeze(-1) * projected_centered.pow(3), dim=-2
    )
    chart = torch.stack(
        (projected_mean, projected_second, projected_third), dim=-1
    )
    curvature = chart[..., 2:, :, :] - 2.0 * chart[..., 1:-1, :, :] + chart[..., :-2, :, :]
    active = link_mask[:, None, None, :, None].to(curvature)
    curvature = curvature * active

    def robust_penalty(norm: torch.Tensor) -> torch.Tensor:
        excess = torch.relu(norm - float(deadzone))
        return F.huber_loss(
            excess,
            torch.zeros_like(excess),
            delta=float(huber_delta),
            reduction="none",
        )

    combined_norm = (
        torch.sqrt(curvature.square().sum(dim=(-2, -1)) + 1e-12)
        - 1e-6
    ).clamp_min(0.0)
    combined_penalty = robust_penalty(combined_norm)
    loss = combined_penalty.mean()
    component_penalty = []
    for order in range(3):
        component_norm = (
            torch.sqrt(
                curvature[..., order].square().sum(dim=-1) + 1e-12
            )
            - 1e-6
        ).clamp_min(0.0)
        component_penalty.append(robust_penalty(component_norm).mean())

    # Geometry-only observability audit. It receives no gradient and cannot
    # act as a learned gate; it records why redundant views add strength but
    # not a new independently constrained direction.
    frame = torch.einsum(
        "bhn,bhnc,bhnd->bhcd",
        link_mask[:, None].float(),
        q,
        q,
    )
    # CUDA has no fp16 eigensolver; this is a detached diagnostic and must
    # remain numerically identical under mixed precision.
    with torch.autocast(device_type=frame.device.type, enabled=False):
        eigenvalues = torch.linalg.eigvalsh(frame.float())
    trace = eigenvalues.sum(dim=-1).clamp_min(1e-8)
    normalized_minimum = eigenvalues[..., 0].clamp_min(0.0) / trace
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": component_penalty[0].detach(),
        "measure_dynamics_covariance": component_penalty[1].detach(),
        "measure_dynamics_third": component_penalty[2].detach(),
        "measure_dynamics_support": zero,
        "measure_dynamics_first_authority": normalized_minimum.mean().detach(),
        "measure_dynamics_second_authority": (
            (combined_norm > float(deadzone)).float().mean().detach()
        ),
    }


def m6_support_wasserstein_acceleration_loss(
    model,
    output: POMOutput,
    *,
    charbonnier_delta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Finite-acceleration prior on the unordered M6 velocity supports.

    Adjacent velocity measures are compared by their exact two-by-two
    quadratic optimal-transport cost.  This is support-level dynamics: two
    simultaneous opposite components remain distinct, while their arbitrary
    decoder ordering is quotiented out.  Dividing by the path kinetic energy
    makes the law degree-zero in velocity scale, so contracting every support
    toward zero cannot reduce it.  The quadratic transport action is the
    discrete finite-acceleration energy: a gradual deceleration through zero
    is cheaper than an instantaneous reversal, while every finite turn remains
    admissible because this is a softly weighted prior rather than a hard law.
    """
    if charbonnier_delta <= 0.0:
        raise ValueError("charbonnier_delta must be positive")
    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    if weights.shape[-1] != 2 or velocities.shape[-2:] != (2, 2):
        raise ValueError(
            "support-Wasserstein dynamics requires two 2-D supports"
        )
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    left_w = weights[..., :-1, :]
    right_w = weights[..., 1:, :]
    left_v = velocities[..., :-1, :, :]
    right_v = velocities[..., 1:, :, :]
    cost = (
        left_v.unsqueeze(-2) - right_v.unsqueeze(-3)
    ).square().sum(dim=-1)

    # Every 2x2 transport plan is determined by x=pi_00 in the Frechet
    # interval [max(0,p+q-1), min(p,q)].  The objective is affine in x, so the
    # exact Wasserstein optimum is one of these endpoints.
    p = left_w[..., 0]
    q = right_w[..., 0]
    lower = torch.clamp(p + q - 1.0, min=0.0)
    upper = torch.minimum(p, q)
    slope = cost[..., 0, 0] - cost[..., 0, 1] - cost[..., 1, 0] + cost[..., 1, 1]
    x = torch.where(slope >= 0.0, lower, upper)
    transport = torch.stack(
        (
            torch.stack((x, p - x), dim=-1),
            torch.stack((q - x, 1.0 - p - q + x), dim=-1),
        ),
        dim=-2,
    )
    edge_action = (transport * cost).sum(dim=(-1, -2))

    kinetic = (
        weights * velocities.square().sum(dim=-1)
    ).mean(dim=-1).sum(dim=-1)
    # The nonzero branch is exactly invariant under v -> alpha v.  The zero
    # measure has zero action by continuity and receives no artificial force.
    normalized = torch.where(
        kinetic.unsqueeze(-1) > 1e-12,
        edge_action / kinetic.unsqueeze(-1).clamp_min(1e-12),
        torch.zeros_like(edge_action),
    )
    loss = normalized.clamp_min(0.0).mean()
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": zero,
        "measure_dynamics_covariance": zero,
        "measure_dynamics_third": zero,
        "measure_dynamics_support": loss.detach(),
    }


def m6_support_human_kinematics_loss(
    model,
    output: POMOutput,
    *,
    acceleration_deadzone: float = 0.35,
    jerk_deadzone: float = 0.25,
    jerk_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Admissible human kinematics for the two persistent M6 supports.

    The old Gaussian--Markov prior penalized every velocity change.  That is
    a constant-velocity preference, not a human-motion law: ordinary
    acceleration, a gradual stop and a physical reversal all pay a cost.

    Here each decoder support keeps its identity for the complete sequence.
    The law is invariant to one *global* exchange of the two paths (the sum
    over supports is symmetric), but a frame-local exchange creates an
    acceleration discontinuity.  This fixes the temporal gauge without
    assigning semantic names such as left/right hand to the supports.

    With normalized time, finite differences of velocity are proportional to
    acceleration and their differences to jerk.  Only changes outside broad
    admissible dead zones are penalized.  Consequently a gradual reversal can
    decelerate through zero, a circular gesture can rotate its velocity, and
    constant acceleration is not driven toward constant velocity.  The loss
    merely excludes implausible frame-wise jumps; it is not a smoother or a
    learned temporal module.
    """
    if acceleration_deadzone < 0.0:
        raise ValueError("acceleration_deadzone must be non-negative")
    if jerk_deadzone < 0.0:
        raise ValueError("jerk_deadzone must be non-negative")
    if jerk_weight < 0.0:
        raise ValueError("jerk_weight must be non-negative")

    velocities = output.motion_velocities.float()
    if velocities.ndim < 4 or velocities.shape[-2:] != (2, 2):
        raise ValueError(
            "human-kinematics dynamics requires two persistent 2-D supports"
        )
    if velocities.shape[-3] < 3:
        raise ValueError("human-kinematics dynamics requires at least 3 frames")

    # M6 already bounds every velocity component by max_speed_m_s.  Using
    # that fixed physical scale, instead of the predicted path energy, keeps
    # the dead zone comparable across samples and prevents a noisy path from
    # relaxing its own admissibility threshold.
    speed_scale = max(float(model.max_speed_m_s), 1e-8)
    acceleration = torch.diff(velocities, dim=-3) / speed_scale
    jerk = torch.diff(acceleration, dim=-3)
    acceleration_norm = torch.linalg.vector_norm(acceleration, dim=-1)
    jerk_norm = torch.linalg.vector_norm(jerk, dim=-1)

    acceleration_excess = torch.relu(
        acceleration_norm - float(acceleration_deadzone)
    )
    jerk_excess = torch.relu(jerk_norm - float(jerk_deadzone))
    acceleration_loss = acceleration_excess.square().mean()
    jerk_loss = jerk_excess.square().mean()
    loss = acceleration_loss + float(jerk_weight) * jerk_loss
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        # Keep the common M6 diagnostics schema.  This law acts directly on
        # persistent supports, not separately on the moment groups.
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": zero,
        "measure_dynamics_covariance": zero,
        "measure_dynamics_third": zero,
        "measure_dynamics_support": acceleration_loss.detach(),
        "measure_dynamics_acceleration": acceleration_loss.detach(),
        "measure_dynamics_jerk": jerk_loss.detach(),
        "measure_dynamics_acceleration_violation": (
            acceleration_excess > 0.0
        ).float().mean().detach(),
        "measure_dynamics_jerk_violation": (
            jerk_excess > 0.0
        ).float().mean().detach(),
    }


def m6_physics_adapter_chart(
    model,
    carrier: torch.Tensor,
    covariance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Map the learned M6 measure into a physics-only coordinate chart.

    ``carrier`` and ``covariance`` are already dimensionless.  Classification
    always reads the original measure.  The free residual chart is a causal
    negative control: it can be non-injective and can therefore absorb the
    physical law.  The bounded linear chart instead applies the same learned
    2-D change of basis to every sample, class, link and time step.  If its
    trace-free generator has spectral norm at most ``rho``, the matrix
    exponential is invertible, has determinant one, and both its forward and
    inverse operator norms are bounded by ``exp(rho)``.  It therefore cannot
    reduce the loss by uniformly shrinking all motion; it only changes the
    physical coordinate chart without enlarging observation equivalence
    classes.
    """
    mode = str(getattr(model, "m6_physics_adapter_mode", "none"))
    zero = carrier.new_zeros(())
    one = carrier.new_ones(())
    if mode == "none":
        return carrier, covariance, {
            "physics_adapter_displacement": zero,
            "physics_adapter_min_singular": one,
            "physics_adapter_max_singular": one,
        }

    if mode in {"free_residual", "detached_free_residual"}:
        chart = torch.cat(
            (
                carrier,
                covariance[..., 0, 0:1],
                covariance[..., 0, 1:2],
                covariance[..., 1, 1:2],
            ),
            dim=-1,
        )
        if mode == "detached_free_residual":
            chart = chart.detach()
        if model.m6_physics_free_adapter is None:
            raise RuntimeError("free M6 physics adapter was not initialized")
        adapted = chart + model.m6_physics_free_adapter(chart)
        adapted_carrier = adapted[..., :2]
        xx, xy, yy = adapted[..., 2], adapted[..., 3], adapted[..., 4]
        adapted_covariance = torch.stack(
            (
                torch.stack((xx, xy), dim=-1),
                torch.stack((xy, yy), dim=-1),
            ),
            dim=-2,
        )
        displacement = (adapted - chart).square().mean().sqrt()
        return adapted_carrier, adapted_covariance, {
            "physics_adapter_displacement": displacement.detach(),
            # A free nonlinear chart has no guaranteed global singular bound.
            "physics_adapter_min_singular": zero,
            "physics_adapter_max_singular": zero,
        }

    if mode != "bounded_linear":
        raise ValueError(f"unknown M6 physics adapter mode {mode!r}")
    if model.m6_physics_adapter_matrix is None:
        raise RuntimeError("bounded-linear M6 physics adapter was not initialized")
    raw = model.m6_physics_adapter_matrix.float()
    identity = torch.eye(2, device=raw.device, dtype=raw.dtype)
    traceless = raw - 0.5 * torch.trace(raw) * identity
    raw_norm = torch.linalg.matrix_norm(traceless, ord=2)
    contraction = traceless / raw_norm.clamp_min(1.0)
    radius = float(model.m6_physics_adapter_radius)
    transform = torch.matrix_exp(radius * contraction)
    adapted_carrier = torch.einsum(
        "ij,...tj->...ti", transform, carrier
    )
    adapted_covariance = torch.einsum(
        "ia,...tab,jb->...tij", transform, covariance, transform
    )
    singular = torch.linalg.svdvals(transform)
    displacement = (adapted_carrier - carrier).square().mean().sqrt()
    return adapted_carrier, adapted_covariance, {
        "physics_adapter_displacement": displacement.detach(),
        "physics_adapter_min_singular": singular.min().detach(),
        "physics_adapter_max_singular": singular.max().detach(),
    }


def m6_measure_human_kinematics_loss(
    model,
    output: POMOutput,
    *,
    carrier_acceleration_deadzone: float = 0.25,
    carrier_jerk_deadzone: float = 0.20,
    shape_rate_deadzone: float = 0.20,
    shape_acceleration_deadzone: float = 0.15,
    shape_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Human dynamics on the identifiable moments of the M6 measure.

    M6's two supports are an instantaneous quadrature of a velocity measure;
    its semantic readout intentionally quotients their labels.  Treating the
    slots as anatomical tracks therefore adds an identification assumption
    that the observations do not supply.  The barycentric velocity and the
    centered second moment, by contrast, are invariant properties of the
    measure.  They respectively encode bulk motion and simultaneous
    multi-part/opposing motion.

    The carrier receives the same finite-acceleration/finite-jerk admissible
    law as a physical velocity.  The covariance receives a bounded rate and
    bounded rate-change law, so a Clap-like opposing pair can open/close
    continuously even when its carrier is near zero.  All penalties have dead
    zones: ordinary acceleration, stops, reversals and turns are admissible;
    only frame-local discontinuities are excluded.
    """
    for name, value in (
        ("carrier_acceleration_deadzone", carrier_acceleration_deadzone),
        ("carrier_jerk_deadzone", carrier_jerk_deadzone),
        ("shape_rate_deadzone", shape_rate_deadzone),
        ("shape_acceleration_deadzone", shape_acceleration_deadzone),
        ("shape_weight", shape_weight),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative")

    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    if (
        weights.shape[-1] < 2
        or velocities.shape[-1] != 2
        or velocities.shape[-2] != weights.shape[-1]
    ):
        raise ValueError(
            "measure human kinematics requires at least two weighted 2-D "
            "supports with matching weight/velocity shapes"
        )
    if velocities.shape[-3] < 3:
        raise ValueError("measure human kinematics requires at least 3 frames")
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    carrier = torch.sum(weights.unsqueeze(-1) * velocities, dim=-2)
    centered = velocities - carrier.unsqueeze(-2)
    covariance = torch.einsum(
        "...tk,...tki,...tkj->...tij", weights, centered, centered
    )

    speed_scale = max(float(model.max_speed_m_s), 1e-8)
    normalized_carrier = carrier / speed_scale
    normalized_covariance = covariance / (speed_scale * speed_scale)
    (
        normalized_carrier,
        normalized_covariance,
        adapter_diagnostics,
    ) = m6_physics_adapter_chart(
        model,
        normalized_carrier,
        normalized_covariance,
    )
    carrier_acceleration = torch.diff(normalized_carrier, dim=-2)
    carrier_jerk = torch.diff(carrier_acceleration, dim=-2)
    carrier_acceleration_excess = torch.relu(
        torch.linalg.vector_norm(carrier_acceleration, dim=-1)
        - float(carrier_acceleration_deadzone)
    )
    carrier_jerk_excess = torch.relu(
        torch.linalg.vector_norm(carrier_jerk, dim=-1)
        - float(carrier_jerk_deadzone)
    )
    carrier_acceleration_loss = carrier_acceleration_excess.square().mean()
    carrier_jerk_loss = carrier_jerk_excess.square().mean()
    shape_rate = torch.diff(normalized_covariance, dim=-3)
    shape_acceleration = torch.diff(shape_rate, dim=-3)
    shape_rate_excess = torch.relu(
        torch.linalg.matrix_norm(shape_rate, ord="fro")
        - float(shape_rate_deadzone)
    )
    shape_acceleration_excess = torch.relu(
        torch.linalg.matrix_norm(shape_acceleration, ord="fro")
        - float(shape_acceleration_deadzone)
    )
    shape_rate_loss = shape_rate_excess.square().mean()
    shape_acceleration_loss = shape_acceleration_excess.square().mean()
    carrier_loss = carrier_acceleration_loss + 0.25 * carrier_jerk_loss
    shape_loss = shape_rate_loss + 0.25 * shape_acceleration_loss
    loss = carrier_loss + float(shape_weight) * shape_loss
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": carrier_loss.detach(),
        "measure_dynamics_covariance": shape_loss.detach(),
        "measure_dynamics_third": zero,
        "measure_dynamics_support": zero,
        "measure_dynamics_acceleration": carrier_acceleration_loss.detach(),
        "measure_dynamics_jerk": carrier_jerk_loss.detach(),
        "measure_dynamics_shape_rate": shape_rate_loss.detach(),
        "measure_dynamics_shape_acceleration": (
            shape_acceleration_loss.detach()
        ),
        **adapter_diagnostics,
    }


def m7_observable_measure_human_kinematics_loss(
    model,
    output: POMOutput,
    *,
    carrier_acceleration_deadzone: float = 0.25,
    carrier_jerk_deadzone: float = 0.20,
    shape_rate_deadzone: float = 0.20,
    shape_acceleration_deadzone: float = 0.15,
    shape_weight: float = 0.25,
    observability_ridge: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Constrain dynamics only in the geometry-observable moment range.

    The cross-Reynolds residual exposes the degree-one and degree-two normal
    matrices used by its analytic information update.  Subtracting the
    isotropic prior precision leaves the actual multi-link observation
    frames ``F1`` on R^2 and ``F2`` on Sym(2).  Their soft range projectors

        Pj = Fj (Fj + ridge I)^-1

    have eigenvalue zero in an exact projection null space and approach one
    only along well-conditioned observed directions.  Applying the human
    kinematics law after these projectors is therefore a condition-aware
    admissibility constraint: finite acceleration is enforced where the
    synchronized geometry supplies evidence, while an unobservable fiber is
    left to the semantic finite-measure prior rather than being arbitrarily
    smoothed.  Projectors are detached so the classifier cannot rotate the
    hidden operator merely to escape the dynamics law.
    """
    if observability_ridge <= 0.0:
        raise ValueError("observability_ridge must be positive")
    first_information = output.observable_first_projector
    second_information = output.observable_second_projector
    if first_information is None or second_information is None:
        raise ValueError(
            "observable measure kinematics requires first/second moment "
            "information matrices from the cross-Reynolds inverse"
        )

    weights = output.motion_weights.float()
    velocities = output.motion_velocities.float()
    if (
        weights.shape[-1] < 2
        or velocities.shape[-1] != 2
        or velocities.shape[-2] != weights.shape[-1]
    ):
        raise ValueError(
            "observable measure kinematics requires matching weighted 2-D "
            "supports"
        )
    if velocities.shape[-3] < 3:
        raise ValueError(
            "observable measure kinematics requires at least 3 frames"
        )

    probability = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    carrier = torch.sum(probability.unsqueeze(-1) * velocities, dim=-2)
    centered = velocities - carrier.unsqueeze(-2)
    covariance = torch.einsum(
        "...tk,...tki,...tkj->...tij",
        probability,
        centered,
        centered,
    )
    speed_scale = max(float(model.max_speed_m_s), 1e-8)
    normalized_carrier = carrier / speed_scale
    normalized_covariance = covariance / (speed_scale * speed_scale)
    (
        normalized_carrier,
        normalized_covariance,
        adapter_diagnostics,
    ) = m6_physics_adapter_chart(
        model,
        normalized_carrier,
        normalized_covariance,
    )

    def soft_range(
        information: torch.Tensor,
        dimension: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        information = information.float().detach()
        eye = torch.eye(
            dimension,
            device=information.device,
            dtype=information.dtype,
        )
        frame = 0.5 * (information + information.transpose(-1, -2))
        frame = frame - float(model.natural_parameter_prior_precision) * eye
        eigenvalue, eigenvector = torch.linalg.eigh(frame)
        authority = eigenvalue.clamp_min(0.0)
        authority = authority / (authority + float(observability_ridge))
        projector = torch.einsum(
            "...ci,...i,...di->...cd",
            eigenvector,
            authority,
            eigenvector,
        )
        return projector, authority.mean(dim=-1)

    first_projector, first_authority = soft_range(first_information, 2)
    second_projector, second_authority = soft_range(second_information, 3)

    carrier_acceleration = torch.diff(normalized_carrier, dim=-2)
    carrier_jerk = torch.diff(carrier_acceleration, dim=-2)
    observed_acceleration = torch.einsum(
        "bhij,bhtj->bhti", first_projector, carrier_acceleration
    )
    observed_jerk = torch.einsum(
        "bhij,bhtj->bhti", first_projector, carrier_jerk
    )
    acceleration_excess = torch.relu(
        torch.linalg.vector_norm(observed_acceleration, dim=-1)
        - float(carrier_acceleration_deadzone)
    )
    jerk_excess = torch.relu(
        torch.linalg.vector_norm(observed_jerk, dim=-1)
        - float(carrier_jerk_deadzone)
    )
    carrier_acceleration_loss = acceleration_excess.square().mean()
    carrier_jerk_loss = jerk_excess.square().mean()

    sqrt_two = math.sqrt(2.0)
    covariance_chart = torch.stack(
        (
            normalized_covariance[..., 0, 0],
            sqrt_two * normalized_covariance[..., 0, 1],
            normalized_covariance[..., 1, 1],
        ),
        dim=-1,
    )
    shape_rate = torch.diff(covariance_chart, dim=-2)
    shape_acceleration = torch.diff(shape_rate, dim=-2)
    observed_shape_rate = torch.einsum(
        "bhij,bhtj->bhti", second_projector, shape_rate
    )
    observed_shape_acceleration = torch.einsum(
        "bhij,bhtj->bhti", second_projector, shape_acceleration
    )
    shape_rate_excess = torch.relu(
        torch.linalg.vector_norm(observed_shape_rate, dim=-1)
        - float(shape_rate_deadzone)
    )
    shape_acceleration_excess = torch.relu(
        torch.linalg.vector_norm(observed_shape_acceleration, dim=-1)
        - float(shape_acceleration_deadzone)
    )
    shape_rate_loss = shape_rate_excess.square().mean()
    shape_acceleration_loss = shape_acceleration_excess.square().mean()

    carrier_loss = carrier_acceleration_loss + 0.25 * carrier_jerk_loss
    shape_loss = shape_rate_loss + 0.25 * shape_acceleration_loss
    loss = carrier_loss + float(shape_weight) * shape_loss
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": carrier_loss.detach(),
        "measure_dynamics_covariance": shape_loss.detach(),
        "measure_dynamics_third": zero,
        "measure_dynamics_support": zero,
        "measure_dynamics_first_authority": first_authority.mean().detach(),
        "measure_dynamics_second_authority": second_authority.mean().detach(),
        **adapter_diagnostics,
    }


def finite_measure_admissible_acceleration_loss(
    model,
    output: POMOutput,
    *,
    acceleration_deadzone: float = 0.35,
    sinkhorn_temperature: float = 0.05,
    sinkhorn_iterations: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Admissible acceleration of an unordered finite velocity measure.

    At time ``t`` the atoms represent a conditional velocity measure

      mu_t = sum_k pi_tk delta(v_tk).

    A coupling between ``mu_t`` and ``mu_(t+1)`` says which amount of moving
    body mass changed from one velocity to another.  Its quadratic transport
    cost is therefore the minimum mean squared acceleration compatible with
    the two unordered marginals.  This removes the atom-label gauge without
    naming supports as hands or arms.

    The loss is the squared distance *outside* a broad acceleration ball.  It
    does not prefer constant velocity: acceleration, deceleration, stopping,
    continuous turns and a reversal through zero are all free while they are
    physically gradual.  Only an instantaneous large jump pays.  The joint
    learned activity is detached and gates the law, so absent/weak motion is
    neither fabricated nor used as a shortcut to turn the penalty off.
    """
    if acceleration_deadzone < 0.0:
        raise ValueError("acceleration_deadzone must be non-negative")
    if sinkhorn_temperature <= 0.0:
        raise ValueError("sinkhorn_temperature must be positive")
    if sinkhorn_iterations < 1:
        raise ValueError("sinkhorn_iterations must be at least one")

    weights = output.motion_weights.float().clamp_min(1e-7)
    velocities = output.motion_velocities.float()
    if velocities.shape[-1] != 2 or velocities.shape[-2] != weights.shape[-1]:
        raise ValueError("finite-measure acceleration needs matching 2-D supports")
    if velocities.shape[-3] < 2:
        raise ValueError("finite-measure acceleration needs at least two frames")
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-7)
    velocities = velocities / max(float(model.max_speed_m_s), 1e-8)
    left_weight, right_weight = weights[..., :-1, :], weights[..., 1:, :]
    left_velocity = velocities[..., :-1, :, :]
    right_velocity = velocities[..., 1:, :, :]
    squared_acceleration = (
        left_velocity.unsqueeze(-2) - right_velocity.unsqueeze(-3)
    ).square().sum(dim=-1)

    temperature = max(float(sinkhorn_temperature), 1e-6)
    log_kernel = -squared_acceleration / temperature
    log_left_mass, log_right_mass = left_weight.log(), right_weight.log()
    log_u = torch.zeros_like(left_weight)
    log_v = torch.zeros_like(right_weight)
    for _ in range(int(sinkhorn_iterations)):
        log_u = log_left_mass - torch.logsumexp(
            log_kernel + log_v.unsqueeze(-2), dim=-1
        )
        log_v = log_right_mass - torch.logsumexp(
            log_kernel + log_u.unsqueeze(-1), dim=-2
        )
    plan = torch.exp(
        log_u.unsqueeze(-1) + log_kernel + log_v.unsqueeze(-2)
    )
    rms_acceleration = torch.sqrt(
        (plan * squared_acceleration).sum(dim=(-1, -2)).clamp_min(1e-12)
    )
    excess = torch.relu(
        rms_acceleration - float(acceleration_deadzone)
    )

    activity = output.latent_motion_activity
    if activity is None:
        edge_gate = torch.ones_like(excess)
    else:
        if activity.shape != weights.shape[:-1]:
            raise ValueError(
                "latent activity and finite-measure time axes disagree"
            )
        edge_gate = torch.minimum(
            activity[..., :-1], activity[..., 1:]
        ).detach()
    loss = (edge_gate * excess.square()).sum() / edge_gate.sum().clamp_min(1.0)
    zero = loss.detach() * 0.0
    return loss, {
        "measure_dynamics_total": loss.detach(),
        "measure_dynamics_mass": zero,
        "measure_dynamics_carrier": zero,
        "measure_dynamics_covariance": zero,
        "measure_dynamics_third": zero,
        "measure_dynamics_support": loss.detach(),
        "measure_dynamics_acceleration": loss.detach(),
        "measure_dynamics_acceleration_violation": (
            (excess > 0.0).float() * edge_gate
        ).sum().detach() / edge_gate.sum().clamp_min(1.0),
    }


def loo_geometry_observability(model, pair_ids: torch.Tensor) -> torch.Tensor:
    """Conditioning of the known link-view set remaining in each LOO fold.

    Tx-to-Rx unit directions are a deliberately minimal view model.  For a
    held-out link i, ``4 det(Q^TQ) / tr(Q^TQ)^2`` is zero for a single or
    collinear remaining view and one for two equally strong orthogonal views.
    It is therefore a bounded, coordinate-derived proxy for how much 2-D
    motion can be constrained before asking the subset to predict link i.
    """
    rx_coords = model.rx_coord_table[pair_ids]
    directions = F.normalize(rx_coords - model.tx_coord, dim=-1, eps=1e-6)
    scores = []
    num_links = pair_ids.shape[1]
    for held_out in range(num_links):
        mask = torch.ones(
            pair_ids.shape[0], num_links,
            device=directions.device, dtype=directions.dtype,
        )
        mask[:, held_out] = 0.0
        gram = torch.einsum(
            "bn,bnc,bnd->bcd", mask, directions, directions
        )
        trace = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        determinant = torch.linalg.det(gram.float()).to(directions.dtype)
        score = (4.0 * determinant / trace.square().clamp_min(1e-8)).clamp(0.0, 1.0)
        scores.append(score)
    return torch.stack(scores, dim=1)


def effective_loo_observability(
    model,
    output: POMOutput,
    pair_ids: torch.Tensor,
) -> torch.Tensor:
    """Per-fold conditioning of the inferred bistatic projection operator.

    Unlike the Tx-to-Rx proxy above, this uses each operator particle's latent
    reflection position together with the known coordinates.  Candidate scores
    are posterior-averaged and detached: observability may route supervision,
    but the hidden operator cannot move merely to increase its own gate.
    """
    rx_coords = model.rx_coord_table[pair_ids]
    q_vectors = F.normalize(
        model._projection_vectors(
            output.positions, output.orientations, rx_coords
        ),
        dim=-1,
        eps=1e-6,
    )
    scores = []
    num_links = pair_ids.shape[1]
    for held_out in range(num_links):
        mask = torch.ones(
            pair_ids.shape[0], num_links,
            device=q_vectors.device, dtype=q_vectors.dtype,
        )
        mask[:, held_out] = 0.0
        gram = torch.einsum(
            "bn,bhnc,bhnd->bhcd", mask, q_vectors, q_vectors
        )
        trace = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        determinant = torch.linalg.det(gram.float()).to(q_vectors.dtype)
        candidate_score = (
            4.0 * determinant / trace.square().clamp_min(1e-8)
        ).clamp(0.0, 1.0)
        score = (
            output.operator_weights.detach() * candidate_score.detach()
        ).sum(dim=1)
        scores.append(score)
    return torch.stack(scores, dim=1)


def solution_set_projection_consistency(
    full: POMOutput,
    folds: list[POMOutput],
    config: dict,
) -> torch.Tensor:
    """Match full and LOO inverse *sets* on their shared observations.

    A finite-link inverse is generally set-valued.  Requiring the full-link
    and N-1 inversions to select the same latent atom/operator slot would fix
    an arbitrary gauge, while predicting the held-out link with one point
    estimate would invent information that the retained views may not
    identify.  SC therefore asks only whether the two candidate sets contain
    a compatible pair after projection onto links observed by both paths.

    The pairwise cost is signed EMD (CDF-L1) on the rendered Doppler measures.
    A normalized soft minimum implements finite-particle set intersection and
    is invariant to permutations of either operator set.
    """
    if not folds:
        return full.log_probs.new_zeros(())
    temperature = max(
        float(config.get("pom_solution_set_consistency_temperature", 0.01)),
        1e-6,
    )
    full_cdf = full.predicted_dfs.cumsum(dim=-1)
    num_links = full_cdf.shape[2]
    losses = []
    for held_out, fold in enumerate(folds):
        if fold.predicted_dfs.shape[2] != num_links:
            raise ValueError(
                "Full and LOO predictions must use the same receiver index set."
            )
        fold_cdf = fold.predicted_dfs.cumsum(dim=-1)
        # [B, H_full, H_fold, N, T, F].  Operator identities are deliberately
        # not aligned: only their observable projected measures are compared.
        difference = (
            full_cdf[:, :, None] - fold_cdf[:, None, :]
        ).abs()
        common = torch.ones(
            num_links,
            device=difference.device,
            dtype=difference.dtype,
        )
        common[held_out] = 0.0
        common_count = common.sum().clamp_min(1.0)
        pairwise = (
            difference
            * common.view(1, 1, 1, num_links, 1, 1)
        ).sum(dim=(-1, -2, -3))
        pairwise = pairwise / (
            common_count * difference.shape[-2] * difference.shape[-1]
        )
        pair_count = pairwise.shape[1] * pairwise.shape[2]
        overlap = -temperature * (
            torch.logsumexp(
                -pairwise.flatten(start_dim=1) / temperature,
                dim=1,
            )
            - math.log(pair_count)
        )
        losses.append(overlap.mean())
    return torch.stack(losses).mean()


def time_reversal_projection_equivariance_loss(
    forward: POMOutput,
    reversed_forward: POMOutput,
    *,
    sinkhorn_temperature: float = 0.02,
    sinkhorn_iterations: int = 12,
) -> torch.Tensor:
    """Wasserstein set distance under the exact time-reversal action.

    For a fixed bistatic geometry, reversing a motion sequence maps its
    signed projected measure according to

        P_q[M^R]_t(f) = P_q[M]_{T-1-t}(-f).

    The hidden user-state/operator is only partially identified, so its H
    hypotheses are an empirical *set*, not ordered semantic slots.  We
    therefore compare the forward and reversed sets with a small uniform
    optimal-transport problem.  The pairwise ground metric is signed 1-D W1
    (CDF-L1) over every synchronized receiver and time step.  The transport
    plan is solved from detached costs and treated as the variable-projection
    nuisance optimum by the envelope theorem; no learned gate, label, DFS
    target, or target-domain metadata enters this loss.
    """
    forward_prediction = forward.predicted_dfs.float()
    reverse_prediction = reversed_forward.predicted_dfs.float()
    if forward_prediction.shape != reverse_prediction.shape:
        raise ValueError(
            "Time-reversal equivariance requires matching physical sets, got "
            f"{tuple(forward_prediction.shape)} and "
            f"{tuple(reverse_prediction.shape)}."
        )
    # Bring the prediction inferred from the reversed measurement back to
    # the original time/frequency orientation before comparing the two sets.
    reverse_in_forward_frame = reverse_prediction.flip(dims=(-2, -1))
    forward_cdf = forward_prediction.cumsum(dim=-1)
    reverse_cdf = reverse_in_forward_frame.cumsum(dim=-1)
    # B x H_forward x H_reverse.  Average only physical observation axes.
    pairwise_w1 = (
        forward_cdf[:, :, None] - reverse_cdf[:, None, :]
    ).abs().mean(dim=(-1, -2, -3))

    hypotheses = pairwise_w1.shape[-1]
    if hypotheses < 1 or pairwise_w1.shape[-2] != hypotheses:
        raise ValueError("Time-reversal physical sets must be non-empty and square.")
    temperature = max(float(sinkhorn_temperature), 1e-6)
    iterations = max(int(sinkhorn_iterations), 1)
    with torch.no_grad():
        # Uniform empirical measures over mutually exclusive hidden physical
        # explanations.  Log-domain Sinkhorn avoids underflow at small
        # temperatures and is O(H^2), with H=4 in the current model.
        log_kernel = -pairwise_w1.detach() / temperature
        log_mass = -math.log(float(hypotheses))
        log_u = torch.zeros_like(log_kernel[..., 0])
        log_v = torch.zeros_like(log_kernel[..., 0])
        for _ in range(iterations):
            log_u = log_mass - torch.logsumexp(
                log_kernel + log_v.unsqueeze(-2), dim=-1
            )
            log_v = log_mass - torch.logsumexp(
                log_kernel + log_u.unsqueeze(-1), dim=-2
            )
        plan = torch.exp(
            log_kernel + log_u.unsqueeze(-1) + log_v.unsqueeze(-2)
        )
    return torch.sum(plan * pairwise_w1, dim=(-1, -2)).mean()


def m6_time_reversal_moment_equivariance_loss(
    forward: POMOutput,
    reversed_forward: POMOutput,
    *,
    speed_scale_m_s: float,
    sinkhorn_temperature: float = 0.02,
    sinkhorn_iterations: int = 12,
    quotient_positive_scale: bool = False,
) -> torch.Tensor:
    """Exact Z2 action on the M6 mass-bound central-moment quotient.

    The previous time-reversal experiment compared rendered DFS mixtures.
    That admits an uninformative fixed point concentrated around zero
    Doppler.  M6 already exposes the physically meaningful finite velocity
    measure used by its classifier, so the correct first-principles test is
    applied directly to its permutation-invariant central moments:

      a -> a, mean -> -mean, covariance -> covariance,
      third central moment -> -third central moment.

    Hidden operators are an unordered empirical solution set.  There are
    exactly four hypotheses in M6, so the slot gauge is removed with the
    exact minimum over all 4! global permutations.  This has an exact zero
    for a valid Z2 action (unlike entropically regularized Sinkhorn), while
    remaining negligible relative to the two signal-encoder forwards.  No
    label, measured DFS target, target-domain metadata, or learned posterior
    enters the loss.
    """

    def coordinates(output: POMOutput) -> torch.Tensor:
        if output.motion_activity is None:
            raise ValueError(
                "M6 moment time reversal requires motion_activity."
            )
        weights = output.motion_weights.float()
        velocities = output.motion_velocities.float()
        if weights.shape[-1] != 2 or velocities.shape[-2] != 2:
            raise ValueError(
                "M6 moment time reversal requires exactly two supports."
            )
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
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
        activity = output.motion_activity.float()
        if activity.ndim == weights.ndim:
            activity = activity.squeeze(-1)
        mass = activity.unsqueeze(-1)
        return torch.cat(
            (mass, mass * mean, mass * covariance, mass * third), dim=-1
        )

    forward_moments = coordinates(forward)
    reverse_moments = coordinates(reversed_forward)
    if forward_moments.shape != reverse_moments.shape:
        raise ValueError(
            "M6 time-reversal moment sets must have matching shapes, got "
            f"{tuple(forward_moments.shape)} and "
            f"{tuple(reverse_moments.shape)}."
        )
    # Coordinates are [a, mean_x, mean_y, C_xx, C_xy, C_yy,
    # T_xxx, T_xxy, T_xyy, T_yyy].  Odd velocity moments change sign.
    parity = forward_moments.new_tensor(
        (1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
    )
    reverse_in_forward_frame = reverse_moments.flip(dims=(-2,)) * parity
    forward_pairs = forward_moments[:, :, None]
    reverse_pairs = reverse_in_forward_frame[:, None, :]
    squared_error = (forward_pairs - reverse_pairs).square()
    if quotient_positive_scale:
        # Path gain, execution amplitude and the arbitrary latent speed gauge
        # can jointly rescale each moment order.  Compare each order on the
        # positive-scale quotient, otherwise absolute MSE is reduced simply
        # by contracting all motion.  The denominator remains differentiable:
        # a common non-zero rescaling therefore has exactly zero derivative.
        group_slices = (slice(0, 1), slice(1, 3), slice(3, 6), slice(6, 10))
        group_costs = []
        for group in group_slices:
            numerator = squared_error[..., group].mean(dim=(-1, -2))
            energy = 0.5 * (
                forward_pairs[..., group].square()
                + reverse_pairs[..., group].square()
            ).mean(dim=(-1, -2))
            group_costs.append(
                torch.where(
                    energy > 1e-12,
                    numerator / energy,
                    numerator,
                )
            )
        pairwise = torch.stack(group_costs, dim=-1).mean(dim=-1)
    else:
        pairwise = squared_error.mean(dim=(-1, -2))

    hypotheses = pairwise.shape[-1]
    if hypotheses < 1 or pairwise.shape[-2] != hypotheses:
        raise ValueError("M6 time-reversal solution sets must be square.")
    del sinkhorn_temperature, sinkhorn_iterations  # backward-compatible API
    row = torch.arange(hypotheses, device=pairwise.device)
    assignment_costs = torch.stack(
        [
            pairwise[:, row, torch.as_tensor(p, device=pairwise.device)].mean(
                dim=-1
            )
            for p in itertools.permutations(range(hypotheses))
        ],
        dim=-1,
    )
    return assignment_costs.min(dim=-1).values.mean()


def side_effect_free_auxiliary_forward(model, *args, **kwargs) -> POMOutput:
    """Run a differentiable counterfactual without advancing train state.

    The auxiliary view must contribute gradients, but it must not silently
    alter BatchNorm running statistics or the dropout RNG stream seen by the
    next optimization step.  Autograd retains the sampled masks and batch
    activations, so the mutable state can be restored directly after forward.
    """
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    batch_norm_tracking = [
        (module, bool(module.track_running_stats))
        for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    # In train mode this selects the current batch statistics while passing
    # no running buffers into batch_norm, so neither values nor autograd
    # version counters are mutated.
    for module, _ in batch_norm_tracking:
        module.track_running_stats = False
    try:
        return model.forward_with_aux(*args, **kwargs)
    finally:
        for module, tracked in batch_norm_tracking:
            module.track_running_stats = tracked
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)


def time_reversal_observation_order_loss(
    forward: POMOutput,
    target_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
) -> torch.Tensor:
    """Identify the equivariant solution with a group-contrastive ordering.

    Equivariance alone admits fixed points such as zero/symmetric Doppler.
    For the same measured sample, a valid physical explanation must not fit
    the time-reversed, sign-reversed counterfactual better than the original:

        E(M, D) <= E(M, T D).

    ``D`` and ``T D`` contain exactly the same static background, noise mass
    and marginal amplitudes.  Their only systematic difference is signed
    temporal motion order.  A zero-margin hinge gives no gradient to truly
    static or reversal-symmetric observations, while a violated ordering
    receives an observation anchor.  The counterfactual energy is detached,
    so the network cannot win by making the deliberately wrong observation
    harder to explain.  Hidden operators are marginalized with a fixed
    uniform soft minimum, not a learned posterior.
    """
    predicted = forward.predicted_dfs.float()
    target = target_dfs.float()
    if target.ndim != 4 or predicted.shape[0] != target.shape[0]:
        raise ValueError(
            "Time-reversal ordering expects predicted (B,H,N,T,F) and "
            f"target (B,N,T,F), got {tuple(predicted.shape)} and "
            f"{tuple(target.shape)}."
        )
    predicted_cdf = predicted.cumsum(dim=-1)
    target_cdf = target.cumsum(dim=-1).unsqueeze(1)
    reversed_target_cdf = target.flip(dims=(-2, -1)).cumsum(
        dim=-1
    ).unsqueeze(1)
    true_per_link = (predicted_cdf - target_cdf).abs().mean(dim=(-1, -2))
    reversed_per_link = (
        predicted_cdf - reversed_target_cdf
    ).abs().mean(dim=(-1, -2))
    active = link_mask.float().unsqueeze(1)
    normalizer = active.sum(dim=-1).clamp_min(1.0)
    true_error = (true_per_link * active).sum(dim=-1) / normalizer
    reversed_error = (
        reversed_per_link * active
    ).sum(dim=-1) / normalizer
    temperature = max(float(hypothesis_temperature), 1e-6)
    count = float(predicted.shape[1])
    true_energy = -temperature * (
        torch.logsumexp(-true_error / temperature, dim=1)
        - math.log(count)
    )
    reversed_energy = -temperature * (
        torch.logsumexp(-reversed_error / temperature, dim=1)
        - math.log(count)
    )
    return F.relu(true_energy - reversed_energy.detach()).mean()


def stationary_nuisance_quotient_moment_loss(
    predicted_dfs: torch.Tensor,
    target_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
) -> torch.Tensor:
    """Identify motion without fitting the full noisy DFS image.

    We use the partial-observation model

        D[n,t] = (1-rho[n]) C[n] + rho[n] P_q[n](M[t]) + noise,

    where ``C`` is a time-stationary per-link background and ``rho`` is one
    unknown event-level visibility in ``[0, 1]``.  Temporal centering removes
    the moments of ``C``.  The signed first frequency moment retains motion
    direction; the second moment remains non-zero for simultaneous opposite
    motion such as a clap.  If ``x`` is the clean rendered signature and
    ``y`` the observed signature, the model implies ``x = alpha*y`` with the
    nuisance inverse visibility ``alpha >= 1``.  We eliminate alpha in closed
    form (variable projection) once per event, link and hidden operator.

    Unlike per-time visibility profiling, this quotient cannot explain an
    arbitrary trajectory: the same scalar must account jointly for both
    moment orders over the complete sequence.  Unlike full-DFS matching, a
    stationary zero-frequency background is annihilated before comparison.
    """
    predicted = predicted_dfs.float()
    target = target_dfs.float()
    if predicted.ndim != 5 or target.ndim != 4:
        raise ValueError(
            "Stationary-nuisance moments expect predicted (B,H,N,T,F) and "
            f"target (B,N,T,F), got {tuple(predicted.shape)} and "
            f"{tuple(target.shape)}."
        )
    if predicted.shape[0] != target.shape[0] or predicted.shape[2:] != target.shape[1:]:
        raise ValueError("Predicted and target DFS observation axes must match.")
    frequencies = torch.linspace(
        -1.0,
        1.0,
        predicted.shape[-1],
        device=predicted.device,
        dtype=predicted.dtype,
    )
    predicted = predicted / predicted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    basis = torch.stack((frequencies, frequencies.square()), dim=-1)
    predicted_moments = torch.einsum("bhntf,fr->bhntr", predicted, basis)
    target_moments = torch.einsum("bntf,fr->bntr", target, basis)
    predicted_centered = predicted_moments - predicted_moments.mean(
        dim=-2, keepdim=True
    )
    target_centered = target_moments - target_moments.mean(
        dim=-2, keepdim=True
    )
    observed = target_centered.unsqueeze(1)
    # Profile the *single* inverse visibility shared by the two moments and
    # all time steps.  Detaching is the envelope-theorem gradient of the
    # inner constrained least-squares optimum.
    numerator = torch.sum(predicted_centered * observed, dim=(-1, -2))
    denominator = torch.sum(observed.square(), dim=(-1, -2)).clamp_min(1e-8)
    inverse_visibility = (numerator / denominator).clamp_min(1.0).detach()
    residual = predicted_centered - inverse_visibility[..., None, None] * observed
    residual_energy = torch.sum(residual.square(), dim=(-1, -2))
    reference_energy = (
        torch.sum(predicted_centered.square(), dim=(-1, -2))
        + inverse_visibility.square() * denominator
    ).clamp_min(1e-8)
    per_link = residual_energy / reference_energy
    active = link_mask.float().unsqueeze(1)
    per_hypothesis = (per_link * active).sum(dim=-1) / active.sum(
        dim=-1
    ).clamp_min(1.0)
    temperature = max(float(hypothesis_temperature), 1e-6)
    count = float(predicted.shape[1])
    return (
        -temperature
        * (
            torch.logsumexp(-per_hypothesis / temperature, dim=1)
            - math.log(count)
        )
    ).mean()


def observable_moment_ray_quotient_loss(
    predicted_dfs: torch.Tensor,
    target_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
    moment_order: int = 2,
) -> torch.Tensor:
    """Compare only the visibility-invariant ray of observable moments.

    Normalized WiFi DFS has a time-varying dynamic visibility because body
    reflectivity and multipath change during a gesture.  With background
    concentrated at zero Doppler, the first two non-constant moments obey

        y[n,t] = rho[n,t] x[n,t],  0 <= rho[n,t] <= 1,

    where ``x=(mu1,...,muR)`` is the clean projected motion and ``y`` is the
    measured witness.  Thus the identifiable object is a ray in the cone
    R x R_+, not its magnitude.  We analytically profile one positive inverse
    visibility per link and time, shared by every moment order.  Moment energy
    is the continuous evidence weight: a zero/near-zero projected witness
    contributes no arbitrary rest decision, exactly preserving the physical
    ambiguity between true rest and tangent motion.

    With two dynamic supports plus the known zero-speed state, orders one
    through four are the minimal generic Prony-complete witness: their Hankel
    recurrence identifies both projected supports and their weights up to
    permutation and the common visibility.  ``mu2`` retains bidirectional
    motion when ``mu1`` cancels.  This is substantially narrower than
    profiling arbitrary DFS-bin or atom-component weights.
    """
    predicted = predicted_dfs.float()
    target = target_dfs.float()
    if predicted.ndim != 5 or target.ndim != 4:
        raise ValueError(
            "Moment-ray quotient expects predicted (B,H,N,T,F) and target "
            f"(B,N,T,F), got {tuple(predicted.shape)} and {tuple(target.shape)}."
        )
    if predicted.shape[0] != target.shape[0] or predicted.shape[2:] != target.shape[1:]:
        raise ValueError("Predicted and target DFS observation axes must match.")
    order = int(moment_order)
    if order < 2:
        raise ValueError("The observable moment ray requires order >= 2.")
    frequencies = torch.linspace(
        -1.0,
        1.0,
        predicted.shape[-1],
        device=predicted.device,
        dtype=predicted.dtype,
    )
    predicted = predicted / predicted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    basis = torch.stack(
        [frequencies.pow(power) for power in range(1, order + 1)], dim=-1
    )
    predicted_moments = torch.einsum("bhntf,fr->bhntr", predicted, basis)
    target_moments = torch.einsum("bntf,fr->bntr", target, basis).unsqueeze(1)

    observed_energy = torch.sum(target_moments.square(), dim=-1)
    numerator = torch.sum(predicted_moments * target_moments, dim=-1)
    inverse_visibility = (
        numerator / observed_energy.clamp_min(1e-8)
    ).clamp_min(1.0).detach()
    residual = (
        predicted_moments
        - inverse_visibility.unsqueeze(-1) * target_moments
    )
    residual_energy = torch.sum(residual.square(), dim=-1)
    reference_energy = (
        torch.sum(predicted_moments.square(), dim=-1)
        + inverse_visibility.square() * observed_energy
    ).clamp_min(1e-8)
    normalized_residual = residual_energy / reference_energy
    # No hand threshold: the squared norm is the information carried by the
    # observable moments.  Weak links/times remain an unresolved fiber.
    evidence = observed_energy
    active = link_mask.float().unsqueeze(1).unsqueeze(-1)
    weighted_evidence = evidence * active
    per_hypothesis = (
        normalized_residual * weighted_evidence
    ).sum(dim=(-1, -2)) / weighted_evidence.sum(dim=(-1, -2)).clamp_min(1e-8)
    temperature = max(float(hypothesis_temperature), 1e-6)
    count = float(predicted.shape[1])
    return (
        -temperature
        * (
            torch.logsumexp(-per_hypothesis / temperature, dim=1)
            - math.log(count)
        )
    ).mean()


def _relative_projection_relation_energy(
    predicted_dfs: torch.Tensor,
    target_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    moment_order: int = 2,
) -> torch.Tensor:
    """Return per-sample/per-hypothesis relative projection energies."""
    predicted = predicted_dfs.float()
    target = target_dfs.float()
    if predicted.ndim != 5 or target.ndim != 4:
        raise ValueError(
            "Relative projection relations expect predicted (B,H,N,T,F) "
            f"and target (B,N,T,F), got {tuple(predicted.shape)} and "
            f"{tuple(target.shape)}."
        )
    if predicted.shape[0] != target.shape[0] or predicted.shape[2:] != target.shape[1:]:
        raise ValueError("Predicted and target DFS observation axes must match.")
    if link_mask.shape != (predicted.shape[0], predicted.shape[2]):
        raise ValueError("link_mask must match batch and link axes.")
    order = int(moment_order)
    if order < 2:
        raise ValueError("Relative projection relations require order >= 2.")

    predicted = predicted / predicted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = torch.linspace(
        -1.0,
        1.0,
        predicted.shape[-1],
        device=predicted.device,
        dtype=predicted.dtype,
    )
    basis = torch.stack(
        [frequencies.pow(power) for power in range(1, order + 1)], dim=-1
    )
    predicted_moments = torch.einsum("bhntf,fr->bhntr", predicted, basis)
    target_moments = torch.einsum("bntf,fr->bntr", target, basis)

    def normalized_tracks(moment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centered = moment - moment.mean(dim=-2, keepdim=True)
        rms = centered.square().mean(dim=-2).clamp_min(1e-12).sqrt()
        unit = torch.where(
            rms.unsqueeze(-2) > 1e-6,
            centered / rms.unsqueeze(-2).clamp_min(1e-6),
            torch.zeros_like(centered),
        )
        return unit, rms

    predicted_unit, _ = normalized_tracks(predicted_moments)
    target_unit, target_rms = normalized_tracks(target_moments)
    num_links = predicted.shape[2]
    if num_links < 2:
        return predicted.new_zeros(predicted.shape[:2])
    pair_indices = torch.triu_indices(
        num_links, num_links, offset=1, device=predicted.device
    )
    left, right = pair_indices[0], pair_indices[1]
    predicted_relation = (
        predicted_unit[:, :, left] - predicted_unit[:, :, right]
    )
    target_relation = target_unit[:, left] - target_unit[:, right]
    relation_error = (
        predicted_relation - target_relation.unsqueeze(1)
    ).square().mean(dim=-2)

    evidence = (
        target_rms[:, left] * target_rms[:, right]
    ).clamp_min(0.0).sqrt().detach()
    active_pair = (
        link_mask[:, left].float() * link_mask[:, right].float()
    ).unsqueeze(-1)
    weighted = relation_error * evidence.unsqueeze(1) * active_pair.unsqueeze(1)
    normalizer = (
        active_pair.sum(dim=(-1, -2)).clamp_min(1.0) * float(order)
    )
    return weighted.sum(dim=(-1, -2)) / normalizer.unsqueeze(1)


def _uniform_hypothesis_softmin(
    energy: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    temperature = max(float(temperature), 1e-6)
    count = float(energy.shape[1])
    return -temperature * (
        torch.logsumexp(-energy / temperature, dim=1) - math.log(count)
    )


def geometry_response_relation_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.05,
    minimum_links: int = 3,
    signed_weight: float = 1.0,
    scale_weight: float = 0.5,
    transition_weight: float = 0.5,
    common_motion_weight: float = 1.0,
) -> torch.Tensor:
    """Constrain one equivalent motion by cross-Rx physical responses.

    This is intentionally coarser than DFS reconstruction.  Known geometry
    analytically projects the same finite planar measure into each receiver;
    the loss checks signed response, relative scale, synchronized transitions,
    and one common-motion witness.  The last coordinate prevents the quotient
    over receiver pairs from accepting the all-zero motion shortcut.
    """

    if pair_ids.shape[1] < int(minimum_links):
        return output.log_probs.sum() * 0.0
    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    if weights is None or velocities is None:
        raise ValueError("Geometry response physics requires motion atoms.")
    velocities = model.geometry_response_gauge_velocities(velocities)
    receiver_coordinates = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions,
        output.orientations,
        receiver_coordinates,
    )
    predicted = response_from_atoms(q_vectors, weights, velocities)
    observed = response_from_dfs(target_dfs)
    per_hypothesis, components = pairwise_response_energy(
        predicted,
        observed,
        link_mask,
        signed_weight=signed_weight,
        scale_weight=scale_weight,
        transition_weight=transition_weight,
        common_motion_weight=common_motion_weight,
    )
    model.last_geometry_response_signed = components["signed"].mean().detach()
    model.last_geometry_response_scale = components["scale"].mean().detach()
    model.last_geometry_response_transition = (
        components["transition"].mean().detach()
    )
    model.last_geometry_response_common = (
        components["common_motion"].mean().detach()
    )
    model.last_geometry_response_gauge_angle = (
        model.geometry_response_gauge_angle.detach()
        if model.geometry_response_gauge_angle is not None
        else per_hypothesis.new_zeros(())
    )
    return _uniform_hypothesis_softmin(
        per_hypothesis,
        hypothesis_temperature,
    ).mean()


def geometry_response_counterfactual_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.05,
    certificate_temperature: float = 0.10,
    signed_weight: float = 1.0,
    scale_weight: float = 0.5,
    common_motion_weight: float = 1.0,
) -> torch.Tensor:
    """Causal geometry certificate for an equivalent motion measure.

    This objective does not reconstruct a trajectory or a DFS image.  It asks
    one falsifiable question: does the same K3 measure explain synchronized
    inter-Rx response relations better under the true receiver assignment
    than under a coordinate permutation?  Signal, atoms and every hidden-user
    proposal are shared.  Only known geometry is intervened on.

    The physical coordinates are deliberately minimal: signed projected
    direction, relative projected scale, and one common-motion witness that
    removes the all-zero quotient shortcut.  An explicit temporal-difference
    term and a learned chart gauge are excluded because the signed tracks
    already retain order and the frozen audit found the gauge redundant.
    """

    if pair_ids.shape[1] < 2:
        return output.log_probs.sum() * 0.0
    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    if weights is None or velocities is None:
        raise ValueError("Geometry certificate requires motion atoms.")

    receiver_coordinates = model.rx_coord_table[pair_ids]
    counterfactual_coordinates = receiver_coordinates.roll(shifts=1, dims=1)
    # Hidden user state is a nuisance orbit, not a coordinate that this loss is
    # allowed to move to make its own certificate easy.  The certificate
    # shapes the equivalent motion measure through a fixed operator orbit.
    positions = output.positions.detach()
    orientations = output.orientations.detach()
    correct_q = model._projection_vectors(
        positions, orientations, receiver_coordinates
    ).detach()
    counterfactual_q = model._projection_vectors(
        positions, orientations, counterfactual_coordinates
    ).detach()

    observed = response_from_dfs(target_dfs)

    def response_energy(q_vectors: torch.Tensor) -> torch.Tensor:
        predicted = response_from_atoms(q_vectors, weights, velocities)
        per_hypothesis, _ = pairwise_response_energy(
            predicted,
            observed,
            link_mask,
            signed_weight=signed_weight,
            scale_weight=scale_weight,
            transition_weight=0.0,
            common_motion_weight=common_motion_weight,
        )
        return _uniform_hypothesis_softmin(
            per_hypothesis, hypothesis_temperature
        )

    correct_energy = response_energy(correct_q)
    counterfactual_energy = response_energy(counterfactual_q)

    active = link_mask[:, None, :, None].float()
    separation_numerator = (
        (correct_q - counterfactual_q).square() * active
    ).sum(dim=(-1, -2))
    separation_denominator = (
        (correct_q.square() + counterfactual_q.square()) * active
    ).sum(dim=(-1, -2)).clamp_min(1e-6)
    # A counterfactual is authoritative if the receiver intervention genuinely
    # changes the bistatic rows.  Average over the same nuisance orbit that is
    # marginalized in the response likelihood.
    geometry_separation = (
        separation_numerator / separation_denominator
    ).mean(dim=1).clamp(0.0, 1.0)
    loss, diagnostics = counterfactual_geometry_certificate(
        correct_energy,
        counterfactual_energy,
        geometry_separation,
        temperature=certificate_temperature,
    )
    model.last_geometry_counterfactual_correct = diagnostics["correct"]
    model.last_geometry_counterfactual_wrong = diagnostics["counterfactual"]
    model.last_geometry_counterfactual_win_rate = diagnostics["win_rate"]
    model.last_geometry_counterfactual_authority = diagnostics["authority"]
    return loss


def projection_quotient_subspace_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.05,
    ridge: float = 0.02,
) -> torch.Tensor:
    """Match only the observable temporal quotient of one K3 measure.

    The same first/raw-second moment chart is projected analytically to every
    synchronized link.  Physics compares its temporal row space with the row
    space supplied by DFS moments.  Hence arbitrary invertible mixing by
    layout, user rotation and positive per-link gain is quotiented, while a
    rank-deficient layout constrains only what it can observe.
    """

    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    if weights is None or velocities is None:
        raise ValueError("Projection quotient requires K3 motion atoms.")
    receiver_coordinates = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions.detach(),
        output.orientations.detach(),
        receiver_coordinates,
    ).detach()
    predicted_tracks, _ = projected_atom_moment_tracks(
        q_vectors, weights, velocities
    )
    observed_tracks, observed_raw_energy = observed_moment_tracks(target_dfs)
    active_rows = torch.cat((link_mask, link_mask), dim=1).float()
    predicted_tracks = predicted_tracks * active_rows[:, None, :, None]
    observed_tracks = observed_tracks * active_rows[:, :, None]
    per_hypothesis, diagnostics = projection_quotient_subspace_energy(
        predicted_tracks,
        observed_tracks,
        ridge=ridge,
    )
    model.last_projection_quotient_observed_rank = (
        diagnostics.observed_rank.mean().detach()
    )
    model.last_projection_quotient_predicted_rank = (
        diagnostics.predicted_rank.mean().detach()
    )
    model.last_projection_quotient_observed_energy = (
        observed_raw_energy.mean().detach()
    )
    return _uniform_hypothesis_softmin(
        per_hypothesis, hypothesis_temperature
    ).mean()


def so2_motion_orbit_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.05,
    ridge: float = 0.05,
    evidence_floor: float = 2.5e-4,
) -> torch.Tensor:
    """Match the rank-honest, global-yaw-invariant temporal motion metric."""

    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    if weights is None or velocities is None:
        raise ValueError("SO(2) motion orbit requires K3 motion atoms.")
    mass = weights.float().clamp_min(0.0)
    mass = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mean_velocity = torch.sum(mass.unsqueeze(-1) * velocities.float(), dim=-2)
    receiver_coordinates = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions.detach(),
        output.orientations.detach(),
        receiver_coordinates,
    ).detach()
    per_hypothesis, diagnostics = so2_motion_orbit_energy(
        q_vectors,
        mean_velocity,
        signed_doppler_mean(target_dfs),
        link_mask,
        ridge=ridge,
        evidence_floor=evidence_floor,
    )
    model.last_so2_motion_orbit_rank = diagnostics.effective_rank.mean().detach()
    model.last_so2_motion_orbit_authority = diagnostics.authority.mean().detach()
    return _uniform_hypothesis_softmin(
        per_hypothesis, hypothesis_temperature
    ).mean()


def relative_projection_relation_loss(
    predicted_dfs: torch.Tensor,
    target_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    moment_order: int = 2,
    hypothesis_temperature: float = 0.02,
) -> torch.Tensor:
    """Match the geometry-induced *relations* between synchronized links.

    Absolute WiFi DFS is a poor physical target: every receiver contains a
    large stationary component, unknown positive visibility and link-specific
    multipath.  The same motion is nevertheless observed synchronously by all
    links.  For signed Doppler moments ``m[n,t,r]`` we therefore quotient the
    nuisance group before comparing physics:

      1. temporal centering removes a stationary per-link background;
      2. row normalization removes a positive per-link dynamic scale;
      3. pairwise link differences remove a common synchronized component.

    The resulting relation

        Delta[i,j,r] = normalize(m[i,:,r]) - normalize(m[j,:,r])

    is predicted analytically by projecting the same finite motion measure to
    each known bistatic view.  It retains Doppler sign, temporal order and the
    even second moment needed for simultaneous opposite motion, but it never
    asks the latent to reproduce a noisy DFS image.  A zero-Doppler collapse
    cannot match a non-zero observed relation.  Weak observed moment tracks
    contribute continuously less evidence; no hand-crafted rest threshold is
    introduced.

    Hidden user/operator hypotheses are marginalized with a uniform mixture
    likelihood.  Thus the loss requires that the inverse set contain a valid
    geometric explanation without letting a learned posterior hide a bad one.
    """
    per_hypothesis = _relative_projection_relation_energy(
        predicted_dfs,
        target_dfs,
        link_mask,
        moment_order=moment_order,
    )
    return _uniform_hypothesis_softmin(
        per_hypothesis, hypothesis_temperature
    ).mean()


def direct_observable_velocity_energy(
    q_vectors: torch.Tensor,
    mean_velocity: torch.Tensor,
    observed: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    evidence_floor: float = 2.5e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-hypothesis energy and per-sample observation authority."""
    predicted = torch.einsum(
        "bhnc,bhtc->bhnt", q_vectors.float(), mean_velocity.float()
    )
    observed = observed.float()
    active = link_mask.float().unsqueeze(-1)
    active_count = (
        active.sum(dim=(-1, -2)) * float(observed.shape[-1])
    ).clamp_min(1.0)
    observed_energy = (
        observed.square() * active
    ).sum(dim=(-1, -2)) / active_count
    predicted_energy = (
        predicted.square() * active.unsqueeze(1)
    ).sum(dim=(-1, -2)) / active_count.unsqueeze(1)
    observed_unit = observed / observed_energy.sqrt().clamp_min(1e-6)[
        :, None, None
    ]
    predicted_unit = predicted / predicted_energy.sqrt().clamp_min(
        1e-6
    )[:, :, None, None]
    residual = predicted_unit - observed_unit.unsqueeze(1)
    per_hypothesis = (
        residual.square() * active.unsqueeze(1)
    ).sum(dim=(-1, -2)) / active_count.unsqueeze(1)
    authority = observed_energy / (
        observed_energy + max(float(evidence_floor), 1e-8)
    )
    return per_hypothesis, authority


def direct_relative_velocity_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
    evidence_floor: float = 2.5e-4,
    gradient_target: str = "motion",
) -> torch.Tensor:
    """Constrain only the first-principles observable velocity law.

    For synchronized links observing the same planar finite motion measure,

        d_i(t) = q_i^T mu(t) + noise,

    where ``mu`` is the activity-weighted mean velocity.  Zero-frequency
    stationary energy contributes exactly zero to the signed first moment, so
    subtracting receiver pairs is unnecessary and would reduce a two-link
    system to rank at most one.  A single global scale quotient absorbs the
    unknown Doppler calibration while retaining relative scale across
    receivers.  Unlike the older relation loss, no DFS renderer, second
    moment, per-link normalization, or learned reporter is involved.  Hence
    gradients lie exactly in row(Q), and null(Q) remains unconstrained.
    """

    weights = output.motion_weights
    velocities = output.motion_velocities
    if weights is None or velocities is None:
        raise ValueError("Direct relative velocity requires motion atoms.")
    if pair_ids.ndim != 2 or link_mask.shape != pair_ids.shape:
        raise ValueError("pair_ids and link_mask must have shape (B,N).")
    if pair_ids.shape[1] < 2:
        return output.log_probs.sum() * 0.0

    probability = weights.float().clamp_min(0.0)
    probability = probability / probability.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    mean_velocity = torch.sum(
        probability.unsqueeze(-1) * velocities.float(), dim=-2
    )
    if output.latent_motion_activity is not None:
        mean_velocity = (
            output.latent_motion_activity.float().unsqueeze(-1)
            * mean_velocity
        )

    target = str(gradient_target).strip().lower()
    if target not in {"motion", "operator", "joint"}:
        raise ValueError(
            "gradient_target must be 'motion', 'operator', or 'joint'."
        )
    if target == "operator":
        mean_velocity = mean_velocity.detach()

    receiver_coordinates = model.rx_coord_table[pair_ids]
    positions = output.positions
    orientations = output.orientations
    if target == "motion":
        positions = positions.detach()
        orientations = orientations.detach()
    q = model._projection_vectors(
        positions,
        orientations,
        receiver_coordinates,
    ).float()
    observed = signed_doppler_mean(target_dfs).float()
    per_hypothesis, authority = direct_observable_velocity_energy(
        q,
        mean_velocity,
        observed,
        link_mask,
        evidence_floor=evidence_floor,
    )

    # When all signed reports are weak, the observation does not
    # distinguish rest from a common/tangential null-space motion.  It must
    # therefore carry vanishing authority rather than force a zero solution.
    return (
        authority
        * _uniform_hypothesis_softmin(
            per_hypothesis, hypothesis_temperature
        )
    ).mean()


def relative_projection_geometry_order_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    moment_order: int = 2,
    hypothesis_temperature: float = 0.02,
) -> torch.Tensor:
    """Falsify a motion explanation with a receiver-identity counterfactual.

    A noisy DFS need not be close to an ideal renderer.  Physics only requires
    that the same latent measure explain synchronized relative observations
    *better under the true receiver assignment* than after permuting receiver
    coordinates.  Both branches share signal, atoms, hidden user state and
    noise.  Only known geometry changes, so common model mismatch cancels.

    The wrong-geometry energy is detached: optimization may improve the true
    explanation but cannot win by deliberately making the counterfactual bad.
    A dimensionless energy ratio removes arbitrary DFS confidence scale.  A
    zero-motion explanation produces equal energies and receives a non-zero
    logistic ranking loss rather than an easy minimum.
    """
    if pair_ids.shape[1] < 2:
        return output.log_probs.sum() * 0.0
    weights = (
        output.projection_motion_weights
        if output.projection_motion_weights is not None
        else output.motion_weights
    )
    velocities = (
        output.projection_motion_velocities
        if output.projection_motion_velocities is not None
        else output.motion_velocities
    )
    rx = model.rx_coord_table[pair_ids]
    # Cyclic identity permutation preserves the receiver set and all signal
    # statistics.  It changes only which geometric view is assigned to which
    # synchronized observation; for N=2 this is the exact swap.
    counterfactual_rx = rx.roll(shifts=1, dims=1)
    correct_q = model._projection_vectors(
        output.positions.detach(), output.orientations.detach(), rx
    ).detach()
    counterfactual_q = model._projection_vectors(
        output.positions.detach(),
        output.orientations.detach(),
        counterfactual_rx,
    ).detach()
    correct_prediction = model._project_dfs(correct_q, weights, velocities)
    counterfactual_prediction = model._project_dfs(
        counterfactual_q, weights, velocities
    )
    correct_energy = _uniform_hypothesis_softmin(
        _relative_projection_relation_energy(
            correct_prediction,
            target_dfs,
            link_mask,
            moment_order=moment_order,
        ),
        hypothesis_temperature,
    )
    counterfactual_energy = _uniform_hypothesis_softmin(
        _relative_projection_relation_energy(
            counterfactual_prediction,
            target_dfs,
            link_mask,
            moment_order=moment_order,
        ),
        hypothesis_temperature,
    )
    scale = (
        0.5 * (correct_energy.detach() + counterfactual_energy.detach())
    ).clamp_min(1e-6)
    normalized_order = (
        correct_energy - counterfactual_energy.detach()
    ) / scale
    model.last_relative_geometry_direct = correct_energy.mean().detach()
    model.last_relative_geometry_counterfactual = (
        counterfactual_energy.mean().detach()
    )
    return F.softplus(normalized_order).mean()


def _rank_aware_projected_moment_error(
    q_vectors: torch.Tensor,
    predicted_moment: torch.Tensor,
    observed_moment: torch.Tensor,
    evidence: torch.Tensor,
    uncertainty: torch.Tensor,
    *,
    moment_order: int,
    value_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit only an overdetermined, hence falsifiable, projected moment.

    A planar first moment has two free coordinates; a planar symmetric second
    moment has three.  If the number of reliable scalar projections does not
    exceed the corresponding design rank, every observation admits a latent
    explanation and this physical objective must abstain.
    """
    if moment_order not in {1, 2}:
        raise ValueError("projected moment order must be one or two")
    q = q_vectors.detach().float()
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if predicted_moment.shape != (*q.shape[:-1], observed_moment.shape[-1]):
        raise ValueError("predicted moment must have shape (B,H,N,T)")
    if observed_moment.shape[:2] != (q.shape[0], q.shape[2]):
        raise ValueError("observed moment must have shape (B,N,T)")

    if moment_order == 1:
        design = q
    else:
        qx, qy = q.unbind(dim=-1)
        design = torch.stack(
            (qx.square(), 2.0 * qx * qy, qy.square()), dim=-1
        )
    # A common scale quotient preserves the design column space exactly but
    # avoids ill-conditioned CUDA eigensystems when q is expressed in Hz per
    # m/s (and q^2 in the second-moment chart).
    design_scale = design.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
    design = torch.nan_to_num(design / design_scale)

    observed = observed_moment.detach().float()
    reliability = evidence.detach().float().clamp(0.0, 1.0)
    radius = uncertainty.detach().float().clamp_min(1e-4)
    precision = reliability[:, None] / radius[:, None].square()
    information = torch.einsum(
        "bhnt,bhnd,bhne->bhtde", precision, design, design
    )
    rhs = torch.einsum(
        "bhnt,bhnd,bnt->bhtd", precision, design, observed
    )
    with torch.autocast(device_type=q.device.type, enabled=False):
        information = torch.nan_to_num(information.float())
        information = 0.5 * (
            information + information.transpose(-1, -2)
        )
        dimension = information.shape[-1]
        ridge = (
            torch.diagonal(information, dim1=-2, dim2=-1)
            .sum(dim=-1, keepdim=True)
            .clamp_min(1.0)
            * 1e-6
        )
        regularized = information + ridge.unsqueeze(-1) * torch.eye(
            dimension, device=information.device, dtype=information.dtype
        )
        eigenvalues_regularized, eigenvectors = torch.linalg.eigh(regularized)
        eigenvalues = (eigenvalues_regularized - ridge).clamp_min(0.0)
        threshold = eigenvalues.amax(dim=-1, keepdim=True).clamp_min(1e-8) * 1e-4
        observable = eigenvalues > threshold
        inverse = torch.einsum(
            "bhtik,bhtk,bhtjk->bhtij",
            eigenvectors,
            torch.where(
                observable,
                eigenvalues_regularized.clamp_min(1e-8).reciprocal(),
                torch.zeros_like(eigenvalues_regularized),
            ),
            eigenvectors,
        )
        feasible_coordinate = torch.einsum(
            "bhtde,bhte->bhtd", inverse, rhs.float()
        )
    feasible_projection = torch.einsum(
        "bhnd,bhtd->bhnt", design, feasible_coordinate
    )

    active_count = (reliability > 1e-4).sum(dim=1).float()
    rank = observable.sum(dim=-1).float()
    falsifiable_dimension = (active_count[:, None] - rank).clamp_min(0.0)
    gate = (falsifiable_dimension > 0.0).float()
    authority = falsifiable_dimension / active_count[:, None].clamp_min(1.0)

    scale = max(float(value_scale), 1e-6)
    normalized_error = (
        predicted_moment.float() - feasible_projection
    ).abs() / scale
    deadzone = radius[:, None] / scale
    violation = F.relu(normalized_error - deadzone)
    robust = torch.sqrt(1.0 + violation.square()) - 1.0
    weighted = robust * reliability[:, None]
    per_hypothesis = weighted.sum(dim=(-1, -2)) / reliability.sum(
        dim=(-1, -2)
    )[:, None].clamp_min(1.0)
    temporal_authority = (gate * authority).sum(dim=-1) / gate.sum(
        dim=-1
    ).clamp_min(1.0)
    return (
        per_hypothesis * temporal_authority
    ).to(predicted_moment.dtype), temporal_authority.detach()


def rank_aware_dpc_moment_loss(
    model,
    output: POMOutput,
    path_target: torch.Tensor | None,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
    second_moment_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Verify K3 through identifiable DPC moments, not DFS texture.

    The classifier retains K3's degree-three central chart.  Physics reads
    only the carrier and raw second moment with known bistatic projection
    laws.  DPC widths define a detached uncertainty dead-zone; hidden user
    states are uniformly marginalized rather than selected by a learned gate.
    """
    zero = output.log_probs.sum() * 0.0
    if path_target is None:
        return zero, {
            "first_authority": zero.detach(),
            "second_authority": zero.detach(),
        }
    if path_target.shape[-2:] != (2, 5):
        raise ValueError("rank-aware DPC target must end in (2,5)")

    target = path_target.detach().float()
    center = target[..., 0]
    width = target[..., 1].clamp_min(0.5)
    confidence = target[..., 2].clamp(0.0, 1.0)
    mass = target[..., 3].clamp_min(0.0)
    branch_weight = confidence * mass
    branch_weight = branch_weight / branch_weight.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    evidence = (
        1.0 - torch.prod(1.0 - confidence, dim=-1)
    ) * link_mask.float().unsqueeze(-1)
    observed_first = torch.sum(branch_weight * center, dim=-1)
    observed_second = torch.sum(branch_weight * center.square(), dim=-1)
    first_radius = torch.sum(branch_weight * width, dim=-1).clamp_min(0.5)
    second_radius = torch.sum(
        branch_weight * (2.0 * center.abs() * width + width.square()), dim=-1
    ).clamp_min(0.25)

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
    rx = model.rx_coord_table[pair_ids]
    q = model._projection_vectors(
        output.positions.detach(), output.orientations.detach(), rx
    ).detach()
    projected_support = torch.einsum(
        "bhnc,bhtrc->bhntr", q, velocities
    )
    projected_first = torch.sum(
        weights[:, :, None] * projected_support, dim=-1
    )
    projected_second = torch.sum(
        weights[:, :, None] * projected_support.square(), dim=-1
    )
    max_frequency = float(
        model.doppler_frequencies.detach().abs().max().item()
    )
    first_error, first_authority = _rank_aware_projected_moment_error(
        q,
        projected_first,
        observed_first,
        evidence,
        first_radius,
        moment_order=1,
        value_scale=max_frequency,
    )
    second_error, second_authority = _rank_aware_projected_moment_error(
        q,
        projected_second,
        observed_second,
        evidence,
        second_radius,
        moment_order=2,
        value_scale=max_frequency * max_frequency,
    )
    per_hypothesis = first_error + float(second_moment_weight) * second_error
    loss = _uniform_hypothesis_softmin(
        per_hypothesis, hypothesis_temperature
    ).mean()
    return loss, {
        "first_authority": first_authority.mean(),
        "second_authority": second_authority.mean(),
    }


def _rank_aware_projected_moment_set_error(
    q_vectors: torch.Tensor,
    predicted_moment: torch.Tensor,
    observed_moment: torch.Tensor,
    evidence: torch.Tensor,
    uncertainty: torch.Tensor,
    *,
    moment_order: int,
    value_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance to a DPC uncertainty *set*, gated by falsifiability.

    Unlike :func:`_rank_aware_projected_moment_error`, this routine never
    projects a noisy observation to one minimum-norm latent explanation.  The
    Cartesian product of DPC credible intervals is the admissible observation
    set.  Any atom push-forward inside that set has zero physical cost.

    The loss is active only when reliable synchronized links impose a
    non-trivial left-null constraint.  A full-rank two-link observation of an
    unrestricted planar first moment therefore abstains instead of inventing
    a unique physical pseudo-label.
    """
    if moment_order not in {1, 2}:
        raise ValueError("projected moment order must be one or two")
    q = q_vectors.detach().float()
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError("q_vectors must have shape (B,H,N,2)")
    if predicted_moment.shape != (*q.shape[:-1], observed_moment.shape[-1]):
        raise ValueError("predicted moment must have shape (B,H,N,T)")
    if observed_moment.shape[:2] != (q.shape[0], q.shape[2]):
        raise ValueError("observed moment must have shape (B,N,T)")

    if moment_order == 1:
        design = q
    else:
        qx, qy = q.unbind(dim=-1)
        design = torch.stack(
            (qx.square(), 2.0 * qx * qy, qy.square()), dim=-1
        )
    design_scale = design.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
    design = torch.nan_to_num(design / design_scale)

    reliability = evidence.detach().float().clamp(0.0, 1.0)
    radius = uncertainty.detach().float().clamp_min(1e-4)
    precision = reliability[:, None] / radius[:, None].square()
    information = torch.einsum(
        "bhnt,bhnd,bhne->bhtde", precision, design, design
    )
    with torch.autocast(device_type=q.device.type, enabled=False):
        information = torch.nan_to_num(information.float())
        information = 0.5 * (information + information.transpose(-1, -2))
        eigenvalues = torch.linalg.eigvalsh(information)
        threshold = eigenvalues.amax(dim=-1, keepdim=True).clamp_min(1e-8) * 1e-4
        rank = (eigenvalues > threshold).sum(dim=-1).float()

    active_count = (reliability > 1e-4).sum(dim=1).float()
    falsifiable_dimension = (active_count[:, None] - rank).clamp_min(0.0)
    authority = torch.where(
        falsifiable_dimension > 0.0,
        falsifiable_dimension / active_count[:, None].clamp_min(1.0),
        torch.zeros_like(falsifiable_dimension),
    )

    scale = max(float(value_scale), 1e-6)
    interval_violation = F.relu(
        (predicted_moment.float() - observed_moment[:, None].float()).abs()
        - radius[:, None]
    ) / scale
    robust = torch.sqrt(1.0 + interval_violation.square()) - 1.0
    weights = reliability[:, None] * authority[:, :, None]
    per_hypothesis = (robust * weights).sum(dim=(-1, -2)) / weights.sum(
        dim=(-1, -2)
    ).clamp_min(1.0)
    temporal_authority = authority.sum(dim=-1) / (
        authority > 0.0
    ).sum(dim=-1).clamp_min(1.0)
    return per_hypothesis.to(predicted_moment.dtype), temporal_authority.detach()


def rank_aware_dpc_set_feasibility_loss(
    model,
    output: POMOutput,
    path_target: torch.Tensor | None,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    hypothesis_temperature: float = 0.02,
    second_moment_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Set-valued rank-aware DPC certificate for K3 motion measures.

    DPC centers and widths define intervals in signed projected-moment space.
    The K3 atoms are penalized only when their known-geometry push-forward
    lies outside those intervals *and* the synchronized geometry makes that
    discrepancy falsifiable.  No pseudo-inverse point estimate is written
    back to the representation.
    """
    zero = output.log_probs.sum() * 0.0
    if path_target is None:
        return zero, {
            "first_authority": zero.detach(),
            "second_authority": zero.detach(),
        }
    if path_target.shape[-2:] != (2, 5):
        raise ValueError("rank-aware DPC target must end in (2,5)")

    target = path_target.detach().float()
    center = target[..., 0]
    width = target[..., 1].clamp_min(0.5)
    confidence = target[..., 2].clamp(0.0, 1.0)
    mass = target[..., 3].clamp_min(0.0)
    branch_weight = confidence * mass
    branch_weight = branch_weight / branch_weight.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    evidence = (
        1.0 - torch.prod(1.0 - confidence, dim=-1)
    ) * link_mask.float().unsqueeze(-1)
    observed_first = torch.sum(branch_weight * center, dim=-1)
    observed_second = torch.sum(branch_weight * center.square(), dim=-1)
    first_radius = torch.sum(branch_weight * width, dim=-1).clamp_min(0.5)
    second_radius = torch.sum(
        branch_weight * (2.0 * center.abs() * width + width.square()), dim=-1
    ).clamp_min(0.25)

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
    rx = model.rx_coord_table[pair_ids]
    q = model._projection_vectors(
        output.positions.detach(), output.orientations.detach(), rx
    ).detach()
    projected_support = torch.einsum(
        "bhnc,bhtrc->bhntr", q, velocities
    )
    projected_first = torch.sum(
        weights[:, :, None] * projected_support, dim=-1
    )
    projected_second = torch.sum(
        weights[:, :, None] * projected_support.square(), dim=-1
    )
    max_frequency = float(model.doppler_frequencies.detach().abs().max().item())
    first_error, first_authority = _rank_aware_projected_moment_set_error(
        q,
        projected_first,
        observed_first,
        evidence,
        first_radius,
        moment_order=1,
        value_scale=max_frequency,
    )
    second_error, second_authority = _rank_aware_projected_moment_set_error(
        q,
        projected_second,
        observed_second,
        evidence,
        second_radius,
        moment_order=2,
        value_scale=max_frequency * max_frequency,
    )
    per_hypothesis = first_error + float(second_moment_weight) * second_error
    loss = _uniform_hypothesis_softmin(
        per_hypothesis, hypothesis_temperature
    ).mean()
    return loss, {
        "first_authority": first_authority.mean(),
        "second_authority": second_authority.mean(),
    }


def operator_fiber_projective_orbit_loss(
    predicted_dfs: torch.Tensor,
    link_mask: torch.Tensor,
    *,
    moment_order: int = 4,
) -> torch.Tensor:
    """Make hidden operators alternative inverses of one observation.

    Let ``h`` index an unobserved user/operator hypothesis.  Every retained
    hypothesis is meant to be an alternative factorisation of the *same*
    synchronized radio observation, not an unrelated semantic slot.  Hence
    its clean push-forwards must obey

        P_{q[h,n]} M[h] = P_{q[g,n]} M[g]

    for each measured link ``n``.  Absolute velocity scale is not identified
    by this self-consistency relation, so we compare the event-level ray of
    signed moments and separately require only the *relative* scale across
    hypotheses to agree.  A common positive rescaling is an exact gauge.

    The quotient metric is invariant to atom/operator permutations and has no
    measured-DFS target.  In particular it cannot memorize a source-domain
    Doppler ridge.  Normalising before the shape discrepancy also removes the
    artificial incentive of an unnormalised equality loss to shrink every
    velocity to zero.
    """
    predicted = predicted_dfs.float()
    if predicted.ndim != 5:
        raise ValueError(
            "Operator-fiber orbit expects predicted DFS shaped (B,H,N,T,F), "
            f"got {tuple(predicted.shape)}."
        )
    if link_mask.ndim != 2 or link_mask.shape != (
        predicted.shape[0],
        predicted.shape[2],
    ):
        raise ValueError("link_mask must match the batch and link axes.")
    order = int(moment_order)
    if order < 2:
        raise ValueError("operator-fiber orbit requires moment_order >= 2.")

    predicted = predicted / predicted.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    frequencies = torch.linspace(
        -1.0,
        1.0,
        predicted.shape[-1],
        device=predicted.device,
        dtype=predicted.dtype,
    )
    basis = torch.stack(
        [frequencies.pow(power) for power in range(1, order + 1)], dim=-1
    )
    moments = torch.einsum("bhntf,fr->bhntr", predicted, basis)

    # One vector per (sample, hidden operator, measured link), retaining the
    # complete signed temporal trajectory.  Its direction is a projective
    # physical signature; its norm is free only up to a scale common to h.
    trajectory = moments.flatten(start_dim=-2)
    rms = trajectory.square().mean(dim=-1).clamp_min(1e-12).sqrt()
    ray = trajectory / rms.unsqueeze(-1)
    ray_consensus = ray.mean(dim=1, keepdim=True)
    shape_error = (ray - ray_consensus).square().mean(dim=-1)

    # Penalise hypothesis-private scale while quotienting one common scale per
    # event/link.  Log scale makes this term invariant to a global rescaling
    # of every hidden solution and symmetric for expansion/contraction.
    log_scale = rms.clamp_min(1e-6).log()
    relative_log_scale = log_scale - log_scale.mean(dim=1, keepdim=True)
    scale_error = relative_log_scale.square()

    active = link_mask.float().unsqueeze(1)
    normalizer = (
        active.sum() * float(predicted.shape[1])
    ).clamp_min(1.0)
    return ((shape_error + scale_error) * active).sum() / normalizer


def projection_certified_speed_lower_bound_loss(
    model,
    output: POMOutput,
    target_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    link_mask: torch.Tensor,
) -> torch.Tensor:
    """Reject latent motion whose speed is below an observed projection.

    For every positive velocity measure ``M`` and bistatic vector ``q_n``,

        int |f| d(P_q M) <= ||q_n|| / lambda * int ||v|| dM.

    Zero-Doppler background contributes exactly zero to the left-hand side;
    unknown dynamic visibility can only attenuate it.  Consequently the
    strongest synchronized link supplies a conservative lower bound on the
    latent first absolute speed moment.  The loss is one-sided: motion above
    the bound remains in the physical fiber, so no source-specific direction,
    DFS ridge shape, rest threshold, or minimum-action preference is imposed.

    Geometry and the measured bound are stopped.  The hidden-operator head
    therefore cannot rotate or rescale the certificate to reduce its own
    penalty, while every candidate explanation must carry enough motion to be
    compatible with the observation.
    """
    weights = output.motion_weights.float().clamp_min(1e-8)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    velocities = output.motion_velocities.float()
    if output.motion_activity is None:
        activity = weights.new_ones(weights.shape[:3])
    else:
        activity = output.motion_activity.float()
    latent_speed = activity * torch.sum(
        weights * torch.linalg.vector_norm(velocities, dim=-1),
        dim=-1,
    )

    with torch.no_grad():
        observed = target_dfs.float()
        observed = observed / observed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        frequencies = model.doppler_frequencies.to(
            device=observed.device,
            dtype=observed.dtype,
        )
        observed_abs_frequency = torch.sum(
            observed * frequencies.abs(), dim=-1
        )
        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions.detach(),
            output.orientations.detach(),
            rx_coords,
        )
        hertz_per_speed = (
            torch.linalg.vector_norm(q_vectors, dim=-1)
            / max(float(model.wavelength_m), 1e-8)
        ).clamp_min(1e-4)
        per_link_bound = (
            observed_abs_frequency[:, None]
            / hertz_per_speed.unsqueeze(-1)
        )
        valid = link_mask.bool()[:, None, :, None]
        per_link_bound = torch.where(
            valid,
            per_link_bound,
            per_link_bound.new_full((), -torch.inf),
        )
        observable_lower_bound = per_link_bound.max(dim=2).values
        observable_lower_bound = torch.where(
            torch.isfinite(observable_lower_bound),
            observable_lower_bound,
            torch.zeros_like(observable_lower_bound),
        )

    violation = F.relu(observable_lower_bound - latent_speed)
    # Squared hinge is the feasibility residual of the inequality.  Uniform
    # averaging prevents an operator posterior from hiding an impossible
    # candidate; no claim is made that the candidates are calibrated samples.
    return violation.square().mean()


def projected_moment_posterior_contraction_loss(
    model,
    full: POMOutput,
    folds: list[POMOutput],
    pair_ids: torch.Tensor,
    config: dict,
) -> torch.Tensor:
    """Make an N-1 physical solution set cover the full-link posterior.

    This is deliberately not another held-out DFS reconstruction loss.  Let
    ``Z_all`` be the finite set of hidden-operator/motion hypotheses inferred
    from every synchronized link and ``Z_-j`` the set inferred without link
    ``j``.  A non-injective inverse problem implies the one-sided relation

        Z_all is a subset of Z_-j,

    rather than equality of their arbitrary latent coordinates.  Each M6
    carrier/split atom is therefore pushed through the *known* geometry of
    the held-out link and represented by its normalized moments of degree
    zero through three.  Those moments generically identify a two-support
    one-dimensional measure, are invariant to swapping its support labels,
    and preserve Doppler sign.

    For every physically credible full-link hypothesis, an entropic nearest
    neighbour in the N-1 set must have the same held-out projected moments.
    Full-link moments and feasibility weights are stopped teachers: the LOO
    objective cannot win by moving both branches together.  No gesture label,
    learned signal decoder, DFS pixel target, or atom-slot correspondence is
    used by this term.
    """
    if not folds:
        return full.log_probs.new_zeros(())

    speed_scale_hz = (
        2.0 * float(model.max_speed_m_s)
        / max(float(model.wavelength_m), 1e-8)
    )
    match_temperature = max(
        float(config.get("pom_loo_moment_match_temperature", 0.02)),
        1e-6,
    )
    teacher_temperature = max(
        float(config.get("pom_loo_moment_teacher_temperature", 0.02)),
        1e-6,
    )

    def measure_parameters(
        output: POMOutput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if output.motion_activity is None:
            activity = output.motion_weights.new_ones(
                output.motion_weights.shape[:3]
            )
        else:
            activity = output.motion_activity
        weights = (
            output.projection_motion_weights
            if output.projection_motion_weights is not None
            else output.motion_weights
        )
        velocities = (
            output.projection_motion_velocities
            if output.projection_motion_velocities is not None
            else output.motion_velocities
        )
        conditional = weights / weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        return conditional, velocities, activity

    def moment_chart(output: POMOutput) -> torch.Tensor:
        conditional, velocities, dynamic_activity = measure_parameters(output)
        # Keep the analytic quotient in FP32 under AMP.  ``pinv`` has an
        # FP32 backward while the atom decoder is autocast to FP16; mixing
        # them inside the same einsum makes CUDA autograd expect incompatible
        # gradient dtypes.  These casts remain differentiable, so gradients
        # still reach both the atom and operator heads.
        conditional = conditional.float()
        velocities = velocities.float()
        dynamic_activity = dynamic_activity.float()
        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions,
            output.orientations,
            rx_coords,
        ).float()
        projected = torch.einsum(
            "bhnc,bhtkc->bhntk", q_vectors, velocities
        )
        # The bistatic normal has norm at most 2/lambda and the decoder
        # bounds every velocity coordinate.  Clamping only protects mixed
        # precision at the analytic boundary; it does not set a data-driven
        # velocity threshold.
        normalized = (projected / speed_scale_hz).clamp(-1.0, 1.0)
        activity = dynamic_activity[:, :, None, :, None]
        # Degree-zero mass is a property of the shared motion measure, but the
        # chart is indexed by receiver link.  Explicitly broadcast it over N;
        # relying on implicit broadcasting here leaves a singleton link axis
        # and only works accidentally for single-link unit tests.
        link_activity = activity.expand(
            -1, -1, normalized.shape[2], -1, -1
        )
        moments = [link_activity]
        for degree in (1, 2, 3):
            moments.append(
                activity
                * torch.sum(
                    conditional[:, :, None]
                    * normalized.pow(degree),
                    dim=-1,
                    keepdim=True,
                )
            )
        return torch.cat(moments, dim=-1)

    def observable_heldout_chart(
        output: POMOutput,
        held_out: int,
    ) -> torch.Tensor:
        """Chart only the part of held-out geometry seen by retained links.

        With Q_-j denoting the retained bistatic frame, a reduced inverse can
        determine P_row(Q_-j) q_j but has no information about the orthogonal
        remainder.  Projecting q_j analytically before comparing posteriors is
        therefore the exact quotient by the LOO null space; it is not a learned
        reliability gate.  For a stopped two-support measure the observable
        non-zero moments m1..m4 generically identify the dynamic component.
        The dynamic mass itself is deliberately not compared as a zeroth
        moment because motion tangent to all retained links is observationally
        indistinguishable from rest.
        """
        conditional, velocities, dynamic_activity = measure_parameters(output)
        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions,
            output.orientations,
            rx_coords,
        )
        num_links = q_vectors.shape[2]
        retained = [index for index in range(num_links) if index != held_out]
        if not retained:
            return velocities.new_zeros(
                velocities.shape[0], velocities.shape[1], velocities.shape[2], 4
            )
        retained_q = q_vectors[:, :, retained]
        # pinv(Q)Q is the orthogonal projector onto row(Q).  A fixed numerical
        # rank tolerance implements the mathematical quotient and introduces
        # no data- or class-dependent threshold.
        projector = torch.matmul(
            torch.linalg.pinv(retained_q, rtol=1e-4),
            retained_q,
        ).detach()
        heldout_q = q_vectors[:, :, held_out]
        observable_q = torch.einsum(
            "bhc,bhcd->bhd", heldout_q, projector
        )
        projected = torch.einsum(
            "bhc,bhtkc->bhtk", observable_q, velocities
        )
        normalized = (projected / speed_scale_hz).clamp(-1.0, 1.0)
        moments = []
        for degree in (1, 2, 3, 4):
            moments.append(
                dynamic_activity.unsqueeze(-1)
                * torch.sum(
                    conditional * normalized.pow(degree),
                    dim=-1,
                    keepdim=True,
                )
            )
        return torch.cat(moments, dim=-1)

    observable_rowspace = bool(
        config.get("pom_loo_moment_observable_rowspace", False)
    )
    convex_hull_inclusion = bool(
        config.get("pom_loo_moment_convex_hull_inclusion", False)
    )

    def project_simplex(values: torch.Tensor) -> torch.Tensor:
        """Euclidean projection of the last axis onto the probability simplex."""
        ordered, _ = torch.sort(values, dim=-1, descending=True)
        cumulative = ordered.cumsum(dim=-1) - 1.0
        indices = torch.arange(
            1,
            values.shape[-1] + 1,
            device=values.device,
            dtype=values.dtype,
        )
        positive = ordered - cumulative / indices > 0
        rho = positive.sum(dim=-1, keepdim=True).clamp_min(1) - 1
        threshold = cumulative.gather(-1, rho) / (rho.to(values.dtype) + 1.0)
        return (values - threshold).clamp_min(0.0)

    def directed_hull_distance(
        teacher: torch.Tensor,
        student: torch.Tensor,
    ) -> torch.Tensor:
        """Distance from every teacher vertex to the student convex hull.

        For compact convex sets A and B, A is a subset of B iff every
        extreme point of A lies in B.  This primal distance is equivalent to
        the positive support-function violation
        ``sup_u [h_A(u)-h_B(u)]`` but avoids choosing arbitrary probe
        directions.  The simplex coefficients are nuisance coordinates of
        the convex projection, solved analytically by a tiny fixed-point QP
        and stopped according to the envelope theorem.
        """
        teacher_points = teacher.detach().flatten(start_dim=2).float()
        student_points = student.flatten(start_dim=2).float()
        batch, num_teacher, dimension = teacher_points.shape
        num_student = student_points.shape[1]
        with torch.no_grad():
            fixed_teacher = teacher_points
            fixed_student = student_points.detach()
            coefficients = fixed_student.new_full(
                (batch, num_teacher, num_student),
                1.0 / float(num_student),
            )
            # Projected gradient solves a convex least-squares problem over a
            # four-point simplex.  A Frobenius upper bound gives a safe,
            # sample-specific step; 32 iterations are negligible beside the
            # two ResNet encoders and introduce no learned parameter.
            lipschitz = (
                2.0
                * fixed_student.square().sum(dim=(-1, -2), keepdim=True)
                / float(max(dimension, 1))
            ).clamp_min(1e-4)
            for _ in range(32):
                approximation = torch.einsum(
                    "bag,bgd->bad", coefficients, fixed_student
                )
                residual = approximation - fixed_teacher
                gradient = (
                    2.0
                    * torch.einsum(
                        "bad,bgd->bag", residual, fixed_student
                    )
                    / float(max(dimension, 1))
                )
                coefficients = project_simplex(
                    coefficients - gradient / lipschitz
                )
        approximation = torch.einsum(
            "bag,bgd->bad", coefficients.detach(), student_points
        )
        residual = approximation - teacher_points
        return torch.linalg.vector_norm(residual, dim=-1) / math.sqrt(
            float(max(dimension, 1))
        )

    full_moments = None if observable_rowspace else moment_chart(full).detach()
    # A Gibbs measure over the all-link physical residual defines which
    # hidden states remain feasible.  It is detached and uniform-prior, so a
    # learned class/operator weight cannot hide a physically poor candidate.
    teacher_weights = torch.softmax(
        -full.projection_errors.detach() / teacher_temperature,
        dim=1,
    )
    losses = []
    for held_out, fold in enumerate(folds):
        if observable_rowspace:
            current_full_moments = observable_heldout_chart(
                full, held_out
            ).detach()
            fold_moments = observable_heldout_chart(fold, held_out)
        else:
            current_full_moments = full_moments[:, :, held_out]
            fold_moments = moment_chart(fold)[:, :, held_out]
        if convex_hull_inclusion:
            # The N-1 identified set must contain the more informative
            # all-link set.  Unlike nearest-neighbour posterior contraction,
            # this constrains the set itself and requires no slot identity or
            # calibrated posterior probability.
            losses.append(
                directed_hull_distance(
                    current_full_moments,
                    fold_moments,
                ).mean()
            )
            continue
        # B x H_full x H_fold: compare complete synchronized trajectories in
        # the held-out link's *observable quotient* projection space.
        distance = (
            current_full_moments[:, :, None]
            - fold_moments[:, None]
        ).abs().mean(dim=(-1, -2))
        # Detached entropic matching is a smooth directed-Chamfer operator.
        # It chooses a compatible member of the larger N-1 solution set but
        # never averages their velocities into a fictitious point solution.
        match = torch.softmax(
            -distance.detach() / match_temperature,
            dim=-1,
        )
        covered_distance = torch.sum(match * distance, dim=-1)
        losses.append(
            torch.sum(teacher_weights * covered_distance, dim=-1).mean()
        )
    return torch.stack(losses).mean()


def projective_prony_posterior_inclusion_loss(
    model,
    full: POMOutput,
    folds: list[POMOutput],
    pair_ids: torch.Tensor,
    config: dict,
) -> torch.Tensor:
    """Enforce the one-sided physical inclusion F_all subset F_-j.

    Adding a synchronized link can only remove feasible physical explanations;
    it cannot create a motion that was impossible under a link subset.  The
    full-link hypothesis set is consequently a stopped teacher and every one
    of its members must be covered by some member of the larger leave-one-out
    set.  Equality is intentionally *not* imposed.

    A hypothesis is compared only through the held-out bistatic direction that
    lies in the row space of the retained projection frame.  The exact
    orthogonal null space is therefore marginalized.  Its stopped two-support
    push-forward is represented by moments one through four, the minimal
    generic Prony-complete chart.  Because the two inverses may assign different
    dynamic visibility, comparison is made in positive projective space.  No
    measured DFS value, gesture label, operator posterior, or atom ordering is
    used by this physical term.
    """
    if not folds:
        return full.log_probs.new_zeros(())

    speed_scale_hz = (
        2.0 * float(model.max_speed_m_s)
        / max(float(model.wavelength_m), 1e-8)
    )
    match_temperature = max(
        float(config.get("pom_loo_moment_match_temperature", 0.02)),
        1e-6,
    )

    def chart(output: POMOutput, held_out: int) -> torch.Tensor:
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
        if output.motion_activity is None:
            activity = weights.new_ones(weights.shape[:3])
        else:
            activity = output.motion_activity.float()
        conditional = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rx_coords = model.rx_coord_table[pair_ids]
        q_vectors = model._projection_vectors(
            output.positions,
            output.orientations,
            rx_coords,
        ).float()
        retained = [
            index for index in range(q_vectors.shape[2]) if index != held_out
        ]
        if not retained:
            return velocities.new_zeros(
                velocities.shape[0],
                velocities.shape[1],
                velocities.shape[2],
                4,
            )
        retained_q = q_vectors[:, :, retained]
        # pinv(Q)Q is the exact observable-space projector.  Stopping the
        # projector prevents the hidden-operator head from improving the loss
        # by rotating the quotient itself.
        observable_projector = torch.matmul(
            torch.linalg.pinv(retained_q, rtol=1e-4),
            retained_q,
        ).detach()
        heldout_q = q_vectors[:, :, held_out]
        observable_q = torch.einsum(
            "bhc,bhcd->bhd", heldout_q, observable_projector
        )
        projected = torch.einsum(
            "bhc,bhtkc->bhtk", observable_q, velocities
        )
        normalized = (projected / speed_scale_hz).clamp(-1.0, 1.0)
        return torch.cat(
            [
                activity.unsqueeze(-1)
                * torch.sum(
                    conditional * normalized.pow(degree),
                    dim=-1,
                    keepdim=True,
                )
                for degree in (1, 2, 3, 4)
            ],
            dim=-1,
        )

    def directed_projective_distance(
        teacher: torch.Tensor,
        student: torch.Tensor,
    ) -> torch.Tensor:
        # B x H_all x H_fold x T x 4.  Positive-ray cosine is zero exactly
        # when the two moment charts differ only by visibility.  A zero
        # student cannot cover a non-zero teacher because its cosine is zero.
        target = teacher.detach()[:, :, None]
        candidate = student[:, None]
        target_norm = torch.linalg.vector_norm(target, dim=-1)
        candidate_norm = torch.linalg.vector_norm(candidate, dim=-1)
        cosine = torch.sum(target * candidate, dim=-1) / (
            target_norm * candidate_norm
        ).clamp_min(1e-8)
        per_time = 1.0 - cosine.clamp(0.0, 1.0)
        evidence = target_norm.square()
        pairwise = (per_time * evidence).sum(dim=-1) / evidence.sum(
            dim=-1
        ).clamp_min(1e-8)
        # Entropic nearest-neighbour matching represents existential set
        # coverage without assigning an arbitrary identity to hypotheses.
        matching = torch.softmax(
            -pairwise.detach() / match_temperature,
            dim=-1,
        )
        covered = torch.sum(matching * pairwise, dim=-1)
        return covered.mean()

    losses = []
    for held_out, fold in enumerate(folds):
        losses.append(
            directed_projective_distance(
                chart(full, held_out),
                chart(fold, held_out),
            )
        )
    return torch.stack(losses).mean()


def crosslink_predictive_reliability(
    model,
    folds: list[POMOutput],
    x_dfs: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test whether each held-out DFS contains aligned shared-motion evidence.

    The motion/operator candidates inferred without link i are kept fixed.  A
    held-out observation is reliable only when its correctly aligned DFS is
    explained better than a deterministic time-shifted counterfactual.  This
    is label-free and cannot reward static/background spectra, whose temporal
    shift is indistinguishable from the original observation.
    """
    if not folds:
        empty = x_dfs.new_zeros(x_dfs.shape[0], 0)
        return empty, empty
    target = model._target_dfs_distribution(x_dfs)
    shift = max(1, target.shape[-2] // int(config.get("v711_shift_divisor", 3)))
    counterfactual = torch.roll(target, shifts=shift, dims=-2)
    energy_temperature = max(
        float(config.get("v711_energy_temperature", 0.01)), 1e-5
    )
    gate_scale = max(float(config.get("v711_gate_scale", 0.01)), 1e-5)
    reliabilities = []
    gaps = []

    def set_energy(errors: torch.Tensor) -> torch.Tensor:
        return -energy_temperature * (
            torch.logsumexp(-errors / energy_temperature, dim=1)
            - math.log(errors.shape[1])
        )

    for held_out, output in enumerate(folds):
        with torch.no_grad():
            wrong_per_link = model._per_link_projection_error(
                output.predicted_dfs.detach(), counterfactual
            )
            wrong_errors = wrong_per_link[..., held_out]
            true_energy = set_energy(output.projection_errors.detach())
            wrong_energy = set_energy(wrong_errors)
            gap = wrong_energy - true_energy
            # A tie is zero evidence, not 50% confidence.  Positive gaps are
            # smoothly calibrated without using labels or target accuracy.
            reliability = (2.0 * torch.sigmoid(gap / gate_scale) - 1.0).clamp(0.0, 1.0)
        reliabilities.append(reliability)
        gaps.append(gap)
    return torch.stack(reliabilities, dim=1), torch.stack(gaps, dim=1)


def crosslink_temporal_contrast_loss(
    model,
    folds: list[POMOutput],
    x_dfs: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefer aligned held-out DFS without removing any V5 objective.

    The counterfactual energy is detached: optimization may improve the true
    synchronized explanation but cannot win by deliberately making the
    time-shifted rendering worse.  This adds a physical feasibility ordering
    while preserving V5 semantic classification and reconstruction losses.
    """
    if not folds:
        zero = x_dfs.new_zeros(())
        return zero, zero
    target = model._target_dfs_distribution(x_dfs)
    shift = max(1, target.shape[-2] // int(config.get("v711_shift_divisor", 3)))
    counterfactual = torch.roll(target, shifts=shift, dims=-2)
    energy_temperature = max(
        float(config.get("v711_energy_temperature", 0.01)), 1e-5
    )
    ranking_temperature = max(
        float(config.get("v715_ranking_temperature", 0.01)), 1e-5
    )
    margin = float(config.get("v715_margin", 0.0))

    def set_energy(errors: torch.Tensor) -> torch.Tensor:
        return -energy_temperature * (
            torch.logsumexp(-errors / energy_temperature, dim=1)
            - math.log(errors.shape[1])
        )

    losses = []
    gaps = []
    for held_out, output in enumerate(folds):
        wrong_per_link = model._per_link_projection_error(
            output.predicted_dfs, counterfactual
        )
        true_energy = set_energy(output.projection_errors)
        wrong_energy = set_energy(wrong_per_link[..., held_out]).detach()
        losses.append(
            ranking_temperature
            * F.softplus(
                (true_energy - wrong_energy + margin) / ranking_temperature
            )
        )
        gaps.append((wrong_energy - true_energy.detach()).mean())
    return torch.stack(losses, dim=1).mean(), torch.stack(gaps).mean()


def _signed_moment_projection_rows(q_vectors: torch.Tensor) -> torch.Tensor:
    """Analytic observation rows for planar moments through degree three.

    For a unit signed bistatic projection ``q=(qx,qy)``, one link observes

      q^T mu,
      q^T Sigma q,
      T_3[q,q,q].

    K3's physical chart stores ``mu`` (2 coordinates), symmetric ``Sigma``
    (3 coordinates), and symmetric ``T_3`` (4 coordinates).  The returned
    block-diagonal row map therefore has shape ``(...,3,9)``.  No learned
    feature or class label enters this map.
    """
    if q_vectors.shape[-1] != 2:
        raise ValueError("signed projection vectors must end in two coordinates")
    q = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
    qx, qy = q.unbind(dim=-1)
    first = torch.stack((qx, qy), dim=-1)
    second = torch.stack(
        (qx.square(), 2.0 * qx * qy, qy.square()), dim=-1
    )
    third = torch.stack(
        (
            qx.pow(3),
            3.0 * qx.square() * qy,
            3.0 * qx * qy.square(),
            qy.pow(3),
        ),
        dim=-1,
    )
    rows = q.new_zeros(*q.shape[:-1], 3, 9)
    rows[..., 0, 0:2] = first
    rows[..., 1, 2:5] = second
    rows[..., 2, 5:9] = third
    return rows


def loo_signed_moment_information_fraction(
    model,
    full: POMOutput,
    pair_ids: torch.Tensor,
    *,
    ridge: float = 1.0,
) -> torch.Tensor:
    """Fraction of observable K3 moment information lost by each LOO fold.

    The known Rx geometry and each hidden operator hypothesis define signed
    projection rows ``A_h(q_i)``.  Their finite-view information matrix is

        G_h(Q) = sum_i A_h(q_i)^T A_h(q_i).

    Removing link ``j`` loses a normalized log-volume

        r_j = [logdet(I+kG_Q)-logdet(I+kG_{Q\\j})] / logdet(I+kG_Q).

    ``r_j`` lies in [0,1] and distinguishes duplicated from complementary
    views.  Unknown user position is marginalized by the model's fixed 2x2
    Gauss--Legendre rule; unknown body orientation is a common right rotation
    and leaves every log-volume unchanged.  Thus the budget depends only on
    known Tx/Rx geometry, never on a learned feature, class, or operator
    proposal.
    """
    if pair_ids.ndim != 2 or pair_ids.shape[1] < 2:
        return full.log_probs.new_zeros(pair_ids.shape)
    if ridge <= 0.0:
        raise ValueError("observability ridge must be positive")
    with torch.no_grad():
        rx_coords = model.rx_coord_table[pair_ids]
        link_mask = torch.ones(
            pair_ids.shape,
            device=pair_ids.device,
            dtype=rx_coords.dtype,
        )
        q_vectors = model._position_quadrature_projection_vectors(
            rx_coords, link_mask
        )
        rows = _signed_moment_projection_rows(q_vectors)  # B,H,N,3,9
        per_link_gram = torch.einsum(
            "bhnri,bhnrj->bhnij", rows, rows
        )
        full_gram = per_link_gram.sum(dim=2)
        eye = torch.eye(
            full_gram.shape[-1],
            device=full_gram.device,
            dtype=full_gram.dtype,
        )
        scale = float(ridge)
        full_logdet = torch.linalg.slogdet(
            eye + scale * full_gram
        ).logabsdet.clamp_min(1e-8)
        fractions = []
        for held_out in range(pair_ids.shape[1]):
            fold_gram = full_gram - per_link_gram[:, :, held_out]
            fold_logdet = torch.linalg.slogdet(
                eye + scale * fold_gram
            ).logabsdet
            fractions.append(
                ((full_logdet - fold_logdet) / full_logdet).clamp(0.0, 1.0)
            )
        per_operator = torch.stack(fractions, dim=-1)  # B,H,N
        return per_operator.mean(dim=1)


def _one_way_jensen_shannon(
    teacher_log_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-sample JS divergence with a stop-gradient complete-view teacher."""
    teacher = teacher_log_probs.detach().exp()
    student = student_log_probs.exp()
    mixture = 0.5 * (teacher + student)
    log_mixture = mixture.clamp_min(1e-8).log()
    teacher_term = (
        teacher * (teacher_log_probs.detach() - log_mixture)
    ).sum(dim=-1)
    student_term = (student * (student_log_probs - log_mixture)).sum(dim=-1)
    return 0.5 * (teacher_term + student_term)


def crossfit_tail_loss(
    folds: list[POMOutput],
    labels: torch.Tensor,
    config: dict,
    *,
    full: POMOutput | None = None,
    model=None,
    x_dfs: torch.Tensor | None = None,
    pair_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth worst-fold predictive risk; zero without a complementary link.

    Classification of an N-1 subset is optional.  V3-Predictive sets its
    weight to zero: complementary links must jointly classify, while every
    subset is only required to predict the held-out physical observation.
    """
    if not folds:
        return labels.new_zeros((), dtype=torch.float32)
    semantic_mode = str(
        config.get("pom_crossfit_semantic_mode", "hard_label_tail")
    )
    if semantic_mode not in {
        "hard_label_tail",
        "observability_budget",
        "observability_gated_consistency",
    }:
        raise ValueError(
            "pom_crossfit_semantic_mode must be 'hard_label_tail', "
            "'observability_budget' or 'observability_gated_consistency'; "
            f"got {semantic_mode!r}."
        )
    projection_weight = float(config.get("pom_crossfit_projection_weight", 2.0))
    classification_weight = float(
        config.get("pom_crossfit_classification_weight", 1.0)
    )
    reliability = None
    if bool(config.get("v711_crosslink_reliability", False)):
        if model is None or x_dfs is None:
            raise ValueError("V7.11 reliability requires model and x_dfs.")
        reliability, gaps = crosslink_predictive_reliability(
            model, folds, x_dfs, config
        )
        model.v711_last_reliability = reliability.mean().detach()
        model.v711_last_gap = gaps.mean().detach()
    crossfit_error_mode = config.get("pom_crossfit_projection_error_mode")
    target_dfs = None
    if crossfit_error_mode is not None:
        if model is None or x_dfs is None:
            raise ValueError(
                "A separate crossfit projection error requires model and x_dfs."
            )
        target_dfs = model._target_dfs_distribution(x_dfs)

    observability_gate = None
    if bool(config.get("pom_crossfit_observability_gate", False)):
        if model is None or pair_ids is None:
            raise ValueError(
                "Crossfit observability gating requires model and pair_ids."
            )
        gate_mode = str(config.get("pom_observability_gate_mode", "direct"))
        if gate_mode == "effective":
            raw_gate = torch.stack(
                [
                    effective_loo_observability(model, fold, pair_ids)[:, held_out]
                    for held_out, fold in enumerate(folds)
                ],
                dim=1,
            )
        elif gate_mode == "direct":
            raw_gate = loo_geometry_observability(model, pair_ids)
        else:
            raise ValueError(
                "pom_observability_gate_mode must be 'direct' or 'effective'."
            )
        threshold = float(config.get("pom_crossfit_observability_threshold", 0.15))
        raw_gate = torch.where(
            raw_gate >= threshold, raw_gate, torch.zeros_like(raw_gate)
        )
        # Preserve the average physical-loss scale while allocating it only to
        # folds whose remaining views constrain 2-D motion.  When every fold
        # is rank deficient (notably the two-link case), physics becomes zero.
        mean_gate = raw_gate.mean(dim=1, keepdim=True)
        observability_gate = torch.where(
            mean_gate > 0.0,
            raw_gate / mean_gate.clamp_min(1e-8),
            torch.zeros_like(raw_gate),
        ).detach()
    information_fraction = None
    full_semantic_prediction = None
    if semantic_mode in {
        "observability_budget",
        "observability_gated_consistency",
    }:
        if full is None or model is None or pair_ids is None:
            raise ValueError(
                "Observability-budgeted LOO semantics requires full output, "
                "model and pair_ids."
            )
        information_fraction = loo_signed_moment_information_fraction(
            model,
            full,
            pair_ids,
            ridge=float(
                config.get("pom_crossfit_information_ridge", 1.0)
            ),
        ).detach()
        full_semantic_prediction = (
            full.physical_log_probs
            if full.physical_log_probs is not None
            else full.log_probs
        )
        model.last_crossfit_information_fraction = (
            information_fraction.mean().detach()
        )
    fold_risks = []
    for fold_index, output in enumerate(folds):
        # Preserve the established M6 LOO-semantic supervision on the
        # physical motion representation.  The isolated fiber has its own
        # subset-consistency loss below and is never allowed to replace this
        # gradient path.
        semantic_prediction = (
            output.physical_log_probs
            if output.physical_log_probs is not None
            else output.log_probs
        )
        classification = F.nll_loss(
            semantic_prediction, labels, reduction="none"
        )
        semantic_budget_violation = classification.new_zeros(
            classification.shape
        )
        if information_fraction is not None:
            lost_fraction = information_fraction[:, fold_index]
            js = _one_way_jensen_shannon(
                full_semantic_prediction,
                semantic_prediction,
            )
            if semantic_mode == "observability_budget":
                # Legacy first experiment: permit an absolute semantic budget
                # proportional to removed log-volume and relax hard-label CE.
                # Kept for causal reproducibility; it was diagnosed to be too
                # permissive and should not be the default intervention.
                minimum_weight = float(
                    config.get("pom_crossfit_minimum_label_weight", 0.25)
                )
                if not 0.0 <= minimum_weight <= 1.0:
                    raise ValueError(
                        "pom_crossfit_minimum_label_weight must lie in [0,1]"
                    )
                classification = classification * (
                    1.0 - (1.0 - minimum_weight) * lost_fraction
                )
                budget_scale = float(
                    config.get("pom_crossfit_semantic_budget_scale", 1.0)
                )
                allowed_js = math.log(2.0) * budget_scale * lost_fraction
                semantic_budget_violation = F.relu(js - allowed_js).square()
            else:
                # Preserve K3's complete hard-label LOO supervision.  Geometry
                # only controls an additional consistency constraint: removing
                # a redundant view (small lost_fraction) should not change the
                # class posterior, whereas a complementary view is allowed to.
                semantic_budget_violation = (1.0 - lost_fraction) * js
            model.last_crossfit_semantic_js = js.mean().detach()
            model.last_crossfit_budget_violation = (
                semantic_budget_violation.mean().detach()
            )
        projection_errors = output.projection_errors
        if crossfit_error_mode is not None:
            per_link_errors = model._per_link_projection_error(
                output.predicted_dfs, target_dfs, mode=str(crossfit_error_mode)
            )
            projection_errors = per_link_errors[..., fold_index]
        if str(config.get("pom_crossfit_projection_mode", "posterior_mean")) == "softmin":
            projection_temperature = max(
                float(config.get("pom_crossfit_projection_temperature", 0.01)), 1e-5
            )
            projection = -projection_temperature * (
                torch.logsumexp(
                    -projection_errors / projection_temperature, dim=1
                )
                - math.log(projection_errors.shape[1])
            )
        else:
            projection = (
                output.operator_weights.detach() * projection_errors
            ).sum(dim=1)
        if observability_gate is not None:
            projection = projection * observability_gate[:, fold_index]
        if reliability is not None:
            floor = float(config.get("v711_reliability_floor", 0.1))
            if bool(config.get("v714_reliability_continuation", False)):
                progress = float(config.get("_training_progress", 0.0))
                recovery_start = float(config.get("v714_recovery_start", 0.375))
                end_floor = float(config.get("v714_end_floor", 1.0))
                if progress > recovery_start:
                    fraction = (progress - recovery_start) / max(
                        1.0 - recovery_start, 1e-6
                    )
                    floor = (1.0 - fraction) * floor + fraction * end_floor
            physical_gate = floor + (1.0 - floor) * reliability[:, fold_index]
            projection = physical_gate * projection
        fold_risk = classification_weight * classification
        if information_fraction is not None:
            fold_risk = fold_risk + float(
                config.get("pom_crossfit_semantic_budget_weight", 1.0)
            ) * semantic_budget_violation
        # A disabled physical term must be absent from the computation graph,
        # not multiplied by zero.  A rank-deficient LOO prediction may contain
        # a non-finite auxiliary projection error; ``0 * NaN`` would otherwise
        # poison the intended semantic-only cross-fit objective.
        if projection_weight != 0.0:
            fold_risk = fold_risk + projection_weight * projection
        fold_risks.append(fold_risk)
    risks = torch.stack(fold_risks, dim=1)
    temperature = max(float(config.get("pom_crossfit_temperature", 0.2)), 1e-4)
    # Subtract log(K) so equal fold risks retain their original scale.
    tail = (
        temperature
        * (
            torch.logsumexp(risks / temperature, dim=1)
            - math.log(risks.shape[1])
        )
    ).mean()
    consistency_weight = float(
        config.get("pom_observable_projection_consistency_weight", 0.0)
    )
    if consistency_weight <= 0.0 or full is None:
        return tail
    consistency_mode = str(
        config.get(
            "pom_observable_projection_consistency_mode",
            "marginal_prediction",
        )
    )
    if consistency_mode == "solution_set_overlap":
        consistency = solution_set_projection_consistency(full, folds, config)
        return tail + consistency_weight * consistency
    if consistency_mode != "marginal_prediction":
        raise ValueError(
            "pom_observable_projection_consistency_mode must be "
            "'marginal_prediction' or 'solution_set_overlap'."
        )

    # Compare the *marginal predictive distributions*, not atom/operator
    # identities.  Full-link and N-1 inversions may choose different members
    # of the non-identifiable physical fiber; they are only required to agree
    # after projection onto links observed by both.  CDF-L1 is signed EMD on
    # the ordered Doppler axis and preserves approach/recede information.
    full_prediction = (
        full.operator_weights.detach()[..., None, None, None]
        * full.predicted_dfs
    ).sum(dim=1)
    observable_losses = []
    num_links = full_prediction.shape[1]
    for held_out, fold in enumerate(folds):
        fold_prediction = (
            fold.operator_weights.detach()[..., None, None, None]
            * fold.predicted_dfs
        ).sum(dim=1)
        per_link_emd = (
            full_prediction.cumsum(dim=-1) - fold_prediction.cumsum(dim=-1)
        ).abs().mean(dim=(-1, -2))
        observed = torch.ones(
            num_links,
            device=per_link_emd.device,
            dtype=per_link_emd.dtype,
        )
        observed[held_out] = 0.0
        observable_losses.append(
            (per_link_emd * observed).sum(dim=1) / observed.sum().clamp_min(1.0)
        )
    observable_consistency = torch.stack(observable_losses, dim=1).mean()
    return tail + consistency_weight * observable_consistency


def counterfactual_geometry_loss(
    model,
    folds: list[POMOutput],
    x_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Require a fixed motion set to prefer the true held-out Rx geometry.

    V7.1 never re-infers motion under the counterfactual layout: doing so would
    let an expressive inverse network compensate for every wrong coordinate.
    Instead, each LOO candidate set is rendered once at the true held-out Rx
    and once at another synchronized Rx coordinate.  A set soft-min preserves
    physical non-uniqueness; no particle identity or unique trajectory is
    assumed.  With the default zero margin, geometrically ambiguous examples
    are allowed to tie, while a wrong geometry is not allowed to explain the
    observation better than the true one.
    """
    if not folds or pair_ids.shape[1] < 2:
        zero = x_dfs.new_zeros(())
        return zero, zero, zero
    target = model._target_dfs_distribution(x_dfs)
    temperature = max(
        float(config.get("v71_geometry_temperature", 0.01)), 1e-5
    )
    margin = float(config.get("v71_geometry_margin", 0.0))
    losses = []
    true_energy_bank = []
    gate_bank = []
    gaps = []
    correct = []
    num_links = pair_ids.shape[1]
    for held_out, output in enumerate(folds):
        # Cyclically assign the held-out observation another *measured* Rx
        # coordinate.  Candidate motion/operator variables remain fixed.
        wrong_ids = pair_ids.clone()
        wrong_ids[:, held_out] = pair_ids[:, (held_out + 1) % num_links]
        # Counterfactual rendering defines a reliability gate, not a target to
        # optimize.  Stopping its graph also prevents the network from making
        # the deliberately wrong geometry artificially worse.
        with torch.no_grad():
            wrong_rx = model.rx_coord_table[wrong_ids]
            wrong_q = model._projection_vectors(
                output.positions, output.orientations, wrong_rx
            )
            wrong_prediction = model._project_dfs(
                wrong_q, output.motion_weights, output.motion_velocities
            )
            wrong_per_link = model._per_link_projection_error(
                wrong_prediction, target
            )
            wrong_errors = wrong_per_link[..., held_out]
        true_errors = output.projection_errors

        def set_energy(errors: torch.Tensor) -> torch.Tensor:
            return -temperature * (
                torch.logsumexp(-errors / temperature, dim=1)
                - math.log(errors.shape[1])
            )

        true_energy = set_energy(true_errors)
        wrong_energy = set_energy(wrong_errors)
        gap = wrong_energy - true_energy  # positive means true geometry wins
        losses.append(F.relu(margin - gap).mean())
        true_energy_bank.append(true_energy)
        gate_bank.append(
            (
                gap.detach()
                > float(config.get("v71_geometry_gate_threshold", 0.0))
            ).to(gap)
        )
        gaps.append(gap.detach().mean())
        correct.append((gap.detach() > 0).float().mean())
    if str(config.get("v71_geometry_mode", "ranking")) == "gated_feasibility":
        energies = torch.stack(true_energy_bank, dim=1)
        gates = torch.stack(gate_bank, dim=1)
        # Normalize by the number of reliable observations, so a low gate rate
        # cannot reduce the objective merely by declaring everything ambiguous.
        objective = (energies * gates).sum() / gates.sum().clamp_min(1.0)
    else:
        objective = torch.stack(losses).mean()
    return (
        objective,
        torch.stack(gaps).mean(),
        torch.stack(correct).mean(),
    )


def so2_quotient_geometry_certificate_loss(
    model,
    output: POMOutput,
    x_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anchor semantic K3 atoms by a gauge-quotiented geometry intervention.

    A class-trained planar latent has an arbitrary global SO(2) coordinate
    gauge and velocity scale.  Comparing its raw axes with signed Doppler is
    therefore ill posed.  This certificate profiles both nuisances and asks
    only whether the *relative multi-link projection geometry* explains the
    coherent signed motion better under the factual Rx layout than under a
    counterfactual layout.  The wrong-layout branch is stopped, so training
    cannot win by making the negative deliberately bad.

    This is intentionally a representation-shaping certificate: inference
    remains exact K3 and incurs no renderer or verifier cost.
    """
    if pair_ids.shape[1] < 2:
        zero = x_dfs.new_zeros(())
        return zero, zero, zero

    target = model._target_dfs_distribution(x_dfs)
    with torch.no_grad():
        coherent, reliability = (
            model._coherent_complete_projection_measure_reference(target)
        )
        frequency = model.doppler_frequencies.to(coherent)
        maximum = 2.0 * model.max_speed_m_s / model.wavelength_m
        frequency = (frequency / max(maximum, 1e-6)).clamp(-1.0, 1.0)
        observed = (
            coherent * frequency.view(1, 1, 1, -1)
        ).sum(dim=-1)

    chart = model._three_support_central_moment_coordinates(
        output.motion_weights, output.motion_velocities
    )
    first = chart[..., 1:3]
    activity = chart[..., 0:1].clamp_min(1e-5)
    first_outer = torch.stack(
        (
            first[..., 0].square(),
            first[..., 0] * first[..., 1],
            first[..., 1].square(),
        ),
        dim=-1,
    ) / activity
    second_chart = chart[..., 3:6] + first_outer
    second_matrix = torch.stack(
        (
            torch.stack(
                (second_chart[..., 0], second_chart[..., 1]), dim=-1
            ),
            torch.stack(
                (second_chart[..., 1], second_chart[..., 2]), dim=-1
            ),
        ),
        dim=-2,
    )
    angle_count = int(config.get("pom_so2_quotient_angles", 24))
    theta = torch.arange(
        angle_count, device=first.device, dtype=first.dtype
    ) * (2.0 * math.pi / float(angle_count))
    cosine, sine = theta.cos(), theta.sin()
    rotation = torch.stack(
        (
            torch.stack((cosine, -sine), dim=-1),
            torch.stack((sine, cosine), dim=-1),
        ),
        dim=-2,
    )
    if bool(config.get("pom_so2_quotient_reflections", False)):
        reflection = first.new_tensor([[1.0, 0.0], [0.0, -1.0]])
        rotation = torch.cat(
            (rotation, torch.matmul(rotation, reflection)), dim=0
        )
    rotated = torch.einsum("acd,bhtd->bhatc", rotation, first)
    rotated_second = torch.einsum(
        "aci,bhtij,adj->bhatcd", rotation, second_matrix, rotation
    )
    rx = model.rx_coord_table[pair_ids]
    factual_q = model._projection_vectors(
        output.positions, output.orientations, rx
    ) * (model.wavelength_m / 2.0)

    use_second = bool(
        config.get("pom_so2_quotient_use_second_moment", False)
    )
    if use_second:
        with torch.no_grad():
            frequency2 = frequency.square()
            observed_second = (
                coherent * frequency2.view(1, 1, 1, -1)
            ).sum(dim=-1)

    def profiled_component(prediction, response, weight):
        numerator = (weight * prediction * response).sum(dim=(-1, -2))
        denominator = (
            weight * prediction.square()
        ).sum(dim=(-1, -2)).clamp_min(1e-8)
        scale = (numerator / denominator).clamp_min(0.0)
        residual = (
            weight
            * (response - scale[..., None, None] * prediction).square()
        ).sum(dim=(-1, -2))
        response_energy = (
            weight * response.square()
        ).sum(dim=(-1, -2)).clamp_min(1e-8)
        return residual / response_energy

    def profiled_energy(q_vectors, latent, latent_second, *, stop: bool):
        if stop:
            q_vectors = q_vectors.detach()
            latent = latent.detach()
            latent_second = latent_second.detach()
        prediction = torch.einsum(
            "bhnc,bhatc->bhant", q_vectors, latent
        )
        weight = reliability[:, None, None].to(prediction).clamp(0.0, 1.0)
        response = observed[:, None, None].to(prediction)
        normalized = profiled_component(prediction, response, weight)
        if use_second:
            prediction_second = torch.einsum(
                "bhnc,bhatcd,bhnd->bhant",
                q_vectors,
                latent_second,
                q_vectors,
            )
            response_second = observed_second[:, None, None].to(prediction)
            normalized_second = profiled_component(
                prediction_second, response_second, weight
            )
            # Signed asymmetry is trustworthy only when the first moment is
            # large relative to the raw second moment.  Symmetric motions
            # therefore fall back continuously to the even degree-2 irrep.
            first_authority = (
                observed.square()
                / observed_second.clamp_min(1e-6)
            ).clamp(0.0, 1.0)
            first_authority = (
                first_authority * reliability
            ).sum(dim=(-1, -2)) / reliability.sum(
                dim=(-1, -2)
            ).clamp_min(1e-6)
            first_authority = first_authority[:, None, None].to(prediction)
            normalized = (
                first_authority * normalized + normalized_second
            ) / (first_authority + 1.0)
        temperature = max(
            float(config.get("pom_so2_quotient_temperature", 0.02)), 1e-5
        )
        return -temperature * torch.logsumexp(
            -normalized.flatten(start_dim=1) / temperature, dim=1
        )

    factual = profiled_energy(
        factual_q, rotated, rotated_second, stop=False
    )
    wrong_ids = ((pair_ids + 2 - 1) % 6) + 1
    wrong_rx = model.rx_coord_table[wrong_ids]
    wrong_q = model._projection_vectors(
        output.positions, output.orientations, wrong_rx
    ) * (model.wavelength_m / 2.0)
    wrong = profiled_energy(
        wrong_q, rotated, rotated_second, stop=True
    )
    gap = wrong - factual
    margin = float(config.get("pom_so2_quotient_margin", 0.02))
    loss = F.softplus((margin - gap) / 0.02).mean() * 0.02
    return loss, gap.detach().mean(), (gap.detach() > 0.0).float().mean()


def physical_semantic_consensus_loss(
    full: POMOutput,
    folds: list[POMOutput],
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Couple V5 semantics using bounded set-valued physical credibility.

    Each LOO fold keeps its complete hypothesis set.  Its soft-min held-out
    energy supplies only a detached reliability weight among synchronized
    views; it never becomes a class logit and never selects/removes a sample.
    The full-link prediction and the physically weighted semantic mixture are
    matched bidirectionally with stop-gradient teachers.
    """
    if not folds:
        zero = full.log_probs.new_zeros(())
        return zero, zero
    temperature = max(
        float(config.get("v71_semantic_physics_temperature", 0.01)), 1e-5
    )
    energies = []
    fold_log_probs = []
    for output in folds:
        energy = -temperature * (
            torch.logsumexp(-output.projection_errors / temperature, dim=1)
            - math.log(output.projection_errors.shape[1])
        )
        energies.append(energy)
        fold_log_probs.append(output.log_probs)
    energy_bank = torch.stack(energies, dim=1)
    reliability = torch.softmax(-energy_bank.detach() / temperature, dim=1)
    fold_logs = torch.stack(fold_log_probs, dim=1)
    consensus_log = torch.logsumexp(
        reliability.clamp_min(1e-8).log().unsqueeze(-1) + fold_logs,
        dim=1,
    )

    # Full <- consensus and reliable folds <- full.  Both teacher sides are
    # detached so neither branch can lower the loss by co-moving in one step.
    full_from_consensus = F.kl_div(
        full.log_probs,
        consensus_log.detach().exp(),
        reduction="batchmean",
    )
    full_teacher = full.log_probs.detach().exp().unsqueeze(1).expand_as(fold_logs)
    fold_kl = F.kl_div(fold_logs, full_teacher, reduction="none").sum(-1)
    folds_from_full = (reliability * fold_kl).sum(1).mean()
    entropy = -(
        reliability * reliability.clamp_min(1e-8).log()
    ).sum(1).mean()
    return 0.5 * (full_from_consensus + folds_from_full), entropy


def fiber_semantic_consistency(
    folds: list[POMOutput], config: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align LOO semantics through a physics-defined equivalence relation.

    Two latent particles are considered corresponding when rendering them on
    the complete synchronized Rx set produces similar *signed DFS orbits*.
    Matching is soft, bidirectional and detached: the physical renderer defines
    which semantic explanations should agree, but cannot lower this loss by
    collapsing all rendered hypotheses.  This directly constrains the weak/
    null latent degrees of freedom that V6.8 showed the classifier can exploit.

    Returns semantic consistency and the matched physical distance for audit.
    """
    if len(folds) < 2:
        zero = folds[0].log_probs.new_zeros(()) if folds else torch.zeros(())
        return zero, zero, zero
    temperature = max(float(config.get("v69_match_temperature", 0.01)), 1e-5)
    match_mode = str(config.get("v69_match_mode", "physical"))
    if match_mode not in {
        "physical", "index", "uniform", "rank_adaptive", "rank_gated"
    }:
        raise ValueError(
            "v69_match_mode must be physical, index, uniform, rank_adaptive "
            "or rank_gated."
        )
    losses = []
    distances = []
    confidence_values = []
    for left_index in range(len(folds)):
        for right_index in range(left_index + 1, len(folds)):
            left, right = folds[left_index], folds[right_index]
            # CDF-L1 is the same signed 1-D Wasserstein surrogate used by the
            # established physical reconstruction objective.
            left_cdf = left.predicted_dfs.float().cumsum(dim=-1)
            right_cdf = right.predicted_dfs.float().cumsum(dim=-1)
            physical = (
                left_cdf[:, :, None] - right_cdf[:, None, :]
            ).abs().mean(dim=(-1, -2, -3))  # B,H,H
            h_left, h_right = physical.shape[1:]
            if match_mode in {"physical", "rank_adaptive", "rank_gated"}:
                row = torch.softmax(-physical.detach() / temperature, dim=2)
                col = torch.softmax(-physical.detach() / temperature, dim=1)
                physical_match = 0.5 * (row / h_left + col / h_right)
                if match_mode == "physical":
                    match = physical_match
                    confidence = torch.ones(
                        physical.shape[0], 1, 1,
                        device=physical.device, dtype=physical.dtype,
                    )
                else:
                    confidences = []
                    for output in (left, right):
                        q = F.normalize(output.q_vectors.float(), dim=-1)
                        q = q * output.inference_mask[:, None, :, None].float()
                        gram = torch.einsum("bhni,bhnj->bhij", q, q).float()
                        eigenvalues = torch.linalg.eigvalsh(gram)
                        observability = (
                            eigenvalues[..., 0]
                            / eigenvalues.sum(-1).clamp_min(1e-8)
                        )
                        confidences.append(observability.mean(1))
                    threshold = max(
                        float(config.get("v69_observability_threshold", 0.10)),
                        1e-5,
                    )
                    confidence = (
                        0.5 * (confidences[0] + confidences[1]) / threshold
                    ).clamp(0.0, 1.0).detach().view(-1, 1, 1)
                    uniform = torch.full_like(
                        physical, 1.0 / (h_left * h_right)
                    )
                    if match_mode == "rank_adaptive":
                        match = (
                            confidence * physical_match
                            + (1.0 - confidence) * uniform
                        )
                    else:
                        # V7: do not invent an invariant embedding when the
                        # inverse is unidentifiable.  Retain V5's label/set
                        # supervision and activate exact fiber transport only
                        # in the observable part of the motion space.
                        match = physical_match
            elif match_mode == "index":
                if h_left != h_right:
                    raise ValueError("Index matching requires equal particle counts.")
                match = torch.eye(
                    h_left, device=physical.device, dtype=physical.dtype
                ).view(1, h_left, h_right).expand_as(physical) / h_left
                confidence = torch.zeros(
                    physical.shape[0], 1, 1,
                    device=physical.device, dtype=physical.dtype,
                )
            else:
                match = torch.full_like(physical, 1.0 / (h_left * h_right))
                confidence = torch.zeros(
                    physical.shape[0], 1, 1,
                    device=physical.device, dtype=physical.dtype,
                )

            left_embedding = getattr(left, "semantic_embeddings", left.particle_logits)
            right_embedding = getattr(right, "semantic_embeddings", right.particle_logits)
            left_embedding = F.normalize(left_embedding.float(), dim=-1)
            right_embedding = F.normalize(right_embedding.float(), dim=-1)
            semantic = 1.0 - torch.einsum(
                "bhd,bjd->bhj", left_embedding, right_embedding
            )
            semantic_per_sample = (match * semantic).sum(dim=(1, 2))
            if match_mode == "rank_gated":
                semantic_per_sample = semantic_per_sample * confidence.flatten()
            losses.append(semantic_per_sample.mean())
            distances.append((match * physical.detach()).sum(dim=(1, 2)).mean())
            confidence_values.append(confidence.mean())
    return (
        torch.stack(losses).mean(),
        torch.stack(distances).mean(),
        torch.stack(confidence_values).mean(),
    )


def physical_contrastive_loss(
    model,
    output: POMOutput,
    x_dfs: torch.Tensor,
    pair_ids: torch.Tensor,
    labels: torch.Tensor,
    config: dict,
):
    """Make physical energy identify the matching synchronized observation.

    Absolute reconstruction admits generic/compensating solutions.  V5 uses
    an in-batch mismatched DFS as a negative and requires the best explanation
    set to prefer its own observation, without increasing candidate count.
    """
    if x_dfs.shape[0] < 2:
        return output.projection_errors.new_zeros(())
    target = model._target_dfs_distribution(x_dfs)
    batch_size = labels.shape[0]
    num_negatives = max(int(config.get("pom_contrastive_negatives", 1)), 1)
    negative_indices = []
    base_index = torch.arange(batch_size, device=labels.device)
    for candidate in range(num_negatives):
        negative_index = (base_index + candidate + 1) % batch_size
        # Prefer a different-class motion negative.  Multiple deterministic
        # offsets expose V7 to a set of candidate class-orbit collisions.
        for _ in range(batch_size):
            same = labels[negative_index].eq(labels)
            if not same.any():
                break
            negative_index[same] = (negative_index[same] + 1) % batch_size
        negative_indices.append(negative_index)
    rx_coords = model.rx_coord_table[pair_ids]
    q_vectors = model._projection_vectors(
        output.positions, output.orientations, rx_coords
    )
    negative_errors = []
    for negative_index in negative_indices:
        negative_predicted = model._project_dfs(
            q_vectors,
            output.motion_weights[negative_index],
            output.motion_velocities[negative_index],
        )
        negative_per_link = model._per_link_projection_error(
            negative_predicted, target
        )
        negative_errors.append(negative_per_link.mean(dim=-1))
    temperature = max(float(config.get("pom_contrastive_temperature", 0.01)), 1e-5)
    positive = -temperature * (
        torch.logsumexp(-output.projection_errors / temperature, dim=1)
        - math.log(output.projection_errors.shape[1])
    )
    negative_candidates = []
    for errors in negative_errors:
        negative_candidates.append(
            -temperature * (
                torch.logsumexp(-errors / temperature, dim=1)
                - math.log(errors.shape[1])
            )
        )
    margin = float(config.get("pom_contrastive_margin", 0.01))
    negative_bank = torch.stack(negative_candidates, dim=1)
    if bool(config.get("pom_contrastive_collision_safe", False)):
        # A reversed/zero gap is evidence of an observation-space class
        # collision, not a license to distort the latent physics until it is
        # separable.  V7 only tightens already falsifiable, near-boundary
        # negatives and marginalizes genuinely ambiguous ones.
        gaps = negative_bank - positive.unsqueeze(1)
        valid = gaps.detach() > float(
            config.get("pom_contrastive_min_valid_gap", 0.0)
        )
        candidate_losses = F.relu(margin - gaps) * valid.to(gaps)
        return candidate_losses.max(dim=1).values.mean()
    # V5 behavior for one negative; the multi-negative hard-orbit ablation
    # deliberately retains the same uncensored objective.
    negative = negative_bank.min(dim=1).values
    return F.relu(margin + positive - negative).mean()


@torch.no_grad()
def evaluate(model, loader, config, device, use_amp: bool):
    model.eval()
    totals = dict(loss=0.0, classification=0.0, projection=0.0, correct=0, samples=0)
    entropy_sum = 0.0
    operator_max_probability_sum = 0.0
    operator_kl_budget_sum = 0.0
    operator_predictive_gain_sum = 0.0
    operator_admitted_strength_sum = 0.0
    restricted_correction_sum = 0.0
    restricted_min_eigenvalue_sum = 0.0
    restricted_effective_rank_sum = 0.0
    restricted_consensus_sum = 0.0
    observable_moment_sum = 0.0
    observable_first_rank_sum = 0.0
    observable_second_rank_sum = 0.0
    for batch in loader:
        ap, dfs, pair_ids, labels, path_target = unpack(batch, device)
        if labels.numel() == 0:
            continue
        with torch.amp.autocast("cuda", enabled=use_amp):
            if bool(config.get("pom_factorized_particles", False)):
                output = model.forward_factorized(ap, dfs, pair_ids=pair_ids)
            elif bool(config.get("pom_consensus_particles", False)):
                output = model.forward_consensus(ap, dfs, pair_ids=pair_ids)
            elif bool(config.get("pom_strict_loo", False)):
                output = model.forward_loo(ap, dfs, pair_ids=pair_ids)
            else:
                output = model.forward_with_aux(
                    ap,
                    dfs,
                    pair_ids=pair_ids,
                    projection_path_target=path_target,
                )
            loss, classification, projection, _ = losses(output, labels, config)
        count = labels.numel()
        totals["loss"] += float(loss.item()) * count
        totals["classification"] += float(classification.item()) * count
        totals["projection"] += float(projection.item()) * count
        totals["correct"] += int((output.log_probs.argmax(1) == labels).sum().item())
        totals["samples"] += count
        entropy = -(output.operator_weights * output.operator_weights.clamp_min(1e-8).log()).sum(1)
        entropy_sum += float(entropy.sum().item())
        operator_max_probability_sum += float(
            output.operator_weights.max(dim=1).values.sum().item()
        )
        for attribute, accumulator in (
            ("_last_evidence_csmi_operator_kl_budget", "operator_kl_budget_sum"),
            ("_last_evidence_csmi_operator_predictive_gain", "operator_predictive_gain_sum"),
            ("_last_evidence_csmi_operator_admitted_strength", "operator_admitted_strength_sum"),
        ):
            value = getattr(model, attribute, None)
            if value is None:
                continue
            contribution = float(value.detach().float().mean().item()) * count
            if accumulator == "operator_kl_budget_sum":
                operator_kl_budget_sum += contribution
            elif accumulator == "operator_predictive_gain_sum":
                operator_predictive_gain_sum += contribution
            else:
                operator_admitted_strength_sum += contribution
        if output.restricted_correction_norm is not None:
            restricted_correction_sum += float(
                output.restricted_correction_norm.mean(dim=1).sum().item()
            )
        if output.restricted_min_eigenvalue is not None:
            restricted_min_eigenvalue_sum += float(
                output.restricted_min_eigenvalue.mean(dim=1).sum().item()
            )
        if output.restricted_effective_rank is not None:
            restricted_effective_rank_sum += float(
                output.restricted_effective_rank.mean(dim=1).sum().item()
            )
        if output.restricted_consensus is not None:
            restricted_consensus_sum += float(
                output.restricted_consensus.mean(dim=1).sum().item()
            )
        observable_moment_sum += float(
            getattr(
                output,
                "observable_moment_loss",
                output.log_probs.new_zeros(()),
            ).item()
        ) * count
        if output.observable_first_rank is not None:
            observable_first_rank_sum += float(
                output.observable_first_rank.mean(dim=1).sum().item()
            )
        if output.observable_second_rank is not None:
            observable_second_rank_sum += float(
                output.observable_second_rank.mean(dim=1).sum().item()
            )
    count = max(totals["samples"], 1)
    return {
        "loss": totals["loss"] / count,
        "classification_loss": totals["classification"] / count,
        "projection_loss": totals["projection"] / count,
        "accuracy": totals["correct"] / count,
        "operator_entropy": entropy_sum / count,
        "operator_max_probability": operator_max_probability_sum / count,
        "operator_kl_budget": operator_kl_budget_sum / count,
        "operator_predictive_gain": operator_predictive_gain_sum / count,
        "operator_admitted_strength": operator_admitted_strength_sum / count,
        "restricted_correction_norm": restricted_correction_sum / count,
        "restricted_min_eigenvalue": restricted_min_eigenvalue_sum / count,
        "restricted_effective_rank": restricted_effective_rank_sum / count,
        "restricted_consensus": restricted_consensus_sum / count,
        "observable_moment_loss": observable_moment_sum / count,
        "observable_first_rank": observable_first_rank_sum / count,
        "observable_second_rank": observable_second_rank_sum / count,
        "samples": totals["samples"],
    }


@torch.no_grad()
def collect_raw(model, loader, device, use_amp: bool, *, loo: bool) -> dict[str, torch.Tensor]:
    """Collect sufficient statistics once; calibration then needs no model reruns."""
    model.eval()
    buckets: dict[str, list[torch.Tensor]] = {
        "prior_logits": [], "errors": [], "particle_logits": [], "labels": []
    }
    for batch in loader:
        ap, dfs, pair_ids, labels, path_target = unpack(batch, device)
        if labels.numel() == 0:
            continue
        with torch.amp.autocast("cuda", enabled=use_amp):
            output = (
                model.forward_loo(ap, dfs, pair_ids=pair_ids, robust_rho=0.0)
                if loo
                else model.forward_with_aux(
                    ap,
                    dfs,
                    pair_ids=pair_ids,
                    robust_rho=0.0,
                    projection_path_target=path_target,
                )
            )
        buckets["prior_logits"].append(output.prior_logits.float().cpu())
        buckets["errors"].append(output.projection_errors.float().cpu())
        buckets["particle_logits"].append(output.particle_logits.float().cpu())
        buckets["labels"].append(labels.cpu())
    return {key: torch.cat(values, dim=0) for key, values in buckets.items()}


def collect_loo_raw(model, loader, device, use_amp: bool) -> dict[str, torch.Tensor]:
    return collect_raw(model, loader, device, use_amp, loo=True)


def _ece(probabilities: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(dim=1)
    correct = prediction.eq(labels)
    value = probabilities.new_zeros(())
    edges = torch.linspace(0, 1, bins + 1, device=probabilities.device)
    for index in range(bins):
        selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if selected.any():
            value += selected.float().mean() * (
                confidence[selected].mean() - correct[selected].float().mean()
            ).abs()
    return float(value.item())


def _rank_auc(scores: torch.Tensor, positives: torch.Tensor) -> float:
    """Dependency-free AUROC where larger score predicts a positive/error sample."""
    positives = positives.bool()
    n_pos = int(positives.sum())
    n_neg = int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float32)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_raw(
    raw: dict[str, torch.Tensor],
    *,
    temperature: float,
    rho: float = 0.0,
    evidence_reference: float = 0.05,
    evidence_scale: float = 0.01,
) -> dict:
    temperature = max(float(temperature), 1e-6)
    log_prior = torch.log_softmax(raw["prior_logits"], dim=1)
    joint = log_prior - raw["errors"] / temperature
    log_weights = joint - torch.logsumexp(joint, dim=1, keepdim=True)
    weights = log_weights.exp()
    evidence = -temperature * torch.logsumexp(joint, dim=1)
    particle_log_probs = torch.log_softmax(raw["particle_logits"], dim=2)
    log_probs = torch.logsumexp(log_weights.unsqueeze(-1) + particle_log_probs, dim=1)
    mean_log = (weights.unsqueeze(-1) * particle_log_probs).sum(dim=1)
    disagreement = torch.sqrt(
        (weights.unsqueeze(-1) * (particle_log_probs - mean_log.unsqueeze(1)).pow(2))
        .sum(dim=1)
        .clamp_min(1e-8)
    )
    if rho > 0:
        gate = torch.sigmoid(
            (evidence - float(evidence_reference)) / max(float(evidence_scale), 1e-6)
        ).unsqueeze(-1)
        log_probs = torch.log_softmax(log_probs - float(rho) * gate * disagreement, dim=1)
    probabilities = log_probs.exp()
    labels = raw["labels"]
    predictions = probabilities.argmax(dim=1)
    correct = predictions.eq(labels)
    entropy = -(weights * log_weights).sum(dim=1)
    weighted_projection = (weights * raw["errors"]).sum(dim=1)
    return {
        "accuracy": float(correct.float().mean()),
        "nll": float(F.nll_loss(log_probs, labels)),
        "ece": _ece(probabilities, labels),
        "projection_loss": float(weighted_projection.mean()),
        "operator_entropy": float(entropy.mean()),
        "evidence_mean": float(evidence.mean()),
        "evidence_correct": float(evidence[correct].mean()) if correct.any() else float("nan"),
        "evidence_incorrect": float(evidence[~correct].mean()) if (~correct).any() else float("nan"),
        "evidence_error_auroc": _rank_auc(evidence, ~correct),
        "mean_disagreement": float(disagreement.mean()),
        "log_probs": log_probs,
        "evidence": evidence,
        "disagreement": disagreement,
    }


def score_hybrid_raw(
    full_raw: dict[str, torch.Tensor],
    loo_raw: dict[str, torch.Tensor],
    *,
    full_temperature: float,
    loo_temperature: float,
    rho: float,
    evidence_reference: float,
    evidence_scale: float,
) -> dict:
    """Use all links for semantics and LOO folds only for operator-risk evidence."""
    full = score_raw(full_raw, temperature=full_temperature)
    loo = score_raw(loo_raw, temperature=loo_temperature)
    gate = torch.sigmoid(
        (loo["evidence"] - float(evidence_reference))
        / max(float(evidence_scale), 1e-6)
    ).unsqueeze(-1)
    log_probs = torch.log_softmax(
        full["log_probs"] - float(rho) * gate * loo["disagreement"], dim=1
    )
    probabilities = log_probs.exp()
    labels = full_raw["labels"]
    predictions = probabilities.argmax(dim=1)
    correct = predictions.eq(labels)
    evidence = loo["evidence"]
    return {
        "accuracy": float(correct.float().mean()),
        "nll": float(F.nll_loss(log_probs, labels)),
        "ece": _ece(probabilities, labels),
        "projection_loss": loo["projection_loss"],
        "operator_entropy": loo["operator_entropy"],
        "evidence_mean": float(evidence.mean()),
        "evidence_correct": float(evidence[correct].mean()) if correct.any() else float("nan"),
        "evidence_incorrect": float(evidence[~correct].mean()) if (~correct).any() else float("nan"),
        "evidence_error_auroc": _rank_auc(evidence, ~correct),
        "mean_disagreement": loo["mean_disagreement"],
        "log_probs": log_probs,
        "evidence": evidence,
    }


def calibrate_on_source(raw: dict[str, torch.Tensor], config: dict) -> dict:
    temperatures = config.get(
        "pom_calibration_temperatures",
        [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12],
    )
    candidates = [score_raw(raw, temperature=float(t)) for t in temperatures]
    best_index = min(range(len(candidates)), key=lambda i: candidates[i]["nll"])
    temperature = float(temperatures[best_index])
    base = candidates[best_index]
    evidence = base["evidence"]
    q25, median, q75 = torch.quantile(evidence, torch.tensor([0.25, 0.5, 0.75])).tolist()
    evidence_scale = max(q75 - q25, 1e-3)
    rhos = config.get("pom_calibration_rhos", [0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    robust_candidates = [
        score_raw(
            raw,
            temperature=temperature,
            rho=float(rho),
            evidence_reference=median,
            evidence_scale=evidence_scale,
        )
        for rho in rhos
    ]
    # Select accuracy first and NLL only as a deterministic tie-breaker.
    best_rho_index = max(
        range(len(robust_candidates)),
        key=lambda i: (robust_candidates[i]["accuracy"], -robust_candidates[i]["nll"]),
    )
    return {
        "temperature": temperature,
        "rho": float(rhos[best_rho_index]),
        "evidence_reference": float(median),
        "evidence_scale": float(evidence_scale),
        "source_uncalibrated": score_raw(
            raw, temperature=1.0 / float(config.get("pom_projection_posterior_scale", 20.0))
        ),
        "source_calibrated": base,
        "source_robust": robust_candidates[best_rho_index],
    }


def calibrate_hybrid_on_source(
    full_raw: dict[str, torch.Tensor], loo_raw: dict[str, torch.Tensor], config: dict
) -> dict:
    temperatures = config.get(
        "pom_calibration_temperatures",
        [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12],
    )
    full_candidates = [score_raw(full_raw, temperature=float(t)) for t in temperatures]
    loo_candidates = [score_raw(loo_raw, temperature=float(t)) for t in temperatures]
    full_index = min(range(len(temperatures)), key=lambda i: full_candidates[i]["nll"])
    loo_index = min(range(len(temperatures)), key=lambda i: loo_candidates[i]["nll"])
    full_temperature = float(temperatures[full_index])
    loo_temperature = float(temperatures[loo_index])
    evidence = loo_candidates[loo_index]["evidence"]
    q25, median, q75 = torch.quantile(evidence, torch.tensor([0.25, 0.5, 0.75])).tolist()
    scale = max(q75 - q25, 1e-3)
    rhos = config.get(
        "pom_calibration_rhos", [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
    )
    candidates = [
        score_hybrid_raw(
            full_raw,
            loo_raw,
            full_temperature=full_temperature,
            loo_temperature=loo_temperature,
            rho=float(rho),
            evidence_reference=median,
            evidence_scale=scale,
        )
        for rho in rhos
    ]
    best = max(
        range(len(candidates)), key=lambda i: (candidates[i]["accuracy"], -candidates[i]["nll"])
    )
    return {
        "full_temperature": full_temperature,
        "loo_temperature": loo_temperature,
        "rho": float(rhos[best]),
        "evidence_reference": float(median),
        "evidence_scale": float(scale),
        "source_full_calibrated": full_candidates[full_index],
        "source_hybrid_robust": candidates[best],
    }


def serializable_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if not torch.is_tensor(value)}


def train_pom(
    config_path: str,
    max_steps_override: int | None = None,
    overrides: dict | None = None,
) -> dict:
    train_loader, val_loader, test_loader, config = create_research_dataloaders(
        config_path, overrides=overrides
    )
    source_validation_disabled = val_loader is None
    additional_test_loaders = create_additional_research_test_loaders(config)
    primary_test_name = str(config.get("primary_test_name", "primary"))
    if primary_test_name in additional_test_loaders:
        raise ValueError(
            f"primary_test_name {primary_test_name!r} duplicates an additional layout."
        )
    report_test_loaders = {
        primary_test_name: test_loader,
        **additional_test_loaders,
    }
    if str(config.get("pom_model_version", "v3")) == "v31":
        from src.projection_frame_completion import (
            select_projection_frame_completion,
        )

        base_layouts = [
            [int(value) for value in layout]
            for layout in config.get("train_antenna_layouts", [])
        ]
        completion = select_projection_frame_completion(
            base_layouts,
            candidate_receivers=config.get(
                "pom_projection_frame_candidate_receivers"
            ),
            sensing_box=config.get(
                "pom_projection_frame_sensing_box",
                [-1.5, -0.5, -1.5, -0.5],
            ),
            grid_size=int(
                config.get("pom_projection_frame_grid_size", 7)
            ),
            deficiency_threshold=float(
                config.get(
                    "pom_projection_frame_deficiency_threshold",
                    0.10,
                )
            ),
            minimum_support_gain=float(
                config.get(
                    "pom_projection_frame_minimum_support_gain",
                    0.05,
                )
            ),
        )
        config["pom_projection_frame_completion"] = completion.to_dict()
        if completion.recommended_layout is not None:
            completed_layouts = base_layouts + [
                list(completion.recommended_layout)
            ]
            completion_overrides = dict(overrides or {})
            completion_overrides["train_antenna_layouts"] = completed_layouts
            (
                train_loader,
                val_loader,
                test_loader,
                completed_config,
            ) = create_research_dataloaders(
                config_path,
                overrides=completion_overrides,
            )
            completed_config["pom_projection_frame_completion"] = (
                completion.to_dict()
            )
            completed_config["pom_projection_frame_original_layouts"] = (
                base_layouts
            )
            config = completed_config
        print(
            json.dumps(
                {
                    "v31_projection_frame_completion": (
                        completion.to_dict()
                    )
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    curriculum_train_loader = None
    curriculum_switch_step = int(
        config.get("pom_frame_curriculum_switch_step", 0)
    )
    curriculum_original_layouts = config.get(
        "pom_frame_curriculum_original_layouts"
    )
    if curriculum_switch_step > 0:
        if not curriculum_original_layouts:
            raise ValueError(
                "pom_frame_curriculum_switch_step requires "
                "pom_frame_curriculum_original_layouts."
            )
        original_overrides = dict(overrides or {})
        original_overrides["train_antenna_layouts"] = (
            curriculum_original_layouts
        )
        (
            curriculum_train_loader,
            original_val_loader,
            original_test_loader,
            _,
        ) = create_research_dataloaders(
            config_path, overrides=original_overrides
        )
        # Checkpoint selection must measure the actual source experiment, not
        # the temporary well-conditioned support-completion curriculum.
        val_loader = original_val_loader
        test_loader = original_test_loader
        config["pom_frame_curriculum_augmented_train_samples"] = len(
            train_loader.dataset
        )
        config["pom_frame_curriculum_original_train_samples"] = len(
            curriculum_train_loader.dataset
        )
    if config.get("precomputed_branch", "both") != "both":
        raise ValueError("The first POM implementation requires precomputed_branch: both.")
    seed = int(config.get("seed", 2026))
    seed_everything(seed)
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model_version = str(config.get("pom_model_version", "v3"))
    if model_version == "v6_8":
        from src.v6_8_data_consistent_model import v6_8_model_from_config

        model = v6_8_model_from_config(config).to(device)
    elif model_version == "v6_9":
        from src.v6_9_fiber_semantic_model import v6_9_model_from_config

        model = v6_9_model_from_config(config).to(device)
    elif model_version == "v7":
        from src.v7_observable_transport_model import v7_model_from_config

        model = v7_model_from_config(config).to(device)
    elif model_version == "v7_split":
        from src.v7_split_motion_model import v7_split_model_from_config

        model = v7_split_model_from_config(config).to(device)
    elif model_version == "v7_moment":
        from src.v7_moment_observable_model import v7_moment_model_from_config

        model = v7_moment_model_from_config(config).to(device)
    elif model_version == "v7_2":
        from src.v7_2_analytic_factorization_model import v7_2_model_from_config

        model = v7_2_model_from_config(config).to(device)
    elif model_version == "v7_3":
        from src.v7_3_physics_semantic_model import v7_3_model_from_config

        model = v7_3_model_from_config(config).to(device)
    elif model_version == "v7_4":
        from src.v7_4_fiber_projection_model import v7_4_model_from_config

        model = v7_4_model_from_config(config).to(device)
    elif model_version == "v7_5":
        from src.v7_5_fiber_tangent_model import v7_5_model_from_config

        model = v7_5_model_from_config(config).to(device)
    elif model_version == "v7_6":
        from src.v7_6_motion_support_model import v7_6_model_from_config

        model = v7_6_model_from_config(config).to(device)
    elif model_version == "v7_7":
        from src.v7_7_observability_fusion_model import v7_7_model_from_config

        model = v7_7_model_from_config(config).to(device)
    elif model_version == "v7_8":
        from src.v7_8_annealed_observability_model import v7_8_model_from_config

        model = v7_8_model_from_config(config).to(device)
    elif model_version == "v7_9":
        from src.v7_9_rank_calibrated_model import v7_9_model_from_config

        model = v7_9_model_from_config(config).to(device)
    elif model_version == "v7_10":
        from src.v7_10_reliable_observability_model import v7_10_model_from_config

        model = v7_10_model_from_config(config).to(device)
    elif model_version == "v7_18":
        from src.v7_18_particle_quotient_model import v7_18_model_from_config

        model = v7_18_model_from_config(config).to(device)
    elif model_version == "v7_20":
        from src.v7_20_relational_quotient_model import v7_20_model_from_config

        model = v7_20_model_from_config(config).to(device)
    elif model_version == "v7_21":
        from src.v7_21_observability_quotient_model import v7_21_model_from_config

        model = v7_21_model_from_config(config).to(device)
    elif model_version == "v7_22":
        from src.v7_22_spectral_observability_model import v7_22_model_from_config

        model = v7_22_model_from_config(config).to(device)
    elif model_version == "v7_23":
        from src.v7_23_semantic_physical_moment_model import v7_23_model_from_config

        model = v7_23_model_from_config(config).to(device)
    elif model_version == "v7_24":
        from src.v7_24_semantic_physical_atom_model import v7_24_model_from_config

        model = v7_24_model_from_config(config).to(device)
    elif model_version == "v7_25":
        from src.v7_25_semantic_physical_residual_model import v7_25_model_from_config

        model = v7_25_model_from_config(config).to(device)
    elif model_version == "v7_26":
        from src.v7_26_motion_measure_transport_model import v7_26_model_from_config

        model = v7_26_model_from_config(config).to(device)
    elif model_version == "v7_27":
        from src.v7_27_motion_measure_fourier_model import v7_27_model_from_config

        model = v7_27_model_from_config(config).to(device)
    elif model_version == "v11_3":
        from src.v11_3_projection_expert_model import v11_3_model_from_config

        model = v11_3_model_from_config(config).to(device)
    elif model_version in {"v21", "v35"}:
        from src.v21_task_equivalent_posterior_model import v21_model_from_config

        model = v21_model_from_config(config).to(device)
    elif model_version == "v22":
        from src.v22_fiber_posterior_predictive_model import v22_model_from_config

        model = v22_model_from_config(config).to(device)
    elif model_version == "v23":
        from src.v23_credible_fiber_retraction_model import v23_model_from_config

        model = v23_model_from_config(config).to(device)
    elif model_version == "v24":
        from src.v24_fiber_predictive_quadrature_model import v24_model_from_config

        model = v24_model_from_config(config).to(device)
    elif model_version == "v26":
        from src.v26_observable_posterior_model import v26_model_from_config

        model = v26_model_from_config(config).to(device)
    elif model_version == "v26_support":
        from src.v26_support_posterior_model import v26_support_model_from_config

        model = v26_support_model_from_config(config).to(device)
    elif model_version == "v27":
        from src.v27_information_projection_model import v27_model_from_config

        model = v27_model_from_config(config).to(device)
    elif model_version == "v27_1":
        from src.v27_1_motion_measure_projection_model import (
            v27_1_model_from_config,
        )

        model = v27_1_model_from_config(config).to(device)
    elif model_version == "v27_2":
        from src.v27_2_observable_proximal_teacher_model import (
            v27_2_model_from_config,
        )

        model = v27_2_model_from_config(config).to(device)
    elif model_version == "v28":
        from src.v28_paired_projection_field_model import v28_model_from_config

        model = v28_model_from_config(config).to(device)
    elif model_version == "v28_1":
        # The learned V28 view decoder was falsified by the old dual-link
        # control. V28.1 keeps the exact V3-W1 model and changes only its
        # source-training physical test across synchronized layouts.
        model = pom_model_from_config(config).to(device)
    elif model_version in {"v29", "v29_1", "v29_2"}:
        model = pom_model_from_config(config).to(device)
    elif model_version == "v30":
        from src.v30_pfig_model import v30_pfig_model_from_config

        model = v30_pfig_model_from_config(config).to(device)
    elif model_version == "v30.1":
        from src.v30_1_pfig_quotient_model import (
            v30_1_pfig_quotient_model_from_config,
        )

        model = v30_1_pfig_quotient_model_from_config(config).to(device)
    elif model_version == "v30.1-q":
        from src.v30_1_quotient_ablation_model import (
            v30_1_quotient_ablation_model_from_config,
        )

        model = v30_1_quotient_ablation_model_from_config(config).to(device)
    elif model_version == "v30.2":
        from src.v30_2_gauge_residual_model import (
            v30_2_gauge_residual_model_from_config,
        )

        model = v30_2_gauge_residual_model_from_config(config).to(device)
    elif model_version == "v31":
        # V31 changes the physical support of the inverse problem, not the
        # V3-W1 semantic atom architecture.  This keeps the classifier and
        # optimization budget exactly controlled.
        model = pom_model_from_config(config).to(device)
    else:
        model = pom_model_from_config(config).to(device)

    initialization_checkpoint = config.get("pom_initialization_checkpoint")
    if initialization_checkpoint:
        checkpoint_path = Path(initialization_checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path(config_path).resolve().parent / checkpoint_path
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        initialization_prefixes = tuple(
            str(prefix)
            for prefix in config.get("pom_initialization_prefixes", [])
        )
        if initialization_prefixes:
            state = {
                key: value
                for key, value in state.items()
                if key.startswith(initialization_prefixes)
            }
            if not state:
                raise RuntimeError(
                    "Initialization checkpoint contains none of the requested "
                    f"prefixes: {initialization_prefixes}"
                )
            incompatible = model.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    "Unexpected keys in prefix initialization: "
                    f"{list(incompatible.unexpected_keys)}"
                )
            print(
                json.dumps(
                    {
                        "loaded_initialization_checkpoint": str(checkpoint_path),
                        "loaded_prefixes": initialization_prefixes,
                        "loaded_tensors": len(state),
                    }
                ),
                flush=True,
            )
            state = None
        strict_initialization = bool(config.get("pom_initialization_strict", True))
        if state is not None:
            incompatible = model.load_state_dict(state, strict=strict_initialization)
        if state is not None and not strict_initialization:
            unexpected = list(incompatible.unexpected_keys)
            allowed_missing_prefixes = (
                "v720_", "v723_", "v724_", "v725_", "v726_", "v727_",
                "cross_reynolds_vector_factor_head.",
            )
            if bool(config.get("pom_evidence_csmi_exact_k3_prior", False)):
                allowed_missing_prefixes = (
                    *allowed_missing_prefixes,
                    "canonical_neural_evidence_head.",
                    "evidence_csmi_task_intertwiner_raw",
                )
            if str(
                config.get("pom_k3_out_of_plane_fiber_mode", "none")
            ) != "none":
                # Point/Fiber-K3 are exact nested extensions of a trained K3:
                # every established tensor must load, while only the new
                # conditional-fiber reporter and its zero-initialized map into
                # the existing classifier hidden state may be absent.
                allowed_missing_prefixes = (
                    *allowed_missing_prefixes,
                    "k3_fiber_decoder.",
                    "k3_fiber_to_hidden.",
                )
            non_v720_missing = [
                key for key in incompatible.missing_keys
                if not key.startswith(allowed_missing_prefixes)
            ]
            if unexpected or non_v720_missing:
                raise RuntimeError(
                    "Unsafe non-strict initialization: "
                    f"missing={non_v720_missing}, unexpected={unexpected}"
                )
        if state is not None:
            print(json.dumps({"loaded_initialization_checkpoint": str(checkpoint_path)}), flush=True)

    if bool(config.get("pom_gi_stage2_freeze", False)):
        # Gauge-identification Stage 2: preserve the already learned task
        # coordinate and hidden-operator hypotheses.  Only the shared link
        # encoder and the degree-two report map may move.  Frozen downstream
        # modules still pass classification gradients back to these tensors.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainable_prefixes = (
            "signal_encoder.branch_ap.",
            "signal_encoder.branch_dfs.",
            "signal_encoder.ap_dfs_proj.",
            "canonical_neural_evidence_head.",
        )
        for name, parameter in model.named_parameters():
            if name.startswith(trainable_prefixes):
                parameter.requires_grad_(True)
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_names:
            raise RuntimeError("GI Stage 2 found no trainable report parameters")
        config["pom_gi_stage2_trainable_parameters"] = trainable_names
        print(
            json.dumps(
                {
                    "gauge_identification_stage2": True,
                    "trainable_tensors": len(trainable_names),
                }
            ),
            flush=True,
        )

    if bool(config.get("pom_freeze_k3_for_exact_evidence", False)):
        if not bool(config.get("pom_evidence_csmi_exact_k3_prior", False)):
            raise ValueError(
                "pom_freeze_k3_for_exact_evidence requires the exact K3 prior"
            )
        # The trained K3 measure and decision rule are the protected empirical
        # prior.  Only the shared link-likelihood map may learn.  Hence beta=0
        # remains the exact checkpoint function throughout training, while
        # beta>0 can depart from it only through the analytic information sum.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        evidence_head = getattr(model, "canonical_neural_evidence_head", None)
        if evidence_head is None:
            raise RuntimeError("exact evidence model has no likelihood head")
        for parameter in evidence_head.parameters():
            parameter.requires_grad_(True)
        print(
            json.dumps(
                {
                    "frozen_exact_k3_prior": True,
                    "trainable_tensors": sum(
                        parameter.requires_grad
                        for parameter in model.parameters()
                    ),
                }
            ),
            flush=True,
        )

    if bool(config.get("pom_freeze_for_exact_evidence_intertwiner", False)):
        if not bool(config.get("pom_evidence_csmi_exact_k3_prior", False)):
            raise ValueError(
                "pom_freeze_for_exact_evidence_intertwiner requires the "
                "exact K3 prior"
            )
        if not bool(config.get("pom_evidence_csmi_task_intertwiner", False)):
            raise ValueError(
                "pom_freeze_for_exact_evidence_intertwiner requires the "
                "task intertwiner"
            )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        intertwiner = getattr(
            model, "evidence_csmi_task_intertwiner_raw", None
        )
        if intertwiner is None:
            raise RuntimeError("exact evidence model has no task intertwiner")
        intertwiner.requires_grad_(True)
        print(
            json.dumps(
                {
                    "frozen_proper_evidence_and_k3": True,
                    "trainable_tensors": 1,
                    "trainable_scalars": int(intertwiner.numel()),
                }
            ),
            flush=True,
        )

    if bool(config.get("pom_freeze_except_motion_classifier", False)):
        # Stage-two causal adaptation: the learned inverse and every physical
        # proposal are immutable.  Only the pre-existing K3 decision boundary
        # learns to read the deterministic physics-projected measure.  This
        # prevents labels from teaching the encoder how to game the verifier
        # and adds no parameters or inference modules.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.motion_classifier.parameters():
            parameter.requires_grad_(True)
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_names or any(
            not name.startswith("motion_classifier.")
            for name in trainable_names
        ):
            raise RuntimeError(
                "Frozen physical adaptation must train only motion_classifier"
            )
        config["pom_frozen_adaptation_trainable_parameters"] = trainable_names
        model.eval()
        model.motion_classifier.train()
        print(
            json.dumps(
                {
                    "frozen_k3_classifier_adaptation": True,
                    "trainable_tensors": len(trainable_names),
                }
            ),
            flush=True,
        )

    if bool(config.get("pom_freeze_vector_factor_backbone", False)):
        # Vector-Factor Stage A extracts a physical interface from an already
        # trained K3 representation.  No label-free objective may rewrite the
        # semantic carrier: only the tiny link-local 2-D report head is live.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        vector_head = getattr(model, "cross_reynolds_vector_factor_head", None)
        if vector_head is None:
            raise RuntimeError("vector-factor Stage A report head is missing")
        for parameter in vector_head.parameters():
            parameter.requires_grad_(True)
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_names or any(
            not name.startswith("cross_reynolds_vector_factor_head.")
            for name in trainable_names
        ):
            raise RuntimeError(
                "vector-factor Stage A must train only its report head"
            )
        config["pom_vector_factor_trainable_parameters"] = trainable_names
        print(
            json.dumps(
                {
                    "frozen_k3_vector_factor_stage_a": True,
                    "trainable_tensors": len(trainable_names),
                }
            ),
            flush=True,
        )

    if bool(config.get("pom_freeze_cross_reynolds_report", False)):
        # Stage B of GF-CSMI: gesture labels may train the hidden-state
        # proposal, analytic decoder and classifier, but they cannot rewrite
        # the label-free RF measurement coordinate calibrated in Stage A.
        frozen_prefixes = (
            "signal_encoder.",
            "canonical_neural_evidence_head.",
        )
        frozen_names = []
        for name, parameter in model.named_parameters():
            if name.startswith(frozen_prefixes):
                parameter.requires_grad_(False)
                frozen_names.append(name)
        if not frozen_names:
            raise RuntimeError(
                "GF-CSMI Stage B found no physical report parameters to freeze"
            )
        config["pom_frozen_cross_reynolds_report_parameters"] = frozen_names
        print(
            json.dumps(
                {
                    "frozen_cross_reynolds_report": True,
                    "frozen_tensors": len(frozen_names),
                }
            ),
            flush=True,
        )

    operator_predictive_transport_weight = float(
        config.get("pom_operator_predictive_transport_weight", 0.0)
    )
    operator_predictive_transport_head = None
    operator_predictive_transport_feature_outputs = []
    operator_predictive_transport_feature_hook = None
    if operator_predictive_transport_weight < 0.0:
        raise ValueError(
            "pom_operator_predictive_transport_weight must be non-negative"
        )
    if operator_predictive_transport_weight > 0.0:
        if not bool(config.get("pom_crossfit_cvar", False)):
            raise ValueError(
                "OPT-M6 is a LOO transport certificate and requires "
                "pom_crossfit_cvar=true."
            )
        feature_dim = int(
            config.get("pom_operator_predictive_transport_feature_dim", 192)
        )
        operator_predictive_transport_head = (
            OperatorPredictiveTransportHead(feature_dim).to(device)
        )
        config["pom_operator_predictive_transport_parameter_delta"] = (
            operator_predictive_transport_parameter_count(
                operator_predictive_transport_head
            )
        )
        pair_projector = getattr(
            getattr(model, "signal_encoder", None), "ap_dfs_proj", None
        )
        if pair_projector is None:
            raise RuntimeError(
                "OPT-M6 could not find the established shared pair projector."
            )

        def capture_operator_predictive_transport_feature(
            _module, _inputs, feature
        ):
            if (
                torch.is_tensor(feature)
                and feature.ndim == 3
                and feature.shape[-1] == feature_dim
            ):
                operator_predictive_transport_feature_outputs.append(feature)

        operator_predictive_transport_feature_hook = (
            pair_projector.register_forward_hook(
                capture_operator_predictive_transport_feature
            )
        )
        print(
            json.dumps(
                {
                    "operator_predictive_transport_m6": True,
                    "training_only": True,
                    "added_view_feature_role": (
                        "layer_normalized_added_minus_retained_contrast_only"
                    ),
                    "parameter_delta": config[
                        "pom_operator_predictive_transport_parameter_delta"
                    ],
                }
            ),
            flush=True,
        )

    v717_enabled = model_version == "v7_17"
    v719_enabled = model_version == "v7_19"
    v723_enabled = model_version in {"v7_23", "v7_24", "v7_25"}
    v726_enabled = model_version in {"v7_26", "v7_27"}
    paired_field_enabled = (
        float(config.get("pom_paired_projection_field_weight", 0.0)) > 0.0
    )
    fiber_intersection_enabled = (
        float(config.get("pom_fiber_intersection_weight", 0.0)) > 0.0
    )
    gauge_identification_enabled = (
        float(config.get("pom_operator_gauge_identification_weight", 0.0)) > 0.0
        or float(config.get("pom_within_layout_singleton_gi_weight", 0.0)) > 0.0
    )
    if paired_field_enabled and not hasattr(model, "render_projection_field"):
        raise ValueError(
            "pom_paired_projection_field_weight requires model version v28"
        )
    fixed_feature_physics = v717_enabled or (
        v723_enabled and float(config.get("v717_feature_weight", 0.0)) > 0
    )
    if fixed_feature_physics:
        # The source-trained DFS branch is the fixed observation metric.  It
        # still supplies the established V5 pair features, but its parameters
        # and BatchNorm statistics cannot adapt to make the new loss easier.
        for parameter in model.signal_encoder.branch_dfs.parameters():
            parameter.requires_grad_(False)
        model.signal_encoder.branch_dfs.eval()
    if v723_enabled or v726_enabled:
        if model_version == "v7_24":
            head_parameters = list(model.v724_atom_encoder.parameters()) + list(
                model.v724_classifier.parameters()
            )
        elif model_version == "v7_25":
            head_parameters = list(model.v725_atom_encoder.parameters()) + list(
                model.v725_readout.parameters()
            )
        elif model_version == "v7_23":
            head_parameters = list(model.v723_moment_classifier.parameters())
        elif model_version == "v7_26":
            head_parameters = list(model.v726_trajectory_encoder.parameters()) + list(
                model.v726_readout.parameters()
            )
        else:
            head_parameters = list(model.v727_link_encoder.parameters()) + list(
                model.v727_readout.parameters()
            )
        head_ids = {id(parameter) for parameter in head_parameters}
        base_parameters = [
            parameter for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": base_parameters, "lr": float(config.get("learning_rate", 1e-5))},
                {"params": head_parameters, "lr": float(config.get("v723_head_learning_rate", 5e-4))},
            ],
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
    else:
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=float(config.get("learning_rate", 1e-4)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
    if operator_predictive_transport_head is not None:
        # Training-only parameters intentionally stay outside model.state_dict
        # so every saved checkpoint remains a strict, deployable M6 checkpoint.
        optimizer.add_param_group(
            {
                "params": list(operator_predictive_transport_head.parameters()),
                "lr": float(config.get("learning_rate", 1e-4)),
                "weight_decay": float(config.get("weight_decay", 1e-4)),
            }
        )
    max_steps = int(max_steps_override or config.get("max_train_steps", 1500))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.get("lr_milestones_steps", [600, 1000, 1300])),
        gamma=float(config.get("lr_gamma", 0.1)),
    )
    eval_every = int(config.get("eval_every_steps", 100))
    eval_start_step = int(config.get("eval_start_step", 1))
    if not 1 <= eval_start_step <= max_steps:
        raise ValueError(
            "eval_start_step must be within "
            f"[1, {max_steps}], got {eval_start_step}."
        )
    source_selection_start_step = int(
        config.get("source_selection_start_step", 1)
    )
    if not 1 <= source_selection_start_step <= max_steps:
        raise ValueError(
            "source_selection_start_step must be within "
            f"[1, {max_steps}], got {source_selection_start_step}."
        )
    target_report_start_step = int(
        config.get("target_report_start_step", max_steps + 1)
    )
    if target_report_start_step <= max_steps and target_report_start_step < 1:
        raise ValueError("target_report_start_step must be positive.")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output_dir = Path(config.get("output_dir", "results/pom/default"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_policy = str(config.get("checkpoint_policy", "best_and_final"))
    if checkpoint_policy not in {"best_and_final", "best_only", "final_only"}:
        raise ValueError(
            "checkpoint_policy must be 'best_and_final', 'best_only' or "
            f"'final_only', got {checkpoint_policy!r}."
        )
    periodic_checkpoint_steps = {
        int(step) for step in config.get("save_checkpoint_steps", [])
        if 0 < int(step) <= max_steps
    }
    if checkpoint_policy in {"best_only", "final_only"}:
        periodic_checkpoint_steps.clear()
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    iterator = iter(train_loader)
    history = []
    best_accuracy = -1.0
    best_step = 0
    best_state = None
    start = time.time()
    window = dict(
        loss=0.0, cls=0.0, proj=0.0, div=0.0,
        joint_motion_envelope=0.0,
        crossfit=0.0, isolated_semantic_fiber_loo=0.0,
        loo_phase=0.0, full_phase=0.0,
        loo_bayes=0.0, loo_bayes_predictive=0.0,
        loo_bayes_update=0.0, loo_bayes_entropy_drop=0.0,
        loo_bayes_observability=0.0,
        loo_bayes_epistemic_trace=0.0,
        loo_bayes_heldout_contraction=0.0,
        loo_bayes_null_variance=0.0,
        loo_moment_contraction=0.0,
        loo_projected_moment_predictive=0.0,
        operator_tail=0.0, contrastive=0.0,
        fiber=0.0, fiber_distance=0.0, fiber_confidence=0.0,
        geometry=0.0, geometry_gap=0.0, geometry_accuracy=0.0,
        physical_semantic=0.0, physical_semantic_entropy=0.0,
        temporal_contrast=0.0, temporal_gap=0.0,
        v717_mask=0.0, v717_mask_kl=0.0,
        v717_feature=0.0, v717_geometry=0.0,
        v717_geometry_gap=0.0, v717_geometry_accuracy=0.0,
        v719_gauge=0.0,
        restricted_correction=0.0,
        restricted_min_eigenvalue=0.0,
        restricted_effective_rank=0.0,
        restricted_consensus=0.0,
        restricted_witness_semantic=0.0,
        semantic_physics_cosine=0.0,
        physics_gradient_scale=0.0,
        semantic_gradient_norm=0.0,
        projected_physics_gradient_norm=0.0,
        physics_conflict=0.0,
        physical_link_agreement=0.0,
        semantic_projection_fraction=0.0,
        physics_homotopy_factor=0.0,
        event_orbit=0.0,
        event_observable_posterior=0.0,
        paired_projection_field=0.0,
        cross_layout_physics=0.0,
        fiber_intersection=0.0,
        fiber_intersection_union=0.0,
        fiber_intersection_quotient=0.0,
        gauge_identification=0.0,
        gauge_identification_raw=0.0,
        gauge_identification_rank=0.0,
        fiber_curvature=0.0,
        minimum_action=0.0,
        time_reversal=0.0,
        time_reversal_moment=0.0,
        operator_predictive_transport=0.0,
        operator_predictive_transport_target=0.0,
        operator_predictive_transport_path=0.0,
        operator_predictive_transport_coefficient=0.0,
        operator_predictive_transport_complementarity=0.0,
        operator_predictive_transport_max_speed=0.0,
        operator_predictive_transport_shuffled_geometry=0.0,
        operator_predictive_transport_geometry_advantage=0.0,
        operator_predictive_transport_complementarity_response=0.0,
        time_reversal_order=0.0,
        stationary_moment_quotient=0.0,
        projective_moment_ray=0.0,
        relative_projection_relation=0.0,
        relative_projection_geometry_order=0.0,
        geometry_response_relation=0.0,
        geometry_response_counterfactual=0.0,
        geometry_counterfactual_win_rate=0.0,
        geometry_counterfactual_authority=0.0,
        projection_quotient_subspace=0.0,
        projection_quotient_observed_rank=0.0,
        projection_quotient_predicted_rank=0.0,
        so2_motion_orbit=0.0,
        so2_motion_orbit_rank=0.0,
        so2_motion_orbit_authority=0.0,
        rank_aware_dpc_moment=0.0,
        rank_aware_dpc_first_authority=0.0,
        rank_aware_dpc_second_authority=0.0,
        operator_fiber_orbit=0.0,
        speed_lower_bound=0.0,
        latent_action=0.0,
        observable_action_lower_bound=0.0,
        excess_action=0.0,
        minimum_action_weak_evidence_weight=0.0,
        operator_family_coverage=0.0,
        observable_moment=0.0,
        observable_first_rank=0.0,
        observable_second_rank=0.0,
        dynamic_frame_reliability=0.0,
        cross_reynolds_repeat_calibration=0.0,
        cross_reynolds_mean_report_precision=0.0,
        cross_reynolds_gauge_fix=0.0,
        cross_reynolds_gauge_correct_error=0.0,
        cross_reynolds_gauge_counterfactual_error=0.0,
        cross_reynolds_gauge_win_rate=0.0,
        frame_certificate=0.0,
        frame_certificate_width=0.0,
        frame_certificate_upper=0.0,
        frame_certificate_correction=0.0,
        frame_certificate_condition=0.0,
        frame_certificate_inactive=0.0,
        null_motion=0.0,
        null_motion_quiet_support=0.0,
        null_motion_activity=0.0,
        null_motion_condition=0.0,
        null_motion_energy=0.0,
        geometry_rest=0.0,
        geometry_rest_active=0.0,
        geometry_rest_min_eigenvalue=0.0,
        geometry_rest_latent_energy=0.0,
        geometry_rest_upper=0.0,
        quotient_action=0.0,
        quotient_carrier_action=0.0,
        quotient_split_action=0.0,
        measure_dynamics=0.0,
        measure_dynamics_mass=0.0,
        measure_dynamics_carrier=0.0,
        measure_dynamics_covariance=0.0,
        measure_dynamics_third=0.0,
        measure_dynamics_support=0.0,
        measure_dynamics_first_authority=0.0,
        measure_dynamics_second_authority=0.0,
        physics_adapter_displacement=0.0,
        physics_adapter_min_singular=0.0,
        physics_adapter_max_singular=0.0,
        uot_full_feasibility=0.0,
        uot_full_feasible_fraction=0.0,
        uot_full_raw_transport=0.0,
        uot_full_radius=0.0,
        uot_set_loo=0.0,
        uot_set_loo_source_energy=0.0,
        uot_set_loo_held_out_energy=0.0,
        moment_full_feasibility=0.0,
        moment_full_first_violation=0.0,
        moment_full_second_violation=0.0,
        moment_full_reliability=0.0,
        moment_full_first_rank=0.0,
        moment_full_second_rank=0.0,
        moment_set_loo=0.0,
        moment_set_loo_source_energy=0.0,
        moment_set_loo_held_out_energy=0.0,
        moment_set_loo_observability=0.0,
        support_full_feasibility=0.0,
        support_full_quantization=0.0,
        support_full_reliability=0.0,
        support_full_rank=0.0,
        support_set_loo=0.0,
        support_set_loo_source_energy=0.0,
        support_set_loo_held_out_energy=0.0,
        support_set_loo_observability=0.0,
        stopped_flow_activity=0.0,
        stopped_flow_inactive_fraction=0.0,
        stopped_flow_tail_activity=0.0,
        correct=0, samples=0,
    )
    link_dropout = float(config.get("pom_link_dropout_probability", 0.5))
    strict_loo = bool(config.get("pom_strict_loo", False))
    hybrid_loo = bool(config.get("pom_hybrid_loo", False))
    if source_validation_disabled and (strict_loo or hybrid_loo):
        raise ValueError(
            "disable_source_validation is incompatible with source-calibrated "
            "strict/hybrid LOO."
        )
    crossfit_cvar = bool(config.get("pom_crossfit_cvar", False))
    consensus_particles = bool(config.get("pom_consensus_particles", False))
    factorized_particles = bool(config.get("pom_factorized_particles", False))
    stable_physics_gradient = bool(
        config.get("pom_stable_physics_gradient", False)
    )
    if stable_physics_gradient and float(
        config.get("pom_projection_loss_weight", 0.0)
    ) != 0.0:
        raise ValueError(
            "pom_stable_physics_gradient requires "
            "pom_projection_loss_weight: 0."
        )
    if sum((strict_loo, hybrid_loo, crossfit_cvar, consensus_particles, factorized_particles)) > 1:
        raise ValueError(
            "pom_strict_loo, pom_hybrid_loo, pom_crossfit_cvar and "
            "pom_consensus_particles are mutually exclusive."
        )

    for step in range(1, max_steps + 1):
        if (
            curriculum_train_loader is not None
            and step == curriculum_switch_step + 1
        ):
            # One optimizer and one from-scratch run: only the projection
            # experiment changes.  The early well-conditioned frames identify
            # a stable observable atom chart; the actual source layouts then
            # learn the task boundary without remaining a permanent hidden
            # operator mixture.
            train_loader = curriculum_train_loader
            iterator = iter(train_loader)
            print(
                json.dumps(
                    {
                        "frame_curriculum_switch_step": step,
                        "train_antenna_layouts": (
                            curriculum_original_layouts
                        ),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if fixed_feature_physics:
            model.signal_encoder.branch_dfs.eval()
        config["_training_progress"] = step / max(max_steps, 1)
        if hasattr(model, "set_training_progress"):
            model.set_training_progress(step / max(max_steps, 1))
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        ap, dfs, pair_ids, labels, path_target = unpack(batch, device)
        if labels.numel() == 0:
            continue
        if v717_enabled or v723_enabled or crossfit_cvar or consensus_particles or factorized_particles:
            # V3 always keeps the complete synchronized set in the main path.
            mask = torch.ones(labels.numel(), pair_ids.shape[1], device=device)
            evidence_mask = None
        elif strict_loo:
            mask, evidence_mask = strict_loo_masks(
                labels.numel(), pair_ids.shape[1], device
            )
        elif hybrid_loo:
            mask = random_link_mask(labels.numel(), pair_ids.shape[1], link_dropout, device)
            dropped = mask.sum(dim=1, keepdim=True) < pair_ids.shape[1]
            evidence_mask = torch.where(dropped, 1.0 - mask, torch.ones_like(mask))
        else:
            mask = random_link_mask(labels.numel(), pair_ids.shape[1], link_dropout, device)
            evidence_mask = None
        optimizer.zero_grad(set_to_none=True)
        if operator_predictive_transport_head is not None:
            operator_predictive_transport_feature_outputs.clear()
        with torch.amp.autocast("cuda", enabled=use_amp):
            v717_target_features = None
            v717_masked_output = None
            if v717_enabled or v723_enabled:
                v717_has_physics = (
                    float(config.get("v717_feature_weight", 0.0)) > 0
                    or float(config.get("v717_geometry_weight", 0.0)) > 0
                )
                if v717_has_physics:
                    pair_features, v717_target_features = model._pair_features(
                        ap, dfs, return_dfs_features=True
                    )
                else:
                    pair_features = model._pair_features(ap, dfs)
                output = model._forward_from_pair_features(
                    pair_features,
                    dfs,
                    pair_ids=pair_ids,
                    link_mask=torch.ones_like(mask),
                )
                if v717_enabled and float(config.get("v717_mask_weight", 0.0)) > 0:
                    mask_view = v717_random_single_drop(
                        labels.numel(), pair_ids.shape[1], device
                    )
                    v717_masked_output = model._forward_from_pair_features(
                        pair_features,
                        dfs,
                        pair_ids=pair_ids,
                        link_mask=mask_view,
                    )
            elif crossfit_cvar and bool(
                config.get("pom_cache_loo_pair_features", False)
            ):
                encoded_evidence = model.encode_pair_evidence(ap, dfs)
                (
                    pair_features,
                    patch_evidence,
                    reflected_pair_features,
                ) = encoded_evidence
                output = model._forward_from_pair_features(
                    pair_features,
                    dfs,
                    pair_ids=pair_ids,
                    projection_path_target=path_target,
                    link_mask=mask,
                    evidence_mask=evidence_mask,
                    x_ap=ap,
                    patch_evidence=patch_evidence,
                    reflected_pair_features=reflected_pair_features,
                )
            elif factorized_particles:
                output = model.forward_factorized(ap, dfs, pair_ids=pair_ids)
            elif consensus_particles:
                output = model.forward_consensus(ap, dfs, pair_ids=pair_ids)
            elif (
                paired_field_enabled
                or fiber_intersection_enabled
                or gauge_identification_enabled
            ):
                if gauge_identification_enabled:
                    (
                        pair_features,
                        patch_evidence,
                        reflected_pair_features,
                    ) = model.encode_pair_evidence(ap, dfs)
                else:
                    pair_features = model._pair_features(ap, dfs)
                    patch_evidence = None
                    reflected_pair_features = None
                output = model._forward_from_pair_features(
                    pair_features,
                    dfs,
                    pair_ids=pair_ids,
                    link_mask=mask,
                    evidence_mask=evidence_mask,
                    x_ap=ap,
                    patch_evidence=patch_evidence,
                    reflected_pair_features=reflected_pair_features,
                )
            else:
                output = model.forward_with_aux(
                    ap,
                    dfs,
                    pair_ids=pair_ids,
                    projection_path_target=path_target,
                    link_mask=mask,
                    evidence_mask=evidence_mask,
                )
            operator_predictive_transport_pair_features = None
            if operator_predictive_transport_head is not None:
                if len(operator_predictive_transport_feature_outputs) != 1:
                    raise RuntimeError(
                        "OPT-M6 expected exactly one established pair-feature "
                        "projection in the full M6 forward, observed "
                        f"{len(operator_predictive_transport_feature_outputs)}."
                    )
                operator_predictive_transport_pair_features = (
                    operator_predictive_transport_feature_outputs[0]
                )
            projection_sample_weight = None
            if bool(config.get("pom_observability_routed_physics", False)):
                gate_mode = str(
                    config.get("pom_observability_gate_mode", "direct")
                )
                if gate_mode == "effective":
                    loo_observability = effective_loo_observability(
                        model, output, pair_ids
                    )
                elif gate_mode == "direct":
                    loo_observability = loo_geometry_observability(model, pair_ids)
                else:
                    raise ValueError(
                        "pom_observability_gate_mode must be 'direct' or 'effective'."
                    )
                threshold = float(
                    config.get("pom_crossfit_observability_threshold", 0.15)
                )
                has_observable_loo = loo_observability.max(dim=1).values >= threshold
                # Use full-set self-consistency only when no held-out prediction
                # is physically identifiable.  This prevents two valid but
                # different objectives from pulling the same particles toward
                # the statistical compromise observed in the placement study.
                projection_sample_weight = (~has_observable_loo).to(
                    output.projection_errors.dtype
                )
            loss, classification, projection, diversity = losses(
                output,
                labels,
                config,
                projection_sample_weight=projection_sample_weight,
            )
            density_consensus = (
                output.cross_reynolds_density_consensus_loss
            )
            if density_consensus is not None:
                loss = loss + float(
                    config.get(
                        "pom_cross_reynolds_density_consensus_weight",
                        0.0,
                    )
                ) * density_consensus
            motion_posterior_predictive = getattr(
                model,
                "_last_motion_posterior_predictive_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get("pom_motion_posterior_predictive_weight", 0.0)
            ) * motion_posterior_predictive
            learned_projection_factor_loo = getattr(
                model,
                "_last_learned_projection_factor_loo_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get("pom_learned_projection_factor_loo_weight", 0.0)
            ) * learned_projection_factor_loo
            cross_reynolds_repeat_calibration = getattr(
                model,
                "_last_cross_reynolds_repeat_calibration_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get(
                    "pom_cross_reynolds_repeat_calibration_weight", 0.0
                )
            ) * cross_reynolds_repeat_calibration
            cross_reynolds_gauge_fix = getattr(
                model,
                "_last_cross_reynolds_gauge_fix_loss",
                None,
            )
            if cross_reynolds_gauge_fix is None:
                cross_reynolds_gauge_fix = labels.new_zeros(
                    (), dtype=classification.dtype
                )
            loss = loss + float(
                config.get("pom_cross_reynolds_gauge_fix_weight", 0.0)
            ) * cross_reynolds_gauge_fix
            joint_motion_envelope = labels.new_zeros(
                (), dtype=classification.dtype
            )
            joint_motion_envelope_weight = float(
                config.get("pom_joint_motion_envelope_weight", 0.0)
            )
            if joint_motion_envelope_weight > 0.0:
                joint_motion_envelope = joint_observable_motion_envelope_loss(
                    model,
                    output,
                    dfs,
                    link_mask=mask,
                    power=float(
                        config.get("pom_joint_motion_envelope_power", 8.0)
                    ),
                    beta=float(
                        config.get("pom_joint_motion_envelope_beta", 0.025)
                    ),
                )
                loss = (
                    loss
                    + joint_motion_envelope_weight
                    * joint_motion_envelope
                )
            dynamic_frame_reliability = getattr(
                model,
                "_last_dynamic_frame_reliability_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get("pom_dynamic_frame_reliability_weight", 0.0)
            ) * dynamic_frame_reliability
            frame_certificate = getattr(
                model,
                "_last_frame_certificate_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get("pom_frame_certificate_loss_weight", 0.0)
            ) * frame_certificate
            frame_certificate_diagnostics = {
                key: getattr(model, attribute, None)
                for key, attribute in (
                    (
                        "frame_certificate_width",
                        "_last_frame_certificate_interval_width",
                    ),
                    (
                        "frame_certificate_upper",
                        "_last_frame_certificate_upper",
                    ),
                    (
                        "frame_certificate_correction",
                        "_last_frame_certificate_correction",
                    ),
                    (
                        "frame_certificate_condition",
                        "_last_frame_certificate_condition",
                    ),
                    (
                        "frame_certificate_inactive",
                        "_last_frame_certificate_inactive_fraction",
                    ),
                )
            }
            null_motion = getattr(
                model,
                "_last_null_motion_loss",
                labels.new_zeros((), dtype=classification.dtype),
            )
            loss = loss + float(
                config.get("pom_null_motion_loss_weight", 0.0)
            ) * null_motion
            null_motion_diagnostics = {
                key: getattr(model, attribute, None)
                for key, attribute in (
                    (
                        "null_motion_quiet_support",
                        "_last_null_motion_quiet_support",
                    ),
                    (
                        "null_motion_activity",
                        "_last_null_motion_activity",
                    ),
                    (
                        "null_motion_condition",
                        "_last_null_motion_condition",
                    ),
                    (
                        "null_motion_energy",
                        "_last_null_motion_energy",
                    ),
                )
            }
            geometry_rest = labels.new_zeros(
                (), dtype=classification.dtype
            )
            geometry_rest_diagnostics = {
                key: geometry_rest.detach()
                for key in (
                    "geometry_rest_active",
                    "geometry_rest_min_eigenvalue",
                    "geometry_rest_latent_energy",
                    "geometry_rest_upper",
                )
            }
            geometry_rest_weight = float(
                config.get("pom_geometry_rest_weight", 0.0)
            )
            if geometry_rest_weight > 0.0:
                (
                    geometry_rest,
                    geometry_rest_diagnostics,
                ) = geometry_certified_rest_loss(
                    model,
                    output,
                    dfs,
                    pair_ids,
                    margin=float(
                        config.get("pom_geometry_rest_margin", 2.0)
                    ),
                )
                loss = loss + geometry_rest_weight * geometry_rest
            quotient_action = labels.new_zeros(
                (), dtype=classification.dtype
            )
            quotient_action_diagnostics = {
                key: quotient_action.detach()
                for key in (
                    "quotient_carrier_action",
                    "quotient_split_action",
                )
            }
            quotient_action_weight = float(
                config.get("pom_carrier_split_action_weight", 0.0)
            )
            if quotient_action_weight > 0.0:
                (
                    quotient_action,
                    quotient_action_diagnostics,
                ) = carrier_split_quotient_action_loss(model, output)
                loss = loss + quotient_action_weight * quotient_action
            measure_dynamics = labels.new_zeros(
                (), dtype=classification.dtype
            )
            measure_dynamics_diagnostics = {
                key: measure_dynamics.detach()
                for key in (
                    "measure_dynamics_total",
                    "measure_dynamics_mass",
                    "measure_dynamics_carrier",
                    "measure_dynamics_covariance",
                    "measure_dynamics_third",
                    "measure_dynamics_support",
                )
            }
            measure_dynamics_weight = float(
                config.get("pom_m6_measure_dynamics_weight", 0.0)
            )
            if measure_dynamics_weight > 0.0:
                dynamics_mode = str(
                    config.get("pom_m6_measure_dynamics_mode", "central_jerk")
                )
                if dynamics_mode not in {
                    "central_jerk",
                    "view_quotient_inertial",
                    "support_wasserstein_acceleration",
                    "support_human_kinematics",
                    "measure_human_kinematics",
                    "observable_measure_human_kinematics",
                    "finite_measure_admissible_acceleration",
                }:
                    raise ValueError(
                        f"Unknown pom_m6_measure_dynamics_mode {dynamics_mode!r}"
                    )
                if dynamics_mode == "support_human_kinematics":
                    (
                        measure_dynamics,
                        measure_dynamics_diagnostics,
                    ) = m6_support_human_kinematics_loss(
                        model,
                        output,
                        acceleration_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_acceleration_deadzone",
                                0.35,
                            )
                        ),
                        jerk_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_jerk_deadzone",
                                0.25,
                            )
                        ),
                        jerk_weight=float(
                            config.get("pom_m6_kinematics_jerk_weight", 0.25)
                        ),
                    )
                elif dynamics_mode == "view_quotient_inertial":
                    (
                        measure_dynamics,
                        measure_dynamics_diagnostics,
                    ) = m6_view_quotient_inertial_dynamics_loss(
                        model,
                        output,
                        deadzone=float(
                            config.get("pom_vqid_deadzone", 0.20)
                        ),
                        huber_delta=float(
                            config.get("pom_vqid_huber_delta", 0.10)
                        ),
                    )
                elif dynamics_mode == "finite_measure_admissible_acceleration":
                    (
                        measure_dynamics,
                        measure_dynamics_diagnostics,
                    ) = finite_measure_admissible_acceleration_loss(
                        model,
                        output,
                        acceleration_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_acceleration_deadzone",
                                0.35,
                            )
                        ),
                        sinkhorn_temperature=float(
                            config.get(
                                "pom_m6_measure_transport_temperature",
                                0.05,
                            )
                        ),
                        sinkhorn_iterations=int(
                            config.get(
                                "pom_m6_measure_transport_iterations",
                                8,
                            )
                        ),
                    )
                elif dynamics_mode in {
                    "measure_human_kinematics",
                    "observable_measure_human_kinematics",
                }:
                    dynamics_impl = (
                        m7_observable_measure_human_kinematics_loss
                        if dynamics_mode
                        == "observable_measure_human_kinematics"
                        else m6_measure_human_kinematics_loss
                    )
                    (
                        measure_dynamics,
                        measure_dynamics_diagnostics,
                    ) = dynamics_impl(
                        model,
                        output,
                        carrier_acceleration_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_acceleration_deadzone",
                                0.25,
                            )
                        ),
                        carrier_jerk_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_jerk_deadzone",
                                0.20,
                            )
                        ),
                        shape_rate_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_shape_rate_deadzone",
                                0.20,
                            )
                        ),
                        shape_acceleration_deadzone=float(
                            config.get(
                                "pom_m6_kinematics_shape_acceleration_deadzone",
                                0.15,
                            )
                        ),
                        shape_weight=float(
                            config.get("pom_m6_kinematics_shape_weight", 0.25)
                        ),
                        **(
                            {
                                "observability_ridge": float(
                                    config.get(
                                        "pom_m7_dynamics_observability_ridge",
                                        0.05,
                                    )
                                )
                            }
                            if dynamics_mode
                            == "observable_measure_human_kinematics"
                            else {}
                        ),
                    )
                else:
                    dynamics_function = (
                        m6_support_wasserstein_acceleration_loss
                        if dynamics_mode == "support_wasserstein_acceleration"
                        else m6_piecewise_smooth_measure_dynamics_loss
                    )
                    (
                        measure_dynamics,
                        measure_dynamics_diagnostics,
                    ) = dynamics_function(
                        model,
                        output,
                        charbonnier_delta=float(
                            config.get(
                                "pom_m6_measure_dynamics_charbonnier_delta",
                                0.10,
                            )
                        ),
                    )
                loss = loss + measure_dynamics_weight * measure_dynamics
            crossfit = labels.new_zeros((), dtype=classification.dtype)
            isolated_semantic_fiber_loo = labels.new_zeros(
                (), dtype=classification.dtype
            )
            uot_set_loo = labels.new_zeros((), dtype=classification.dtype)
            uot_set_loo_source_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            uot_set_loo_held_out_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            moment_set_loo = labels.new_zeros(
                (), dtype=classification.dtype
            )
            moment_set_loo_source_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            moment_set_loo_held_out_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            moment_set_loo_observability = labels.new_zeros(
                (), dtype=classification.dtype
            )
            support_set_loo = labels.new_zeros(
                (), dtype=classification.dtype
            )
            support_set_loo_source_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            support_set_loo_held_out_energy = labels.new_zeros(
                (), dtype=classification.dtype
            )
            support_set_loo_observability = labels.new_zeros(
                (), dtype=classification.dtype
            )
            loo_phase = labels.new_zeros((), dtype=classification.dtype)
            full_phase = labels.new_zeros((), dtype=classification.dtype)
            loo_bayes = labels.new_zeros((), dtype=classification.dtype)
            loo_bayes_diagnostics = {
                key: loo_bayes.detach()
                for key in (
                    "loo_bayes_predictive",
                    "loo_bayes_update",
                    "loo_bayes_entropy_drop",
                    "loo_bayes_observability",
                    "loo_bayes_held_out",
                    "loo_bayes_epistemic_trace",
                    "loo_bayes_heldout_contraction",
                    "loo_bayes_null_variance",
                )
            }
            loo_moment_contraction = labels.new_zeros(
                (), dtype=classification.dtype
            )
            loo_inverse = labels.new_zeros((), dtype=classification.dtype)
            operator_tail = labels.new_zeros((), dtype=classification.dtype)
            contrastive = labels.new_zeros((), dtype=classification.dtype)
            fiber = labels.new_zeros((), dtype=classification.dtype)
            fiber_distance = labels.new_zeros((), dtype=classification.dtype)
            fiber_confidence = labels.new_zeros((), dtype=classification.dtype)
            geometry = labels.new_zeros((), dtype=classification.dtype)
            geometry_gap = labels.new_zeros((), dtype=classification.dtype)
            geometry_accuracy = labels.new_zeros((), dtype=classification.dtype)
            # M7-P1 reuses this generic diagnostic channel so its proper
            # posterior-predictive score is visible in existing logs without
            # changing checkpoint/result schemas.
            physical_semantic = motion_posterior_predictive.detach()
            physical_semantic_entropy = labels.new_zeros((), dtype=classification.dtype)
            temporal_contrast = labels.new_zeros((), dtype=classification.dtype)
            temporal_gap = labels.new_zeros((), dtype=classification.dtype)
            v717_mask_loss = labels.new_zeros((), dtype=classification.dtype)
            v717_mask_kl = labels.new_zeros((), dtype=classification.dtype)
            v717_feature = labels.new_zeros((), dtype=classification.dtype)
            v717_geometry = labels.new_zeros((), dtype=classification.dtype)
            v717_geometry_gap = labels.new_zeros((), dtype=classification.dtype)
            v717_geometry_accuracy = labels.new_zeros((), dtype=classification.dtype)
            v719_gauge = labels.new_zeros((), dtype=classification.dtype)
            event_orbit = labels.new_zeros((), dtype=classification.dtype)
            event_observable_posterior = labels.new_zeros(
                (), dtype=classification.dtype
            )
            paired_projection_field = labels.new_zeros(
                (), dtype=classification.dtype
            )
            cross_layout_physics = labels.new_zeros(
                (), dtype=classification.dtype
            )
            full_phase_weight = float(
                config.get("pom_full_phase_weight", 0.0)
            )
            if full_phase_weight > 0.0:
                full_phase = full_phase_quotient_loss(
                    model,
                    output,
                    ap,
                    pair_ids,
                    config,
                )
                loss = loss + full_phase_weight * full_phase
            fiber_intersection = labels.new_zeros(
                (), dtype=classification.dtype
            )
            fiber_intersection_union = labels.new_zeros(
                (), dtype=classification.dtype
            )
            fiber_intersection_quotient = labels.new_zeros(
                (), dtype=classification.dtype
            )
            gauge_identification = labels.new_zeros(
                (), dtype=classification.dtype
            )
            gauge_identification_raw = labels.new_zeros(
                (), dtype=classification.dtype
            )
            gauge_identification_rank = labels.new_zeros(
                (), dtype=classification.dtype
            )
            fiber_curvature = labels.new_zeros((), dtype=classification.dtype)
            minimum_action = labels.new_zeros((), dtype=classification.dtype)
            minimum_action_diagnostics = {
                "latent_action": minimum_action,
                "observable_action_lower_bound": minimum_action,
                "excess_action": minimum_action,
                "minimum_action_weak_evidence_weight": minimum_action,
            }
            operator_family_coverage = labels.new_zeros(
                (), dtype=classification.dtype
            )
            information_fiber_weight = float(
                config.get("pom_information_fiber_loss_weight", 0.0)
            )
            if information_fiber_weight > 0.0:
                information_fiber_consistency = getattr(
                    model,
                    "_last_information_fiber_consistency_loss",
                    labels.new_zeros((), dtype=classification.dtype),
                )
                loss = (
                    loss
                    + information_fiber_weight
                    * information_fiber_consistency
                )
                # Reuse the existing physical-semantic logging channel.  This
                # value is overwritten only by explicitly enabled legacy
                # physical-semantic objectives.
                physical_semantic = information_fiber_consistency.detach()
            information_projection_weight = float(
                config.get("v27_information_projection_weight", 0.0)
            )
            if information_projection_weight > 0.0:
                information_projection = getattr(
                    output,
                    "information_projection_loss",
                    labels.new_zeros((), dtype=classification.dtype),
                )
                loss = (
                    loss
                    + information_projection_weight
                    * information_projection
                )
                # Reuse the existing physical-semantic diagnostic channel.
                physical_semantic = information_projection.detach()
            event_orbit_weight = float(config.get("pom_event_orbit_weight", 0.0))
            if event_orbit_weight > 0.0:
                event_orbit = event_layout_orbit_loss(
                    output.log_probs,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                    str(config.get("pom_gi_alignment_mode", "per_operator")),
                )
                loss = loss + event_orbit_weight * event_orbit
            event_observable_posterior_weight = float(
                config.get("pom_event_observable_posterior_weight", 0.0)
            )
            if event_observable_posterior_weight > 0.0:
                event_observable_posterior = event_observable_posterior_loss(
                    model,
                    output,
                    pair_ids,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                )
                loss = (
                    loss
                    + event_observable_posterior_weight
                    * event_observable_posterior
                )
            paired_field_weight = float(
                config.get("pom_paired_projection_field_weight", 0.0)
            )
            if paired_field_weight > 0.0:
                paired_projection_field = paired_projection_field_loss(
                    model,
                    output,
                    pair_features,
                    pair_ids,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                )
                loss = (
                    loss
                    + paired_field_weight * paired_projection_field
                )
            cross_layout_physics_weight = float(
                config.get("pom_cross_layout_physics_weight", 0.0)
            )
            if cross_layout_physics_weight > 0.0:
                cross_layout_physics = paired_cross_layout_physics_loss(
                    model,
                    output,
                    dfs,
                    pair_ids,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                )
                loss = (
                    loss
                    + cross_layout_physics_weight * cross_layout_physics
                )
            fiber_intersection_weight = float(
                config.get("pom_fiber_intersection_weight", 0.0)
            )
            if fiber_intersection_weight > 0.0:
                (
                    fiber_intersection,
                    fiber_intersection_union,
                    fiber_intersection_quotient,
                ) = projection_fiber_intersection_loss(
                    model,
                    output,
                    pair_features,
                    dfs,
                    pair_ids,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                )
                loss = (
                    loss
                    + fiber_intersection_weight * fiber_intersection
                )
            gauge_identification_weight = float(
                config.get("pom_operator_gauge_identification_weight", 0.0)
            )
            if gauge_identification_weight > 0.0:
                (
                    gauge_identification,
                    gauge_identification_raw,
                    gauge_identification_rank,
                ) = operator_gauge_identification_loss(
                    model,
                    output,
                    pair_features,
                    reflected_pair_features,
                    ap,
                    dfs,
                    pair_ids,
                    labels,
                    int(config.get("event_layout_views_per_event", 1)),
                    str(config.get("pom_gi_alignment_mode", "per_operator")),
                )
                loss = (
                    loss
                    + gauge_identification_weight * gauge_identification
                )
            singleton_gi_weight = float(
                config.get("pom_within_layout_singleton_gi_weight", 0.0)
            )
            if singleton_gi_weight > 0.0:
                (
                    gauge_identification,
                    gauge_identification_raw,
                    gauge_identification_rank,
                ) = within_layout_singleton_gauge_identification_loss(
                    model,
                    output,
                    pair_features,
                    reflected_pair_features,
                    ap,
                    dfs,
                    pair_ids,
                    str(config.get("pom_gi_alignment_mode", "per_operator")),
                )
                loss = loss + singleton_gi_weight * gauge_identification
            fiber_curvature_weight = float(
                config.get("pom_weak_evidence_fiber_curvature_weight", 0.0)
            )
            if fiber_curvature_weight > 0.0:
                fiber_curvature = weak_evidence_fiber_curvature_loss(
                    model, output, dfs, pair_ids
                )
                loss = loss + fiber_curvature_weight * fiber_curvature
            minimum_action_weight = float(
                config.get(
                    "pom_projection_minimum_action_weight", 0.0
                )
            )
            minimum_action_gradient_scope = str(
                config.get(
                    "pom_minimum_action_gradient_scope", "all"
                )
            )
            if minimum_action_gradient_scope not in {
                "all",
                "motion_decoder",
            }:
                raise ValueError(
                    "pom_minimum_action_gradient_scope must be 'all' or "
                    f"'motion_decoder', got {minimum_action_gradient_scope!r}."
                )
            if minimum_action_weight > 0.0:
                (
                    minimum_action,
                    minimum_action_diagnostics,
                ) = projection_constrained_minimum_action_loss(
                    model,
                    output,
                    dfs,
                    pair_ids,
                    sinkhorn_temperature=float(
                        config.get(
                            "pom_minimum_action_sinkhorn_temperature",
                            0.05,
                        )
                    ),
                    sinkhorn_iterations=int(
                        config.get(
                            "pom_minimum_action_sinkhorn_iterations", 5
                        )
                    ),
                    weak_evidence_only=bool(
                        config.get(
                            "pom_minimum_action_weak_evidence_only", False
                        )
                    ),
                    weak_form_radius=int(
                        config.get(
                            "pom_minimum_action_weak_form_radius", 0
                        )
                    ),
                )
                if minimum_action_gradient_scope == "all":
                    loss = loss + minimum_action_weight * minimum_action
            operator_family_weight = float(
                config.get("pom_operator_family_coverage_weight", 0.0)
            )
            if operator_family_weight > 0.0:
                operator_family_coverage = (
                    physical_operator_family_coverage_loss(
                        model, output, pair_ids
                    )
                )
                loss = (
                    loss
                    + operator_family_weight * operator_family_coverage
                )
            if v717_enabled or v723_enabled:
                if v717_masked_output is not None:
                    v717_mask_loss, v717_mask_kl = v717_mask_semantic_loss(
                        output, v717_masked_output, labels, config
                    )
                feature_weight = float(config.get("v717_feature_weight", 0.0))
                geometry_weight = float(config.get("v717_geometry_weight", 0.0))
                if feature_weight > 0 or geometry_weight > 0:
                    (
                        v717_feature,
                        v717_geometry,
                        v717_geometry_gap,
                        v717_geometry_accuracy,
                    ) = v717_frozen_feature_physics_loss(
                        model,
                        output,
                        v717_target_features,
                        dfs,
                        pair_ids,
                        config,
                    )
                loss = (
                    loss
                    + float(config.get("v717_mask_weight", 0.0)) * v717_mask_loss
                    + feature_weight * v717_feature
                    + geometry_weight * v717_geometry
                )
                if v723_enabled and float(config.get("v723_distill_weight", 0.0)) > 0:
                    with torch.no_grad():
                        teacher_particle_logits = model._v723_teacher_logits(
                            output.motion_weights, output.motion_velocities
                        )
                        teacher_log_probs = torch.logsumexp(
                            output.operator_weights.detach().clamp_min(1e-8).log().unsqueeze(-1)
                            + torch.log_softmax(teacher_particle_logits, dim=-1),
                            dim=1,
                        )
                    physical_semantic = F.kl_div(
                        output.log_probs,
                        teacher_log_probs.exp(),
                        reduction="batchmean",
                    )
                    loss = loss + float(config.get("v723_distill_weight", 0.0)) * physical_semantic
            if v719_enabled:
                v719_gauge = particle_gauge_consistency_loss(
                    model, output, labels, config
                )
                loss = loss + float(config.get("v719_gauge_weight", 0.25)) * v719_gauge
            operator_predictive_transport = labels.new_zeros(
                (), dtype=classification.dtype
            )
            operator_predictive_transport_target = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_path = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_coefficient = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_complementarity = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_max_speed = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_shuffled_geometry = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_geometry_advantage = (
                operator_predictive_transport.detach()
            )
            operator_predictive_transport_complementarity_response = (
                operator_predictive_transport.detach()
            )
            if crossfit_cvar:
                fold_budget = int(
                    config.get("pom_crossfit_fold_budget", pair_ids.shape[1])
                )
                if fold_budget < 1 or fold_budget > pair_ids.shape[1]:
                    raise ValueError(
                        "pom_crossfit_fold_budget must lie in [1, num_links]"
                    )
                held_out_indices = None
                if fold_budget < pair_ids.shape[1]:
                    incompatible = {
                        "pom_crossfit_projection_weight": float(
                            config.get("pom_crossfit_projection_weight", 0.0)
                        ),
                        "pom_loo_phase_weight": float(
                            config.get("pom_loo_phase_weight", 0.0)
                        ),
                        "pom_loo_bayes_weight": float(
                            config.get("pom_loo_bayes_weight", 0.0)
                        ),
                        "pom_projection_realizability_loo_weight": float(
                            config.get(
                                "pom_projection_realizability_loo_weight", 0.0
                            )
                        ),
                    }
                    active = [name for name, value in incompatible.items() if value]
                    if active or str(
                        config.get("pom_crossfit_semantic_mode", "hard_label_tail")
                    ) != "hard_label_tail":
                        raise ValueError(
                            "Stochastic fold budgeting is currently certified "
                            "only for semantic-only hard-label LOO; incompatible: "
                            + ", ".join(active)
                        )
                    # Deterministic cyclic sampling gives every held-out link
                    # exactly the same number of updates (up to one batch),
                    # without using observations or labels to select a fold.
                    # Offset the cycle by the run seed.  Coverage remains
                    # exactly balanced within a run, while multi-seed studies
                    # do not always privilege the same held-out link in the
                    # very first optimizer updates.
                    fold_start = int(
                        (step - 1 + int(config.get("seed", 0)))
                        % pair_ids.shape[1]
                    )
                    held_out_indices = [
                        (fold_start + offset) % pair_ids.shape[1]
                        for offset in range(fold_budget)
                    ]
                folds = loo_fold_outputs(
                    model,
                    ap,
                    dfs,
                    pair_ids,
                    projection_path_target=path_target,
                    encoded_evidence=(
                        encoded_evidence
                        if bool(config.get("pom_cache_loo_pair_features", False))
                        else None
                    ),
                    refresh_encoder_running_stats=bool(
                        config.get("pom_cache_loo_pair_features", False)
                    ),
                    held_out_indices=held_out_indices,
                )
                if operator_predictive_transport_weight > 0.0:
                    transport_result = operator_predictive_transport_m6_loss(
                        operator_predictive_transport_head,
                        output,
                        folds,
                        operator_predictive_transport_pair_features,
                        held_out_indices=held_out_indices,
                        speed_scale_m_s=float(model.max_speed_m_s),
                        max_log_deformation=float(
                            config.get(
                                "pom_operator_predictive_transport_max_log_deformation",
                                0.08,
                            )
                        ),
                        max_translation_fraction=float(
                            config.get(
                                "pom_operator_predictive_transport_max_translation_fraction",
                                0.08,
                            )
                        ),
                        path_weight=float(
                            config.get(
                                "pom_operator_predictive_transport_path_weight",
                                0.5,
                            )
                        ),
                    )
                    operator_predictive_transport = transport_result.loss
                    operator_predictive_transport_target = (
                        transport_result.target_loss
                    )
                    operator_predictive_transport_path = (
                        transport_result.path_loss
                    )
                    operator_predictive_transport_coefficient = (
                        transport_result.coefficient_norm
                    )
                    operator_predictive_transport_complementarity = (
                        transport_result.complementarity
                    )
                    operator_predictive_transport_max_speed = (
                        transport_result.max_support_speed
                    )
                    operator_predictive_transport_shuffled_geometry = (
                        transport_result.shuffled_geometry_target_loss
                    )
                    operator_predictive_transport_geometry_advantage = (
                        transport_result.geometry_advantage
                    )
                    operator_predictive_transport_complementarity_response = (
                        transport_result.complementarity_response_correlation
                    )
                    loss = (
                        loss
                        + operator_predictive_transport_weight
                        * operator_predictive_transport
                    )
                realizability_loo_weight = float(
                    config.get(
                        "pom_projection_realizability_loo_weight", 0.0
                    )
                )
                if realizability_loo_weight > 0.0 and folds:
                    # Deterministic balanced stochastic LOO: every batch pays
                    # for one held-view certificate and successive steps cycle
                    # through links.  Fold inference already excludes this
                    # link, so no held observation leaks into the proposer.
                    held_out = int((step - 1) % len(folds))
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        realizability = (
                            projection_realizability_loo_training_certificate(
                                model,
                                folds[held_out],
                                dfs,
                                pair_ids,
                                held_out,
                                predictive_mode=str(
                                    config.get(
                                        "pom_projection_realizability_predictive_mode",
                                        "mixture",
                                    )
                                ),
                            )
                        )
                    # Reuse the generic support-predictive diagnostics; this
                    # mode is mutually exclusive with legacy support losses.
                    support_set_loo = realizability.loss
                    if str(
                        config.get(
                            "pom_projection_realizability_predictive_mode",
                            "mixture",
                        )
                    ) in {"set_coverage", "trajectory_marginal"}:
                        # For set-valued prediction, report the two quantities
                        # needed to distinguish partial identification from
                        # model failure: set size and non-empty-set rate.
                        support_set_loo_source_energy = (
                            realizability.credible_state_count.detach().mean()
                        )
                        support_set_loo_observability = (
                            (realizability.credible_state_count > 0)
                            .to(realizability.authority)
                            .mean()
                        )
                    else:
                        support_set_loo_source_energy = (
                            realizability.clutter_kl.detach().mean()
                        )
                        support_set_loo_observability = (
                            realizability.authority.detach().mean()
                        )
                    support_set_loo_held_out_energy = (
                        realizability.predictive_kl.detach().mean()
                    )
                    loss = (
                        loss
                        + realizability_loo_weight * realizability.loss
                    )
                uot_set_loo_weight = float(
                    config.get("pom_uot_set_loo_weight", 0.0)
                )
                if uot_set_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        uot_loo_result = (
                            set_predictive_loo_uot_feasibility(
                                model,
                                folds,
                                dfs,
                                pair_ids,
                                background_quantiles=tuple(
                                    float(value)
                                    for value in config.get(
                                        "pom_uot_background_quantiles",
                                        [0.10, 0.20, 0.30],
                                    )
                                ),
                                speed_scale_m_s=float(
                                    config.get(
                                        "pom_uot_speed_scale_m_s", 1.0
                                    )
                                ),
                                entropy=float(
                                    config.get("pom_uot_entropy", 0.08)
                                ),
                                mass_penalty=float(
                                    config.get(
                                        "pom_uot_mass_penalty", 0.35
                                    )
                                ),
                                iterations=int(
                                    config.get("pom_uot_iterations", 12)
                                ),
                                radius_floor=float(
                                    config.get("pom_uot_radius_floor", 0.0)
                                ),
                                conditional_temperature=float(
                                    config.get(
                                        "pom_uot_loo_temperature", 0.05
                                    )
                                ),
                            )
                        )
                    uot_set_loo = uot_loo_result.loss
                    uot_set_loo_source_energy = (
                        uot_loo_result.source_energy.detach().mean()
                    )
                    uot_set_loo_held_out_energy = (
                        uot_loo_result.held_out_energy.detach().mean()
                    )
                    loss = loss + uot_set_loo_weight * uot_set_loo
                moment_set_loo_weight = float(
                    config.get("pom_moment_set_loo_weight", 0.0)
                )
                if moment_set_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        moment_loo_result = predictive_loo_motion_moments(
                            model,
                            folds,
                            dfs,
                            pair_ids,
                            background_quantiles=tuple(
                                float(value)
                                for value in config.get(
                                    "pom_moment_background_quantiles",
                                    [0.10, 0.20, 0.30],
                                )
                            ),
                            conditional_temperature=float(
                                config.get(
                                    "pom_moment_loo_temperature", 0.05
                                )
                            ),
                        )
                    moment_set_loo = moment_loo_result.loss
                    moment_set_loo_source_energy = (
                        moment_loo_result.source_energy.detach().mean()
                    )
                    moment_set_loo_held_out_energy = (
                        moment_loo_result.held_out_energy.detach().mean()
                    )
                    moment_set_loo_observability = (
                        moment_loo_result.held_out_observability.detach().mean()
                    )
                    loss = loss + moment_set_loo_weight * moment_set_loo
                support_set_loo_weight = float(
                    config.get("pom_support_set_loo_weight", 0.0)
                )
                if support_set_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        support_loo_result = predictive_loo_motion_support(
                            model,
                            folds,
                            dfs,
                            pair_ids,
                            background_quantiles=tuple(
                                float(value)
                                for value in config.get(
                                    "pom_support_background_quantiles",
                                    [0.10, 0.20, 0.30],
                                )
                            ),
                            conditional_temperature=float(
                                config.get(
                                    "pom_support_loo_temperature", 0.05
                                )
                            ),
                            detach_geometry=bool(
                                config.get(
                                    "pom_support_loo_detach_geometry", False
                                )
                            ),
                            detach_source_posterior=bool(
                                config.get(
                                    "pom_support_loo_detach_source_posterior",
                                    False,
                                )
                            ),
                        )
                    support_set_loo = support_loo_result.loss
                    support_set_loo_source_energy = (
                        support_loo_result.source_energy.detach().mean()
                    )
                    support_set_loo_held_out_energy = (
                        support_loo_result.held_out_energy.detach().mean()
                    )
                    support_set_loo_observability = (
                        support_loo_result.held_out_observability.detach().mean()
                    )
                    loss = (
                        loss
                        + support_set_loo_weight * support_set_loo
                    )
                support_posterior_loo_weight = float(
                    config.get("pom_support_posterior_loo_weight", 0.0)
                )
                if support_posterior_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        support_posterior_result = (
                            posterior_predictive_loo_motion_support(
                                model,
                                output,
                                folds,
                                pair_ids,
                            )
                        )
                    support_set_loo = support_posterior_result.loss
                    support_set_loo_source_energy = (
                        support_posterior_result.source_energy.detach().mean()
                    )
                    support_set_loo_held_out_energy = (
                        support_posterior_result.held_out_energy.detach().mean()
                    )
                    support_set_loo_observability = (
                        support_posterior_result.held_out_observability.detach().mean()
                    )
                    loss = (
                        loss
                        + support_posterior_loo_weight * support_set_loo
                    )
                support_conditional_loo_weight = float(
                    config.get("pom_support_conditional_loo_weight", 0.0)
                )
                if support_conditional_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        support_conditional_result = (
                            conditional_predictive_loo_motion_support(
                                model,
                                folds,
                                dfs,
                                pair_ids,
                                background_quantiles=tuple(
                                    float(value)
                                    for value in config.get(
                                        "pom_support_background_quantiles",
                                        [0.10, 0.20, 0.30],
                                    )
                                ),
                                conditional_temperature=float(
                                    config.get(
                                        "pom_support_loo_temperature", 0.05
                                    )
                                ),
                                held_target_mode=str(
                                    config.get(
                                        "pom_support_loo_held_target_mode",
                                        "synchronized",
                                    )
                                ),
                            )
                        )
                    support_set_loo = support_conditional_result.loss
                    support_set_loo_source_energy = (
                        support_conditional_result.source_energy.detach().mean()
                    )
                    support_set_loo_held_out_energy = (
                        support_conditional_result.held_out_energy.detach().mean()
                    )
                    support_set_loo_observability = (
                        support_conditional_result.held_out_observability.detach().mean()
                    )
                    loss = (
                        loss
                        + support_conditional_loo_weight * support_set_loo
                    )
                coherent_predictive_loo_weight = float(
                    config.get("pom_coherent_predictive_loo_weight", 0.0)
                )
                if coherent_predictive_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        coherent_predictive_result = (
                            coherent_witness_predictive_loo(
                                model,
                                folds,
                                dfs,
                                pair_ids,
                                background_quantiles=tuple(
                                    float(value)
                                    for value in config.get(
                                        "pom_support_background_quantiles",
                                        [0.10, 0.20, 0.30],
                                    )
                                ),
                                conditional_temperature=float(
                                    config.get(
                                        "pom_support_loo_temperature", 0.05
                                    )
                                ),
                                held_target_mode=str(
                                    config.get(
                                        "pom_support_loo_held_target_mode",
                                        "synchronized",
                                    )
                                ),
                                detach_source_nuisance=bool(
                                    config.get(
                                        "pom_coherent_predictive_detach_source",
                                        False,
                                    )
                                ),
                            )
                        )
                    support_set_loo = coherent_predictive_result.loss
                    support_set_loo_source_energy = (
                        coherent_predictive_result.source_energy.detach().mean()
                    )
                    support_set_loo_held_out_energy = (
                        coherent_predictive_result.held_out_energy.detach().mean()
                    )
                    support_set_loo_observability = (
                        coherent_predictive_result.held_out_observability.detach().mean()
                    )
                    loss = (
                        loss
                        + coherent_predictive_loo_weight * support_set_loo
                    )
                witness_set_loo_weight = float(
                    config.get("pom_witness_set_loo_weight", 0.0)
                )
                if witness_set_loo_weight > 0.0:
                    with torch.autocast(
                        device_type=device.type, enabled=False
                    ):
                        witness_set_result = (
                            predictive_loo_from_coherent_witness_set(
                                model,
                                output,
                                folds,
                                dfs,
                                pair_ids,
                                background_quantiles=tuple(
                                    float(value)
                                    for value in config.get(
                                        "pom_support_background_quantiles",
                                        [0.10, 0.20, 0.30],
                                    )
                                ),
                                sign_temperature=float(
                                    config.get(
                                        "pom_support_sign_temperature", 0.10
                                    )
                                ),
                                operator_temperature=float(
                                    config.get(
                                        "pom_support_operator_temperature", 0.05
                                    )
                                ),
                                excess_over_full=bool(
                                    config.get(
                                        "pom_witness_set_loo_excess_over_full",
                                        False,
                                    )
                                ),
                                certified_full_support_target=bool(
                                    config.get(
                                        "pom_witness_set_loo_certified_full_target",
                                        False,
                                    )
                                ),
                            )
                        )
                    support_set_loo = witness_set_result.loss
                    support_set_loo_source_energy = (
                        witness_set_result.source_energy.detach().mean()
                    )
                    support_set_loo_held_out_energy = (
                        witness_set_result.held_out_energy.detach().mean()
                    )
                    support_set_loo_observability = (
                        witness_set_result.held_out_observability.detach().mean()
                    )
                    loss = loss + witness_set_loo_weight * support_set_loo
                crossfit = crossfit_tail_loss(
                    folds,
                    labels,
                    config,
                    full=output,
                    model=model,
                    x_dfs=dfs,
                    pair_ids=pair_ids,
                )
                fiber_loo_weight = float(
                    config.get("pom_isolated_semantic_fiber_loo_weight", 0.0)
                )
                if (
                    fiber_loo_weight > 0.0
                    and output.isolated_semantic_fiber is not None
                ):
                    full_fiber = output.isolated_semantic_fiber.detach()
                    fiber_fold_losses = [
                        F.smooth_l1_loss(
                            fold.isolated_semantic_fiber,
                            full_fiber,
                        )
                        for fold in folds
                        if fold.isolated_semantic_fiber is not None
                    ]
                    if fiber_fold_losses:
                        isolated_semantic_fiber_loo = torch.stack(
                            fiber_fold_losses
                        ).mean()
                        loss = (
                            loss
                            + fiber_loo_weight
                            * isolated_semantic_fiber_loo
                        )
                innovation_loo_weight = float(
                    config.get("pom_conditional_innovation_loo_weight", 0.0)
                )
                if (
                    innovation_loo_weight > 0.0
                    and output.conditional_innovation_mean is not None
                ):
                    full_mean = output.conditional_innovation_mean.detach()
                    full_log_precision = (
                        output.conditional_innovation_log_precision.detach()
                    )
                    innovation_fold_losses = []
                    for fold in folds:
                        if fold.conditional_innovation_mean is None:
                            continue
                        # Compare subset posteriors in their uncertainty metric:
                        # evidence-poor folds are not forced to equal a precise
                        # full-link estimate, while confident disagreement is
                        # penalized.  The full target is detached so this is a
                        # one-way leave-one-link-out prediction constraint.
                        variance = (
                            (-full_log_precision).exp()
                            + (-fold.conditional_innovation_log_precision).exp()
                        ).clamp_min(1e-4)
                        innovation_fold_losses.append(
                            (
                                (fold.conditional_innovation_mean - full_mean)
                                .square()
                                / variance
                            ).mean()
                        )
                    if innovation_fold_losses:
                        conditional_innovation_loo = torch.stack(
                            innovation_fold_losses
                        ).mean()
                        loss = (
                            loss
                            + innovation_loo_weight
                            * conditional_innovation_loo
                        )
                operator_tail = operator_tail_risk(
                    output,
                    labels,
                    float(config.get("pom_operator_tail_temperature", 0.2)),
                    model=model,
                    detach_motion=bool(
                        config.get("pom_operator_tail_detach_motion", False)
                    ),
                    gradient_mode=config.get("pom_operator_tail_gradient_mode"),
                    pair_ids=pair_ids,
                    ambiguity_ridge=float(
                        config.get("pom_operator_tail_ambiguity_ridge", 0.25)
                    ),
                )
                loss = (
                    loss
                    + float(config.get("pom_crossfit_weight", 0.5)) * crossfit
                    + float(config.get("pom_operator_tail_weight", 0.25)) * operator_tail
                )
                loo_phase_weight = float(
                    config.get("pom_loo_phase_weight", 0.0)
                )
                if loo_phase_weight > 0.0:
                    loo_phase = loo_phase_quotient_loss(
                        model,
                        folds,
                        ap,
                        pair_ids,
                        config,
                        dfs=dfs,
                    )
                    loss = loss + loo_phase_weight * loo_phase
                loo_bayes_weight = float(
                    config.get("pom_loo_bayes_weight", 0.0)
                )
                if loo_bayes_weight > 0.0:
                    loo_bayes, loo_bayes_diagnostics = (
                        random_loo_geometry_posterior_loss(
                            model,
                            output,
                            folds,
                            ap,
                            pair_ids,
                            config,
                        )
                    )
                    loss = loss + loo_bayes_weight * loo_bayes
                loo_gaussian_weight = float(
                    config.get("pom_loo_gaussian_weight", 0.0)
                )
                if loo_gaussian_weight > 0.0:
                    if loo_bayes_weight > 0.0:
                        raise ValueError(
                            "Finite-candidate and analytic-Gaussian LOO "
                            "posterior losses are mutually exclusive."
                        )
                    loo_bayes, loo_bayes_diagnostics = (
                        random_loo_gaussian_inverse_loss(
                            model,
                            output,
                            folds,
                            dfs,
                            pair_ids,
                            config,
                        )
                    )
                    loss = loss + loo_gaussian_weight * loo_bayes
                loo_moment_contraction_weight = float(
                    config.get(
                        "pom_loo_projected_moment_contraction_weight",
                        0.0,
                    )
                )
                if loo_moment_contraction_weight > 0.0:
                    loo_moment_mode = config.get(
                        "pom_loo_projected_moment_contraction_mode",
                        "legacy",
                    )
                    if loo_moment_mode == "projective_prony_inclusion":
                        loo_moment_contraction = (
                            projective_prony_posterior_inclusion_loss(
                                model,
                                output,
                                folds,
                                pair_ids,
                                config,
                            )
                        )
                    elif loo_moment_mode == "legacy":
                        loo_moment_contraction = (
                            projected_moment_posterior_contraction_loss(
                                model,
                                output,
                                folds,
                                pair_ids,
                                config,
                            )
                        )
                    else:
                        raise ValueError(
                            "Unknown LOO projected-moment contraction mode: "
                            f"{loo_moment_mode!r}."
                        )
                    loss = (
                        loss
                        + loo_moment_contraction_weight
                        * loo_moment_contraction
                    )
                loo_inverse_weight = float(
                    config.get(
                        "pom_loo_projected_moment_predictive_weight",
                        0.0,
                    )
                )
                if loo_inverse_weight > 0.0:
                    loo_inverse = projected_moment_loo_predictive_loss(
                        model,
                        output,
                        folds,
                        pair_ids,
                        temperature=float(
                            config.get(
                                "pom_loo_projected_moment_predictive_temperature",
                                0.02,
                            )
                        ),
                    )
                    loss = loss + loo_inverse_weight * loo_inverse
                if folds and float(config.get("v69_fiber_semantic_weight", 0.0)) > 0:
                    fiber, fiber_distance, fiber_confidence = (
                        fiber_semantic_consistency(folds, config)
                    )
                    loss = loss + float(
                        config.get("v69_fiber_semantic_weight", 0.0)
                    ) * fiber
                if folds and float(config.get("v71_geometry_weight", 0.0)) > 0:
                    geometry, geometry_gap, geometry_accuracy = (
                        counterfactual_geometry_loss(
                            model, folds, dfs, pair_ids, config
                        )
                    )
                    loss = loss + float(
                        config.get("v71_geometry_weight", 0.0)
                    ) * geometry
                so2_geometry_weight = float(
                    config.get("pom_so2_quotient_geometry_weight", 0.0)
                )
                if so2_geometry_weight > 0.0:
                    geometry, geometry_gap, geometry_accuracy = (
                        so2_quotient_geometry_certificate_loss(
                            model, output, dfs, pair_ids, config
                        )
                    )
                    loss = loss + so2_geometry_weight * geometry
                if folds and float(
                    config.get("v71_physical_semantic_weight", 0.0)
                ) > 0:
                    physical_semantic, physical_semantic_entropy = (
                        physical_semantic_consensus_loss(output, folds, config)
                    )
                    loss = loss + float(
                        config.get("v71_physical_semantic_weight", 0.0)
                    ) * physical_semantic
                if folds and float(config.get("v715_temporal_weight", 0.0)) > 0:
                    temporal_contrast, temporal_gap = (
                        crosslink_temporal_contrast_loss(
                            model, folds, dfs, config
                        )
                    )
                    loss = loss + float(
                        config.get("v715_temporal_weight", 0.0)
                    ) * temporal_contrast
            elif consensus_particles or factorized_particles:
                # V4 has no fold-specific semantic objective.  The aggregate
                # class loss trains a shared candidate bank after all-link
                # physical consensus.  Tail risk is optional over the
                # physically retained shared particles.
                operator_tail = operator_tail_risk(
                    output,
                    labels,
                    float(config.get("pom_operator_tail_temperature", 0.2)),
                    model=model,
                    detach_motion=bool(
                        config.get("pom_operator_tail_detach_motion", False)
                    ),
                    gradient_mode=config.get("pom_operator_tail_gradient_mode"),
                    pair_ids=pair_ids,
                    ambiguity_ridge=float(
                        config.get("pom_operator_tail_ambiguity_ridge", 0.25)
                    ),
                )
                loss = loss + float(
                    config.get("pom_operator_tail_weight", 0.0)
                ) * operator_tail
            if float(config.get("pom_contrastive_weight", 0.0)) > 0:
                contrastive = physical_contrastive_loss(
                    model, output, dfs, pair_ids, labels, config
                )
                loss = loss + float(config.get("pom_contrastive_weight", 0.0)) * contrastive
            time_reversal = labels.new_zeros((), dtype=classification.dtype)
            time_reversal_weight = float(
                config.get("pom_time_reversal_equivariance_weight", 0.0)
            )
            if time_reversal_weight > 0.0:
                # Reverse the underlying CSI-ratio sequence in time.  Its DFS
                # transforms by both time reversal and Doppler-sign reversal.
                # This second pass receives no reversed classification loss;
                # it exists solely to enforce the kinematic group action on
                # the learned physical explanation set.
                reversed_ap = ap.flip(dims=(-1,))
                reversed_dfs = dfs.flip(dims=(-2, -1))
                reversed_output = model.forward_with_aux(
                    reversed_ap,
                    reversed_dfs,
                    pair_ids=pair_ids,
                    link_mask=mask,
                    evidence_mask=evidence_mask,
                )
                time_reversal = time_reversal_projection_equivariance_loss(
                    output,
                    reversed_output,
                    sinkhorn_temperature=float(
                        config.get(
                            "pom_time_reversal_sinkhorn_temperature", 0.02
                        )
                    ),
                    sinkhorn_iterations=int(
                        config.get("pom_time_reversal_sinkhorn_iterations", 12)
                    ),
                )
                loss = loss + time_reversal_weight * time_reversal
            time_reversal_moment = labels.new_zeros(
                (), dtype=classification.dtype
            )
            time_reversal_moment_weight = float(
                config.get("pom_time_reversal_moment_weight", 0.0)
            )
            time_reversal_moment_control = bool(
                config.get("pom_time_reversal_moment_forward_control", False)
            )
            if time_reversal_moment_weight > 0.0 or time_reversal_moment_control:
                # This is deliberately independent of the legacy rendered-
                # DFS time-reversal loss above.  It constrains the exact M6
                # quotient read by the classifier and has no observation
                # reconstruction target.
                reversed_ap = ap.flip(dims=(-1,))
                reversed_dfs = dfs.flip(dims=(-2, -1))
                reversed_moment_output = side_effect_free_auxiliary_forward(
                    model,
                    reversed_ap,
                    reversed_dfs,
                    pair_ids=pair_ids,
                    link_mask=mask,
                    evidence_mask=evidence_mask,
                )
                time_reversal_moment = (
                    m6_time_reversal_moment_equivariance_loss(
                        output,
                        reversed_moment_output,
                        speed_scale_m_s=float(model.max_speed_m_s),
                        sinkhorn_temperature=float(
                            config.get(
                                "pom_time_reversal_moment_temperature", 0.02
                            )
                        ),
                        sinkhorn_iterations=int(
                            config.get(
                                "pom_time_reversal_moment_iterations", 12
                            )
                        ),
                        quotient_positive_scale=bool(
                            config.get(
                                "pom_time_reversal_moment_scale_quotient",
                                False,
                            )
                        ),
                    )
                )
                if time_reversal_moment_weight > 0.0:
                    loss = (
                        loss
                        + time_reversal_moment_weight * time_reversal_moment
                    )
            time_reversal_order = labels.new_zeros(
                (), dtype=classification.dtype
            )
            time_reversal_order_weight = float(
                config.get("pom_time_reversal_observation_order_weight", 0.0)
            )
            if time_reversal_order_weight > 0.0:
                time_reversal_order = time_reversal_observation_order_loss(
                    output,
                    model._target_dfs_distribution(dfs),
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_time_reversal_order_temperature", 0.02
                        )
                    ),
                )
                loss = (
                    loss
                    + time_reversal_order_weight * time_reversal_order
                )
            stationary_moment_quotient = labels.new_zeros(
                (), dtype=classification.dtype
            )
            stationary_moment_weight = float(
                config.get("pom_stationary_moment_quotient_weight", 0.0)
            )
            if stationary_moment_weight > 0.0:
                stationary_moment_quotient = (
                    stationary_nuisance_quotient_moment_loss(
                        output.predicted_dfs,
                        model._target_dfs_distribution(dfs),
                        mask,
                        hypothesis_temperature=float(
                            config.get(
                                "pom_stationary_moment_hypothesis_temperature",
                                0.02,
                            )
                        ),
                    )
                )
                loss = (
                    loss
                    + stationary_moment_weight
                    * stationary_moment_quotient
                )
            projective_moment_ray = labels.new_zeros(
                (), dtype=classification.dtype
            )
            projective_moment_ray_weight = float(
                config.get("pom_projective_moment_ray_weight", 0.0)
            )
            if projective_moment_ray_weight > 0.0:
                projective_moment_ray = observable_moment_ray_quotient_loss(
                    output.predicted_dfs,
                    model._target_dfs_distribution(dfs),
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_projective_moment_ray_temperature", 0.02
                        )
                    ),
                    moment_order=int(
                        config.get("pom_projective_moment_ray_order", 2)
                    ),
                )
                loss = (
                    loss
                    + projective_moment_ray_weight
                    * projective_moment_ray
                )
            relative_projection_relation = labels.new_zeros(
                (), dtype=classification.dtype
            )
            relative_projection_relation_weight = float(
                config.get("pom_relative_projection_relation_weight", 0.0)
            )
            if relative_projection_relation_weight > 0.0:
                relative_projection_relation = relative_projection_relation_loss(
                    output.predicted_dfs,
                    model._target_dfs_distribution(dfs),
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_relative_projection_relation_temperature", 0.02
                        )
                    ),
                    moment_order=int(
                        config.get("pom_relative_projection_relation_order", 2)
                    ),
                )
                loss = (
                    loss
                    + relative_projection_relation_weight
                    * relative_projection_relation
                )
            direct_relative_velocity_weight = float(
                config.get("pom_direct_relative_velocity_weight", 0.0)
            )
            if direct_relative_velocity_weight > 0.0:
                direct_relative_velocity = direct_relative_velocity_loss(
                    model,
                    output,
                    model._target_dfs_distribution(dfs),
                    pair_ids,
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_direct_relative_velocity_temperature", 0.02
                        )
                    ),
                    evidence_floor=float(
                        config.get(
                            "pom_direct_relative_velocity_evidence_floor",
                            2.5e-4,
                        )
                    ),
                    gradient_target=str(
                        config.get(
                            "pom_direct_relative_velocity_gradient_target",
                            "motion",
                        )
                    ),
                )
                relative_projection_relation = (
                    relative_projection_relation + direct_relative_velocity
                )
                loss = (
                    loss
                    + direct_relative_velocity_weight
                    * direct_relative_velocity
                )
            geometry_response_relation = labels.new_zeros(
                (), dtype=classification.dtype
            )
            geometry_response_relation_weight = float(
                config.get("pom_geometry_response_relation_weight", 0.0)
            )
            if geometry_response_relation_weight > 0.0:
                geometry_response_relation = geometry_response_relation_loss(
                    model,
                    output,
                    model._target_dfs_distribution(dfs),
                    pair_ids,
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_geometry_response_relation_temperature", 0.05
                        )
                    ),
                    minimum_links=int(
                        config.get("pom_geometry_response_min_links", 3)
                    ),
                    signed_weight=float(
                        config.get("pom_geometry_response_signed_weight", 1.0)
                    ),
                    scale_weight=float(
                        config.get("pom_geometry_response_scale_weight", 0.5)
                    ),
                    transition_weight=float(
                        config.get(
                            "pom_geometry_response_transition_weight", 0.5
                        )
                    ),
                    common_motion_weight=float(
                        config.get(
                            "pom_geometry_response_common_motion_weight", 1.0
                        )
                    ),
                )
                loss = (
                    loss
                    + geometry_response_relation_weight
                    * geometry_response_relation
                )
            geometry_response_counterfactual = labels.new_zeros(
                (), dtype=classification.dtype
            )
            geometry_response_counterfactual_weight = float(
                config.get(
                    "pom_geometry_response_counterfactual_weight", 0.0
                )
            )
            if geometry_response_counterfactual_weight > 0.0:
                geometry_response_counterfactual = (
                    geometry_response_counterfactual_loss(
                        model,
                        output,
                        model._target_dfs_distribution(dfs),
                        pair_ids,
                        mask,
                        hypothesis_temperature=float(
                            config.get(
                                "pom_geometry_response_counterfactual_hypothesis_temperature",
                                0.05,
                            )
                        ),
                        certificate_temperature=float(
                            config.get(
                                "pom_geometry_response_counterfactual_temperature",
                                0.10,
                            )
                        ),
                        signed_weight=float(
                            config.get(
                                "pom_geometry_response_counterfactual_signed_weight",
                                1.0,
                            )
                        ),
                        scale_weight=float(
                            config.get(
                                "pom_geometry_response_counterfactual_scale_weight",
                                0.5,
                            )
                        ),
                        common_motion_weight=float(
                            config.get(
                                "pom_geometry_response_counterfactual_common_weight",
                                1.0,
                            )
                        ),
                    )
                )
                loss = (
                    loss
                    + geometry_response_counterfactual_weight
                    * geometry_response_counterfactual
                )
            projection_quotient_subspace = labels.new_zeros(
                (), dtype=classification.dtype
            )
            projection_quotient_subspace_weight = float(
                config.get("pom_projection_quotient_subspace_weight", 0.0)
            )
            if projection_quotient_subspace_weight > 0.0:
                projection_quotient_subspace = projection_quotient_subspace_loss(
                    model,
                    output,
                    model._target_dfs_distribution(dfs),
                    pair_ids,
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_projection_quotient_subspace_temperature", 0.05
                        )
                    ),
                    ridge=float(
                        config.get("pom_projection_quotient_subspace_ridge", 0.02)
                    ),
                )
                loss = (
                    loss
                    + projection_quotient_subspace_weight
                    * projection_quotient_subspace
                )
            so2_motion_orbit = labels.new_zeros((), dtype=classification.dtype)
            so2_motion_orbit_weight = float(
                config.get("pom_so2_motion_orbit_weight", 0.0)
            )
            if so2_motion_orbit_weight > 0.0:
                so2_motion_orbit = so2_motion_orbit_loss(
                    model,
                    output,
                    model._target_dfs_distribution(dfs),
                    pair_ids,
                    mask,
                    hypothesis_temperature=float(
                        config.get("pom_so2_motion_orbit_temperature", 0.05)
                    ),
                    ridge=float(config.get("pom_so2_motion_orbit_ridge", 0.05)),
                    evidence_floor=float(
                        config.get("pom_so2_motion_orbit_evidence_floor", 2.5e-4)
                    ),
                )
                loss = loss + so2_motion_orbit_weight * so2_motion_orbit
            relative_projection_geometry_order = labels.new_zeros(
                (), dtype=classification.dtype
            )
            relative_projection_geometry_order_weight = float(
                config.get(
                    "pom_relative_projection_geometry_order_weight", 0.0
                )
            )
            if relative_projection_geometry_order_weight > 0.0:
                relative_projection_geometry_order = (
                    relative_projection_geometry_order_loss(
                        model,
                        output,
                        model._target_dfs_distribution(dfs),
                        pair_ids,
                        mask,
                        hypothesis_temperature=float(
                            config.get(
                                "pom_relative_projection_relation_temperature",
                                0.02,
                            )
                        ),
                        moment_order=int(
                            config.get(
                                "pom_relative_projection_relation_order", 2
                            )
                        ),
                    )
                )
                loss = (
                    loss
                    + relative_projection_geometry_order_weight
                    * relative_projection_geometry_order
                )
            rank_aware_dpc_moment = labels.new_zeros(
                (), dtype=classification.dtype
            )
            rank_aware_dpc_moment_weight = float(
                config.get("pom_rank_aware_dpc_moment_weight", 0.0)
            )
            rank_aware_dpc_set_weight = float(
                config.get("pom_rank_aware_dpc_set_weight", 0.0)
            )
            if (
                rank_aware_dpc_moment_weight > 0.0
                and rank_aware_dpc_set_weight > 0.0
            ):
                raise ValueError(
                    "Point-valued and set-valued rank-aware DPC losses are "
                    "mutually exclusive."
                )
            if rank_aware_dpc_moment_weight > 0.0 or rank_aware_dpc_set_weight > 0.0:
                (
                    rank_aware_dpc_moment,
                    rank_aware_diagnostics,
                ) = (
                    rank_aware_dpc_set_feasibility_loss
                    if rank_aware_dpc_set_weight > 0.0
                    else rank_aware_dpc_moment_loss
                )(
                    model,
                    output,
                    path_target,
                    pair_ids,
                    mask,
                    hypothesis_temperature=float(
                        config.get(
                            "pom_rank_aware_dpc_hypothesis_temperature", 0.02
                        )
                    ),
                    second_moment_weight=float(
                        config.get(
                            "pom_rank_aware_dpc_second_moment_weight", 0.25
                        )
                    ),
                )
                model.last_rank_aware_dpc_first_authority = (
                    rank_aware_diagnostics["first_authority"]
                )
                model.last_rank_aware_dpc_second_authority = (
                    rank_aware_diagnostics["second_authority"]
                )
                loss = (
                    loss
                    + (
                        rank_aware_dpc_set_weight
                        if rank_aware_dpc_set_weight > 0.0
                        else rank_aware_dpc_moment_weight
                    )
                    * rank_aware_dpc_moment
                )
            operator_fiber_orbit = labels.new_zeros(
                (), dtype=classification.dtype
            )
            operator_fiber_orbit_weight = float(
                config.get("pom_operator_fiber_orbit_weight", 0.0)
            )
            if operator_fiber_orbit_weight > 0.0:
                operator_fiber_orbit = operator_fiber_projective_orbit_loss(
                    output.predicted_dfs,
                    mask,
                    moment_order=int(
                        config.get("pom_operator_fiber_orbit_order", 4)
                    ),
                )
                loss = (
                    loss
                    + operator_fiber_orbit_weight
                    * operator_fiber_orbit
                )
            speed_lower_bound = labels.new_zeros(
                (), dtype=classification.dtype
            )
            speed_lower_bound_weight = float(
                config.get("pom_speed_lower_bound_weight", 0.0)
            )
            if speed_lower_bound_weight > 0.0:
                speed_lower_bound = projection_certified_speed_lower_bound_loss(
                    model,
                    output,
                    model._target_dfs_distribution(dfs),
                    pair_ids,
                    mask,
                )
                loss = (
                    loss
                    + speed_lower_bound_weight * speed_lower_bound
                )
        uot_full = labels.new_zeros((), dtype=classification.dtype)
        uot_full_feasible_fraction = labels.new_zeros(
            (), dtype=classification.dtype
        )
        uot_full_raw_transport = labels.new_zeros(
            (), dtype=classification.dtype
        )
        uot_full_radius = labels.new_zeros((), dtype=classification.dtype)
        uot_full_weight = float(
            config.get("pom_uot_full_feasibility_weight", 0.0)
        )
        if uot_full_weight > 0.0:
            with torch.autocast(device_type=device.type, enabled=False):
                uot_result = full_link_uot_feasibility(
                    model,
                    output,
                    dfs,
                    pair_ids,
                    link_mask=torch.ones_like(pair_ids, dtype=torch.float32),
                    geometry_mode=str(
                        config.get("pom_uot_geometry_mode", "correct")
                    ),
                    background_quantiles=tuple(
                        float(value)
                        for value in config.get(
                            "pom_uot_background_quantiles",
                            [0.10, 0.20, 0.30],
                        )
                    ),
                    speed_scale_m_s=float(
                        config.get("pom_uot_speed_scale_m_s", 1.0)
                    ),
                    entropy=float(config.get("pom_uot_entropy", 0.08)),
                    mass_penalty=float(
                        config.get("pom_uot_mass_penalty", 0.35)
                    ),
                    iterations=int(config.get("pom_uot_iterations", 12)),
                    radius_floor=float(
                        config.get("pom_uot_radius_floor", 0.0)
                    ),
                    operator_temperature=float(
                        config.get("pom_uot_operator_temperature", 0.05)
                    ),
                )
            uot_full = uot_result.loss
            uot_full_feasible_fraction = (
                uot_result.feasible_fraction.detach().mean()
            )
            uot_full_raw_transport = (
                uot_result.raw_transport.detach().mean()
            )
            uot_full_radius = (
                uot_result.ambiguity_radius.detach().mean()
            )
            loss = loss + uot_full_weight * uot_full

        moment_full = labels.new_zeros((), dtype=classification.dtype)
        moment_full_first_violation = labels.new_zeros(
            (), dtype=classification.dtype
        )
        moment_full_second_violation = labels.new_zeros(
            (), dtype=classification.dtype
        )
        moment_full_reliability = labels.new_zeros(
            (), dtype=classification.dtype
        )
        moment_full_first_rank = labels.new_zeros(
            (), dtype=classification.dtype
        )
        moment_full_second_rank = labels.new_zeros(
            (), dtype=classification.dtype
        )
        moment_full_weight = float(
            config.get("pom_moment_full_feasibility_weight", 0.0)
        )
        if moment_full_weight > 0.0:
            with torch.autocast(device_type=device.type, enabled=False):
                moment_full_result = full_link_motion_moment_feasibility(
                    model,
                    output,
                    dfs,
                    pair_ids,
                    link_mask=torch.ones_like(
                        pair_ids, dtype=torch.float32
                    ),
                    geometry_mode=str(
                        config.get("pom_moment_geometry_mode", "correct")
                    ),
                    background_quantiles=tuple(
                        float(value)
                        for value in config.get(
                            "pom_moment_background_quantiles",
                            [0.10, 0.20, 0.30],
                        )
                    ),
                    operator_temperature=float(
                        config.get(
                            "pom_moment_operator_temperature", 0.05
                        )
                    ),
                )
            moment_full = moment_full_result.loss
            moment_full_first_violation = (
                moment_full_result.first_violation.detach().mean()
            )
            moment_full_second_violation = (
                moment_full_result.second_violation.detach().mean()
            )
            moment_full_reliability = (
                moment_full_result.reliability.detach().mean()
            )
            moment_full_first_rank = (
                moment_full_result.effective_rank_first.detach().mean()
            )
            moment_full_second_rank = (
                moment_full_result.effective_rank_second.detach().mean()
            )
            loss = loss + moment_full_weight * moment_full

        support_full = labels.new_zeros((), dtype=classification.dtype)
        support_full_quantization = labels.new_zeros(
            (), dtype=classification.dtype
        )
        support_full_reliability = labels.new_zeros(
            (), dtype=classification.dtype
        )
        support_full_rank = labels.new_zeros(
            (), dtype=classification.dtype
        )
        support_full_weight = float(
            config.get("pom_support_full_feasibility_weight", 0.0)
        )
        if support_full_weight > 0.0:
            with torch.autocast(device_type=device.type, enabled=False):
                support_method = str(
                    config.get("pom_support_full_method", "support_hull")
                )
                if support_method == "coherent_witness":
                    witness_result = full_link_coherent_motion_witness(
                        model,
                        output,
                        dfs,
                        pair_ids,
                        link_mask=torch.ones_like(
                            pair_ids, dtype=torch.float32
                        ),
                        background_quantiles=tuple(
                            float(value)
                            for value in config.get(
                                "pom_support_background_quantiles",
                                [0.10, 0.20, 0.30],
                            )
                        ),
                        sign_temperature=float(
                            config.get("pom_support_sign_temperature", 0.10)
                        ),
                        operator_temperature=float(
                            config.get(
                                "pom_support_operator_temperature", 0.05
                            )
                        ),
                        conditioned_certificate=bool(
                            config.get(
                                "pom_support_conditioned_certificate", False
                            )
                        ),
                        preserve_certificate_mass=bool(
                            config.get(
                                "pom_support_preserve_certificate_mass", False
                            )
                        ),
                    )
                    support_full = witness_result.loss
                    support_full_quantization = (
                        witness_result.witness_residual.detach().mean()
                    )
                    support_full_reliability = (
                        witness_result.certificate.detach().mean()
                    )
                    support_full_rank = (
                        witness_result.effective_redundancy.detach().mean()
                    )
                elif support_method == "support_hull":
                    support_full_result = full_link_motion_support_feasibility(
                        model,
                        output,
                        dfs,
                        pair_ids,
                        link_mask=torch.ones_like(
                            pair_ids, dtype=torch.float32
                        ),
                        background_quantiles=tuple(
                            float(value)
                            for value in config.get(
                                "pom_support_background_quantiles",
                                [0.10, 0.20, 0.30],
                            )
                        ),
                        operator_temperature=float(
                            config.get(
                                "pom_support_operator_temperature", 0.05
                            )
                        ),
                        evidence_mode=str(
                            config.get(
                                "pom_support_full_evidence_mode", "leverage"
                            )
                        ),
                    )
                    support_full = support_full_result.loss
                    support_full_quantization = (
                        support_full_result.quantization_error.detach().mean()
                    )
                    support_full_reliability = (
                        support_full_result.reliability.detach().mean()
                    )
                    support_full_rank = (
                        support_full_result.effective_rank.detach().mean()
                    )
                else:
                    raise ValueError(
                        "pom_support_full_method must be 'support_hull' or "
                        f"'coherent_witness', got {support_method!r}."
                    )
            loss = loss + support_full_weight * support_full

        if bool(config.get("pom_exact_evidence_predictive_only", False)):
            if not bool(config.get("pom_evidence_csmi_exact_k3_prior", False)):
                raise ValueError(
                    "pom_exact_evidence_predictive_only requires the exact "
                    "K3 evidence prior"
                )
            # The complete K3 task model is frozen.  Grant the physical
            # likelihood head authority only after it learns to predict a
            # synchronized held link; gesture labels cannot shape reports or
            # precisions in this mode.
            loss = float(
                config.get("pom_motion_posterior_predictive_weight", 1.0)
            ) * motion_posterior_predictive

        if bool(
            config.get(
                "pom_exact_evidence_intertwiner_classification_only", False
            )
        ):
            if not bool(
                config.get("pom_freeze_for_exact_evidence_intertwiner", False)
            ):
                raise ValueError(
                    "intertwiner_classification_only requires the frozen "
                    "exact-evidence intertwiner stage"
                )
            # The likelihood has already been identified by a label-free
            # proper score and is frozen.  Gesture labels may identify only
            # the three O(2)-intertwining coordinates that make that physical
            # state useful to the frozen K3 task chart.
            loss = classification

        gradient_diagnostics = {
            "semantic_physics_cosine": 0.0,
            "physics_gradient_scale": 0.0,
            "semantic_gradient_norm": 0.0,
            "projected_physics_gradient_norm": 0.0,
            "physics_conflict": 0.0,
            "physical_link_agreement": 0.0,
            "semantic_projection_fraction": 0.0,
            "physics_homotopy_factor": 0.0,
        }
        decoder_scoped_minimum_action = (
            minimum_action_weight > 0.0
            and minimum_action_gradient_scope == "motion_decoder"
        )
        reported_loss = loss
        if decoder_scoped_minimum_action:
            reported_loss = (
                reported_loss
                + minimum_action_weight * minimum_action.detach()
            )
        if stable_physics_gradient:
            physical_weight = float(
                config.get("pom_stable_physics_weight", 1.0)
            )
            trust_link_consensus = bool(
                config.get("pom_stable_physics_link_consensus", False)
            )
            observability_routing = bool(
                config.get("pom_stable_physics_observability_routing", False)
            )
            if trust_link_consensus:
                physical_objectives = physical_weight * (
                    output.operator_weights.detach().unsqueeze(-1)
                    * output.per_link_projection_errors
                ).sum(dim=1).mean(dim=0)
            else:
                physical_objectives = physical_weight * projection.unsqueeze(0)
            physical_objective = physical_objectives.mean()
            semantic_projection_fraction = None
            physics_homotopy_factor = 1.0
            if observability_routing:
                semantic_projection_fraction = loo_geometry_observability(
                    model, pair_ids
                ).max(dim=1).values.mean()
                decay_start = config.get(
                    "pom_stable_physics_homotopy_start", None
                )
                if decay_start is not None:
                    decay_start = float(decay_start)
                    progress = float(config.get("_training_progress", 0.0))
                    if progress > decay_start:
                        phase = min(
                            max(
                                (progress - decay_start)
                                / max(1.0 - decay_start, 1e-8),
                                0.0,
                            ),
                            1.0,
                        )
                        # Smooth continuation from the conservative,
                        # geometry-routed objective back to the complete V3
                        # objective.  Approximate physics may select an early
                        # basin, but it is not granted permanent veto power.
                        physics_homotopy_factor = 0.5 * (
                            1.0 + math.cos(math.pi * phase)
                        )
                        semantic_projection_fraction = (
                            semantic_projection_fraction
                            * physics_homotopy_factor
                        )
            reported_loss = loss + physical_objective
            gradient_diagnostics = semantic_feasible_physics_backward(
                model,
                loss,
                physical_objectives,
                scaler=scaler,
                max_physics_ratio=float(
                    config.get("pom_stable_physics_max_ratio", 0.25)
                ),
                trust_link_consensus=trust_link_consensus,
                semantic_projection_fraction=semantic_projection_fraction,
                physics_parameter_scope=str(
                    config.get("pom_stable_physics_parameter_scope", "all")
                ),
            )
            gradient_diagnostics["physics_homotopy_factor"] = (
                physics_homotopy_factor
            )
        else:
            scaler.scale(loss).backward(
                retain_graph=decoder_scoped_minimum_action
            )
            if decoder_scoped_minimum_action:
                # PINN residual solves the motion lift for a *given* sensing
                # operator.  Restricting this backward pass to the temporal
                # state decoder prevents the hidden operator, signal encoder,
                # or classifier from changing merely to make physics easy.
                torch.autograd.backward(
                    scaler.scale(
                        minimum_action_weight * minimum_action
                    ),
                    inputs=tuple(model.motion_decoder.parameters()),
                )
        if stable_physics_gradient:
            clip_model_gradients(model, 1.0)
            if operator_predictive_transport_head is not None:
                torch.nn.utils.clip_grad_norm_(
                    operator_predictive_transport_head.parameters(), 1.0
                )
            optimizer.step()
            scheduler.step()
        else:
            scaler.unscale_(optimizer)
            clip_model_gradients(model, 1.0)
            if operator_predictive_transport_head is not None:
                torch.nn.utils.clip_grad_norm_(
                    operator_predictive_transport_head.parameters(), 1.0
                )
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not use_amp or scaler.get_scale() >= old_scale:
                scheduler.step()

        count = labels.numel()
        window["loss"] += float(reported_loss.item()) * count
        window["cls"] += float(classification.item()) * count
        window["proj"] += float(projection.item()) * count
        window["div"] += float(diversity.item()) * count
        window["joint_motion_envelope"] += float(
            joint_motion_envelope.item()
        ) * count
        window["crossfit"] += float(crossfit.item()) * count
        window["isolated_semantic_fiber_loo"] += float(
            isolated_semantic_fiber_loo.item()
        ) * count
        window["loo_phase"] += float(loo_phase.item()) * count
        window["full_phase"] += float(full_phase.item()) * count
        window["loo_bayes"] += float(loo_bayes.item()) * count
        window["loo_bayes_predictive"] += float(
            loo_bayes_diagnostics["loo_bayes_predictive"].item()
        ) * count
        window["loo_bayes_update"] += float(
            loo_bayes_diagnostics["loo_bayes_update"].item()
        ) * count
        window["loo_bayes_entropy_drop"] += float(
            loo_bayes_diagnostics["loo_bayes_entropy_drop"].item()
        ) * count
        window["loo_bayes_observability"] += float(
            loo_bayes_diagnostics["loo_bayes_observability"].item()
        ) * count
        window["loo_bayes_epistemic_trace"] += float(
            loo_bayes_diagnostics["loo_bayes_epistemic_trace"].item()
        ) * count
        window["loo_bayes_heldout_contraction"] += float(
            loo_bayes_diagnostics[
                "loo_bayes_heldout_contraction"
            ].item()
        ) * count
        window["loo_bayes_null_variance"] += float(
            loo_bayes_diagnostics["loo_bayes_null_variance"].item()
        ) * count
        window["loo_moment_contraction"] += float(
            loo_moment_contraction.item()
        ) * count
        window["loo_projected_moment_predictive"] += float(
            loo_inverse.item()
        ) * count
        window["operator_tail"] += float(operator_tail.item()) * count
        window["contrastive"] += float(contrastive.item()) * count
        window["fiber"] += float(fiber.item()) * count
        window["fiber_distance"] += float(fiber_distance.item()) * count
        window["fiber_confidence"] += float(fiber_confidence.item()) * count
        window["geometry"] += float(geometry.item()) * count
        window["geometry_gap"] += float(geometry_gap.item()) * count
        window["geometry_accuracy"] += float(geometry_accuracy.item()) * count
        window["physical_semantic"] += float(physical_semantic.item()) * count
        window["physical_semantic_entropy"] += float(
            physical_semantic_entropy.item()
        ) * count
        window["temporal_contrast"] += float(temporal_contrast.item()) * count
        window["temporal_gap"] += float(temporal_gap.item()) * count
        window["v717_mask"] += float(v717_mask_loss.item()) * count
        window["v717_mask_kl"] += float(v717_mask_kl.item()) * count
        window["v717_feature"] += float(v717_feature.item()) * count
        window["v717_geometry"] += float(v717_geometry.item()) * count
        window["v717_geometry_gap"] += float(v717_geometry_gap.item()) * count
        window["v717_geometry_accuracy"] += float(
            v717_geometry_accuracy.item()
        ) * count
        window["v719_gauge"] += float(v719_gauge.item()) * count
        window["event_orbit"] += float(event_orbit.item()) * count
        window["event_observable_posterior"] += float(
            event_observable_posterior.item()
        ) * count
        window["paired_projection_field"] += float(
            paired_projection_field.item()
        ) * count
        window["cross_layout_physics"] += float(
            cross_layout_physics.item()
        ) * count
        window["fiber_intersection"] += float(
            fiber_intersection.item()
        ) * count
        window["fiber_intersection_union"] += float(
            fiber_intersection_union.item()
        ) * count
        window["fiber_intersection_quotient"] += float(
            fiber_intersection_quotient.item()
        ) * count
        window["gauge_identification"] += float(
            gauge_identification.item()
        ) * count
        window["gauge_identification_raw"] += float(
            gauge_identification_raw.item()
        ) * count
        window["gauge_identification_rank"] += float(
            gauge_identification_rank.item()
        ) * count
        window["fiber_curvature"] += float(fiber_curvature.item()) * count
        window["minimum_action"] += float(minimum_action.item()) * count
        window["time_reversal"] += float(time_reversal.item()) * count
        window["time_reversal_moment"] += float(
            time_reversal_moment.item()
        ) * count
        window["operator_predictive_transport"] += float(
            operator_predictive_transport.item()
        ) * count
        window["operator_predictive_transport_target"] += float(
            operator_predictive_transport_target.item()
        ) * count
        window["operator_predictive_transport_path"] += float(
            operator_predictive_transport_path.item()
        ) * count
        window["operator_predictive_transport_coefficient"] += float(
            operator_predictive_transport_coefficient.item()
        ) * count
        window["operator_predictive_transport_complementarity"] += float(
            operator_predictive_transport_complementarity.item()
        ) * count
        window["operator_predictive_transport_max_speed"] += float(
            operator_predictive_transport_max_speed.item()
        ) * count
        window["operator_predictive_transport_shuffled_geometry"] += float(
            operator_predictive_transport_shuffled_geometry.item()
        ) * count
        window["operator_predictive_transport_geometry_advantage"] += float(
            operator_predictive_transport_geometry_advantage.item()
        ) * count
        window["operator_predictive_transport_complementarity_response"] += float(
            operator_predictive_transport_complementarity_response.item()
        ) * count
        window["time_reversal_order"] += float(
            time_reversal_order.item()
        ) * count
        window["stationary_moment_quotient"] += float(
            stationary_moment_quotient.item()
        ) * count
        window["projective_moment_ray"] += float(
            projective_moment_ray.item()
        ) * count
        window["relative_projection_relation"] += float(
            relative_projection_relation.item()
        ) * count
        window["geometry_response_relation"] += float(
            geometry_response_relation.item()
        ) * count
        window["geometry_response_counterfactual"] += float(
            geometry_response_counterfactual.item()
        ) * count
        window["geometry_counterfactual_win_rate"] += float(
            getattr(
                model,
                "last_geometry_counterfactual_win_rate",
                geometry_response_counterfactual.detach() * 0.0,
            ).item()
        ) * count
        window["geometry_counterfactual_authority"] += float(
            getattr(
                model,
                "last_geometry_counterfactual_authority",
                geometry_response_counterfactual.detach() * 0.0,
            ).item()
        ) * count
        window["projection_quotient_subspace"] += float(
            projection_quotient_subspace.item()
        ) * count
        window["projection_quotient_observed_rank"] += float(
            getattr(
                model,
                "last_projection_quotient_observed_rank",
                projection_quotient_subspace.detach() * 0.0,
            ).item()
        ) * count
        window["projection_quotient_predicted_rank"] += float(
            getattr(
                model,
                "last_projection_quotient_predicted_rank",
                projection_quotient_subspace.detach() * 0.0,
            ).item()
        ) * count
        window["so2_motion_orbit"] += float(so2_motion_orbit.item()) * count
        window["so2_motion_orbit_rank"] += float(
            getattr(
                model,
                "last_so2_motion_orbit_rank",
                so2_motion_orbit.detach() * 0.0,
            ).item()
        ) * count
        window["so2_motion_orbit_authority"] += float(
            getattr(
                model,
                "last_so2_motion_orbit_authority",
                so2_motion_orbit.detach() * 0.0,
            ).item()
        ) * count
        window["rank_aware_dpc_moment"] += float(
            rank_aware_dpc_moment.item()
        ) * count
        window["rank_aware_dpc_first_authority"] += float(
            getattr(
                model,
                "last_rank_aware_dpc_first_authority",
                rank_aware_dpc_moment.detach() * 0.0,
            ).item()
        ) * count
        window["rank_aware_dpc_second_authority"] += float(
            getattr(
                model,
                "last_rank_aware_dpc_second_authority",
                rank_aware_dpc_moment.detach() * 0.0,
            ).item()
        ) * count
        window["relative_projection_geometry_order"] += float(
            relative_projection_geometry_order.item()
        ) * count
        window["operator_fiber_orbit"] += float(
            operator_fiber_orbit.item()
        ) * count
        window["speed_lower_bound"] += float(
            speed_lower_bound.item()
        ) * count
        for key, diagnostic in minimum_action_diagnostics.items():
            window[key] += float(diagnostic.item()) * count
        window["operator_family_coverage"] += float(
            operator_family_coverage.item()
        ) * count
        window["observable_moment"] += float(
            getattr(
                output,
                "observable_moment_loss",
                output.log_probs.new_zeros(()),
            ).item()
        ) * count
        window["dynamic_frame_reliability"] += float(
            dynamic_frame_reliability.detach().item()
        ) * count
        window["cross_reynolds_repeat_calibration"] += float(
            cross_reynolds_repeat_calibration.detach().item()
        ) * count
        gauge_result = getattr(
            model, "_last_cross_reynolds_gauge_fix_result", None
        )
        window["cross_reynolds_gauge_fix"] += float(
            cross_reynolds_gauge_fix.detach().item()
        ) * count
        if gauge_result is not None:
            window["cross_reynolds_gauge_correct_error"] += float(
                gauge_result.correct_error.detach().item()
            ) * count
            window["cross_reynolds_gauge_counterfactual_error"] += float(
                gauge_result.counterfactual_error.detach().item()
            ) * count
            window["cross_reynolds_gauge_win_rate"] += float(
                gauge_result.correct_geometry_win_rate.detach().item()
            ) * count
        window["cross_reynolds_mean_report_precision"] += float(
            getattr(
                model,
                "_last_cross_reynolds_mean_report_precision",
                cross_reynolds_repeat_calibration.detach() * 0.0,
            ).item()
        ) * count
        window["frame_certificate"] += float(
            frame_certificate.detach().item()
        ) * count
        for key, diagnostic in frame_certificate_diagnostics.items():
            if diagnostic is not None:
                window[key] += float(diagnostic.float().mean().item()) * count
        window["null_motion"] += float(
            null_motion.detach().item()
        ) * count
        for key, diagnostic in null_motion_diagnostics.items():
            if diagnostic is not None:
                window[key] += float(
                    diagnostic.float().mean().item()
                ) * count
        window["geometry_rest"] += float(
            geometry_rest.detach().item()
        ) * count
        for key, diagnostic in geometry_rest_diagnostics.items():
            window[key] += float(
                diagnostic.float().mean().item()
            ) * count
        window["quotient_action"] += float(
            quotient_action.detach().item()
        ) * count
        for key, diagnostic in quotient_action_diagnostics.items():
            window[key] += float(
                diagnostic.float().mean().item()
            ) * count
        window["measure_dynamics"] += float(
            measure_dynamics.detach().item()
        ) * count
        for key in (
            "measure_dynamics_mass",
            "measure_dynamics_carrier",
            "measure_dynamics_covariance",
            "measure_dynamics_third",
            "measure_dynamics_support",
            "measure_dynamics_first_authority",
            "measure_dynamics_second_authority",
        ):
            window[key] += float(
                measure_dynamics_diagnostics.get(
                    key, measure_dynamics.detach() * 0.0
                ).float().mean().item()
            ) * count
        for key in (
            "physics_adapter_displacement",
            "physics_adapter_min_singular",
            "physics_adapter_max_singular",
        ):
            window[key] += float(
                measure_dynamics_diagnostics.get(
                    key, measure_dynamics.detach() * 0.0
                ).float().mean().item()
            ) * count
        window["uot_full_feasibility"] += float(
            uot_full.detach().item()
        ) * count
        window["uot_full_feasible_fraction"] += float(
            uot_full_feasible_fraction.item()
        ) * count
        window["uot_full_raw_transport"] += float(
            uot_full_raw_transport.item()
        ) * count
        window["uot_full_radius"] += float(
            uot_full_radius.item()
        ) * count
        window["uot_set_loo"] += float(
            uot_set_loo.detach().item()
        ) * count
        window["uot_set_loo_source_energy"] += float(
            uot_set_loo_source_energy.item()
        ) * count
        window["uot_set_loo_held_out_energy"] += float(
            uot_set_loo_held_out_energy.item()
        ) * count
        window["moment_full_feasibility"] += float(
            moment_full.detach().item()
        ) * count
        window["moment_full_first_violation"] += float(
            moment_full_first_violation.item()
        ) * count
        window["moment_full_second_violation"] += float(
            moment_full_second_violation.item()
        ) * count
        window["moment_full_reliability"] += float(
            moment_full_reliability.item()
        ) * count
        window["moment_full_first_rank"] += float(
            moment_full_first_rank.item()
        ) * count
        window["moment_full_second_rank"] += float(
            moment_full_second_rank.item()
        ) * count
        window["moment_set_loo"] += float(
            moment_set_loo.detach().item()
        ) * count
        window["moment_set_loo_source_energy"] += float(
            moment_set_loo_source_energy.item()
        ) * count
        window["moment_set_loo_held_out_energy"] += float(
            moment_set_loo_held_out_energy.item()
        ) * count
        window["moment_set_loo_observability"] += float(
            moment_set_loo_observability.item()
        ) * count
        window["support_full_feasibility"] += float(
            support_full.detach().item()
        ) * count
        window["support_full_quantization"] += float(
            support_full_quantization.item()
        ) * count
        window["support_full_reliability"] += float(
            support_full_reliability.item()
        ) * count
        window["support_full_rank"] += float(
            support_full_rank.item()
        ) * count
        window["support_set_loo"] += float(
            support_set_loo.detach().item()
        ) * count
        window["support_set_loo_source_energy"] += float(
            support_set_loo_source_energy.item()
        ) * count
        window["support_set_loo_held_out_energy"] += float(
            support_set_loo_held_out_energy.item()
        ) * count
        window["support_set_loo_observability"] += float(
            support_set_loo_observability.item()
        ) * count
        if output.motion_activity is not None:
            stopped_activity = output.motion_activity.detach().float()
            window["stopped_flow_activity"] += float(
                stopped_activity.mean().item()
            ) * count
            window["stopped_flow_inactive_fraction"] += float(
                (stopped_activity < 0.10).float().mean().item()
            ) * count
            tail = max(stopped_activity.shape[-1] // 4, 1)
            window["stopped_flow_tail_activity"] += float(
                stopped_activity[..., -tail:].mean().item()
            ) * count
        if output.observable_first_rank is not None:
            window["observable_first_rank"] += float(
                output.observable_first_rank.mean().item()
            ) * count
        if output.observable_second_rank is not None:
            window["observable_second_rank"] += float(
                output.observable_second_rank.mean().item()
            ) * count
        if output.restricted_correction_norm is not None:
            window["restricted_correction"] += float(
                output.restricted_correction_norm.mean().item()
            ) * count
        if output.restricted_min_eigenvalue is not None:
            window["restricted_min_eigenvalue"] += float(
                output.restricted_min_eigenvalue.mean().item()
            ) * count
        if output.restricted_effective_rank is not None:
            window["restricted_effective_rank"] += float(
                output.restricted_effective_rank.mean().item()
            ) * count
        if output.restricted_consensus is not None:
            window["restricted_consensus"] += float(
                output.restricted_consensus.mean().item()
            ) * count
        window["restricted_witness_semantic"] += float(
            getattr(
                output,
                "restricted_witness_semantic_loss",
                output.log_probs.new_zeros(()),
            ).item()
        ) * count
        for key, value in gradient_diagnostics.items():
            window[key] += float(value) * count
        window["correct"] += int((output.log_probs.argmax(1) == labels).sum().item())
        window["samples"] += count

        if (
            (step >= eval_start_step and step % eval_every == 0)
            or step == max_steps
        ):
            if source_validation_disabled:
                validation = {
                    key: None
                    for key in (
                        "loss",
                        "classification_loss",
                        "projection_loss",
                        "accuracy",
                        "operator_entropy",
                        "operator_max_probability",
                        "operator_kl_budget",
                        "operator_predictive_gain",
                        "operator_admitted_strength",
                        "restricted_correction_norm",
                        "restricted_min_eigenvalue",
                        "restricted_effective_rank",
                        "restricted_consensus",
                        "observable_moment_loss",
                        "observable_first_rank",
                        "observable_second_rank",
                    )
                }
            else:
                validation = evaluate(
                    model, val_loader, config, device, use_amp
                )
            target_report = None
            target_reports = None
            if step >= target_report_start_step:
                # This is a reporting trace only.  It is never consulted by
                # checkpoint selection, the scheduler, or back-propagation.
                target_reports = {
                    name: evaluate(model, loader, config, device, use_amp)
                    for name, loader in report_test_loaders.items()
                }
                target_report = target_reports[primary_test_name]
            samples = max(window["samples"], 1)
            row = {
                "step": step,
                "train_loss": window["loss"] / samples,
                "train_classification_loss": window["cls"] / samples,
                "train_projection_loss": window["proj"] / samples,
                "train_diversity_loss": window["div"] / samples,
                "train_joint_motion_envelope_loss": (
                    window["joint_motion_envelope"] / samples
                ),
                "train_crossfit_tail_loss": window["crossfit"] / samples,
                "train_isolated_semantic_fiber_loo_loss": (
                    window["isolated_semantic_fiber_loo"] / samples
                ),
                "train_loo_phase_quotient_loss": (
                    window["loo_phase"] / samples
                ),
                "train_full_phase_quotient_loss": (
                    window["full_phase"] / samples
                ),
                "train_loo_bayes_loss": window["loo_bayes"] / samples,
                "train_loo_bayes_predictive_loss": (
                    window["loo_bayes_predictive"] / samples
                ),
                "train_loo_bayes_update_loss": (
                    window["loo_bayes_update"] / samples
                ),
                "train_loo_bayes_entropy_drop": (
                    window["loo_bayes_entropy_drop"] / samples
                ),
                "train_loo_bayes_observability": (
                    window["loo_bayes_observability"] / samples
                ),
                "train_loo_bayes_epistemic_trace_ratio": (
                    window["loo_bayes_epistemic_trace"] / samples
                ),
                "train_loo_bayes_heldout_contraction": (
                    window["loo_bayes_heldout_contraction"] / samples
                ),
                "train_loo_bayes_null_variance_ratio": (
                    window["loo_bayes_null_variance"] / samples
                ),
                "train_loo_projected_moment_contraction_loss": (
                    window["loo_moment_contraction"] / samples
                ),
                "train_loo_projected_moment_predictive_loss": (
                    window["loo_projected_moment_predictive"] / samples
                ),
                "train_operator_tail_loss": window["operator_tail"] / samples,
                "train_physical_contrastive_loss": window["contrastive"] / samples,
                "train_fiber_semantic_loss": window["fiber"] / samples,
                "train_fiber_match_distance": window["fiber_distance"] / samples,
                "train_fiber_observability_confidence": (
                    window["fiber_confidence"] / samples
                ),
                "train_counterfactual_geometry_loss": window["geometry"] / samples,
                "train_counterfactual_geometry_gap": (
                    window["geometry_gap"] / samples
                ),
                "train_counterfactual_geometry_accuracy": (
                    window["geometry_accuracy"] / samples
                ),
                "train_physical_semantic_consensus_loss": (
                    window["physical_semantic"] / samples
                ),
                "train_physical_semantic_reliability_entropy": (
                    window["physical_semantic_entropy"] / samples
                ),
                "train_crosslink_temporal_contrast_loss": (
                    window["temporal_contrast"] / samples
                ),
                "train_crosslink_temporal_gap": (
                    window["temporal_gap"] / samples
                ),
                "train_v717_mask_semantic_loss": window["v717_mask"] / samples,
                "train_v717_mask_kl": window["v717_mask_kl"] / samples,
                "train_v717_frozen_feature_loss": window["v717_feature"] / samples,
                "train_v717_geometry_loss": window["v717_geometry"] / samples,
                "train_v717_geometry_gap": window["v717_geometry_gap"] / samples,
                "train_v717_geometry_accuracy": (
                    window["v717_geometry_accuracy"] / samples
                ),
                "train_v719_particle_gauge_loss": window["v719_gauge"] / samples,
                "train_event_layout_orbit_loss": window["event_orbit"] / samples,
                "train_event_observable_posterior_loss": (
                    window["event_observable_posterior"] / samples
                ),
                "train_paired_projection_field_loss": (
                    window["paired_projection_field"] / samples
                ),
                "train_cross_layout_physics_loss": (
                    window["cross_layout_physics"] / samples
                ),
                "train_fiber_intersection_loss": (
                    window["fiber_intersection"] / samples
                ),
                "train_fiber_intersection_union_loss": (
                    window["fiber_intersection_union"] / samples
                ),
                "train_fiber_intersection_quotient_loss": (
                    window["fiber_intersection_quotient"] / samples
                ),
                "train_gauge_identification_loss": (
                    window["gauge_identification"] / samples
                ),
                "train_gauge_identification_raw_msd": (
                    window["gauge_identification_raw"] / samples
                ),
                "train_gauge_identification_mean_rank": (
                    window["gauge_identification_rank"] / samples
                ),
                "train_weak_evidence_fiber_curvature_loss": (
                    window["fiber_curvature"] / samples
                ),
                "train_projection_minimum_action_loss": (
                    window["minimum_action"] / samples
                ),
                "train_time_reversal_equivariance_loss": (
                    window["time_reversal"] / samples
                ),
                "train_time_reversal_moment_loss": (
                    window["time_reversal_moment"] / samples
                ),
                "train_operator_predictive_transport_loss": (
                    window["operator_predictive_transport"] / samples
                ),
                "train_operator_predictive_transport_target_loss": (
                    window["operator_predictive_transport_target"] / samples
                ),
                "train_operator_predictive_transport_path_loss": (
                    window["operator_predictive_transport_path"] / samples
                ),
                "train_operator_predictive_transport_coefficient_norm": (
                    window["operator_predictive_transport_coefficient"] / samples
                ),
                "train_operator_predictive_transport_complementarity": (
                    window["operator_predictive_transport_complementarity"] / samples
                ),
                "train_operator_predictive_transport_max_speed": (
                    window["operator_predictive_transport_max_speed"] / samples
                ),
                "train_operator_predictive_transport_shuffled_geometry_loss": (
                    window["operator_predictive_transport_shuffled_geometry"]
                    / samples
                ),
                "train_operator_predictive_transport_geometry_advantage": (
                    window["operator_predictive_transport_geometry_advantage"]
                    / samples
                ),
                "train_operator_predictive_transport_complementarity_response": (
                    window[
                        "operator_predictive_transport_complementarity_response"
                    ]
                    / samples
                ),
                "train_time_reversal_observation_order_loss": (
                    window["time_reversal_order"] / samples
                ),
                "train_stationary_moment_quotient_loss": (
                    window["stationary_moment_quotient"] / samples
                ),
                "train_projective_moment_ray_loss": (
                    window["projective_moment_ray"] / samples
                ),
                "train_relative_projection_relation_loss": (
                    window["relative_projection_relation"] / samples
                ),
                "train_geometry_response_relation_loss": (
                    window["geometry_response_relation"] / samples
                ),
                "train_geometry_response_counterfactual_loss": (
                    window["geometry_response_counterfactual"] / samples
                ),
                "train_geometry_counterfactual_win_rate": (
                    window["geometry_counterfactual_win_rate"] / samples
                ),
                "train_geometry_counterfactual_authority": (
                    window["geometry_counterfactual_authority"] / samples
                ),
                "train_projection_quotient_subspace_loss": (
                    window["projection_quotient_subspace"] / samples
                ),
                "train_projection_quotient_observed_rank": (
                    window["projection_quotient_observed_rank"] / samples
                ),
                "train_projection_quotient_predicted_rank": (
                    window["projection_quotient_predicted_rank"] / samples
                ),
                "train_so2_motion_orbit_loss": (
                    window["so2_motion_orbit"] / samples
                ),
                "train_so2_motion_orbit_rank": (
                    window["so2_motion_orbit_rank"] / samples
                ),
                "train_so2_motion_orbit_authority": (
                    window["so2_motion_orbit_authority"] / samples
                ),
                "train_rank_aware_dpc_moment_loss": (
                    window["rank_aware_dpc_moment"] / samples
                ),
                "train_rank_aware_dpc_first_authority": (
                    window["rank_aware_dpc_first_authority"] / samples
                ),
                "train_rank_aware_dpc_second_authority": (
                    window["rank_aware_dpc_second_authority"] / samples
                ),
                "train_relative_projection_geometry_order_loss": (
                    window["relative_projection_geometry_order"] / samples
                ),
                "train_operator_fiber_orbit_loss": (
                    window["operator_fiber_orbit"] / samples
                ),
                "train_speed_lower_bound_loss": (
                    window["speed_lower_bound"] / samples
                ),
                "train_latent_action": (
                    window["latent_action"] / samples
                ),
                "train_observable_action_lower_bound": (
                    window["observable_action_lower_bound"] / samples
                ),
                "train_excess_action": (
                    window["excess_action"] / samples
                ),
                "train_minimum_action_weak_evidence_weight": (
                    window["minimum_action_weak_evidence_weight"] / samples
                ),
                "train_stopped_flow_activity": (
                    window["stopped_flow_activity"] / samples
                ),
                "train_stopped_flow_inactive_fraction": (
                    window["stopped_flow_inactive_fraction"] / samples
                ),
                "train_stopped_flow_tail_activity": (
                    window["stopped_flow_tail_activity"] / samples
                ),
                "train_operator_family_coverage_loss": (
                    window["operator_family_coverage"] / samples
                ),
                "train_observable_moment_loss": (
                    window["observable_moment"] / samples
                ),
                "train_observable_first_rank": (
                    window["observable_first_rank"] / samples
                ),
                "train_observable_second_rank": (
                    window["observable_second_rank"] / samples
                ),
                "train_dynamic_frame_reliability_loss": (
                    window["dynamic_frame_reliability"] / samples
                ),
                "train_cross_reynolds_repeat_calibration_loss": (
                    window["cross_reynolds_repeat_calibration"] / samples
                ),
                "train_cross_reynolds_gauge_fix_loss": (
                    window["cross_reynolds_gauge_fix"] / samples
                ),
                "train_cross_reynolds_gauge_correct_error": (
                    window["cross_reynolds_gauge_correct_error"] / samples
                ),
                "train_cross_reynolds_gauge_counterfactual_error": (
                    window["cross_reynolds_gauge_counterfactual_error"]
                    / samples
                ),
                "train_cross_reynolds_gauge_win_rate": (
                    window["cross_reynolds_gauge_win_rate"] / samples
                ),
                "train_cross_reynolds_mean_report_precision": (
                    window["cross_reynolds_mean_report_precision"] / samples
                ),
                "train_frame_certificate_loss": (
                    window["frame_certificate"] / samples
                ),
                "train_frame_certificate_interval_width": (
                    window["frame_certificate_width"] / samples
                ),
                "train_frame_certificate_upper": (
                    window["frame_certificate_upper"] / samples
                ),
                "train_frame_certificate_correction": (
                    window["frame_certificate_correction"] / samples
                ),
                "train_frame_certificate_condition": (
                    window["frame_certificate_condition"] / samples
                ),
                "train_frame_certificate_inactive_fraction": (
                    window["frame_certificate_inactive"] / samples
                ),
                "train_null_motion_loss": (
                    window["null_motion"] / samples
                ),
                "train_null_motion_quiet_support": (
                    window["null_motion_quiet_support"] / samples
                ),
                "train_null_motion_activity": (
                    window["null_motion_activity"] / samples
                ),
                "train_null_motion_condition": (
                    window["null_motion_condition"] / samples
                ),
                "train_null_motion_energy": (
                    window["null_motion_energy"] / samples
                ),
                "train_geometry_certified_rest_loss": (
                    window["geometry_rest"] / samples
                ),
                "train_geometry_rest_active_fraction": (
                    window["geometry_rest_active"] / samples
                ),
                "train_geometry_rest_min_eigenvalue": (
                    window["geometry_rest_min_eigenvalue"] / samples
                ),
                "train_geometry_rest_latent_energy": (
                    window["geometry_rest_latent_energy"] / samples
                ),
                "train_geometry_rest_upper": (
                    window["geometry_rest_upper"] / samples
                ),
                "train_carrier_split_quotient_action_loss": (
                    window["quotient_action"] / samples
                ),
                "train_m6_measure_dynamics_loss": (
                    window["measure_dynamics"] / samples
                ),
                "train_m6_measure_dynamics_mass": (
                    window["measure_dynamics_mass"] / samples
                ),
                "train_m6_measure_dynamics_carrier": (
                    window["measure_dynamics_carrier"] / samples
                ),
                "train_m6_measure_dynamics_covariance": (
                    window["measure_dynamics_covariance"] / samples
                ),
                "train_m6_measure_dynamics_third": (
                    window["measure_dynamics_third"] / samples
                ),
                "train_m6_measure_dynamics_support": (
                    window["measure_dynamics_support"] / samples
                ),
                "train_m7_dynamics_first_authority": (
                    window["measure_dynamics_first_authority"] / samples
                ),
                "train_m7_dynamics_second_authority": (
                    window["measure_dynamics_second_authority"] / samples
                ),
                "train_m6_physics_adapter_displacement": (
                    window["physics_adapter_displacement"] / samples
                ),
                "train_m6_physics_adapter_min_singular": (
                    window["physics_adapter_min_singular"] / samples
                ),
                "train_m6_physics_adapter_max_singular": (
                    window["physics_adapter_max_singular"] / samples
                ),
                "train_uot_full_feasibility_loss": (
                    window["uot_full_feasibility"] / samples
                ),
                "train_uot_full_feasible_fraction": (
                    window["uot_full_feasible_fraction"] / samples
                ),
                "train_uot_full_raw_transport": (
                    window["uot_full_raw_transport"] / samples
                ),
                "train_uot_full_ambiguity_radius": (
                    window["uot_full_radius"] / samples
                ),
                "train_uot_set_loo_loss": (
                    window["uot_set_loo"] / samples
                ),
                "train_uot_set_loo_source_energy": (
                    window["uot_set_loo_source_energy"] / samples
                ),
                "train_uot_set_loo_held_out_energy": (
                    window["uot_set_loo_held_out_energy"] / samples
                ),
                "train_moment_full_feasibility_loss": (
                    window["moment_full_feasibility"] / samples
                ),
                "train_moment_full_first_violation": (
                    window["moment_full_first_violation"] / samples
                ),
                "train_moment_full_second_violation": (
                    window["moment_full_second_violation"] / samples
                ),
                "train_moment_full_reliability": (
                    window["moment_full_reliability"] / samples
                ),
                "train_moment_full_first_rank": (
                    window["moment_full_first_rank"] / samples
                ),
                "train_moment_full_second_rank": (
                    window["moment_full_second_rank"] / samples
                ),
                "train_moment_set_loo_loss": (
                    window["moment_set_loo"] / samples
                ),
                "train_moment_set_loo_source_energy": (
                    window["moment_set_loo_source_energy"] / samples
                ),
                "train_moment_set_loo_held_out_energy": (
                    window["moment_set_loo_held_out_energy"] / samples
                ),
                "train_moment_set_loo_observability": (
                    window["moment_set_loo_observability"] / samples
                ),
                "train_support_full_feasibility_loss": (
                    window["support_full_feasibility"] / samples
                ),
                "train_support_full_quantization": (
                    window["support_full_quantization"] / samples
                ),
                "train_support_full_reliability": (
                    window["support_full_reliability"] / samples
                ),
                "train_support_full_rank": (
                    window["support_full_rank"] / samples
                ),
                "train_support_set_loo_loss": (
                    window["support_set_loo"] / samples
                ),
                "train_support_set_loo_source_energy": (
                    window["support_set_loo_source_energy"] / samples
                ),
                "train_support_set_loo_held_out_energy": (
                    window["support_set_loo_held_out_energy"] / samples
                ),
                "train_support_set_loo_observability": (
                    window["support_set_loo_observability"] / samples
                ),
                "train_quotient_carrier_action": (
                    window["quotient_carrier_action"] / samples
                ),
                "train_quotient_split_action": (
                    window["quotient_split_action"] / samples
                ),
                "train_restricted_correction_norm": (
                    window["restricted_correction"] / samples
                ),
                "train_restricted_min_eigenvalue": (
                    window["restricted_min_eigenvalue"] / samples
                ),
                "train_restricted_effective_rank": (
                    window["restricted_effective_rank"] / samples
                ),
                "train_restricted_consensus": (
                    window["restricted_consensus"] / samples
                ),
                "train_restricted_witness_semantic_loss": (
                    window["restricted_witness_semantic"] / samples
                ),
                "train_semantic_physics_cosine": (
                    window["semantic_physics_cosine"] / samples
                ),
                "train_physics_gradient_scale": (
                    window["physics_gradient_scale"] / samples
                ),
                "train_semantic_gradient_norm": (
                    window["semantic_gradient_norm"] / samples
                ),
                "train_projected_physics_gradient_norm": (
                    window["projected_physics_gradient_norm"] / samples
                ),
                "train_physics_conflict_fraction": (
                    window["physics_conflict"] / samples
                ),
                "train_physical_link_agreement": (
                    window["physical_link_agreement"] / samples
                ),
                "train_semantic_projection_fraction": (
                    window["semantic_projection_fraction"] / samples
                ),
                "train_physics_homotopy_factor": (
                    window["physics_homotopy_factor"] / samples
                ),
                "train_accuracy": window["correct"] / samples,
                "source_val_loss": validation["loss"],
                "source_val_classification_loss": validation["classification_loss"],
                "source_val_projection_loss": validation["projection_loss"],
                "source_val_accuracy": validation["accuracy"],
                "source_val_operator_entropy": validation["operator_entropy"],
                "source_val_operator_max_probability": validation[
                    "operator_max_probability"
                ],
                "source_val_operator_kl_budget": validation["operator_kl_budget"],
                "source_val_operator_predictive_gain": validation[
                    "operator_predictive_gain"
                ],
                "source_val_operator_admitted_strength": validation[
                    "operator_admitted_strength"
                ],
                "source_val_restricted_correction_norm": validation[
                    "restricted_correction_norm"
                ],
                "source_val_restricted_min_eigenvalue": validation[
                    "restricted_min_eigenvalue"
                ],
                "source_val_restricted_effective_rank": validation[
                    "restricted_effective_rank"
                ],
                "source_val_restricted_consensus": validation[
                    "restricted_consensus"
                ],
                "source_val_observable_moment_loss": validation[
                    "observable_moment_loss"
                ],
                "source_val_observable_first_rank": validation[
                    "observable_first_rank"
                ],
                "source_val_observable_second_rank": validation[
                    "observable_second_rank"
                ],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.time() - start,
            }
            if source_validation_disabled:
                for key in tuple(row):
                    if key.startswith("source_val_"):
                        row.pop(key)
            if target_report is not None:
                row.update(
                    {
                        "target_report_accuracy": target_report["accuracy"],
                        "target_report_classification_loss": target_report[
                            "classification_loss"
                        ],
                        "target_report_projection_loss": target_report[
                            "projection_loss"
                        ],
                        "target_report_operator_entropy": target_report[
                            "operator_entropy"
                        ],
                        "target_report_operator_max_probability": target_report[
                            "operator_max_probability"
                        ],
                        "target_report_operator_kl_budget": target_report[
                            "operator_kl_budget"
                        ],
                        "target_report_operator_predictive_gain": target_report[
                            "operator_predictive_gain"
                        ],
                        "target_report_operator_admitted_strength": target_report[
                            "operator_admitted_strength"
                        ],
                    }
                )
                row["target_report_by_layout"] = {
                    name: {
                        "accuracy": metrics["accuracy"],
                        "classification_loss": metrics["classification_loss"],
                        "projection_loss": metrics["projection_loss"],
                    }
                    for name, metrics in target_reports.items()
                }
            history.append(row)
            print(json.dumps(row), flush=True)
            if step in periodic_checkpoint_steps:
                torch.save(
                    {
                        "model_state_dict": cpu_state_dict(model),
                        "config": config,
                        "training_step": step,
                        "validation": validation,
                    },
                    output_dir / f"step_{step:04d}_checkpoint.pth",
                )
            if source_validation_disabled and step == max_steps:
                best_accuracy = None
                best_step = max_steps
                best_state = copy.deepcopy(cpu_state_dict(model))
            elif (
                not source_validation_disabled
                and step >= source_selection_start_step
                and validation["accuracy"] > best_accuracy
            ):
                best_accuracy = validation["accuracy"]
                best_step = step
                best_state = copy.deepcopy(cpu_state_dict(model))
            window = dict(
                loss=0.0, cls=0.0, proj=0.0, div=0.0,
                joint_motion_envelope=0.0,
                crossfit=0.0, isolated_semantic_fiber_loo=0.0,
                loo_phase=0.0, full_phase=0.0,
                loo_bayes=0.0, loo_bayes_predictive=0.0,
                loo_bayes_update=0.0, loo_bayes_entropy_drop=0.0,
                loo_bayes_observability=0.0,
                loo_bayes_epistemic_trace=0.0,
                loo_bayes_heldout_contraction=0.0,
                loo_bayes_null_variance=0.0,
                loo_moment_contraction=0.0,
                loo_projected_moment_predictive=0.0,
                operator_tail=0.0, contrastive=0.0,
                fiber=0.0, fiber_distance=0.0, fiber_confidence=0.0,
                geometry=0.0, geometry_gap=0.0, geometry_accuracy=0.0,
                physical_semantic=0.0, physical_semantic_entropy=0.0,
                temporal_contrast=0.0, temporal_gap=0.0,
                v717_mask=0.0, v717_mask_kl=0.0,
                v717_feature=0.0, v717_geometry=0.0,
                v717_geometry_gap=0.0, v717_geometry_accuracy=0.0,
                v719_gauge=0.0,
                restricted_correction=0.0,
                restricted_min_eigenvalue=0.0,
                restricted_effective_rank=0.0,
                restricted_consensus=0.0,
                restricted_witness_semantic=0.0,
                semantic_physics_cosine=0.0,
                physics_gradient_scale=0.0,
                semantic_gradient_norm=0.0,
                projected_physics_gradient_norm=0.0,
                physics_conflict=0.0,
                physical_link_agreement=0.0,
                semantic_projection_fraction=0.0,
                physics_homotopy_factor=0.0,
                event_orbit=0.0,
                event_observable_posterior=0.0,
                paired_projection_field=0.0,
                cross_layout_physics=0.0,
                fiber_intersection=0.0,
                fiber_intersection_union=0.0,
                fiber_intersection_quotient=0.0,
                gauge_identification=0.0,
                gauge_identification_raw=0.0,
                gauge_identification_rank=0.0,
                fiber_curvature=0.0,
                minimum_action=0.0,
                time_reversal=0.0,
                time_reversal_moment=0.0,
                operator_predictive_transport=0.0,
                operator_predictive_transport_target=0.0,
                operator_predictive_transport_path=0.0,
                operator_predictive_transport_coefficient=0.0,
                operator_predictive_transport_complementarity=0.0,
                operator_predictive_transport_max_speed=0.0,
                operator_predictive_transport_shuffled_geometry=0.0,
                operator_predictive_transport_geometry_advantage=0.0,
                operator_predictive_transport_complementarity_response=0.0,
                time_reversal_order=0.0,
                stationary_moment_quotient=0.0,
                projective_moment_ray=0.0,
                relative_projection_relation=0.0,
                relative_projection_geometry_order=0.0,
                geometry_response_relation=0.0,
                geometry_response_counterfactual=0.0,
                geometry_counterfactual_win_rate=0.0,
                geometry_counterfactual_authority=0.0,
                projection_quotient_subspace=0.0,
                projection_quotient_observed_rank=0.0,
                projection_quotient_predicted_rank=0.0,
                so2_motion_orbit=0.0,
                so2_motion_orbit_rank=0.0,
                so2_motion_orbit_authority=0.0,
                rank_aware_dpc_moment=0.0,
                rank_aware_dpc_first_authority=0.0,
                rank_aware_dpc_second_authority=0.0,
                operator_fiber_orbit=0.0,
                speed_lower_bound=0.0,
                latent_action=0.0,
                observable_action_lower_bound=0.0,
                excess_action=0.0,
                minimum_action_weak_evidence_weight=0.0,
                operator_family_coverage=0.0,
                observable_moment=0.0,
                observable_first_rank=0.0,
                observable_second_rank=0.0,
                dynamic_frame_reliability=0.0,
                cross_reynolds_repeat_calibration=0.0,
                cross_reynolds_mean_report_precision=0.0,
                cross_reynolds_gauge_fix=0.0,
                cross_reynolds_gauge_correct_error=0.0,
                cross_reynolds_gauge_counterfactual_error=0.0,
                cross_reynolds_gauge_win_rate=0.0,
                frame_certificate=0.0,
                frame_certificate_width=0.0,
                frame_certificate_upper=0.0,
                frame_certificate_correction=0.0,
                frame_certificate_condition=0.0,
                frame_certificate_inactive=0.0,
                null_motion=0.0,
                null_motion_quiet_support=0.0,
                null_motion_activity=0.0,
                null_motion_condition=0.0,
                null_motion_energy=0.0,
                geometry_rest=0.0,
                geometry_rest_active=0.0,
                geometry_rest_min_eigenvalue=0.0,
                geometry_rest_latent_energy=0.0,
                geometry_rest_upper=0.0,
                quotient_action=0.0,
                quotient_carrier_action=0.0,
                quotient_split_action=0.0,
                measure_dynamics=0.0,
                measure_dynamics_mass=0.0,
                measure_dynamics_carrier=0.0,
                measure_dynamics_covariance=0.0,
                measure_dynamics_third=0.0,
                measure_dynamics_support=0.0,
                measure_dynamics_first_authority=0.0,
                measure_dynamics_second_authority=0.0,
                physics_adapter_displacement=0.0,
                physics_adapter_min_singular=0.0,
                physics_adapter_max_singular=0.0,
                uot_full_feasibility=0.0,
                uot_full_feasible_fraction=0.0,
                uot_full_raw_transport=0.0,
                uot_full_radius=0.0,
                uot_set_loo=0.0,
                uot_set_loo_source_energy=0.0,
                uot_set_loo_held_out_energy=0.0,
                moment_full_feasibility=0.0,
                moment_full_first_violation=0.0,
                moment_full_second_violation=0.0,
                moment_full_reliability=0.0,
                moment_full_first_rank=0.0,
                moment_full_second_rank=0.0,
                moment_set_loo=0.0,
                moment_set_loo_source_energy=0.0,
                moment_set_loo_held_out_energy=0.0,
                moment_set_loo_observability=0.0,
                support_full_feasibility=0.0,
                support_full_quantization=0.0,
                support_full_reliability=0.0,
                support_full_rank=0.0,
                support_set_loo=0.0,
                support_set_loo_source_energy=0.0,
                support_set_loo_held_out_energy=0.0,
                support_set_loo_observability=0.0,
                stopped_flow_activity=0.0,
                stopped_flow_inactive_fraction=0.0,
                stopped_flow_tail_activity=0.0,
                correct=0, samples=0,
            )
            model.train()
            if bool(config.get("pom_freeze_cross_reynolds_report", False)):
                # Keep frozen BatchNorm statistics fixed as well as weights;
                # otherwise Stage B would silently change the calibrated RF
                # coordinate despite zero parameter gradients.
                model.signal_encoder.eval()
                model.canonical_neural_evidence_head.eval()
            if bool(
                config.get(
                    "pom_freeze_for_exact_evidence_intertwiner", False
                )
            ):
                # Only a standalone three-scalar parameter is trainable.
                # Keep every frozen BatchNorm/dropout buffer immutable;
                # otherwise the nominal alpha=0 boundary would silently
                # cease to be the exact K3/proper-evidence checkpoint.
                model.eval()
            if bool(config.get("pom_freeze_vector_factor_backbone", False)):
                model.eval()
                model.cross_reynolds_vector_factor_head.train()
            if bool(config.get("pom_freeze_except_motion_classifier", False)):
                # Keep every frozen BatchNorm/dropout buffer immutable too;
                # otherwise this would no longer be a frozen-K3 intervention.
                model.eval()
                model.motion_classifier.train()
            if v717_enabled:
                model.signal_encoder.branch_dfs.eval()

    if best_state is None:
        raise RuntimeError("No POM checkpoint was produced.")
    final_state = copy.deepcopy(cpu_state_dict(model))
    final_metrics = None
    if bool(config.get("save_final_checkpoint", False)):
        final_source = (
            None
            if source_validation_disabled
            else evaluate(model, val_loader, config, device, use_amp)
        )
        final_target = evaluate(model, test_loader, config, device, use_amp)
        final_metrics = {
            "step": max_steps,
            "source_val_accuracy": (
                None if final_source is None else final_source["accuracy"]
            ),
            "source_val_classification_loss": (
                None
                if final_source is None
                else final_source["classification_loss"]
            ),
            "target_test_accuracy": final_target["accuracy"],
            "target_test_classification_loss": final_target["classification_loss"],
            "target_test_projection_loss": final_target["projection_loss"],
        }
    model.load_state_dict(best_state)
    if strict_loo:
        source_raw = collect_loo_raw(model, val_loader, device, use_amp)
        calibration = calibrate_on_source(source_raw, config)
        target_raw = collect_loo_raw(model, test_loader, device, use_amp)
        uncalibrated_temperature = 1.0 / float(
            config.get("pom_projection_posterior_scale", 20.0)
        )
        target_uncalibrated = score_raw(
            target_raw, temperature=uncalibrated_temperature
        )
        target_calibrated = score_raw(
            target_raw, temperature=calibration["temperature"]
        )
        target_robust = score_raw(
            target_raw,
            temperature=calibration["temperature"],
            rho=calibration["rho"],
            evidence_reference=calibration["evidence_reference"],
            evidence_scale=calibration["evidence_scale"],
        )
        target = {
            "accuracy": target_robust["accuracy"],
            "classification_loss": target_robust["nll"],
            "projection_loss": target_robust["projection_loss"],
            "operator_entropy": target_robust["operator_entropy"],
            "samples": int(target_raw["labels"].numel()),
        }
    elif hybrid_loo:
        source_full_raw = collect_raw(model, val_loader, device, use_amp, loo=False)
        source_loo_raw = collect_raw(model, val_loader, device, use_amp, loo=True)
        calibration = calibrate_hybrid_on_source(source_full_raw, source_loo_raw, config)
        target_full_raw = collect_raw(model, test_loader, device, use_amp, loo=False)
        target_loo_raw = collect_raw(model, test_loader, device, use_amp, loo=True)
        target_uncalibrated = score_raw(
            target_full_raw,
            temperature=1.0 / float(config.get("pom_projection_posterior_scale", 20.0)),
        )
        target_calibrated = score_raw(
            target_full_raw, temperature=calibration["full_temperature"]
        )
        target_robust = score_hybrid_raw(
            target_full_raw,
            target_loo_raw,
            full_temperature=calibration["full_temperature"],
            loo_temperature=calibration["loo_temperature"],
            rho=calibration["rho"],
            evidence_reference=calibration["evidence_reference"],
            evidence_scale=calibration["evidence_scale"],
        )
        target = {
            "accuracy": target_robust["accuracy"],
            "classification_loss": target_robust["nll"],
            "projection_loss": target_robust["projection_loss"],
            "operator_entropy": target_robust["operator_entropy"],
            "samples": int(target_full_raw["labels"].numel()),
        }
    else:
        calibration = None
        target_uncalibrated = target_calibrated = target_robust = None
        target = evaluate(model, test_loader, config, device, use_amp)
    if additional_test_loaders and (strict_loo or hybrid_loo):
        raise ValueError(
            "Multiple target reporting layouts are not supported with calibrated LOO."
        )
    target_tests = {
        primary_test_name: {
            **serializable_metrics(target),
            "samples": len(test_loader.dataset),
        }
    }
    for name, loader in additional_test_loaders.items():
        metrics = evaluate(model, loader, config, device, use_amp)
        target_tests[name] = {
            **serializable_metrics(metrics),
            "samples": len(loader.dataset),
        }
    result = {
        "seed": seed,
        "max_train_steps": max_steps,
        "best_source_val_step": best_step,
        "best_source_val_accuracy": best_accuracy,
        "target_test_accuracy": target["accuracy"],
        "target_test_classification_loss": target["classification_loss"],
        "target_test_projection_loss": target["projection_loss"],
        "target_test_operator_entropy": target["operator_entropy"],
        "target_test_operator_max_probability": target.get(
            "operator_max_probability", 0.0
        ),
        "target_test_operator_kl_budget": target.get("operator_kl_budget", 0.0),
        "target_test_operator_predictive_gain": target.get(
            "operator_predictive_gain", 0.0
        ),
        "target_test_operator_admitted_strength": target.get(
            "operator_admitted_strength", 0.0
        ),
        "target_test_restricted_correction_norm": target.get(
            "restricted_correction_norm", 0.0
        ),
        "target_test_restricted_min_eigenvalue": target.get(
            "restricted_min_eigenvalue", 0.0
        ),
        "target_test_restricted_effective_rank": target.get(
            "restricted_effective_rank", 0.0
        ),
        "target_test_restricted_consensus": target.get(
            "restricted_consensus", 0.0
        ),
        "target_test_observable_moment_loss": target.get(
            "observable_moment_loss", 0.0
        ),
        "target_test_observable_first_rank": target.get(
            "observable_first_rank", 0.0
        ),
        "target_test_observable_second_rank": target.get(
            "observable_second_rank", 0.0
        ),
        "train_samples": len(train_loader.dataset),
        "source_val_samples": (
            0 if source_validation_disabled else len(val_loader.dataset)
        ),
        "target_test_samples": len(test_loader.dataset),
        "target_tests": target_tests,
        "elapsed_seconds": time.time() - start,
    }
    if source_validation_disabled:
        result.pop("best_source_val_step", None)
        result.pop("best_source_val_accuracy", None)
        result["final_training_step"] = max_steps
    target_report_rows = [
        row for row in history if "target_report_accuracy" in row
    ]
    target_report_count = max(int(config.get("target_report_epochs", 5)), 1)
    target_report_rows = target_report_rows[-target_report_count:]
    if target_report_rows:
        target_values = np.asarray(
            [row["target_report_accuracy"] for row in target_report_rows],
            dtype=np.float64,
        )
        result["target_last_epochs"] = [
            {
                "step": int(row["step"]),
                "accuracy": float(row["target_report_accuracy"]),
                "classification_loss": float(
                    row["target_report_classification_loss"]
                ),
                "operator_entropy": float(row["target_report_operator_entropy"]),
                "operator_max_probability": float(
                    row["target_report_operator_max_probability"]
                ),
                "operator_kl_budget": float(
                    row["target_report_operator_kl_budget"]
                ),
                "operator_predictive_gain": float(
                    row["target_report_operator_predictive_gain"]
                ),
                "operator_admitted_strength": float(
                    row["target_report_operator_admitted_strength"]
                ),
            }
            for row in target_report_rows
        ]
        result["target_last_epochs_mean_accuracy"] = float(
            target_values.mean()
        )
        result["target_last_epochs_std_accuracy"] = float(
            target_values.std()
        )
        result["target_last_epochs_by_layout"] = {}
        for name in report_test_loaders:
            layout_values = np.asarray(
                [
                    row["target_report_by_layout"][name]["accuracy"]
                    for row in target_report_rows
                ],
                dtype=np.float64,
            )
            result["target_last_epochs_by_layout"][name] = {
                "values": [float(value) for value in layout_values],
                "mean_accuracy": float(layout_values.mean()),
                "std_accuracy": float(layout_values.std()),
                "samples": int(target_tests[name]["samples"]),
            }
    if final_metrics is not None:
        result["final_checkpoint"] = final_metrics
    if strict_loo:
        result["calibration"] = {
            "temperature": calibration["temperature"],
            "rho": calibration["rho"],
            "evidence_reference": calibration["evidence_reference"],
            "evidence_scale": calibration["evidence_scale"],
            "source_uncalibrated": serializable_metrics(
                calibration["source_uncalibrated"]
            ),
            "source_calibrated": serializable_metrics(calibration["source_calibrated"]),
            "source_robust": serializable_metrics(calibration["source_robust"]),
        }
        result["target_uncalibrated"] = serializable_metrics(target_uncalibrated)
        result["target_calibrated"] = serializable_metrics(target_calibrated)
        result["target_robust"] = serializable_metrics(target_robust)
    elif hybrid_loo:
        result["calibration"] = {
            "full_temperature": calibration["full_temperature"],
            "loo_temperature": calibration["loo_temperature"],
            "rho": calibration["rho"],
            "evidence_reference": calibration["evidence_reference"],
            "evidence_scale": calibration["evidence_scale"],
            "source_full_calibrated": serializable_metrics(
                calibration["source_full_calibrated"]
            ),
            "source_hybrid_robust": serializable_metrics(
                calibration["source_hybrid_robust"]
            ),
        }
        result["target_uncalibrated_full"] = serializable_metrics(target_uncalibrated)
        result["target_calibrated_full"] = serializable_metrics(target_calibrated)
        result["target_hybrid_robust"] = serializable_metrics(target_robust)
    if checkpoint_policy != "final_only":
        torch.save(
            {"model_state_dict": best_state, "config": config, "result": result},
            output_dir / "best_source_val_checkpoint.pth",
        )
    if final_metrics is not None and checkpoint_policy != "best_only":
        torch.save(
            {"model_state_dict": final_state, "config": config, "result": result},
            output_dir / "final_step_checkpoint.pth",
        )
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        # Evaluation-only diagnostics can add fields after the first history row.
        # Preserve every field in first-seen order instead of assuming a fixed
        # schema from history[0].
        history_fieldnames = list(
            dict.fromkeys(key for row in history for key in row)
        )
        writer = csv.DictWriter(handle, fieldnames=history_fieldnames)
        writer.writeheader(); writer.writerows(history)
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--projection-weight", type=float, default=None)
    parser.add_argument(
        "--crossfit-cvar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the leave-one-link-out semantic objective.",
    )
    parser.add_argument(
        "--crossfit-weight",
        type=float,
        default=None,
        help="Weight of the leave-one-link-out semantic objective.",
    )
    parser.add_argument("--posterior-scale", type=float, default=None)
    parser.add_argument(
        "--view-frame-ridge",
        type=float,
        default=None,
        help=(
            "Override the relative Tikhonov coefficient used by the analytic "
            "view-frame inverse."
        ),
    )
    parser.add_argument("--statistical-inverse-tau", type=float, default=None)
    parser.add_argument("--statistical-inverse-samples", type=int, default=None)
    parser.add_argument("--link-dropout", type=float, default=None)
    parser.add_argument("--task-restricted-strength", type=float, default=None)
    parser.add_argument("--task-restricted-ridge", type=float, default=None)
    parser.add_argument("--task-restricted-semantic-weight", type=float, default=None)
    parser.add_argument(
        "--stable-physics-gradient",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--strict-loo", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--hybrid-loo", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--event-layout-views", type=int, default=None)
    parser.add_argument("--event-orbit-weight", type=float, default=None)
    parser.add_argument("--paired-field-weight", type=float, default=None)
    parser.add_argument("--cross-layout-physics-weight", type=float, default=None)
    parser.add_argument("--fiber-intersection-weight", type=float, default=None)
    parser.add_argument("--observable-moment-weight", type=float, default=None)
    parser.add_argument(
        "--observable-moment-second-ratio", type=float, default=None
    )
    parser.add_argument("--observable-moment-aggregation", default=None)
    parser.add_argument("--operator-particle-mode", default=None)
    parser.add_argument("--motion-fusion-mode", default=None)
    parser.add_argument("--motion-atoms", type=int, default=None)
    parser.add_argument(
        "--dynamic-frame-reliability-weight", type=float, default=None
    )
    parser.add_argument("--frame-certificate-mode", default=None)
    parser.add_argument("--frame-certificate-strength", type=float, default=None)
    parser.add_argument(
        "--frame-certificate-loss-weight", type=float, default=None
    )
    parser.add_argument(
        "--frame-certificate-apply-lower",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--null-motion-mode", default=None)
    parser.add_argument("--null-motion-loss-weight", type=float, default=None)
    parser.add_argument("--null-motion-quantile", type=float, default=None)
    parser.add_argument("--null-motion-activity-source", default=None)
    parser.add_argument("--null-motion-run-length", type=int, default=None)
    parser.add_argument("--projection-link-aggregation-mode", default=None)
    parser.add_argument("--projection-link-calibration-mode", default=None)
    parser.add_argument("--projection-support-strength", type=float, default=None)
    parser.add_argument("--projection-support-mode", default=None)
    parser.add_argument("--motion-activity-mode", default=None)
    parser.add_argument("--motion-activity-apply-mode", default=None)
    parser.add_argument("--motion-activity-quantile", type=float, default=None)
    parser.add_argument("--motion-activity-floor", type=float, default=None)
    parser.add_argument("--physical-proximal-mode", default=None)
    parser.add_argument("--physical-proximal-strength", type=float, default=None)
    parser.add_argument(
        "--physical-proximal-detach-update",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--physical-proximal-full-links-only",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--train-layout",
        action="append",
        default=None,
        help=(
            "Override one training receiver layout as comma-separated IDs. "
            "Repeat the option for multiple layouts."
        ),
    )
    parser.add_argument(
        "--test-pairs",
        default=None,
        help="Override test receiver IDs as a comma-separated list.",
    )
    parser.add_argument("--v21-update-strength", type=float, default=None)
    parser.add_argument("--v21-mass-strength", type=float, default=None)
    parser.add_argument("--v21-likelihood-strength", type=float, default=None)
    parser.add_argument("--v23-credible-alpha", type=float, default=None)
    parser.add_argument("--v23-credible-temperature", type=float, default=None)
    parser.add_argument("--v23-adequacy-power", type=float, default=None)
    parser.add_argument("--v24-credible-alpha", type=float, default=None)
    parser.add_argument("--v24-credible-temperature", type=float, default=None)
    parser.add_argument("--v24-max-physical-mass", type=float, default=None)
    parser.add_argument("--model-version", default=None)
    parser.add_argument(
        "--use-projection-posterior",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    train_layouts_override = (
        [
            [int(value) for value in layout.split(",")]
            for layout in args.train_layout
        ]
        if args.train_layout
        else None
    )
    test_pairs_override = (
        [int(value) for value in args.test_pairs.split(",")]
        if args.test_pairs
        else None
    )
    train_pom(
        args.config,
        max_steps_override=args.max_steps,
        overrides={
            "pom_projection_loss_weight": args.projection_weight,
            "pom_crossfit_cvar": args.crossfit_cvar,
            "pom_crossfit_weight": args.crossfit_weight,
            "pom_projection_posterior_scale": args.posterior_scale,
            "pom_view_frame_ridge": args.view_frame_ridge,
            "pom_statistical_inverse_tau": args.statistical_inverse_tau,
            "pom_statistical_inverse_samples": args.statistical_inverse_samples,
            "pom_link_dropout_probability": args.link_dropout,
            "pom_task_restricted_strength": args.task_restricted_strength,
            "pom_task_restricted_eval_strength": args.task_restricted_strength,
            "pom_task_restricted_ridge": args.task_restricted_ridge,
            "pom_task_restricted_semantic_weight": (
                args.task_restricted_semantic_weight
            ),
            "pom_stable_physics_gradient": args.stable_physics_gradient,
            "pom_strict_loo": args.strict_loo,
            "pom_hybrid_loo": args.hybrid_loo,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "event_layout_views_per_event": args.event_layout_views,
            "pom_event_orbit_weight": args.event_orbit_weight,
            "pom_paired_projection_field_weight": args.paired_field_weight,
            "pom_cross_layout_physics_weight": args.cross_layout_physics_weight,
            "pom_fiber_intersection_weight": args.fiber_intersection_weight,
            "pom_observable_moment_weight": args.observable_moment_weight,
            "pom_observable_moment_second_ratio": (
                args.observable_moment_second_ratio
            ),
            "pom_observable_moment_aggregation": (
                args.observable_moment_aggregation
            ),
            "pom_operator_particle_mode": args.operator_particle_mode,
            "pom_motion_fusion_mode": args.motion_fusion_mode,
            "pom_motion_atoms": args.motion_atoms,
            "pom_dynamic_frame_reliability_weight": (
                args.dynamic_frame_reliability_weight
            ),
            "pom_frame_certificate_mode": args.frame_certificate_mode,
            "pom_frame_certificate_strength": (
                args.frame_certificate_strength
            ),
            "pom_frame_certificate_loss_weight": (
                args.frame_certificate_loss_weight
            ),
            "pom_frame_certificate_apply_lower": (
                args.frame_certificate_apply_lower
            ),
            "pom_null_motion_mode": args.null_motion_mode,
            "pom_null_motion_loss_weight": args.null_motion_loss_weight,
            "pom_null_motion_quantile": args.null_motion_quantile,
            "pom_null_motion_activity_source": (
                args.null_motion_activity_source
            ),
            "pom_null_motion_run_length": args.null_motion_run_length,
            "pom_projection_link_aggregation_mode": (
                args.projection_link_aggregation_mode
            ),
            "pom_projection_link_calibration_mode": (
                args.projection_link_calibration_mode
            ),
            "pom_projection_support_strength": (
                args.projection_support_strength
            ),
            "pom_projection_support_mode": args.projection_support_mode,
            "pom_motion_activity_mode": args.motion_activity_mode,
            "pom_motion_activity_apply_mode": (
                args.motion_activity_apply_mode
            ),
            "pom_motion_activity_quantile": args.motion_activity_quantile,
            "pom_motion_activity_floor": args.motion_activity_floor,
            "pom_physical_proximal_mode": args.physical_proximal_mode,
            "pom_physical_proximal_strength": args.physical_proximal_strength,
            "pom_physical_proximal_detach_update": (
                args.physical_proximal_detach_update
            ),
            "pom_physical_proximal_full_links_only": (
                args.physical_proximal_full_links_only
            ),
            "train_antenna_layouts": train_layouts_override,
            "test_antenna_pairs": test_pairs_override,
            "v21_update_strength": args.v21_update_strength,
            "v21_mass_strength": args.v21_mass_strength,
            "v21_likelihood_strength": args.v21_likelihood_strength,
            "v23_credible_alpha": args.v23_credible_alpha,
            "v23_credible_temperature": args.v23_credible_temperature,
            "v23_adequacy_power": args.v23_adequacy_power,
            "v24_credible_alpha": args.v24_credible_alpha,
            "v24_credible_temperature": args.v24_credible_temperature,
            "v24_max_physical_mass": args.v24_max_physical_mass,
            "pom_model_version": args.model_version,
            "pom_use_projection_posterior": args.use_projection_posterior,
            "output_dir": args.output_dir,
        },
    )
