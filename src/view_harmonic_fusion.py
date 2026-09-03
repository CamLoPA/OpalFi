"""Low-order geometry moments for synchronized WiFi projection views.

Each link observes the same latent motion through a signed projection vector
``q``.  A plain set mean keeps only the zeroth angular moment and can alias a
pair of complementary views with one fictitious average view.  The descriptor
below additionally keeps:

* the first circular harmonic, which is sensitive to signed Doppler reversal;
* the second circular harmonic, which describes the unoriented projection
  axes and therefore their complementarity;
* the normalized frame operator, whose rank/conditioning quantifies joint
  two-dimensional observability.

The construction is permutation invariant over links and linear in their
number.  It does not assume that a semantic feature channel is itself an exact
velocity measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ViewHarmonicOutput:
    """Geometry-aware set descriptor and interpretable frame diagnostics."""

    descriptor: torch.Tensor
    frame: torch.Tensor
    observability_ratio: torch.Tensor


@dataclass(frozen=True)
class ProjectionInverseOutput:
    """Regularized canonical lift and its receiver-frame information."""

    lifted: torch.Tensor
    information: torch.Tensor
    observability_ratio: torch.Tensor


@dataclass(frozen=True)
class CanonicalHarmonicInvariantOutput:
    """Gauge-invariant amplitudes of a centered multi-view feature field."""

    first_amplitude: torch.Tensor
    second_amplitude: torch.Tensor
    first_rank: torch.Tensor
    second_rank: torch.Tensor


def view_harmonic_residual_moments(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Return fixed first/second angular moments without a frame score.

    ``features`` is a geometry-blind per-link field.  Geometry enters exactly
    once through the real SO(2) basis

    ``[cos(theta), sin(theta), cos(2 theta), sin(2 theta)]``.

    The function deliberately does *not* construct a Gram matrix, solve an
    inverse problem, estimate link reliability, or expose layout diagnostics
    to the classifier.  It is therefore a representation-by-construction,
    not a learned geometry gate.  The zeroth moment is omitted because the
    caller retains the established K3 link mean as an exact residual path.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )

    unit = F.normalize(q_vectors, dim=-1, eps=1e-6)
    ux = unit[..., 0]
    uy = unit[..., 1]
    basis = torch.stack(
        (
            ux,
            uy,
            ux.square() - uy.square(),
            2.0 * ux * uy,
        ),
        dim=-1,
    )
    active = mask.to(features.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count
    moments = torch.einsum(
        "...n,...nm,...nd->...md", weights, basis, features
    )
    return moments.flatten(start_dim=-2)


def centered_view_harmonic_interactions(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Return centered spin-1/spin-2 view--evidence interactions.

    The statistic is the empirical cross-covariance between a geometry-blind
    learned link field and fixed circular harmonics of the unit view vector.
    Both sides are centered explicitly.  Consequently the interaction is
    exactly zero for a single active link, identical link evidence, or
    identical active views.  A parameter-free soft RMS compression preserves
    this zero and the small-signal magnitude while bounding large outliers.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )

    # These small reductions are the numerically sensitive part of the
    # construction.  Keep them in float32 under AMP; gradients still flow to
    # the shared link encoder through the cast.
    with torch.autocast(device_type=features.device.type, enabled=False):
        field = features.float()
        unit = F.normalize(q_vectors.float(), dim=-1, eps=1e-6)
        first_basis = unit
        second_basis = torch.stack(
            (
                unit[..., 0].square() - unit[..., 1].square(),
                2.0 * unit[..., 0] * unit[..., 1],
            ),
            dim=-1,
        )
        active = mask.float()
        count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = active / count

        mean_field = torch.einsum("...n,...nd->...d", weights, field)
        mean_first = torch.einsum(
            "...n,...nr->...r", weights, first_basis
        )
        mean_second = torch.einsum(
            "...n,...nr->...r", weights, second_basis
        )
        centered_field = field - mean_field.unsqueeze(-2)
        centered_first = first_basis - mean_first.unsqueeze(-2)
        centered_second = second_basis - mean_second.unsqueeze(-2)

        first = torch.einsum(
            "...n,...nd,...nr->...dr",
            weights,
            centered_field,
            centered_first,
        )
        second = torch.einsum(
            "...n,...nd,...nr->...dr",
            weights,
            centered_field,
            centered_second,
        )

        # Avoid a residual from round-off when fewer than two views exist.
        has_pair = (count >= 2.0).to(field.dtype).unsqueeze(-1)
        first = first * has_pair
        second = second * has_pair

        def soft_rms(value: torch.Tensor) -> torch.Tensor:
            mean_square = value.square().mean(
                dim=(-2, -1), keepdim=True
            )
            return value / torch.sqrt(1.0 + mean_square)

        descriptor = torch.cat(
            (
                soft_rms(first).flatten(start_dim=-2),
                soft_rms(second).flatten(start_dim=-2),
            ),
            dim=-1,
        )
    return descriptor.to(features.dtype)


def canonical_harmonic_invariants(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    ridge: float = 0.10,
) -> CanonicalHarmonicInvariantOutput:
    """Fit normalized first/second view harmonics and quotient global angle.

    ``features`` is a centered scalar feature field sampled by synchronized
    projection views.  The two real designs are

    ``B1=[cos(theta), sin(theta)]`` and
    ``B2=[cos(2 theta), sin(2 theta)]``.

    Canonical ridge inverses remove sampling-density and redundant-view
    effects before taking the Euclidean amplitude of each coefficient pair.
    A common rotation only rotates the fitted coefficient pairs, so their
    amplitudes are gauge invariant.  The effective ranks state which harmonic
    components were actually supported by the finite view set.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must end in dimension 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")

    unit = F.normalize(q_vectors, dim=-1, eps=1e-6)
    first_basis = unit
    second_basis = torch.stack(
        (
            unit[..., 0].square() - unit[..., 1].square(),
            2.0 * unit[..., 0] * unit[..., 1],
        ),
        dim=-1,
    )
    active = mask.to(features.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count
    eye = torch.eye(2, device=features.device, dtype=features.dtype)

    def solve(
        basis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gram = torch.einsum(
            "...n,...ni,...nj->...ij", weights, basis, basis
        )
        rhs = torch.einsum(
            "...n,...ni,...nd->...id", weights, basis, features
        )
        regularized = gram + float(ridge) * eye
        coefficients = torch.linalg.solve(
            regularized.float(), rhs.float()
        ).to(features.dtype)
        projector = torch.linalg.solve(
            regularized.float(), gram.float()
        ).to(features.dtype)
        effective_rank = (
            projector.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 2.0
        ).clamp(0.0, 1.0)
        amplitude = coefficients.square().sum(dim=-2).add(1e-8).sqrt()
        # Unsupported directions must shrink rather than become a learned
        # completion.  Rank is a physical confidence, not a classifier input.
        return amplitude * effective_rank.unsqueeze(-1), effective_rank

    first_amplitude, first_rank = solve(first_basis)
    second_amplitude, second_rank = solve(second_basis)
    return CanonicalHarmonicInvariantOutput(
        first_amplitude=first_amplitude,
        second_amplitude=second_amplitude,
        first_rank=first_rank,
        second_rank=second_rank,
    )


def relative_view_harmonic_messages(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Transport scalar view fields with a low-order SO(2) group kernel.

    Each link feature is treated as a scalar field sample indexed by its
    *signed* effective projection angle.  For target view ``i`` and source
    view ``j`` the returned channels are weighted by

    ``[cos(d), sin(d), cos(2d), sin(2d)]``, ``d = theta_j - theta_i``.

    The first harmonic preserves Doppler sign; the second represents axial
    projection complementarity.  Only relative angles appear, so a common
    rotation of every candidate view is a gauge transformation.  Self edges
    are removed: with one active link the result is exactly zero rather than
    inventing an unobserved cross-view component.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )

    unit = F.normalize(q_vectors, dim=-1, eps=1e-6)
    cosine = torch.einsum("...ic,...jc->...ij", unit, unit)
    sine = (
        unit[..., :, None, 0] * unit[..., None, :, 1]
        - unit[..., :, None, 1] * unit[..., None, :, 0]
    )
    cos2 = 2.0 * cosine.square() - 1.0
    sin2 = 2.0 * sine * cosine
    harmonics = torch.stack((cosine, sine, cos2, sin2), dim=-1)

    active = mask.to(features.dtype)
    pair_mask = active.unsqueeze(-1) * active.unsqueeze(-2)
    n = features.shape[-2]
    eye = torch.eye(n, device=features.device, dtype=features.dtype)
    pair_mask = pair_mask * (1.0 - eye)
    source_count = pair_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pair_weights = pair_mask / source_count
    messages = torch.einsum(
        "...ij,...ijm,...jd->...imd",
        pair_weights,
        harmonics,
        features,
    )
    return messages.flatten(start_dim=-2)


def projection_indexed_cross_covariance(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Second-order product statistic indexed by relative projection views.

    ``features`` must already contain only the view-dependent residual of each
    synchronized link.  For ordered links ``i != j`` this computes

    ``chi(q_i,q_j) outer(features_i, features_j)``

    and averages over active edges, where ``chi`` contains the constant,
    signed first, and axial second SO(2) harmonics.  Unlike a link mean or a
    first-order message, the result retains cross-view co-occurrence.  It is
    permutation invariant, invariant to a common rotation of all projection
    directions, and exactly zero for one link or identical link evidence.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )

    unit = F.normalize(q_vectors, dim=-1, eps=1e-6)
    cosine = torch.einsum("...ic,...jc->...ij", unit, unit)
    sine = (
        unit[..., :, None, 0] * unit[..., None, :, 1]
        - unit[..., :, None, 1] * unit[..., None, :, 0]
    )
    harmonics = torch.stack(
        (
            torch.ones_like(cosine),
            cosine,
            sine,
            2.0 * cosine.square() - 1.0,
            2.0 * sine * cosine,
        ),
        dim=-1,
    )

    active = mask.to(features.dtype)
    pair_mask = active.unsqueeze(-1) * active.unsqueeze(-2)
    n = features.shape[-2]
    eye = torch.eye(n, device=features.device, dtype=features.dtype)
    pair_mask = pair_mask * (1.0 - eye)
    pair_count = pair_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    pair_weights = pair_mask / pair_count

    # Summing ordered pairs is intentional.  Even view harmonics retain the
    # symmetric cross-covariance, while the signed sine channels retain its
    # antisymmetric part.
    covariance = torch.einsum(
        "...ij,...ijm,...ia,...jb->...mab",
        pair_weights,
        harmonics,
        features,
        features,
    )
    return covariance.flatten(start_dim=-3)


def transport_local_view_vectors(
    local_vectors: torch.Tensor,
    view_vectors: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Parallel-transport local 2-D channels into one world-frame gauge.

    ``local_vectors[..., n, k, :]`` stores radial/tangential coefficients in
    link ``n``'s Tx-to-Rx frame.  The known receiver bearing supplies the SO(2)
    change of basis.  Aggregation happens only after this transport, so two
    orthogonal views cannot collapse into one fictitious mean coordinate.
    """
    if local_vectors.shape[:-2] != view_vectors.shape[:-1]:
        raise ValueError(
            "local_vectors and view_vectors must share dimensions through the "
            f"link axis, got {local_vectors.shape} and {view_vectors.shape}."
        )
    if local_vectors.shape[-1] != 2 or view_vectors.shape[-1] != 2:
        raise ValueError("local and view vectors must end in dimension 2.")
    if mask.shape != view_vectors.shape[:-1]:
        raise ValueError(
            f"mask must have shape {view_vectors.shape[:-1]}, got {mask.shape}."
        )

    unit = F.normalize(view_vectors, dim=-1, eps=1e-6)
    radial = unit.unsqueeze(-2)
    tangential = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1).unsqueeze(-2)
    world = (
        local_vectors[..., 0:1] * radial
        + local_vectors[..., 1:2] * tangential
    )
    active = mask.to(local_vectors.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count
    return torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * world, dim=-3)


def regularized_projection_inverse(
    measurements: torch.Tensor,
    view_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    ridge: float = 0.10,
) -> ProjectionInverseOutput:
    """Lift synchronized scalar-view channels into a canonical 2-D frame.

    For ``y_n = q_n^T v + noise``, the Gaussian sufficient statistics are
    ``J = sum_n w_n q_n q_n^T`` and ``h = sum_n w_n q_n y_n``.  The returned
    lift is the Tikhonov estimate ``(J + ridge I)^-1 h`` for every learned
    measurement channel.  Unsupported directions shrink toward zero.
    """
    if measurements.shape[:-1] != view_vectors.shape[:-1]:
        raise ValueError(
            "measurements and view_vectors must share all dimensions except "
            f"the last, got {measurements.shape} and {view_vectors.shape}."
        )
    if view_vectors.shape[-1] != 2:
        raise ValueError("view_vectors must have a final dimension of size 2.")
    if mask.shape != measurements.shape[:-1]:
        raise ValueError(
            f"mask must have shape {measurements.shape[:-1]}, got {mask.shape}."
        )
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")

    active = mask.to(measurements.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count
    unit = F.normalize(view_vectors, dim=-1, eps=1e-6)
    information = torch.einsum(
        "...n,...ni,...nj->...ij", weights, unit, unit
    )
    natural = torch.einsum(
        "...n,...ni,...nd->...id", weights, unit, measurements
    )
    eye = torch.eye(2, device=information.device, dtype=information.dtype)
    lifted = torch.linalg.solve(
        (information + float(ridge) * eye).float(),
        natural.float(),
    ).to(measurements.dtype)
    eigenvalues = torch.linalg.eigvalsh(information.float()).to(
        information.dtype
    )
    observability_ratio = (
        eigenvalues[..., :1] / eigenvalues[..., -1:].clamp_min(1e-6)
    )
    return ProjectionInverseOutput(
        lifted=lifted,
        information=information,
        observability_ratio=observability_ratio,
    )


def canonical_dual_frame_coefficients(
    features: torch.Tensor,
    view_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    ridge: float = 0.10,
) -> torch.Tensor:
    """Recover canonical low-order angular coefficients from link samples.

    The real circular basis is
    ``[1, cos(theta), sin(theta), cos(2 theta), sin(2 theta)]``.  Applying its
    regularized canonical dual removes the receiver-layout Gram matrix:

    ``C = (B^T W B + ridge I)^-1 B^T W Z``.

    Thus the result represents one shared band-limited view field rather than
    the raw moments (or a mean coordinate) of a particular layout.  Directions
    not supported by the available links shrink toward zero.
    """
    if features.shape[:-1] != view_vectors.shape[:-1]:
        raise ValueError(
            "features and view_vectors must share all dimensions except the "
            f"last, got {features.shape} and {view_vectors.shape}."
        )
    if view_vectors.shape[-1] != 2:
        raise ValueError("view_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")

    unit = F.normalize(view_vectors, dim=-1, eps=1e-6)
    ux = unit[..., 0]
    uy = unit[..., 1]
    basis = torch.stack(
        (
            torch.ones_like(ux),
            ux,
            uy,
            ux.square() - uy.square(),
            2.0 * ux * uy,
        ),
        dim=-1,
    )
    active = mask.to(features.dtype)
    weighted_basis = basis * active.unsqueeze(-1)
    gram = torch.einsum("...nk,...nl->...kl", weighted_basis, basis)
    rhs = torch.einsum("...nk,...nd->...kd", weighted_basis, features)
    eye = torch.eye(5, device=gram.device, dtype=gram.dtype)
    return torch.linalg.solve(
        (gram + float(ridge) * eye).float(),
        rhs.float(),
    ).to(features.dtype)


def projection_frame_features(
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_projection_norm: float = 1.0,
) -> torch.Tensor:
    """Return a compact signed summary of one candidate projection frame.

    Unlike :func:`view_harmonic_moments`, this function never multiplies a
    hidden operator proposal into high-dimensional semantic channels.  It is
    therefore suitable for conditioning an already fused representation on
    operator uncertainty without allowing that uncertainty to redefine every
    feature channel.
    """
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != q_vectors.shape[:-1]:
        raise ValueError(
            f"mask must have shape {q_vectors.shape[:-1]}, got {mask.shape}."
        )
    if max_projection_norm <= 0.0:
        raise ValueError("max_projection_norm must be positive.")

    active = mask.to(q_vectors.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count
    bounded_q = q_vectors / float(max_projection_norm)
    unit_q = F.normalize(q_vectors, dim=-1, eps=1e-6)
    signed_mean = torch.sum(weights.unsqueeze(-1) * bounded_q, dim=-2)
    frame = torch.einsum(
        "...n,...ni,...nj->...ij", weights, unit_q, unit_q
    )
    eigenvalues = torch.linalg.eigvalsh(frame.float()).to(frame.dtype)
    ratio = eigenvalues[..., :1] / eigenvalues[..., -1:].clamp_min(1e-6)
    return torch.cat(
        (
            signed_mean,
            frame[..., 0, 0:1],
            frame[..., 0, 1:2],
            frame[..., 1, 1:2],
            ratio,
        ),
        dim=-1,
    )


def view_harmonic_moments(
    features: torch.Tensor,
    q_vectors: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_projection_norm: float = 2.0,
) -> ViewHarmonicOutput:
    """Compute signed/axial feature moments for a set of projection views.

    Args:
        features: ``[..., N, D]`` per-link semantic observations.
        q_vectors: ``[..., N, 2]`` signed bistatic projection vectors.
        mask: ``[..., N]`` active-link mask.
        max_projection_norm: physical upper bound used only to keep the signed
            first moment numerically comparable with the other moments.

    Returns:
        A descriptor of size ``5 * D + 4``.  Its four scalar frame features are
        ``G_xx, G_xy, G_yy`` and ``lambda_min / lambda_max``.
    """
    if features.shape[:-1] != q_vectors.shape[:-1]:
        raise ValueError(
            "features and q_vectors must share all dimensions except the "
            f"last, got {features.shape} and {q_vectors.shape}."
        )
    if q_vectors.shape[-1] != 2:
        raise ValueError("q_vectors must have a final dimension of size 2.")
    if mask.shape != features.shape[:-1]:
        raise ValueError(
            f"mask must have shape {features.shape[:-1]}, got {mask.shape}."
        )
    if max_projection_norm <= 0.0:
        raise ValueError("max_projection_norm must be positive.")

    active = mask.to(features.dtype)
    count = active.sum(dim=-1, keepdim=True).clamp_min(1.0)
    weights = active / count

    unit_q = F.normalize(q_vectors, dim=-1, eps=1e-6)
    bounded_q = q_vectors / float(max_projection_norm)

    qx = bounded_q[..., 0]
    qy = bounded_q[..., 1]
    ux = unit_q[..., 0]
    uy = unit_q[..., 1]
    cos_2theta = ux.square() - uy.square()
    sin_2theta = 2.0 * ux * uy

    def feature_moment(coefficient: torch.Tensor) -> torch.Tensor:
        return torch.sum(
            weights.unsqueeze(-1) * coefficient.unsqueeze(-1) * features,
            dim=-2,
        )

    zeroth = feature_moment(torch.ones_like(qx))
    signed_x = feature_moment(qx)
    signed_y = feature_moment(qy)
    axial_cos = feature_moment(cos_2theta)
    axial_sin = feature_moment(sin_2theta)

    frame = torch.einsum(
        "...n,...ni,...nj->...ij", weights, unit_q, unit_q
    )
    eigenvalues = torch.linalg.eigvalsh(frame.float()).to(frame.dtype)
    observability_ratio = (
        eigenvalues[..., :1] / eigenvalues[..., -1:].clamp_min(1e-6)
    )
    frame_features = torch.cat(
        (
            frame[..., 0, 0:1],
            frame[..., 0, 1:2],
            frame[..., 1, 1:2],
            observability_ratio,
        ),
        dim=-1,
    )
    descriptor = torch.cat(
        (
            zeroth,
            signed_x,
            signed_y,
            axial_cos,
            axial_sin,
            frame_features,
        ),
        dim=-1,
    )
    return ViewHarmonicOutput(
        descriptor=descriptor,
        frame=frame,
        observability_ratio=observability_ratio,
    )
