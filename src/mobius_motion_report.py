"""Label-free motion reports from the raw complex CSI-ratio trajectory.

For one dominant dynamic path, a CSI ratio is a Möbius transform of a unit
complex path variable.  Raw polar phase about the origin is therefore not the
natural coordinate when the image circle is translated.  This module fits the
image circle per subcarrier and measures angular progress about that center.
It also returns diagnostics instead of silently treating every window as a
valid single-path Möbius observation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MobiusMotionReport:
    origin_increment: torch.Tensor
    centered_increment: torch.Tensor
    increment_coherence: torch.Tensor
    effective_fraction: torch.Tensor
    circle_fit_quality: torch.Tensor
    cross_ratio_reality: torch.Tensor


def _resample_valid_traces(
    values: torch.Tensor,
    valid_steps: torch.Tensor,
    output_width: int,
) -> torch.Tensor:
    """Individually resample valid prefixes of ``(B,N,T)`` traces."""

    batch, links, _ = values.shape
    result = values.new_zeros(batch, links, output_width)
    for sample in range(batch):
        for link in range(links):
            width = max(int(valid_steps[sample, link]), 1)
            trace = values[sample, link, :width].reshape(1, 1, width)
            result[sample, link] = F.interpolate(
                trace,
                size=output_width,
                mode="linear",
                align_corners=False,
            ).reshape(output_width)
    return result


def _fit_circles(
    z: torch.Tensor,
    lengths: torch.Tensor,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraic per-(sample,link,subcarrier) circle fit.

    Returns complex centers, radii, and a bounded radial-fit quality.  The
    solve is only 3x3 and is diagnostic rather than a learned layer.
    """

    batch, links, subcarriers, width = z.shape
    time = torch.arange(width, device=z.device).view(1, 1, 1, width)
    mask = time < lengths[:, :, None, None]
    x, y = z.real.float(), z.imag.float()
    ones = torch.ones_like(x)
    design = torch.stack((x, y, ones), dim=-1)
    target = -(x.square() + y.square())
    weight = mask.to(design.dtype)
    normal = torch.einsum(
        "bnstc,bnstd->bnscd", design * weight[..., None], design
    )
    rhs = torch.einsum("bnstc,bnst->bnsc", design * weight[..., None], target)
    trace = normal.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
    eye = torch.eye(3, device=z.device, dtype=normal.dtype)
    normal = normal + float(ridge) * trace[..., None, None] * eye
    coefficient = torch.linalg.solve(normal.double(), rhs.double().unsqueeze(-1))
    coefficient = coefficient.squeeze(-1).to(normal)
    center = torch.complex(-0.5 * coefficient[..., 0], -0.5 * coefficient[..., 1])
    radius_squared = (
        center.real.square() + center.imag.square() - coefficient[..., 2]
    ).clamp_min(1e-8)
    radius = torch.sqrt(radius_squared)
    radial_error = (torch.abs(z - center[..., None]) - radius[..., None])
    count = weight.sum(dim=-1).clamp_min(1.0)
    normalized_rms = torch.sqrt(
        (radial_error.square() * weight).sum(dim=-1) / count
    ) / radius.clamp_min(1e-4)
    quality = 1.0 / (1.0 + normalized_rms.square())
    return center, radius, quality.clamp(0.0, 1.0)


def _aggregate_increment(
    increment: torch.Tensor,
    amplitude: torch.Tensor,
    subcarrier_quality: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = torch.sqrt(
        (amplitude[..., 1:] * amplitude[..., :-1]).clamp_min(0.0)
    ) * subcarrier_quality[..., None]
    time = torch.arange(increment.shape[-1], device=increment.device)
    valid_steps = (lengths - 1).clamp_min(1)
    temporal_mask = time.view(1, 1, 1, -1) < valid_steps[:, :, None, None]
    weight = weight * temporal_mask.to(weight.dtype)
    weight_sum = weight.sum(dim=-2).clamp_min(1e-8)
    sine_mean = (weight * torch.sin(increment)).sum(dim=-2) / weight_sum
    cosine_mean = (weight * torch.cos(increment)).sum(dim=-2) / weight_sum
    coherence = torch.sqrt(
        sine_mean.square() + cosine_mean.square() + 1e-8
    ).clamp(0.0, 1.0)
    signed = torch.atan2(sine_mean, cosine_mean) * coherence.detach()
    effective = (
        weight_sum.square()
        / weight.square().sum(dim=-2).clamp_min(1e-8)
        / float(max(increment.shape[-2], 1))
    ).clamp(0.0, 1.0)
    return signed, coherence, effective


def _cross_ratio_reality(z: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Return how nearly local quadruples have a real cross ratio.

    Four points on one generalized circle have a real cross ratio.  The score
    is a model-validity diagnostic, not a velocity label.
    """

    if z.shape[-1] < 4:
        return z.real.new_zeros(z.shape[:2])
    a, b, c, d = z[..., :-3], z[..., 1:-2], z[..., 2:-1], z[..., 3:]
    denominator = (a - d) * (b - c)
    cross_ratio = (a - c) * (b - d) / (
        denominator + (denominator.abs() < 1e-8).to(denominator) * 1e-8
    )
    reality = cross_ratio.real.abs() / (
        cross_ratio.abs() + 1e-8
    )
    time = torch.arange(reality.shape[-1], device=z.device)
    mask = time.view(1, 1, 1, -1) < (lengths - 3).clamp_min(1)[:, :, None, None]
    # Degenerate almost-static quadruples do not certify the model.
    spacing = (
        (a - b).abs() + (b - c).abs() + (c - d).abs()
    ) / 3.0
    nondegenerate = spacing > 1e-4
    weight = (mask & nondegenerate).to(reality.dtype)
    per_subcarrier = (reality * weight).sum(dim=-1) / weight.sum(
        dim=-1
    ).clamp_min(1.0)
    return per_subcarrier.mean(dim=-1).clamp(0.0, 1.0)


def raw_csi_ratio_mobius_report(
    amp_phase: torch.Tensor,
    lengths: torch.Tensor,
    *,
    output_width: int = 28,
    circle_ridge: float = 1e-5,
) -> MobiusMotionReport:
    """Build origin and circle-centered reports from raw amp/phase matrices.

    ``amp_phase`` must have shape ``(B,N,2,S,T)`` and phase is expected in the
    stored ``[0,1]`` circular chart.  ``lengths`` has shape ``(B,N)``.
    """

    if amp_phase.ndim != 5 or amp_phase.shape[2] != 2:
        raise ValueError("amp_phase must have shape (B,N,2,S,T).")
    if lengths.shape != amp_phase.shape[:2]:
        raise ValueError("lengths must have shape (B,N).")
    amplitude = amp_phase[:, :, 0].float().clamp_min(0.0)
    phase = amp_phase[:, :, 1].float()
    angle = phase * (2.0 * math.pi) - math.pi
    z = torch.polar(amplitude, angle)

    origin_delta = torch.angle(z[..., 1:] * z[..., :-1].conj())
    origin, _, _ = _aggregate_increment(
        origin_delta,
        amplitude,
        torch.ones_like(amplitude[..., 0]),
        lengths,
    )

    center, _, circle_quality = _fit_circles(z, lengths, circle_ridge)
    centered = z - center[..., None]
    centered_unit = centered / centered.abs().clamp_min(1e-8)
    centered_delta = torch.angle(
        centered_unit[..., 1:] * centered_unit[..., :-1].conj()
    )
    centered_report, coherence, effective = _aggregate_increment(
        centered_delta, amplitude, circle_quality, lengths
    )
    valid_steps = (lengths - 1).clamp_min(1)
    return MobiusMotionReport(
        origin_increment=_resample_valid_traces(origin, valid_steps, output_width),
        centered_increment=_resample_valid_traces(
            centered_report, valid_steps, output_width
        ),
        increment_coherence=_resample_valid_traces(
            coherence, valid_steps, output_width
        ).clamp(0.0, 1.0),
        effective_fraction=_resample_valid_traces(
            effective, valid_steps, output_width
        ).clamp(0.0, 1.0),
        circle_fit_quality=circle_quality.mean(dim=-1),
        cross_ratio_reality=_cross_ratio_reality(z, lengths),
    )
