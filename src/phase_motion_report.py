"""Fixed, label-free signed phase-motion reports for physical audits.

The report is deliberately kept outside the learned WiFi encoder.  It reads
the amplitude/phase AP representation, cancels a constant phase offset with
adjacent-time increments, and returns a signed circular mean together with
two diagnostics of measurement quality.  In particular, the raw signed
report is exposed *before* temporal LayerNorm so that physical scale is not
destroyed by the classifier's feature normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PhaseMotionReport:
    """Per-link phase-motion observation and label-free quality diagnostics."""

    signed: torch.Tensor
    coherence: torch.Tensor
    effective_fraction: torch.Tensor


def _unit_interval(values: torch.Tensor) -> torch.Tensor:
    minimum = values.amin(dim=(-2, -1), keepdim=True)
    maximum = values.amax(dim=(-2, -1), keepdim=True)
    return (values - minimum) / (maximum - minimum).clamp_min(1e-6)


def _resize_time(values: torch.Tensor, output_width: int) -> torch.Tensor:
    batch, links, width = values.shape
    return F.interpolate(
        values.reshape(batch * links, 1, width),
        size=output_width,
        mode="linear",
        align_corners=False,
    ).reshape(batch, links, output_width)


def fixed_ap_phase_motion_report(
    x_ap: torch.Tensor,
    link_count: int,
    *,
    ap_channels: int,
    output_width: int = 28,
    layer_norm: bool = False,
) -> PhaseMotionReport:
    """Extract a signed CSI-ratio phase-increment report per synchronized link.

    ``signed`` is the amplitude-weighted circular sine mean multiplied by its
    resultant coherence, matching the established Phase-F12 observation but
    optionally omitting its final temporal LayerNorm.  ``coherence`` and the
    Kish effective-subcarrier fraction are returned separately; neither uses
    labels, receiver coordinates, DFS features, or learned parameters.
    """

    if x_ap.ndim != 4:
        raise ValueError("x_ap must have shape (B,N*C,H,W).")
    batch, packed_channels, height, width = x_ap.shape
    if packed_channels != link_count * ap_channels:
        raise ValueError(
            "x_ap channel count is incompatible with the active links: "
            f"got {packed_channels}, expected {link_count * ap_channels}."
        )
    if width < 2:
        raise ValueError("phase report requires at least two time samples.")

    maps = x_ap.view(batch, link_count, ap_channels, height, width).float()
    if ap_channels == 1:
        if height < 4 or height % 2 != 0:
            raise ValueError(
                "single-channel AP input must stack equal amplitude/phase rows."
            )
        half = height // 2
        amplitude = maps[:, :, 0, :half]
        phase = maps[:, :, 0, half:]
    elif ap_channels >= 2:
        amplitude = maps[:, :, 0]
        phase = maps[:, :, 1]
    else:
        raise ValueError("ap_channels must be positive.")

    amplitude = _unit_interval(amplitude).clamp_min(1e-3)
    phase = _unit_interval(phase)
    angle = 2.0 * math.pi * phase
    delta = angle[..., 1:] - angle[..., :-1]
    sine = torch.sin(delta)
    cosine = torch.cos(delta)
    weights = torch.sqrt(
        (amplitude[..., 1:] * amplitude[..., :-1]).clamp_min(0.0)
    )
    weight_sum = weights.sum(dim=-2).clamp_min(1e-6)
    sine_mean = (weights * sine).sum(dim=-2) / weight_sum
    cosine_mean = (weights * cosine).sum(dim=-2) / weight_sum
    coherence = torch.sqrt(
        sine_mean.square() + cosine_mean.square() + 1e-8
    ).clamp(0.0, 1.0)
    signed = sine_mean * coherence.detach()

    # Kish effective sample size: one when subcarriers contribute uniformly,
    # small when the report is dominated by only a few amplitude rows.
    subcarriers = max(int(weights.shape[-2]), 1)
    effective_fraction = (
        weight_sum.square()
        / weights.square().sum(dim=-2).clamp_min(1e-8)
        / float(subcarriers)
    ).clamp(0.0, 1.0)

    signed = _resize_time(signed, output_width)
    coherence = _resize_time(coherence, output_width).clamp(0.0, 1.0)
    effective_fraction = _resize_time(
        effective_fraction, output_width
    ).clamp(0.0, 1.0)
    if layer_norm:
        signed = F.layer_norm(signed, (output_width,))
    return PhaseMotionReport(
        signed=signed,
        coherence=coherence,
        effective_fraction=effective_fraction,
    )
