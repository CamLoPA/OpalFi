"""MotionQ: geometry-conditioned motion-measure learning for WiFi sensing."""

from .model import (
    HardHarmonicStage2,
    anchor_degrees,
    canonical_layout_frame,
    install_model,
    install_single_link_loo,
    verify_frame_equivariance,
)

__all__ = [
    "HardHarmonicStage2",
    "anchor_degrees",
    "canonical_layout_frame",
    "install_model",
    "install_single_link_loo",
    "verify_frame_equivariance",
]
