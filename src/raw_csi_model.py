"""Online raw CSI -> CSI combine -> precomputed-style AP pseudo-RGB -> ResNet-18."""

import logging

import torch
import torch.nn as nn

from .model import _RESNET18_FEATURE_DIM, _build_resnet18_backbone, _CHANNELS_PER_BRANCH
from .csi_ratio_frontend import CsiRatioApFrontend

logger = logging.getLogger(__name__)


class RawCsiModel(nn.Module):
    """Raw complex CSI -> frontend (per file/pair) -> shared ResNet-18 -> classifier."""

    def __init__(
        self,
        num_classes: int,
        num_antenna_pairs: int = 1,
        pretrained: bool = True,
        frontend_kwargs=None,
    ):
        super().__init__()
        frontend_kwargs = frontend_kwargs or {}
        self.num_antenna_pairs = num_antenna_pairs
        self.frontend = CsiRatioApFrontend(**frontend_kwargs)
        self.backbone = _build_resnet18_backbone(_CHANNELS_PER_BRANCH, pretrained)
        fused_dim = _RESNET18_FEATURE_DIM * num_antenna_pairs
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        logger.info(
            f'RawCsiModel: transceiver_pairs={num_antenna_pairs}, '
            f'csi_antennas={frontend_kwargs.get("antenna_selection_indices")}, '
            f'combine={frontend_kwargs.get("combine_mode", "ratio")}, '
            f'ap_format={frontend_kwargs.get("ap_format", "legacy")}, '
            f'fused_dim={fused_dim}, num_classes={num_classes}.'
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        if x.ndim not in (4, 5):
            raise ValueError(f'Expected complex (B, 3, 30, T) or (B, N, 3, 30, T), got {tuple(x.shape)}')
        if not x.is_complex():
            raise TypeError(f'Expected complex dtype, got {x.dtype}')

        maps = self.frontend(x, lengths)
        b, _, h, w = maps.shape
        n = self.num_antenna_pairs
        if maps.shape[1] != n * _CHANNELS_PER_BRANCH:
            raise ValueError(
                f'Expected {n * _CHANNELS_PER_BRANCH} frontend channels, got {maps.shape[1]}.'
            )

        features = self.backbone(
            maps.view(b * n, _CHANNELS_PER_BRANCH, h, w)
        )
        features = features.view(b, n, -1).reshape(b, -1)
        return self.classifier(features)
