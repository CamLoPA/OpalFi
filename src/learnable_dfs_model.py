"""Amp+phase -> differentiable DFS layer -> ResNet-18."""

import logging

import torch
import torch.nn as nn

from .differentiable_dfs import DifferentiableDfsLayer
from .model import _RESNET18_FEATURE_DIM, _build_resnet18_backbone

logger = logging.getLogger(__name__)


class LearnableDfsModel(nn.Module):
    """Precomputed amp/phase (2, 30, T) -> learnable DFS -> shared ResNet-18 -> classifier."""

    def __init__(
        self,
        num_classes: int,
        num_antenna_pairs: int = 1,
        pretrained: bool = True,
        dfs_layer_kwargs=None,
    ):
        super().__init__()
        dfs_layer_kwargs = dfs_layer_kwargs or {}
        self.num_antenna_pairs = num_antenna_pairs
        self.dfs_layer = DifferentiableDfsLayer(**dfs_layer_kwargs)
        self.backbone = _build_resnet18_backbone(1, pretrained)
        fused_dim = _RESNET18_FEATURE_DIM * num_antenna_pairs
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        logger.info(
            f'LearnableDfsModel: transceiver_pairs={num_antenna_pairs}, '
            f'dfs_out={dfs_layer_kwargs.get("output_size", (224, 224))}, '
            f'fused_dim={fused_dim}, num_classes={num_classes}.'
        )

    def _split_amp_phase(self, x: torch.Tensor):
        """(B, 2, 30, T) or (B, N, 2, 30, T) -> amp, phase, pair count."""
        if x.ndim == 4:
            return x[:, 0], x[:, 1], 1
        if x.ndim == 5:
            b, n, _, s, t = x.shape
            x = x.view(b * n, 2, s, t)
            return x[:, 0], x[:, 1], n
        raise ValueError(f'Expected (B,2,30,T) or (B,N,2,30,T), got {tuple(x.shape)}')

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        amp, phase, n = self._split_amp_phase(x)
        b = x.shape[0]

        if lengths is not None and lengths.ndim > 1:
            lengths = lengths.reshape(-1)
        elif lengths is not None and n > 1:
            lengths = lengths.repeat_interleave(n)

        dfs_maps = self.dfs_layer(amp, phase, lengths=lengths)
        features = self.backbone(dfs_maps)
        if n > 1:
            features = features.view(b, n, -1).reshape(b, -1)
        return self.classifier(features)
