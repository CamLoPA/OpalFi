"""Raw CSI -> CSI combine -> amp/phase -> learnable differentiable DFS."""

import math

import torch
import torch.nn as nn

from .csi_ratio_frontend import COMBINE_MODES, _sanitize_complex
from .differentiable_dfs import DifferentiableDfsLayer
from .preprocess import complex_division, csi_conj_product


class CsiRatioLearnableDfsFrontend(nn.Module):
    """Raw complex CSI -> CSI ratio -> amp/phase (30, T) -> DifferentiableDfsLayer."""

    def __init__(
        self,
        antenna_selection_indices=(0, 1),
        combine_mode: str = 'ratio',
        dfs_layer_kwargs=None,
    ):
        super().__init__()
        if len(antenna_selection_indices) != 2:
            raise ValueError(
                f'antenna_selection_indices must be [num, den], got {antenna_selection_indices}'
            )
        if combine_mode not in COMBINE_MODES:
            raise ValueError(f"combine_mode must be one of {COMBINE_MODES}, got '{combine_mode}'")
        self.antenna_selection_indices = tuple(antenna_selection_indices)
        self.combine_mode = combine_mode
        self.dfs_layer = DifferentiableDfsLayer(**(dfs_layer_kwargs or {}))

    def _combine(self, x: torch.Tensor) -> torch.Tensor:
        idx_a, idx_b = self.antenna_selection_indices
        h_a = x[:, idx_a]
        h_b = x[:, idx_b]
        if self.combine_mode == 'ratio':
            return complex_division(h_a, h_b)
        return csi_conj_product(h_a, h_b)

    def _mask_time(self, z: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        time_indices = torch.arange(z.shape[-1], device=z.device)
        mask = (time_indices.unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1)
        return z * mask

    def _amp_phase_from_combined(self, combined: torch.Tensor):
        amp = combined.abs()
        phase = (torch.angle(combined) + math.pi) / (2 * math.pi)
        return amp, phase

    def _forward_single_csi(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """(B, 3, 30, T) -> (B, 1, H, W) DFS map."""
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != 30:
            raise ValueError(f'Expected (B, 3, 30, T), got {tuple(x.shape)}')
        if max(self.antenna_selection_indices) >= x.shape[1]:
            raise ValueError(
                f'antenna_selection_indices {self.antenna_selection_indices} '
                f'out of range for {x.shape[1]} RX antennas'
            )

        combined = _sanitize_complex(self._combine(x))
        if lengths is not None:
            combined = self._mask_time(combined, lengths.long().clamp(min=1))

        amp, phase = self._amp_phase_from_combined(combined)
        return self.dfs_layer(amp, phase, lengths=lengths)

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """(B, 3, 30, T) or (B, N, 3, 30, T) -> (B, N, 1, H, W)."""
        if not x.is_complex():
            raise TypeError(f'Expected complex CSI, got {x.dtype}')

        if x.ndim == 4:
            return self._forward_single_csi(x, lengths).unsqueeze(1)

        if x.ndim != 5:
            raise ValueError(f'Expected 4D or 5D complex input, got {tuple(x.shape)}')

        pair_maps = []
        for pair_idx in range(x.shape[1]):
            pair_lengths = lengths[:, pair_idx] if lengths is not None and lengths.ndim > 1 else lengths
            pair_maps.append(self._forward_single_csi(x[:, pair_idx], pair_lengths).unsqueeze(1))
        return torch.cat(pair_maps, dim=1)
