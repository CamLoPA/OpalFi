"""Online raw CSI combine -> precomputed-style AP pseudo-RGB."""

import torch
import torch.nn as nn

from .precomputed_dfs import ApFormat, build_ap_pseudo_rgb_from_tf_maps
from .preprocess import complex_division, csi_conj_product, csi_ratio_to_tf_maps

COMBINE_MODES = ('ratio', 'conj_product')


def _sanitize_complex(z: torch.Tensor) -> torch.Tensor:
    if torch.isnan(z.real).any() or torch.isinf(z.real).any() or \
       torch.isnan(z.imag).any() or torch.isinf(z.imag).any():
        real_clean = torch.nan_to_num(z.real, nan=0.0, posinf=0.0, neginf=0.0)
        imag_clean = torch.nan_to_num(z.imag, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.complex(real_clean, imag_clean)
    return z


class CsiRatioApFrontend(nn.Module):
    """Raw CSI -> CSI combine on user-selected RX antennas -> AP pseudo-RGB per transceiver pair."""

    def __init__(
        self,
        antenna_selection_indices=(0, 1),
        combine_mode: str = 'ratio',
        ap_format: ApFormat = 'legacy',
        ap_third_channel: str = 'abs_diff',
        resnet_input_size=(224, 224),
        per_channel_normalize: bool = True,
        imagenet_normalize: bool = True,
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
        self.ap_format = ap_format
        self.ap_third_channel = ap_third_channel
        self.resnet_input_size = tuple(resnet_input_size)
        self.per_channel_normalize = per_channel_normalize
        self.imagenet_normalize = imagenet_normalize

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

    def _forward_single_csi(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """One transceiver CSI (B, 3, 30, T) -> (B, 3, H, W) pseudo-RGB."""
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

        outputs = []
        for b in range(combined.shape[0]):
            amp_t, phase_t = csi_ratio_to_tf_maps(combined[b])
            pseudo = build_ap_pseudo_rgb_from_tf_maps(
                amp_t,
                phase_t,
                ap_format=self.ap_format,
                ap_third_channel=self.ap_third_channel,
                per_channel_normalize=self.per_channel_normalize,
                imagenet_normalize=self.imagenet_normalize,
                output_size=self.resnet_input_size,
            )
            outputs.append(pseudo)
        return torch.stack(outputs, dim=0)

    def forward(self, x: torch.Tensor, lengths=None) -> torch.Tensor:
        """x: (B, 3, 30, T) or (B, N, 3, 30, T) -> (B, 3*N, H, W). N = # transceiver pairs."""
        if not x.is_complex():
            raise TypeError(f'Expected complex CSI, got {x.dtype}')

        if x.ndim == 4:
            return self._forward_single_csi(x, lengths)

        if x.ndim != 5:
            raise ValueError(f'Expected 4D or 5D complex input, got {tuple(x.shape)}')

        pair_maps = []
        for pair_idx in range(x.shape[1]):
            pair_lengths = lengths[:, pair_idx] if lengths is not None and lengths.ndim > 1 else lengths
            pair_maps.append(self._forward_single_csi(x[:, pair_idx], pair_lengths))
        return torch.cat(pair_maps, dim=1)
