"""Differentiable amp+phase -> Doppler frequency spectrogram (DFS) for ResNet."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableDfsLayer(nn.Module):
    """Learnable DFS from amplitude / phase maps (B, 30, T).

    Pipeline: complex reconstruction -> STFT power -> subcarrier weighting
    -> optional refine conv -> resize -> per-sample normalize -> (B, 1, H, W).
    """

    def __init__(
        self,
        num_subcarriers: int = 30,
        n_fft: int = 128,
        hop_length: int = 1,
        win_length: int = 32,
        output_size=(224, 224),
        refine: bool = True,
    ):
        super().__init__()
        self.num_subcarriers = num_subcarriers
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.output_size = tuple(output_size)
        self.subcarrier_logits = nn.Parameter(torch.zeros(num_subcarriers))
        self.register_buffer('window', torch.hann_window(win_length), persistent=False)
        if refine:
            self.refine = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=3, padding=1, bias=False),
            )
        else:
            self.refine = nn.Identity()

    def _complex_from_amp_phase(self, amp: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """phase in [0, 1] (offline mat layout) -> complex (B, 30, T)."""
        angle = phase * (2 * math.pi) - math.pi
        return torch.complex(amp * torch.cos(angle), amp * torch.sin(angle))

    def _mask_frames(self, dfs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Zero STFT frames beyond each sample's valid time length."""
        if lengths is None:
            return dfs
        n_frames = dfs.shape[-1]
        frame_idx = torch.arange(n_frames, device=dfs.device).view(1, -1)
        valid_frames = ((lengths.long() - self.win_length).clamp(min=0) // self.hop_length + 1).clamp(
            min=1, max=n_frames
        )
        mask = frame_idx < valid_frames.view(-1, 1)
        return dfs * mask.view(-1, 1, n_frames).to(dfs.dtype)

    def forward(
        self,
        amp: torch.Tensor,
        phase: torch.Tensor,
        lengths: torch.Tensor = None,
    ) -> torch.Tensor:
        if amp.shape != phase.shape or amp.ndim != 3:
            raise ValueError(f'Expected matching (B, 30, T) amp/phase, got {tuple(amp.shape)}')

        z = self._complex_from_amp_phase(amp, phase)
        b, _, t = z.shape
        z_flat = z.reshape(b * self.num_subcarriers, t)

        if t < self.win_length:
            z_flat = F.pad(z_flat, (0, self.win_length - t))

        window = self.window.to(device=z.device, dtype=z.dtype)
        stft = torch.stft(
            z_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
        )
        power = stft.abs().pow(2).view(b, self.num_subcarriers, stft.shape[-2], stft.shape[-1])
        weights = torch.softmax(self.subcarrier_logits, dim=0)
        dfs = (power * weights.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        dfs = self._mask_frames(dfs.squeeze(1), lengths).unsqueeze(1)
        dfs = self.refine(dfs)
        dfs = F.interpolate(dfs, size=self.output_size, mode='bilinear', align_corners=False)

        flat = dfs.flatten(1)
        dfs_min = flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
        dfs_max = flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
        return (dfs - dfs_min) / (dfs_max - dfs_min + 1e-6)
