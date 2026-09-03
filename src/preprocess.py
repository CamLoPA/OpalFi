import math

import torch
import torch.nn.functional as F

# ImageNet statistics (for pretrained ResNet conv1)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# AP pseudo-RGB third channel modes (config: ap_third_channel)
AP_THIRD_CHANNEL_MODES = ('product', 'abs_diff', 'temporal_grad')

# DFS pseudo-RGB construction modes (config: dfs_pseudo_rgb_mode)
DFS_PSEUDO_RGB_MODES = ('replicate', 'smooth_highfreq', 'colormap', 'single', 'learnable')
DFS_COLORMAP_NAMES = ('jet', 'hot', 'hsv', 'parula')


def normalize_tensor(tensor):
    """Normalize a tensor to the range [0, 1]."""
    min_val = torch.min(tensor)
    max_val = torch.max(tensor)
    if max_val > min_val:
        return (tensor - min_val) / (max_val - min_val)
    return torch.zeros_like(tensor)


def complex_division(numerator, denominator, eps=1e-9):
    """Complex division numerator / denominator, avoiding division by zero."""
    if not numerator.is_complex():
        numerator = torch.complex(numerator, torch.zeros_like(numerator))
    if not denominator.is_complex():
        denominator = torch.complex(denominator, torch.zeros_like(denominator))

    denom_abs = torch.abs(denominator)
    denom_safe = denominator + eps * (denom_abs < eps)
    return numerator / denom_safe


def _temporal_gradient_magnitude(amp: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    g_amp = amp[..., 1:] - amp[..., :-1]
    g_phase = phase[..., 1:] - phase[..., :-1]
    g_amp = F.pad(g_amp, (0, 1), mode='replicate')
    g_phase = F.pad(g_phase, (0, 1), mode='replicate')
    return torch.sqrt(g_amp ** 2 + g_phase ** 2 + 1e-9)


def _compute_ap_third_channel(amp: torch.Tensor, phase: torch.Tensor, third_channel: str) -> torch.Tensor:
    if third_channel == 'product':
        return amp * phase
    if third_channel == 'abs_diff':
        return torch.abs(amp - phase)
    if third_channel == 'temporal_grad':
        return _temporal_gradient_magnitude(amp, phase)
    raise ValueError(
        f"Invalid ap_third_channel '{third_channel}'. Choose from {AP_THIRD_CHANNEL_MODES}."
    )


def _stack_rgb_channels(*channels: torch.Tensor) -> torch.Tensor:
    """Stack (H, W) maps to (3, H, W); pass through already stacked (3, H, W)."""
    if channels[0].ndim == 2:
        return torch.stack(channels, dim=0)
    return torch.cat(channels, dim=0)


def to_pseudo_rgb_ap(
    amp: torch.Tensor,
    phase: torch.Tensor,
    third_channel: str = 'product',
    per_channel_normalize: bool = True,
) -> torch.Tensor:
    """Build 3-channel pseudo-RGB for amplitude/phase branch."""
    if per_channel_normalize:
        amp = normalize_tensor(amp)
        phase = normalize_tensor(phase)
    third = _compute_ap_third_channel(amp, phase, third_channel)
    if per_channel_normalize:
        third = normalize_tensor(third)
    return _stack_rgb_channels(amp, phase, third)


def to_pseudo_rgb_sin_cos(
    amp: torch.Tensor,
    phase_sin: torch.Tensor,
    phase_cos: torch.Tensor,
    per_channel_normalize: bool = True,
) -> torch.Tensor:
    """Build 3-channel pseudo-RGB as [|Z|, sin(angle Z), cos(angle Z)]."""
    if per_channel_normalize:
        amp = normalize_tensor(amp)
        phase_sin = normalize_tensor(phase_sin)
        phase_cos = normalize_tensor(phase_cos)
    return _stack_rgb_channels(amp, phase_sin, phase_cos)


def _colormap_lut(name: str, n: int = 256) -> torch.Tensor:
    """Return (3, n) RGB lookup table for scalar values in [0, 1] (MATLAB-style)."""
    if name not in DFS_COLORMAP_NAMES:
        raise ValueError(f"Invalid dfs colormap '{name}'. Choose from {DFS_COLORMAP_NAMES}.")
    t = torch.linspace(0.0, 1.0, n)
    if name == 'jet':
        r = (1.5 - torch.abs(4 * t - 3)).clamp(0, 1)
        g = (1.5 - torch.abs(4 * t - 2)).clamp(0, 1)
        b = (1.5 - torch.abs(4 * t - 1)).clamp(0, 1)
    elif name == 'hot':
        r = (3 * t).clamp(0, 1)
        g = (3 * t - 1).clamp(0, 1)
        b = (3 * t - 2).clamp(0, 1)
    elif name == 'hsv':
        h = t
        s = torch.ones_like(t)
        v = torch.ones_like(t)
        hi = (h * 6).long().clamp(0, 5)
        f = h * 6 - hi.float()
        p = v * (1 - s)
        q = v * (1 - f * s)
        tt = v * (1 - (1 - f) * s)
        r = torch.zeros_like(t)
        g = torch.zeros_like(t)
        b = torch.zeros_like(t)
        for i in range(6):
            mask = hi == i
            if i == 0:
                r[mask], g[mask], b[mask] = v[mask], tt[mask], p[mask]
            elif i == 1:
                r[mask], g[mask], b[mask] = q[mask], v[mask], p[mask]
            elif i == 2:
                r[mask], g[mask], b[mask] = p[mask], v[mask], tt[mask]
            elif i == 3:
                r[mask], g[mask], b[mask] = p[mask], q[mask], v[mask]
            elif i == 4:
                r[mask], g[mask], b[mask] = tt[mask], p[mask], v[mask]
            else:
                r[mask], g[mask], b[mask] = v[mask], p[mask], q[mask]
    else:  # parula (approximation of MATLAB default)
        r = (0.24 + 0.76 * t + 0.15 * torch.sin(math.pi * t)).clamp(0, 1)
        g = (0.12 + 0.65 * t + 0.20 * torch.sin(math.pi * (t + 0.25))).clamp(0, 1)
        b = (0.35 + 0.45 * (1 - t) + 0.10 * torch.cos(math.pi * t)).clamp(0, 1)
    return torch.stack([r, g, b], dim=0)


def apply_colormap(scalar: torch.Tensor, colormap: str = 'jet') -> torch.Tensor:
    """Map a 2D scalar field in [0, 1] to (3, H, W) RGB via colormap LUT."""
    if scalar.ndim != 2:
        scalar = scalar.reshape(scalar.shape[-2], scalar.shape[-1])
    lut = _colormap_lut(colormap).to(scalar.device, dtype=scalar.dtype)
    idx = (scalar * (lut.shape[1] - 1)).round().long().clamp(0, lut.shape[1] - 1)
    return lut[:, idx]


def dfs_input_channels(mode: str) -> int:
    """Number of ResNet input channels for a DFS pseudo-RGB mode."""
    if mode in ('single', 'learnable'):
        return 1
    return 3


def dfs_scalar_to_single_channel(
    dfs: torch.Tensor,
    log_scale: bool = False,
    per_channel_normalize: bool = True,
) -> torch.Tensor:
    """Raw scalar DFS (H, W) -> (1, H, W) grayscale map for 1-channel ResNet."""
    if dfs.ndim != 2:
        dfs = dfs.reshape(dfs.shape[-2], dfs.shape[-1])
    x = dfs
    if log_scale:
        x = torch.log1p(x.clamp(min=0))
    if per_channel_normalize:
        x = normalize_tensor(x)
    return x.unsqueeze(0)


def dfs_scalar_to_colormap_rgb(
    dfs: torch.Tensor,
    colormap: str = 'jet',
    log_scale: bool = False,
) -> torch.Tensor:
    """MATLAB imagesc-style: per-sample min-max (optional log1p) -> colormap RGB."""
    if dfs.ndim != 2:
        dfs = dfs.reshape(dfs.shape[-2], dfs.shape[-1])
    x = dfs
    if log_scale:
        x = torch.log1p(x.clamp(min=0))
    x = normalize_tensor(x)
    return apply_colormap(x, colormap=colormap)


def to_pseudo_rgb_dfs(
    dfs: torch.Tensor,
    mode: str = 'replicate',
    colormap: str = 'jet',
    log_scale: bool = False,
) -> torch.Tensor:
    """Build 3-channel pseudo-RGB for DFS branch.

    replicate: stack the same 2D map 3 times (caller resizes first).
    smooth_highfreq: legacy [raw, avg_pool smooth, tanh highfreq].
    colormap: MATLAB-style scalar -> RGB (caller passes original 121xT, no pre-resize).
    single: scalar grayscale (1, H, W), no RGB conversion.
    """
    if mode == 'single':
        return dfs_scalar_to_single_channel(dfs, log_scale=log_scale)
    if mode == 'colormap':
        return dfs_scalar_to_colormap_rgb(dfs, colormap=colormap, log_scale=log_scale)
    if mode not in DFS_PSEUDO_RGB_MODES:
        raise ValueError(
            f"Invalid dfs pseudo-RGB mode '{mode}'. Choose from {DFS_PSEUDO_RGB_MODES}."
        )
    if mode == 'replicate':
        if dfs.ndim != 2:
            dfs = dfs.reshape(dfs.shape[-2], dfs.shape[-1])
        return torch.stack([dfs, dfs, dfs], dim=0)
    if dfs.ndim != 2:
        dfs = dfs.reshape(dfs.shape[-2], dfs.shape[-1])
    x = dfs.unsqueeze(0).unsqueeze(0)
    smooth4 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    smooth = smooth4.squeeze(0).squeeze(0)
    highfreq = torch.tanh(x - smooth4).squeeze(0).squeeze(0)
    return torch.stack([dfs, smooth, highfreq], dim=0)


def normalize_channels_minmax(pseudo_rgb: torch.Tensor) -> torch.Tensor:
    """Min-max normalize each channel of (C, H, W) independently to [0, 1]."""
    normalized = []
    for c in range(pseudo_rgb.shape[0]):
        normalized.append(normalize_tensor(pseudo_rgb[c : c + 1]))
    return torch.cat(normalized, dim=0)


def apply_imagenet_normalize(pseudo_rgb: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet mean/std to a (3, H, W) tensor in [0, 1]."""
    if pseudo_rgb.shape[0] != 3:
        raise ValueError(f"Expected 3 channels for ImageNet normalize, got {pseudo_rgb.shape[0]}.")
    mean = torch.tensor(IMAGENET_MEAN, dtype=pseudo_rgb.dtype, device=pseudo_rgb.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=pseudo_rgb.dtype, device=pseudo_rgb.device).view(3, 1, 1)
    return (pseudo_rgb - mean) / std


def postprocess_pseudo_rgb(
    pseudo_rgb: torch.Tensor,
    per_channel_normalize: bool = True,
    imagenet_normalize: bool = True,
) -> torch.Tensor:
    out = pseudo_rgb
    if per_channel_normalize:
        out = normalize_channels_minmax(out)
    if imagenet_normalize:
        out = apply_imagenet_normalize(out)
    return out


def csi_ratio_to_tf_maps(csi_ratio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex CSI feature (30, T) -> amplitude and phase maps matching offline precomputed layout."""
    amp_t = torch.abs(csi_ratio)
    phase_t = (torch.angle(csi_ratio) + math.pi) / (2 * math.pi)
    return amp_t, phase_t


def csi_conj_product(h_a: torch.Tensor, h_b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Normalized cross-antenna conjugate product: h_a * conj(h_b) / sqrt(|h_a|^2 |h_b|^2)."""
    cross = h_a * h_b.conj()
    norm = torch.sqrt(torch.abs(h_a) ** 2 * torch.abs(h_b) ** 2).clamp(min=eps)
    return cross / norm
