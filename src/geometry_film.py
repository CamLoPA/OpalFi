"""Single-link geometry encoding and FiLM modulation for transceiver pairs."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

PAIR_RX_COORDINATES: Dict[int, Tuple[float, float]] = {
    1: (0.5, -0.5),
    2: (1.4, -0.5),
    3: (2.0, 0.0),
    4: (-0.5, 0.5),
    5: (-0.5, 1.4),
    6: (0.0, 2.0),
}

RESNET18_FILM_CHANNELS = {'layer2': 128, 'layer3': 256}


def build_pair_coordinate_table(max_pair_id: int = 6) -> torch.Tensor:
    table = torch.zeros(max_pair_id + 1, 2, dtype=torch.float32)
    for pair_id, (x, y) in PAIR_RX_COORDINATES.items():
        if pair_id <= max_pair_id:
            table[pair_id, 0] = x
            table[pair_id, 1] = y
    return table


def single_link_geometry(
    coords_xy: torch.Tensor,
    eps: float = 1e-6,
    coord_scale: float = 2.0,
) -> torch.Tensor:
    """Build g_i = [x~, y~, r~, sin(theta), cos(theta)] from (..., 2) coordinates."""
    x = coords_xy[..., 0] / coord_scale
    y = coords_xy[..., 1] / coord_scale
    r = torch.sqrt(x * x + y * y)
    sin_theta = y / (r + eps)
    cos_theta = x / (r + eps)
    return torch.stack([x, y, r, sin_theta, cos_theta], dim=-1)


class FourierFeatureEncoding(nn.Module):
    """Apply gamma to each scalar in the last dimension of g."""

    def __init__(self, num_frequencies: int = 4):
        super().__init__()
        if num_frequencies < 1:
            raise ValueError('num_frequencies must be >= 1.')
        self.num_frequencies = num_frequencies
        freqs = (2.0 ** torch.arange(num_frequencies, dtype=torch.float32)) * math.pi
        self.register_buffer('freqs', freqs)

    @property
    def output_dim_per_scalar(self) -> int:
        """Sin+cos at K frequencies for one scalar -> 2K."""
        return 2 * self.num_frequencies

    def encoded_dim(self, num_scalars: int) -> int:
        return num_scalars * self.output_dim_per_scalar

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        scaled = features.unsqueeze(-1) * self.freqs
        encoded = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return encoded.flatten(-2)


class ContinuousGeometryMLP(nn.Module):
    """Map arbitrary continuous Rx coordinates to a balanced geometry embedding.

    Unlike ``SharedGeometryEncoder``, this module consumes coordinates directly
    and therefore remains usable for receiver locations not present in the
    Widar3 ID table.
    """

    def __init__(
        self,
        num_frequencies: int = 8,
        mlp_hidden: int = 256,
        mlp_output: int = 128,
        eps: float = 1e-6,
        coord_scale: float = 2.0,
    ):
        super().__init__()
        self.eps = float(eps)
        self.coord_scale = float(coord_scale)
        self.fourier = FourierFeatureEncoding(num_frequencies=num_frequencies)
        fourier_dim = self.fourier.encoded_dim(5)
        self.mlp = nn.Sequential(
            nn.Linear(fourier_dim, mlp_hidden),
            nn.GELU(),
            nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, mlp_output),
            nn.GELU(),
            nn.LayerNorm(mlp_output),
        )
        self.output_dim = int(mlp_output)

    def forward(self, coords_xy: torch.Tensor) -> torch.Tensor:
        geometry = single_link_geometry(
            coords_xy,
            eps=self.eps,
            coord_scale=self.coord_scale,
        )
        return self.mlp(self.fourier(geometry))


class PhysicalGeometryMLP(nn.Module):
    """Low-dimensional physical geometry embedding for a single Tx-Rx link.

    The input is g=[x, y, r, sin(theta), cos(theta)].  Unlike Fourier
    encodings, this keeps receiver geometry as a smooth physical condition
    rather than a high-frequency receiver-ID-like token.
    """

    def __init__(
        self,
        mlp_hidden: int = 64,
        mlp_output: int = 16,
        eps: float = 1e-6,
        coord_scale: float = 2.0,
    ):
        super().__init__()
        self.eps = float(eps)
        self.coord_scale = float(coord_scale)
        self.mlp = nn.Sequential(
            nn.Linear(5, mlp_hidden),
            nn.GELU(),
            nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, mlp_output),
            nn.GELU(),
            nn.LayerNorm(mlp_output),
        )
        self.output_dim = int(mlp_output)

    def forward(self, coords_xy: torch.Tensor) -> torch.Tensor:
        geometry = single_link_geometry(
            coords_xy,
            eps=self.eps,
            coord_scale=self.coord_scale,
        )
        return self.mlp(geometry)


class BandLimitedContinuousGeometryMLP(nn.Module):
    """Fourier geometry with a physical, K-independent spatial bandwidth.

    Fourier phases are applied only to normalized x/y/r.  Angular direction
    is already represented continuously by sin(theta)/cos(theta), so applying
    a metre-derived bandwidth to those dimensionless scalars would be
    physically meaningless.  Raw geometry is retained as a low-frequency
    residual before the shared MLP.
    """

    def __init__(
        self,
        num_frequencies: int = 10,
        min_spatial_period_m: float = 0.02575,
        mlp_hidden: int = 256,
        mlp_output: int = 128,
        eps: float = 1e-6,
        coord_scale: float = 2.0,
    ):
        super().__init__()
        if num_frequencies < 1:
            raise ValueError("num_frequencies must be >= 1.")
        if min_spatial_period_m <= 0.0 or coord_scale <= 0.0:
            raise ValueError("Spatial period and coordinate scale must be positive.")
        self.eps = float(eps)
        self.coord_scale = float(coord_scale)
        # x_norm=x/coord_scale.  A phase omega*x_norm has physical period
        # 2*pi*coord_scale/omega.  Log spacing covers room scale through the
        # chosen resolution limit without concentrating all samples at high f.
        omega_min = math.pi  # physical period = 2*coord_scale (4 m by default)
        omega_max = 2.0 * math.pi * coord_scale / min_spatial_period_m
        frequencies = torch.logspace(
            math.log10(omega_min),
            math.log10(omega_max),
            steps=num_frequencies,
            dtype=torch.float32,
        )
        self.register_buffer("frequencies", frequencies)
        input_dim = 5 + 3 * 2 * num_frequencies
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden),
            nn.GELU(),
            nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, mlp_output),
            nn.GELU(),
            nn.LayerNorm(mlp_output),
        )
        self.output_dim = int(mlp_output)

    def forward(self, coords_xy: torch.Tensor) -> torch.Tensor:
        geometry = single_link_geometry(
            coords_xy,
            eps=self.eps,
            coord_scale=self.coord_scale,
        )
        spatial = geometry[..., :3]
        phase = spatial.unsqueeze(-1) * self.frequencies
        fourier = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1).flatten(-2)
        return self.mlp(torch.cat((geometry, fourier), dim=-1))


class SharedGeometryEncoder(nn.Module):
    """e_i = MLP_geo(Fourier(g_i)) with shared weights across receivers."""

    def __init__(
        self,
        num_frequencies: int = 4,
        mlp_hidden: int = 256,
        mlp_output: int = 128,
        eps: float = 1e-6,
        coord_scale: float = 2.0,
        max_pair_id: int = 6,
    ):
        super().__init__()
        self.eps = eps
        self.coord_scale = coord_scale
        self.fourier = FourierFeatureEncoding(num_frequencies=num_frequencies)
        self.register_buffer('coord_table', build_pair_coordinate_table(max_pair_id))
        fourier_dim = self.fourier.encoded_dim(5)  # g_i has 5 scalars -> 10K
        self.mlp = nn.Sequential(
            nn.Linear(fourier_dim, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, mlp_output),
        )
        self.output_dim = mlp_output

    def geometry_from_pair_ids(self, pair_ids: torch.Tensor) -> torch.Tensor:
        coords = self.coord_table[pair_ids]
        return single_link_geometry(coords, eps=self.eps, coord_scale=self.coord_scale)

    def forward(self, pair_ids: torch.Tensor) -> torch.Tensor:
        """pair_ids (B, N) -> embeddings (B, N, mlp_output)."""
        g = self.geometry_from_pair_ids(pair_ids)
        gamma = self.fourier(g)
        return self.mlp(gamma)


class FiLMGenerator(nn.Module):
    """alpha, beta = MLP(e); used for F' = (1 + alpha) * F + beta."""

    def __init__(self, embed_dim: int, num_channels: int):
        super().__init__()
        self.num_channels = num_channels
        self.mlp = nn.Linear(embed_dim, 2 * num_channels)

    def forward(self, embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        params = self.mlp(embedding)
        alpha, beta = params.chunk(2, dim=-1)
        return alpha, beta


def apply_film2d(features: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    alpha = alpha.unsqueeze(-1).unsqueeze(-1)
    beta = beta.unsqueeze(-1).unsqueeze(-1)
    return (1.0 + alpha) * features + beta


GEOMETRY_FUSION_MODES = ('none', 'film', 'late_concat')


def geometry_encoder_kwargs_from_config(config: dict) -> dict:
    kwargs = {
        'num_frequencies': config.get(
            'geometry_fourier_K', config.get('position_encoding_fourier_K', 4)
        ),
        'mlp_hidden': config.get(
            'geometry_mlp_hidden', config.get('position_encoding_mlp_hidden', 256)
        ),
        'mlp_output': config.get(
            'geometry_mlp_output', config.get('position_encoding_mlp_output', 128)
        ),
        'eps': config.get('geometry_eps', 1e-6),
        'coord_scale': config.get('geometry_coord_scale', 2.0),
    }
    kwargs['inject_layer'] = config.get('geometry_film_inject_layer', 'layer2')
    return kwargs


def resolve_geometry_fusion_mode(config: dict) -> str:
    """Return 'none', 'film', or 'late_concat'."""
    mode = config.get('geometry_fusion_mode')
    if mode is not None:
        mode = str(mode).lower()
        if mode not in GEOMETRY_FUSION_MODES:
            raise ValueError(
                f"geometry_fusion_mode must be one of {GEOMETRY_FUSION_MODES}, got '{mode}'."
            )
        return mode
    if 'use_geometry_film' in config:
        return 'film' if bool(config['use_geometry_film']) else 'none'
    if config.get('use_pair_position_encoding'):
        return 'film'
    return 'none'


def resolve_use_geometry_film(config: dict) -> bool:
    return resolve_geometry_fusion_mode(config) == 'film'


def geometry_film_kwargs_from_config(config: dict) -> dict:
    return geometry_encoder_kwargs_from_config(config)
