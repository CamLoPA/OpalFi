"""Joint multi-link physical inversion for projection-robust recognition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .pom_model import ContinuousPOMNet


@dataclass
class JointInverseOutput:
    log_probs: torch.Tensor
    operator_weights: torch.Tensor
    reconstruction_errors: torch.Tensor
    link_reliability: torch.Tensor
    canonical_moments: torch.Tensor


class JointMomentInverseNet(ContinuousPOMNet):
    """Recover a shared 2-D motion equivalence class before classification.

    First moments solve Qv=f.  Second moments solve
    [qx^2, 2qxqy, qy^2] s = E[f^2].  Both systems consume all synchronized
    links jointly, so complementary links improve rank rather than merely add
    late-fusion features.
    """

    def __init__(
        self,
        *args,
        inverse_temperature: float = 0.03,
        inverse_ridge: float = 0.03,
        orientation_grid_size: int = 12,
        signal_residual_scale: float = 0.5,
        physics_logit_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.inverse_temperature = float(inverse_temperature)
        self.inverse_ridge = float(inverse_ridge)
        self.signal_residual_scale = float(signal_residual_scale)
        self.physics_logit_scale = float(physics_logit_scale)
        self.link_reliability_head = nn.Sequential(
            nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.inverse_classifier = nn.Sequential(
            nn.LayerNorm(self.motion_steps * 5),
            nn.Linear(self.motion_steps * 5, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, self.num_classes),
        )
        # Bounded operator-independent residual for spectral/AP information
        # discarded by moment inversion.  It cannot alter the physical solve
        # or select a hidden operator.
        self.signal_residual_classifier = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, self.num_classes),
        )

        center = self.position_center
        offset = 0.45 * self.position_half_range
        spatial = torch.stack(
            (
                center,
                center + torch.tensor([-1.0, -1.0]) * offset,
                center + torch.tensor([-1.0, 1.0]) * offset,
                center + torch.tensor([1.0, -1.0]) * offset,
                center + torch.tensor([1.0, 1.0]) * offset,
            )
        )
        angles = torch.arange(orientation_grid_size, dtype=torch.float32)
        angles = angles * (2.0 * torch.pi / orientation_grid_size)
        orientations = torch.stack((angles.cos(), angles.sin()), dim=-1)
        self.register_buffer(
            "inverse_grid_positions",
            spatial[:, None].expand(-1, orientation_grid_size, -1).reshape(-1, 2),
        )
        self.register_buffer(
            "inverse_grid_orientations",
            orientations[None].expand(spatial.shape[0], -1, -1).reshape(-1, 2),
        )
        for module in (
            self.link_set_encoder,
            self.operator_regressor,
            self.motion_link_encoder,
            self.motion_decoder,
            self.motion_classifier,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _ridge_inverse(
        self,
        design: torch.Tensor,
        observation: torch.Tensor,
        reliability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # design (B,H,N,D), observation (B,N,T), reliability (B,N)
        weighted_design = design * reliability[:, None, :, None]
        gram = torch.einsum("bhnd,bhne->bhde", weighted_design, design)
        identity = torch.eye(
            gram.shape[-1], device=gram.device, dtype=gram.dtype
        ).view(1, 1, gram.shape[-1], gram.shape[-1])
        gram = gram + self.inverse_ridge * identity
        rhs = torch.einsum("bhnd,bnt->bhdt", weighted_design, observation)
        # CUDA LU does not support fp16; solve the tiny physical systems in
        # fp32 even when the visual encoder runs under mixed precision.
        solution = torch.linalg.solve(gram.float(), rhs.float()).to(design.dtype)
        solution = solution.transpose(-1, -2)  # (B,H,T,D)
        reconstructed = torch.einsum("bhnd,bhtd->bhnt", design, solution)
        residual = torch.sum(
            (reconstructed - observation[:, None]).abs().mean(dim=-1)
            * reliability[:, None],
            dim=-1,
        )
        return solution, residual

    def forward_with_inverse(self, x_ap, x_dfs, *, pair_ids) -> JointInverseOutput:
        pair_features = self._pair_features(x_ap, x_dfs)
        batch_size, num_links, _ = pair_features.shape
        reliability = torch.softmax(
            self.link_reliability_head(pair_features).squeeze(-1), dim=1
        )
        positions = self.inverse_grid_positions.unsqueeze(0).expand(batch_size, -1, -1)
        orientations = self.inverse_grid_orientations.unsqueeze(0).expand(batch_size, -1, -1)
        q = self._projection_vectors(positions, orientations, self.rx_coord_table[pair_ids])
        q_scale = q.square().sum(-1).sqrt().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        q_normalized = q / q_scale.unsqueeze(-1)

        dfs = self._target_dfs_distribution(x_dfs)
        frequencies = self.doppler_frequencies.to(dfs.dtype)
        frequency_scale = frequencies.abs().max().clamp_min(1.0)
        first = torch.sum(dfs * frequencies, dim=-1) / frequency_scale
        second = torch.sum(dfs * frequencies.square(), dim=-1) / frequency_scale.square()

        velocity, first_residual = self._ridge_inverse(
            q_normalized, first, reliability
        )
        qx, qy = q_normalized[..., 0], q_normalized[..., 1]
        second_design = torch.stack((qx.square(), 2.0 * qx * qy, qy.square()), dim=-1)
        covariance, second_residual = self._ridge_inverse(
            second_design, second, reliability
        )
        canonical = torch.cat((velocity, covariance), dim=-1)
        operator_logits = self.physics_logit_scale * self.inverse_classifier(
            canonical.flatten(start_dim=2)
        )
        signal_residual = self.signal_residual_classifier(pair_features.mean(dim=1))
        operator_logits = operator_logits + self.signal_residual_scale * signal_residual[:, None]
        errors = first_residual + 0.5 * second_residual
        log_operator = torch.log_softmax(
            -errors / max(self.inverse_temperature, 1e-6), dim=1
        )
        log_probs = torch.logsumexp(
            log_operator.unsqueeze(-1) + torch.log_softmax(operator_logits, dim=-1), dim=1
        )
        return JointInverseOutput(
            log_probs=log_probs,
            operator_weights=log_operator.exp(),
            reconstruction_errors=errors,
            link_reliability=reliability,
            canonical_moments=canonical,
        )

    def forward(self, x_ap, x_dfs, pair_ids):
        return self.forward_with_inverse(x_ap, x_dfs, pair_ids=pair_ids).log_probs


def joint_inverse_model_from_config(config: dict) -> JointMomentInverseNet:
    configured_coords = config.get("pom_rx_coordinates")
    if configured_coords is not None:
        configured_coords = {
            int(pair_id): tuple(float(value) for value in xy)
            for pair_id, xy in configured_coords.items()
        }
    return JointMomentInverseNet(
        num_classes=int(config["num_classes"]),
        num_antenna_pairs=int(config["num_antenna_pairs"]),
        pretrained=bool(config.get("pretrained", True)),
        ap_channels=int(config.get("pom_ap_channels", 1)),
        dfs_channels=int(config.get("pom_dfs_channels", 1)),
        num_operator_particles=1,
        num_motion_atoms=1,
        motion_steps=int(config.get("pom_motion_steps", 28)),
        position_bounds=tuple(tuple(row) for row in config.get(
            "pom_position_bounds", [[-2.25, 0.25], [-2.25, 0.25]]
        )),
        carrier_frequency_hz=float(config.get("carrier_frequency_hz", 5.825e9)),
        doppler_min_hz=float(config.get("pom_doppler_min_hz", -60.0)),
        doppler_max_hz=float(config.get("pom_doppler_max_hz", 60.0)),
        doppler_bins=int(config.get("pom_doppler_bins", 121)),
        inverse_temperature=float(config.get("inverse_temperature", 0.03)),
        inverse_ridge=float(config.get("inverse_ridge", 0.03)),
        orientation_grid_size=int(config.get("inverse_orientation_grid", 12)),
        signal_residual_scale=float(config.get("inverse_signal_residual_scale", 0.5)),
        physics_logit_scale=float(config.get("inverse_physics_logit_scale", 1.0)),
        rx_coordinates=configured_coords,
    )
