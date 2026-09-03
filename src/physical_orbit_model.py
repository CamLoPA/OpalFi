"""Classify gestures by distance to learned physical projection orbits.

Unlike POM-V3, this model has no free motion-space classifier.  Every class is
represented by a canonical 2-D velocity distribution in the body frame.  A
sample-dependent bank of hidden position/orientation operators projects each
class orbit through all synchronized links; the joint signed-DFS error is the
class energy.  Thus additional links add physical constraints to the same
inverse problem instead of being fused after independent link inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pom_model import ContinuousPOMNet


@dataclass
class OrbitOutput:
    log_probs: torch.Tensor
    class_energies: torch.Tensor
    per_operator_class_energies: torch.Tensor
    operator_weights: torch.Tensor
    true_projection_energy: torch.Tensor | None
    positions: torch.Tensor
    orientations: torch.Tensor
    diversity_loss: torch.Tensor


class PhysicalOrbitNet(ContinuousPOMNet):
    """Minimal class-orbit model with exact multi-link forward projection."""

    def __init__(
        self,
        *args,
        orbit_temperature: float = 0.05,
        num_class_orbits: int = 3,
        orientation_grid_size: int = 12,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.orbit_temperature = float(orbit_temperature)
        self.num_class_orbits = int(num_class_orbits)
        # A small class-conditional orbit set represents execution styles while
        # remaining independent of the hidden propagation operator.
        raw = torch.zeros(
            self.num_classes,
            self.num_class_orbits,
            self.motion_steps,
            self.num_motion_atoms,
            3,
        )
        nn.init.normal_(raw[..., 0], std=0.05)
        nn.init.normal_(raw[..., 1:3], std=0.08)
        self.class_orbits = nn.Parameter(raw)
        self.link_reliability = nn.Sequential(nn.Linear(512, 64), nn.GELU(), nn.Linear(64, 1))

        # Coarse normalized spatial coverage plus a circular orientation grid.
        # This is a quadrature rule over the unknown operator, not a Widar3
        # location lookup.  Increasing synchronized links sharpens the same
        # joint energy over this shared grid.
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
        orientation = torch.stack((angles.cos(), angles.sin()), dim=-1)
        grid_positions = spatial[:, None, :].expand(-1, orientation_grid_size, -1).reshape(-1, 2)
        grid_orientations = orientation[None, :, :].expand(spatial.shape[0], -1, -1).reshape(-1, 2)
        self.register_buffer("orbit_grid_positions", grid_positions)
        self.register_buffer("orbit_grid_orientations", grid_orientations)
        # These inherited POM heads are deliberately absent from the orbit
        # classifier.  Freeze them so parameter counts/optimization cannot hide
        # an unused statistical pathway.
        for module in (
            self.link_set_encoder,
            self.operator_regressor,
            self.motion_link_encoder,
            self.motion_decoder,
            self.motion_classifier,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _orbit_motion(self) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.class_orbits[..., 0], dim=-1)
        velocities = self.max_speed_m_s * torch.tanh(self.class_orbits[..., 1:3])
        return weights, velocities

    def forward_with_orbits(
        self,
        x_ap: torch.Tensor,
        x_dfs: torch.Tensor,
        *,
        pair_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> OrbitOutput:
        pair_features = self._pair_features(x_ap, x_dfs)
        batch_size, num_links, _ = pair_features.shape
        rx_coords = self.rx_coord_table[pair_ids]
        positions = self.orbit_grid_positions.unsqueeze(0).expand(batch_size, -1, -1)
        orientations = self.orbit_grid_orientations.unsqueeze(0).expand(batch_size, -1, -1)
        q_vectors = self._projection_vectors(positions, orientations, rx_coords)
        target_dfs = self._target_dfs_distribution(x_dfs)
        orbit_weights, orbit_velocities = self._orbit_motion()

        # Signed temporal Doppler moments.  The first moment retains approach /
        # recede direction; RMS Doppler retains spread from multi-part motion.
        frequencies = self.doppler_frequencies.to(target_dfs.dtype)
        target_mean = torch.sum(target_dfs * frequencies, dim=-1) / frequencies.abs().max()
        target_rms = torch.sqrt(
            torch.sum(target_dfs * frequencies.square(), dim=-1).clamp_min(1e-8)
        ) / frequencies.abs().max()
        projected = torch.einsum("bhnd,yktrd->bhykntr", q_vectors, orbit_velocities)
        weights = orbit_weights[None, None, :, :, None, :, :]
        predicted_mean = torch.sum(projected * weights, dim=-1) / frequencies.abs().max()
        predicted_rms = torch.sqrt(
            torch.sum(projected.square() * weights, dim=-1).clamp_min(1e-8)
        ) / frequencies.abs().max()
        moment_error = (
            (predicted_mean - target_mean[:, None, None, None]).abs()
            + 0.5 * (predicted_rms - target_rms[:, None, None, None]).abs()
        )  # (B,H,C,K,N,T)
        reliability = torch.softmax(self.link_reliability(pair_features).squeeze(-1), dim=1)
        per_operator_class_orbit = torch.sum(
            moment_error.mean(dim=-1) * reliability[:, None, None, None, :], dim=-1
        )  # (B,H,C,K)

        temperature = max(self.orbit_temperature, 1e-6)
        joint = -per_operator_class_orbit / temperature
        class_logits = torch.logsumexp(
            joint.permute(0, 2, 1, 3).flatten(start_dim=2), dim=2
        )
        log_probs = torch.log_softmax(class_logits, dim=-1)

        # Operator posterior is reported conditional on the predicted class at
        # inference and on the true class during training.  It is diagnostic;
        # the class decision above already marginalizes the hidden operator.
        condition = log_probs.argmax(dim=-1) if labels is None else labels
        # Gather the chosen class, then marginalize its joint (operator, style)
        # posterior.  No learned class-dependent prior is present.
        gather = condition[:, None, None, None].expand(
            -1, joint.shape[1], 1, joint.shape[3]
        )
        selected_joint = joint.gather(2, gather).squeeze(2)
        selected_energy = per_operator_class_orbit.gather(2, gather).squeeze(2)
        joint_weights = torch.softmax(selected_joint.flatten(1), dim=1)
        true_projection = (
            joint_weights.detach() * selected_energy.flatten(1)
        ).sum(dim=1)
        operator_weights = joint_weights.view(batch_size, joint.shape[1], joint.shape[3]).sum(-1)

        # Marginal physical energy per class, useful for margin diagnostics.
        class_energies = -temperature * class_logits
        return OrbitOutput(
            log_probs=log_probs,
            class_energies=class_energies,
            per_operator_class_energies=per_operator_class_orbit,
            operator_weights=operator_weights,
            true_projection_energy=true_projection,
            positions=positions,
            orientations=orientations,
            diversity_loss=pair_features.new_zeros(()),
        )

    def forward(self, x_ap, x_dfs, pair_ids):
        return self.forward_with_orbits(x_ap, x_dfs, pair_ids=pair_ids).log_probs


def physical_orbit_model_from_config(config: dict) -> PhysicalOrbitNet:
    configured_coords = config.get("pom_rx_coordinates")
    if configured_coords is not None:
        configured_coords = {
            int(pair_id): tuple(float(value) for value in xy)
            for pair_id, xy in configured_coords.items()
        }
    return PhysicalOrbitNet(
        num_classes=int(config["num_classes"]),
        num_antenna_pairs=int(config["num_antenna_pairs"]),
        pretrained=bool(config.get("pretrained", True)),
        ap_channels=int(config.get("pom_ap_channels", 1)),
        dfs_channels=int(config.get("pom_dfs_channels", 1)),
        num_operator_particles=int(config.get("pom_operator_particles", 4)),
        num_motion_atoms=int(config.get("pom_motion_atoms", 2)),
        motion_steps=int(config.get("pom_motion_steps", 14)),
        position_bounds=tuple(tuple(row) for row in config.get(
            "pom_position_bounds", [[-2.25, 0.25], [-2.25, 0.25]]
        )),
        carrier_frequency_hz=float(config.get("carrier_frequency_hz", 5.825e9)),
        max_speed_m_s=float(config.get("pom_max_speed_m_s", 2.5)),
        doppler_min_hz=float(config.get("pom_doppler_min_hz", -60.0)),
        doppler_max_hz=float(config.get("pom_doppler_max_hz", 60.0)),
        doppler_bins=int(config.get("pom_doppler_bins", 121)),
        doppler_sigma_hz=float(config.get("pom_doppler_sigma_hz", 2.0)),
        orbit_temperature=float(config.get("orbit_temperature", 0.05)),
        num_class_orbits=int(config.get("orbit_class_prototypes", 3)),
        orientation_grid_size=int(config.get("orbit_orientation_grid", 12)),
        rx_coordinates=configured_coords,
    )
