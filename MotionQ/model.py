"""Current M8 architecture for Widar AP/DFS inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import models


SPEED_OF_LIGHT_M_S = 299_792_458.0


def _resnet18(in_channels: int, pretrained: bool) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    backbone = models.resnet18(weights=weights)
    if in_channels != 3:
        replacement = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            averaged = backbone.conv1.weight.detach().mean(dim=1, keepdim=True)
            replacement.weight.data.copy_(averaged.expand(-1, in_channels, -1, -1))
        backbone.conv1 = replacement
    backbone.fc = nn.Identity()
    return backbone


def anchor_degrees(
    hypotheses: int, sector_degrees: Sequence[float]
) -> tuple[float, ...]:
    """Return centers of equal-width cells spanning the operator sector."""

    if hypotheses < 1:
        raise ValueError("hypotheses must be positive")
    if len(sector_degrees) != 2:
        raise ValueError("sector_degrees must contain two endpoints")
    start, end = map(float, sector_degrees)
    if start == end:
        raise ValueError("operator sector must have nonzero width")
    width = (end - start) / hypotheses
    return tuple(start + (index + 0.5) * width for index in range(hypotheses))


def canonical_layout_frame(
    transmitter: Tensor,
    receivers: Tensor,
    link_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build a translation- and rotation-equivariant frame for active links.

    The frame origin is midway between the transmitter and active-receiver
    centroid. Its scale is the RMS active baseline length. The first axis
    points from the transmitter to the active-receiver centroid.
    """

    if transmitter.shape != (2,):
        raise ValueError("transmitter must have shape [2]")
    if receivers.ndim != 3 or receivers.shape[-1] != 2:
        raise ValueError("receivers must have shape [batch, links, 2]")
    if link_mask.shape != receivers.shape[:2]:
        raise ValueError("link_mask must have shape [batch, links]")
    active = link_mask.to(receivers).unsqueeze(-1)
    count = active.sum(dim=1).clamp_min(1.0)
    transmitter_batch = transmitter.to(receivers).view(1, 2).expand(
        receivers.shape[0], -1
    )
    receiver_mean = (receivers * active).sum(dim=1) / count
    center = 0.5 * (transmitter_batch + receiver_mean)

    baselines = receivers - transmitter_batch.unsqueeze(1)
    scale = torch.sqrt(
        (baselines.square().sum(dim=-1, keepdim=True) * active).sum(dim=1)
        / count
    ).clamp_min(1e-6)

    first_axis = receiver_mean - transmitter_batch
    first_axis_norm = first_axis.norm(dim=-1, keepdim=True)
    if bool((first_axis_norm <= 1e-6).any().item()):
        raise RuntimeError(
            "canonical layout frame is undefined when the active receiver "
            "centroid equals the transmitter"
        )
    first_axis = first_axis / first_axis_norm
    second_axis = torch.stack((-first_axis[:, 1], first_axis[:, 0]), dim=-1)
    basis = torch.stack((first_axis, second_axis), dim=-1)

    local_receivers = torch.einsum(
        "bnw,bwl->bnl", receivers - center.unsqueeze(1), basis
    )
    local_receivers = local_receivers / scale.unsqueeze(1)
    return center, scale, basis, local_receivers


class DualBranchLinkEncoder(nn.Module):
    """Encode each radio link with independent AP and DFS ResNet-18 branches."""

    output_dim = 512

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.fusion = nn.Linear(1024, self.output_dim)
        self.ap_backbone = _resnet18(1, pretrained)
        self.dfs_backbone = _resnet18(1, pretrained)

    def forward(self, ap: Tensor, dfs: Tensor) -> Tensor:
        if ap.ndim != 4 or dfs.ndim != 4:
            raise ValueError("AP and DFS must have shape [batch, links, height, width]")
        if ap.shape[:2] != dfs.shape[:2]:
            raise ValueError("AP and DFS batch/link dimensions must match")
        batch, links = ap.shape[:2]
        ap_features = self.ap_backbone(ap.reshape(batch * links, 1, *ap.shape[-2:]))
        dfs_features = self.dfs_backbone(
            dfs.reshape(batch * links, 1, *dfs.shape[-2:])
        )
        fused = self.fusion(torch.cat((ap_features, dfs_features), dim=-1))
        return fused.reshape(batch, links, self.output_dim)


class CanonicalOperatorGenerator(nn.Module):
    """Generate position/orientation hypotheses in the active-layout frame."""

    def __init__(
        self,
        feature_dim: int,
        hypotheses: int,
        sector_degrees: Sequence[float],
        coordinate_encoding_scale: float,
    ) -> None:
        super().__init__()
        self.hypotheses = int(hypotheses)
        self.coordinate_encoding_scale = float(coordinate_encoding_scale)
        anchors = anchor_degrees(self.hypotheses, sector_degrees)
        self.register_buffer(
            "anchor_angles",
            torch.deg2rad(torch.tensor(anchors, dtype=torch.float32)),
        )
        set_dim = 192
        self.link_set_encoder = nn.Sequential(
            nn.Linear(int(feature_dim) + 2, set_dim),
            nn.GELU(),
            nn.Linear(set_dim, set_dim),
            nn.GELU(),
        )
        self.global_angle_head = nn.Sequential(
            nn.Linear(set_dim, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.local_angle_head = nn.Sequential(
            nn.Linear(set_dim + 2, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.common_position_head = nn.Sequential(
            nn.Linear(set_dim, 64), nn.GELU(), nn.Linear(64, 2)
        )
        for head in (
            self.global_angle_head,
            self.local_angle_head,
            self.common_position_head,
        ):
            output = head[-1]
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        self.global_angle_residual_scale = math.pi
        self.local_angle_residual_scale = math.pi

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor, dim: int) -> Tensor:
        weights = mask.to(values)
        while weights.ndim < values.ndim:
            weights = weights.unsqueeze(-1)
        return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)

    def forward(
        self,
        link_features: Tensor,
        transmitter: Tensor,
        receivers: Tensor,
        link_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        center, scale, basis, local_receivers = canonical_layout_frame(
            transmitter, receivers, link_mask
        )
        geometry_tokens = local_receivers / max(self.coordinate_encoding_scale, 1e-6)
        encoded_links = self.link_set_encoder(
            torch.cat((link_features, geometry_tokens), dim=-1)
        )
        context = self._masked_mean(encoded_links, link_mask, dim=1)

        anchors = self.anchor_angles.to(context)
        anchor_code = torch.stack((anchors.cos(), anchors.sin()), dim=-1)
        anchor_code = anchor_code.unsqueeze(0).expand(context.shape[0], -1, -1)
        hypothesis_input = torch.cat(
            (
                context.unsqueeze(1).expand(-1, self.hypotheses, -1),
                anchor_code,
            ),
            dim=-1,
        )
        global_delta = self.global_angle_residual_scale * torch.tanh(
            self.global_angle_head(context)
        )
        local_delta = self.local_angle_residual_scale * torch.tanh(
            self.local_angle_head(hypothesis_input).squeeze(-1)
        )
        local_angles = anchors.unsqueeze(0) + global_delta + local_delta
        local_orientations = torch.stack(
            (local_angles.cos(), local_angles.sin()), dim=-1
        )
        orientations = torch.einsum("bwl,bhl->bhw", basis, local_orientations)

        local_position = torch.tanh(self.common_position_head(context))
        world_offset = scale * torch.einsum("bwl,bl->bw", basis, local_position)
        shared_position = center + world_offset
        positions = shared_position.unsqueeze(1).expand(-1, self.hypotheses, -1)
        return positions, orientations, local_angles, center, scale, basis


class HardHarmonicStage2(nn.Module):
    """Apply coordinate-mandatory harmonic bilinear conditioning.

    For every hypothesis and link,

        z = qx E1(f) + qy E2(f) + (qx^2-qy^2) E3(f) + 2 qx qy E4(f).

    There is no coordinate-free residual path and no constant harmonic.
    """

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.feature_dim, 256, bias=False),
                    nn.GELU(),
                    nn.Linear(256, 192, bias=False),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )

    def forward(self, signal: Tensor, projection: Tensor) -> Tensor:
        if signal.shape[-1] != self.feature_dim:
            raise ValueError("unexpected signal feature dimension")
        if projection.shape[:-1] != signal.shape[:-1] or projection.shape[-1] != 2:
            raise ValueError("projection must align with signal and end in two values")
        qx, qy = projection.unbind(dim=-1)
        harmonics = torch.stack(
            (qx, qy, qx.square() - qy.square(), 2.0 * qx * qy), dim=-1
        )
        branches = torch.stack([branch(signal) for branch in self.branches], dim=-2)
        return torch.sum(harmonics.unsqueeze(-1) * branches, dim=-2)


def decode_carrier_split(raw: Tensor, max_speed_m_s: float) -> dict[str, Tensor]:
    """Decode activity and an exchangeable two-support velocity measure."""

    if raw.shape[-1] != 6:
        raise ValueError("carrier-split decoder requires six values per time step")
    activity = torch.sigmoid(raw[..., 0:1])
    carrier = max_speed_m_s * torch.tanh(raw[..., 1:3])
    split = max_speed_m_s * torch.tanh(raw[..., 3:5])
    balance = 0.05 + 0.90 * torch.sigmoid(raw[..., 5:6])
    first = carrier + (1.0 - balance) * split
    second = carrier - balance * split
    largest = torch.maximum(
        first.abs().amax(dim=-1, keepdim=True),
        second.abs().amax(dim=-1, keepdim=True),
    )
    contraction = torch.clamp(max_speed_m_s / largest.clamp_min(1e-6), max=1.0)
    carrier = carrier * contraction
    split = split * contraction
    first = carrier + (1.0 - balance) * split
    second = carrier - balance * split
    return {
        "activity": activity,
        "carrier": carrier,
        "split": split,
        "balance": balance,
        "weights": torch.cat((balance, 1.0 - balance), dim=-1),
        "velocities": torch.stack((first, second), dim=-2),
    }


def carrier_split_central_moments(
    activity: Tensor,
    carrier: Tensor,
    split: Tensor,
    balance: Tensor,
    max_speed_m_s: float,
) -> Tensor:
    """Return the support-exchange-invariant central-moment chart."""

    carrier = carrier / max_speed_m_s
    split = split / max_speed_m_s
    x, y = split.unbind(dim=-1)
    rho = balance.squeeze(-1)
    variance_scale = rho * (1.0 - rho)
    skew_scale = variance_scale * (1.0 - 2.0 * rho)
    covariance = torch.stack(
        (
            variance_scale * x.square(),
            variance_scale * x * y,
            variance_scale * y.square(),
        ),
        dim=-1,
    )
    third = torch.stack(
        (
            skew_scale * x.pow(3),
            skew_scale * x.square() * y,
            skew_scale * x * y.square(),
            skew_scale * y.pow(3),
        ),
        dim=-1,
    )
    physical = torch.cat(
        (activity, activity * carrier, activity * covariance, activity * third),
        dim=-1,
    )
    return torch.cat((physical, activity.new_zeros(*activity.shape[:-1], 2)), dim=-1)


def central_moments_from_supports(
    activity: Tensor,
    weights: Tensor,
    velocities: Tensor,
    max_speed_m_s: float,
) -> Tensor:
    """Compute the same chart directly from an unordered two-support measure."""

    normalized = velocities / max_speed_m_s
    mean = torch.sum(weights[..., :, None] * normalized, dim=-2)
    centered = normalized - mean[..., None, :]
    x, y = centered.unbind(dim=-1)
    covariance = torch.stack(
        (
            torch.sum(weights * x.square(), dim=-1),
            torch.sum(weights * x * y, dim=-1),
            torch.sum(weights * y.square(), dim=-1),
        ),
        dim=-1,
    )
    third = torch.stack(
        (
            torch.sum(weights * x.pow(3), dim=-1),
            torch.sum(weights * x.square() * y, dim=-1),
            torch.sum(weights * x * y.square(), dim=-1),
            torch.sum(weights * y.pow(3), dim=-1),
        ),
        dim=-1,
    )
    physical = torch.cat(
        (activity, activity * mean, activity * covariance, activity * third),
        dim=-1,
    )
    return torch.cat((physical, activity.new_zeros(*activity.shape[:-1], 2)), dim=-1)


@dataclass
class M8Output:
    log_probs: Tensor
    hypothesis_logits: Tensor
    hypothesis_weights: Tensor
    operator_positions: Tensor
    operator_orientations: Tensor
    projection_vectors: Tensor
    activity: Tensor
    support_weights: Tensor
    support_velocities: Tensor
    moment_chart: Tensor


class M8Widar(nn.Module):
    """M8 with canonical operator anchors and hard harmonic conditioning."""

    def __init__(
        self,
        num_classes: int = 6,
        pretrained: bool = True,
        num_hypotheses: int = 4,
        operator_sector_degrees: Sequence[float] = (-45.0, 135.0),
        motion_steps: int = 28,
        max_speed_m_s: float = 2.5,
        carrier_frequency_hz: float = 5.825e9,
        position_bounds: Sequence[Sequence[float]] = ((-2.25, 0.25), (-2.25, 0.25)),
        receiver_coordinates: Mapping[int, Sequence[float]] | None = None,
        transmitter_coordinate: Sequence[float] = (0.0, 0.0),
    ) -> None:
        super().__init__()
        receiver_coordinates = receiver_coordinates or {
            1: (-0.5, 0.5),
            2: (-1.4, 0.5),
            3: (-2.0, 0.0),
            4: (0.5, -0.5),
            5: (0.5, -1.4),
            6: (0.0, -2.0),
        }
        self.num_classes = int(num_classes)
        self.num_hypotheses = int(num_hypotheses)
        self.motion_steps = int(motion_steps)
        self.max_speed_m_s = float(max_speed_m_s)
        self.wavelength_m = SPEED_OF_LIGHT_M_S / float(carrier_frequency_hz)

        bounds = torch.as_tensor(position_bounds, dtype=torch.float32)
        if bounds.shape != (2, 2) or torch.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("position_bounds must have shape [2,2] with increasing limits")
        position_half_range = (bounds[:, 1] - bounds[:, 0]) / 2.0
        self.register_buffer("transmitter_coordinate", torch.as_tensor(transmitter_coordinate, dtype=torch.float32))
        maximum_pair = max(int(key) for key in receiver_coordinates)
        table = torch.full((maximum_pair + 1, 2), float("nan"), dtype=torch.float32)
        for pair, coordinate in receiver_coordinates.items():
            table[int(pair)] = torch.as_tensor(coordinate, dtype=torch.float32)
        self.register_buffer("receiver_coordinates", table)

        self.link_encoder = DualBranchLinkEncoder(pretrained=pretrained)
        self.operator_generator = CanonicalOperatorGenerator(
            feature_dim=self.link_encoder.output_dim,
            hypotheses=self.num_hypotheses,
            sector_degrees=operator_sector_degrees,
            coordinate_encoding_scale=float(position_half_range.max()),
        )
        self.motion_link_encoder = HardHarmonicStage2(self.link_encoder.output_dim)
        self.motion_decoder = nn.Sequential(
            nn.Linear(192, 384),
            nn.GELU(),
            nn.Linear(384, self.motion_steps * 6),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.motion_steps * 12),
            nn.Linear(self.motion_steps * 12, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, self.num_classes),
        )

    @classmethod
    def from_config(cls, config: Mapping) -> "M8Widar":
        model = dict(config["model"])
        model["receiver_coordinates"] = {
            int(key): value for key, value in model["receiver_coordinates"].items()
        }
        return cls(**model)

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor, dim: int) -> Tensor:
        weights = mask.to(values)
        while weights.ndim < values.ndim:
            weights = weights.unsqueeze(-1)
        return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)

    def _receivers(self, pair_ids: Tensor) -> Tensor:
        if pair_ids.min() < 1 or pair_ids.max() >= self.receiver_coordinates.shape[0]:
            raise ValueError("pair_ids contain an unknown receiver index")
        receivers = self.receiver_coordinates[pair_ids]
        if not torch.isfinite(receivers).all():
            raise ValueError("pair_ids reference a receiver without coordinates")
        return receivers

    def _projection_vectors(
        self, positions: Tensor, orientations: Tensor, receivers: Tensor
    ) -> Tensor:
        human = positions.unsqueeze(2)
        transmitter = self.transmitter_coordinate.view(1, 1, 1, 2)
        tx_direction = F.normalize(human - transmitter, dim=-1, eps=1e-6)
        rx_direction = F.normalize(human - receivers.unsqueeze(1), dim=-1, eps=1e-6)
        world = -(tx_direction + rx_direction) / self.wavelength_m
        cosine = orientations[..., 0].unsqueeze(2)
        sine = orientations[..., 1].unsqueeze(2)
        body_x = cosine * world[..., 0] + sine * world[..., 1]
        body_y = -sine * world[..., 0] + cosine * world[..., 1]
        return torch.stack((body_x, body_y), dim=-1) * (self.wavelength_m / 2.0)

    def encode_links(self, ap: Tensor, dfs: Tensor) -> Tensor:
        return self.link_encoder(ap, dfs)

    def forward_from_features(
        self,
        link_features: Tensor,
        pair_ids: Tensor,
        link_mask: Tensor | None = None,
    ) -> M8Output:
        batch, links, feature_dim = link_features.shape
        if feature_dim != self.link_encoder.output_dim or pair_ids.shape != (batch, links):
            raise ValueError("link features and pair_ids have inconsistent shapes")
        if link_mask is None:
            link_mask = torch.ones((batch, links), device=link_features.device)
        if link_mask.shape != (batch, links) or bool((link_mask.sum(dim=1) == 0).any()):
            raise ValueError("every sample must retain at least one link")

        receivers = self._receivers(pair_ids)
        positions, orientations, _angles, _center, _scale, _basis = (
            self.operator_generator(
                link_features,
                self.transmitter_coordinate,
                receivers,
                link_mask,
            )
        )
        projection = self._projection_vectors(positions, orientations, receivers)
        expanded_features = link_features[:, None].expand(
            -1, self.num_hypotheses, -1, -1
        )
        conditioned = self.motion_link_encoder(expanded_features, projection)
        motion_state = self._masked_mean(conditioned, link_mask[:, None, :], dim=2)
        raw_motion = self.motion_decoder(motion_state).reshape(
            batch, self.num_hypotheses, self.motion_steps, 6
        )
        measure = decode_carrier_split(raw_motion, self.max_speed_m_s)
        chart = carrier_split_central_moments(
            measure["activity"],
            measure["carrier"],
            measure["split"],
            measure["balance"],
            self.max_speed_m_s,
        )
        hypothesis_logits = self.classifier(chart.flatten(start_dim=2))

        log_weights = hypothesis_logits.new_full(
            (batch, self.num_hypotheses), -math.log(float(self.num_hypotheses))
        )
        hypothesis_weights = log_weights.exp()
        log_probs = torch.logsumexp(
            log_weights.unsqueeze(-1) + torch.log_softmax(hypothesis_logits, dim=-1),
            dim=1,
        )
        return M8Output(
            log_probs=log_probs,
            hypothesis_logits=hypothesis_logits,
            hypothesis_weights=hypothesis_weights,
            operator_positions=positions,
            operator_orientations=orientations,
            projection_vectors=projection,
            activity=measure["activity"],
            support_weights=measure["weights"],
            support_velocities=measure["velocities"],
            moment_chart=chart,
        )

    def forward(
        self,
        ap: Tensor,
        dfs: Tensor,
        pair_ids: Tensor,
        link_mask: Tensor | None = None,
    ) -> M8Output:
        return self.forward_from_features(
            self.encode_links(ap, dfs), pair_ids, link_mask
        )

    def forward_with_single_link_views(
        self, ap: Tensor, dfs: Tensor, pair_ids: Tensor
    ) -> tuple[M8Output, list[M8Output]]:
        """Evaluate the full observation and one view retaining each link."""

        features = self.encode_links(ap, dfs)
        full = self.forward_from_features(features, pair_ids)
        batch, links = pair_ids.shape
        if links < 2:
            raise ValueError("single-link-view training requires at least two links")
        views = []
        for retained in range(links):
            mask = torch.zeros((batch, links), device=features.device)
            mask[:, retained] = 1.0
            views.append(self.forward_from_features(features, pair_ids, mask))
        return full, views
