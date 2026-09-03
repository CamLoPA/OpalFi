#!/usr/bin/env python3
"""MotionQ operator generator, hard geometry conditioning, and LOO policy.

This module contains only the selected architecture: canonical active-layout
operator hypotheses, fixed-uniform probability marginalization, hard harmonic
Stage 2 without a coordinate-free signal path, and single-retained-link LOO.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def anchor_degrees(hypotheses: int, sector: tuple[float, float]) -> tuple[float, ...]:
    require(hypotheses > 0, "H must be positive")
    start, end = map(float, sector)
    width = (end - start) / hypotheses
    return tuple(start + (index + 0.5) * width for index in range(hypotheses))


def canonical_layout_frame(
    tx: torch.Tensor,
    rx: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return active-layout center, scale, basis, and canonical Rx tokens."""

    require(tx.shape == (2,), "Tx coordinate shape drift")
    require(rx.ndim == 3 and rx.shape[-1] == 2, "Rx coordinate shape drift")
    require(mask.shape == rx.shape[:2], "link mask shape drift")
    active = mask.to(rx).unsqueeze(-1)
    count = active.sum(dim=1).clamp_min(1.0)
    tx_batch = tx.to(rx).view(1, 2).expand(rx.shape[0], -1)
    rx_mean = (rx * active).sum(dim=1) / count
    center = 0.5 * (tx_batch + rx_mean)
    baseline = rx - tx_batch.unsqueeze(1)
    scale = torch.sqrt(
        (baseline.square().sum(dim=-1, keepdim=True) * active).sum(dim=1) / count
    ).clamp_min(1e-6)
    axis = rx_mean - tx_batch
    axis_norm = axis.norm(dim=-1, keepdim=True)
    require(not bool((axis_norm <= 1e-6).any().item()), "canonical-frame gauge ambiguity")
    e1 = axis / axis_norm
    e2 = torch.stack((-e1[:, 1], e1[:, 0]), dim=-1)
    basis = torch.stack((e1, e2), dim=-1)
    local_rx = torch.einsum("bnw,bwl->bnl", rx - center.unsqueeze(1), basis)
    local_rx = local_rx / scale.unsqueeze(1)
    return center, scale, basis, local_rx


def verify_frame_equivariance() -> None:
    tx = torch.tensor([0.2, -0.3])
    rx = torch.tensor([[[-1.4, 0.5], [0.9, 1.7], [2.1, -0.4]]])
    mask = torch.ones(1, 3)
    center, scale, basis, local = canonical_layout_frame(tx, rx, mask)
    angle = 0.73
    rotation = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    translation = torch.tensor([1.3, -0.8])
    tx_prime = rotation @ tx + translation
    rx_prime = torch.einsum("ij,bnj->bni", rotation, rx) + translation
    center_p, scale_p, basis_p, local_p = canonical_layout_frame(
        tx_prime, rx_prime, mask
    )
    require(torch.allclose(local, local_p, atol=2e-6), "canonical Rx invariance failed")
    require(torch.allclose(scale, scale_p, atol=2e-6), "canonical scale invariance failed")
    require(
        torch.allclose(
            center_p,
            torch.einsum("ij,bj->bi", rotation, center) + translation,
            atol=2e-6,
        ),
        "canonical center equivariance failed",
    )
    require(
        torch.allclose(basis_p, torch.einsum("ij,bjk->bik", rotation, basis), atol=2e-6),
        "canonical basis equivariance failed",
    )


def zero_last(module: nn.Sequential) -> None:
    layer = module[-1]
    require(isinstance(layer, nn.Linear), "head must end in Linear")
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class HardHarmonicStage2(nn.Module):
    """z_hi = sum_k phi_k(q_hi) E_k(f_i), with no free signal branch."""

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

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        require(value.shape[-1] == self.feature_dim + 2, "hard Stage 2 input drift")
        signal = value[..., : self.feature_dim]
        qx, qy = value[..., -2], value[..., -1]
        phi = torch.stack((qx, qy, qx.square() - qy.square(), 2.0 * qx * qy), dim=-1)
        branches = torch.stack([branch(signal) for branch in self.branches], dim=-2)
        return torch.sum(phi.unsqueeze(-1) * branches, dim=-2)


def install_model(
    trainer,
    root: Path,
    hypotheses: int = 3,
    sector: tuple[float, float] = (-45.0, 135.0),
) -> tuple[float, ...]:
    """Install MotionQ into the frozen trainer and return its anchor angles."""

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import src.pom_model as pom

    anchors = anchor_degrees(hypotheses, sector)
    base_model = pom.ContinuousPOMNet

    class MotionQNetwork(base_model):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            require(self.num_operator_particles == hypotheses, "hypothesis-count drift")
            require(not self.use_projection_posterior, "projection posterior must be off")
            del self.operator_regressor

            set_dim = 192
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
                zero_last(head)
            self.register_buffer(
                "operator_anchor_angles",
                torch.deg2rad(torch.tensor(anchors, dtype=torch.float32)),
                persistent=False,
            )
            self.global_angle_residual_scale = math.pi
            self.local_angle_residual_scale = math.pi
            established = self.motion_link_encoder[0]
            require(isinstance(established, nn.Linear), "unexpected motion encoder")
            self.motion_link_encoder = HardHarmonicStage2(int(established.in_features) - 2)

        def _continuous_particles(
            self,
            pair_features: torch.Tensor,
            rx_coords: torch.Tensor,
            link_mask: torch.Tensor,
            target_dfs: torch.Tensor | None = None,
        ):
            del target_dfs
            batch = pair_features.shape[0]
            center, scale, basis, local_rx = canonical_layout_frame(
                self.tx_coord, rx_coords, link_mask
            )
            operator_input = torch.cat(
                (pair_features, self._encode_rx_coordinates(local_rx)), dim=-1
            )
            context = self._masked_mean(self.link_set_encoder(operator_input), link_mask, dim=1)
            anchor = self.operator_anchor_angles.to(context)
            anchor_code = torch.stack((anchor.cos(), anchor.sin()), dim=-1)
            anchor_code = anchor_code.unsqueeze(0).expand(batch, -1, -1)
            hypothesis_input = torch.cat(
                (context.unsqueeze(1).expand(-1, hypotheses, -1), anchor_code), dim=-1
            )
            global_delta = self.global_angle_residual_scale * torch.tanh(
                self.global_angle_head(context)
            )
            local_delta = self.local_angle_residual_scale * torch.tanh(
                self.local_angle_head(hypothesis_input).squeeze(-1)
            )
            local_theta = anchor.unsqueeze(0) + global_delta + local_delta
            local_orientation = torch.stack((local_theta.cos(), local_theta.sin()), dim=-1)
            orientations = torch.einsum("bwl,bhl->bhw", basis, local_orientation)
            local_position = torch.tanh(self.common_position_head(context))
            shared_position = center + scale * torch.einsum("bwl,bl->bw", basis, local_position)
            positions = shared_position.unsqueeze(1).expand(-1, hypotheses, -1)
            return (
                positions,
                orientations,
                context.new_zeros((batch, hypotheses)),
                context.new_zeros(()),
            )

        def _marginalize(
            self,
            prior_logits: torch.Tensor,
            errors: torch.Tensor,
            particle_logits: torch.Tensor,
            **_kwargs: Any,
        ):
            del prior_logits, errors
            require(particle_logits.shape[1] == hypotheses, "marginalization H drift")
            log_weights = particle_logits.new_full(
                particle_logits.shape[:2], -math.log(float(hypotheses))
            )
            weights = log_weights.exp()
            particle_log_probs = torch.log_softmax(particle_logits, dim=-1)
            log_probs = torch.logsumexp(log_weights.unsqueeze(-1) + particle_log_probs, dim=1)
            evidence = particle_logits.new_zeros(particle_logits.shape[0])
            return weights, log_probs, evidence

    def build_model(config):
        return pom.pom_model_from_config(config, model_cls=MotionQNetwork)

    trainer.pom_model_from_config = build_model
    return anchors


def install_single_link_loo(trainer) -> None:
    """Every LOO fold retains one link; native smooth-worst reduction remains."""

    def fold_outputs(
        model,
        ap,
        dfs,
        pair_ids,
        projection_path_target=None,
        *,
        encoded_evidence=None,
        refresh_encoder_running_stats: bool = False,
        held_out_indices=None,
    ):
        links = int(pair_ids.shape[1])
        if links < 2:
            return []
        retained = range(links) if held_out_indices is None else (
            int(index) for index in held_out_indices
        )
        folds = []
        for index in retained:
            mask = torch.zeros(pair_ids.shape[0], links, device=pair_ids.device, dtype=ap.dtype)
            mask[:, index] = 1.0
            if encoded_evidence is None:
                output = model.forward_with_aux(
                    ap,
                    dfs,
                    pair_ids=pair_ids,
                    link_mask=mask,
                    evidence_mask=1.0 - mask,
                    robust_rho=0.0,
                    projection_path_target=projection_path_target,
                )
            else:
                if refresh_encoder_running_stats and model.training:
                    with torch.no_grad():
                        model.encode_pair_evidence(ap, dfs)
                pair_features, patch_evidence, reflected_pair_features = encoded_evidence
                output = model._forward_from_pair_features(
                    pair_features,
                    dfs,
                    pair_ids=pair_ids,
                    link_mask=mask,
                    evidence_mask=1.0 - mask,
                    robust_rho=0.0,
                    projection_path_target=projection_path_target,
                    x_ap=ap,
                    patch_evidence=patch_evidence,
                    reflected_pair_features=reflected_pair_features,
                )
            folds.append(output)
        return folds

    trainer.loo_fold_outputs = fold_outputs
