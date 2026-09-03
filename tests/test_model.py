from __future__ import annotations

import math
from types import MethodType

import pytest
import torch

from m8_widar.losses import m8_training_loss
from m8_widar.model import (
    HardHarmonicStage2,
    M8Widar,
    anchor_degrees,
    canonical_layout_frame,
    carrier_split_central_moments,
    central_moments_from_supports,
    decode_carrier_split,
)


def _small_model(hypotheses: int = 4) -> M8Widar:
    return M8Widar(
        num_classes=6,
        pretrained=False,
        num_hypotheses=hypotheses,
        motion_steps=4,
    )


def test_selected_widar_anchors() -> None:
    assert anchor_degrees(4, (-45.0, 135.0)) == (
        -22.5,
        22.5,
        67.5,
        112.5,
    )


def test_canonical_frame_is_rigid_motion_equivariant() -> None:
    transmitter = torch.tensor([0.2, -0.3])
    receivers = torch.tensor([[[-1.4, 0.5], [0.9, 1.7], [2.1, -0.4]]])
    mask = torch.ones(1, 3)
    center, scale, basis, local = canonical_layout_frame(
        transmitter, receivers, mask
    )

    angle = 0.73
    rotation = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    translation = torch.tensor([1.3, -0.8])
    moved_transmitter = rotation @ transmitter + translation
    moved_receivers = (
        torch.einsum("ij,bnj->bni", rotation, receivers) + translation
    )
    moved_center, moved_scale, moved_basis, moved_local = canonical_layout_frame(
        moved_transmitter, moved_receivers, mask
    )

    torch.testing.assert_close(local, moved_local, atol=2e-6, rtol=0)
    torch.testing.assert_close(scale, moved_scale, atol=2e-6, rtol=0)
    torch.testing.assert_close(
        moved_center,
        torch.einsum("ij,bj->bi", rotation, center) + translation,
        atol=2e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        moved_basis,
        torch.einsum("ij,bjk->bik", rotation, basis),
        atol=2e-6,
        rtol=0,
    )


def test_canonical_frame_rejects_gauge_singularity() -> None:
    transmitter = torch.zeros(2)
    receivers = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])
    with pytest.raises(RuntimeError, match="undefined"):
        canonical_layout_frame(transmitter, receivers, torch.ones(1, 2))


def test_hard_stage2_has_no_coordinate_free_output() -> None:
    torch.manual_seed(4)
    stage = HardHarmonicStage2(8)
    signal = torch.randn(2, 3, 4, 8)
    projection = torch.zeros(2, 3, 4, 2)
    torch.testing.assert_close(stage(signal, projection), torch.zeros(2, 3, 4, 192))


def test_carrier_split_chart_is_support_exchange_invariant() -> None:
    torch.manual_seed(5)
    decoded = decode_carrier_split(torch.randn(2, 3, 4, 6), 2.5)
    direct = carrier_split_central_moments(
        decoded["activity"],
        decoded["carrier"],
        decoded["split"],
        decoded["balance"],
        2.5,
    )
    general = central_moments_from_supports(
        decoded["activity"], decoded["weights"], decoded["velocities"], 2.5
    )
    swapped = central_moments_from_supports(
        decoded["activity"],
        decoded["weights"].flip(-1),
        decoded["velocities"].flip(-2),
        2.5,
    )
    torch.testing.assert_close(direct, general, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(general, swapped, atol=2e-6, rtol=2e-5)


def test_forward_shapes_uniform_weights_and_single_link_views() -> None:
    torch.manual_seed(6)
    model = _small_model().eval()
    features = torch.randn(2, 3, 512)
    pair_ids = torch.tensor([[1, 2, 3], [2, 3, 5]])
    with torch.no_grad():
        full = model.forward_from_features(features, pair_ids)
        views = []
        for retained in range(3):
            mask = torch.zeros(2, 3)
            mask[:, retained] = 1.0
            views.append(model.forward_from_features(features, pair_ids, mask))
    assert full.log_probs.shape == (2, 6)
    assert full.hypothesis_logits.shape == (2, 4, 6)
    assert full.support_velocities.shape == (2, 4, 4, 2, 2)
    assert full.moment_chart.shape == (2, 4, 4, 12)
    assert len(views) == 3
    torch.testing.assert_close(full.log_probs.exp().sum(dim=-1), torch.ones(2))
    torch.testing.assert_close(
        full.hypothesis_weights, torch.full((2, 4), 0.25)
    )


def test_single_link_view_builder_retains_exactly_one_link() -> None:
    torch.manual_seed(61)
    model = _small_model().eval()
    fixed_features = torch.randn(2, 3, 512)
    model.encode_links = MethodType(
        lambda _self, _ap, _dfs: fixed_features, model
    )
    original = model.forward_from_features
    observed_masks: list[torch.Tensor | None] = []

    def capture(_self, features, pair_ids, link_mask=None):
        observed_masks.append(None if link_mask is None else link_mask.detach().clone())
        return original(features, pair_ids, link_mask)

    model.forward_from_features = MethodType(capture, model)
    ap = torch.empty(2, 3, 1, 1)
    dfs = torch.empty(2, 3, 1, 1)
    pair_ids = torch.tensor([[1, 2, 3], [2, 3, 5]])
    with torch.no_grad():
        full, views = model.forward_with_single_link_views(ap, dfs, pair_ids)
    assert full.log_probs.shape == (2, 6)
    assert len(views) == 3
    assert observed_masks[0] is None
    assert all(torch.equal(mask.sum(dim=1), torch.ones(2)) for mask in observed_masks[1:])


def test_full_encoder_accepts_widar_shapes() -> None:
    torch.manual_seed(62)
    model = M8Widar(
        num_classes=6,
        pretrained=False,
        num_hypotheses=1,
        motion_steps=2,
    ).eval()
    ap = torch.randn(1, 2, 60, 224)
    dfs = torch.randn(1, 2, 121, 224)
    pair_ids = torch.tensor([[1, 2]])
    with torch.no_grad():
        output = model(ap, dfs, pair_ids)
    assert output.log_probs.shape == (1, 6)
    assert torch.isfinite(output.log_probs).all()


def test_probability_marginalization_is_not_logit_averaging() -> None:
    torch.manual_seed(7)
    model = _small_model().eval()
    features = torch.randn(2, 2, 512)
    pair_ids = torch.tensor([[1, 2], [3, 5]])
    with torch.no_grad():
        output = model.forward_from_features(features, pair_ids)
    expected = torch.log(
        torch.softmax(output.hypothesis_logits, dim=-1).mean(dim=1)
    )
    torch.testing.assert_close(output.log_probs, expected, atol=2e-6, rtol=2e-5)


def test_joint_link_and_coordinate_permutation_invariance() -> None:
    torch.manual_seed(8)
    model = _small_model().eval()
    features = torch.randn(2, 3, 512)
    pair_ids = torch.tensor([[1, 2, 3], [2, 3, 5]])
    order = torch.tensor([2, 0, 1])
    with torch.no_grad():
        original = model.forward_from_features(features, pair_ids).log_probs
        permuted = model.forward_from_features(
            features[:, order], pair_ids[:, order]
        ).log_probs
    torch.testing.assert_close(original, permuted, atol=2e-6, rtol=2e-5)


def test_receiver_coordinates_change_generator_and_conditioning() -> None:
    torch.manual_seed(9)
    model = _small_model().eval()
    features = torch.randn(2, 2, 512)
    pair_ids = torch.tensor([[1, 3], [1, 3]])
    with torch.no_grad():
        original = model.forward_from_features(features, pair_ids)
        model.receiver_coordinates[3] += torch.tensor([0.4, -0.2])
        changed = model.forward_from_features(features, pair_ids)
    assert not torch.equal(original.operator_orientations, changed.operator_orientations)
    assert not torch.equal(original.projection_vectors, changed.projection_vectors)
    assert not torch.equal(original.log_probs, changed.log_probs)


def test_complete_objective_has_finite_gradients() -> None:
    torch.manual_seed(10)
    model = _small_model().train()
    features = torch.randn(2, 2, 512)
    pair_ids = torch.tensor([[1, 2], [2, 5]])
    labels = torch.tensor([0, 4])
    full = model.forward_from_features(features, pair_ids)
    views = []
    for retained in range(2):
        mask = torch.zeros(2, 2)
        mask[:, retained] = 1.0
        views.append(model.forward_from_features(features, pair_ids, mask))
    losses = m8_training_loss(full, views, labels)
    losses.total.backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
