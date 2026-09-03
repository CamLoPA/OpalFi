from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import yaml

from MotionQ.model import HardHarmonicStage2, anchor_degrees, verify_frame_equivariance


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_training_and_model_core_are_exact_copies() -> None:
    record = json.loads((ROOT / "REPRODUCIBILITY.json").read_text(encoding="utf-8"))
    assert sha256(ROOT / "training.py") == record["training_core_sha256"]
    assert sha256(ROOT / "src" / "pom_model.py") == record["model_core_sha256"]
    assert sha256(ROOT / "src" / "research_data_loader.py") == record["data_loader_sha256"]


def test_public_configuration_is_the_final_h4_protocol() -> None:
    config = yaml.safe_load((ROOT / "configs" / "widar_w2_o1.yaml").read_text())
    assert config["pom_operator_particles"] == 4
    assert config["pom_crossfit_weight"] == 0.35
    assert config["target_report_start_step"] == 12168
    assert config["target_report_epochs"] == 5
    removed_compatibility_fields = {
        "pom_link_dropout_probability",
        "pom_operator_tail_weight",
        "pom_projection_loss_weight",
        "pom_use_projection_posterior",
        "pom_motion_semantic_fiber_dim",
        "pom_position_bounds",
        "pom_strict_loo",
        "pom_hybrid_loo",
        "pom_consensus_particles",
        "pom_factorized_particles",
        "pom_projection_atom_assimilation_mode",
        "pom_temporal_evidence_mode",
        "pom_stopped_flow_mode",
        "pom_m6_measure_dynamics_weight",
        "pom_m6_measure_dynamics_mode",
        "pom_projection_error_mode",
        "pom_diversity_loss_weight",
        "pom_crossfit_projection_weight",
        "pom_robust_rho",
        "lr_milestones",
        "epochs",
    }
    assert removed_compatibility_fields.isdisjoint(config)
    assert config["lr_milestones_steps"] == [3380, 8450]


def test_projection_posterior_switch_is_absent() -> None:
    sources = (
        ROOT / "training.py",
        ROOT / "src" / "pom_model.py",
        ROOT / "MotionQ" / "model.py",
    )
    removed_name = "use_" + "projection_posterior"
    removed_key = "pom_" + removed_name
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert removed_name not in text
        assert removed_key not in text


def test_removed_auxiliary_losses_are_absent() -> None:
    sources = (ROOT / "training.py", ROOT / "src" / "pom_model.py")
    removed_names = (
        "diversity" + "_loss",
        "crossfit" + "_projection_weight",
    )
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for name in removed_names:
            assert name not in text


def test_widar_h4_anchor_centers() -> None:
    assert anchor_degrees(4, (-45.0, 135.0)) == (-22.5, 22.5, 67.5, 112.5)


def test_canonical_frame_equivariance() -> None:
    verify_frame_equivariance()


def test_hard_stage2_has_no_coordinate_free_path() -> None:
    layer = HardHarmonicStage2(7)
    signal = torch.randn(2, 4, 3, 7)
    zero_projection = torch.zeros(2, 4, 3, 2)
    output = layer(torch.cat((signal, zero_projection), dim=-1))
    assert torch.count_nonzero(output) == 0


def test_public_tree_does_not_use_old_package_name() -> None:
    old_name = "m8" + "_widar"
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".py", ".md", ".toml", ".yaml", ".json"}:
            assert old_name not in path.read_text(encoding="utf-8", errors="ignore").lower()
