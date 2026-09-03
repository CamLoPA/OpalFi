from __future__ import annotations

from pathlib import Path

import torch
from torch.optim.lr_scheduler import MultiStepLR

from m8_widar.config import load_config


def test_example_config_has_selected_m8_settings() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "widar_w2_o1.yaml"
    config = load_config(path)
    assert config["model"]["num_hypotheses"] == 4
    assert config["model"]["operator_sector_degrees"] == [-45.0, 135.0]
    assert config["model"]["motion_steps"] == 28
    assert config["training"]["loo_weight"] == 0.35
    assert config["training"]["loo_temperature"] == 0.2
    assert config["training"]["max_steps"] == 13520
    assert config["training"]["lr_milestones_steps"] == [3380, 8450]
    assert config["training"]["report_steps"] == [12168, 12506, 12844, 13182, 13520]
    assert config["data"]["train_split"]["users"] == list(range(1, 10))
    assert config["data"]["test_split"]["users"] == list(range(10, 18))
    assert config["data"]["expected_train_samples"] == 10800
    assert config["data"]["expected_test_samples"] == 1200


def test_learning_rate_schedule() -> None:
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([parameter], lr=1.0e-4)
    scheduler = MultiStepLR(optimizer, milestones=[3, 7], gamma=0.1)
    rates = []
    for _step in range(1, 11):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:3] == [1.0e-4] * 3
    assert all(abs(rate - 1.0e-5) < 1e-12 for rate in rates[3:7])
    assert all(abs(rate - 1.0e-6) < 1e-12 for rate in rates[7:])
