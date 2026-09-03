"""Configuration loading and validation for M8-Widar."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 2026,
    "output_dir": "outputs/run",
    "data": {
        "mat_variable": "csiadata",
        "gestures": [1, 2, 3, 4, 5, 6],
        "train_layouts": [[1, 2], [2, 3]],
        "test_layouts": [[2, 5]],
    },
    "model": {
        "num_classes": 6,
        "pretrained": True,
        "num_hypotheses": 4,
        "operator_sector_degrees": [-45.0, 135.0],
        "motion_steps": 28,
        "max_speed_m_s": 2.5,
        "carrier_frequency_hz": 5.825e9,
        "position_bounds": [[-2.25, 0.25], [-2.25, 0.25]],
        "receiver_coordinates": {
            1: [-0.5, 0.5],
            2: [-1.4, 0.5],
            3: [-2.0, 0.0],
            4: [0.5, -0.5],
            5: [0.5, -1.4],
            6: [0.0, -2.0],
        },
        "transmitter_coordinate": [0.0, 0.0],
    },
    "training": {
        "batch_size": 32,
        "max_steps": 13520,
        "report_steps": [12168, 12506, 12844, 13182, 13520],
        "learning_rate": 1.0e-4,
        "weight_decay": 1.0e-4,
        "lr_milestones_steps": [3380, 8450],
        "lr_gamma": 0.1,
        "loo_weight": 0.35,
        "loo_temperature": 0.2,
        "train_num_workers": 16,
        "eval_num_workers": 6,
        "prefetch_factor": 2,
    },
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _validate(config: dict[str, Any]) -> None:
    data = config["data"]
    model = config["model"]
    training = config["training"]
    if not data.get("root"):
        raise ValueError("data.root must point to the precomputed Widar directory")
    if int(model["num_hypotheses"]) < 1:
        raise ValueError("model.num_hypotheses must be positive")
    sector = model["operator_sector_degrees"]
    if len(sector) != 2 or float(sector[0]) == float(sector[1]):
        raise ValueError("model.operator_sector_degrees must contain two distinct endpoints")
    if int(model["motion_steps"]) < 1:
        raise ValueError("model.motion_steps must be positive")
    if len(model["position_bounds"]) != 2:
        raise ValueError("model.position_bounds must contain x and y bounds")
    if float(training["loo_weight"]) <= 0:
        raise ValueError("training.loo_weight must be positive")
    if float(training["loo_temperature"]) <= 0:
        raise ValueError("training.loo_temperature must be positive")
    if int(training["max_steps"]) < 1:
        raise ValueError("training.max_steps must be positive")
    if len(training["report_steps"]) != 5:
        raise ValueError("training.report_steps must contain five entries")
    for name in ("train_layouts", "test_layouts"):
        if not data[name] or any(len(layout) < 2 for layout in data[name]):
            raise ValueError(f"data.{name} must contain layouts with at least two links")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML, apply the selected defaults, and validate the result."""

    with Path(path).open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    config = _merge(DEFAULT_CONFIG, user_config)
    _validate(config)
    return config
