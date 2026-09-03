from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.io import savemat

from m8_widar.data import WidarMatDataset, parse_widar_mat_name


def _write(root, name: str, offset: float = 0.0) -> None:
    matrix = np.linspace(0.0, 1.0, 181 * 224, dtype=np.float32).reshape(181, 224)
    savemat(root / name, {"csiadata": matrix + offset})


def test_filename_parser() -> None:
    key = parse_widar_mat_name("10-6-5-1-3-25.mat")
    assert key.event == (10, 6, 5, 1, 3)
    assert key.pair == 25
    with pytest.raises(ValueError):
        parse_widar_mat_name("user10-6-5-1-3-r25.mat")


def test_dataset_synchronizes_layouts(tmp_path) -> None:
    for pair in (1, 2, 3):
        _write(tmp_path, f"1-1-1-1-1-{pair}.mat", offset=pair)
    _write(tmp_path, "1-1-1-1-2-1.mat")
    split = {
        "users": [1],
        "gestures": [1],
        "locations": [1],
        "orientations": [1],
        "repetitions": [1, 2],
    }
    dataset = WidarMatDataset(tmp_path, split, [[1, 2], [2, 3]], [1])
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["ap"].shape == (2, 60, 224)
    assert sample["dfs"].shape == (2, 121, 224)
    assert sample["pair_ids"].shape == (2,)
    assert sample["label"].item() == 0
    assert sample["ap"].dtype == torch.float32
    assert 0.0 <= sample["ap"].min() <= sample["ap"].max() <= 1.0


def test_dataset_rejects_wrong_matrix_shape(tmp_path) -> None:
    savemat(tmp_path / "1-1-1-1-1-1.mat", {"csiadata": np.zeros((180, 224))})
    savemat(tmp_path / "1-1-1-1-1-2.mat", {"csiadata": np.zeros((180, 224))})
    split = {
        "users": [1],
        "gestures": [1],
        "locations": [1],
        "orientations": [1],
        "repetitions": [1],
    }
    dataset = WidarMatDataset(tmp_path, split, [[1, 2]], [1])
    with pytest.raises(ValueError, match="expected"):
        _ = dataset[0]
