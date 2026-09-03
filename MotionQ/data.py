"""Widar filename indexing and precomputed AP/DFS loading."""

from __future__ import annotations

import re
from glob import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


_MAT_NAME = re.compile(
    r"^(?P<user>\d+)-(?P<gesture>\d+)-(?P<location>\d+)-"
    r"(?P<orientation>\d+)-(?P<repetition>\d+)-(?P<pair>\d+)\.mat$"
)


@dataclass(frozen=True, order=True)
class WidarFileKey:
    user: int
    gesture: int
    location: int
    orientation: int
    repetition: int
    pair: int

    @property
    def event(self) -> tuple[int, int, int, int, int]:
        return (
            self.user,
            self.gesture,
            self.location,
            self.orientation,
            self.repetition,
        )


@dataclass(frozen=True)
class WidarSample:
    event: tuple[int, int, int, int, int]
    layout: tuple[int, ...]
    files: tuple[Path, ...]


def parse_widar_mat_name(path: str | Path) -> WidarFileKey:
    """Parse `user-gesture-location-orientation-repetition-pair.mat`."""

    name = Path(path).name
    match = _MAT_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"not a Widar precomputed filename: {name}")
    return WidarFileKey(**{key: int(value) for key, value in match.groupdict().items()})


def _minmax(array: np.ndarray) -> np.ndarray:
    lower = float(np.min(array))
    upper = float(np.max(array))
    if upper > lower:
        return (array - lower) / (upper - lower)
    return np.zeros_like(array)


def _split_accepts(key: WidarFileKey, split: Mapping[str, Sequence[int]]) -> bool:
    fields = {
        "users": key.user,
        "gestures": key.gesture,
        "locations": key.location,
        "orientations": key.orientation,
        "repetitions": key.repetition,
    }
    return all(value in set(split[name]) for name, value in fields.items())


class WidarMatDataset(Dataset):
    """Synchronized multi-link Widar events stored as MATLAB matrices."""

    def __init__(
        self,
        root: str | Path,
        split: Mapping[str, Sequence[int]],
        layouts: Iterable[Sequence[int]],
        gestures: Sequence[int],
        mat_variable: str = "csiadata",
    ) -> None:
        self.root = Path(root)
        self.mat_variable = mat_variable
        self.gesture_to_label = {gesture: index for index, gesture in enumerate(gestures)}
        layouts = [tuple(int(pair) for pair in layout) for layout in layouts]
        if not self.root.exists():
            raise FileNotFoundError(self.root)

        by_event: dict[tuple[int, int, int, int, int], dict[int, Path]] = {}
        # Preserve the filesystem discovery and insertion order used by the
        # formal Widar loader.  DataLoader shuffling is seeded downstream.
        for name in glob(str(self.root / "*.mat")):
            path = Path(name)
            try:
                key = parse_widar_mat_name(path)
            except ValueError:
                continue
            if key.gesture not in self.gesture_to_label or not _split_accepts(key, split):
                continue
            by_event.setdefault(key.event, {})[key.pair] = path

        samples: list[WidarSample] = []
        for event, pair_files in by_event.items():
            for layout in layouts:
                if all(pair in pair_files for pair in layout):
                    samples.append(
                        WidarSample(event, layout, tuple(pair_files[pair] for pair in layout))
                    )
        self.samples = samples
        if not self.samples:
            raise RuntimeError("no synchronized samples matched the requested split and layouts")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_link(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        try:
            payload = loadmat(path)
            if self.mat_variable not in payload:
                raise KeyError(f"{path} does not contain {self.mat_variable!r}")
            matrix = np.asarray(payload[self.mat_variable], dtype=np.float32)
        except NotImplementedError:
            try:
                import h5py
            except ImportError as exc:
                raise ImportError("MATLAB v7.3 files require h5py") from exc
            with h5py.File(path, "r") as handle:
                if self.mat_variable not in handle:
                    raise KeyError(f"{path} does not contain {self.mat_variable!r}")
                matrix = np.asarray(handle[self.mat_variable][()], dtype=np.float32)
            if matrix.ndim == 2:
                matrix = matrix.T
        if matrix.shape != (181, 224):
            raise ValueError(f"{path} has shape {matrix.shape}; expected (181, 224)")
        if not np.isfinite(matrix).all():
            matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)

        amplitude = _minmax(matrix[:30])
        phase = _minmax(matrix[30:60])
        ap = np.concatenate([amplitude, phase], axis=0)
        dfs = _minmax(matrix[60:181])
        return ap.astype(np.float32), dfs.astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        ap_links, dfs_links = zip(*(self._load_link(path) for path in sample.files))
        gesture = sample.event[1]
        return {
            "ap": torch.from_numpy(np.stack(ap_links)),
            "dfs": torch.from_numpy(np.stack(dfs_links)),
            "pair_ids": torch.tensor(sample.layout, dtype=torch.long),
            "label": torch.tensor(self.gesture_to_label[gesture], dtype=torch.long),
        }


def build_datasets(config: Mapping) -> tuple[WidarMatDataset, WidarMatDataset]:
    """Build train and test datasets from a complete experiment config."""

    data = config["data"]
    common = {
        "root": data["root"],
        "gestures": data["gestures"],
        "mat_variable": data.get("mat_variable", "csiadata"),
    }
    train = WidarMatDataset(
        split=data["train_split"], layouts=data["train_layouts"], **common
    )
    test = WidarMatDataset(
        split=data["test_split"], layouts=data["test_layouts"], **common
    )
    for name, dataset in (("train", train), ("test", test)):
        expected = data.get(f"expected_{name}_samples")
        if expected is not None and len(dataset) != int(expected):
            raise RuntimeError(f"{name} sample count is {len(dataset)}, expected {expected}")
    return train, test
