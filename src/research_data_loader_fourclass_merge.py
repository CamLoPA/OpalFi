"""Config-gated four-class equivalence loader with class-balanced batches.

This module is used only through isolated diagnostic trainer wrappers.  It
never replaces the canonical research loader.
"""

from __future__ import annotations

import math
import random

from torch.utils.data import DataLoader, Sampler

from . import research_data_loader as _base


class EquivalenceBalancedBatchSampler(Sampler[list[int]]):
    """Emit equal counts from each merged class without changing epoch steps."""

    def __init__(self, dataset, *, batch_size: int, num_classes: int, seed: int) -> None:
        self.batch_size = int(batch_size)
        self.num_classes = int(num_classes)
        if self.batch_size % self.num_classes:
            raise ValueError("batch_size must be divisible by merged class count")
        self.per_class = self.batch_size // self.num_classes
        self.steps = math.ceil(len(dataset) / self.batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.groups = {label: [] for label in range(self.num_classes)}
        for index in range(len(dataset)):
            sample_key, _ = dataset._resolve_sample(index)
            gesture = int(sample_key[1])
            label = int(dataset.gesture_map[gesture])
            self.groups[label].append(index)
        if any(not indices for indices in self.groups.values()):
            raise ValueError(f"empty merged class in training data: {self.groups}")

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        pools = {label: list(indices) for label, indices in self.groups.items()}
        for pool in pools.values():
            rng.shuffle(pool)
        offsets = {label: 0 for label in pools}
        for _ in range(self.steps):
            batch = []
            for label in range(self.num_classes):
                for _ in range(self.per_class):
                    if offsets[label] >= len(pools[label]):
                        rng.shuffle(pools[label])
                        offsets[label] = 0
                    batch.append(pools[label][offsets[label]])
                    offsets[label] += 1
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return self.steps


def _resolve_groups(config: dict) -> tuple[list[list[int]], dict[int, int]]:
    groups = [[int(value) for value in group] for group in config.get("gesture_equivalence_groups", [])]
    if groups != [[1, 3], [5], [8, 12], [11]]:
        raise ValueError(f"unexpected equivalence groups: {groups}")
    flattened = [gesture for group in groups for gesture in group]
    if sorted(flattened) != sorted(int(value) for value in config.get("gesture_list", [])):
        raise ValueError("equivalence groups do not exactly cover gesture_list")
    mapping = {gesture: label for label, group in enumerate(groups) for gesture in group}
    return groups, mapping


def _apply_mapping(dataset, mapping: dict[int, int]) -> None:
    dataset.gesture_map = dict(mapping)


def create_research_dataloaders(config_path: str, overrides: dict | None = None):
    train, source_val, test, config = _base.create_research_dataloaders(config_path, overrides)
    groups, mapping = _resolve_groups(config)
    _apply_mapping(train.dataset, mapping)
    _apply_mapping(test.dataset, mapping)
    if source_val is not None:
        _apply_mapping(source_val.dataset, mapping)
    config["num_classes"] = len(groups)
    config["resolved_class_groups"] = groups
    config["equivalence_sampling"] = "equal_classes_equal_original_subtypes_by_shuffle_cycle"
    num_workers = int(config.get("train_num_workers", config.get("num_workers", 4)))
    kwargs = {
        "batch_sampler": EquivalenceBalancedBatchSampler(
            train.dataset,
            batch_size=int(config.get("batch_size", 32)),
            num_classes=len(groups),
            seed=int(config.get("seed", 42)),
        ),
        "num_workers": num_workers,
        "pin_memory": True,
        "collate_fn": _base._collate_for_config(config, config.get("data_input_mode", "precomputed_ratio_dfs")),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
    balanced_train = DataLoader(train.dataset, **kwargs)
    return balanced_train, source_val, test, config


def create_additional_research_test_loaders(config: dict) -> dict:
    loaders = _base.create_additional_research_test_loaders(config)
    _, mapping = _resolve_groups(config)
    for loader in loaders.values():
        _apply_mapping(loader.dataset, mapping)
    return loaders

