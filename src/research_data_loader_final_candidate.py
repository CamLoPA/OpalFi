"""Three-way source-train/source-validation/target-test data loading."""

from __future__ import annotations

import logging
import os
import random
from collections import defaultdict

from torch.utils.data import DataLoader, Sampler

from .data_loader import (
    WidarDataset,
    amp_phase_collate_fn,
    custom_collate_fn,
    filter_files,
    load_config,
    precomputed_dual_collate_fn,
    precomputed_dual_path_collate_fn,
    precomputed_dual_metadata_collate_fn,
    raw_csi_collate_fn,
    setup_antenna_pairs_config,
    union_antenna_pairs,
)
from .precomputed_dfs import precomputed_dual_spatial, resolve_precomputed_branch


def _stratified_orientation_budget(dataset, per_orientation: int, seed: int) -> None:
    """Deterministically cap each source orientation without changing domains.

    This is a causal data-volume control, not a training sampler: it fixes the
    number of *unique* source events seen from every orientation.  Selection is
    stratified by gesture so an orientation-coverage experiment cannot gain or
    lose class balance merely because its source set has more directions.
    """
    budget = int(per_orientation)
    if budget <= 0:
        raise ValueError("train_samples_per_orientation must be positive")
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index in range(len(dataset.valid_sample_keys)):
        sample_key, _ = dataset._resolve_sample(index)
        _, gesture, _, orientation, _ = sample_key
        label = int(dataset.gesture_map[gesture])
        groups[(int(orientation), label)].append(index)
    orientations = sorted({key[0] for key in groups})
    labels = sorted({key[1] for key in groups})
    if not orientations or not labels:
        raise ValueError("orientation budget found no source samples")
    base, remainder = divmod(budget, len(labels))
    selected: list[int] = []
    for orientation in orientations:
        orientation_count = 0
        for rank, label in enumerate(labels):
            quota = base + int(rank < remainder)
            candidates = list(groups[(orientation, label)])
            if len(candidates) < quota:
                raise ValueError(
                    "orientation/gesture stratum is smaller than requested "
                    f"quota: orientation={orientation}, label={label}, "
                    f"available={len(candidates)}, requested={quota}"
                )
            rng = random.Random(int(seed) + 1009 * orientation + 9176 * label)
            selected.extend(rng.sample(candidates, quota))
            orientation_count += quota
        if orientation_count != budget:
            raise RuntimeError("orientation budget bookkeeping failed")
    dataset.valid_sample_keys = [
        dataset.valid_sample_keys[index] for index in sorted(selected)
    ]
    logging.info(
        "Applied stratified source orientation budget: %d orientations x %d "
        "unique samples = %d",
        len(orientations), budget, len(dataset.valid_sample_keys),
    )


def _collate_for_config(config: dict, data_input_mode: str):
    if data_input_mode == "raw_csi":
        return raw_csi_collate_fn
    branch = resolve_precomputed_branch(config)
    learnable_dfs = branch == "dfs" and config.get("dfs_pseudo_rgb_mode") == "learnable"
    if learnable_dfs:
        return amp_phase_collate_fn
    if precomputed_dual_spatial(config):
        if config.get("doppler_path_target_cache"):
            return precomputed_dual_path_collate_fn
        if config.get("return_domain_metadata", False):
            return precomputed_dual_metadata_collate_fn
        return precomputed_dual_collate_fn
    return custom_collate_fn


class EventLayoutBatchSampler(Sampler[list[int]]):
    """Sample several layouts of the exact same event next to each other.

    WidarDataset expands each physical event into one item per configured
    antenna layout.  Ordinary shuffling destroys that known orbit structure.
    This sampler preserves it without changing the dataset or deployment
    input: every consecutive ``views_per_event`` items are different layout
    projections of one synchronized gesture realization.
    """

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        views_per_event: int,
        seed: int,
    ) -> None:
        self.views_per_event = int(views_per_event)
        if self.views_per_event < 2:
            raise ValueError("views_per_event must be at least two")
        self.events_per_batch = int(batch_size) // self.views_per_event
        if self.events_per_batch < 1:
            raise ValueError("batch_size is smaller than views_per_event")
        groups: dict[tuple, list[int]] = {}
        for index, entry in enumerate(dataset.valid_sample_keys):
            if not (isinstance(entry, tuple) and len(entry) == 2):
                raise ValueError(
                    "EventLayoutBatchSampler requires antenna_layouts expansion"
                )
            sample_key, _ = entry
            groups.setdefault(tuple(sample_key), []).append(index)
        self.groups = [
            indices for indices in groups.values()
            if len(indices) >= self.views_per_event
        ]
        if not self.groups:
            raise ValueError("No event has enough layout views for orbit sampling")
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = list(range(len(self.groups)))
        rng.shuffle(order)
        for start in range(0, len(order), self.events_per_batch):
            event_indices = order[start : start + self.events_per_batch]
            if len(event_indices) < self.events_per_batch:
                break
            batch = []
            for event_index in event_indices:
                candidates = list(self.groups[event_index])
                rng.shuffle(candidates)
                batch.extend(candidates[: self.views_per_event])
            yield batch

    def __len__(self) -> int:
        return len(self.groups) // self.events_per_batch


class RepetitionPairBatchSampler(Sampler[list[int]]):
    """Keep independent repetitions of one physical condition adjacent.

    CSMI reliability calibration estimates report variance from repetitions
    sharing user, gesture, location, orientation and layout.  The repetitions
    are *not* treated as the same trajectory: adjacency is used only by a
    detached proper variance score.  Every usable item appears once per epoch,
    so enabling calibration does not silently reduce the data budget.
    """

    def __init__(self, dataset, *, batch_size: int, seed: int) -> None:
        if int(batch_size) % 2:
            raise ValueError("repetition-pair batching requires an even batch_size")
        self.pairs_per_batch = int(batch_size) // 2
        groups: dict[tuple, list[int]] = {}
        for index, entry in enumerate(dataset.valid_sample_keys):
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], tuple):
                sample_key, layout = entry
                condition = tuple(sample_key[:4]) + (tuple(layout),)
            else:
                sample_key = entry
                condition = tuple(sample_key[:4])
            groups.setdefault(condition, []).append(index)
        self.groups = [indices for indices in groups.values() if len(indices) >= 2]
        self.total_pairs = sum(len(indices) // 2 for indices in self.groups)
        if self.total_pairs < self.pairs_per_batch:
            raise ValueError("not enough repeated conditions for one calibrated batch")
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        pair_units = []
        for indices in self.groups:
            shuffled = list(indices)
            rng.shuffle(shuffled)
            pair_units.extend(
                [shuffled[start : start + 2] for start in range(0, len(shuffled) - 1, 2)]
            )
        rng.shuffle(pair_units)
        for start in range(0, len(pair_units), self.pairs_per_batch):
            units = pair_units[start : start + self.pairs_per_batch]
            if len(units) < self.pairs_per_batch:
                break
            yield [index for unit in units for index in unit]

    def __len__(self) -> int:
        return self.total_pairs // self.pairs_per_batch


class ConditionalRepetitionBatchSampler(Sampler[list[int]]):
    """Place complete repetition sets first, with fixed-size filler last.

    The OPQ intervention needs nuisance-matched candidates that differ only
    in repetition.  With five repetitions and the established batch size 32,
    every batch contains six complete five-way sets in positions ``[:30]``;
    the final two ordinary classification samples are deterministic fillers
    and are excluded from OPQ.  Batch size and optimizer-step budget therefore
    remain bit-for-bit compatible with the formal M6 protocol.
    """

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        group_size: int,
        seed: int,
    ) -> None:
        self.batch_size = int(batch_size)
        self.group_size = int(group_size)
        if self.group_size < 2:
            raise ValueError("conditional repetition group_size must be >=2")
        self.groups_per_batch = self.batch_size // self.group_size
        if self.groups_per_batch < 1:
            raise ValueError("batch_size is smaller than repetition group_size")
        self.anchor_count = self.groups_per_batch * self.group_size
        groups: dict[tuple, list[int]] = {}
        for index, entry in enumerate(dataset.valid_sample_keys):
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], tuple):
                sample_key, layout = entry
                condition = tuple(sample_key[:4]) + (tuple(layout),)
            else:
                sample_key = entry
                condition = tuple(sample_key[:4])
            groups.setdefault(condition, []).append(index)
        self.groups = [
            tuple(sorted(indices))
            for indices in groups.values()
            if len(indices) == self.group_size
        ]
        if len(self.groups) < self.groups_per_batch:
            raise ValueError("not enough complete repetition groups for one OPQ batch")
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = list(range(len(self.groups)))
        rng.shuffle(order)
        all_indices = [index for group in self.groups for index in group]
        for start in range(0, len(order), self.groups_per_batch):
            selected = order[start : start + self.groups_per_batch]
            if len(selected) < self.groups_per_batch:
                break
            batch = []
            for group_index in selected:
                # Keep the canonical repetition order.  Positive pairs use
                # the same row across retained-view and held-view branches.
                batch.extend(self.groups[group_index])
            filler_count = self.batch_size - len(batch)
            if filler_count:
                batch.extend(rng.sample(all_indices, filler_count))
            yield batch

    def __len__(self) -> int:
        return len(self.groups) // self.groups_per_batch


def _loader(dataset, config: dict, *, shuffle: bool, collate_fn):
    split_worker_key = "train_num_workers" if shuffle else "eval_num_workers"
    num_workers = int(config.get(split_worker_key, config.get("num_workers", 4)))
    batch_size = int(config.get("batch_size", 32))
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "collate_fn": collate_fn,
    }
    views_per_event = int(config.get("event_layout_views_per_event", 1))
    repeat_calibration = bool(
        config.get("cross_reynolds_repeat_calibration", False)
    )
    conditional_group_size = int(
        config.get("opq_conditional_repetition_group_size", 0)
    )
    if shuffle and conditional_group_size > 0:
        if repeat_calibration or views_per_event > 1:
            raise ValueError(
                "OPQ repetition batching is mutually exclusive with repeat "
                "calibration and event-layout orbit batching"
            )
        kwargs["batch_sampler"] = ConditionalRepetitionBatchSampler(
            dataset,
            batch_size=batch_size,
            group_size=conditional_group_size,
            seed=int(config.get("seed", 42)),
        )
    elif shuffle and repeat_calibration:
        if views_per_event > 1:
            raise ValueError(
                "repeat calibration and event-layout orbit batching cannot be enabled together"
            )
        kwargs["batch_sampler"] = RepetitionPairBatchSampler(
            dataset,
            batch_size=batch_size,
            seed=int(config.get("seed", 42)),
        )
    elif shuffle and views_per_event > 1:
        kwargs["batch_sampler"] = EventLayoutBatchSampler(
            dataset,
            batch_size=batch_size,
            views_per_event=views_per_event,
            seed=int(config.get("seed", 42)),
        )
    else:
        kwargs["batch_size"] = batch_size
        kwargs["shuffle"] = shuffle
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
    return DataLoader(dataset, **kwargs)


def create_research_dataloaders(config_path: str, overrides: dict | None = None):
    """Return train, source-val, target-test loaders and the resolved config.

    The target split is never used to select a checkpoint. A train layout list
    expands each source event into one item per layout, matching the baseline;
    fixed-step training controls the resulting optimization-budget difference.
    """
    config = load_config(config_path)
    if overrides:
        # Data-affecting command-line overrides (batching, event-orbit
        # sampling, seed) must be resolved before datasets/loaders are built.
        config.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
    source_validation_enabled = not bool(
        config.get("disable_source_validation", False)
    )
    if source_validation_enabled and "val_split" not in config:
        raise ValueError("Research configs must define a source-domain val_split.")

    mode = config.get("data_input_mode", "precomputed_ratio_dfs")
    train_layouts, test_pairs = setup_antenna_pairs_config(config)
    train_filter_pairs = union_antenna_pairs(train_layouts)
    data_path = (
        config["data_path"]
        if mode == "raw_csi"
        else config.get("precomputed_ratio_dfs_path")
    )
    if not data_path or not os.path.isdir(data_path):
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    gesture_list = config.get("gesture_list")
    train_files, train_gestures = filter_files(
        data_path, config["train_split"], train_filter_pairs, gesture_list
    )
    if source_validation_enabled:
        val_files, val_gestures = filter_files(
            data_path, config["val_split"], train_filter_pairs, gesture_list
        )
    else:
        val_files, val_gestures = [], set()
    test_files, test_gestures = filter_files(
        data_path, config["test_split"], test_pairs, gesture_list
    )
    found = set(train_gestures) | set(val_gestures) | set(test_gestures)
    final_gestures = sorted(gesture_list if gesture_list else found)
    final_gestures = [gesture for gesture in final_gestures if gesture in found]
    if not final_gestures:
        raise ValueError("No gestures found in the research splits.")
    gesture_map = {gesture: label for label, gesture in enumerate(final_gestures)}
    config["num_classes"] = len(final_gestures)
    config["resolved_gestures"] = final_gestures

    train_dataset = WidarDataset(
        train_files,
        config,
        gesture_map,
        mode,
        antenna_layouts=train_layouts,
        desynchronize_links=bool(config.get("train_desynchronize_links", False)),
    )
    train_orientation_budget = config.get("train_samples_per_orientation")
    if train_orientation_budget is not None:
        _stratified_orientation_budget(
            train_dataset,
            int(train_orientation_budget),
            int(config.get("seed", 42)),
        )
    val_dataset = None
    if source_validation_enabled:
        val_dataset = WidarDataset(
            val_files, config, gesture_map, mode, antenna_layouts=train_layouts
        )
    test_dataset = WidarDataset(
        test_files, config, gesture_map, mode, selected_antenna_pairs=test_pairs
    )
    collate_fn = _collate_for_config(config, mode)
    logging.info(
        "Research split sizes: train=%d source_val=%d target_test=%d",
        len(train_dataset),
        len(val_dataset) if val_dataset is not None else 0,
        len(test_dataset),
    )
    return (
        _loader(train_dataset, config, shuffle=True, collate_fn=collate_fn),
        (
            _loader(val_dataset, config, shuffle=False, collate_fn=collate_fn)
            if val_dataset is not None
            else None
        ),
        _loader(test_dataset, config, shuffle=False, collate_fn=collate_fn),
        config,
    )


def create_additional_research_test_loaders(config: dict) -> dict:
    """Build named reporting-only target loaders for the same trained model."""
    layouts = config.get("report_test_antenna_layouts")
    if not layouts:
        return {}
    if not isinstance(layouts, dict):
        raise ValueError("report_test_antenna_layouts must be a name->pairs mapping.")
    mode = config.get("data_input_mode", "precomputed_ratio_dfs")
    data_path = (
        config["data_path"]
        if mode == "raw_csi"
        else config.get("precomputed_ratio_dfs_path")
    )
    gesture_list = list(config.get("resolved_gestures", []))
    gesture_map = {gesture: label for label, gesture in enumerate(gesture_list)}
    collate_fn = _collate_for_config(config, mode)
    primary_pairs = [int(value) for value in config["test_antenna_pairs"]]
    num_pairs = int(config["num_antenna_pairs"])
    loaders = {}
    for name, values in layouts.items():
        pairs = [int(value) for value in values]
        if len(pairs) != num_pairs:
            raise ValueError(
                f"Report layout {name!r} has {len(pairs)} links; expected {num_pairs}."
            )
        if pairs == primary_pairs:
            continue
        test_files, found_gestures = filter_files(
            data_path, config["test_split"], pairs, gesture_list
        )
        if set(found_gestures) != set(gesture_list):
            raise ValueError(
                f"Report layout {name!r} is missing gestures: "
                f"{sorted(set(gesture_list) - set(found_gestures))}"
            )
        dataset = WidarDataset(
            test_files,
            config,
            gesture_map,
            mode,
            selected_antenna_pairs=pairs,
        )
        loaders[str(name)] = _loader(
            dataset, config, shuffle=False, collate_fn=collate_fn
        )
        logging.info(
            "Additional target-test split %s: pairs=%s samples=%d",
            name,
            pairs,
            len(dataset),
        )
    return loaders
