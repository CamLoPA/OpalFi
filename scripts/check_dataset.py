#!/usr/bin/env python3
"""Index a precomputed Widar dataset and verify one sample from each split."""

from __future__ import annotations

import argparse

from m8_widar.config import load_config
from m8_widar.data import build_datasets


def _describe(name: str, dataset) -> None:
    sample = dataset[0]
    print(
        f"{name}: samples={len(dataset)}, AP={tuple(sample['ap'].shape)}, "
        f"DFS={tuple(sample['dfs'].shape)}, pairs={sample['pair_ids'].tolist()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiment YAML file")
    args = parser.parse_args()
    train_dataset, test_dataset = build_datasets(load_config(args.config))
    _describe("train", train_dataset)
    _describe("test", test_dataset)


if __name__ == "__main__":
    main()
