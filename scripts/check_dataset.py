#!/usr/bin/env python3
"""Print the resolved sample counts and tensor shapes for a MotionQ config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research_data_loader import create_research_dataloaders


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train, source_val, test, _config = create_research_dataloaders(str(args.config))
    ap, dfs, pair_ids, label = train.dataset[0]
    print(
        {
            "train": len(train.dataset),
            "source_val": 0 if source_val is None else len(source_val.dataset),
            "test": len(test.dataset),
            "ap_shape": tuple(ap.shape),
            "dfs_shape": tuple(dfs.shape),
            "label": int(label),
            "pair_ids": pair_ids.tolist(),
        }
    )


if __name__ == "__main__":
    main()
