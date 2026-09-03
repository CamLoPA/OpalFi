#!/usr/bin/env python3
"""Train M8 from a YAML experiment configuration."""

from __future__ import annotations

import argparse
import json

from m8_widar import load_config, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    summary = train(load_config(args.config))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
