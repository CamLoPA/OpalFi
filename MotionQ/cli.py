"""Command-line training entry point for MotionQ."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

import training
from MotionQ.model import install_model, install_single_link_loo, verify_frame_equivariance


ROOT = Path(__file__).resolve().parents[1]


def _resolved_config(args: argparse.Namespace) -> Path:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.data_root is not None:
        config["precomputed_ratio_dfs_path"] = str(args.data_root.resolve())
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir.resolve())
    if args.seed is not None:
        config["seed"] = int(args.seed)
        config["experiment_name"] = f"motionq_widar_w2_o1_seed{args.seed}"
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix="motionq_", encoding="utf-8", delete=False
    )
    with handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return Path(handle.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MotionQ")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    config_path = _resolved_config(args)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(config["pom_operator_particles"]) != 4:
        raise ValueError("the public MotionQ release is fixed to H=4")
    if float(config["pom_crossfit_weight"]) != 0.35:
        raise ValueError("the public MotionQ release is fixed to LOO weight 0.35")
    if config.get("pom_loo_objective") != "each_fold_retains_exactly_one_link":
        raise ValueError("MotionQ requires single-retained-link LOO views")

    verify_frame_equivariance()
    install_model(training, ROOT, hypotheses=4, sector=(-45.0, 135.0))
    install_single_link_loo(training)
    training.train_pom(str(config_path))


if __name__ == "__main__":
    main()
