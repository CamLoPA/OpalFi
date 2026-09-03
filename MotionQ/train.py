"""Fixed-step, selection-free training for M8-Widar."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from .data import build_datasets
from .losses import m8_training_loss
from .model import M8Widar


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_device(batch: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _loader(
    dataset,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
    prefetch_factor: int,
) -> DataLoader:
    options: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": False,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        options["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **options)


@torch.no_grad()
def evaluate(
    model: M8Widar, loader: DataLoader, device: torch.device
) -> dict[str, float | int]:
    model.eval()
    correct = 0
    count = 0
    loss_sum = 0.0
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = _to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            output = model(batch["ap"], batch["dfs"], batch["pair_ids"])
            loss = torch.nn.functional.nll_loss(output.log_probs, batch["label"])
        batch_count = int(batch["label"].numel())
        correct += int(
            (output.log_probs.argmax(dim=-1) == batch["label"]).sum().item()
        )
        count += batch_count
        loss_sum += float(loss.item()) * batch_count
    if count == 0:
        raise RuntimeError("evaluation loader is empty")
    return {
        "accuracy": correct / count,
        "classification_loss": loss_sum / count,
        "samples": count,
    }


def train(config: Mapping[str, Any]) -> dict[str, Any]:
    """Train M8 and return the five-evaluation summary."""

    seed = int(config["seed"])
    seed_everything(seed)
    training = config["training"]
    train_dataset, test_dataset = build_datasets(config)
    device = torch.device(
        str(training.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device requests CUDA, but CUDA is unavailable")

    batch_size = int(training["batch_size"])
    prefetch_factor = int(training.get("prefetch_factor", 2))
    train_loader = _loader(
        train_dataset,
        batch_size=batch_size,
        workers=int(training["train_num_workers"]),
        shuffle=True,
        device=device,
        prefetch_factor=prefetch_factor,
    )
    test_loader = _loader(
        test_dataset,
        batch_size=batch_size,
        workers=int(training["eval_num_workers"]),
        shuffle=False,
        device=device,
        prefetch_factor=prefetch_factor,
    )

    model = M8Widar.from_config(config).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = MultiStepLR(
        optimizer,
        milestones=[int(step) for step in training["lr_milestones_steps"]],
        gamma=float(training["lr_gamma"]),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    max_steps = int(training["max_steps"])
    report_steps = [int(step) for step in training["report_steps"]]
    if report_steps[-1] != max_steps or any(
        step < 1 or step > max_steps for step in report_steps
    ):
        raise ValueError("training.report_steps must end at max_steps")

    iterator = iter(train_loader)
    history: list[dict[str, float | int]] = []
    for step in range(1, max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        batch = _to_device(batch, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            full, single_link_views = model.forward_with_single_link_views(
                batch["ap"], batch["dfs"], batch["pair_ids"]
            )
            losses = m8_training_loss(
                full,
                single_link_views,
                batch["label"],
                loo_weight=float(training["loo_weight"]),
                loo_temperature=float(training["loo_temperature"]),
            )
        scaler.scale(losses.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not use_amp or scaler.get_scale() >= old_scale:
            scheduler.step()

        if step in report_steps:
            report = evaluate(model, test_loader, device)
            row = {
                "step": step,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": float(losses.total.detach().item()),
                "train_classification": float(losses.classification.detach().item()),
                "train_single_link": float(losses.single_link.detach().item()),
                "test_accuracy": float(report["accuracy"]),
            }
            history.append(row)
            print(
                f"step {step}/{max_steps} loss={row['train_loss']:.5f} "
                f"test={100.0 * row['test_accuracy']:.3f}%",
                flush=True,
            )

    accuracies = [float(row["test_accuracy"]) for row in history]
    if len(accuracies) != 5:
        raise RuntimeError("the five-report window is incomplete")
    summary = {
        "seed": seed,
        "device": str(device),
        "train_samples": len(train_dataset),
        "source_validation_samples": 0,
        "test_samples": len(test_dataset),
        "report_steps": report_steps,
        "test_accuracies": accuracies,
        "test_accuracy_mean": float(np.mean(accuracies)),
        "test_accuracy_population_std": float(np.std(accuracies, ddof=0)),
        "num_hypotheses": int(config["model"]["num_hypotheses"]),
        "loo_weight": float(training["loo_weight"]),
        "target_adaptation": False,
        "target_model_selection": False,
        "checkpoint_written": False,
    }

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
