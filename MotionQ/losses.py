"""Classification and single-retained-link objective for M8."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import M8Output


@dataclass
class M8Loss:
    total: Tensor
    classification: Tensor
    single_link: Tensor


def smooth_worst_single_link(
    per_view_nll: Tensor, temperature: float = 0.2
) -> Tensor:
    """Compute a normalized smooth maximum over retained-link views."""

    if per_view_nll.ndim != 2 or per_view_nll.shape[1] < 2:
        raise ValueError("per_view_nll must have shape [batch, at least two views]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    views = per_view_nll.shape[1]
    per_sample = temperature * (
        torch.logsumexp(per_view_nll / temperature, dim=1) - math.log(views)
    )
    return per_sample.mean()


def m8_training_loss(
    full: M8Output,
    single_link_views: Sequence[M8Output],
    labels: Tensor,
    loo_weight: float = 0.35,
    loo_temperature: float = 0.2,
) -> M8Loss:
    """Return full-view NLL plus smooth-worst single-link supervision."""

    if len(single_link_views) < 2:
        raise ValueError("at least two single-link views are required")
    classification = F.nll_loss(full.log_probs, labels)
    view_losses = torch.stack(
        [
            F.nll_loss(output.log_probs, labels, reduction="none")
            for output in single_link_views
        ],
        dim=1,
    )
    single_link = smooth_worst_single_link(view_losses, loo_temperature)
    total = classification + float(loo_weight) * single_link
    return M8Loss(total=total, classification=classification, single_link=single_link)
