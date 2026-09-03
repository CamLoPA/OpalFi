from __future__ import annotations

import math

import torch

from m8_widar.losses import smooth_worst_single_link


def test_smooth_worst_matches_definition() -> None:
    values = torch.tensor([[0.2, 0.8], [1.1, 0.4]], dtype=torch.float64)
    temperature = 0.2
    expected = (
        temperature
        * (torch.logsumexp(values / temperature, dim=1) - math.log(values.shape[1]))
    ).mean()
    torch.testing.assert_close(
        smooth_worst_single_link(values, temperature), expected
    )


def test_smooth_worst_is_between_mean_and_max() -> None:
    values = torch.tensor([[0.2, 0.8, 0.5], [1.1, 0.4, 0.3]])
    result = smooth_worst_single_link(values, 0.2)
    assert result >= values.mean(dim=1).mean()
    assert result <= values.max(dim=1).values.mean()
