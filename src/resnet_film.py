"""ResNet-18 backbone with mid-level FiLM modulation."""

import torch
import torch.nn as nn
import torchvision.models as models

from .geometry_film import RESNET18_FILM_CHANNELS, apply_film2d


class ResNet18FiLMBackbone(nn.Module):
    """ResNet-18 with optional FiLM after layer2 or layer3."""

    def __init__(
        self,
        in_channels: int,
        pretrained: bool = True,
        inject_layer: str = 'layer2',
    ):
        super().__init__()
        if inject_layer not in RESNET18_FILM_CHANNELS:
            raise ValueError(
                f"inject_layer must be one of {list(RESNET18_FILM_CHANNELS)}, got '{inject_layer}'."
            )
        self.inject_layer = inject_layer
        self.film_channels = RESNET18_FILM_CHANNELS[inject_layer]

        base = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        if in_channels != 3:
            orig_weight = base.conv1.weight.data
            new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if pretrained:
                mean_w = orig_weight.mean(dim=1, keepdim=True)
                new_conv.weight.data = mean_w.expand(-1, in_channels, -1, -1).clone()
            base.conv1 = new_conv

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool

    def forward(
        self,
        x: torch.Tensor,
        alpha: torch.Tensor = None,
        beta: torch.Tensor = None,
    ) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        if self.inject_layer == 'layer2' and alpha is not None and beta is not None:
            x = apply_film2d(x, alpha, beta)
        x = self.layer3(x)
        if self.inject_layer == 'layer3' and alpha is not None and beta is not None:
            x = apply_film2d(x, alpha, beta)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)
