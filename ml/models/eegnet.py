"""Compact EEGNet-style classifier for 14-channel EEG epochs."""

import torch
from torch import nn

from ml.models.epoch_model import ScaledEpochModel


class EpochEEGNet(ScaledEpochModel):
    """Learn temporal filters, depthwise spatial filters, and separable features."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, (1, 33), stride=(1, 2), padding=(0, 16), bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (14, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
            nn.Conv2d(16, 16, (1, 9), padding=(0, 4), groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
        )
        self.head = nn.Linear(16 * 8, 2)

    def forward(self, filtered: torch.Tensor) -> torch.Tensor:
        """Return class 0 and class 1 logits for filtered EEG epochs."""
        features = self.encoder(self.normalize(filtered).unsqueeze(1))
        return self.head(features.flatten(1))
