"""Shared channel normalization for EEG epoch models."""

import torch
from torch import nn


class ScaledEpochModel(nn.Module):
    """Keep training-fitted channel statistics in the model checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("channel_mean", torch.zeros(1, 14, 1))
        self.register_buffer("channel_scale", torch.ones(1, 14, 1))

    def normalize(self, filtered: torch.Tensor) -> torch.Tensor:
        """Apply the saved channel scaling to a filtered epoch batch."""
        return (filtered - self.channel_mean) / self.channel_scale
