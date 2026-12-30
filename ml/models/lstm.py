"""CPU-sized recurrent classifier for 14-channel EEG epochs."""

import torch
from torch import nn

from ml.models.epoch_model import ScaledEpochModel


class EpochLSTM(ScaledEpochModel):
    """Project the epoch to 32 time steps and classify recurrent outputs."""

    def __init__(self, hidden_size: int = 32, layers: int = 1) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv1d(14, 24, kernel_size=15, stride=8, padding=7, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
        )
        self.recurrent = nn.LSTM(24, hidden_size, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden_size, 2))

    def forward(self, filtered: torch.Tensor) -> torch.Tensor:
        """Return logits after pooling the recurrent sequence within the epoch."""
        sequence = self.projection(self.normalize(filtered)).transpose(1, 2)
        encoded, _ = self.recurrent(sequence)
        return self.head(encoded.mean(dim=1))
