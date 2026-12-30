"""Small CPU 1D-CNN for causal-filtered STEW epochs."""

import torch
from torch import nn

from ml.models.epoch_model import ScaledEpochModel


class EpochCNN(ScaledEpochModel):
    """Classify filtered EEG with channel scaling fitted on training subjects."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(14, 24, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(24, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(32, 48, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(48, 2))

    def forward(self, filtered: torch.Tensor) -> torch.Tensor:
        """Return logits in numeric class order, 0 then 1."""
        encoded = self.encoder(self.normalize(filtered))
        return self.head(encoded.mean(dim=-1))


def load_checkpoint(path) -> EpochCNN:
    """Restore a local tensor-only checkpoint on CPU."""
    model = EpochCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
