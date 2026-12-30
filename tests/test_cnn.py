"""Check that normalization is restricted to training rows."""

import numpy as np
import torch

from ml.models.cnn import EpochCNN
from scripts.train_cnn import fit_channel_scaling


def test_cnn_normalization_uses_only_provided_rows():
    epochs = torch.tensor([2.0, 6.0, 100.0])[:, None, None].expand(3, 14, 256)
    model = EpochCNN().eval()
    fit_channel_scaling(model, epochs, np.array([0, 1]))
    torch.testing.assert_close(model.channel_mean, torch.full((1, 14, 1), 4.0))
    torch.testing.assert_close(model.channel_scale, torch.full((1, 14, 1), 2.0))
    with torch.inference_mode():
        torch.testing.assert_close(model(epochs[:1]), model(epochs)[0:1], atol=1e-6, rtol=1e-5)
