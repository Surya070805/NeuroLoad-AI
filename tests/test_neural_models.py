"""Check the EEGNet and LSTM training and checkpoint contracts."""

import pytest
import torch
from torch import nn

from ml.models.eegnet import EpochEEGNet
from ml.models.lstm import EpochLSTM


@pytest.mark.parametrize("architecture", [EpochEEGNet, EpochLSTM])
def test_epoch_model_updates_and_preserves_scores_on_reload(architecture, tmp_path):
    epochs = torch.linspace(-1.0, 1.0, 2 * 14 * 256).reshape(2, 14, 256)
    expected = torch.tensor([0, 1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = architecture()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    logits = model(epochs)
    assert logits.shape == (2, 2)
    loss = nn.functional.cross_entropy(logits, expected)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)

    restored = architecture().eval()
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        batch = restored(epochs)
        torch.testing.assert_close(model.eval()(epochs), batch)
        torch.testing.assert_close(restored(epochs[:1]), batch[:1], atol=1e-6, rtol=1e-5)
