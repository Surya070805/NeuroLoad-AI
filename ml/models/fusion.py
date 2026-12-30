"""Modular multimodal fusion architectures with missing-modality mask support.

NOTE: The EEG-only pipeline remains completely independent. Multimodal models
must only be evaluated for real-world claims when trained on compatible labeled
multimodal datasets (not bundled STEW, which is EEG-only).
"""

import torch
from torch import nn


def _validate_modalities(
    inputs: dict[str, torch.Tensor],
    mask: torch.Tensor,
    order: tuple[str, ...],
) -> tuple[list[torch.Tensor], torch.Tensor]:
    batch = mask.shape[0]
    if mask.shape != (batch, len(order)):
        raise ValueError(f"Expected mask shape ({batch}, {len(order)}), got {tuple(mask.shape)}")
    ordered = [inputs[name] for name in order]
    if any(t.shape[0] != batch for t in ordered):
        raise ValueError("All modality tensors must share batch dimension with mask")
    return ordered, mask.to(dtype=ordered[0].dtype)


class EarlyFusionNet(nn.Module):
    """Concatenate masked modality feature vectors before a shared MLP classifier."""

    def __init__(self, modality_dims: dict[str, int], hidden_dim: int = 64, num_classes: int = 2) -> None:
        super().__init__()
        self.order = tuple(modality_dims.keys())
        total_dim = sum(modality_dims.values())
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, inputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        ordered, m = _validate_modalities(inputs, mask, self.order)
        masked = [feat * m[:, i:i + 1] for i, feat in enumerate(ordered)]
        return self.classifier(torch.cat(masked, dim=1))


class LateFusionNet(nn.Module):
    """Independent per-modality heads merged by masked average of logits."""

    def __init__(self, modality_dims: dict[str, int], hidden_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.order = tuple(modality_dims.keys())
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, num_classes),
            )
            for name, dim in modality_dims.items()
        })

    def forward(self, inputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        ordered, m = _validate_modalities(inputs, mask, self.order)
        logits = torch.stack(
            [self.heads[name](feat) for name, feat in zip(self.order, ordered, strict=True)],
            dim=1,
        )  # (B, M, C)
        weights = m.unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (logits * weights).sum(dim=1) / denom


class AttentionFusionNet(nn.Module):
    """Project each modality to a shared embedding and fuse via masked attention."""

    def __init__(self, modality_dims: dict[str, int], embed_dim: int = 48, num_classes: int = 2) -> None:
        super().__init__()
        self.order = tuple(modality_dims.keys())
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
            for name, dim in modality_dims.items()
        })
        self.gate = nn.Linear(embed_dim, 1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, num_classes))

    def forward(self, inputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        ordered, m = _validate_modalities(inputs, mask, self.order)
        embeddings = torch.stack(
            [self.encoders[name](feat) for name, feat in zip(self.order, ordered, strict=True)],
            dim=1,
        )  # (B, M, E)
        raw_scores = self.gate(embeddings).squeeze(-1)  # (B, M)
        # Replace missing modalities with large negative score before softmax.
        masked_scores = raw_scores.masked_fill(m <= 0.0, -1e9)
        attn = torch.softmax(masked_scores, dim=1)
        # Zero out if all modalities happen to be masked in a degenerate row.
        any_present = (m.sum(dim=1, keepdim=True) > 0).to(attn.dtype)
        attn = attn * any_present
        fused = (embeddings * attn.unsqueeze(-1)).sum(dim=1)
        return self.head(fused)
