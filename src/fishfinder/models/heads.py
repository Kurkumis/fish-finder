"""Classification heads used during fine-tuning (not needed at inference time)."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class CosineHead(nn.Module):
    """Cosine-softmax classifier with an optional additive angular margin (ArcFace).

    Logits are scaled cosines between the embedding and one learnable centre per
    class. With margin=0 this is plain normalized softmax. With margin>0 the angle
    to the true class is increased by the margin during training, which forces
    tighter and better separated classes.
    """

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin  # the trainer changes it during the margin warm-up

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(embeddings.float(), F.normalize(self.weight.float()))
        if labels is None or self.margin == 0:
            return cosine * self.scale  # inference path: no margin
        cosine = cosine.clamp(-1 + 1e-7, 1 - 1e-7)
        with_margin = torch.cos(torch.acos(cosine) + self.margin)
        # Keep the logit monotonic when angle + margin would exceed pi.
        threshold = math.cos(math.pi - self.margin)
        fallback = cosine - math.sin(math.pi - self.margin) * self.margin
        with_margin = torch.where(cosine > threshold, with_margin, fallback)
        target = F.one_hot(labels, cosine.size(1)).bool()
        return torch.where(target, with_margin, cosine) * self.scale


class LinearHead(nn.Module):
    """Plain linear classifier (cross-entropy baseline); ignores the labels."""

    def __init__(self, embedding_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.fc(embeddings.float())


def build_head(cfg: dict, embedding_dim: int, num_classes: int) -> nn.Module:
    if cfg["type"] == "linear":
        return LinearHead(embedding_dim, num_classes)
    if cfg["type"] == "cosine":
        return CosineHead(embedding_dim, num_classes, cfg.get("scale", 30.0), cfg.get("margin", 0.3))
    raise ValueError(f"unknown head type: {cfg['type']}")