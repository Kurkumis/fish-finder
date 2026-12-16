"""Embedding model: backbone -> neck -> L2-normalized vector."""
import torch
import torch.nn.functional as F
from torch import nn

from fishfinder.models.backbone import create_backbone


def _make_norm(kind: str, dim: int) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim)
    if kind == "batchnorm":
        return nn.BatchNorm1d(dim)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm: {kind}")


class FishEmbedder(nn.Module):
    """Pooled backbone features -> Linear -> norm -> L2 normalization.

    With embedding_dim=None there is no neck: the backbone features are
    simply L2-normalized.
    """

    def __init__(self, backbone_name: str, embedding_dim: int | None = 512,
                 norm: str = "layernorm", pretrained: bool = True, **model_kwargs):
        super().__init__()
        self.backbone = create_backbone(backbone_name, pretrained=pretrained, **model_kwargs)
        in_dim = self.backbone.num_features
        if embedding_dim is None:
            self.neck = nn.Identity()
            self.embedding_dim = in_dim
        else:
            self.neck = nn.Sequential(nn.Linear(in_dim, embedding_dim), _make_norm(norm, embedding_dim))
            self.embedding_dim = embedding_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.neck(self.backbone(images))
        return F.normalize(features.float(), dim=-1)  # fp32 output even under autocast

def load_embedder(checkpoint_path, device) -> tuple[FishEmbedder, dict]:
    """Rebuild a fine-tuned embedder from a training checkpoint; returns (model, config)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)  # our own file
    cfg = checkpoint["config"]
    model = FishEmbedder(
        cfg["backbone"]["name"], cfg["neck"]["embedding_dim"], cfg["neck"]["norm"],
        pretrained=False, **cfg["backbone"].get("model_kwargs", {}),
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg
