"""Optimizer construction, training epoch and validation."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm

from fishfinder.evaluation.metrics import knn_predict, retrieval_precision


def _layer_id(name: str, num_layers: int) -> int:
    """Depth of a parameter for layer-wise lr decay: 0 = embeddings, num_layers + 1 = top."""
    if not name.startswith("backbone."):
        return num_layers + 1  # neck and head
    inner = name[len("backbone."):]
    if inner.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token", "mask_token")):
        return 0
    if inner.startswith("blocks."):  # ViT blocks; other architectures stay at the top level
        return int(inner.split(".")[1]) + 1
    return num_layers + 1


def build_optimizer(model, head, lr_backbone, lr_head, weight_decay, layer_decay=1.0):
    """AdamW with layer-wise lr decay (deeper layers learn faster) and no decay on norms/biases."""
    num_layers = len(getattr(model.backbone, "blocks", []))
    named = list(model.named_parameters()) + [(f"head.{n}", p) for n, p in head.named_parameters()]
    groups = {}
    for name, param in named:
        if not param.requires_grad:
            continue
        is_backbone = name.startswith("backbone.")
        layer = _layer_id(name, num_layers)
        lr = lr_backbone * layer_decay ** (num_layers + 1 - layer) if is_backbone else lr_head
        no_decay = param.ndim <= 1 or any(k in name for k in ("pos_embed", "cls_token", "reg_token"))
        key = (layer if is_backbone else "top", no_decay)
        group = groups.setdefault(
            key, {"params": [], "lr": lr, "weight_decay": 0.0 if no_decay else weight_decay}
        )
        group["params"].append(param)
    return torch.optim.AdamW(list(groups.values()))


def warmup_cosine(total_steps: int, warmup_steps: int):
    """Learning-rate multiplier: linear warm-up, then cosine decay to zero."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return factor


def train_one_epoch(model, head, loader, optimizer, scheduler, scaler, device, epoch, grad_clip=1.0):
    """One pass over the training data; returns the mean loss."""
    model.train()
    head.train()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    total_loss, seen = 0.0, 0
    for images, labels in tqdm(loader, desc=f"epoch {epoch}", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16):
            embeddings = model(images)
        logits = head(embeddings, labels)  # computed in float32 inside the head
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()
        total_loss += loss.item() * len(labels)  # .item() also synchronizes the GPU
        seen += len(labels)
    return total_loss / seen


@torch.inference_mode()
def extract_embeddings(model, loader, device) -> np.ndarray:
    """L2-normalized embeddings of every photo of the loader, in loader order."""
    model.eval()
    chunks = []
    for images, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16):
            chunks.append(model(images.to(device, non_blocking=True)).float().cpu())
    return torch.cat(chunks).numpy()


@torch.inference_mode()
def evaluate(model, head, train_loader, val_loader, train_y, val_y, n_classes, device) -> dict:
    """Validation metrics: head accuracy, kNN accuracy and retrieval precision."""
    head.eval()
    train_x = extract_embeddings(model, train_loader, device)  # the "database"
    val_x = extract_embeddings(model, val_loader, device)
    logits = head(torch.from_numpy(val_x).to(device))  # no labels: cosine logits without margin
    pred_head = logits.argmax(dim=1).cpu().numpy()
    pred_knn = knn_predict(train_x, train_y, val_x, n_classes)
    metrics = {
        "val_acc_head": float((pred_head == val_y).mean()),
        "val_macro_recall": float(balanced_accuracy_score(val_y, pred_head)),
        "val_acc_knn": float((pred_knn == val_y).mean()),
    }
    metrics.update({f"val_{k}": v for k, v in retrieval_precision(train_x, train_y, val_x, val_y).items()})
    return {k: round(v, 4) for k, v in metrics.items()}