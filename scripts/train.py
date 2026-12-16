"""Fine-tune a backbone with a metric-learning head; everything is set in a YAML config."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from fishfinder.data_pipeline.dataset import FishDataset
from fishfinder.data_pipeline.transforms import build_train_transform
from fishfinder.models.backbone import build_transform
from fishfinder.models.embedder import FishEmbedder
from fishfinder.models.heads import build_head
from fishfinder.training.engine import build_optimizer, evaluate, train_one_epoch, warmup_cosine
from fishfinder.utils.config import load_classes
from fishfinder.utils.paths import ARTIFACTS_DIR, CONFIGS_DIR, INAT_RAW_DIR, PROCESSED_DIR

TRAIN_FOLDS = [2, 3, 4, 5, 6]  # fold 1 is validation, fold 0 (test) is never used here


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="experiment name or path to a YAML file")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only N random photos per split (smoke test)")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the seed; the run name gets an _s<seed> suffix")
    parser.add_argument("--overwrite", action="store_true", help="allow overwriting an existing run")
    args = parser.parse_args()

    path = Path(args.config)
    if not path.exists():
        path = CONFIGS_DIR / "experiments" / f"{args.config}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
    out_dir = ARTIFACTS_DIR / "runs" / cfg["name"]
    if (out_dir / "metrics.csv").exists() and not args.overwrite:
        raise SystemExit(f"Run '{cfg['name']}' already exists: change `name`, use --seed or --overwrite.")

    tcfg, dcfg = cfg["train"], cfg["data"]
    epochs = args.epochs or tcfg["epochs"]
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    n_classes = len(load_classes())

    # --- data: train on folds 2-6, validate on fold 1 (always raw, never cleaned) ---
    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    train_df = df[df["fold"].isin(TRAIN_FOLDS)]
    if dcfg["clean_train"]:
        train_df = train_df[~train_df["excluded"]]  # drop manually excluded photos from training only
    val_df = df[df["fold"] == 1]
    if args.limit:
        train_df = train_df.sample(n=min(args.limit, len(train_df)), random_state=0)
        val_df = val_df.sample(n=min(args.limit, len(val_df)), random_state=0)
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)
    train_y, val_y = train_df["class_index"].to_numpy(), val_df["class_index"].to_numpy()
    print(f"train: {len(train_df)} photos, val: {len(val_df)} photos")

    # --- model ---
    model = FishEmbedder(cfg["backbone"]["name"], cfg["neck"]["embedding_dim"], cfg["neck"]["norm"],
                         **cfg["backbone"].get("model_kwargs", {})).to(device)
    head = build_head(cfg["head"], model.embedding_dim, n_classes).to(device)

    # --- transforms and loaders ---
    eval_tf = build_transform(model.backbone, cfg["input_size"], "squash")  # whole photo, squashed
    data_config = {"mean": eval_tf.transforms[-1].mean, "std": eval_tf.transforms[-1].std}
    train_tf = build_train_transform(data_config["mean"], data_config["std"], cfg["input_size"],
                                     dcfg["scale"], dcfg["rotation"], dcfg["jitter"])
    workers = tcfg["workers"]
    sampler = None
    if tcfg["balanced_sampling"]:  # every class is seen equally often per epoch
        weights = 1.0 / np.bincount(train_y, minlength=n_classes)[train_y]
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(train_y), replacement=True)

    def loader(frame, transform, **kwargs):
        return DataLoader(FishDataset(frame, INAT_RAW_DIR, transform), num_workers=workers,
                          persistent_workers=workers > 0, **kwargs)

    train_loader = loader(train_df, train_tf, batch_size=tcfg["batch_size"], sampler=sampler,
                          shuffle=sampler is None, drop_last=True)
    train_eval_loader = loader(train_df, eval_tf, batch_size=64)  # no augmentation: the "database"
    val_loader = loader(val_df, eval_tf, batch_size=64)

    # --- optimization ---
    optimizer = build_optimizer(model, head, float(tcfg["lr_backbone"]), float(tcfg["lr_head"]),
                                tcfg["weight_decay"], tcfg["layer_decay"])
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(total_steps, int(tcfg["warmup_epochs"] * len(train_loader))))
    scaler = torch.amp.GradScaler("cuda")

    out_dir = ARTIFACTS_DIR / "runs" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    history, best = [], -1.0
    select_metric = cfg["eval"]["select_metric"]
    for epoch in range(1, epochs + 1):
        if cfg["head"]["type"] == "cosine":  # margin warm-up: 0 -> target over a few epochs
            warm = cfg["head"].get("margin_warmup_epochs", 0)
            head.margin = cfg["head"]["margin"] * (min(1.0, (epoch - 1) / warm) if warm else 1.0)
        start = time.time()
        loss = train_one_epoch(model, head, train_loader, optimizer, scheduler, scaler, device,
                               epoch, tcfg["grad_clip"])
        row = {"epoch": epoch, "train_loss": round(loss, 4)}
        row.update(evaluate(model, head, train_eval_loader, val_loader, train_y, val_y, n_classes, device))
        row["minutes"] = round((time.time() - start) / 60, 2)
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "metrics.csv", index=False)
        print(row)
        if row[select_metric] > best:
            best = row[select_metric]
            torch.save({"model": model.state_dict(), "head": head.state_dict(), "config": cfg,
                        "epoch": epoch, "metrics": row}, out_dir / "best.pt")
    print(f"Best {select_metric}: {best:.4f}. Run saved to {out_dir}")


if __name__ == "__main__":
    main()