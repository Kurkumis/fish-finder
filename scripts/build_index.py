"""Embed all usable photos with a trained checkpoint and build the FAISS search index."""
import argparse
import json

import faiss
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fishfinder.data_pipeline.dataset import FishDataset
from fishfinder.models.backbone import build_transform
from fishfinder.models.embedder import load_embedder
from fishfinder.training.engine import extract_embeddings
from fishfinder.utils.paths import ARTIFACTS_DIR, INAT_RAW_DIR, PROCESSED_DIR

META_COLUMNS = ["photo_id", "observation_id", "observer_id", "class_id", "class_index",
                "local_path", "license", "attribution", "observation_url"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="name of a training run in artifacts/runs")
    parser.add_argument("--name", default=None, help="index name (default: the run name)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--folds", type=int, nargs="*", default=None,
                        help="index only photos of these folds (an evaluation index); default: all")
    args = parser.parse_args()

    checkpoint = ARTIFACTS_DIR / "runs" / args.run / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_embedder(checkpoint, device)
    transform = build_transform(model.backbone, cfg["input_size"], "squash")

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    # Photos judged unusable are never shown as "similar fish".
    df = df[~df["excluded"]]
    if args.folds:
        df = df[df["fold"].isin(args.folds)]
    df = df.reset_index(drop=True)
    loader = DataLoader(FishDataset(df, INAT_RAW_DIR, transform), batch_size=64,
                        num_workers=args.workers)  # no shuffling: rows must match the index
    embeddings = extract_embeddings(model, loader, device)

    index = faiss.IndexFlatIP(embeddings.shape[1])  # exact search; inner product = cosine for unit vectors
    index.add(embeddings)

    out_dir = ARTIFACTS_DIR / "index" / (args.name or args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "index.faiss"))
    df[META_COLUMNS].to_csv(out_dir / "meta.csv", index=False)
    info = {"checkpoint": str(checkpoint), "run": args.run, "n_photos": len(df)}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Sanity check: every photo must be its own nearest neighbour (ids 0..4, similarity ~1).
    sims, ids = index.search(embeddings[:5], 1)
    print(f"Indexed {len(df)} photos -> {out_dir}")
    print("self-match ids:", ids[:, 0].tolist(), "similarities:", sims[:, 0].round(3).tolist())


if __name__ == "__main__":
    main()
    