"""Extract embeddings of all dataset photos with frozen pretrained backbones."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fishfinder.data_pipeline.cropping import FishCropper
from fishfinder.data_pipeline.dataset import FishDataset
from fishfinder.models.backbone import build_transform, create_backbone
from fishfinder.utils.config import load_backbones
from fishfinder.utils.paths import ARTIFACTS_DIR, INAT_RAW_DIR, PROCESSED_DIR

# squash / center: plain resizing of the whole photo, done by the timm transform.
# full_pad / box_squash / box_pad: a FishCropper prepares the photo first.
CROP_MODES = ["squash", "center", "full_pad", "box_squash", "box_pad"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-mode", default="squash", choices=CROP_MODES)
    parser.add_argument("--margin", type=float, default=0.1,
                        help="box expansion on each side, as a share of the box width/height")
    parser.add_argument("--min-score", type=float, default=0.1,
                        help="boxes scoring below this are ignored (the whole photo is used)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", default=None,
                        help="process only backbones with these tags")
    parser.add_argument("--force", action="store_true", help="recompute existing embeddings")
    args = parser.parse_args()

    # The name of the output folder; pass the same value to evaluate_frozen.py --crop-mode.
    variant = args.crop_mode
    if args.crop_mode.startswith("box"):
        variant += f"_m{round(args.margin * 100)}_s{round(args.min_score * 100)}"

    cropper = None
    if args.crop_mode in ("full_pad", "box_squash", "box_pad"):
        cropper = FishCropper(args.crop_mode, args.margin, args.min_score)
    # After a cropper the photo is already prepared, so the transform only resizes it.
    timm_mode = "center" if args.crop_mode == "center" else "squash"

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ARTIFACTS_DIR / "embeddings" / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in load_backbones():
        name = entry["name"]
        tag = entry.get("tag", name)
        if args.only and tag not in args.only:
            continue
        out_path = out_dir / f"{tag}.npy"
        if out_path.exists() and not args.force:
            print(f"skip {tag}: already computed")
            continue

        model = create_backbone(name, **entry.get("model_kwargs", {})).to(device).eval()
        transform = build_transform(model, entry.get("input_size"), timm_mode)
        loader = DataLoader(
            FishDataset(df, INAT_RAW_DIR, transform, cropper),
            batch_size=args.batch_size,
            num_workers=args.workers,
            shuffle=False,  # keep the row order: embeddings must align with dataset.csv
        )

        chunks = []
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
            for images, _ in tqdm(loader, desc=f"{tag} [{variant}]"):
                chunks.append(model(images.to(device)).float().cpu())

        embeddings = torch.cat(chunks).numpy().astype(np.float32)
        np.save(out_path, embeddings)
        print(f"saved {tag}: {embeddings.shape} -> {out_path}")

        del model  # free GPU memory before the next backbone
        torch.cuda.empty_cache()

    print(f"Evaluate with: python scripts\\evaluate_frozen.py --crop-mode {variant}")


if __name__ == "__main__":
    main()