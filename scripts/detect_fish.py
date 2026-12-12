"""Run the fish detector over all dataset photos and save the detected boxes."""
import argparse
import json

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fishfinder.models.detector import DEFAULT_MODEL, FishDetector
from fishfinder.utils.paths import INAT_RAW_DIR, INTERIM_DIR, PROCESSED_DIR


class PhotoDataset(Dataset):
    """Loads photos and applies the detector's preprocessing inside worker processes."""

    def __init__(self, paths, image_processor):
        self.paths = paths
        self.image_processor = image_processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        pixel_values = self.image_processor(images=img, return_tensors="pt")["pixel_values"][0]
        return pixel_values, img.size  # img.size is (width, height)


def collate(items):
    return torch.stack([item[0] for item in items]), [item[1] for item in items]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N photos")
    args = parser.parse_args()

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    if args.limit:
        df = df.head(args.limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = FishDetector(args.model, device=device)
    dataset = PhotoDataset([INAT_RAW_DIR / p for p in df["local_path"]],
                           detector.processor.image_processor)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate)  # no shuffling: results stay aligned with df

    rows = []
    photo_ids = iter(df["photo_id"])
    for pixel_values, sizes in tqdm(loader, desc="detecting"):
        for boxes, (width, height) in zip(detector.detect(pixel_values, sizes), sizes):
            rows.append({"photo_id": next(photo_ids), "width": width, "height": height,
                         "boxes": json.dumps(boxes)})

    out = pd.DataFrame(rows)
    out_path = INTERIM_DIR / "detections.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} rows to {out_path}")

    # Quick summary: how many photos have a detection, and how large is the best box?
    parsed = [json.loads(b) for b in out["boxes"]]
    for threshold in (0.1, 0.2, 0.3):
        share = sum(any(b["score"] >= threshold for b in boxes) for boxes in parsed) / len(parsed)
        print(f"photos with a box of score >= {threshold}: {share:.1%}")
    areas = []
    for boxes, width, height in zip(parsed, out["width"], out["height"]):
        if boxes:  # boxes are sorted by score, so the first one is the best
            x0, y0, x1, y1 = boxes[0]["box"]
            areas.append((x1 - x0) * (y1 - y0) / (width * height))
    print("\nBest box area as a share of the photo:")
    print(pd.Series(areas).describe().round(3).to_string())


if __name__ == "__main__":
    main()