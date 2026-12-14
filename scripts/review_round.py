"""Prepare a round of manual review: the most suspicious photos not reviewed yet.

Photos are ranked, separately for every class, by the out-of-fold probability the
classifier gives to their own label (lowest first). Captions show only the photo ID.
After a round, add the unusable photos to configs/excluded_photos.csv and run
make_splits.py again. Use --report to see how many reviewed photos were bad per round.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from fishfinder.utils.config import load_classes
from fishfinder.utils.paths import (
    ARTIFACTS_DIR, CONFIGS_DIR, INAT_RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
)

REGISTRY = CONFIGS_DIR / "reviewed_photos.csv"
EXCLUDED = CONFIGS_DIR / "excluded_photos.csv"
THUMB, COLS = 448, 5


def load_registry() -> pd.DataFrame:
    """Photos reviewed so far, with the round in which they were reviewed."""
    if REGISTRY.exists():
        return pd.read_csv(REGISTRY)
    legacy = INTERIM_DIR / "review_candidates.csv"  # the first manual review becomes round 0
    if legacy.exists():
        return pd.read_csv(legacy)[["photo_id"]].assign(round=0)
    return pd.DataFrame({"photo_id": pd.Series(dtype=int), "round": pd.Series(dtype=int)})


def make_sheet(paths: list, captions: list, out_path) -> None:
    font = ImageFont.load_default(size=13)
    n_rows = -(-len(paths) // COLS)  # ceiling division
    sheet = Image.new("RGB", (COLS * THUMB, n_rows * THUMB), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (path, caption) in enumerate(zip(paths, captions)):
        x0, y0 = (k % COLS) * THUMB, (k // COLS) * THUMB
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((THUMB, THUMB))
            sheet.paste(img, (x0 + (THUMB - img.width) // 2, y0 + (THUMB - img.height) // 2))
        draw.rectangle([x0, y0, x0 + THUMB, y0 + 18], fill=(0, 0, 0))
        draw.text((x0 + 3, y0 + 1), caption, fill="white", font=font)
    sheet.save(out_path, quality=85)


def report(registry: pd.DataFrame) -> None:
    """Share of reviewed photos that ended up in the excluded list, per round."""
    excluded = pd.read_csv(EXCLUDED, dtype=str).apply(lambda col: col.str.strip())
    excluded_ids = set(excluded["photo_id"].astype(int))
    registry = registry.assign(bad=registry["photo_id"].isin(excluded_ids))
    table = registry.groupby("round")["bad"].agg(reviewed="size", bad="sum")
    table["precision"] = (table["bad"] / table["reviewed"]).round(3)
    print(table.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="dinov2_b_448")
    parser.add_argument("--crop-mode", default="squash")
    parser.add_argument("--per-class", type=int, default=15)
    parser.add_argument("--report", action="store_true", help="only print precision per round")
    args = parser.parse_args()

    registry = load_registry()
    if args.report:
        report(registry)
        return

    class_ids = [c["id"] for c in load_classes()]
    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    oof = np.load(ARTIFACTS_DIR / "oof" / args.crop_mode / f"{args.tag}.npz")
    df["p_true"] = oof["proba"][np.arange(len(df)), df["class_index"].to_numpy()]

    # Candidates: development photos that were neither reviewed nor excluded yet.
    pool = df[oof["dev_mask"] & ~df["excluded"] & ~df["photo_id"].isin(registry["photo_id"])]

    round_no = int(registry["round"].max()) + 1 if len(registry) else 1
    out_dir = INTERIM_DIR / f"review_round_{round_no}"
    out_dir.mkdir(parents=True, exist_ok=True)

    picked = []
    for class_index, class_id in enumerate(class_ids):
        group = pool[pool["class_index"] == class_index].nsmallest(args.per_class, "p_true")
        make_sheet(
            [INAT_RAW_DIR / p for p in group["local_path"]],
            [str(i) for i in group["photo_id"]],
            out_dir / f"{class_id}.jpg",
        )
        picked.append(group[["photo_id"]].assign(round=round_no))

    registry = pd.concat([registry] + picked, ignore_index=True)
    registry.to_csv(REGISTRY, index=False)
    print(f"Round {round_no}: sheets saved to {out_dir}")
    print("Add unusable photos to configs/excluded_photos.csv, run make_splits.py, "
          "then run this script with --report.")


if __name__ == "__main__":
    main()