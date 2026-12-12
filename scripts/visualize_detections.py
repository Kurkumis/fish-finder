"""Draw detector boxes on photos and save contact sheets for visual inspection."""
import json

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from fishfinder.data_pipeline.detections import load_detections
from fishfinder.utils.paths import INAT_RAW_DIR, INTERIM_DIR, PROCESSED_DIR

THUMB, COLS, ROWS = 260, 5, 4  # 20 photos per sheet
COLORS = ["red", "orange", "yellow"]  # best, second and third box


def draw_boxes(row, font) -> Image.Image:
    """Return a thumbnail of the photo with its top-3 boxes and their scores."""
    with Image.open(INAT_RAW_DIR / row.local_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
    scale = THUMB / max(img.size)  # shrink first, so lines and text keep a constant size
    img = img.resize((round(img.width * scale), round(img.height * scale)))
    draw = ImageDraw.Draw(img)
    for color, det in zip(COLORS, json.loads(row.boxes)[:3]):
        x0, y0, x1, y1 = (v * scale for v in det["box"])
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        draw.text((x0 + 3, y0 + 2), f"{det['score']:.2f}", fill=color, font=font)
    return img


def make_sheet(frame: pd.DataFrame, font, path) -> None:
    sheet = Image.new("RGB", (COLS * THUMB, ROWS * THUMB), "white")
    for k, row in enumerate(frame.head(COLS * ROWS).itertuples()):
        tile = draw_boxes(row, font)
        x0, y0 = (k % COLS) * THUMB, (k // COLS) * THUMB
        sheet.paste(tile, (x0 + (THUMB - tile.width) // 2, y0 + (THUMB - tile.height) // 2))
    sheet.save(path, quality=85)


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    det = load_detections()
    df = df.merge(det[["photo_id", "boxes", "n_boxes", "best_score", "best_area"]], on="photo_id")

    groups = {
        "random": df,
        "small_fish": df[df["best_area"] < 0.05],
        "huge_box": df[df["best_area"] > 0.9],
        "many_boxes": df[df["n_boxes"] >= 3],
        "low_score": df[df["best_score"] < 0.1],
        "manual_no_fish_or_small": df[df["exclusion_reason"].isin(["no_fish", "too_small"])],
        "manual_multiple_species": df[df["exclusion_reason"] == "multiple_species"],
    }
    out_dir = INTERIM_DIR / "detection_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=14)
    for name, frame in groups.items():
        if frame.empty:
            print(f"{name}: no photos")
            continue
        sample = frame.sample(n=min(COLS * ROWS, len(frame)), random_state=0)
        make_sheet(sample, font, out_dir / f"{name}.jpg")
        print(f"{name}: {len(frame)} photos, sheet saved")


if __name__ == "__main__":
    main()