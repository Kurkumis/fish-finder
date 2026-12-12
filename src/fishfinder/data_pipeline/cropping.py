"""Detector-based cropping of fish photos."""
import json

import pandas as pd
from PIL import Image

from fishfinder.utils.paths import INTERIM_DIR

# Mean ImageNet colour: it becomes zero after normalization, so the padding is neutral for the model.
PAD_COLOR = (124, 116, 104)


class FishCropper:
    """Prepares a photo using the saved detector boxes.

    Modes:
      full_pad   - no detector: pad the whole photo to a square (control experiment)
      box_squash - crop to the best box; the later resize to a square squashes it
      box_pad    - crop to the best box and pad the result to a square (aspect ratio kept)

    The box is expanded by `margin` (a share of its width/height) on every side.
    If no box reaches `min_score`, the whole photo is used instead.
    """

    def __init__(self, mode: str, margin: float = 0.1, min_score: float = 0.1):
        assert mode in ("full_pad", "box_squash", "box_pad"), mode
        self.mode = mode
        self.margin = margin
        self.min_score = min_score
        detections = pd.read_csv(INTERIM_DIR / "detections.csv")
        self.boxes = {
            int(photo_id): json.loads(boxes)
            for photo_id, boxes in zip(detections["photo_id"], detections["boxes"])
        }

    def __call__(self, image: Image.Image, photo_id: int) -> Image.Image:
        width, height = image.size
        rect = (0, 0, width, height)  # default: the whole photo
        boxes = self.boxes.get(photo_id, [])
        if self.mode != "full_pad" and boxes and boxes[0]["score"] >= self.min_score:
            x0, y0, x1, y1 = boxes[0]["box"]  # boxes are sorted by score
            dx, dy = (x1 - x0) * self.margin, (y1 - y0) * self.margin
            rect = (max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy))
        rect = tuple(round(v) for v in rect)
        if rect[2] <= rect[0] or rect[3] <= rect[1]:  # degenerate box: fall back to the photo
            rect = (0, 0, width, height)

        cropped = image.crop(rect)
        if self.mode == "box_squash":
            return cropped
        side = max(cropped.size)
        canvas = Image.new("RGB", (side, side), PAD_COLOR)
        canvas.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
        return canvas
