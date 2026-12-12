"""Helpers for working with the saved detector output."""
import json

import pandas as pd

from fishfinder.utils.paths import INTERIM_DIR


def load_detections(score_threshold: float = 0.3) -> pd.DataFrame:
    """Read detections.csv and add summary columns.

    Added columns: n_boxes (boxes with score >= threshold), best_score, and
    best_area (the best box's share of the photo area; 0 if there is no box).
    """
    det = pd.read_csv(INTERIM_DIR / "detections.csv")
    parsed = det["boxes"].map(json.loads)
    det["n_boxes"] = [sum(b["score"] >= score_threshold for b in boxes) for boxes in parsed]
    det["best_score"] = [boxes[0]["score"] if boxes else 0.0 for boxes in parsed]

    def area_share(boxes: list, width: int, height: int) -> float:
        if not boxes:
            return 0.0
        x0, y0, x1, y1 = boxes[0]["box"]  # boxes are sorted by score
        return (x1 - x0) * (y1 - y0) / (width * height)

    det["best_area"] = [
        area_share(boxes, w, h) for boxes, w, h in zip(parsed, det["width"], det["height"])
    ]
    return det