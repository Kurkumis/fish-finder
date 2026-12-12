"""Relate detector output to classification accuracy and to the manual exclusion labels."""
import argparse

import numpy as np
import pandas as pd

from fishfinder.data_pipeline.detections import load_detections
from fishfinder.utils.paths import ARTIFACTS_DIR, PROCESSED_DIR


def accuracy_by_bin(frame: pd.DataFrame, column: str, bins: list[float]) -> pd.DataFrame:
    """Out-of-fold accuracy and photo count inside bins of a numeric column."""
    groups = pd.cut(frame[column], bins=bins, include_lowest=True)
    return frame.groupby(groups, observed=True)["correct"].agg(n="size", accuracy="mean").round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--crop-mode", default="squash")
    args = parser.parse_args()

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    ids = df["photo_id"].to_numpy()
    df = df.merge(load_detections()[["photo_id", "n_boxes", "best_score", "best_area"]],
                  on="photo_id", how="left")
    assert (df["photo_id"].to_numpy() == ids).all()  # row order must match the saved predictions

    oof = np.load(ARTIFACTS_DIR / "oof" / args.crop_mode / f"{args.tag}.npz")
    df["correct"] = oof["proba"].argmax(axis=1) == df["class_index"].to_numpy()
    dev = df[oof["dev_mask"]]

    print("Out-of-fold accuracy by the best box's share of the photo area:")
    print(accuracy_by_bin(dev, "best_area", [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]).to_string())
    print("\nOut-of-fold accuracy by the best box score:")
    print(accuracy_by_bin(dev, "best_score", [0, 0.1, 0.2, 0.3, 0.5, 1.0]).to_string())

    # How does the detector behave on photos that were manually labelled?
    dev = dev.assign(label=dev["exclusion_reason"].fillna("kept"))
    summary = dev.groupby("label").agg(
        n=("photo_id", "size"),
        no_box=("best_score", lambda s: (s < 0.1).mean()),  # share without a box of score >= 0.1
        many_boxes=("n_boxes", lambda s: (s >= 2).mean()),  # share with 2+ confident boxes
        median_area=("best_area", "median"),
        median_score=("best_score", "median"),
        accuracy=("correct", "mean"),
    ).round(3)
    print("\nDetector output by manual label ('kept' = photos not excluded):")
    print(summary.to_string())


if __name__ == "__main__":
    main()