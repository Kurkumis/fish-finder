"""Compare uncertainty signals: model confidence versus detector features."""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fishfinder.data_pipeline.detections import load_detections
from fishfinder.utils.paths import ARTIFACTS_DIR, PROCESSED_DIR

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5)


def accuracy_at_coverage(score: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    """Accuracy over the `coverage` share of photos with the highest score and over the rejected rest."""
    k = int(len(score) * coverage)
    order = np.argsort(-score)
    best, worst = order[:k], order[k:]
    acc_best = float(correct[best].mean()) if len(best) > 0 else None
    acc_worst = float(correct[worst].mean()) if len(worst) > 0 else None
    return acc_best, acc_worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="dinov2_b_448")
    parser.add_argument("--crop-mode", default="squash")
    args = parser.parse_args()

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    ids = df["photo_id"].to_numpy()
    detections = load_detections()[["photo_id", "n_boxes", "best_score", "best_area"]]
    df = df.merge(detections, on="photo_id", how="left")
    assert (df["photo_id"].to_numpy() == ids).all()  # row order must match the saved predictions

    oof = np.load(ARTIFACTS_DIR / "oof" / args.crop_mode / f"{args.tag}.npz")
    proba = oof["proba"]
    top2 = np.sort(proba, axis=1)[:, -2:]  # columns: second best, best
    df["max_prob"] = top2[:, 1]
    df["margin"] = top2[:, 1] - top2[:, 0]
    df["correct"] = proba.argmax(axis=1) == df["class_index"].to_numpy()
    dev = df[oof["dev_mask"]].reset_index(drop=True)
    dev["log_area"] = np.log(dev["best_area"] + 1e-3)

    signals = {
        "model: max_prob": ["max_prob"],
        "model: max_prob + margin": ["max_prob", "margin"],
        "detector: score, area, boxes": ["best_score", "log_area", "n_boxes"],
        "model + detector": ["max_prob", "margin", "best_score", "log_area", "n_boxes"],
    }

    correct = dev["correct"].to_numpy()
    folds = dev["fold"].to_numpy()
    rows = []
    for name, columns in signals.items():
        # Predict "is the model's answer correct?" with cross-validation over the
        # observer-grouped folds, so no photo is scored by a model that saw its observer.
        p_correct = np.zeros(len(dev))
        for fold in np.unique(folds):
            test = folds == fold
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            clf.fit(dev.loc[~test, columns], correct[~test])
            p_correct[test] = clf.predict_proba(dev.loc[test, columns])[:, 1]
        row = {"signal": name, "roc-auc": round(roc_auc_score(correct, p_correct), 3)}
        for coverage in COVERAGES:
            acc_best, acc_worst = accuracy_at_coverage(p_correct, correct, coverage)
            key = f"acc@{round(coverage * 100)}%"
            row[key] = round(acc_best, 3) if acc_best is not None else np.nan
            if coverage < 1.0:
                negative_key = f"rej@{round((1 - coverage) * 100)}%"
                row[negative_key] = round(acc_worst, 3) if acc_worst is not None else np.nan
        rows.append(row)

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()