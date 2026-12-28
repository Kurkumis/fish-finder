"""Evaluate the serving path (FishPredictor) on the validation or test fold.

The index must contain training photos only, so a query can never find itself.
All photos of the fold are used, including unusable ones.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from tqdm import tqdm

from fishfinder.core.predictor import FishPredictor
from fishfinder.data_pipeline.detections import load_detections
from fishfinder.utils.config import load_classes
from fishfinder.utils.paths import ARTIFACTS_DIR, INAT_RAW_DIR, PROCESSED_DIR

SPLIT_FOLD = {"val": 1, "test": 0}
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)
SIGNALS = ("prob", "similarity", "margin")


def accuracy_at_coverage(score: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    """Accuracy over the `coverage` share of photos with the highest confidence."""
    k = int(len(score) * coverage)
    return float(correct[np.argsort(-score)[:k]].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="evaluation index (training photos only)")
    parser.add_argument("--split", choices=list(SPLIT_FOLD), required=True)
    parser.add_argument("--signal", choices=SIGNALS, default="prob",
                        help="confidence signal used for the 'not sure' threshold")
    parser.add_argument("--threshold", type=float, default=None,
                        help="apply this threshold to the chosen signal (fixed on validation)")
    args = parser.parse_args()
    if args.split == "test":
        print("NOTE: the test fold must be used once, for the final model and a threshold fixed on validation.")

    classes = load_classes()
    class_index = {c["id"]: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    df = df[df["fold"] == SPLIT_FOLD[args.split]].reset_index(drop=True)
    predictor = FishPredictor(args.index)

    rows = []
    for row in tqdm(df.itertuples(), total=len(df), desc=f"{args.split} photos"):
        with Image.open(INAT_RAW_DIR / row.local_path) as image:
            result = predictor.predict(image)
        top = result["predictions"]
        rows.append({
            "photo_id": row.photo_id,
            "class_id": row.class_id,
            "position": row.position,
            "true": row.class_index,
            "pred": class_index[top[0]["class_id"]],
            "top3": [class_index[p["class_id"]] for p in top],
            "prob": top[0]["probability"],
            "margin": top[0]["probability"] - top[1]["probability"],
            "similarity": result["top_similarity"],
        })

    res = pd.DataFrame(rows)
    res["correct"] = res["pred"] == res["true"]
    res["correct3"] = [t in top3 for t, top3 in zip(res["true"], res["top3"])]
    res = res.merge(load_detections()[["photo_id", "best_area"]], on="photo_id", how="left")
    res.drop(columns="top3").to_csv(
        ARTIFACTS_DIR / "index" / args.index / f"eval_{args.split}.csv", index=False)

    print(f"\n{args.split}: {len(res)} photos")
    print(f"top-1 accuracy {res['correct'].mean():.3f} | top-3 accuracy {res['correct3'].mean():.3f} "
          f"| macro recall {balanced_accuracy_score(res['true'], res['pred']):.3f}")

    print("\nAccuracy by photo position (0 = the primary photo of an observation):")
    print(res.groupby("position")["correct"].agg(n="size", accuracy="mean").round(3).to_string())

    bins = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    print("\nAccuracy by the share of the photo covered by the fish:")
    by_area = res.groupby(pd.cut(res["best_area"], bins, include_lowest=True), observed=True)
    print(by_area["correct"].agg(n="size", accuracy="mean").round(3).to_string())

    print("\nRecall per class:")
    print(res.groupby("class_id")["correct"].agg(n="size", recall="mean").round(3).to_string())

    confusion = pd.crosstab(res["true"], res["pred"], normalize="index").reindex(
        index=range(n_classes), columns=range(n_classes), fill_value=0)
    pairs = sorted(((confusion.loc[t, p], t, p)
                    for t in range(n_classes) for p in range(n_classes) if t != p), reverse=True)
    print("\nMost frequent confusions (share of the true class):")
    for share, t, p in pairs[:8]:
        print(f"  {classes[t]['id']:>20} -> {classes[p]['id']:<20} {share:.2f}")

    correct = res["correct"].to_numpy()
    table = []
    for name in SIGNALS:
        score = res[name].to_numpy()
        entry = {"signal": name, "roc-auc": round(roc_auc_score(correct, score), 3)}
        for c in COVERAGES:
            entry[f"acc@{round(c * 100)}%"] = round(accuracy_at_coverage(score, correct, c), 3)
        table.append(entry)
    print("\nHow well each signal predicts a correct answer:")
    print(pd.DataFrame(table).to_string(index=False))

    score = res[args.signal].to_numpy()
    if args.threshold is None:
        print(f"\nThresholds for the signal '{args.signal}' (answered = confidence >= threshold):")
        for c in COVERAGES:
            threshold = float(np.quantile(score, 1 - c))
            answered = score >= threshold
            line = f"  coverage {c:.0%}: threshold {threshold:.3f}, accuracy on answered {correct[answered].mean():.3f}"
            if not answered.all():
                line += f", on 'not sure' {correct[~answered].mean():.3f}"
            print(line)
    else:
        answered = score >= args.threshold
        print(f"\nThreshold {args.threshold} on '{args.signal}': coverage {answered.mean():.1%}, "
              f"accuracy on answered {correct[answered].mean():.3f}, "
              f"on 'not sure' {correct[~answered].mean():.3f}")


if __name__ == "__main__":
    main()