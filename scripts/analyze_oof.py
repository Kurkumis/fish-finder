"""Analyze out-of-fold predictions: confusions, effect of photo position, suspicious photos."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import confusion_matrix

from fishfinder.utils.config import load_classes
from fishfinder.utils.paths import (
    ARTIFACTS_DIR, INAT_RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR,
)

THUMB, COLS = 660, 5  # thumbnail size and number of columns on a review sheet


def make_sheet(group: pd.DataFrame, class_ids: list[str], font, path, blind: bool = False) -> None:
    """Save a grid of photos; each is captioned with its ID, own-class probability and prediction."""
    n_rows = -(-len(group) // COLS)  # ceiling division
    sheet = Image.new("RGB", (COLS * THUMB, n_rows * THUMB), "white")
    draw = ImageDraw.Draw(sheet)
    for k, row in enumerate(group.itertuples()):
        x0, y0 = (k % COLS) * THUMB, (k // COLS) * THUMB
        with Image.open(INAT_RAW_DIR / row.local_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((THUMB, THUMB))
            sheet.paste(img, (x0 + (THUMB - img.width) // 2, y0 + (THUMB - img.height) // 2))
        caption = f"{row.photo_id}" if blind else f"{row.photo_id}  p={row.p_true:.2f}\npred: {class_ids[row.pred]}"
        draw.rectangle([x0, y0, x0 + THUMB, y0 + (18 if blind else 34)], fill=(0, 0, 0))
        draw.text((x0 + 3, y0 + 2), caption, fill="white", font=font)
    sheet.save(path, quality=85)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="vit_base_patch14_dinov2.lvd142m")
    parser.add_argument("--crop-mode", default="squash")
    parser.add_argument("--per-class", type=int, default=15,
                        help="how many suspicious photos to export per class")
    parser.add_argument("--control", action="store_true", help="export a blind random control sample")
    args = parser.parse_args()

    class_ids = [c["id"] for c in load_classes()]
    n = len(class_ids)
    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    oof = np.load(ARTIFACTS_DIR / "oof" / args.crop_mode / f"{args.tag}.npz")
    proba, dev_mask = oof["proba"], oof["dev_mask"]

    y = df["class_index"].to_numpy()
    df["pred"] = proba.argmax(axis=1)
    df["pred_class"] = [class_ids[i] for i in df["pred"]]
    df["p_true"] = proba[np.arange(len(df)), y]  # probability given to the labelled class
    df["p_pred"] = proba.max(axis=1)
    dev = df[dev_mask].copy()  # only photos that have an out-of-fold prediction
    dev["correct"] = dev["pred"] == dev["class_index"]
    print(f"Out-of-fold accuracy on {len(dev)} photos: {dev['correct'].mean():.3f}")

    if args.control:
        out_dir = INTERIM_DIR / "review_sheets_control"
        out_dir.mkdir(parents=True, exist_ok=True)
        font = ImageFont.load_default(size=13)
        sample = dev.groupby("class_index", group_keys=False).sample(n=5, random_state=0)
        for k in range(0, len(sample), 25):
            make_sheet(sample.iloc[k : k + 25], class_ids, font,
                       out_dir / f"control_{k // 25 + 1}.jpg", blind=True)
        print(f"Blind control sheets saved to {out_dir}")
        sample[["photo_id"]].to_csv(INTERIM_DIR / "control_sample.csv", index=False)
        return

    # 1. Does the position of the photo inside its observation matter?
    print("\nAccuracy by photo position (0 = the observation's primary photo):")
    print(dev.groupby("position")["correct"].agg(["mean", "size"]).round(3).to_string())

    # 2. Confusion matrix (rows: true class, columns: predicted class).
    cm = confusion_matrix(dev["class_index"], dev["pred"], labels=range(n), normalize="true")
    pairs = sorted(((cm[i, j], i, j) for i in range(n) for j in range(n) if i != j), reverse=True)
    print("\nMost frequent confusions (share of the true class predicted as the other class):")
    for share, i, j in pairs[:12]:
        print(f"  {class_ids[i]:>20} -> {class_ids[j]:<20} {share:.2f}")

    fig_dir = REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 10))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), class_ids, rotation=90)
    ax.set_yticks(range(n), class_ids)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / f"confusion_{args.tag}.png", dpi=150)
    plt.close(fig)

    # 3. Suspicious photos: those that get the lowest probability for their own label.
    out_dir = INTERIM_DIR / "review_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=13)
    picked = []
    for class_index, class_id in enumerate(class_ids):
        group = dev[dev["class_index"] == class_index].nsmallest(args.per_class, "p_true")
        make_sheet(group, class_ids, font, out_dir / f"{class_id}.jpg")
        picked.append(group)
    columns = ["photo_id", "class_id", "pred_class", "p_true", "p_pred", "position",
               "observation_url", "local_path"]
    pd.concat(picked)[columns].to_csv(INTERIM_DIR / "review_candidates.csv", index=False)
    print(f"\nReview sheets saved to {out_dir}")


if __name__ == "__main__":
    main()