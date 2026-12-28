"""Inference core: embed a photo, classify it by neighbour voting, find similar fish."""
import json

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from fishfinder.models.backbone import build_transform
from fishfinder.models.embedder import load_embedder
from fishfinder.utils.config import load_classes
from fishfinder.utils.paths import ARTIFACTS_DIR

VOTE_TEMPERATURE = 0.07  # the same temperature as in the kNN evaluation
DEFAULT_INDEX = "dinov2b_arcface_336"
MIN_SIMILARITY = 0.73 # Calibrated on the validation fold for this model: recalibrate after changing the model.


class FishPredictor:
    """Loads a fine-tuned embedder together with its FAISS index and photo metadata."""

    def __init__(self, index_name: str, device: str | None = None):
        index_dir = ARTIFACTS_DIR / "index" / index_name
        info = json.loads((index_dir / "info.json").read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, cfg = load_embedder(info["checkpoint"], self.device)
        self.transform = build_transform(self.model.backbone, cfg["input_size"], "squash")
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        self.meta = pd.read_csv(index_dir / "meta.csv")
        self.photo_classes = self.meta["class_index"].to_numpy()
        self.classes = load_classes()

    @torch.inference_mode()
    def embed(self, image: Image.Image) -> np.ndarray:
        """L2-normalized embedding of one photo, shape (1, dim)."""
        image = ImageOps.exif_transpose(image).convert("RGB")  # apply the camera rotation
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16):
            return self.model(tensor).float().cpu().numpy()

    def predict(self, image: Image.Image, n_classes: int = 3, n_vote: int = 10,
                n_similar: int = 5) -> dict:
        """Top classes by weighted neighbour vote, plus the most similar distinct photos."""
        query = self.embed(image)
        sims, ids = self.index.search(query, min(50, self.index.ntotal))
        sims, ids = sims[0], ids[0]

        # Weighted vote of the n_vote nearest photos: closer neighbours count more.
        weights = np.exp(sims[:n_vote] / VOTE_TEMPERATURE)
        votes = np.bincount(self.photo_classes[ids[:n_vote]], weights=weights,
                            minlength=len(self.classes))
        probabilities = votes / votes.sum()
        predictions = [
            {"class_id": self.classes[c]["id"], "name_ru": self.classes[c]["name_ru"],
             "name_en": self.classes[c]["name_en"], "probability": float(probabilities[c])}
            for c in np.argsort(-probabilities)[:n_classes]
        ]

        # Similar photos: at most one per observation, so the list is not filled with near-duplicates.
        similar, seen = [], set()
        for sim, idx in zip(sims, ids):
            row = self.meta.iloc[int(idx)]
            if row["observation_id"] in seen:
                continue
            seen.add(row["observation_id"])
            similar.append({
                "name_ru": self.classes[int(row["class_index"])]["name_ru"],
                "similarity": float(sim),
                "local_path": row["local_path"],
                "attribution": str(row["attribution"]),
                "license": str(row["license"]),
                "observation_url": row["observation_url"],
            })
            if len(similar) == n_similar:
                break
        return {"predictions": predictions, "similar": similar, "top_similarity": float(sims[0]),
                "confident": bool(sims[0] >= MIN_SIMILARITY)}
