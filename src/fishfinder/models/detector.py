"""Zero-shot fish detector based on OWLv2."""
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"
DEFAULT_QUERY = "a photo of a fish"


class FishDetector:
    """Finds fish with a text query; returns boxes in original pixel coordinates."""

    def __init__(self, model_name: str = DEFAULT_MODEL, query: str = DEFAULT_QUERY,
                 device: str = "cuda"):
        self.device = torch.device(device)
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name).to(self.device).eval()
        # The text query is encoded once and reused for every image.
        tokens = self.processor.tokenizer([query], padding="max_length", max_length=16,
                                          return_tensors="pt")
        self.input_ids = tokens["input_ids"].to(self.device)
        self.attention_mask = tokens["attention_mask"].to(self.device)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Pad to a square, resize to the model's input size and normalize (CPU work)."""
        return self.processor.image_processor(images=image, return_tensors="pt")["pixel_values"][0]

    @torch.inference_mode()
    def detect(
        self,
        pixel_values: torch.Tensor,
        sizes: list[tuple[int, int]],
        score_threshold: float = 0.05,
        max_boxes: int = 5,
        nms_iou: float = 0.5,
    ) -> list[list[dict]]:
        """Detect fish in a batch of preprocessed images.

        `sizes` holds the original (width, height) of every image. Returns, for each
        image, up to `max_boxes` dicts {"box": [x0, y0, x1, y1], "score": float},
        sorted by decreasing score.
        """
        batch = pixel_values.shape[0]
        with torch.autocast(self.device.type, dtype=torch.float16,
                            enabled=self.device.type == "cuda"):
            outputs = self.model(
                input_ids=self.input_ids.expand(batch, -1),
                attention_mask=self.attention_mask.expand(batch, -1),
                pixel_values=pixel_values.to(self.device),
            )
        all_scores = outputs.logits[..., 0].float().sigmoid()  # (batch, num_boxes)
        all_boxes = outputs.pred_boxes.float()  # (batch, num_boxes, 4): center x/y, width, height

        results = []
        for scores, boxes, (width, height) in zip(all_scores, all_boxes, sizes):
            # The model sees the image padded to a square (padding at the bottom/right);
            # box coordinates are relative to that square, whose side is max(width, height).
            side = max(width, height)
            cx, cy, bw, bh = boxes.unbind(-1)
            xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1) * side
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, width)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, height)

            keep = scores >= score_threshold
            xyxy, scores = xyxy[keep], scores[keep]
            order = nms(xyxy, scores, nms_iou)[:max_boxes]  # drop heavily overlapping boxes
            results.append([{"box": xyxy[i].tolist(), "score": float(scores[i])} for i in order])
        return results