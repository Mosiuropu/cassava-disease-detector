"""
Cassava Disease Predictor
=========================
Load a trained model and predict disease from a leaf photo.

Uses test-time augmentation (TTA): the image is predicted several times
with flips, and the probabilities are averaged. This usually adds
1-2% accuracy for free.

Usage:
    python src/predict.py --image path/to/leaf.jpg --model models/best_model.pth
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from disease_db import (
    DISEASE_CLASSES,
    confidence_label,
    format_treatment_advice,
    get_disease_info,
)
from preprocess import get_val_transforms
from train import build_model


class CassavaPredictor:
    """Load a trained model and predict cassava leaf diseases."""

    def __init__(
        self,
        model_path: str,
        class_names_path: str = None,
        model_name: str = None,
        device: str = "auto",
        img_size: int = None,
        use_tta: bool = True,
    ):
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        config = {}
        state_dict = checkpoint
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            config = checkpoint.get("config") or {}

        self.model_name = model_name or config.get("model_name", "efficientnet_b0")
        self.img_size = img_size or config.get("img_size", 384)
        self.use_tta = use_tta

        if config.get("class_names"):
            self.class_names = list(config["class_names"])
        elif class_names_path and Path(class_names_path).exists():
            with open(class_names_path) as f:
                self.class_names = json.load(f)
        else:
            self.class_names = DISEASE_CLASSES

        self.num_classes = len(self.class_names)

        self.model = build_model(
            num_classes=self.num_classes,
            model_name=self.model_name,
            pretrained=False,
            dropout=config.get("dropout", 0.3),
        )
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = get_val_transforms(self.img_size)

        print(f"✅ Model loaded: {model_path}")
        print(f"   Architecture: {self.model_name} | TTA: {self.use_tta}")
        print(f"   Device: {self.device} | Classes: {self.num_classes}")

    def _to_tensor(self, img_np: np.ndarray) -> torch.Tensor:
        augmented = self.transform(image=img_np)["image"]
        if isinstance(augmented, np.ndarray):
            # Albumentations returns HWC numpy arrays; models need CHW.
            augmented = torch.from_numpy(augmented).permute(2, 0, 1).float().contiguous()
        return augmented.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> list:
        """Predict with TTA. Returns [{class, confidence, display_name, ...}]."""
        top_k = min(top_k, self.num_classes)

        img_np = np.array(image)
        if img_np.ndim == 2:
            img_np = np.stack([img_np] * 3, axis=-1)
        elif img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]

        probs_sum = torch.zeros(self.num_classes, device=self.device)
        n_views = 0

        # Original view
        outputs = self.model(self._to_tensor(img_np))
        probs_sum += F.softmax(outputs, dim=1)[0]
        n_views += 1

        if self.use_tta:
            # Horizontal flip
            outputs = self.model(self._to_tensor(img_np[:, ::-1, :].copy()))
            probs_sum += F.softmax(outputs, dim=1)[0]
            n_views += 1
            # Vertical flip
            outputs = self.model(self._to_tensor(img_np[::-1, :, :].copy()))
            probs_sum += F.softmax(outputs, dim=1)[0]
            n_views += 1

        probs = (probs_sum / n_views).cpu()

        top_probs, top_indices = probs.topk(top_k)
        results = []
        for prob, idx in zip(top_probs, top_indices):
            class_name = self.class_names[idx.item()]
            info = get_disease_info(class_name)
            results.append(
                {
                    "class": class_name,
                    "confidence": prob.item(),
                    "confidence_level": confidence_label(prob.item()),
                    "display_name": info["name"],
                    "disease_info": info,
                }
            )
        return results

    def predict_and_format(self, image: Image.Image) -> str:
        results = self.predict(image, top_k=1)
        return format_treatment_advice(results[0]["class"], results[0]["confidence"])


def main():
    parser = argparse.ArgumentParser(description="Cassava Disease Predictor")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/best_model.pth")
    parser.add_argument("--class_names", type=str, default="results/class_names.json")
    parser.add_argument("--model_arch", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    predictor = CassavaPredictor(
        model_path=args.model,
        class_names_path=args.class_names,
        model_name=args.model_arch,
        device=args.device,
        use_tta=not args.no_tta,
    )

    image = Image.open(args.image).convert("RGB")
    results = predictor.predict(image, top_k=args.top_k)

    print(f"\n🥔 Prediction for: {args.image}")
    print("=" * 60)
    for i, r in enumerate(results, 1):
        print(f"  #{i} {r['disease_info']['icon']} {r['display_name']}"
              f" — {r['confidence']:.1%} ({r['confidence_level']} confidence)")

    print("\n" + "=" * 60)
    print(predictor.predict_and_format(image))


if __name__ == "__main__":
    main()
