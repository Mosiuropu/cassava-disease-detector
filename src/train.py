"""
Cassava Disease Classifier - Training Script
=============================================
Transfer learning with EfficientNet-B0 on 21k expert-labeled leaf images.
Tuned for free GPU training on Kaggle/Colab.

Improvements over a plain baseline:
  - Class weights (the dataset is imbalanced; cmd holds ~61% of images)
  - Per-class precision/recall/F1 in the final report
  - Early stopping on validation macro F1 (robust to imbalance)
  - Gradient clipping, label smoothing, cosine LR schedule

Usage (local):
    python src/train.py --data_dir data/split --epochs 20 --batch_size 32

Usage (Kaggle):
    !python src/train.py --data_dir /kaggle/input/cassava-split --epochs 20
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, models

from preprocess import get_train_transforms, get_val_transforms


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TransformedDataset(datasets.ImageFolder):
    """ImageFolder with Albumentations transforms."""

    def __init__(self, root, transform=None, **kwargs):
        super().__init__(root, **kwargs)
        self.transform = transform

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = self.loader(path)
        image = np.array(image)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if self.transform:
            image = self.transform(image=image)["image"]
        if isinstance(image, np.ndarray):
            # Albumentations returns HWC numpy arrays (Normalize does not
            # transpose). PyTorch models need CHW float tensors.
            image = torch.from_numpy(image).permute(2, 0, 1).float().contiguous()
        return image, label


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(
    num_classes: int,
    model_name: str = "efficientnet_b0",
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build a transfer learning model with a fresh classifier head."""
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes),
        )
    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes),
        )
    elif model_name == "mobilenet_v3":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        class_names: list,
        device: str = "auto",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        label_smoothing: float = 0.1,
        class_weights=None,
        test_loader: DataLoader = None,
        config: dict = None,
        use_amp: bool = True,
    ):
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        else:
            self.device = torch.device(device)

        print(f"🖥️  Device: {self.device}")
        if self.device.type == "cuda":
            print(f"   GPU: {torch.cuda.get_device_name(0)}")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config or {}
        self.num_classes = num_classes
        self.class_names = class_names

        # Class weights counter the imbalance (cmd ~61% of images)
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
            class_weights = class_weights.to(self.device)
            print(f"   Class weights: {class_weights.tolist()}")

        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=label_smoothing
        )
        self.optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.learning_rate = learning_rate
        self.scheduler = None

        # Mixed precision (float16) speeds up GPU training about 3x
        self.use_amp = use_amp and self.device.type == "cuda"
        if self.use_amp:
            self.scaler = torch.amp.GradScaler("cuda")
            print("   AMP: on (float16)")
        else:
            self.scaler = None

        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "val_f1": [], "learning_rate": [],
        }
        self.best_val_f1 = -1.0
        self.best_model_state = None
        self.patience_counter = 0

    def train_epoch(self):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        return running_loss / total, correct / total

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []
        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return running_loss / total, correct / total, f1, all_preds, all_labels

    def save_checkpoint(self, state_dict, path: Path):
        torch.save({"state_dict": state_dict, "config": self.config}, path)

    def train(self, num_epochs: int = 20, patience: int = 7, save_dir: str = "models"):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n🚀 Training for up to {num_epochs} epochs (patience {patience})")
        print("-" * 60)

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, num_epochs),
            eta_min=self.learning_rate * 0.01,
        )

        start = time.time()
        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, val_f1, _, _ = self.validate()
            self.scheduler.step()
            lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)
            self.history["learning_rate"].append(lr)

            improved = ""
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.save_checkpoint(self.best_model_state, save_dir / "best_model.pth")
                self.patience_counter = 0
                improved = " ★ BEST"
            else:
                self.patience_counter += 1

            print(
                f"  Epoch {epoch:3d}/{num_epochs} | "
                f"Train: {train_loss:.4f}/{train_acc:.1%} | "
                f"Val: {val_loss:.4f}/{val_acc:.1%}/F1 {val_f1:.3f} | "
                f"LR {lr:.1e} | {time.time() - t0:.1f}s{improved}"
            )

            self.save_checkpoint(
                {k: v.cpu().clone() for k, v in self.model.state_dict().items()},
                save_dir / "last_model.pth",
            )

            if self.patience_counter >= patience:
                print(f"\n⚠️  Early stopping at epoch {epoch}")
                break

        print(f"\n✅ Done in {(time.time() - start) / 60:.1f} minutes. Best val F1: {self.best_val_f1:.3f}")

        if self.best_model_state:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in self.best_model_state.items()}
            )
        return self.history

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Full metrics on the test set, including per-class precision."""
        split = "test" if self.test_loader is not None else "val"
        loader = self.test_loader if self.test_loader is not None else self.val_loader

        self.model.eval()
        all_preds, all_labels = [], []
        for images, labels in loader:
            images = images.to(self.device)
            outputs = self.model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        report = classification_report(
            all_labels,
            all_preds,
            labels=list(range(self.num_classes)),
            target_names=self.class_names,
            digits=3,
            zero_division=0,
        )
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(self.num_classes)))

        # Per-class precision (the number that answers "how trustworthy is a label")
        per_class_precision = precision_score(
            all_labels, all_preds, average=None,
            labels=list(range(self.num_classes)), zero_division=0,
        )
        per_class_recall = recall_score(
            all_labels, all_preds, average=None,
            labels=list(range(self.num_classes)), zero_division=0,
        )

        metrics = {
            "split": split,
            "num_images": int(len(all_labels)),
            "accuracy": float(np.mean(all_preds == all_labels)),
            "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
            "macro_precision": float(precision_score(all_labels, all_preds, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(all_labels, all_preds, average="macro", zero_division=0)),
            "per_class_precision": {
                name: float(v) for name, v in zip(self.class_names, per_class_precision)
            },
            "per_class_recall": {
                name: float(v) for name, v in zip(self.class_names, per_class_recall)
            },
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

        print(f"\n📊 Final metrics ({split} set, {len(all_labels)} images):")
        print(f"   Accuracy:       {metrics['accuracy']:.1%}")
        print(f"   Macro F1:       {metrics['macro_f1']:.3f}")
        print(f"   Macro precision: {metrics['macro_precision']:.3f}")
        print(f"\n   Per-class precision (share of '{split}' predictions that were right):")
        for name, v in metrics["per_class_precision"].items():
            print(f"     {name:<10} {v:.3f}")
        print(f"\n{report}")
        return metrics


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def create_dataloaders(data_dir: Path, batch_size=32, img_size=384, num_workers=2):
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    train_dataset = TransformedDataset(train_dir, transform=get_train_transforms(img_size))
    val_dataset = TransformedDataset(val_dir, transform=get_val_transforms(img_size))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    test_loader = None
    if test_dir.exists():
        test_dataset = TransformedDataset(test_dir, transform=get_val_transforms(img_size))
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

    class_names = train_dataset.classes
    print(f"\n📁 Dataset: {len(train_dataset)} train / {len(val_dataset)} val", end="")
    if test_loader:
        print(f" / {len(test_dataset)} test images")
    else:
        print(" (no test folder; final score will come from val and be too high)")
    print(f"   Classes: {class_names}")

    # Class weights from the train counts (inverse frequency, capped)
    counts = np.bincount([s[1] for s in train_dataset.samples], minlength=len(class_names))
    total = counts.sum()
    weights = total / (len(class_names) * np.maximum(counts, 1))
    print(f"   Train class counts: {counts.tolist()}")
    print(f"   Class weights (rounded): {[round(w, 2) for w in weights.tolist()]}")

    return train_loader, val_loader, test_loader, class_names, weights.tolist()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_history(history: dict, save_dir: str = "results"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        epochs = range(1, len(history["train_loss"]) + 1)

        axes[0].plot(epochs, history["train_loss"], "b-", label="Train")
        axes[0].plot(epochs, history["val_loss"], "r-", label="Val")
        axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["train_acc"], "b-", label="Train")
        axes[1].plot(epochs, history["val_acc"], "r-", label="Val")
        axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

        axes[2].plot(epochs, history["val_f1"], "g-")
        axes[2].set_title("Val Macro F1"); axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"📈 Saved {save_dir}/training_curves.png")
    except ImportError:
        print("matplotlib missing; skipped plots")


def plot_confusion_matrix(cm, class_names, save_dir="results"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names, yticklabels=class_names,
            ylabel="True", xlabel="Predicted", title="Confusion Matrix",
        )
        thresh = cm.max() / 2.0
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(
                    j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > thresh else "black",
                )
        plt.tight_layout()
        plt.savefig(save_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"📊 Saved {save_dir}/confusion_matrix.png")
    except ImportError:
        print("matplotlib missing; skipped confusion matrix plot")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train Cassava Disease Classifier")
    parser.add_argument("--data_dir", type=str, default="data/split")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                        choices=["efficientnet_b0", "resnet50", "mobilenet_v3"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=384)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--no_class_weights", action="store_true",
                        help="Disable inverse-frequency class weights")
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable mixed-precision training")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        print("   Run data_download.py, then preprocess.py.")
        return

    print("\n🥔 CASSAVA DISEASE CLASSIFIER - TRAINING")
    print("=" * 60)

    train_loader, val_loader, test_loader, class_names, weights = create_dataloaders(
        data_dir, args.batch_size, args.img_size
    )

    model = build_model(
        num_classes=len(class_names),
        model_name=args.model,
        pretrained=True,
        dropout=args.dropout,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🔧 Model {args.model}: {total_params:,} params")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=len(class_names),
        class_names=class_names,
        learning_rate=args.lr,
        device=args.device,
        test_loader=test_loader,
        class_weights=None if args.no_class_weights else weights,
        use_amp=not args.no_amp,
        config={
            "model_name": args.model,
            "num_classes": len(class_names),
            "class_names": list(class_names),
            "img_size": args.img_size,
            "dropout": args.dropout,
            "class_weights": None if args.no_class_weights else weights,
        },
    )

    history = trainer.train(
        num_epochs=args.epochs,
        patience=args.patience,
        save_dir=args.save_dir,
    )

    metrics = trainer.evaluate()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "metrics.json", "w") as f:
        json.dump({k: v for k, v in metrics.items() if k != "classification_report"}, f, indent=2)
    with open(results_dir / "classification_report.txt", "w") as f:
        f.write(metrics["classification_report"])

    plot_history(history, args.results_dir)
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), class_names, args.results_dir)

    print(f"\n✅ Artifacts saved:")
    print(f"   Model:  {args.save_dir}/best_model.pth")
    print(f"   Metrics: {results_dir}/metrics.json (per-class precision inside)")


if __name__ == "__main__":
    main()