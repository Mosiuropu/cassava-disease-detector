"""
Prepare the cassava dataset for training.

Handles two input layouts:
  1. Kaggle/HuggingFace layout: train.csv + train_images/*.jpg
  2. Folder layout: data/raw/<class_name>/*.jpg

Does three things:
  - Stratified split into train/val/test (80/10/10)
  - Duplicate check (same file must not be in two classes)
  - Class counts report for every split

Also holds the Albumentations transforms used by train.py and predict.py.

Usage:
    python src/preprocess.py --raw data/raw --out data/split
"""

import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from disease_db import DISEASE_CLASSES, KAGGLE_LABEL_MAP

IMG_SIZE = 384


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def get_train_transforms(img_size: int = IMG_SIZE):
    """Training augmentations. Rich, because the dataset is only 21k images."""
    return A.Compose(
        [
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.7, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5)),
                    A.MotionBlur(blur_limit=5),
                ],
                p=0.2,
            ),
            A.GaussNoise(p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                p=0.3,
            ),
            A.Normalize(),
        ]
    )


def get_val_transforms(img_size: int = IMG_SIZE):
    """Validation/test transforms. Deterministic."""
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(),
        ]
    )


# ---------------------------------------------------------------------------
# Duplicate check
# ---------------------------------------------------------------------------
def file_md5(path: Path) -> str:
    """MD5 hash of a file, used to find exact duplicate images."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_duplicates(class_files: dict) -> list:
    """Fail if the same file content appears under two different labels."""
    seen = {}
    clashes = []
    for class_name, files in class_files.items():
        for f in files:
            digest = file_md5(f)
            if digest in seen and seen[digest][1] != class_name:
                clashes.append((f, seen[digest][0], class_name, seen[digest][1]))
            elif digest not in seen:
                seen[digest] = (f, class_name)
    return clashes


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def build_class_index(raw_dir: Path):
    """
    Return {class_name: [Path, ...]} for either layout.
    Raises a clear error if nothing is found.
    """
    csv_path = raw_dir / "train.csv"
    images_dirs = [
        raw_dir / "train_images",
        raw_dir,  # some mirrors unpack flat
    ]

    class_files = {c: [] for c in DISEASE_CLASSES}

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        image_col = "image_id" if "image_id" in df.columns else df.columns[0]
        label_col = "label" if "label" in df.columns else df.columns[1]
        # Build a map of filename -> path for all images under raw_dir
        image_map = {}
        for img_path in raw_dir.rglob("*.jpg"):
            image_map[img_path.name] = img_path
        for img_path in raw_dir.rglob("*.jpeg"):
            image_map[img_path.name] = img_path
        for img_path in raw_dir.rglob("*.png"):
            image_map[img_path.name] = img_path
        print(f"  Found {len(image_map)} images under {raw_dir}")
        for images_dir in images_dirs:
            if images_dir.exists():
                for _, row in df.iterrows():
                    name = str(row[image_col])
                    if not Path(name).suffix:
                        name = name + ".jpg"
                    if name in image_map:
                        class_files[KAGGLE_LABEL_MAP[int(row[label_col])]].append(image_map[name])
                break
        total = sum(len(v) for v in class_files.values())
        if total == 0:
            raise SystemExit(
                f"Found {csv_path} but no images. Check the train_images folder. "
                f"Images found: {len(image_map)}"
            )
        return class_files

    # Folder layout
    for class_name in DISEASE_CLASSES:
        d = raw_dir / class_name
        if d.exists():
            class_files[class_name] = sorted(
                p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
    total = sum(len(v) for v in class_files.values())
    if total == 0:
        raise SystemExit(
            f"No images found in {raw_dir}. "
            "Run src/data_download.py first, or pass --raw with class folders."
        )
    return class_files


def stratified_split(class_files: dict, val_size: float = 0.10, test_size: float = 0.10, seed: int = 42):
    """Split each class into train/val/test, keeping class ratios."""
    splits = {"train": [], "val": [], "test": []}
    for class_name, files in class_files.items():
        if not files:
            print(f"  ⚠️  Class '{class_name}' has no images. It will be skipped.")
            continue
        train_val, test = train_test_split(
            files, test_size=test_size, random_state=seed
        )
        val_frac = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val, test_size=val_frac, random_state=seed
        )
        splits["train"].extend((f, class_name) for f in train)
        splits["val"].extend((f, class_name) for f in val)
        splits["test"].extend((f, class_name) for f in test)
    return splits


def copy_splits(splits: dict, out_dir: Path):
    """Copy images into out_dir/<split>/<class>/ layout."""
    for split_name, items in splits.items():
        for img_path, class_name in items:
            dest = out_dir / split_name / class_name / img_path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(img_path, dest)


def report(splits: dict):
    """Print the class count table for every split."""
    print(f"\n{'Split':<8}{'Total':>8}", end="")
    for c in DISEASE_CLASSES:
        print(f"{c:>10}", end="")
    print()
    for split_name, items in splits.items():
        counts = Counter(c for _, c in items)
        total = sum(counts.values())
        print(f"{split_name:<8}{total:>8}", end="")
        for c in DISEASE_CLASSES:
            print(f"{counts.get(c, 0):>10}", end="")
        print()


def main():
    parser = argparse.ArgumentParser(description="Prepare cassava dataset")
    parser.add_argument("--raw", type=str, default="data/raw")
    parser.add_argument("--out", type=str, default="data/split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip_dupe_check",
        action="store_true",
        help="Skip the MD5 duplicate check (slow on 21k files, but keep it on)",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)

    print("Building the class index...")
    class_files = build_class_index(raw_dir)

    for c, files in class_files.items():
        print(f"  {c}: {len(files)} images")

    if not args.skip_dupe_check:
        print("\nChecking for duplicate images across classes (MD5)...")
        clashes = check_duplicates(class_files)
        if clashes:
            print(f"  ❌ Found {len(clashes)} image(s) in two different classes:")
            for path, first, cls1, cls2 in clashes[:10]:
                print(f"     {path.name}: '{cls1}' and '{cls2}'")
            raise SystemExit(
                "Fix the labels before training, then run this script again."
            )
        print("  ✅ No cross-class duplicates found.")

    print("\nSplitting (stratified 80/10/10)...")
    splits = stratified_split(class_files, seed=args.seed)

    print(f"Copying into {out_dir}...")
    copy_splits(splits, out_dir)

    report(splits)
    print(f"\n✅ Done. Next: python src/train.py --data_dir {out_dir}")


if __name__ == "__main__":
    main()
