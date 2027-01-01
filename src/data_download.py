"""
Download the Cassava Leaf Disease dataset.

Primary source (no account needed):
  Hugging Face mirror: Engineer101/cassava-leaf-disease-classification
  ~21,400 labeled images, MIT license, from the Kaggle competition
  "Cassava Leaf Disease Classification" (photos collected in Uganda).

Alternative source (needs a Kaggle account):
  kaggle competitions download -c cassava-leaf-disease-classification

Usage:
    python src/data_download.py                    # default: huggingface
    python src/data_download.py --source kaggle    # needs kaggle CLI login
    python src/data_download.py --out data/raw
"""

import argparse
from pathlib import Path

HF_REPO_ID = "Engineer101/cassava-leaf-disease-classification"
KAGGLE_COMP = "cassava-leaf-disease-classification"


def download_huggingface(out_dir: Path) -> Path:
    """Download the full dataset repo from the Hugging Face Hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is not installed. Run: pip install huggingface_hub"
        )

    print(f"Downloading {HF_REPO_ID} from Hugging Face...")
    print("Size is about 3-4 GB. This can take a while.")

    path = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=[
            "train.csv",
            "label_num_to_disease_map.json",
            "train_images/**",
            "test_images/**",
        ],
    )

    print(f"Done. Files are in: {path}")
    print("Next step: python src/preprocess.py")
    return Path(path)


def download_kaggle(out_dir: Path) -> Path:
    """Download through the Kaggle CLI (needs `kaggle` login)."""
    import subprocess
    import zipfile

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{KAGGLE_COMP}.zip"

    print(f"Downloading {KAGGLE_COMP} with the Kaggle CLI...")
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", KAGGLE_COMP],
        check=True,
    )
    # Kaggle CLI saves into the current directory
    downloaded = Path(f"{KAGGLE_COMP}.zip")
    if downloaded.exists():
        downloaded.rename(zip_path)

    print("Unpacking...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    zip_path.unlink()

    print(f"Done. Files are in: {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Download cassava dataset")
    parser.add_argument(
        "--source",
        choices=["huggingface", "kaggle"],
        default="huggingface",
        help="huggingface needs no account; kaggle needs the kaggle CLI",
    )
    parser.add_argument("--out", type=str, default="data/raw")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "huggingface":
        download_huggingface(out_dir)
    else:
        download_kaggle(out_dir)


if __name__ == "__main__":
    main()
