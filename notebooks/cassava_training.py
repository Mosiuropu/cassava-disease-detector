# Cassava Disease Training - Kaggle / Colab notebook
# ====================================================
# Free GPU training. Copy this file into a Kaggle notebook cell,
# or upload it as a notebook, then Run All.
#
# Setup on Kaggle:
#   1. Add the dataset "Cassava Leaf Disease Classification" (competitions data)
#      OR upload your data/split folder as a Kaggle dataset.
#   2. Settings -> Accelerator -> GPU T4 (or P100).
#   3. Run all cells.
#
# The notebook clones this repo if it is not already present, downloads
# the dataset if needed, preprocesses it, trains EfficientNet-B0,
# and saves best_model.pth + metrics.json.

# --- Cell 1: install dependencies -----------------------------
# !pip install -q albumentations gradio huggingface_hub

# --- Cell 2: get the code -------------------------------------
# Option A: clone the repo
# !git clone https://github.com/Mosiuropu/cassava-disease-detector.git
# %cd cassava-disease-detector

# --- Cell 3: get the data --------------------------------------
# If you added the Kaggle competition dataset, point DATA_DIR there.
# The competition files live in /kaggle/input/cassava-leaf-disease-classification
DATA_DIR = "/kaggle/input/cassava-leaf-disease-classification"
SPLIT_DIR = "/kaggle/working/data/split"

import os

if not os.path.exists(DATA_DIR):
    # No Kaggle dataset attached: download the public Hugging Face mirror
    os.system("python src/data_download.py --out /kaggle/working/data/raw")
    DATA_DIR = "/kaggle/working/data/raw"

# --- Cell 4: preprocess (stratified split + duplicate check) ----
# The split writes into /kaggle/working/data/split
# On Kaggle the MD5 duplicate check over 21k files takes a few minutes.
# To skip it add --skip_dupe_check
os.system(f"python src/preprocess.py --raw {DATA_DIR} --out {SPLIT_DIR}")

# --- Cell 5: train ---------------------------------------------
# 20 epochs on a T4 usually takes 60-90 minutes with img_size 384.
# If you hit GPU memory limits, lower batch_size to 16.
TRAIN_CMD = (
    f"python src/train.py --data_dir {SPLIT_DIR} "
    "--model efficientnet_b0 --epochs 20 --batch_size 32 --img_size 384 "
    "--save_dir /kaggle/working/models --results_dir /kaggle/working/results"
)
exit_code = os.system(TRAIN_CMD)
print("Train exit code:", exit_code)

# --- Cell 6: check the metrics ----------------------------------
import json

with open("/kaggle/working/results/metrics.json") as f:
    metrics = json.load(f)

print("Accuracy:        ", round(metrics["accuracy"] * 100, 1), "%")
print("Macro F1:        ", round(metrics["macro_f1"], 3))
print("Macro precision: ", round(metrics["macro_precision"], 3))
print()
print("Per-class precision (how often each predicted label was right):")
for name, value in metrics["per_class_precision"].items():
    print(f"  {name:<10} {value:.3f}")

# --- Cell 7: quick test on one image ---------------------------
# !python src/predict.py --image /kaggle/working/data/split/test/cbb/$(ls /kaggle/working/data/split/test/cbb | head -1) --model /kaggle/working/models/best_model.pth

# --- Cell 8: save the outputs -----------------------------------
# Kaggle saves everything under /kaggle/working as notebook output.
# Download models/best_model.pth and results/metrics.json,
# then put them into models/ and results/ of the GitHub repo.
print("Download /kaggle/working/models/best_model.pth and results/metrics.json from the notebook output panel.")
