# 🥔 Cassava Disease Detector

A deep learning model that detects **5 cassava leaf diseases** from a photo. It gives the disease name, a confidence score, and treatment advice in **English and Bengali**.

**Demo:** Coming soon on Hugging Face Spaces. The app runs locally today (see Quick Start).

## 📦 Dataset

This project uses a **real, expert-labeled dataset**. It does not scrape keyword-labeled photos.

- **Source:** [Kaggle Cassava Leaf Disease Classification](https://www.kaggle.com/c/cassava-leaf-disease-classification) (photos collected in Uganda by the NaCRRI and Makerere AI Lab).
- **Easy download:** public mirror at [Hugging Face: Engineer101/cassava-leaf-disease-classification](https://huggingface.co/datasets/Engineer101/cassava-leaf-disease-classification) (MIT license). No account needed.
- **Size:** about **21,400 labeled leaf images**.
- **Labels:** made by experts at a national crop research institute. This is much stronger than keyword labels.

| # | Class | Short code | Type | Cause |
|---|-------|-----------|------|-------|
| 0 | Cassava Bacterial Blight | `cbb` | Bacterial | *Xanthomonas axonopodis* pv. *manihotis* |
| 1 | Cassava Brown Streak Disease | `cbsd` | Viral | CBSV / UCBSV (spread by whitefly) |
| 2 | Cassava Green Mottle | `cgm` | Viral | Cassava green mottle virus |
| 3 | Cassava Mosaic Disease | `cmd` | Viral | African cassava mosaic virus (spread by whitefly) |
| 4 | Healthy | `healthy` | — | No disease |

The dataset is not balanced. `cmd` holds about 61% of the images. The training code reports **per-class precision, recall and F1** so the imbalance cannot hide.

## 🧠 Model

- **Architecture:** EfficientNet-B0 pretrained on ImageNet, with a new classifier head (512 hidden units, dropout).
- **Transfer learning:** the pretrained network is fine-tuned end to end.
- **Training tricks:** label smoothing, AdamW, cosine learning rate schedule, gradient clipping, early stopping, class weights for imbalance.
- **Image size:** 384×384 (bigger than the gerbera project; more detail per leaf).
- **Augmentation:** Albumentations (random crop, flip, rotation, color jitter, blur, noise, coarse dropout).
- **Free GPU:** train on Kaggle Notebooks (P100/T4, 30 h/week free).

## 📊 Accuracy and precision

**No model has been trained from this repo yet. So there is no measured precision of our own today.**

Third-party results on the **same dataset** (public Kaggle competition 2020/21):

| Result type | Value | Source |
|-------------|-------|--------|
| Winning solutions, 5-fold ensembles | ~90-93% accuracy | Kaggle competition leaderboard |
| Single EfficientNet-B0/B3 fold | ~85-89% accuracy | Public competition write-ups |
| **Our target** | **≥88% accuracy, macro F1 ≥0.75** | Goal for the first training run |

Per-class precision changes a lot between classes (CMD is easy because it has many photos; CBB is hard because it has few). The training script writes a full per-class report to `results/classification_report.txt`. After the first training run, the real numbers will be added here.

**The app always shows a confidence score.** If the top score is under 70%, the app says "not sure" and advises asking a local expert.

## �� Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset (~3 GB) from Hugging Face
python src/data_download.py

# 3. Split into train/val/test (stratified 80/10/10)
python src/preprocess.py

# 4. Train (use Kaggle for free GPU, see below)
python src/train.py --data_dir data/split --epochs 20

# 5. Run the app
python app/app.py
# Opens at http://localhost:7860
```

### Train free on Kaggle (recommended)

1. Create a Kaggle account, add the dataset `cassava-leaf-disease-classification`, or upload the downloaded `data/split` folder.
2. Create a notebook, enable GPU (Settings → Accelerator → GPU T4).
3. Copy `notebooks/cassava_training.py` into the notebook and run all.
4. Download `models/best_model.pth` and put it in `models/` here.

## 🔍 What the app does

- Upload or take a photo of a cassava leaf.
- The model returns the **top 3 predictions with confidence scores**.
- The app shows **symptoms, severity, treatment steps, and prevention** in English or Bengali.
- Low confidence triggers a warning instead of a strong claim.

## ⚠️ Limitations

1. Only the 5 classes above. It cannot find root necrosis (CBSD in roots) or other diseases.
2. Photos from Uganda. Field conditions in Bangladesh differ, so accuracy may drop on local photos.
3. A phone photo of one leaf is not a full-field diagnosis.
4. Not a substitute for a plant pathologist.

## 🗺️ Roadmap

- [ ] First training run on Kaggle GPU (target ≥88% accuracy)
- [ ] Publish measured per-class precision in this README
- [ ] Deploy the app on Hugging Face Spaces
- [ ] Add local (Bangladesh) cassava photos for validation
- [ ] Extend to pests (whitefly, mealybug, mites) with the AgML dataset

## 📁 Project structure

```
cassava-disease-detector/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── data_download.py   # Download dataset from Hugging Face
│   ├── preprocess.py      # Stratified split, duplicate check
│   ├── train.py           # Training + per-class metrics
│   ├── predict.py         # Inference with confidence
│   ├── disease_db.py      # 5 diseases, symptoms, treatments
│   ├── seasons.py         # Seasonal risk table (Bangladesh)
│   └── translations.py    # Bengali translations
├── app/
│   └── app.py             # Gradio web app (bilingual)
├── notebooks/
│   └── cassava_training.py  # Kaggle/Colab notebook
├── tests/
│   └── test_basic.py
├── data/                  # Dataset (gitignored)
├── models/                # Weights (gitignored)
└── results/               # Metrics and plots
```

## 👨‍💻 Author

**Mosiuropu** – [GitHub](https://github.com/Mosiuropu)

Part of the Crop Disease Detection research project (BARI).

## 📄 License

MIT – see [LICENSE](LICENSE).
