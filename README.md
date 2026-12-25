# Cancer Image Detection Model

A convolutional neural network trained to classify histopathology images across **8 cancer types** using PyTorch. Built and trained in Google Colab with a Kaggle dataset.

## What It Does

The model takes a microscopy/histopathology image as input and predicts which of 8 cancer types it most likely shows. During training it uses:

- **Data augmentation** (random flips, rotations, color jitter) to improve generalization
- **Gaussian noise injection** as a regularization layer
- **Mixed-precision training** (AMP + GradScaler) for faster Colab GPU runs
- **Early stopping** to avoid overfitting
- **Balanced accuracy** alongside standard accuracy, since cancer datasets are often class-imbalanced

Two model architectures are included in the file:
- `GaussianCancerClassifier` — a lightweight custom CNN with noise regularization (used by default)
- `CancerClassifier` — a transfer-learning model built on a frozen ResNet-18 backbone

## Dataset

The model downloads the dataset automatically via `kagglehub`:

> **Multi Cancer** by obulisainaren on Kaggle  
> https://www.kaggle.com/datasets/obulisainaren/multi-cancer

The dataset contains labeled histopathology images organized into 8 cancer-type folders.

## Running It

The script is designed to run in **Google Colab** (it uses `google.colab.files` and Colab shell commands). The simplest way to run it:

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `cancerimagedetectionmodel.py`, or open the original notebook directly:  
   `https://colab.research.google.com/drive/1pNVxrLcYIA2hAnBrmTPzEbETqeFme19V`
3. Set the runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
4. Run all cells

The script will:
- Install required packages (`kagglehub`, `transformers`, `timm`)
- Download the dataset from Kaggle automatically
- Train the model for up to 5 epochs with early stopping
- Display training loss and accuracy curves
- Show a grid of sample predictions from the validation set

### Requirements (installed automatically in Colab)

```
torch
torchvision
kagglehub
transformers
timm
scikit-learn
matplotlib
Pillow
tqdm
```

### Running Locally (optional)

If you prefer to run outside Colab, remove the `google.colab` import and the `!pip install` shell line, then install dependencies manually:

```bash
pip install torch torchvision kagglehub transformers timm scikit-learn matplotlib Pillow tqdm
```

You will also need a [Kaggle API key](https://www.kaggle.com/docs/api) configured at `~/.kaggle/kaggle.json` for `kagglehub` to download the dataset.

## Project Structure

```
CancerImageDetectionModel/
└── cancerimagedetectionmodel.py   # Full model definition, training loop, and evaluation
```

## Developer

Yuvan Katamaneni — submitted as part of the MIT Maker Portfolio.
