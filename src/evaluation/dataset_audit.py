"""
Dataset audit for Galaxy10 DECaLS.

  1. Class distribution (bar chart + counts table)
  2. Confusion matrix of the trained baseline on the validation split -> weakest class
  3. 5x5 random grid of images from that weakest ("problem") class

Run:  uv run python -m src.evaluation.dataset_audit [--problem-class N]
Outputs go to results/figures and results/tables.
"""
import argparse
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset_loader import GalaxyDataset
from src.models.baseline_cnn import BaselineResNet34
from src.training.isomax import IsoMaxModelWrapper, IsoMaxPlusLossFirstPart

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
H5_PATH = os.path.join(ROOT, "datasets", "Galaxy10_DECals.h5")
CKPT_PATH = os.path.join(ROOT, "results", "best_model.pth")
FIG_DIR = os.path.join(ROOT, "results", "figures")
TABLE_DIR = os.path.join(ROOT, "results", "tables")

CLASS_NAMES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar Shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge",
]


def load_labels():
    with h5py.File(H5_PATH, "r") as f:
        return np.array(f["ans"])


def load_images(indices):
    """Read only the requested rows from the HDF5 file (h5py needs sorted indices)."""
    indices = np.asarray(indices)
    order = np.argsort(indices)
    with h5py.File(H5_PATH, "r") as f:
        images = f["images"][indices[order].tolist()]
    out = np.empty_like(images)
    out[order] = images
    return out


def class_distribution(labels):
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    total = counts.sum()

    print("\n=== 1. Class distribution ===")
    for i, c in enumerate(counts):
        print(f"{i} {CLASS_NAMES[i]:<26}{c:>6}  {100 * c / total:5.1f}%")
    print(f"Imbalance ratio (max/min): {counts.max() / counts.min():.1f}x")

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(range(len(counts)), counts, color="#4C78A8")
    ax.bar_label(bars, labels=[f"{c}\n({100 * c / total:.1f}%)" for c in counts], fontsize=8)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([f"{i}: {n}" for i, n in enumerate(CLASS_NAMES)], rotation=40, ha="right")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Galaxy10 DECaLS class distribution (N={total})")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "class_distribution.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def predict_validation(labels, device):
    """Same split as training (test_size=0.2, seed 42, stratified), so no leakage."""
    idx = np.arange(len(labels))
    _, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)
    x_val, y_val = load_images(val_idx), labels[val_idx]

    loader = DataLoader(GalaxyDataset(x_val, y_val, is_training=False), batch_size=64, shuffle=False)

    backbone = BaselineResNet34(pretrained=False)
    head = IsoMaxPlusLossFirstPart(num_features=backbone.num_features, num_classes=10)
    model = IsoMaxModelWrapper(backbone, head).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="Predicting"):
            preds.append(model(x.to(device)).argmax(dim=1).cpu().numpy())
    return y_val, np.concatenate(preds)


def confusion_analysis(labels, device):
    y_true, y_pred = predict_validation(labels, device)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    recall = np.diag(cm) / cm.sum(axis=1)
    acc = np.trace(cm) / cm.sum()

    print(f"\n=== 2. Confusion matrix (validation accuracy {100 * acc:.2f}%) ===")
    print("Per-class recall (true positive rate), worst first:")
    for i in np.argsort(recall):
        row = cm[i].copy()
        row[i] = 0
        confused = int(row.argmax())
        print(
            f"{i} {CLASS_NAMES[i]:<26} recall {100 * recall[i]:5.1f}%  "
            f"most often predicted as {confused} ({CLASS_NAMES[confused]}, {row[confused]} imgs)"
        )

    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels([f"{i}" for i in range(10)])
    ax.set_yticklabels([f"{i}: {n}" for i, n in enumerate(CLASS_NAMES)])
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]}\n{100 * cm_norm[i, j]:.0f}%", ha="center", va="center",
                    fontsize=7, color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Row-normalised confusion matrix (acc {100 * acc:.1f}%)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Fraction of true class")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")

    np.savetxt(os.path.join(TABLE_DIR, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    return int(recall.argmin())


def problem_class_grid(labels, cls, seed=0):
    idx = np.flatnonzero(labels == cls)
    pick = np.random.default_rng(seed).choice(idx, size=min(25, len(idx)), replace=False)
    images = load_images(pick)

    print(f"\n=== 3. Visual audit of class {cls}: {CLASS_NAMES[cls]} ({len(idx)} images) ===")
    fig, axes = plt.subplots(5, 5, figsize=(10, 10.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, i in zip(axes.ravel(), images, pick):
        ax.imshow(img)
        ax.set_title(f"#{i}", fontsize=7)
    fig.suptitle(f"Random sample - class {cls}: {CLASS_NAMES[cls]}")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, f"problem_class_{cls}_grid.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem-class", type=int, default=None,
                        help="Override the automatically chosen lowest-recall class")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    labels = load_labels()
    class_distribution(labels)
    worst = confusion_analysis(labels, device)
    cls = args.problem_class if args.problem_class is not None else worst
    problem_class_grid(labels, cls)


if __name__ == "__main__":
    main()
