"""PyTorch CNN training and evaluation script for wafer map defect classification.

Includes optional class-weighted CrossEntropyLoss to handle severe class imbalance
typical of the real WM-811K dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    DEFAULT_MAP_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from .data_utils import generate_synthetic_dataset


class WaferCNN(nn.Module):
    """Lightweight CNN for 1-channel wafer maps (default 32x32)."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a confusion matrix heatmap for the CNN model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("PyTorch WaferCNN - Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WaferCNN on wafer maps.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--samples-per-class", type=int, default=180)
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("1) Generating synthetic wafer map dataset...")
    X, y = generate_synthetic_dataset(
        samples_per_class=args.samples_per_class,
        size=DEFAULT_MAP_SIZE,
        seed=RANDOM_SEED,
    )
    # Normalize pixel values {0, 1, 2} -> [0, 1] and add channel dim
    X_tensor = (X.astype(np.float32) / 2.0)[:, None, :, :]

    X_train, X_test, y_train, y_test = train_test_split(
        X_tensor, y, test_size=0.25, stratify=y, random_state=RANDOM_SEED
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = WaferCNN(num_classes=len(CLASS_NAMES)).to(device)
    if args.use_class_weights:
        weights = compute_class_weights(y_train, len(CLASS_NAMES)).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print("Using inverse-frequency class weights.")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"2) Training WaferCNN for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"   Epoch {epoch:02d}/{args.epochs} - train_loss: {avg_loss:.4f}")

    print("3) Evaluating...")
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for bx, by in test_loader:
            logits = model(bx.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(by.tolist())

    y_pred = np.array(preds)
    y_true = np.array(targets)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    accuracy = float((y_pred == y_true).mean())

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    cm_path = PROJECT_ROOT / "docs" / "confusion_matrix_cnn.png"
    plot_confusion_matrix(cm, cm_path)
    print(f"Saved confusion matrix to: {cm_path}")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_path = DATA_PROCESSED_DIR / "wafer_cnn.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved model weights to: {model_path}")

    metrics_path = PROJECT_ROOT / "docs" / "cnn_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "model": "WaferCNN (PyTorch)",
                "dataset": f"synthetic-{DEFAULT_MAP_SIZE}x{DEFAULT_MAP_SIZE}",
                "epochs": args.epochs,
                "use_class_weights": args.use_class_weights,
                "accuracy": round(accuracy, 4),
                "macro_f1": round(macro_f1, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
