"""Train and evaluate the LightGBM baseline model on wafer map features."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .config import (
    CLASS_NAMES,
    DATA_PROCESSED_DIR,
    DEFAULT_MAP_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from .data_utils import generate_synthetic_dataset
from .features import extract_feature_matrix


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a normalized confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("LightGBM Baseline - Confusion Matrix (Synthetic WM-811K-like)")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("1) Generating synthetic wafer map dataset...")
    X, y = generate_synthetic_dataset(
        samples_per_class=180,
        size=DEFAULT_MAP_SIZE,
        seed=RANDOM_SEED,
    )

    print("2) Extracting geometric & radial-density features...")
    X_feat = extract_feature_matrix(X)
    print(f"   Feature matrix shape: {X_feat.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    print("3) Training LightGBM baseline...")
    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASS_NAMES),
        n_estimators=200,
        learning_rate=0.05,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    print("4) Evaluating...")
    y_pred = model.predict(X_test)
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    accuracy = float((y_pred == y_test).mean())

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    cm_path = PROJECT_ROOT / "docs" / "confusion_matrix_baseline.png"
    plot_confusion_matrix(cm, cm_path)
    print(f"Saved confusion matrix to: {cm_path}")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_path = DATA_PROCESSED_DIR / "lgbm_baseline.joblib"
    joblib.dump(model, model_path)
    print(f"Saved model artifact to: {model_path}")

    metrics_path = PROJECT_ROOT / "docs" / "baseline_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "model": "LightGBM",
                "dataset": "synthetic-32x32",
                "num_features": int(X_feat.shape[1]),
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
