"""Evaluate the trained student performance models.

- Reproduces the exact train/test split used in src/models/train_model.py
  (test_size=0.2, stratify=y, random_state=42) so evaluation runs on the
  same held-out 6 rows the models were not trained on.
- Loads the persisted models and feature list from models/.
- Computes accuracy, precision, recall, F1, and ROC-AUC per model.
- Saves metric tables and matplotlib plots (confusion matrix, ROC curve)
  to reports/.
"""

import sys
from pathlib import Path

# Ensure src/ is on the path so `data.preprocess` imports work when run as a script
_src_dir = Path(__file__).resolve().parents[1]  # src/
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: save figures to disk, no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from data.preprocess import load_and_preprocess

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_FILES = {
    "logistic_regression": MODELS_DIR / "logistic_regression.pkl",
    "random_forest": MODELS_DIR / "random_forest.pkl",
}
FEATURE_FILE = MODELS_DIR / "feature_columns.pkl"


def load_test_set():
    """Preprocess the data and reproduce the training split's test portion."""
    df = load_and_preprocess()
    feature_cols = joblib.load(FEATURE_FILE)
    X = df[feature_cols].copy()
    y = df["target"].astype(int)

    # Identical settings to src/models/train_model.py
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_test, y_test, feature_cols


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute metrics for one model and print them."""
    y_pred = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": (
            roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            if len(model.classes_) == 2 and len(y_test.unique()) == 2
            else float("nan")
        ),
    }

    print(f"\n=== {name} ===")
    print(
        f"accuracy={metrics['accuracy']:.4f} "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"roc_auc={metrics['roc_auc']:.4f}"
    )
    print(classification_report(y_test, y_pred, zero_division=0))
    return metrics


def plot_confusion_matrix(name: str, model, X_test, y_test) -> Path:
    """Save a confusion matrix plot for one model."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, ax=ax, cmap="Blues"
    )
    ax.set_title(f"Confusion matrix — {name}")
    path = REPORTS_DIR / f"confusion_matrix_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curve(name: str, model, X_test, y_test) -> Path:
    """Save an ROC curve plot for one model."""
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    ax.legend()
    ax.set_title(f"ROC curve — {name}")
    path = REPORTS_DIR / f"roc_curve_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    X_test, y_test, feature_cols = load_test_set()
    print(
        f"Test set: {len(X_test)} rows | "
        f"target counts: {y_test.value_counts().to_dict()}"
    )
    print(f"Features ({len(feature_cols)}): {feature_cols}")

    rows = []
    for name, path in MODEL_FILES.items():
        model = joblib.load(path)
        rows.append(evaluate_model(name, model, X_test, y_test))
        print(f"Saved {plot_confusion_matrix(name, model, X_test, y_test)}")
        print(f"Saved {plot_roc_curve(name, model, X_test, y_test)}")

    summary = pd.DataFrame(rows)
    metrics_path = REPORTS_DIR / "metrics.csv"
    summary.to_csv(metrics_path, index=False)
    print(f"\nSaved {metrics_path}")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
