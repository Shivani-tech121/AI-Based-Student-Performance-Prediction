"""Tests for model training and evaluation artifacts.

These exercise the persisted artifacts in models/ and reports/ that the
training and evaluation phases produced — the same contract the Streamlit
dashboard depends on.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def test_saved_models_load_and_are_binary_classifiers():
    for name in ("logistic_regression.pkl", "random_forest.pkl"):
        model = joblib.load(MODELS_DIR / name)
        assert list(model.classes_) == [0, 1]


def test_feature_columns_contract():
    features = joblib.load(MODELS_DIR / "feature_columns.pkl")
    assert features == [
        "age",
        "study_hours_per_week",
        "sleep_hours",
        "attendance_pct",
        "assignment_completion",
        "avg_prev_score",
        "attendance_ratio",
        "assignment_completion_rate",
        "gender_Female",
        "gender_Male",
    ]
    # No leakage / identifier columns among the features
    assert "student_id" not in features
    assert "target" not in features
    assert "final_score" not in features


def test_scaler_stats_cover_all_scaled_features():
    scaler = joblib.load(MODELS_DIR / "scaler_stats.pkl")
    features = joblib.load(MODELS_DIR / "feature_columns.pkl")
    for col in features:
        if col.startswith("gender_"):
            continue  # one-hot dummies are not scaled
        assert col in scaler, f"{col} missing from scaler stats"
        assert scaler[col]["std"] > 0


def test_models_predict_on_scaler_transformed_row():
    """End-to-end inference path shared with the dashboard."""
    features = joblib.load(MODELS_DIR / "feature_columns.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler_stats.pkl")
    logistic = joblib.load(MODELS_DIR / "logistic_regression.pkl")
    forest = joblib.load(MODELS_DIR / "random_forest.pkl")

    raw = {
        "age": 20,
        "study_hours_per_week": 12,
        "sleep_hours": 8,
        "attendance_pct": 95,
        "assignment_completion": 0.95,
        "avg_prev_score": 90,
        "attendance_ratio": 0.95,
        "assignment_completion_rate": 0.95,
        "gender_Female": 1,
        "gender_Male": 0,
    }
    row = pd.DataFrame([raw])[features]
    for col, stats in scaler.items():
        if col in row.columns:
            row[col] = (row[col] - stats["mean"]) / stats["std"]

    for model in (logistic, forest):
        pred = model.predict(row)[0]
        proba = model.predict_proba(row)[0]
        assert pred in (0, 1)
        assert len(proba) == 2
        assert 0.0 <= proba[1] <= 1.0
        # Strong-profile student should be predicted to pass
        assert pred == 1


def test_evaluation_metrics_artifact():
    metrics = pd.read_csv(REPORTS_DIR / "metrics.csv")
    assert set(metrics["model"]) == {"logistic_regression", "random_forest"}
    for col in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert col in metrics.columns
        assert metrics[col].between(0, 1).all()
    # Known results on the 6-row held-out test set
    lr = metrics.set_index("model").loc["logistic_regression"]
    rf = metrics.set_index("model").loc["random_forest"]
    assert abs(lr["accuracy"] - 0.8333333333333334) < 1e-9
    assert rf["accuracy"] == 1.0


def test_evaluation_plots_exist_and_are_nonempty():
    for name in (
        "confusion_matrix_logistic_regression.png",
        "roc_curve_logistic_regression.png",
        "confusion_matrix_random_forest.png",
        "roc_curve_random_forest.png",
    ):
        path = REPORTS_DIR / name
        assert path.exists(), f"missing plot: {name}"
        assert path.stat().st_size > 0
