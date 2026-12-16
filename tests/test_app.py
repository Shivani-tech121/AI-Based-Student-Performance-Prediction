"""Tests for the Streamlit app's prediction logic (no server launch).

Imports build_feature_row from src/streamlit/app.py and verifies it
produces training-consistent, correctly-ordered model inputs.
"""

import sys
from pathlib import Path

import joblib
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = SRC_DIR / "streamlit"
for p in (APP_DIR, SRC_DIR, PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import app as dashboard_app  # noqa: E402


STRONG = {
    "gender": "Female",
    "age": 20,
    "study_hours_per_week": 12,
    "sleep_hours": 8,
    "avg_prev_score": 90,
    "attendance_pct": 95,
    "assignment_completion": 0.95,
}
WEAK = {
    "gender": "Male",
    "age": 20,
    "study_hours_per_week": 3,
    "sleep_hours": 5,
    "avg_prev_score": 55,
    "attendance_pct": 35,
    "assignment_completion": 0.20,
}


@pytest.fixture(scope="module")
def artifacts():
    models_dir = PROJECT_ROOT / "models"
    return {
        "features": joblib.load(models_dir / "feature_columns.pkl"),
        "scaler": joblib.load(models_dir / "scaler_stats.pkl"),
        "logistic": joblib.load(models_dir / "logistic_regression.pkl"),
        "forest": joblib.load(models_dir / "random_forest.pkl"),
    }


def test_build_feature_row_column_order_and_shape(artifacts):
    X = dashboard_app.build_feature_row(STRONG, artifacts["features"], artifacts["scaler"])
    assert list(X.columns) == artifacts["features"]
    assert X.shape == (1, len(artifacts["features"]))


def test_build_feature_row_engineering_and_scaling(artifacts):
    scaler = artifacts["scaler"]
    X = dashboard_app.build_feature_row(STRONG, artifacts["features"], artifacts["scaler"])
    row = X.iloc[0]

    # Engineered before scaling: attendance_ratio = 95/100 = 0.95,
    # assignment_completion_rate = 0.95, avg_prev_score = 90.
    for col, raw_value in (
        ("attendance_ratio", 0.95),
        ("assignment_completion_rate", 0.95),
        ("avg_prev_score", 90),
        ("age", 20),
    ):
        expected = (raw_value - scaler[col]["mean"]) / scaler[col]["std"]
        assert row[col] == pytest.approx(expected)

    # One-hot gender is not scaled
    assert row["gender_Female"] == 1
    assert row["gender_Male"] == 0


def test_strong_profile_predicted_pass_both_models(artifacts):
    X = dashboard_app.build_feature_row(STRONG, artifacts["features"], artifacts["scaler"])
    for name in ("logistic", "forest"):
        model = artifacts[name]
        assert int(model.predict(X)[0]) == 1, f"{name} should predict PASS"
        assert float(model.predict_proba(X)[0][1]) > 0.5


def test_weak_profile_predicted_fail_both_models(artifacts):
    X = dashboard_app.build_feature_row(WEAK, artifacts["features"], artifacts["scaler"])
    for name in ("logistic", "forest"):
        model = artifacts[name]
        assert int(model.predict(X)[0]) == 0, f"{name} should predict FAIL"
        assert float(model.predict_proba(X)[0][1]) < 0.5
