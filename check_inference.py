"""Headless inference check for the Streamlit dashboard's transform."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src" / "streamlit"))

import joblib

from app import build_feature_row

logistic = joblib.load("models/logistic_regression.pkl")
forest = joblib.load("models/random_forest.pkl")
features = joblib.load("models/feature_columns.pkl")
scaler = joblib.load("models/scaler_stats.pkl")

STRONG = {
    "gender": "Female", "age": 20, "study_hours_per_week": 12,
    "sleep_hours": 8, "avg_prev_score": 90, "attendance_pct": 95,
    "assignment_completion": 0.95,
}
WEAK = {
    "gender": "Male", "age": 20, "study_hours_per_week": 3,
    "sleep_hours": 5, "avg_prev_score": 55, "attendance_pct": 35,
    "assignment_completion": 0.20,
}

for label, inputs in [("STRONG", STRONG), ("WEAK", WEAK)]:
    X = build_feature_row(inputs, features, scaler)
    assert list(X.columns) == features, f"column order mismatch: {list(X.columns)}"
    lr = int(logistic.predict(X)[0])
    lr_p = float(logistic.predict_proba(X)[0][1])
    rf = int(forest.predict(X)[0])
    rf_p = float(forest.predict_proba(X)[0][1])
    print(f"{label}: LR pred={lr} p(pass)={lr_p:.3f} | RF pred={rf} p(pass)={rf_p:.3f}")
    print(f"  row: {X.iloc[0].round(3).to_dict()}")
print("INFERENCE_CHECK_OK")
