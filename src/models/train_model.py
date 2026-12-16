"""Train student performance models.

- Loads preprocessed data via data.preprocess.load_and_preprocess()
- Stratified 80/20 train/test split
- Trains LogisticRegression (baseline) and RandomForestClassifier
- Persists both models plus the feature list to models/ using joblib
"""

import sys
from pathlib import Path

# Ensure src/ is on the path so `data.preprocess` imports work when run as a script
_src_dir = Path(__file__).resolve().parents[1]  # src/
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from data.load_data import load_data
from data.preprocess import get_scaler_stats, load_and_preprocess

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

# Columns that must never be used as features
DROP_COLS = {"student_id", "target", "final_score"}


def get_X_y(df: pd.DataFrame):
    """Return (X, y) where X is the numeric feature matrix."""
    feature_cols = [
        c
        for c in df.columns
        if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].copy()
    y = df["target"].astype(int)
    return X, y, feature_cols


def train_and_save():
    df = load_and_preprocess()
    X, y, feature_cols = get_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Target counts train: {y_train.value_counts().to_dict()}")

    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(X_train, y_train)

    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    forest.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(logistic, MODELS_DIR / "logistic_regression.pkl")
    joblib.dump(forest, MODELS_DIR / "random_forest.pkl")
    joblib.dump(feature_cols, MODELS_DIR / "feature_columns.pkl")
    # Persist the exact scaler statistics used during preprocessing so a
    # single new row (e.g. from the Streamlit dashboard) can be scaled
    # identically at inference time.
    joblib.dump(get_scaler_stats(load_data()), MODELS_DIR / "scaler_stats.pkl")

    print(f"Saved models to {MODELS_DIR}")
    return {
        "logistic_regression": logistic,
        "random_forest": forest,
        "feature_columns": feature_cols,
        "X_test": X_test,
        "y_test": y_test,
    }


if __name__ == "__main__":
    result = train_and_save()
    print("Training complete.")
    print("LogisticRegression classes:", result["logistic_regression"].classes_)
    print("RandomForest classes:", result["random_forest"].classes_)
