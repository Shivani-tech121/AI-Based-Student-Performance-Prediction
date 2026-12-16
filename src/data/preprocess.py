"""Preprocessing pipeline for student data.

Steps:
  1. Load raw CSV via data.load_data.load_data().
  2. Derive the target from the RAW final_score (>= 0.7 -> pass = 1),
     before any scaling, then drop final_score from the features so it
     cannot leak into the model.
  3. Parse the previous_scores string (e.g. "[85,88,82]") into a list.
  4. Impute missing values (median for numeric, mode for categorical).
  5. Derive engineered features:
       - avg_prev_score: mean of a student's prior scores
       - attendance_ratio: attendance_pct expressed as a 0-1 ratio
       - assignment_completion_rate: assignment_completion (already 0-1)
  6. One-hot encode categorical columns.
  7. Standard-scale numeric (and engineered) columns.
"""

import ast
import sys
from pathlib import Path

# Ensure the src package is importable when running as a script
_src_dir = Path(__file__).resolve().parents[1]  # src/
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import numpy as np
import pandas as pd

from data.load_data import load_data

NUMERIC_COLS = [
    "age",
    "study_hours_per_week",
    "sleep_hours",
    "attendance_pct",
    "assignment_completion",
]
CATEGORICAL_COLS = ["gender"]
ENGINEERED_NUMERIC_COLS = [
    "avg_prev_score",
    "attendance_ratio",
    "assignment_completion_rate",
]
PASS_THRESHOLD = 0.7


def _parse_scores(value):
    """Parse a previous_scores cell into a list of floats."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
        if isinstance(parsed, (list, tuple)):
            return [float(v) for v in parsed]
    return []


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values (numeric -> median, categorical -> mode)."""
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].dropna().median())
    if "gender" in df.columns and df["gender"].isna().any():
        mode = df["gender"].mode()
        df["gender"] = df["gender"].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features: avg_prev_score, attendance_ratio,
    assignment_completion_rate."""
    df = df.copy()

    if "previous_scores" in df.columns:
        parsed = df["previous_scores"].apply(_parse_scores)
        df["avg_prev_score"] = parsed.apply(
            lambda scores: float(np.mean(scores)) if scores else np.nan
        )

    if "attendance_pct" in df.columns:
        df["attendance_ratio"] = df["attendance_pct"] / 100.0

    if "assignment_completion" in df.columns:
        # Already a 0-1 proportion in the source data.
        df["assignment_completion_rate"] = df["assignment_completion"]

    # Fill any engineered NaNs (e.g. unparseable score lists) with the median.
    for col in ENGINEERED_NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].dropna().median())

    return df


def encode_and_scale(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals, then standardize numeric columns."""
    df = df.copy()
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)

    # Dummy columns come back as bool in newer pandas; make them int 0/1.
    for col in df.columns:
        if col.startswith("gender_"):
            df[col] = df[col].astype(int)

    for col in NUMERIC_COLS + ENGINEERED_NUMERIC_COLS:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        std = df[col].std()
        if std > 0:
            df[col] = (df[col] - df[col].mean()) / std
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: target -> impute -> features -> encode/scale."""
    df = df.copy()

    # 1. Derive the target from the RAW final_score, before scaling,
    #    then drop final_score so it cannot leak into the features.
    if "final_score" in df.columns:
        raw_final = pd.to_numeric(df["final_score"], errors="coerce")
        df["target"] = (raw_final >= PASS_THRESHOLD).astype(int)
        df = df.drop(columns=[col for col in df.columns if col == "final_score"])

    # 2. Impute, 3. engineer, 4. drop the raw list column, 5. encode/scale.
    df = impute(df)
    df = add_engineered_features(df)
    df = df.drop(columns=["previous_scores"], errors="ignore")
    df = encode_and_scale(df)
    return df


def get_scaler_stats(df_raw: pd.DataFrame) -> dict:
    """Return {"mean": {col: mean}, "std": {col: std}} for every column the
    pipeline standard-scales.

    These are the exact statistics encode_and_scale used on df_raw, so a
    single new row can be scaled identically at inference time (e.g. one
    student entered in the Streamlit dashboard).
    """
    df = df_raw.copy()

    # Mirror preprocess(): impute -> engineer, so stats come from the same
    # values that were scaled during training.
    df = impute(df)
    df = add_engineered_features(df)

    stats = {}
    for col in NUMERIC_COLS + ENGINEERED_NUMERIC_COLS:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        stats[col] = {
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
        }
    return stats


def load_and_preprocess() -> pd.DataFrame:
    """Load the raw data and run the full preprocessing pipeline."""
    return preprocess(load_data())


if __name__ == "__main__":
    df = load_and_preprocess()
    print(f"Rows: {len(df)}, Columns: {list(df.columns)}")
    print(f"Target counts (0=fail, 1=pass): {df['target'].value_counts().to_dict()}")
    numeric = df.select_dtypes(include="number").columns
    print(f"NaNs in numeric columns: {int(df[numeric].isna().sum().sum())}")
    print(df.head())
