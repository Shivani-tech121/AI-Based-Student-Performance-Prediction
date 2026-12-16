"""Load raw student data from data/raw into memory.

Expected raw CSV columns (at minimum):
    student_id, gender, age, study_hours_per_week, sleep_hours,
    previous_scores (list-like), attendance_pct,
    assignment_completion, final_score

The target is derived in preprocessing: a student "passes" if
final_score >= 0.7.
"""

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
RAW_FILE = RAW_DIR / "student_data.csv"
PROCESSED_RAW_COPY = RAW_DIR / "student_data_raw_copy.csv"

# Column names in the source CSV
COLUMNS = [
    "student_id",
    "gender",
    "age",
    "study_hours_per_week",
    "sleep_hours",
    "previous_scores",
    "attendance_pct",
    "assignment_completion",
    "final_score",
]


def load_data() -> pd.DataFrame:
    """Load the raw CSV and return it as a DataFrame."""
    df = pd.read_csv(RAW_FILE)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {missing}")
    return df


def load_data_and_save_copy() -> pd.DataFrame:
    """Load the raw CSV and also persist a copy to data/raw.

    This gives a stable, untouched backup of the source data.
    """
    df = load_data()
    df.to_csv(PROCESSED_RAW_COPY, index=False)
    return df


if __name__ == "__main__":
    df = load_data_and_save_copy()
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns.")
    print("Raw copy saved to:", PROCESSED_RAW_COPY)
