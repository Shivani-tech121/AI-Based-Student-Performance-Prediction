"""Tests for the preprocessing pipeline (src/data/preprocess.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import preprocess as pp


def make_raw_frame() -> pd.DataFrame:
    """Small raw frame matching the CSV schema, with one missing value."""
    return pd.DataFrame(
        {
            "student_id": ["S1", "S2", "S3", "S4"],
            "gender": ["Female", "Male", "Female", None],
            "age": [19, 20, 21, 18],
            "study_hours_per_week": [10.0, 6.0, np.nan, 8.0],
            "sleep_hours": [7, 5, 8, 6],
            "previous_scores": ["[80, 90]", "[50, 60]", "[70, 70]", "[90, 100]"],
            "attendance_pct": [90.0, 60.0, 80.0, 100.0],
            "assignment_completion": [0.9, 0.5, 0.7, 1.0],
            "final_score": [0.8, 0.5, 0.65, 0.9],
        }
    )


def test_impute_fills_numeric_with_median():
    df = make_raw_frame()
    out = pp.impute(df)
    # median of study_hours (10, 6, 8) = 8
    assert out.loc[2, "study_hours_per_week"] == 8.0
    assert not out[pp.NUMERIC_COLS].isna().any().any()


def test_impute_fills_gender_with_mode():
    df = make_raw_frame()
    out = pp.impute(df)
    # mode of gender here is Female (2 of 3 present)
    assert out.loc[3, "gender"] == "Female"


def test_engineered_features_values():
    df = make_raw_frame()
    out = pp.add_engineered_features(pp.impute(df))
    expected_avg_prev = [85.0, 55.0, 70.0, 95.0]
    assert out["avg_prev_score"].tolist() == expected_avg_prev
    # attendance_ratio = attendance_pct / 100
    assert out["attendance_ratio"].tolist() == [0.9, 0.6, 0.8, 1.0]
    # assignment_completion_rate mirrors the 0-1 proportion
    assert out["assignment_completion_rate"].tolist() == df["assignment_completion"].tolist()
    for col in pp.ENGINEERED_NUMERIC_COLS:
        assert not out[col].isna().any()


def test_preprocess_drops_final_score_and_derives_target_before_scaling():
    df = make_raw_frame()
    out = pp.preprocess(df)
    # final_score is the target source: it must not remain as a feature
    assert "final_score" not in out.columns
    # target from RAW scores: 0.8/0.9 pass, 0.5/0.65 fail. Verified on the
    # unscaled values (scaling would make the >= 0.7 threshold meaningless).
    assert out["target"].tolist() == [1, 0, 0, 1]


def test_preprocess_encodes_gender_and_scales_numerics():
    df = make_raw_frame()
    out = pp.preprocess(df)
    assert "gender_Female" in out.columns
    assert "gender_Male" in out.columns
    # One-hot values stay 0/1 (not scaled)
    assert set(out["gender_Female"].unique()) <= {0, 1}
    # The missing-gender row was imputed to the mode (Female)
    assert out.loc[3, "gender_Female"] == 1
    # Scaled numeric columns have ~0 mean
    for col in pp.NUMERIC_COLS + pp.ENGINEERED_NUMERIC_COLS:
        assert abs(out[col].mean()) < 1e-9


def test_preprocess_drops_previous_scores_list_column():
    out = pp.preprocess(make_raw_frame())
    assert "previous_scores" not in out.columns


def test_scaler_stats_match_manual_computation():
    df = make_raw_frame()
    stats = pp.get_scaler_stats(df)
    imputed = pp.add_engineered_features(pp.impute(df))
    for col in pp.NUMERIC_COLS + pp.ENGINEERED_NUMERIC_COLS:
        assert "mean" in stats[col] and "std" in stats[col]
        assert stats[col]["mean"] == float(imputed[col].mean())
        assert stats[col]["std"] == float(imputed[col].std())


def test_load_and_preprocess_on_sample_data():
    df = pp.load_and_preprocess()
    assert len(df) == 30
    assert "target" in df.columns
    assert "final_score" not in df.columns
    numeric = df.select_dtypes(include="number")
    assert not numeric.isna().any().any()
    # 16 fail / 14 pass for the sample data at the 0.7 threshold
    assert df["target"].value_counts().to_dict() == {0: 16, 1: 14}
