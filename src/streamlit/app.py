"""Streamlit dashboard for student performance prediction.

Run from the project root:
    streamlit run src/streamlit/app.py

Enter a student's details in the sidebar; the app applies the same
feature engineering and scaling used during training (with the scaler
statistics persisted by train_model.py) and shows pass/fail predictions
from both models, the evaluation metrics, and feature importance.
"""

import sys
from pathlib import Path

# Make the project root and src/ importable regardless of launch path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = Path(__file__).resolve().parents[1]  # src/
for _p in (_SRC_DIR, _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = _PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


@st.cache_resource
def load_artifacts():
    """Load the persisted models, feature list, and scaler statistics."""
    return {
        "logistic": joblib.load(MODELS_DIR / "logistic_regression.pkl"),
        "forest": joblib.load(MODELS_DIR / "random_forest.pkl"),
        "features": joblib.load(MODELS_DIR / "feature_columns.pkl"),
        "scaler": joblib.load(MODELS_DIR / "scaler_stats.pkl"),
    }


@st.cache_data
def load_metrics():
    """Load evaluation metrics if the evaluation phase has been run."""
    path = REPORTS_DIR / "metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def build_feature_row(inputs: dict, features: list, scaler: dict) -> pd.DataFrame:
    """Build one model-ready row from raw sidebar inputs.

    Mirrors data.preprocess: engineered features first (avg_prev_score,
    attendance_ratio = attendance_pct/100, assignment_completion_rate =
    assignment_completion), one-hot gender, then standard scaling with
    the persisted training statistics.
    """
    row = {
        "age": inputs["age"],
        "study_hours_per_week": inputs["study_hours_per_week"],
        "sleep_hours": inputs["sleep_hours"],
        "attendance_pct": inputs["attendance_pct"],
        "assignment_completion": inputs["assignment_completion"],
        "avg_prev_score": inputs["avg_prev_score"],
        "attendance_ratio": inputs["attendance_pct"] / 100.0,
        "assignment_completion_rate": inputs["assignment_completion"],
        "gender_Female": 1 if inputs["gender"] == "Female" else 0,
        "gender_Male": 1 if inputs["gender"] == "Male" else 0,
    }

    df = pd.DataFrame([row])
    for col, stats in scaler.items():
        if col in df.columns and stats["std"] > 0:
            df[col] = (df[col] - stats["mean"]) / stats["std"]

    # Guarantee the exact training column order
    return df[features]


def main() -> None:
    st.set_page_config(page_title="Student Performance Prediction", layout="wide")
    st.title("🎓 AI-Based Student Performance Prediction")
    st.caption(
        "Predicts pass/fail (final score ≥ 0.70) from study habits, attendance, "
        "prior scores, and demographics. Trained on the sample dataset in "
        "data/raw/student_data.csv."
    )

    artifacts = load_artifacts()
    logistic = artifacts["logistic"]
    forest = artifacts["forest"]
    features = artifacts["features"]
    scaler = artifacts["scaler"]

    # ---- Sidebar inputs (raw fields the models were trained from) ----
    st.sidebar.header("Student details")
    gender = st.sidebar.selectbox("Gender", ["Female", "Male"], index=0)
    age = st.sidebar.slider("Age", 16, 30, 20)
    study_hours = st.sidebar.slider("Study hours per week", 0, 20, 8)
    sleep_hours = st.sidebar.slider("Sleep hours per night", 3, 10, 7)
    avg_prev_score = st.sidebar.slider("Average previous score", 0, 100, 75)
    attendance_pct = st.sidebar.slider("Attendance (%)", 0, 100, 80)
    assignment_completion = st.sidebar.slider(
        "Assignment completion (0–1)", 0.0, 1.0, 0.7, step=0.05
    )
    predict_clicked = st.sidebar.button("Predict", type="primary")

    inputs = {
        "gender": gender,
        "age": age,
        "study_hours_per_week": study_hours,
        "sleep_hours": sleep_hours,
        "avg_prev_score": avg_prev_score,
        "attendance_pct": attendance_pct,
        "assignment_completion": assignment_completion,
    }

    # ---- Prediction ----
    if predict_clicked:
        X = build_feature_row(inputs, features, scaler)
        lr_pred = int(logistic.predict(X)[0])
        rf_pred = int(forest.predict(X)[0])
        lr_pass = float(logistic.predict_proba(X)[0][1])
        rf_pass = float(forest.predict_proba(X)[0][1])

        st.subheader("Prediction")
        col_lr, col_rf = st.columns(2)
        with col_lr:
            st.metric(
                "Logistic Regression",
                "PASS ✅" if lr_pred == 1 else "FAIL ❌",
                delta=f"{lr_pass:.0%} pass probability",
            )
        with col_rf:
            st.metric(
                "Random Forest",
                "PASS ✅" if rf_pred == 1 else "FAIL ❌",
                delta=f"{rf_pass:.0%} pass probability",
            )

        if lr_pred != rf_pred:
            st.warning(
                "The two models disagree on this student — treat the "
                "prediction as uncertain."
            )

        st.write("**Model-ready input row (same scaling as training):**")
        st.dataframe(X, width="stretch")
    else:
        st.info("Enter a student's details in the sidebar and click **Predict**.")

    # ---- Evaluation metrics ----
    st.subheader("Model evaluation (held-out test set)")
    metrics = load_metrics()
    if metrics is not None:
        st.dataframe(metrics, width="stretch", hide_index=True)
        lr_row = metrics.set_index("model").loc["logistic_regression"]
        rf_row = metrics.set_index("model").loc["random_forest"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logistic accuracy", f"{lr_row['accuracy']:.1%}")
        m2.metric("Random Forest accuracy", f"{rf_row['accuracy']:.1%}")
        m3.metric("Best model F1", f"{max(lr_row['f1'], rf_row['f1']):.2f}")
        m4.metric("Best model ROC-AUC", f"{max(lr_row['roc_auc'], rf_row['roc_auc']):.2f}")
    else:
        st.warning(
            "No evaluation metrics found yet — run "
            "`python src/evaluation/evaluate_model.py` first."
        )

    # ---- Feature importance ----
    st.subheader("Random Forest feature importance")
    importances = pd.Series(forest.feature_importances_, index=features).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(importances.index, importances.values)
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout()
    st.pyplot(fig)


if __name__ == "__main__":
    main()
