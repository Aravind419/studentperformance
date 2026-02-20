"""
Streamlit app for Student Performance Predictor.
Uses the same model.pkl as the Flask app. Ready for Streamlit Community Cloud deployment.
"""
import pickle
import streamlit as st
import numpy as np
import os

MODEL_PATH = "model.pkl"


@st.cache_resource
def load_model():
    """Load model once and cache for the session."""
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def validate(study_hours, attendance, previous_score, assignment_score):
    """Return (True, None) if valid else (False, error_message)."""
    if not (0 <= study_hours <= 24):
        return False, "Study Hours must be between 0 and 24."
    if not (0 <= attendance <= 100):
        return False, "Attendance must be between 0 and 100."
    if not (0 <= previous_score <= 100):
        return False, "Previous Exam Score must be between 0 and 100."
    if not (0 <= assignment_score <= 100):
        return False, "Assignment Score must be between 0 and 100."
    return True, None


def main():
    st.set_page_config(page_title="Student Performance Predictor", page_icon="📊", layout="centered")
    st.title("Student Performance Predictor")
    st.markdown("Enter academic metrics to predict final exam score.")

    model = load_model()
    if model is None:
        st.error("Model not found. Run `python train.py` in the project root to create `model.pkl`.")
        st.stop()

    with st.form("predict_form"):
        study_hours = st.number_input(
            "Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=4.0,
            step=0.5,
            format="%.1f",
        )
        attendance = st.number_input(
            "Attendance Percentage",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0,
            format="%.1f",
        )
        previous_score = st.number_input(
            "Previous Exam Score",
            min_value=0.0,
            max_value=100.0,
            value=72.0,
            step=1.0,
            format="%.1f",
        )
        assignment_score = st.number_input(
            "Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0,
            format="%.1f",
        )
        submitted = st.form_submit_button("Predict Final Score")

    if submitted:
        ok, err = validate(study_hours, attendance, previous_score, assignment_score)
        if not ok:
            st.error(err)
        else:
            X = np.array([[study_hours, attendance, previous_score, assignment_score]])
            score = float(model.predict(X)[0])
            score = max(0, min(100, round(score, 2)))
            passed = score >= 40

            st.success("Prediction complete.")
            st.metric("Predicted Final Score", f"{score}")
            if passed:
                st.info("**Result: Pass** (score ≥ 40)")
            else:
                st.warning("**Result: Fail** (score < 40)")


if __name__ == "__main__":
    main()
