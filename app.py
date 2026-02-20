"""
Flask app for Student Performance Predictor.
Loads model at startup; GET / and POST /predict with validation.
"""
import pickle
from flask import Flask, request, render_template
import numpy as np

app = Flask(__name__)

# Load model once at startup
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None


def validate_input(data):
    """Validate and return (values_dict, error_message)."""
    required = ["study_hours", "attendance", "previous_score", "assignment_score"]
    values = {}
    for key in required:
        raw = request.form.get(key)
        if raw is None or raw.strip() == "":
            return None, f"Missing required field: {key.replace('_', ' ').title()}"
        try:
            values[key] = float(raw)
        except ValueError:
            return None, f"Invalid number: {key.replace('_', ' ').title()}"

    if not (0 <= values["study_hours"] <= 24):
        return None, "Study Hours must be between 0 and 24."
    if not (0 <= values["attendance"] <= 100):
        return None, "Attendance must be between 0 and 100."
    if not (0 <= values["previous_score"] <= 100):
        return None, "Previous Exam Score must be between 0 and 100."
    if not (0 <= values["assignment_score"] <= 100):
        return None, "Assignment Score must be between 0 and 100."

    return values, None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("index.html", error="Model not found. Run train.py first."), 400

    values, err = validate_input(request.form)
    if err:
        return render_template("index.html", error=err), 400

    X = np.array([[
        values["study_hours"],
        values["attendance"],
        values["previous_score"],
        values["assignment_score"],
    ]])
    score = float(model.predict(X)[0])
    score = max(0, min(100, score))
    passed = score >= 40

    return render_template("result.html", score=round(score, 2), passed=passed)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
