"""
Model training script for Student Performance Predictor.
Generates synthetic data, trains Linear Regression, evaluates, and saves model.pkl.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os

RANDOM_STATE = 42
TEST_SIZE = 0.2


def generate_dataset(n_samples=500):
    """Generate synthetic student performance data."""
    np.random.seed(RANDOM_STATE)
    study_hours = np.random.uniform(1, 10, n_samples)
    attendance = np.random.uniform(50, 100, n_samples)
    previous_score = np.random.uniform(30, 95, n_samples)
    assignment_score = np.random.uniform(40, 100, n_samples)
    # final_score influenced by all features with some noise
    final_score = (
        0.3 * study_hours * 8
        + 0.25 * attendance * 0.5
        + 0.25 * previous_score
        + 0.2 * assignment_score
        + np.random.normal(0, 5, n_samples)
    )
    final_score = np.clip(final_score, 0, 100)
    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignment_score": assignment_score,
        "final_score": final_score,
    })


def main():
    if os.path.exists("data/student_data.csv"):
        df = pd.read_csv("data/student_data.csv")
    else:
        df = generate_dataset()
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/student_data.csv", index=False)

    df = df.dropna()
    feature_cols = ["study_hours", "attendance", "previous_score", "assignment_score"]
    X = df[feature_cols]
    y = df["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Evaluation Metrics:")
    print(f"  Mean Absolute Error: {mae:.4f}")
    print(f"  Mean Squared Error:  {mse:.4f}")
    print(f"  R² Score:            {r2:.4f}")

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved to model.pkl")


if __name__ == "__main__":
    main()
