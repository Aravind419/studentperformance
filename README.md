# Student Performance Predictor

A machine learning web application that predicts a student's final exam score from academic metrics (study hours, attendance, previous score, assignment score). Built with scikit-learn and deployable with **Flask** or **Streamlit**.

## Features

- **Regression model**: Linear Regression trained on synthetic or custom dataset
- **Input validation**: Numeric and range checks for all fields
- **Result interpretation**: Pass (score ≥ 40) or Fail
- **Two UIs**: Flask (Bootstrap) and Streamlit (for easy deployment)

## Project Structure

```
studentperformance/
├── train.py              # Train model, save model.pkl
├── model.pkl             # Trained model (created by train.py)
├── app.py                # Flask web app
├── streamlit_app.py      # Streamlit app (for deployment)
├── requirements.txt
├── README.md
├── data/
│   └── student_data.csv  # Dataset (generated or your own)
├── templates/            # Flask only
│   ├── index.html
│   └── result.html
└── static/
    └── style.css
```

## Setup

### 1. Clone or download the project

```bash
cd studentperformance
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

This creates `model.pkl` and (if missing) `data/student_data.csv`. You can replace the CSV with your own data (columns: `study_hours`, `attendance`, `previous_score`, `assignment_score`, `final_score`) and run `train.py` again.

## Running Locally

### Option A: Flask

```bash
python app.py
```

Open **http://127.0.0.1:5000**

### Option B: Streamlit

```bash
streamlit run streamlit_app.py
```

Open the URL shown in the terminal (default **http://localhost:8501**).

## Deploying on Streamlit (Streamlit Community Cloud)

1. **Push your project to GitHub** (include `requirements.txt`, `streamlit_app.py`, `train.py`, and `model.pkl` or a way to create it).

2. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.

3. **New app** → choose your repo, branch, and set:
   - **Main file path**: `streamlit_app.py`
   - **App URL**: optional subpath

4. **Deploy**. The cloud will run `pip install -r requirements.txt` and then `streamlit run streamlit_app.py`.

### Deployment notes

- **Include `model.pkl` in the repo** so the app works without running `train.py` on the cloud, **or**
- Add a **setup step** in the app or in a script that runs once to generate `model.pkl` (e.g. run `train.py` in CI and commit `model.pkl`, or run it on first app load and cache the file).
- For Streamlit Cloud, `requirements.txt` must list all dependencies (Flask is optional if you only use Streamlit).

## Input Fields

| Field                  | Type  | Range   |
|------------------------|-------|---------|
| Study Hours per Day    | float | 0–24    |
| Attendance Percentage  | float | 0–100   |
| Previous Exam Score    | float | 0–100   |
| Assignment Score       | float | 0–100   |

## Evaluation Metrics (from training)

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

These are printed when you run `python train.py`.

## Tech Stack

- **ML**: scikit-learn, pandas, numpy
- **Backend**: Flask (optional)
- **Frontend**: HTML/Bootstrap (Flask), Streamlit (Streamlit app)
- **Model persistence**: pickle

## License

MIT (or your choice).
