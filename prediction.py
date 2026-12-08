
import pickle
import pandas as pd
from pathlib import Path

from preprocessing import FEATURE_COLUMNS, TEXT_COLUMNS, clean_text


# Project paths
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"


# Load trained model
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    with open(MODEL_PATH, "rb") as file:
        model_data = pickle.load(file)

    return model_data


# Prepare job information
def prepare_job(job_data):

    df = pd.DataFrame([job_data])

    # Add missing columns
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Clean text fields
    for col in TEXT_COLUMNS:
        df[col] = df[col].apply(clean_text)

    # Combine text columns (same format as training)
    df["combined_text"] = df[TEXT_COLUMNS].fillna("").astype(str).agg(
        " ".join, axis=1
    )

    # Handle categorical columns
    categorical_cols = [
        "location",
        "department",
        "salary_range",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function"
    ]

    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown").astype(str)

    # Handle numeric columns
    numeric_cols = [
        "telecommuting",
        "has_company_logo",
        "has_questions"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

    return df[
        ["combined_text"] + categorical_cols + numeric_cols
    ]


# Single job prediction
def predict_job(job_data):

    model_data = load_model()

    model = model_data["model"]
    threshold = model_data.get("threshold", 0.5)

    X = prepare_job(job_data)

    probabilities = model.predict_proba(X)[0]

    genuine_probability = float(probabilities[0])
    fraud_probability = float(probabilities[1])

    prediction = int(fraud_probability >= threshold)

    if fraud_probability < 0.30:
        risk_level = "Low"
    elif fraud_probability < 0.60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "prediction": prediction,
        "result": "Fake/Fraudulent Job" if prediction == 1
                  else "Genuine Job",
        "fraud_probability": round(fraud_probability * 100, 2),
        "genuine_probability": round(genuine_probability * 100, 2),
        "risk_level": risk_level,
        "model_name": model_data.get("model_name", "Unknown")
    }


# Bulk job prediction
def predict_bulk(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    model_data = load_model()

    model = model_data["model"]
    threshold = model_data.get("threshold", 0.5)

    original_df = df.copy()

    # Prepare all job records
    X = original_df.copy()

    for col in FEATURE_COLUMNS:
        if col not in X.columns:
            X[col] = ""

    # Clean text
    for col in TEXT_COLUMNS:
        X[col] = X[col].apply(clean_text)

    X["combined_text"] = X[TEXT_COLUMNS].fillna("").astype(str).agg(
        " ".join, axis=1
    )

    categorical_cols = [
        "location",
        "department",
        "salary_range",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function"
    ]

    numeric_cols = [
        "telecommuting",
        "has_company_logo",
        "has_questions"
    ]

    for col in categorical_cols:
        X[col] = X[col].fillna("Unknown").astype(str)

    for col in numeric_cols:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        ).fillna(0)

    X = X[
        ["combined_text"] + categorical_cols + numeric_cols
    ]

    # Generate predictions
    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    # Append results without removing original columns
    original_df["Prediction"] = [
        "Fake/Fraudulent Job" if p == 1 else "Genuine Job"
        for p in predictions
    ]

    original_df["Fraud_Probability"] = (
        probabilities * 100
    ).round(2)

    original_df["Genuine_Probability"] = (
        (1 - probabilities) * 100
    ).round(2)

    original_df["Risk_Level"] = [
        "Low" if p < 0.30 else "Medium" if p < 0.60 else "High"
        for p in probabilities
    ]

    return original_df


# Test prediction
if __name__ == "__main__":

    sample_job = {
        "title": "Data Scientist",
        "location": "India",
        "department": "IT",
        "salary_range": "5-8 LPA",
        "company_profile": "An established technology company.",
        "description": "We are hiring a data scientist with Python "
                       "and machine learning experience.",
        "requirements": "Python, SQL, Machine Learning.",
        "benefits": "Health insurance and paid leave.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Information Technology",
        "function": "Data Science"
    }

    try:
        result = predict_job(sample_job)

        print("\nJOB PREDICTION RESULT")
        print("--------------------------")

        for key, value in result.items():
            print(f"{key}: {value}")

    except FileNotFoundError as error:
        print(error)
