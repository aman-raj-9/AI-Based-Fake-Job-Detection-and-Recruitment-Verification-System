
import pandas as pd
import re
from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

INPUT_FILE = DATA_DIR / "fake_job_postings.csv"
OUTPUT_FILE = DATA_DIR / "cleaned_dataset.csv"

# Text columns used for NLP
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Columns used by the machine learning model
FEATURE_COLUMNS = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

# Clean text
def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Load dataset
def load_dataset(file_path=INPUT_FILE):
    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "fraudulent" not in df.columns:
        raise ValueError("Target column 'fraudulent' is missing.")

    return df


# Preprocess dataset
def preprocess_data(df):
    df = df.copy()

    # Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # Fill missing categorical and text values
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("")

    categorical_columns = [
        "location",
        "department",
        "salary_range",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function"
    ]

    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Fill missing binary values
    binary_columns = [
        "telecommuting",
        "has_company_logo",
        "has_questions"
    ]

    for col in binary_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Clean text columns
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)

    # Validate target column
    df["fraudulent"] = pd.to_numeric(
        df["fraudulent"], errors="coerce"
    )

    df = df.dropna(subset=["fraudulent"])

    if not df["fraudulent"].isin([0, 1]).all():
        raise ValueError("Target column must contain only 0 and 1.")

    df["fraudulent"] = df["fraudulent"].astype(int)

    return df.reset_index(drop=True)


# Save cleaned dataset
def save_cleaned_data(df, output_file=OUTPUT_FILE):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)

    print(f"Cleaned dataset saved: {output_file}")


# Main execution
def main():
    print("Loading dataset...")

    df = load_dataset()

    print("Original dataset shape:", df.shape)

    cleaned_df = preprocess_data(df)

    print("Cleaned dataset shape:", cleaned_df.shape)

    save_cleaned_data(cleaned_df)

    print("\nPreprocessing completed successfully!")
    print("Missing values:", cleaned_df.isnull().sum().sum())
    print("Genuine jobs:", (cleaned_df["fraudulent"] == 0).sum())
    print("Fake jobs:", (cleaned_df["fraudulent"] == 1).sum())


if __name__ == "__main__":
    main()
