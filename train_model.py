
import sys
import subprocess
import importlib.util

# Automatically install XGBoost if missing
if importlib.util.find_spec("xgboost") is None:
    print("XGBoost not found. Installing XGBoost...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "xgboost"
    ])
    print("XGBoost installed successfully!")

import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from xgboost import XGBClassifier

from preprocessing import TEXT_COLUMNS, FEATURE_COLUMNS


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
THRESHOLD = 0.50


# ==========================================
# LOAD DATASET
# ==========================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run preprocessing.py first."
        )

    df = pd.read_csv(DATA_FILE)

    required = FEATURE_COLUMNS + ["fraudulent"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.dropna(subset=["fraudulent"])

    df["fraudulent"] = pd.to_numeric(
        df["fraudulent"],
        errors="coerce"
    )

    df = df.dropna(subset=["fraudulent"])

    if not df["fraudulent"].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    df["fraudulent"] = df["fraudulent"].astype(int)

    return df


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_features(df):

    df = df.copy()

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Combine important text fields
    df["combined_text"] = (
        df[TEXT_COLUMNS]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    # Categorical features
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

    # Numeric features
    numeric_cols = [
        "telecommuting",
        "has_company_logo",
        "has_questions"
    ]

    for col in categorical_cols:
        df[col] = (
            df[col]
            .fillna("Unknown")
            .astype(str)
        )

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df, categorical_cols, numeric_cols


# ==========================================
# CREATE PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(categorical_cols, numeric_cols):

    text_transformer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )

    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    numeric_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                text_transformer,
                "combined_text"
            ),
            (
                "categorical",
                categorical_transformer,
                categorical_cols
            ),
            (
                "numeric",
                numeric_transformer,
                numeric_cols
            )
        ]
    )

    return preprocessor


# ==========================================
# CREATE MACHINE LEARNING MODELS
# ==========================================

def create_models(y_train):

    genuine = (y_train == 0).sum()
    fraudulent = (y_train == 1).sum()

    scale_weight = genuine / max(fraudulent, 1)

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    return models


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_test, y_test):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    metrics = {

        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F2-Score": fbeta_score(
            y_test,
            predictions,
            beta=2,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test,
            probabilities
        ),

        "PR-AUC": average_precision_score(
            y_test,
            probabilities
        ),

        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }

    return metrics, probabilities, predictions


# ==========================================
# GENERATE EVALUATION GRAPHS
# ==========================================

def generate_graphs(results, y_test, predictions_data):

    # Model comparison graph
    results.set_index("Model")[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "PR-AUC"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "model_comparison.png"
    )

    plt.close()

    # ROC Curve
    plt.figure(figsize=(8, 6))

    for name, probabilities in predictions_data.items():

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "roc_curve.png"
    )

    plt.close()

    # Precision-Recall Curve
    plt.figure(figsize=(8, 6))

    for name, probabilities in predictions_data.items():

        precision, recall, _ = precision_recall_curve(
            y_test,
            probabilities
        )

        plt.plot(
            recall,
            precision,
            label=name
        )

    plt.title("Precision-Recall Curve Comparison")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "precision_recall_curve.png"
    )

    plt.close()


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("\nLoading dataset...")

    df = load_data()

    print("Dataset shape:", df.shape)

    df, categorical_cols, numeric_cols = prepare_features(df)

    X = df[
        ["combined_text"] +
        categorical_cols +
        numeric_cols
    ]

    y = df["fraudulent"]

    if y.nunique() != 2:
        raise ValueError(
            "Dataset must contain both genuine and fake jobs."
        )

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    models = create_models(y_train)

    results = []
    predictions_data = {}
    trained_models = {}

    # Train and evaluate all models
    for name, classifier in models.items():

        print(f"\nTraining {name}...")

        # Separate preprocessing pipeline for each model
        pipeline = Pipeline([
            (
                "preprocessor",
                create_preprocessor(
                    categorical_cols,
                    numeric_cols
                )
            ),
            (
                "classifier",
                classifier
            )
        ])

        pipeline.fit(X_train, y_train)

        metrics, probabilities, predictions = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        metrics["Model"] = name

        results.append(metrics)

        predictions_data[name] = probabilities
        trained_models[name] = pipeline

        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Precision:", round(metrics["Precision"], 4))
        print("Recall:", round(metrics["Recall"], 4))
        print("F1-Score:", round(metrics["F1-Score"], 4))
        print("F2-Score:", round(metrics["F2-Score"], 4))
        print("ROC-AUC:", round(metrics["ROC-AUC"], 4))
        print("PR-AUC:", round(metrics["PR-AUC"], 4))

    # Save model comparison results
    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "F2-Score",
            "ROC-AUC",
            "PR-AUC",
            "TN",
            "FP",
            "FN",
            "TP"
        ]
    ]

    results_df.to_csv(
        OUTPUT_DIR / "model_results.csv",
        index=False
    )

    # Select best model using F2-Score
    best_result = results_df.sort_values(
        by=["F2-Score", "PR-AUC"],
        ascending=False
    ).iloc[0]

    best_name = best_result["Model"]

    best_model = trained_models[best_name]

    # Save best model and metadata
    model_data = {
        "model": best_model,
        "model_name": best_name,
        "threshold": THRESHOLD,
        "feature_columns": FEATURE_COLUMNS,
        "text_columns": TEXT_COLUMNS,
        "metrics": best_result.to_dict()
    }

    with open(
        MODEL_DIR / "best_model.pkl",
        "wb"
    ) as file:

        pickle.dump(model_data, file)

    # Generate evaluation graphs
    generate_graphs(
        results_df,
        y_test,
        predictions_data
    )

    # Best model confusion matrix
    best_probabilities = predictions_data[best_name]

    best_predictions = (
        best_probabilities >= THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Genuine", "Fake"],
        yticklabels=["Genuine", "Fake"]
    )

    plt.title(
        f"Confusion Matrix - {best_name}"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "confusion_matrix.png"
    )

    plt.close()

    # Final output
    print("\n--------------------------------")
    print("MODEL TRAINING COMPLETED")
    print("--------------------------------")

    print("Best Model:", best_name)

    print(
        "Best F2-Score:",
        round(best_result["F2-Score"], 4)
    )

    print(
        "Best Fraud Recall:",
        round(best_result["Recall"], 4)
    )

    print(
        "Model saved:",
        MODEL_DIR / "best_model.pkl"
    )

    print(
        "Results saved:",
        OUTPUT_DIR / "model_results.csv"
    )

    print(
        "Graphs saved:",
        GRAPH_DIR
    )


# ==========================================
# RUN PROJECT
# ==========================================

if __name__ == "__main__":
    main()
