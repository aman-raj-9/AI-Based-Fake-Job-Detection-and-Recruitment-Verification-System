
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from pathlib import Path
from urllib.parse import urlparse

import prediction
import database


# ---------------- PROJECT PATHS ----------------

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"
ORIGINAL_DATA = ROOT / "data" / "fake_job_postings.csv"
MODEL_FILE = ROOT / "models" / "best_model.pkl"
RESULT_FILE = ROOT / "outputs" / "model_results.csv"
GRAPH_DIR = ROOT / "outputs" / "graphs"


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI-Based Fake Job Detection & Recruitment Verification System",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
.stButton button {
    border-radius: 8px;
    font-weight: 600;
}
h1, h2, h3 {
    color: #17365D;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_dataset():

    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)

    if ORIGINAL_DATA.exists():
        return pd.read_csv(ORIGINAL_DATA)

    return pd.DataFrame()


@st.cache_data
def load_results():

    if RESULT_FILE.exists():
        return pd.read_csv(RESULT_FILE)

    return pd.DataFrame()


df = load_dataset()
results_df = load_results()


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def get_model():

    if not MODEL_FILE.exists():
        return None

    return prediction.load_model()


# ---------------- HELPER FUNCTIONS ----------------

def show_graph(filename, caption=None):

    path = GRAPH_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)

        if caption:
            st.caption(caption)
    else:
        st.info(
            f"{filename} not found. Run the EDA or training notebook/script first."
        )


def get_best_model():

    try:
        model_data = get_model()

        if model_data:
            return model_data.get("model_name", "Unknown")

    except Exception:
        pass

    return "Not trained"


def get_column_description():

    return {
        "job_id": "Unique identification number of a job posting.",
        "title": "Title or name of the advertised job.",
        "location": "Geographical location of the job.",
        "department": "Department offering the position.",
        "salary_range": "Salary offered for the position.",
        "company_profile": "Information about the recruiting company.",
        "description": "Detailed description of the job.",
        "requirements": "Skills and qualifications required.",
        "benefits": "Benefits offered to employees.",
        "telecommuting": "Whether remote working is available.",
        "has_company_logo": "Whether the company logo is provided.",
        "has_questions": "Whether screening questions are included.",
        "employment_type": "Full-time, part-time, contract, etc.",
        "required_experience": "Experience level required.",
        "required_education": "Educational qualification required.",
        "industry": "Industry associated with the job.",
        "function": "Job function or professional category.",
        "fraudulent": "Target: 0 = Genuine, 1 = Fake."
    }


def show_explanation():

    st.subheader("Model Explanation")

    try:
        model_data = get_model()

        if not model_data:
            st.warning("Train the model first.")
            return

        pipeline = model_data["model"]
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        if hasattr(classifier, "feature_importances_"):
            importance = classifier.feature_importances_

        elif hasattr(classifier, "coef_"):
            importance = np.abs(classifier.coef_[0])

        else:
            st.info("Feature importance is not supported by this model.")
            return

        feature_names = preprocessor.get_feature_names_out()

        feature_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        feature_df = feature_df.sort_values(
            "Importance", ascending=False
        ).head(15)

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.barplot(
            data=feature_df,
            x="Importance",
            y="Feature",
            ax=ax
        )

        ax.set_title("Top 15 Model Features")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "These features have high model importance or absolute coefficient "
            "magnitude. They describe model associations, not proof of fraud."
        )

    except Exception as e:
        st.warning(f"Explanation unavailable: {e}")


def company_check(company, website, email):

    warnings = []

    if not company.strip():
        warnings.append("Company name is missing.")

    if not website.strip():
        warnings.append("Company website is missing.")
    else:
        try:
            domain = urlparse(
                website if "://" in website else "https://" + website
            ).hostname

            if not domain or "." not in domain:
                warnings.append("Website address appears invalid.")

            elif domain.lower() in [
                "gmail.com", "yahoo.com", "hotmail.com",
                "outlook.com", "rediffmail.com"
            ]:
                warnings.append("A free email-provider domain was used as a website.")

        except Exception:
            warnings.append("Unable to interpret website address.")

    if not email.strip():
        warnings.append("Contact email is missing.")

    else:
        email_match = re.match(
            r"^[^@\s]+@([^@\s]+\.[^@\s]+)$",
            email.strip()
        )

        if not email_match:
            warnings.append("Contact email format is invalid.")

        elif website.strip():

            try:
                website_domain = urlparse(
                    website if "://" in website else "https://" + website
                ).hostname

                email_domain = email_match.group(1).lower()

                if website_domain:
                    website_domain = website_domain.lower()

                    if email_domain != website_domain:
                        warnings.append(
                            "Email domain does not match website domain."
                        )

            except Exception:
                pass

    if len(warnings) >= 2:
        status = "Suspicious indicators detected"
    elif len(warnings) == 1:
        status = "Needs review"
    else:
        status = "No obvious warning signs"

    return status, warnings


# ---------------- SIDEBAR ----------------

st.sidebar.title("🔍 AI-Based Fake Job Detection & Recruitment Verification System")

st.sidebar.caption("AI-Based Recruitment Verification System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Single Job Prediction",
        "Bulk Job Prediction",
        "Data Analytics / EDA",
        "Model Performance",
        "Dataset Information",
        "Explainable AI",
        "Prediction History",
        "Company Verification",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "MSc Data Science Project\n\n"
    "Python | Machine Learning | NLP | Streamlit"
)


# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("📊 AI-Based Fake Job Detection & Recruitment Verification System")

    st.write(
        "An AI-based system for identifying potentially fraudulent "
        "job postings using Machine Learning and Natural Language Processing."
    )

    if df.empty:
        st.warning("Dataset not found. Place the Kaggle CSV inside the data folder.")
    else:

        total = len(df)
        fake = int((df["fraudulent"] == 1).sum())
        genuine = int((df["fraudulent"] == 0).sum())
        percentage = fake / total * 100 if total else 0

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Jobs", f"{total:,}")
        c2.metric("Genuine Jobs", f"{genuine:,}")
        c3.metric("Fake Jobs", f"{fake:,}")
        c4.metric("Fake Job Percentage", f"{percentage:.2f}%")

        st.divider()

        left, right = st.columns(2)

        with left:
            st.subheader("Job Distribution")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.pie(
                [genuine, fake],
                labels=["Genuine", "Fake"],
                autopct="%1.1f%%",
                startangle=90
            )

            st.pyplot(fig)
            plt.close(fig)

        with right:
            st.subheader("Dataset Overview")

            st.write("**Dataset Columns:**", len(df.columns))
            st.write("**Missing Values:**", int(df.isnull().sum().sum()))
            st.write("**Duplicate Rows:**", int(df.duplicated().sum()))
            st.write("**Best Model:**", get_best_model())

            if not results_df.empty:
                best = results_df[
                    results_df["Model"] == get_best_model()
                ]

                if not best.empty:
                    st.write("**Best Model Metrics**")
                    st.dataframe(best, use_container_width=True)

        st.divider()

        st.subheader("Project Model")

        st.info(
            "The system uses Logistic Regression, Decision Tree, "
            "Random Forest and XGBoost to classify job postings."
        )

        show_graph(
            "model_comparison.png",
            "Comparison of trained machine learning algorithms."
        )


# ==================================================
# 2. SINGLE JOB PREDICTION
# ==================================================

elif page == "Single Job Prediction":

    st.title("🔎 AI-Based Fake Job Detection & Recruitment Verification System")

    st.write("Enter job information to analyze its potential fraud risk.")

    with st.form("job_form"):

        title = st.text_input("Job Title")

        location = st.text_input("Location")

        department = st.text_input("Department")

        salary = st.text_input("Salary Range")

        company = st.text_input("Company Profile")

        description = st.text_area(
            "Complete Job Description",
            height=220,
            placeholder="Paste the complete job description here..."
        )

        requirements = st.text_area("Requirements", height=100)

        benefits = st.text_area("Benefits", height=80)

        c1, c2, c3 = st.columns(3)

        telecommuting = c1.selectbox(
            "Telecommuting", [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

        logo = c2.selectbox(
            "Company Logo Available", [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

        questions = c3.selectbox(
            "Has Questions", [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

        employment = st.selectbox(
            "Employment Type",
            [
                "", "Full-time", "Part-time", "Contract",
                "Temporary", "Other"
            ]
        )

        experience = st.selectbox(
            "Required Experience",
            [
                "", "Internship", "Entry level", "Associate",
                "Mid-Senior level", "Director", "Executive",
                "Not Applicable"
            ]
        )

        education = st.selectbox(
            "Required Education",
            [
                "", "High School or equivalent",
                "Bachelor's Degree", "Master's Degree",
                "Doctorate", "Unspecified", "Other"
            ]
        )

        industry = st.text_input("Industry")

        function = st.text_input("Job Function")

        submitted = st.form_submit_button(
            "🔍 Analyze Job Posting",
            use_container_width=True
        )

    if submitted:

        if not title.strip() and not description.strip():
            st.error("Please enter a job title or job description.")

        elif not MODEL_FILE.exists():
            st.error("Model not found. Run train_model.py first.")

        else:

            job_data = {
                "title": title,
                "location": location,
                "department": department,
                "salary_range": salary,
                "company_profile": company,
                "description": description,
                "requirements": requirements,
                "benefits": benefits,
                "telecommuting": telecommuting,
                "has_company_logo": logo,
                "has_questions": questions,
                "employment_type": employment,
                "required_experience": experience,
                "required_education": education,
                "industry": industry,
                "function": function
            }

            try:

                result = prediction.predict_job(job_data)

                st.divider()
                st.subheader("Prediction Result")

                if result["prediction"] == 1:
                    st.error("⚠️ Fake / Potentially Fraudulent Job")
                else:
                    st.success("✅ Genuine Job Prediction")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Fraud Probability",
                    f'{result["fraud_probability"]:.2f}%'
                )

                c2.metric(
                    "Genuine Probability",
                    f'{result["genuine_probability"]:.2f}%'
                )

                c3.metric(
                    "Risk Level",
                    result["risk_level"]
                )

                st.progress(
                    min(1.0, max(0.0, result["fraud_probability"] / 100))
                )

                st.write("**Model Used:**", result["model_name"])

                st.warning(
                    "This is an AI-generated assessment, not proof of fraud. "
                    "Verify the recruiter and company independently."
                )

                # Save prediction history
                database.insert_prediction(
                    title or "Unknown",
                    result["result"],
                    result["fraud_probability"]
                )

                st.success("Prediction saved to history.")

                # Basic warning signs
                st.subheader("Potential Warning Signs")

                warnings = []

                if not company.strip():
                    warnings.append("Company profile is missing.")

                if not logo:
                    warnings.append("Company logo is not provided.")

                if not requirements.strip():
                    warnings.append("Job requirements are missing.")

                if not benefits.strip():
                    warnings.append("Job benefits are missing.")

                if not location.strip():
                    warnings.append("Job location is missing.")

                if warnings:
                    for warning in warnings:
                        st.write("⚠️", warning)
                else:
                    st.write("No basic missing-information warnings detected.")

                st.caption(
                    "These are preliminary data-quality checks, not proof "
                    "that the job is fraudulent."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ==================================================
# 3. BULK JOB PREDICTION
# ==================================================

elif page == "Bulk Job Prediction":

    st.title("📁 Bulk Job Prediction")

    st.write("Upload a CSV file containing multiple job postings.")

    uploaded_file = st.file_uploader(
        "Upload Job Postings CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write("Total Records:", len(uploaded_df))

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            if st.button("Analyze All Jobs", use_container_width=True):

                if not MODEL_FILE.exists():
                    st.error("Train the model before making predictions.")

                else:

                    with st.spinner("Analyzing job postings..."):

                        result_df = prediction.predict_bulk(uploaded_df)

                    st.success("Bulk prediction completed!")

                    fake_count = (
                        result_df["Prediction"] == "Fake/Fraudulent Job"
                    ).sum()

                    genuine_count = len(result_df) - fake_count

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Jobs", len(result_df))
                    c2.metric("Fake Jobs", int(fake_count))
                    c3.metric("Genuine Jobs", int(genuine_count))

                    st.subheader("Prediction Results")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    csv = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Prediction Results",
                        data=csv,
                        file_name="job_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:
            st.error(f"Unable to process CSV: {e}")


# ==================================================
# 4. DATA ANALYTICS / EDA
# ==================================================

elif page == "Data Analytics / EDA":

    st.title("📈 Data Analytics and EDA")

    if df.empty:

        st.warning("Dataset not available. Add the Kaggle dataset first.")

    else:

        st.subheader("Dataset Summary")

        st.write("Total Records:", len(df))
        st.write("Total Columns:", len(df.columns))

        st.subheader("Genuine vs Fake Jobs")

        show_graph(
            "job_distribution.png",
            "Distribution of genuine and fraudulent job postings."
        )

        st.subheader("Missing Values")

        show_graph(
            "missing_values.png",
            "Missing values across dataset columns."
        )

        st.subheader("Top Job Locations")

        show_graph(
            "top_locations.png",
            "Ten most common job posting locations."
        )

        st.subheader("Employment Type Distribution")

        show_graph(
            "employment_type.png"
        )

        st.subheader("Industry Distribution")

        show_graph(
            "industry_distribution.png"
        )

        st.subheader("Correlation Heatmap")

        show_graph(
            "correlation_heatmap.png"
        )

        st.subheader("Salary Range Analysis")

        show_graph(
            "salary_analysis.png"
        )

        st.subheader("Education Requirements")

        show_graph(
            "education_analysis.png"
        )

        st.subheader("Job Description Word Cloud")

        show_graph(
            "wordcloud.png"
        )

        st.subheader("Company Logo vs Fraudulent Jobs")

        show_graph(
            "company_logo_fraud.png"
        )

        st.subheader("Fraud by Employment Type")

        show_graph(
            "fraud_by_employment.png"
        )

        st.divider()

        st.subheader("Explore Dataset")

        selected_column = st.selectbox(
            "Select a column",
            df.columns
        )

        st.dataframe(
            df[selected_column].value_counts(dropna=False).head(20)
            .reset_index(),
            use_container_width=True
        )

        st.subheader("Missing Value Summary")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            missing_df,
            use_container_width=True
        )


# ==================================================
# 5. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    if results_df.empty:

        st.warning("Model results not found. Run train_model.py first.")

    else:

        st.subheader("Model Comparison")

        display_columns = [
            col for col in [
                "Model", "Accuracy", "Precision", "Recall",
                "F1-Score", "F2-Score", "ROC-AUC", "PR-AUC"
            ]
            if col in results_df.columns
        ]

        st.dataframe(
            results_df[display_columns].style.format({
                col: "{:.4f}"
                for col in display_columns
                if col != "Model"
            }),
            use_container_width=True
        )

        st.subheader("Best Model")

        best_model = get_best_model()

        st.success(f"Selected Model: {best_model}")

        if best_model in results_df["Model"].values:

            best_row = results_df[
                results_df["Model"] == best_model
            ].iloc[0]

            cols = st.columns(3)

            for i, metric in enumerate([
                "Accuracy", "Precision", "Recall"
            ]):
                if metric in best_row.index:
                    cols[i].metric(
                        metric,
                        f"{best_row[metric]:.4f}"
                    )

            cols = st.columns(3)

            for i, metric in enumerate([
                "F1-Score", "ROC-AUC", "PR-AUC"
            ]):
                if metric in best_row.index:
                    cols[i].metric(
                        metric,
                        f"{best_row[metric]:.4f}"
                    )

        st.divider()

        st.subheader("Model Comparison Graph")

        show_graph("model_comparison.png")

        st.subheader("Confusion Matrix")

        show_graph("confusion_matrix.png")

        st.subheader("ROC Curve")

        show_graph("roc_curve.png")

        st.subheader("Precision-Recall Curve")

        show_graph("precision_recall_curve.png")

        st.info(
            "Recall is especially important because low fraudulent-job recall "
            "means more fake postings may be missed. However, increasing recall "
            "can also increase false positives."
        )

        if {"FP", "FN", "TP", "TN"}.issubset(results_df.columns):

            st.subheader("Confusion Matrix Values")

            selected_model = st.selectbox(
                "Choose Model",
                results_df["Model"].tolist()
            )

            row = results_df[
                results_df["Model"] == selected_model
            ].iloc[0]

            st.write({
                "True Negatives": int(row["TN"]),
                "False Positives": int(row["FP"]),
                "False Negatives": int(row["FN"]),
                "True Positives": int(row["TP"])
            })


# ==================================================
# 6. DATASET INFORMATION
# ==================================================

elif page == "Dataset Information":

    st.title("📚 Dataset and Column Information")

    st.write(
        "The project uses the Kaggle Fake Job Postings dataset."
    )

    descriptions = get_column_description()

    column_data = []

    if not df.empty:

        for col in df.columns:

            column_data.append({
                "Column Name": col,
                "Description": descriptions.get(col, "Dataset field."),
                "Data Type": str(df[col].dtype),
                "Purpose": (
                    "Target variable"
                    if col == "fraudulent"
                    else "Identification only"
                    if col == "job_id"
                    else "Model training feature"
                    if col in prediction.FEATURE_COLUMNS
                    else "Dataset information"
                )
            })

        st.dataframe(
            pd.DataFrame(column_data),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    else:
        st.warning("Dataset is not available.")

    st.subheader("Target Variable")

    st.write("**fraudulent**")

    st.write("""
    - 0 = Genuine Job
    - 1 = Fake/Fraudulent Job
    """)

    st.subheader("Features Used in Training")

    st.write(
        ", ".join(prediction.FEATURE_COLUMNS)
    )

    st.info(
        "The job_id column is retained for identification but excluded "
        "from machine learning training."
    )


# ==================================================
# 7. EXPLAINABLE AI
# ==================================================

elif page == "Explainable AI":

    st.title("🧠 Explainable AI")

    st.write(
        "Explainable AI helps understand which features influence "
        "the predictions made by the trained machine learning model."
    )

    show_explanation()

    st.divider()

    st.subheader("Explanation of Model Features")

    st.write("""
    **TF-IDF:** Converts job descriptions into numerical features
    based on word importance.

    **Feature Importance:** Tree-based models can provide importance
    scores for individual features.

    **Logistic Regression:** Coefficients indicate the direction
    and strength of learned associations.

    **SHAP:** Can provide more detailed local and global explanations
    when a compatible explainer is configured.
    """)

    st.warning(
        "Feature importance does not establish causation. "
        "The model may learn patterns that are not reliable indicators "
        "of actual fraud."
    )


# ==================================================
# 8. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("🕒 Prediction History")

    history = database.fetch_history()

    if history.empty:

        st.info("No prediction history available.")

    else:

        st.subheader("Previous Predictions")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.write("Total Predictions:", len(history))

        st.download_button(
            "⬇️ Download History",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Clear Prediction History")

        confirm = st.checkbox(
            "I confirm that I want to delete all prediction history."
        )

        if st.button("🗑️ Clear History"):

            if confirm:

                database.delete_history()

                st.success("Prediction history cleared.")

                st.rerun()

            else:
                st.warning("Please confirm before deleting history.")


# ==================================================
# 9. COMPANY VERIFICATION
# ==================================================

elif page == "Company Verification":

    st.title("🏢 Company Verification and Evidence")

    st.write(
        "This section performs preliminary checks on company information "
        "and contact details."
    )

    st.warning(
        "These checks are heuristic only. They do not officially verify "
        "a company or establish whether a recruiter is genuine."
    )

    with st.form("company_form"):

        company_name = st.text_input("Company Name")

        website = st.text_input(
            "Company Website",
            placeholder="https://example.com"
        )

        email = st.text_input(
            "Recruitment Contact Email",
            placeholder="recruitment@example.com"
        )

        verify = st.form_submit_button(
            "Check Company Information",
            use_container_width=True
        )

    if verify:

        status, warnings = company_check(
            company_name,
            website,
            email
        )

        st.subheader("Preliminary Assessment")

        if status == "Suspicious indicators detected":
            st.error(status)

        elif status == "Needs review":
            st.warning(status)

        else:
            st.info(status)

        if warnings:

            for warning in warnings:
                st.write("⚠️", warning)

        else:

            st.success(
                "No obvious warning signs were detected by these basic checks."
            )

        st.caption(
            "A matching domain or complete company profile does not prove "
            "that a company is legitimate. Independent verification is necessary."
        )


# ==================================================
# 10. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.title("📖 About the Project")

    st.subheader("Project Title")

    st.write("AI-Based Fake Job Detection and Recruitment Verification System")

    st.subheader("Abstract")

    st.write("""
    Online recruitment platforms have made job searching easier.
    However, fraudulent job postings are also increasing.

    These fake job advertisements may collect personal information,
    demand payments or mislead job seekers.

    This project develops an AI-based system using Machine Learning
    and Natural Language Processing to identify potentially fraudulent
    job postings.

    The system compares multiple classification algorithms and
    provides predictions through an interactive Streamlit application.
    """)

    st.subheader("Problem Statement")

    st.write("""
    Job seekers may struggle to distinguish genuine recruitment
    advertisements from fraudulent postings. Manual verification
    is time-consuming and unreliable.
    """)

    st.subheader("Objectives")

    st.markdown("""
    - Identify fake and genuine job postings.
    - Apply NLP techniques to job descriptions.
    - Compare four machine learning algorithms.
    - Analyze important fraudulent-job indicators.
    - Provide single and bulk job prediction.
    - Maintain prediction history.
    - Support preliminary company information checks.
    """)

    st.subheader("Project Scope")

    st.write("""
    The project focuses on analyzing textual and categorical
    job-posting information to classify potential fraud.
    It also provides data visualization, model comparison
    and prediction explanations.
    """)

    st.subheader("Methodology")

    st.markdown("""
    1. Dataset collection from Kaggle.
    2. Data cleaning and preprocessing.
    3. Exploratory Data Analysis.
    4. Text preprocessing and TF-IDF vectorization.
    5. Stratified train-test splitting.
    6. Machine learning model training.
    7. Model evaluation and comparison.
    8. Best model selection.
    9. Streamlit application development.
    10. Prediction and result analysis.
    """)

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Logistic Regression
    - Decision Tree Classifier
    - Random Forest Classifier
    - XGBoost Classifier
    """)

    st.subheader("NLP Techniques")

    st.markdown("""
    - Lowercase conversion
    - Special character removal
    - Text cleaning
    - Stopword removal through TF-IDF
    - Unigram and bigram extraction
    - TF-IDF vectorization
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Natural Language Processing
    - Matplotlib and Seaborn
    - Streamlit
    - SQLite
    - SHAP (optional explainability extension)
    """)

    st.subheader("Dataset Description")

    st.write("""
    The project uses the Kaggle Fake Job Postings dataset,
    which contains 18 original columns including job descriptions,
    company profiles, employment details and a fraudulent target.
    """)

    st.subheader("Limitations")

    st.markdown("""
    - Predictions depend on the quality of training data.
    - The model may not detect new fraud techniques.
    - Dataset patterns may not represent current recruitment practices.
    - Company checks are preliminary, not official verification.
    - Model predictions should not replace human investigation.
    """)

    st.subheader("Future Scope")

    st.markdown("""
    - Integration with live job portals.
    - Real-time company domain verification.
    - Advanced transformer-based NLP models.
    - Improved explainability using SHAP.
    - Multilingual job-posting analysis.
    - Continuous model updating.
    """)

    st.subheader("Conclusion")

    st.write("""
    This project demonstrates how Machine Learning and NLP
    can assist in identifying potentially fraudulent job postings.

    The system provides an interactive platform for prediction,
    data analysis and model evaluation. It is intended as a
    decision-support tool and not as a replacement for official
    recruitment verification.
    """)


# ---------------- FOOTER ----------------

st.sidebar.divider()

st.sidebar.caption(
    "AI-Based Fake Job Detection & Recruitment Verification System | MSc Data Science"
)
