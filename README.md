
# AI-Based Fake Job Detection & Recruitment Verification System

## 1. Project Overview

The **AI-Based Fake Job Detection & Recruitment Verification System** is a Machine Learning and Natural Language Processing (NLP) based project that identifies potentially fake and fraudulent job postings.

The system analyzes job details such as job title, company profile, job description, requirements, salary range, and other information to predict whether a job posting is genuine or fraudulent.

It provides a user-friendly web interface using Streamlit where users can check individual job postings, upload multiple job postings through a CSV file, view model performance, and analyze prediction history.

## 2. Project Objectives

- Detect fake and fraudulent job postings using Machine Learning.
- Classify job postings as Genuine or Fake.
- Apply NLP techniques to analyze job descriptions.
- Compare different Machine Learning algorithms.
- Provide single and bulk job prediction.
- Display fraud probability and risk level.
- Maintain prediction history using SQLite.
- Provide basic company verification indicators.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| NLTK / NLP techniques | Text processing |
| TF-IDF | Text feature extraction |
| XGBoost | Machine Learning algorithm |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Web application |
| Plotly | Interactive charts |
| SQLite | Prediction history |
| SHAP | Optional explainable AI support |

## 4. Machine Learning Algorithms

The project compares the following algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

The best-performing model is selected based on evaluation metrics, with emphasis on F2-score and PR-AUC.

## 5. Dataset Information

**Dataset:** Fake Job Postings Dataset

**Source:** Kaggle

Dataset link: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

The original dataset contains 18 columns:

- job_id
- title
- location
- department
- salary_range
- company_profile
- description
- requirements
- benefits
- telecommuting
- has_company_logo
- has_questions
- employment_type
- required_experience
- required_education
- industry
- function
- fraudulent

### Target Variable

| Value | Meaning |
|---|---|
| 0 | Genuine Job |
| 1 | Fake / Fraudulent Job |

## 6. Project Structure

```text
AI_Fake_Job_Detection/
│
├── data/
│   ├── fake_job_postings.csv
│   ├── cleaned_dataset.csv
│   └── prediction_history.db
│
├── notebooks/
│   └── Fake_Job_Detection_EDA.ipynb
│
├── models/
│   └── best_model.pkl
│
├── outputs/
│   ├── graphs/
│   └── model_results.csv
│
├── app.py
├── preprocessing.py
├── train_model.py
├── prediction.py
├── database.py
├── requirements.txt
└── README.md
```

## 7. Main Features

### 1. Dashboard
- Total job postings
- Genuine and fake job statistics
- Fraud percentage
- Model information
- Data visualization

### 2. Single Job Prediction
- Enter job posting details.
- Predict whether the job is genuine or fake.
- Display fraud probability.
- Display risk level.

### 3. Bulk Job Prediction
- Upload a CSV file containing multiple job postings.
- Predict all job records.
- Download the prediction results.

### 4. Data Analytics / EDA
- Missing value analysis
- Genuine vs fake job distribution
- Job location analysis
- Employment type analysis
- Industry distribution
- Salary analysis
- Education analysis
- Word cloud visualization

### 5. Model Performance
- Accuracy
- Precision
- Recall
- F1-score
- F2-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Model comparison graphs

### 6. Explainable AI
- Display important model features.
- Show features that influence predictions.
- Help understand the model's decisions.

### 7. Prediction History
- Store previous predictions.
- View prediction records.
- Download prediction history.
- Delete stored history.

### 8. Company Verification
- Check basic company information.
- Identify missing company details.
- Highlight suspicious website and email domain mismatches.

**Note:** Company verification is based on basic indicators and does not provide official company authentication.

## 8. Installation and Setup

### Step 1: Clone or Download the Project

Download the project and open its folder in VS Code or any Python IDE.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add Dataset

Place the original Kaggle dataset inside the `data` folder with this filename:

```text
fake_job_postings.csv
```

### Step 5: Run Data Preprocessing

```bash
python preprocessing.py
```

This generates:

```text
data/cleaned_dataset.csv
```

### Step 6: Train Machine Learning Models

```bash
python train_model.py
```

This step trains and evaluates the models and saves the best model:

```text
models/best_model.pkl
```

Model evaluation results and graphs are saved inside the `outputs` folder.

### Step 7: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 9. Model Evaluation Metrics

The project evaluates models using:

| Metric | Description |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | Correct fake predictions among predicted fake jobs |
| Recall | Fake jobs correctly identified |
| F1-score | Balance between precision and recall |
| F2-score | Gives more importance to recall |
| ROC-AUC | Measures classification performance across thresholds |
| PR-AUC | Measures precision-recall performance |

## 10. Expected Output

The system provides the following prediction information:

- Job Classification: Genuine or Fake
- Fraud Probability
- Genuine Probability
- Risk Level: Low, Medium, or High
- Selected Machine Learning Model

**Note:** Actual predictions and performance metrics depend on the trained model and dataset. The system does not guarantee that every fraudulent job will be detected.

## 11. Future Enhancements

- Real-time company verification using trusted external sources.
- Integration with job portals.
- Advanced NLP models such as BERT.
- SHAP-based prediction explanations.
- Email and website verification.
- Improved fraud detection using larger datasets.
- User authentication and admin dashboard.

## 12. Applications

- Online job portals
- Recruitment platforms
- Job seekers
- HR departments
- Recruitment agencies
- Employment verification systems

## 13. Limitations

- Prediction accuracy depends on dataset quality.
- New fraud patterns may not be recognized by the trained model.
- A suspicious job posting is not necessarily fraudulent.
- Company verification indicators are heuristic, not official verification.
- The system should support human review rather than replace it.

## 14. Conclusion

The AI-Based Fake Job Detection & Recruitment Verification System uses Machine Learning and NLP techniques to identify potentially fraudulent job postings.

It provides an integrated platform for job prediction, bulk analysis, data visualization, model evaluation, explainable AI, and prediction history.

The main goal is to help job seekers identify suspicious job postings and make safer recruitment decisions.

## 15. Author

**Project Title:** AI-Based Fake Job Detection & Recruitment Verification System

**Project Type:** MSc Data Science

**Domain:** Artificial Intelligence, Machine Learning, Natural Language Processing
