# Bank Customer Churn Prediction & Risk Scoring

## Project Overview

A Machine Learning project that predicts bank customer churn probabilities and classifies customers into risk categories to support proactive customer retention strategies.

The project includes exploratory data analysis, feature engineering, model development, hyperparameter tuning, model explainability, customer risk scoring, and an interactive Streamlit dashboard.

## Project Objectives

- Predict the probability of customer churn.
- Identify customers who are at high risk of leaving.
- Compare multiple Machine Learning classification algorithms.
- Improve model performance through hyperparameter tuning.
- Interpret model predictions using SHAP.
- Build an interactive dashboard for customer risk analysis.
- Provide data-driven recommendations for customer retention.

## Dataset

- **Source:** Unified Mentor internship project.
- **Records:** 10,000.
- **Original features:** 14.
- **Target variable:** `Exited`.

The dataset contains customer-related information such as age, geography, account balance, product usage, activity status, and estimated salary.

The original dataset is not included in this public repository pending confirmation of redistribution permission.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Models

The following classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

Hyperparameter tuning was performed on Random Forest and Gradient Boosting models.

## Final Model Performance

### Tuned Random Forest — Primary Model

| Metric | Score |
|---|---:|
| Accuracy | 81.85% |
| Precision | 54.10% |
| Recall | 71.25% |
| F1 Score | 61.51% |
| ROC-AUC | 86.79% |

Random Forest was selected as the primary model because it achieved stronger churn recall and F1 score than the tuned Gradient Boosting model, making it useful for identifying more potentially churned customers.

### Tuned Gradient Boosting — Comparison Model

| Metric | Score |
|---|---:|
| Accuracy | 86.75% |
| Precision | 80.08% |
| Recall | 46.44% |
| F1 Score | 58.79% |
| ROC-AUC | 86.77% |

Gradient Boosting achieved higher accuracy and precision, while Random Forest identified a larger proportion of actual churners.

## Model Explainability

SHAP (SHapley Additive exPlanations) was used to understand feature contributions to model predictions.

Important features identified include:

- Age
- Number of Products
- Customer Engagement
- Geography
- Active Membership
- Account Balance

Feature importance and Partial Dependence Plot visualizations are included in the results folder.

## Customer Risk Scoring

Customers are classified into three risk categories based on predicted churn probability:

| Risk Category | Probability |
|---|---|
| Low Risk | Below 30% |
| Medium Risk | 30% to below 60% |
| High Risk | 60% or above |

### Risk Distribution

| Category | Customers | Percentage |
|---|---:|---:|
| Low Risk | 901 | 45.05% |
| Medium Risk | 728 | 36.40% |
| High Risk | 371 | 18.55% |

The observed churn rates were approximately 3.77% for Low Risk, 17.72% for Medium Risk, and 65.77% for High Risk customers.

These risk bands are provisional and require business validation.

## Streamlit Dashboard Features

The interactive dashboard provides:

1. **Individual Customer Risk Calculator** — Predicts churn probability for an individual customer.
2. **Customer Churn Risk Distribution** — Displays customer distribution across risk categories.
3. **SHAP Feature Importance** — Shows the most influential model features.
4. **What-If Simulator** — Allows users to change customer characteristics and explore predicted risk.

## Project Structure

```text
Bank-Customer-Churn-Prediction/
│
├── notebooks/
│   ├── 01_customer_churn_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_final_model_evaluation.ipynb
│   └── 05_project_documentation.ipynb
│
├── data/
│   └── Dataset files (not publicly distributed)
│
├── models/
│   ├── tuned_random_forest.pkl
│   └── tuned_gradient_boosting.pkl
│
├── results/
│   ├── Evaluation metrics
│   ├── Risk assessment CSV files
│   └── Model visualizations
│
├── bank_churn_dashboard/
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
│
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the dashboard folder

```bash
cd Bank-Customer-Churn-Prediction/bank_churn_dashboard
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the required files

Place the authorized dataset and required model and CSV files in the dashboard folder as described in the dashboard documentation.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Business Recommendations

- Prioritize high-risk customers for retention review.
- Use churn probabilities to support targeted retention campaigns.
- Monitor customer engagement and product usage.
- Investigate customer groups with higher observed churn rates.
- Validate model predictions before making business decisions.

## Limitations

- Predictions are based on historical data.
- Model associations do not establish causation.
- Risk categories and decision thresholds require business validation.
- Model performance may change on new customer data.
- The dashboard is an educational decision-support prototype, not a production banking system.

## Disclaimer

This project was developed for educational and internship purposes as part of a Unified Mentor project.

Predictions are estimates and should not be treated as guaranteed customer outcomes or used as the sole basis for business decisions.