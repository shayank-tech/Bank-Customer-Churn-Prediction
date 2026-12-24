
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest.pkl")

model = load_model()

with st.sidebar:
    st.title("🏦 Bank Churn AI")

    st.markdown("---")

    st.subheader("Project Overview")
    st.write(
        "An AI-powered system designed to "
        "predict bank customer churn and support "
        "customer retention."
    )

    st.markdown("---")

    st.subheader("Model Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**ROC-AUC:** 0.8679")
    st.write("**Recall:** 71.25%")
    st.write("**F1 Score:** 61.51%")

    st.markdown("---")

    st.subheader("Dashboard Features")
    st.write("1. Customer Risk Calculator")
    st.write("2. Risk Distribution")
    st.write("3. SHAP Explainability")
    st.write("4. What-If Simulator")

    st.markdown("---")

    st.caption("Machine Learning Internship Project")

st.title("🏦 Bank Customer Churn Prediction")

st.subheader(
    "AI-Powered Customer Retention and Risk Assessment"
)

st.write("""
This dashboard uses Machine Learning to estimate
the probability of customer churn and support
proactive customer retention decisions.
""")

st.divider()


st.subheader("📈 Model Performance Overview")

metric1, metric2, metric3, metric4, metric5 = st.columns(5)

metric1.metric("Accuracy", "81.85%")
metric2.metric("Precision", "54.10%")
metric3.metric("Recall", "71.25%")
metric4.metric("F1 Score", "61.51%")
metric5.metric("ROC-AUC", "86.79%")

st.caption(
    "Performance metrics are based on the tuned "
    "Random Forest model evaluated on the test dataset."
)

st.success("Random Forest model loaded successfully!")

st.info(
    "Welcome to the Bank Customer Churn Prediction Dashboard."
)


st.divider()

st.header("👤 Individual Customer Risk Calculator")

st.write(
    "Enter customer details to estimate the probability of churn."
)

with st.form("customer_risk_form"):

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score", 300, 900, 650
        )
        geography = st.selectbox(
            "Geography", ["France", "Germany", "Spain"]
        )
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )
        age = st.number_input(
            "Age", 18, 100, 38
        )
        tenure = st.number_input(
            "Tenure", 0, 10, 5
        )

    with col2:
        balance = st.number_input(
            "Balance", min_value=0.0, value=50000.0
        )
        products = st.number_input(
            "Number of Products", 1, 4, 2
        )
        card = st.selectbox(
            "Has Credit Card", [1, 0]
        )
        active = st.selectbox(
            "Is Active Member", [1, 0]
        )
        salary = st.number_input(
            "Estimated Salary", min_value=0.0,
            value=50000.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Risk"
    )

if submitted:

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": card,
        "IsActiveMember": active,
        "EstimatedSalary": salary,
        "BalanceSalaryRatio": (
            balance / salary if salary != 0 else 0
        ),
        "ProductDensity": products / (tenure + 1),
        "EngagementProduct": active * products,
        "AgeTenureInteraction": age * tenure
    }])

    probability = model.predict_proba(customer)[0][1]

    st.subheader("Customer Risk Assessment")

    st.metric(
        "Predicted Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if probability < 0.30:
        st.success("LOW RISK")
    elif probability < 0.60:
        st.warning("MEDIUM RISK")
    else:
        st.error("HIGH RISK")


st.divider()

st.header("📊 Customer Churn Risk Distribution")

risk_counts = pd.Series({
    "Low Risk": 901,
    "Medium Risk": 728,
    "High Risk": 371
})

total_customers = 2000

risk_order = ["Low Risk", "Medium Risk", "High Risk"]

risk_counts = (
    risk_df["Risk_Level"]
    .value_counts()
    .reindex(risk_order, fill_value=0)
)

total_customers = len(risk_df)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Low Risk", f"{risk_counts['Low Risk']:,}")

with col2:
    st.metric("Medium Risk", f"{risk_counts['Medium Risk']:,}")

with col3:
    st.metric("High Risk", f"{risk_counts['High Risk']:,}")

st.subheader("Number of Customers by Risk Category")

chart_df = risk_counts.rename("Customers").to_frame()

st.bar_chart(chart_df)

st.subheader("Actual Churn Rate by Risk Category")

churn_rates = pd.Series({
    "Low Risk": 3.77,
    "Medium Risk": 17.72,
    "High Risk": 65.77
})

for level in risk_order:
    st.write(f"**{level}:** {churn_rates[level]:.2f}%")

for level in risk_order:
    st.write(f"**{level}:** {churn_rates[level]:.2f}%")



st.divider()

st.header("🔍 Model Explainability – SHAP Feature Importance")

@st.cache_data
def load_shap_data():
    return pd.read_csv("shap_feature_importance.csv")

shap_df = load_shap_data()

shap_df = shap_df.sort_values(
    by="Mean_SHAP_Importance",
    ascending=False
)

top_features = shap_df.head(10).sort_values(
    by="Mean_SHAP_Importance",
    ascending=True
)

st.write(
    "The following chart displays the top 10 features "
    "ranked by their mean absolute SHAP importance."
)

st.bar_chart(
    top_features.set_index("Feature")["Mean_SHAP_Importance"],
    horizontal=True
)

st.caption(
    "Higher SHAP importance indicates a greater average "
    "contribution to the model's predictions. "
    "It does not indicate whether a feature increases or decreases churn."
)

st.subheader("Top 10 Feature Importance")

display_df = shap_df.head(10).copy()

display_df["Mean_SHAP_Importance"] = (
    display_df["Mean_SHAP_Importance"].round(5)
)

st.dataframe(display_df, use_container_width=True)


st.divider()

st.header("🧪 What-If Customer Churn Simulator")

st.write(
    "Modify customer characteristics and observe how "
    "the predicted churn probability changes."
)

st.subheader("Adjust Customer Details")

col1, col2 = st.columns(2)

with col1:
    sim_age = st.slider("Customer Age", 18, 80, 38)
    sim_products = st.slider("Number of Products", 1, 4, 2)
    sim_tenure = st.slider("Tenure", 0, 10, 5)
    sim_active = st.selectbox(
        "Active Member", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col2:
    sim_balance = st.number_input(
        "Balance", min_value=0.0, value=50000.0
    )
    sim_salary = st.number_input(
        "Estimated Salary", min_value=0.0, value=50000.0
    )
    sim_credit = st.slider("Credit Score", 300, 900, 650)

sim_geography = st.selectbox(
    "Geography", ["France", "Germany", "Spain"], key="sim_geo"
)

sim_gender = st.selectbox(
    "Gender", ["Male", "Female"], key="sim_gender"
)

sim_card = st.selectbox(
    "Has Credit Card", [1, 0], key="sim_card"
)

if st.button("Run What-If Simulation"):

    sim_customer = pd.DataFrame([{
        "CreditScore": sim_credit,
        "Geography": sim_geography,
        "Gender": sim_gender,
        "Age": sim_age,
        "Tenure": sim_tenure,
        "Balance": sim_balance,
        "NumOfProducts": sim_products,
        "HasCrCard": sim_card,
        "IsActiveMember": sim_active,
        "EstimatedSalary": sim_salary,
        "BalanceSalaryRatio": (
            sim_balance / sim_salary if sim_salary != 0 else 0
        ),
        "ProductDensity": sim_products / (sim_tenure + 1),
        "EngagementProduct": sim_active * sim_products,
        "AgeTenureInteraction": sim_age * sim_tenure
    }])

    sim_probability = model.predict_proba(sim_customer)[0][1]

    st.subheader("Simulation Results")

    st.metric(
        "Predicted Churn Probability",
        f"{sim_probability * 100:.2f}%"
    )

    if sim_probability < 0.30:
        st.success("LOW RISK")
    elif sim_probability < 0.60:
        st.warning("MEDIUM RISK")
    else:
        st.error("HIGH RISK")

    st.progress(float(sim_probability))

    st.caption(
        "This is a model-based scenario estimate, "
        "not a guarantee of actual customer behaviour."
    )


st.divider()

st.header("📌 About This Project")

st.write("""
**Project Title:** Predictive Modeling and Risk Scoring
for Bank Customer Churn

**Objective:** Develop a Machine Learning system that
identifies customers who are likely to leave a bank.

**Technology Stack:**
- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- Streamlit
- Matplotlib

**Business Impact:**

The system helps banking institutions identify
potential churners, prioritize retention campaigns,
and make data-driven customer engagement decisions.
""")

st.info(
    "This dashboard is an analytical decision-support "
    "prototype. Predictions should be validated before "
    "being used for real customer interventions."
)
