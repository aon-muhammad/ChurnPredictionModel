import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.title("Customer Churn Analytics Portal")
st.write(
    "Calculate client churn probability based on historical billing history, "
    "service configuration, and support engagement metrics."
)

@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = joblib.load('logistic_regression_churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    columns = joblib.load('columns.pkl')
    return model, scaler, columns

try:
    model, scaler, columns = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    contract_type = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"],
        help="Select the billing agreement structure."
    )
    internet_service = st.selectbox(
        "Internet Service",
        ["Fiber Optic", "DSL", "No"],
        help="Choose the internet infrastructure supplied to the customer."
    )
    tenure_months = st.slider(
        "Tenure (Months)",
        min_value=1,
        max_value=72,
        value=15,
        help="Tenure represents the total number of months the customer has been active with our service."
    )
    monthly_charges = st.slider(
        "Monthly Charges ($)",
        min_value=10.0,
        max_value=250.0,
        value=94.3,
        help="The flat monthly rate billed to the account."
    )

with col2:
    customer_satisfaction_score = st.slider(
        "Customer Satisfaction",
        min_value=1,
        max_value=5,
        value=4,
        help="Feedback score provided by the customer, from 1 (lowest) to 5 (highest)."
    )
    support_tickets_raised = st.number_input(
        "Support Tickets Raised",
        min_value=0,
        max_value=20,
        value=1,
        help="Total number of support tickets ever raised by the customer."
    )
    payment_delay_days = st.number_input(
        "Payment Delay Days",
        min_value=0,
        max_value=30,
        value=0,
        help="Number of days payments have been delayed past due dates."
    )
    failed_payments_last_3_months = st.number_input(
        "Failed Payments (Last 3 Months)",
        min_value=0,
        max_value=3,
        value=0,
        help="Count of billing failures or payment declines in the last 90 days."
    )

if st.button("Predict Churn Status"):
    input_data = {
        "tenure_months": float(tenure_months),
        "monthly_charges": float(monthly_charges),
        "total_charges": float(tenure_months * monthly_charges),
        "payment_delay_days": float(payment_delay_days),
        "failed_payments_last_3_months": float(failed_payments_last_3_months),
        "online_security": 0.0,
        "online_backup": 0.0,
        "device_protection": 0.0,
        "tech_support": 0.0,
        "unlimited_data": 1.0,
        "avg_monthly_gb_download": 112.9,
        "usage_trend_ratio": 0.98,
        "support_tickets_raised": float(support_tickets_raised),
        "support_tickets_last_month": 0.0,
        "average_response_time_hours": 8.3,
        "customer_satisfaction_score": float(customer_satisfaction_score),
        "net_promoter_score": float(2 * customer_satisfaction_score - 1),
        "has_referrals": 0.0,
        "referred_customers": 0.0,
        "marital_status_Married": 0.0,
        "marital_status_Single": 0.0,
        "contract_type_One year": 1.0 if contract_type == "One year" else 0.0,
        "contract_type_Two year": 1.0 if contract_type == "Two year" else 0.0,
        "payment_method_Credit Card": 0.0,
        "payment_method_Electronic Check": 0.0,
        "payment_method_Paper Check": 0.0,
        "subscription_type_Premium": 0.0,
        "subscription_type_Standard": 0.0,
        "internet_service_Fiber Optic": 1.0 if internet_service == "Fiber Optic" else 0.0,
        "internet_service_No": 1.0 if internet_service == "No" else 0.0,
        "active_promotions_Discount": 0.0,
        "active_promotions_Free Upgrade": 0.0,
        "active_promotions_Missing": 1.0
    }
    
    df = pd.DataFrame([input_data])
    df = df[columns]
    
    scaling = [
        'tenure_months', 'monthly_charges', 'total_charges', 'payment_delay_days',
        'failed_payments_last_3_months', 'avg_monthly_gb_download', 'usage_trend_ratio',
        'support_tickets_raised', 'support_tickets_last_month', 'average_response_time_hours',
        'referred_customers'
    ]
    df[scaling] = scaler.transform(df[scaling])
    
    prob = model.predict_proba(df)[0][1]
    pred = model.predict(df)[0]
    st.divider()
    st.subheader("Prediction Results")
    status_text = "CHURN" if pred == 1 else "NO CHURN"
    st.metric(label="Predicted Churn Status", value=status_text)
    st.metric(label="Churn Probability", value=f"{prob * 100:.2f}%")
