import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📱")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


model = load_model()

AGE_BY_GROUP = {1: 15, 2: 25, 3: 30, 4: 45, 5: 55}

st.title("Customer Churn Predictor")
st.write(
    "Enter a mobile subscriber's first 9 months of activity to predict whether "
    "they will leave the operator by month 12. The model is K-Nearest Neighbors "
    "(k = 5) trained on the Iranian Churn Dataset from UCI."
)

st.subheader("Service and account")
col1, col2 = st.columns(2)
with col1:
    complains = st.selectbox("Filed a complaint?", ["No", "Yes"])
    status = st.selectbox("Account status", ["Active", "Non-active"])
    tariff = st.selectbox("Tariff plan", ["Pay as you go", "Contractual"])
with col2:
    age_group = st.selectbox(
        "Age group", [1, 2, 3, 4, 5], index=2,
        format_func=lambda g: f"Group {g} (age {AGE_BY_GROUP[g]})",
    )
    subscription_length = st.slider("Subscription length (months)", 3, 47, 35)
    charge_amount = st.slider("Charge amount level (0 = lowest, 10 = highest)", 0, 10, 0)

st.subheader("Usage over 9 months")
col3, col4 = st.columns(2)
with col3:
    seconds_of_use = st.number_input("Seconds of calls", 0, 20000, 2990, step=100)
    frequency_of_use = st.number_input("Number of calls", 0, 300, 54)
    call_failure = st.number_input("Failed calls", 0, 40, 6)
with col4:
    frequency_of_sms = st.number_input("Number of SMS", 0, 600, 21)
    distinct_numbers = st.number_input("Distinct numbers called", 0, 100, 21)
    customer_value = st.number_input("Customer value", 0.0, 2500.0, 228.5, step=10.0)

if st.button("Predict", type="primary"):
    X = pd.DataFrame([{
        "Call Failure": call_failure,
        "Complains": 1 if complains == "Yes" else 0,
        "Subscription Length": subscription_length,
        "Charge Amount": charge_amount,
        "Seconds of Use": seconds_of_use,
        "Frequency of use": frequency_of_use,
        "Frequency of SMS": frequency_of_sms,
        "Distinct Called Numbers": distinct_numbers,
        "Age Group": age_group,
        "Tariff Plan": 1 if tariff == "Pay as you go" else 2,
        "Status": 1 if status == "Active" else 2,
        "Age": AGE_BY_GROUP[age_group],
        "Customer Value": customer_value,
    }])

    prediction = model.predict(X)[0]
    churn_share = model.predict_proba(X)[0][1]
    similar_left = round(churn_share * 5)

    if prediction == 1:
        st.error("Prediction: Likely to LEAVE (churn)")
    else:
        st.success("Prediction: Likely to STAY")
    st.write(f"{similar_left} of the 5 most similar customers in the training data left the operator.")

st.caption(
    "Test-set results: accuracy 0.95, F1 for churners 0.84 (Logistic Regression baseline: 0.56). "
    "The model is weakest on customers who leave without ever filing a complaint."
)
