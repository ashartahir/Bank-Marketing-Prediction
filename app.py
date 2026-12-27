
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("bank_model.pkl")
model_name = joblib.load("model_name.pkl")

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Marketing Prediction System")

st.write(
    "Enter customer information to predict whether "
    "the customer is likely to subscribe to a term deposit."
)

st.info("Selected Machine Learning Model: " + model_name)

st.header("Customer Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input("Age", min_value=18, max_value=100, value=35)

        job = st.selectbox("Job", [
            "admin.", "blue-collar", "entrepreneur", "housemaid",
            "management", "retired", "self-employed", "services",
            "student", "technician", "unemployed", "unknown"
        ])

        marital = st.selectbox("Marital Status", [
            "married", "single", "divorced"
        ])

        education = st.selectbox("Education", [
            "primary", "secondary", "tertiary", "unknown"
        ])

        default = st.selectbox("Has Credit in Default?", ["no", "yes"])

        balance = st.number_input("Account Balance", value=1000)

        housing = st.selectbox("Housing Loan?", ["no", "yes"])

        loan = st.selectbox("Personal Loan?", ["no", "yes"])

    with col2:

        contact = st.selectbox("Contact Type", [
            "cellular", "telephone", "unknown"
        ])

        day = st.number_input(
            "Last Contact Day", min_value=1, max_value=31, value=15
        )

        month = st.selectbox("Last Contact Month", [
            "jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"
        ])

        campaign = st.number_input(
            "Contacts During This Campaign", min_value=1, value=2
        )

        pdays = st.number_input(
            "Days Since Previous Contact (-1 = Not Contacted)",
            min_value=-1, value=-1
        )

        previous = st.number_input(
            "Previous Contacts", min_value=0, value=0
        )

        poutcome = st.selectbox("Previous Campaign Outcome", [
            "unknown", "failure", "other", "success"
        ])

    submit = st.form_submit_button("Predict Subscription")

if submit:

    customer = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    st.header("Prediction Result")

    if prediction == 1:

        st.success("Customer is predicted to Subscribe!")

    else:

        st.warning("Customer is predicted NOT to Subscribe.")

    st.metric(
        "Predicted Subscription Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This probability is the model's estimated probability, "
        "not a guarantee of customer behavior."
    )
