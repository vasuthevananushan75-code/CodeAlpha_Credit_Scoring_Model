import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

# Load trained model
model = joblib.load("models/random_forest.joblib")
data = joblib.load("models/preprocessed_data.joblib")
preprocessor = data["preprocessor"]

# Load original dataset for valid dropdown options
columns = [
    "Checking_account", "Duration", "Credit_history",
    "Purpose", "Credit_amount", "Savings_account",
    "Employment", "Installment_rate", "Personal_status_sex",
    "Other_debtors", "Residence_since", "Property",
    "Age", "Other_installment_plans", "Housing",
    "Existing_credits", "Job", "People_liable",
    "Telephone", "Foreign_worker", "Risk"
]

df = pd.read_csv(
    "dataset/german.data",
    sep=r"\s+",
    header=None,
    names=columns
)

features = columns[:-1]
numeric_features = [
    "Duration", "Credit_amount", "Installment_rate",
    "Residence_since", "Age", "Existing_credits",
    "People_liable"
]

# Application heading
st.title("💳 Credit Scoring System")
st.write(
    "Machine Learning based Credit Risk Prediction "
    "using Random Forest."
)

st.divider()

st.subheader("Customer Financial Information")
st.write("Enter the customer's details below.")

# Customer input form
with st.form("credit_form"):

    col1, col2 = st.columns(2)

    customer = {}

    for index, feature in enumerate(features):

        current_col = col1 if index % 2 == 0 else col2

        with current_col:

            if feature in numeric_features:

                minimum = int(df[feature].min())
                maximum = int(df[feature].max())
                default = int(df[feature].median())

                customer[feature] = st.number_input(
                    feature.replace("_", " "),
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=1
                )

            else:

                options = sorted(df[feature].unique().tolist())
                default = df[feature].mode()[0]

                customer[feature] = st.selectbox(
                    feature.replace("_", " "),
                    options,
                    index=options.index(default)
                )

    submitted = st.form_submit_button(
        "Predict Credit Risk",
        use_container_width=True
    )

# Prediction
if submitted:

    customer_df = pd.DataFrame(
        [customer],
        columns=features
    )

    processed_data = preprocessor.transform(customer_df)

    prediction = model.predict(processed_data)[0]

    probabilities = model.predict_proba(processed_data)[0]

    bad_index = list(model.classes_).index(0)
    good_index = list(model.classes_).index(1)

    bad_probability = probabilities[bad_index] * 100
    good_probability = probabilities[good_index] * 100

    st.divider()
    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Bad Credit Probability",
            f"{bad_probability:.2f}%"
        )

    with result_col2:
        st.metric(
            "Good Credit Probability",
            f"{good_probability:.2f}%"
        )

    if prediction == 1:
        st.success("Prediction: GOOD CREDIT")
    else:
        st.error("Prediction: BAD CREDIT")

    st.write("Probability Distribution")

    st.progress(float(good_probability / 100))
    st.caption(f"Good Credit: {good_probability:.2f}%")

    st.progress(float(bad_probability / 100))
    st.caption(f"Bad Credit: {bad_probability:.2f}%")

    with st.expander("View Customer Information"):
        st.dataframe(customer_df, use_container_width=True)

    st.warning(
        "Educational demonstration only. "
        "This prediction must not be used as a real "
        "bank lending or credit approval decision."
    )

st.divider()

st.caption(
    "CodeAlpha Machine Learning Internship | "
    "Credit Scoring Model"
)
