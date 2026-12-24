import pandas as pd
import joblib

# Load trained Random Forest model
model = joblib.load("models/random_forest.joblib")

# Load preprocessing object
data = joblib.load("models/preprocessed_data.joblib")
preprocessor = data["preprocessor"]

# Get original feature columns
feature_names = [
    "Checking_account",
    "Duration",
    "Credit_history",
    "Purpose",
    "Credit_amount",
    "Savings_account",
    "Employment",
    "Installment_rate",
    "Personal_status_sex",
    "Other_debtors",
    "Residence_since",
    "Property",
    "Age",
    "Other_installment_plans",
    "Housing",
    "Existing_credits",
    "Job",
    "People_liable",
    "Telephone",
    "Foreign_worker"
]

print("\n===== CREDIT RISK PREDICTION SYSTEM =====")

# Customer information
customer = {
    "Checking_account": "A11",
    "Duration": 24,
    "Credit_history": "A34",
    "Purpose": "A40",
    "Credit_amount": 5000,
    "Savings_account": "A61",
    "Employment": "A73",
    "Installment_rate": 2,
    "Personal_status_sex": "A93",
    "Other_debtors": "A101",
    "Residence_since": 2,
    "Property": "A121",
    "Age": 30,
    "Other_installment_plans": "A143",
    "Housing": "A151",
    "Existing_credits": 1,
    "Job": "A173",
    "People_liable": 1,
    "Telephone": "A191",
    "Foreign_worker": "A201"
}

# Convert customer details to DataFrame
customer_df = pd.DataFrame([customer], columns=feature_names)

# Preprocess customer data
customer_processed = preprocessor.transform(customer_df)

# Predict credit risk
prediction = model.predict(customer_processed)[0]

probabilities = model.predict_proba(customer_processed)[0]

bad_probability = probabilities[0] * 100
good_probability = probabilities[1] * 100

print("\nCustomer Details:")
print(customer_df.to_string(index=False))

print("\n===== PREDICTION RESULT =====")

if prediction == 1:
    print("Predicted Risk: GOOD CREDIT")
else:
    print("Predicted Risk: BAD CREDIT")

print(f"\nBad Credit Probability: {bad_probability:.2f}%")
print(f"Good Credit Probability: {good_probability:.2f}%")

print("\nNote: This is an educational ML prediction,")
print("not a real financial approval or rejection.")
