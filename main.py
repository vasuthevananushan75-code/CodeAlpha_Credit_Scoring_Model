import pandas as pd
import numpy as np

# Step 1: Define column names
columns = [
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
    "Foreign_worker",
    "Risk"
]

# Step 2: Load dataset
df = pd.read_csv(
    "dataset/german.data",
    sep=r"\s+",
    header=None,
    names=columns
)

# Step 3: Convert target values
df["Risk"] = df["Risk"].map({
    1: 1,
    2: 0
})

# Step 4: Display dataset information
print("\n===== CREDIT SCORING DATASET =====")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCredit Risk Distribution:")
print(df["Risk"].value_counts())

print("\nCredit Risk Percentage:")
print(df["Risk"].value_counts(normalize=True) * 100)
