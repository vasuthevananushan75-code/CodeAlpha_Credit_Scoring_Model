import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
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

df["Risk"] = df["Risk"].map({1: 1, 2: 0})

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Customer Age Distribution")
plt.savefig("outputs/age_distribution.png")
plt.close()

# 2. Credit Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Credit_amount"], bins=30, kde=True)
plt.title("Credit Amount Distribution")
plt.savefig("outputs/credit_amount_distribution.png")
plt.close()

# 3. Loan Duration Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Duration"], bins=20, kde=True)
plt.title("Loan Duration Distribution")
plt.savefig("outputs/loan_duration_distribution.png")
plt.close()

# 4. Good vs Bad Credit
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Risk")
plt.xticks([0, 1], ["Bad Credit", "Good Credit"])
plt.title("Credit Risk Distribution")
plt.savefig("outputs/credit_risk_distribution.png")
plt.close()

# 5. Correlation Heatmap (numerical features only)
plt.figure(figsize=(10, 7))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("\nGenerated Graphs:")
print(os.listdir("outputs"))

print("\nStatistical Summary:")
print(df[["Age", "Credit_amount", "Duration"]].describe())

print("\nAverage Credit Amount by Risk:")
print(df.groupby("Risk")["Credit_amount"].mean())

print("\nAverage Loan Duration by Risk:")
print(df.groupby("Risk")["Duration"].mean())
