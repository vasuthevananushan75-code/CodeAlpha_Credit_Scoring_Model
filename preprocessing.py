import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. Load dataset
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

# 2. Convert target variable
df["Risk"] = df["Risk"].map({1: 1, 2: 0})

# 3. Separate features and target
X = df.drop("Risk", axis=1)
y = df["Risk"]

# 4. Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# 5. Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 6. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# 8. Transform testing data
X_test_processed = preprocessor.transform(X_test)

# 9. Create models directory
os.makedirs("models", exist_ok=True)

# 10. Save processed data
joblib.dump({
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train,
    "y_test": y_test,
    "preprocessor": preprocessor,
    "feature_names": preprocessor.get_feature_names_out()
}, "models/preprocessed_data.joblib")

print("\n===== PREPROCESSING COMPLETED =====")

print("\nOriginal Dataset:", X.shape)
print("Training Dataset:", X_train_processed.shape)
print("Testing Dataset:", X_test_processed.shape)

print("\nTraining Samples:", len(y_train))
print("Testing Samples:", len(y_test))

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nProcessed Features:", X_train_processed.shape[1])

print("\nSaved: models/preprocessed_data.joblib")
