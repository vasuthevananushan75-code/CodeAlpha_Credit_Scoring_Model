import joblib
import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Load preprocessed data
data = joblib.load("models/preprocessed_data.joblib")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# 2. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )
}

results = []

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 3. Train and evaluate models
for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 0]

    # Class 0 represents BAD credit
    y_test_bad = (y_test == 0).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test_bad,
        probabilities
    )

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision (Bad Credit): {precision:.4f}")
    print(f"Recall (Bad Credit):    {recall:.4f}")
    print(f"F1-Score (Bad Credit):  {f1:.4f}")
    print(f"ROC-AUC (Bad Credit):   {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Bad Credit", "Good Credit"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(model, f"models/{filename}")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision_Bad": precision,
        "Recall_Bad": recall,
        "F1_Bad": f1,
        "ROC_AUC_Bad": roc_auc
    })

# 4. Compare all models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Bad",
    ascending=False
)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nAll models trained and saved successfully!")
print("Comparison saved: outputs/model_comparison.csv")
