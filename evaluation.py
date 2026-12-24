import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    classification_report
)

# Load test data
data = joblib.load("models/preprocessed_data.joblib")

X_test = data["X_test"]
y_test = data["y_test"]
feature_names = data["feature_names"]

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

models = {
    "Logistic Regression": "models/logistic_regression.joblib",
    "Decision Tree": "models/decision_tree.joblib",
    "Random Forest": "models/random_forest.joblib"
}

# 1. Confusion Matrix comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, path) in zip(axes, models.items()):
    model = joblib.load(path)
    predictions = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bad", "Good"],
        yticklabels=["Bad", "Good"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png", dpi=300)
plt.close()

# 2. ROC Curve comparison
plt.figure(figsize=(8, 6))

y_test_bad = (y_test == 0).astype(int)

for name, path in models.items():
    model = joblib.load(path)

    probabilities = model.predict_proba(X_test)[:, 0]

    fpr, tpr, thresholds = roc_curve(
        y_test_bad,
        probabilities
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig("outputs/roc_curve.png", dpi=300)
plt.close()

# 3. Random Forest Feature Importance
rf_model = joblib.load("models/random_forest.joblib")

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Random Forest Features")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=300)
plt.close()

# 4. Best model report
predictions = rf_model.predict(X_test)

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Bad Credit", "Good Credit"],
    zero_division=0
)

with open("outputs/final_evaluation_report.txt", "w") as file:
    file.write("RANDOM FOREST EVALUATION REPORT\n\n")
    file.write(report)

print("\n===== ADVANCED EVALUATION COMPLETED =====")

print("\nGenerated Files:")
for filename in os.listdir("outputs"):
    print(filename)

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))

print("\nRandom Forest Evaluation Report:")
print(report)
