import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

print("=" * 55)
print("DRIFTGUARD AI - MODEL PERFORMANCE COMPARISON")
print("=" * 55)

# Load dataset
df = pd.read_csv("experiments/processed/train_features.csv")

features = [
    "TransactionAmt",
    "LogTransactionAmt",
    "TransactionHour",
    "TransactionDay",
    "CardFrequency",
    "CardMissing",
    "EmailMissing"
]

X = df[features]
y = df["isFraud"]

# Same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression":
        joblib.load("models/logistic_regression.pkl"),

    "Random Forest":
        joblib.load("models/random_forest.pkl"),

    "XGBoost":
        joblib.load("models/xgboost_model.pkl"),

    "LightGBM":
        joblib.load("models/lightgbm_model.pkl")
}

results = []

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(
            y_test, probabilities
        )
    })

# Display comparison
comparison = pd.DataFrame(results)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(comparison.to_string(index=False))

# Save results
comparison.to_csv(
    "experiments/processed/model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
print("MODEL COMPARISON COMPLETED!")