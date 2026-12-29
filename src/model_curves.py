import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

print("=" * 55)
print("DRIFTGUARD AI - MODEL CURVES")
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

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    ),
    "XGBoost": joblib.load(
        "models/xgboost_model.pkl"
    ),
    "LightGBM": joblib.load(
        "models/lightgbm_model.pkl"
    )
}
print("\nCHECKING MODEL FEATURES")

for name, model in models.items():
    print(f"\n{name}:")
    print(model.feature_names_in_)

print("\nDataset features:")
print(X_test.columns.tolist())

os.makedirs("experiments/visualizations", exist_ok=True)

# ROC Curve
plt.figure(figsize=(9, 6))

for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("DriftGuard AI - ROC Curve Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("experiments/visualizations/roc_comparison.png")
plt.close()

# Precision-Recall Curve
plt.figure(figsize=(9, 6))

for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(
        y_test, probabilities
    )

    ap = average_precision_score(y_test, probabilities)

    plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("DriftGuard AI - Precision Recall Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("experiments/visualizations/pr_comparison.png")
plt.close()

print("\nROC curve saved successfully!")
print("PR curve saved successfully!")
print("MODEL CURVES COMPLETED!")