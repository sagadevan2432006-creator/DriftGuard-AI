import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from lightgbm import LGBMClassifier

print("=" * 50)
print("DRIFTGUARD AI - LIGHTGBM MODEL")
print("=" * 50)

# Load dataset
df = pd.read_csv(
    "experiments/processed/train_features.csv"
)

columns = [
    "TransactionAmt",
    "LogTransactionAmt",
    "TransactionHour",
    "TransactionDay",
    "CardFrequency",
    "CardMissing",
    "EmailMissing"
]

X = df[columns]
y = df["isFraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build model pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("lightgbm", LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    ))
])

# Train model
print("\nTraining LightGBM...")
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nROC-AUC:",
      roc_auc_score(y_test, probabilities))

print("PR-AUC:",
      average_precision_score(y_test, probabilities))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/lightgbm_model.pkl"
)

print("\nLightGBM model saved successfully!")
print("LIGHTGBM TRAINING COMPLETED!")