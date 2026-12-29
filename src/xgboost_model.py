import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

print("=" * 50)
print("DRIFTGUARD AI - XGBOOST MODEL")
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

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Calculate class imbalance
scale_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

# Create XGBoost pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    ))
])

# Train model
print("\nTraining XGBoost...")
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
    "models/xgboost_model.pkl"
)

print("\nXGBoost model saved successfully!")
print("XGBOOST TRAINING COMPLETED!")