import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

print("=" * 50)
print("DRIFTGUARD AI - RANDOM FOREST MODEL")
print("=" * 50)

# Load dataset
df = pd.read_csv(
    "experiments/processed/train_features.csv"
)
# Reconstruct TransactionAmt from LogTransactionAmt
df["TransactionAmt"] = np.expm1(
    df["LogTransactionAmt"]
)

# Use the same seven features as the dashboard
feature_columns = [
    "TransactionAmt",
    "LogTransactionAmt",
    "TransactionHour",
    "TransactionDay",
    "CardFrequency",
    "CardMissing",
    "EmailMissing"
]

X = df[feature_columns]
y = df["isFraud"]

# Chronological split: 60% train, 20% validation, 20% test
total_rows = len(X)

train_end = int(total_rows * 0.60)
val_end = int(total_rows * 0.80)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

# Build model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

# Train
print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# Select fraud threshold using validation data
print("\nSelecting fraud threshold using validation data...")

val_probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

# Prefer a threshold with at least 70% validation recall
eligible = np.where(recall[:-1] >= 0.70)[0]

if len(eligible) > 0:
    best_index = eligible[np.argmax(f1_scores[eligible])]
else:
    best_index = np.argmax(f1_scores)

best_threshold = float(thresholds[best_index])

print("Selected threshold:", best_threshold)

# Final evaluation on untouched test data
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= best_threshold
).astype(int)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("ROC-AUC:", roc_auc_score(y_test, probabilities))

print(
    "PR-AUC:",
    average_precision_score(y_test, probabilities)
)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest.pkl"
)
joblib.dump(
    best_threshold,
    "models/best_threshold.pkl"
)

print("\nRandom Forest model saved successfully!")
print("RANDOM FOREST TRAINING COMPLETED!")