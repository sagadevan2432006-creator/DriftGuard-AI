import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

print("=" * 55)
print("DRIFTGUARD AI - RANDOM FOREST MODEL")
print("=" * 55)

# Load engineered dataset
df = pd.read_csv(
    "experiments/processed/train_features.csv"
)
print("TransactionDay sorted:", df["TransactionDay"].is_monotonic_increasing)
print("First days:", df["TransactionDay"].head().tolist())
print("Last days:", df["TransactionDay"].tail().tolist())

# Select input features
feature_columns = [
    "LogTransactionAmt",
    "TransactionHour",
    "TransactionDay",
    "CardFrequency",
    "CardMissing",
    "EmailMissing",

    "ProductCD_c",
    "ProductCD_h",
    "ProductCD_r",
    "ProductCD_s",
    "ProductCD_w",
    "ProductCD_missing",
    "ProductCD_other",

    "card4_american express",
    "card4_discover",
    "card4_mastercard",
    "card4_visa",
    "card4_missing",
    "card4_other",

    "card6_charge card",
    "card6_credit",
    "card6_debit",
    "card6_debit or credit",
    "card6_missing",
    "card6_other"
]

X = df[feature_columns]
y = df["isFraud"]

print("\nDataset shape:", X.shape)
print("Fraud cases:", int(y.sum()))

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

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nFRAUD RATE BY DATA SPLIT")
print("Training fraud rate:", y_train.mean())
print("Validation fraud rate:", y_val.mean())
print("Testing fraud rate:", y_test.mean())

print("\nTRANSACTION DAY RANGES")
print("Training:", X_train["TransactionDay"].min(), "to", X_train["TransactionDay"].max())
print("Validation:", X_val["TransactionDay"].min(), "to", X_val["TransactionDay"].max())
print("Testing:", X_test["TransactionDay"].min(), "to", X_test["TransactionDay"].max())

print("\nFRAUD CASES BY DATA SPLIT")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Testing:", int(y_test.sum()))



# Build machine learning pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
))
])

# Train model
print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# Predictions
# Select fraud threshold using VALIDATION data only
print("\nSelecting fraud threshold using validation data...")

val_probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

# Calculate F1 score for each threshold
f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

# Prefer thresholds that achieve at least 70% fraud recall
eligible = np.where(recall[:-1] >= 0.70)[0]

if len(eligible) > 0:
    best_index = eligible[np.argmax(f1_scores[eligible])]
else:
    best_index = np.argmax(f1_scores)

best_threshold = float(thresholds[best_index])

print("Selected Threshold:", best_threshold)
print("Validation Fraud Recall:", recall[best_index])
print("Validation Fraud Precision:", precision[best_index])
print("Validation Fraud F1:", f1_scores[best_index])

# Final evaluation using untouched TEST data
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= best_threshold
).astype(int)

# Evaluation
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

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest.pkl"
)
joblib.dump(
    best_threshold,
    "models/best_threshold.pkl"
)

print("\nModel saved successfully!")
print("MODEL TRAINING COMPLETED!")