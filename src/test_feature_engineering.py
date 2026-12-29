import pandas as pd
import numpy as np
import os

print("=" * 50)
print("DRIFTGUARD AI - TEST FEATURE ENGINEERING")
print("=" * 50)

# Load test dataset
df = pd.read_csv("data/test_transaction.csv")

print("Original test dataset:", df.shape)

# Select available columns
columns = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card4",
    "card6",
    "addr1",
    "P_emaildomain"
]

available = [col for col in columns if col in df.columns]
features = df[available].copy()

# Transaction amount feature
if "TransactionAmt" in features.columns:
    features["LogTransactionAmt"] = np.log1p(
        features["TransactionAmt"].clip(lower=0)
    )

# Time-based features
if "TransactionDT" in features.columns:
    features["TransactionHour"] = (
        features["TransactionDT"] // 3600
    ) % 24

    features["TransactionDay"] = (
        features["TransactionDT"] // 86400
    )

# Card frequency
if "card1" in features.columns:
    card_counts = features["card1"].value_counts(dropna=False)
    features["CardFrequency"] = features["card1"].map(card_counts)

# Missing value indicators
if "card2" in features.columns:
    features["CardMissing"] = features["card2"].isnull().astype(int)

if "P_emaildomain" in features.columns:
    features["EmailMissing"] = (
        features["P_emaildomain"].isnull().astype(int)
    )

# Save processed dataset
os.makedirs("experiments/processed", exist_ok=True)

output_path = "experiments/processed/test_features.csv"
features.to_csv(output_path, index=False)

print("\nTEST FEATURE ENGINEERING RESULTS")
print("Dataset shape:", features.shape)
print("Saved to:", output_path)
print("TEST FEATURE ENGINEERING COMPLETED!")