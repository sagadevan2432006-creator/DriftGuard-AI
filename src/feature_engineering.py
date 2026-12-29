import pandas as pd
import numpy as np
import os

print("=" * 50)
print("DRIFTGUARD AI - FEATURE ENGINEERING")
print("=" * 50)

# Load training dataset
df = pd.read_csv("data/train_transaction.csv")

print("\nOriginal dataset shape:", df.shape)

# Select required columns
columns = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "P_emaildomain",
    "isFraud"
]

features = df[columns].copy()

# 1. Transaction amount
features["LogTransactionAmt"] = np.log1p(
    features["TransactionAmt"].clip(lower=0)
)

# 2. Time-based features
features["TransactionHour"] = (
    features["TransactionDT"] // 3600
) % 24

features["TransactionDay"] = (
    features["TransactionDT"] // 86400
)

# 3. Chronological ordering
features = features.sort_values(
    "TransactionDT",
    kind="stable"
).reset_index(drop=True)

# 4. Previous transaction frequency
features["CardFrequency"] = (
    features.groupby("card1", dropna=False).cumcount()
)

# 5. Missing value indicators
features["CardMissing"] = (
    features["card1"].isnull().astype(int)
)

features["EmailMissing"] = (
    features["P_emaildomain"].isnull().astype(int)
)

# 6. Clean categorical values
for col in ["ProductCD", "card4", "card6"]:
    features[col] = (
        features[col]
        .fillna("Missing")
        .astype(str)
        .str.strip()
        .str.lower()
    )

# Fixed category lists ensure consistent encoded columns
category_map = {
    "ProductCD": ["c", "h", "r", "s", "w", "missing", "other"],
    "card4": [
        "american express", "discover", "mastercard",
        "visa", "missing", "other"
    ],
    "card6": [
        "charge card", "credit", "debit",
        "debit or credit", "missing", "other"
    ]
}

for col, categories in category_map.items():
    features[col] = features[col].where(
        features[col].isin(categories),
        "other"
    )
    features[col] = pd.Categorical(
        features[col],
        categories=categories
    )

# 7. One-hot encoding
features = pd.get_dummies(
    features,
    columns=["ProductCD", "card4", "card6"],
    dtype=int
)

# Remove original columns not needed by the model
features = features.drop(
    columns=[
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "card1",
        "P_emaildomain"
    ]
)

# Save processed dataset
os.makedirs("experiments/processed", exist_ok=True)

output_path = "experiments/processed/train_features.csv"
features.to_csv(output_path, index=False)

print("\nFEATURE ENGINEERING RESULTS")
print("New dataset shape:", features.shape)
print("\nFeature columns:")
print(features.columns.tolist())

print("\nMissing values:")
print(features.isnull().sum())

print("\nSaved to:", output_path)
print("\nFEATURE ENGINEERING COMPLETED!")