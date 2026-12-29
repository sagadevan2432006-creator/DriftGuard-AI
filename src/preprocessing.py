import pandas as pd

print("=" * 50)
print("DRIFTGUARD AI - DATA QUALITY ANALYSIS")
print("=" * 50)

# Load datasets
transactions = pd.read_csv("data/train_transaction.csv")
identity = pd.read_csv("data/train_identity.csv")

# 1. Dataset information
print("\n1. DATASET INFORMATION")
print("Transaction shape:", transactions.shape)
print("Identity shape:", identity.shape)

# 2. Missing values
print("\n2. MISSING VALUE ANALYSIS")
missing = transactions.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print("Columns containing missing values:", len(missing))
print("\nTop 15 missing-value columns:")
print(missing.head(15))

# 3. Duplicate records
print("\n3. DUPLICATE ANALYSIS")
print("Duplicate transactions:", transactions.duplicated().sum())

# 4. Fraud distribution
print("\n4. FRAUD DISTRIBUTION")
fraud_counts = transactions["isFraud"].value_counts()

print("Legitimate transactions:", fraud_counts.get(0, 0))
print("Fraudulent transactions:", fraud_counts.get(1, 0))

# 5. Fraud percentage
print("\n5. FRAUD PERCENTAGE")
print(transactions["isFraud"].value_counts(normalize=True) * 100)

# 6. Column information
print("\n6. DATASET COLUMN INFORMATION")
print("Total columns:", len(transactions.columns))

print("\nDATA QUALITY ANALYSIS COMPLETED!")