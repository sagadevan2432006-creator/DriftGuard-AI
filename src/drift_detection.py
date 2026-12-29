import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

print("=" * 50)
print("DRIFTGUARD AI - DATA DRIFT DETECTION")
print("=" * 50)

# Load processed datasets
train = pd.read_csv("experiments/processed/train_features.csv")
test = pd.read_csv("experiments/processed/test_features.csv")

# Compare common numerical features
common = [
    col for col in train.columns
    if col in test.columns
    and col not in ["TransactionID", "isFraud"]
    and pd.api.types.is_numeric_dtype(train[col])
    and pd.api.types.is_numeric_dtype(test[col])
]

results = []

for col in common:
    train_values = train[col].dropna()
    test_values = test[col].dropna()

    if len(train_values) == 0 or len(test_values) == 0:
        continue

    # Limit samples for faster execution
    train_sample = train_values.sample(
        min(50000, len(train_values)), random_state=42
    )
    test_sample = test_values.sample(
        min(50000, len(test_values)), random_state=42
    )

    statistic, p_value = ks_2samp(train_sample, test_sample)

    if p_value < 0.05 and statistic >=0.10:
        status = "DRIFT DETECTED"
    else:
        status = "NO DRIFT"
    drift_type = (
        "Temporal Drift"
        if col in ["TransactionDT", "TransactionDay"]
        else "Feature Drift"
    )

    results.append({
        "Feature": col,
        "Drift Type": drift_type,
        "KS Statistic": statistic,
        "P-Value": p_value,
        "Status": status
    })

# Display results
report = pd.DataFrame(results)

print("\nDATA DRIFT REPORT")
print(report.to_string(index=False))

print("\nDrifted features:", (report["Status"] == "DRIFT DETECTED").sum())
print("Total features checked:", len(report))

# Save report
report.to_csv("experiments/processed/drift_report.csv", index=False)

print("\nDRIFT DETECTION COMPLETED!")